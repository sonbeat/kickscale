use anyhow::{Result, bail};
use half::f16;
use image::{Rgb32FImage, imageops::FilterType};
use ort::session::{Session, SessionInputValue};
use ort::value::{Tensor, TensorElementType as T};
use std::borrow::Cow;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Arc, mpsc::Sender};

pub struct Model {
    pub name: &'static str,
    pub tag: &'static str,
    repo: &'static str,
    files: &'static [(&'static str, u64)],
}

pub const MODELS: &[Model] = &[
    Model { name: "Chất lượng tốt", tag: "ultrasharp-lite", repo: "Kim2091/UltraSharpV2", files: &[("4x-UltraSharpV2_Lite_fp32_op17.onnx", 29_911_078)] },
    Model { name: "Chất lượng cao", tag: "ultrasharp", repo: "Kim2091/UltraSharpV2", files: &[("4x-UltraSharpV2_fp32_op17.onnx", 51_800_517)] },
    // ponytail: chỉ Windows, Mac chưa thử CoreML
    #[cfg(windows)]
    Model { name: "Chất lượng cực cao", tag: "seedvr2", repo: "kickvn/SeedVR2-3B-ONNX", files: &[("vae_enc.onnx", 137_423_992), ("vae_dec.onnx", 216_499_803), ("dit.onnx", 2_590_059), ("dit.onnx.data", 6_665_389_336)] },
];

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Res {
    Scale(u32),
    Edge(u32),
}

pub const MIN_EDGE: u32 = 512;
// ponytail: chặn cạnh dài 8192 px, RAM đỉnh ~4 GB; cần to hơn thì chia ô cả ảnh đầu ra
pub const MAX_EDGE: u32 = 8192;
pub const PRESETS: [(&str, Res); 6] = [
    ("×2", Res::Scale(2)),
    ("×3", Res::Scale(3)),
    ("×4", Res::Scale(4)),
    ("2K · 2000 px", Res::Edge(2000)),
    ("3K · 3000 px", Res::Edge(3000)),
    ("4K · 4000 px", Res::Edge(4000)),
];

impl Res {
    pub fn tag(self) -> String {
        match self {
            Res::Scale(k) => format!("x{k}"),
            Res::Edge(e) if e % 1000 == 0 => format!("{}k", e / 1000),
            Res::Edge(e) => format!("{e}px"),
        }
    }
    /// x2..x4, 2k..8k, hoặc số px cạnh dài
    pub fn parse(s: &str) -> Option<Res> {
        let s = s.trim().to_lowercase().replace('×', "x");
        if let Some(k) = s.strip_prefix('x') {
            return k.parse().ok().filter(|k| (2..=4).contains(k)).map(Res::Scale);
        }
        let e = match s.strip_suffix('k') {
            Some(k) => k.trim().parse::<u32>().ok()?.saturating_mul(1000),
            None => s.trim_end_matches("px").trim().parse().ok()?,
        };
        Some(Res::Edge(e.clamp(MIN_EDGE, MAX_EDGE)))
    }
}
pub const FORMATS: [&str; 2] = ["png", "jpg"];
pub const EXTS: [&str; 7] = ["png", "jpg", "jpeg", "webp", "bmp", "tif", "tiff"];

fn is_image(p: &Path) -> bool {
    p.is_file() && p.extension().is_some_and(|e| EXTS.contains(&e.to_string_lossy().to_lowercase().as_str()))
}

/// File ảnh + ảnh trong thư mục (1 cấp)
pub fn collect(paths: impl IntoIterator<Item = PathBuf>) -> Vec<PathBuf> {
    let mut out = vec![];
    for p in paths {
        if p.is_dir() {
            let mut inner: Vec<PathBuf> = std::fs::read_dir(&p).into_iter().flatten().flatten().map(|e| e.path()).filter(|p| is_image(p)).collect();
            inner.sort();
            out.extend(inner);
        } else if is_image(&p) {
            out.push(p);
        }
    }
    out
}

pub fn models_dir() -> PathBuf {
    dirs::data_local_dir().unwrap_or_else(|| PathBuf::from(".")).join("kickscale").join("models")
}

impl Model {
    fn local(&self, f: &str) -> PathBuf {
        models_dir().join(self.tag).join(f.rsplit('/').next().unwrap_or(f))
    }
    pub fn ready(&self) -> bool {
        self.files.iter().all(|(f, n)| std::fs::metadata(self.local(f)).is_ok_and(|m| m.len() == *n))
    }
    pub fn size(&self) -> u64 {
        self.files.iter().map(|f| f.1).sum()
    }
}

/// Kích thước đích giữ tỉ lệ, cạnh dài không quá MAX_EDGE
pub fn target(w: u32, h: u32, res: Res) -> (u32, u32) {
    let long = match res {
        Res::Scale(k) => w.max(h).saturating_mul(k),
        Res::Edge(e) => e,
    };
    let s = long.min(MAX_EDGE) as f64 / w.max(h) as f64;
    (((w as f64 * s).round() as u32).max(1), ((h as f64 * s).round() as u32).max(1))
}

#[derive(Clone)]
pub enum Status {
    Wait,
    Download(f32),
    Work(f32),
    Done(PathBuf),
    Err(String),
}

pub enum Msg {
    Item(usize, Status),
    Finished,
}

pub struct Job {
    pub items: Vec<(usize, PathBuf)>,
    pub model: usize,
    pub res: Res,
    pub format: usize,
    pub out: Option<PathBuf>,
}

pub const CANCELLED: &str = "Đã dừng";

pub fn spawn(job: Job, tx: Sender<Msg>, cancel: Arc<AtomicBool>, wake: impl Fn() + Send + 'static) {
    std::thread::spawn(move || {
        let send = |m: Msg| {
            tx.send(m).ok();
            wake();
        };
        let m = &MODELS[job.model];
        if !m.ready() {
            let first = job.items[0].0;
            if let Err(e) = download(m, &cancel, &mut |p| send(Msg::Item(first, Status::Download(p)))) {
                for (i, _) in &job.items {
                    send(Msg::Item(*i, if cancel.load(Relaxed) { Status::Wait } else { Status::Err(format!("Tải model lỗi: {e}")) }));
                }
                return send(Msg::Finished);
            }
        }
        let mut cache = None;
        for (i, path) in &job.items {
            if cancel.load(Relaxed) {
                send(Msg::Item(*i, Status::Wait));
                continue;
            }
            send(Msg::Item(*i, Status::Work(0.0)));
            let r = process(path, &job, &mut cache, &cancel, &mut |p| send(Msg::Item(*i, Status::Work(p))));
            send(Msg::Item(*i, match r {
                Ok(p) => Status::Done(p),
                Err(_) if cancel.load(Relaxed) => Status::Wait,
                Err(e) => Status::Err(format!("{e:#}")),
            }));
        }
        send(Msg::Finished);
    });
}

fn download(m: &Model, cancel: &AtomicBool, prog: &mut dyn FnMut(f32)) -> Result<()> {
    let total = m.size() as f32;
    let mut done = 0u64;
    let mut buf = vec![0u8; 1 << 20];
    for (f, n) in m.files {
        let dst = m.local(f);
        if std::fs::metadata(&dst).is_ok_and(|x| x.len() == *n) {
            done += n;
            continue;
        }
        std::fs::create_dir_all(dst.parent().unwrap())?;
        let part = PathBuf::from(format!("{}.part", dst.display()));
        let mut have = std::fs::metadata(&part).map(|x| x.len()).unwrap_or(0);
        if have > *n {
            std::fs::remove_file(&part)?;
            have = 0;
        }
        if have < *n {
            let mut req = ureq::get(format!("https://huggingface.co/{}/resolve/main/{f}", m.repo));
            if have > 0 {
                req = req.header("Range", format!("bytes={have}-"));
            }
            let resp = req.call()?;
            if resp.status() != 206 {
                have = 0;
            }
            let mut file = std::fs::OpenOptions::new().create(true).write(true).append(have > 0).truncate(have == 0).open(&part)?;
            let mut rd = resp.into_body().into_reader();
            loop {
                if cancel.load(Relaxed) {
                    bail!(CANCELLED);
                }
                let k = rd.read(&mut buf)?;
                if k == 0 {
                    break;
                }
                file.write_all(&buf[..k])?;
                have += k as u64;
                prog((done + have) as f32 / total);
            }
        }
        if have != *n {
            bail!("{f} tải thiếu ({have}/{n} byte)");
        }
        std::fs::rename(&part, &dst)?;
        done += n;
    }
    Ok(())
}

fn ok<V, R>(r: std::result::Result<V, ort::Error<R>>) -> Result<V> {
    r.map_err(|e| anyhow::anyhow!(e.to_string()))
}

fn session(path: &Path) -> Result<Session> {
    static ENV: std::sync::OnceLock<ort::environment::Environment> = std::sync::OnceLock::new();
    if ENV.get().is_none() {
        #[cfg(target_os = "macos")]
        let i = ort::init_from(std::env::current_exe()?.with_file_name("../Frameworks/libonnxruntime.dylib")).map_err(|e| anyhow::anyhow!(e.to_string()))?;
        #[cfg(not(target_os = "macos"))]
        let i = ort::init();
        let e = ok(i.with_name("kickscale").build())?;
        ENV.get_or_init(|| e);
    }
    let b = ok(Session::builder(ENV.get().unwrap()))?;
    #[cfg(windows)]
    let b = ok(ok(ok(b.with_execution_providers([ort::ep::DirectML::default().build()]))?.with_memory_pattern(false))?.with_parallel_execution(false))?;
    #[cfg(target_os = "macos")]
    let b = ok(b.with_execution_providers([ort::ep::CoreML::default().build()]))?;
    let mut b = b;
    ok(b.commit_from_file(path))
}

/// Chạy model, ép kiểu đầu vào theo graph; trả (shape, dữ liệu) của đầu ra đầu
fn infer(s: &mut Session, feeds: Vec<(&str, Vec<usize>, Vec<f32>)>) -> Result<(Vec<usize>, Vec<f32>)> {
    let ty = |n: &str| s.inputs().iter().find(|i| i.name() == n).and_then(|i| i.dtype().tensor_type());
    let mut vals: Vec<(Cow<str>, SessionInputValue)> = vec![];
    for (name, shape, v) in feeds {
        let val: SessionInputValue = match ty(name) {
            Some(T::Float16) => Tensor::from_array((shape, v.iter().map(|&x| f16::from_f32(x)).collect::<Vec<_>>()))?.into(),
            Some(T::Int64) => Tensor::from_array((shape, v.iter().map(|&x| x as i64).collect::<Vec<_>>()))?.into(),
            Some(T::Int32) => Tensor::from_array((shape, v.iter().map(|&x| x as i32).collect::<Vec<_>>()))?.into(),
            _ => Tensor::from_array((shape, v))?.into(),
        };
        vals.push((name.into(), val));
    }
    let out = s.run(vals)?;
    let o = &out[0];
    let data = match o.dtype().tensor_type() {
        Some(T::Float16) => o.try_extract_tensor::<f16>()?.1.iter().map(|x| x.to_f32()).collect(),
        _ => o.try_extract_tensor::<f32>()?.1.to_vec(),
    };
    let shape = o.dtype().tensor_shape().map(|s| s.iter().map(|&d| d as usize).collect()).unwrap_or_default();
    Ok((shape, data))
}

fn process(path: &Path, job: &Job, cache: &mut Option<Session>, cancel: &AtomicBool, prog: &mut dyn FnMut(f32)) -> Result<PathBuf> {
    let m = &MODELS[job.model];
    let mut dec = image::ImageReader::open(path)?.with_guessed_format()?.into_decoder()?;
    let o = image::ImageDecoder::orientation(&mut dec)?;
    let mut img = image::DynamicImage::from_decoder(dec)?;
    img.apply_orientation(o);
    let img = img.to_rgb32f();
    let (tw, th) = target(img.width(), img.height(), job.res);
    let out = if m.tag == "seedvr2" {
        seedvr(&models_dir().join(m.tag), img, tw, th, cancel, prog)?
    } else {
        if cache.is_none() {
            *cache = Some(session(&m.local(m.files[0].0))?);
        }
        ultrasharp(cache.as_mut().unwrap(), img, tw, th, cancel, prog)?
    };
    let dir = job.out.clone().unwrap_or_else(|| path.parent().map(Path::to_path_buf).unwrap_or_default());
    std::fs::create_dir_all(&dir)?;
    let stem = path.file_stem().unwrap_or_default().to_string_lossy();
    let dst = dir.join(format!("{stem}_{}_{}.{}", m.tag, job.res.tag(), FORMATS[job.format]));
    let rgb = image::RgbImage::from_fn(out.width(), out.height(), |x, y| image::Rgb(out.get_pixel(x, y).0.map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)));
    if job.format == 1 {
        image::codecs::jpeg::JpegEncoder::new_with_quality(std::io::BufWriter::new(std::fs::File::create(&dst)?), 95).encode_image(&rgb)?;
    } else {
        rgb.save(&dst)?;
    }
    Ok(dst)
}

fn to_chw(img: &Rgb32FImage) -> Vec<f32> {
    let n = (img.width() * img.height()) as usize;
    let mut v = vec![0f32; 3 * n];
    for (i, p) in img.pixels().enumerate() {
        for c in 0..3 {
            v[c * n + i] = p.0[c];
        }
    }
    v
}

fn from_chw(v: &[f32], w: u32, h: u32) -> Rgb32FImage {
    let n = (w * h) as usize;
    Rgb32FImage::from_fn(w, h, |x, y| {
        let i = (y * w + x) as usize;
        image::Rgb([v[i], v[n + i], v[2 * n + i]])
    })
}

fn resize(img: Rgb32FImage, w: u32, h: u32, f: FilterType) -> Rgb32FImage {
    if img.dimensions() == (w, h) { img } else { image::imageops::resize(&img, w, h, f) }
}

fn ultrasharp(s: &mut Session, mut img: Rgb32FImage, tw: u32, th: u32, cancel: &AtomicBool, prog: &mut dyn FnMut(f32)) -> Result<Rgb32FImage> {
    let long = tw.max(th) as f64;
    let src = img.width().max(img.height()) as f64;
    // ponytail: ảnh nguồn to hơn nửa đích thì thu trước, giữ RAM ≤ (2×đích)²
    if src * 4.0 > long * 2.0 {
        let k = long / 2.0 / src;
        img = resize(img.clone(), ((img.width() as f64 * k).round() as u32).max(1), ((img.height() as f64 * k).round() as u32).max(1), FilterType::Lanczos3);
    }
    let mut passes = 1;
    while (img.width().max(img.height()) as f64) * 4f64.powi(passes) < long {
        passes += 1;
    }
    let name = s.inputs()[0].name().to_string();
    for k in 0..passes {
        let (w, h) = (img.width() as usize, img.height() as usize);
        let base = k as f32 / passes as f32;
        let out = tiled(&to_chw(&img), 3, h, w, 256, 32, 1, 4.0, 3, cancel, &mut |p| prog(base + p / passes as f32), &mut |t, th, tw| Ok(infer(s, vec![(&name, vec![1, 3, th, tw], t)])?.1))?;
        img = from_chw(&out, w as u32 * 4, h as u32 * 4);
    }
    Ok(resize(img, tw, th, FilterType::Lanczos3))
}

fn spans(len: usize, tile: usize, ov: usize, align: usize) -> Vec<usize> {
    if len <= tile {
        return vec![0];
    }
    let step = ((tile - ov) / align * align).max(align);
    let mut v: Vec<usize> = (0..).map(|i| i * step).take_while(|s| s + tile < len).collect();
    v.push(len - tile);
    v
}

/// Chia ô có chồng mép, trộn mép tuyến tính. src CHW, trả CHW (oc, h·sc, w·sc)
#[allow(clippy::too_many_arguments)]
fn tiled(src: &[f32], c: usize, h: usize, w: usize, tile: usize, ov: usize, align: usize, sc: f64, oc: usize, cancel: &AtomicBool, prog: &mut dyn FnMut(f32), f: &mut dyn FnMut(Vec<f32>, usize, usize) -> Result<Vec<f32>>) -> Result<Vec<f32>> {
    let s = |x: usize| (x as f64 * sc).round() as usize;
    let (oh, ow) = (s(h), s(w));
    let mut acc = vec![0f32; oc * oh * ow];
    let mut wsum = vec![0f32; oh * ow];
    let (ys, xs) = (spans(h, tile, ov, align), spans(w, tile, ov, align));
    let (th, tw) = (tile.min(h), tile.min(w));
    let (ty, tx) = (s(th), s(tw));
    let o = s(ov).max(1) as f32;
    let ramp = |i: usize, n: usize, lo: bool, hi: bool| {
        let mut v = 1f32;
        if lo {
            v = v.min((i as f32 + 0.5) / o);
        }
        if hi {
            v = v.min(((n - i) as f32 - 0.5) / o);
        }
        v
    };
    let total = ys.len() * xs.len();
    for (k, (y0, x0)) in ys.iter().flat_map(|&y| xs.iter().map(move |&x| (y, x))).enumerate() {
        if cancel.load(Relaxed) {
            bail!(CANCELLED);
        }
        let mut t = vec![0f32; c * th * tw];
        for ch in 0..c {
            for y in 0..th {
                let a = ch * h * w + (y0 + y) * w + x0;
                t[(ch * th + y) * tw..][..tw].copy_from_slice(&src[a..a + tw]);
            }
        }
        let out = f(t, th, tw)?;
        if out.len() != oc * ty * tx {
            bail!("model trả về {} giá trị, cần {}", out.len(), oc * ty * tx);
        }
        let (oy, ox) = (s(y0), s(x0));
        for y in 0..ty {
            let wy = ramp(y, ty, y0 > 0, y0 + th < h);
            for x in 0..tx {
                let wt = wy * ramp(x, tx, x0 > 0, x0 + tw < w);
                let d = (oy + y) * ow + ox + x;
                wsum[d] += wt;
                for ch in 0..oc {
                    acc[ch * oh * ow + d] += out[(ch * ty + y) * tx + x] * wt;
                }
            }
        }
        prog((k + 1) as f32 / total as f32);
    }
    for ch in 0..oc {
        for (a, w) in acc[ch * oh * ow..][..oh * ow].iter_mut().zip(&wsum) {
            *a /= w;
        }
    }
    Ok(acc)
}

const SCALE: f32 = 0.9152;
const TXT_LEN: usize = 58;

struct Rng(u64);

impl Rng {
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }
    fn normal(&mut self) -> f32 {
        let u = self.uniform().max(1e-12);
        ((-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * self.uniform()).cos()) as f32
    }
}

/// make_720Pwindows_bysize / make_shifted_720Pwindows_bysize của SeedVR2
fn windows(t: usize, h: usize, w: usize, shifted: bool) -> Vec<[usize; 6]> {
    let scale = (3600.0 / (h * w) as f64).sqrt();
    let wh = ((h as f64 * scale).round_ties_even() / 3.0).ceil() as usize;
    let ww = ((w as f64 * scale).round_ties_even() / 3.0).ceil() as usize;
    let wt = (t.min(30) as f64 / 4.0).ceil() as usize;
    let axis = |size: usize, n: usize| -> Vec<(usize, usize)> {
        let s = if shifted && n < size { 0.5 } else { 0.0 };
        let count = if !shifted { size.div_ceil(n) } else if s > 0.0 { ((size as f64 - s) / n as f64).ceil() as usize + 1 } else { 1 };
        (0..count)
            .map(|i| ((((i as f64 - s) * n as f64) as i64).max(0) as usize, ((((i as f64 - s + 1.0) * n as f64) as i64).max(0) as usize).min(size)))
            .collect()
    };
    let (at, ah, aw) = (axis(t, wt), axis(h, wh), axis(w, ww));
    let mut out = vec![];
    for &(w0, w1) in &aw {
        for &(h0, h1) in &ah {
            for &(t0, t1) in &at {
                if t1 > t0 && h1 > h0 && w1 > w0 {
                    out.push([t0, t1, h0, h1, w0, w1]);
                }
            }
        }
    }
    out
}

/// Đầu vào DiT cho 1 kiểu cửa sổ: idx, mask, inv, cos, sin
fn window_inputs(t: usize, h: usize, w: usize, shifted: bool, m: usize) -> Vec<(String, Vec<usize>, Vec<f32>)> {
    let wins = windows(t, h, w, shifted);
    let s = wins.iter().map(|[t0, t1, h0, h1, w0, w1]| (t1 - t0) * (h1 - h0) * (w1 - w0)).max().unwrap_or(0);
    let nw = wins.len();
    let mut idx = vec![0f32; nw * s];
    let mut mask = vec![0f32; nw * (s + TXT_LEN)];
    let mut inv = vec![0f32; t * h * w];
    let mut cos = vec![1f32; nw * s * 63];
    let mut sin = vec![0f32; nw * s * 63];
    let freq: Vec<f32> = (0..21).map(|i| 1.0 / 10000f32.powf((2 * i) as f32 / 42.0)).collect();
    for (k, &[t0, t1, h0, h1, w0, w1]) in wins.iter().enumerate() {
        mask[k * (s + TXT_LEN) + s..][..TXT_LEN].fill(1.0);
        let mut j = 0;
        for tt in t0..t1 {
            for hh in h0..h1 {
                for ww in w0..w1 {
                    let tok = tt * h * w + hh * w + ww;
                    let at = k * s + j;
                    idx[at] = tok as f32;
                    mask[k * (s + TXT_LEN) + j] = 1.0;
                    inv[tok] = at as f32;
                    let pos = [(tt - t0 + TXT_LEN) as f32, (hh - h0) as f32, (ww - w0) as f32];
                    for (a, p) in pos.iter().enumerate() {
                        for (i, f) in freq.iter().enumerate() {
                            let ang = p * f;
                            cos[at * 63 + a * 21 + i] = ang.cos();
                            sin[at * 63 + a * 21 + i] = ang.sin();
                        }
                    }
                    j += 1;
                }
            }
        }
    }
    vec![
        (format!("idx{m}"), vec![nw, s], idx),
        (format!("mask{m}"), vec![nw, s + TXT_LEN], mask),
        (format!("inv{m}"), vec![t * h * w], inv),
        (format!("cos{m}"), vec![nw, s, 63], cos),
        (format!("sin{m}"), vec![nw, s, 63], sin),
    ]
}

/// Tần số thấp của wavelet_reconstruction (color fix SeedVR2): 5 lớp blur giãn 1..16
fn blur5(v: &[f32], h: usize, w: usize) -> Vec<f32> {
    let mut a = v.to_vec();
    let mut b = vec![0f32; h * w];
    for l in 0..5 {
        let d = 1 << l;
        for y in 0..h {
            let r = y * w;
            for x in 0..w {
                b[r + x] = (a[r + x.saturating_sub(d)] + 2.0 * a[r + x] + a[r + (x + d).min(w - 1)]) * 0.25;
            }
        }
        for y in 0..h {
            let (u, dn) = (y.saturating_sub(d) * w, (y + d).min(h - 1) * w);
            for x in 0..w {
                a[y * w + x] = (b[u + x] + 2.0 * b[y * w + x] + b[dn + x]) * 0.25;
            }
        }
    }
    a
}

fn is_oom(e: &anyhow::Error) -> bool {
    let s = format!("{e:#}").to_lowercase();
    s.contains("8007000e") || s.contains("out of memory") || s.contains("not enough memory")
}

/// Hết VRAM thì chia đôi ô, chạy lại
fn shrink<V>(mut tile: usize, min: usize, mut f: impl FnMut(usize) -> Result<V>) -> Result<V> {
    loop {
        match f(tile) {
            Err(e) if tile > min && is_oom(&e) => tile /= 2,
            r => return r,
        }
    }
}

/// Chạy f ở luồng khác, thanh tiến độ bò dần từ a về phía b
fn creep<T: Send>(prog: &mut dyn FnMut(f32), a: f32, b: f32, secs: f32, f: impl FnOnce() -> T + Send) -> T {
    std::thread::scope(|s| {
        let h = s.spawn(f);
        let t0 = std::time::Instant::now();
        while !h.is_finished() {
            prog(a + (b - a) * (1.0 - (-t0.elapsed().as_secs_f32() / secs).exp()));
            std::thread::sleep(std::time::Duration::from_millis(200));
        }
        h.join().unwrap()
    })
}

/// SeedVR2 1 bước cho 1 ảnh (VAE 1 khung, kickvn/SeedVR2-3B-ONNX), VAE chia ô
fn seedvr(dir: &Path, img: Rgb32FImage, tw: u32, th: u32, cancel: &AtomicBool, prog: &mut dyn FnMut(f32)) -> Result<Rgb32FImage> {
    let r16 = |v: u32| ((v + 8) / 16 * 16).max(16);
    let (bw, bh) = (r16(tw), r16(th));
    let img = resize(img, bw, bh, FilterType::CatmullRom);
    let x: Vec<f32> = to_chw(&img).iter().map(|v| v * 2.0 - 1.0).collect();
    let (bw, bh) = (bw as usize, bh as usize);

    let mom = shrink(512, 128, |tile| {
        let mut enc = session(&dir.join("vae_enc.onnx"))?;
        tiled(&x, 3, bh, bw, tile, tile / 8, 16, 0.125, 32, cancel, &mut |p| prog(p * 0.2), &mut |t, th, tw| Ok(infer(&mut enc, vec![("x", vec![1, 3, th, tw], t)])?.1))
    })?;

    let (h, w) = (bh / 8, bw / 8);
    let n = h * w;
    let mut rng = Rng(666);
    let mut vid = vec![0f32; n * 33];
    let mut noise = vec![0f32; n * 16];
    for c in 0..16 {
        for p in 0..n {
            let lv = mom[(16 + c) * n + p].clamp(-30.0, 20.0);
            vid[p * 33 + 16 + c] = (mom[c * n + p] + (0.5 * lv).exp() * rng.normal()) * SCALE;
        }
    }
    for p in 0..n {
        for c in 0..16 {
            noise[p * 16 + c] = rng.normal();
            vid[p * 33 + c] = noise[p * 16 + c];
        }
        vid[p * 33 + 32] = 1.0;
    }
    if cancel.load(Relaxed) {
        bail!(CANCELLED);
    }
    prog(0.2);
    let mut feeds: Vec<(String, Vec<usize>, Vec<f32>)> = vec![("vid".into(), vec![1, h, w, 33], vid)];
    feeds.extend(window_inputs(1, h / 2, w / 2, false, 0));
    feeds.extend(window_inputs(1, h / 2, w / 2, true, 1));
    // nạp 6,7 GB + chạy DiT ~15-25 s, không có tiến độ thật
    let v = creep(prog, 0.2, 0.6, 12.0, || {
        let mut dit = session(&dir.join("dit.onnx"))?;
        infer(&mut dit, feeds.iter().map(|(a, b, c)| (a.as_str(), b.clone(), c.clone())).collect())
    }).map_err(|e| if is_oom(&e) { anyhow::anyhow!("Không đủ VRAM cho ảnh này, chọn độ phân giải nhỏ hơn") } else { e })?.1;
    drop(feeds);
    if cancel.load(Relaxed) {
        bail!(CANCELLED);
    }
    prog(0.6);

    let mut z = vec![0f32; 16 * n];
    for p in 0..n {
        for c in 0..16 {
            z[c * n + p] = (noise[p * 16 + c] - v[p * 16 + c]) / SCALE;
        }
    }
    let y = shrink(32, 8, |tile| {
        let mut dec = session(&dir.join("vae_dec.onnx"))?;
        tiled(&z, 16, h, w, tile, tile / 4, 2, 8.0, 3, cancel, &mut |p| prog(0.6 + p * 0.4), &mut |t, th, tw| Ok(infer(&mut dec, vec![("z", vec![1, 16, th, tw], t)])?.1))
    })?;
    let hw = bh * bw;
    let mut y = y;
    for c in 0..3 {
        let (lo_y, lo_x) = (blur5(&y[c * hw..][..hw], bh, bw), blur5(&x[c * hw..][..hw], bh, bw));
        for i in 0..hw {
            y[c * hw + i] += lo_x[i] - lo_y[i];
        }
    }
    let y: Vec<f32> = y.iter().map(|v| v.clamp(-1.0, 1.0) * 0.5 + 0.5).collect();
    Ok(resize(from_chw(&y, bw as u32, bh as u32), tw, th, FilterType::Lanczos3))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_cover_grid() {
        for (h, w) in [(16, 16), (24, 40), (135, 240), (1, 1)] {
            for shifted in [false, true] {
                let mut seen = vec![0; h * w];
                for [_, _, h0, h1, w0, w1] in windows(1, h, w, shifted) {
                    for y in h0..h1 {
                        for x in w0..w1 {
                            seen[y * w + x] += 1;
                        }
                    }
                }
                assert!(seen.iter().all(|&c| c == 1), "{h}x{w} {shifted}");
            }
        }
    }

    #[test]
    fn tiled_identity() {
        let (h, w) = (300, 517);
        let src: Vec<f32> = (0..3 * h * w).map(|i| (i % 97) as f32).collect();
        let out = tiled(&src, 3, h, w, 128, 16, 1, 1.0, 3, &AtomicBool::new(false), &mut |_| {}, &mut |t, _, _| Ok(t)).unwrap();
        assert!(out.iter().zip(&src).all(|(a, b)| (a - b).abs() < 1e-3));
    }

    #[test]
    fn target_sizes() {
        assert_eq!(target(2048, 2048, Res::Edge(3000)), (3000, 3000));
        assert_eq!(target(1000, 500, Res::Scale(3)), (3000, 1500));
        assert_eq!(target(4000, 2000, Res::Scale(4)), (8192, 4096));
        assert_eq!(Res::parse("10k"), Some(Res::Edge(MAX_EDGE)));
        assert_eq!(Res::parse("×3"), Some(Res::Scale(3)));
        assert_eq!(Res::parse("3500"), Some(Res::Edge(3500)));
        assert_eq!(Res::parse("x9"), None);
        assert_eq!(Res::Edge(3500).tag(), "3500px");
    }
}
