use crate::theme::*;
use crate::ui::{self, Kind};
use eframe::egui::*;
use serde_json::Value;
use std::sync::mpsc;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");
const API: &str = "https://api.github.com/repos/sonbeat/kickscale/releases/latest";
#[cfg(not(windows))]
const PAGE: &str = "https://sonbeat.github.io/kickscale/";
const GO: &str = if cfg!(windows) { "Cập nhật" } else { "Tải bản mới" };

#[derive(Clone, Debug, PartialEq)]
pub struct Release {
    version: String,
    notes: String,
}

#[derive(PartialEq)]
enum Check {
    Idle,
    Busy,
    Latest,
    Error,
}

type Found = (Result<Option<Release>, String>, bool);

#[cfg_attr(not(windows), allow(dead_code))]
enum Get {
    Progress(f32),
    Done,
    Fail,
}

/// Báo bản mới từ GitHub Releases. Windows tự tải bộ cài rồi cài ngầm, Mac mở trang tải
pub struct Updater {
    found: Option<Release>,
    open: bool,
    check: Check,
    tx: mpsc::Sender<Found>,
    rx: mpsc::Receiver<Found>,
    get: Option<mpsc::Receiver<Get>>,
    pct: Option<f32>,
    fail: bool,
}

/// Tải bộ cài của bản v về thư mục tạm
#[cfg(windows)]
fn fetch(v: &str, tx: &mpsc::Sender<Get>, ctx: &Context) -> Result<std::path::PathBuf, Box<dyn std::error::Error>> {
    use std::io::{Read, Write};
    let r = ureq::get(format!("https://github.com/sonbeat/kickscale/releases/download/v{v}/kickscale-setup.exe")).header("User-Agent", "kickscale").call()?;
    let total = r.headers().get("content-length").and_then(|x| x.to_str().ok()?.parse::<f32>().ok()).unwrap_or(0.0);
    let path = std::env::temp_dir().join("kickscale-setup.exe");
    let mut f = std::fs::File::create(&path)?;
    let (mut rd, mut buf, mut n) = (r.into_body().into_reader(), vec![0u8; 1 << 16], 0.0);
    loop {
        let k = rd.read(&mut buf)?;
        if k == 0 {
            break;
        }
        f.write_all(&buf[..k])?;
        n += k as f32;
        if total > 0.0 {
            tx.send(Get::Progress(n / total)).ok();
            ctx.request_repaint();
        }
    }
    if total > 0.0 && n < total {
        return Err("tải thiếu".into());
    }
    Ok(path)
}

fn ver(s: &str) -> Vec<u64> {
    s.trim_start_matches('v').split('.').map_while(|x| x.parse().ok()).collect()
}

fn parse(r: &Value, current: &str) -> Option<Release> {
    let tag = r["tag_name"].as_str()?;
    (ver(tag) > ver(current)).then(|| Release { version: tag.trim_start_matches('v').into(), notes: r["body"].as_str().unwrap_or("").trim().into() })
}

fn latest() -> Result<Option<Release>, String> {
    match ureq::get(API).header("User-Agent", "kickscale").call() {
        Ok(r) => {
            let v: Value = serde_json::from_str(&r.into_body().read_to_string().map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
            Ok(parse(&v, VERSION))
        }
        Err(ureq::Error::StatusCode(404)) => Ok(None),
        Err(e) => Err(e.to_string()),
    }
}

/// Ghi chú phát hành (markdown đơn giản) → (gạch đầu dòng?, chữ)
fn notes(text: &str) -> Vec<(bool, String)> {
    text.lines()
        .map(|l| l.replace("**", "").replace('`', "").trim_start_matches('#').trim().to_string())
        .filter(|l| !l.is_empty())
        .map(|l| match l.strip_prefix(['-', '*', '•']) {
            Some(r) if r.starts_with(' ') => (true, r.trim().to_string()),
            _ => (false, l),
        })
        .collect()
}

fn link(ui: &mut Ui, t: &str) -> Response {
    let r = ui.add(Label::new(RichText::new(t).font(regular(13.5)).color(pal().accent_soft)).sense(Sense::click()));
    if r.hovered() {
        ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
    }
    r
}

impl Updater {
    pub fn new() -> Self {
        let (tx, rx) = mpsc::channel();
        Updater { found: None, open: false, check: Check::Idle, tx, rx, get: None, pct: None, fail: false }
    }

    /// Bấm cập nhật; true = đóng hộp thoại
    #[cfg(not(windows))]
    fn start(&mut self, ctx: &Context, _v: &str) -> bool {
        ctx.open_url(OpenUrl::new_tab(PAGE));
        true
    }

    #[cfg(windows)]
    fn start(&mut self, ctx: &Context, v: &str) -> bool {
        let (tx, rx) = mpsc::channel();
        (self.get, self.pct, self.fail) = (Some(rx), Some(0.0), false);
        let (v, ctx) = (v.to_string(), ctx.clone());
        std::thread::spawn(move || {
            let ok = fetch(&v, &tx, &ctx).ok().and_then(|p| std::process::Command::new(p).args(["/SILENT", "/SP-", "/SUPPRESSMSGBOXES", "/NORESTART", "/CLOSEAPPLICATIONS"]).spawn().ok());
            tx.send(if ok.is_some() { Get::Done } else { Get::Fail }).ok();
            ctx.request_repaint();
        });
        false
    }

    /// auto = lúc mở app: bản đã bấm "Để sau" thì không tự hiện lại
    pub fn check(&mut self, ctx: &Context, auto: bool) {
        if !auto {
            self.check = Check::Busy;
        }
        let (tx, ctx) = (self.tx.clone(), ctx.clone());
        std::thread::spawn(move || {
            tx.send((latest(), auto)).ok();
            ctx.request_repaint();
        });
    }

    pub fn poll(&mut self, seen: &str) {
        while let Ok((r, auto)) = self.rx.try_recv() {
            let found = r.as_ref().ok().cloned().flatten();
            if found.as_ref().is_some_and(|u| !auto || u.version != seen) {
                self.open = true;
            }
            if !auto {
                self.check = match (&r, &found) {
                    (Err(_), _) => Check::Error,
                    (_, None) => Check::Latest,
                    _ => Check::Idle,
                };
            }
            if r.is_ok() {
                self.found = found;
            }
        }
    }

    pub fn modal(&mut self, ctx: &Context, seen: &mut String) {
        let Some(u) = self.found.clone().filter(|_| self.open) else { return };
        while let Some(m) = self.get.as_ref().and_then(|r| r.try_recv().ok()) {
            match m {
                Get::Progress(p) => self.pct = Some(p.min(1.0)),
                // bộ cài chạy ngầm, đóng app để thay file
                Get::Done => ctx.send_viewport_cmd(ViewportCommand::Close),
                Get::Fail => (self.pct, self.fail, self.get) = (None, true, None),
            }
        }
        let (mut close, mut go) = (false, false);
        let frame = Frame::new().fill(pal().surface).stroke(Stroke::new(1.0, pal().outline)).corner_radius(12).inner_margin(Margin::same(24));
        let r = Modal::new(Id::unique("update")).backdrop_color(Color32::from_black_alpha(150)).frame(frame).show(ctx, |ui| {
            ui.set_width(400.0);
            ui.label(RichText::new(format!("Có bản mới {}", u.version)).font(semibold(20.0)).color(pal().text));
            ui.label(RichText::new(format!("Bạn đang dùng bản {VERSION}")).font(regular(14.0)).color(pal().muted));
            ui.add_space(16.0);
            ui.label(RichText::new("CÓ GÌ MỚI").font(medium(12.0)).color(pal().text_soft));
            ui.add_space(6.0);
            ScrollArea::vertical().max_height(200.0).show(ui, |ui| {
                let n = notes(&u.notes);
                if n.is_empty() {
                    ui.label(RichText::new("Sửa lỗi và cải thiện.").font(regular(14.0)).color(pal().text));
                }
                for (bullet, t) in n {
                    ui.horizontal_top(|ui| {
                        if bullet {
                            ui.label(RichText::new("•").font(regular(14.0)).color(pal().accent));
                        }
                        ui.add(Label::new(RichText::new(t).font(regular(14.0)).color(pal().text)).wrap());
                    });
                }
            });
            ui.add_space(20.0);
            if let Some(p) = self.pct {
                let (bar, _) = ui.allocate_exact_size(vec2(ui.available_width(), 6.0), Sense::hover());
                ui.painter().rect_filled(bar, 3, pal().field);
                ui.painter().rect_filled(Rect::from_min_size(bar.min, vec2(bar.width() * p, bar.height())), 3, pal().accent);
                ui.add_space(8.0);
                ui.label(RichText::new(format!("Đang tải bản mới {:.0}%", p * 100.0)).font(regular(13.5)).color(pal().muted));
                return;
            }
            if self.fail {
                ui.label(RichText::new("Tải không được, xem lại mạng rồi thử lại").font(regular(13.5)).color(pal().danger));
                ui.add_space(10.0);
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ui::button_w(ui, if self.fail { "Thử lại" } else { GO }, Kind::Primary, 140.0).clicked() {
                    go = true;
                }
                if ui::button(ui, "Để sau", Kind::Ghost).clicked() {
                    close = true;
                }
            });
        });
        if go && self.start(ctx, &u.version) {
            close = true;
        }
        if (close || r.should_close()) && self.pct.is_none() {
            *seen = u.version;
            self.open = false;
        }
    }

    /// Dòng "Phiên bản · Kiểm tra cập nhật" trong Cài đặt
    pub fn row(&mut self, ui: &mut Ui) {
        let ctx = ui.ctx().clone();
        ui.horizontal(|ui| {
            let muted = |t: &str| RichText::new(t).font(regular(13.5)).color(pal().muted);
            ui.label(muted(&format!("Phiên bản {VERSION}")));
            ui.label(muted("·"));
            if let Some(v) = self.found.as_ref().map(|u| u.version.clone()) {
                if link(ui, &format!("Có bản mới {v}")).clicked() {
                    self.open = true;
                }
                return;
            }
            let busy = self.check == Check::Busy;
            if link(ui, if busy { "Đang kiểm tra…" } else { "Kiểm tra cập nhật" }).clicked() && !busy {
                self.check(&ctx, false);
            }
            let (t, c) = match self.check {
                Check::Latest => ("Đang là bản mới nhất", pal().ok),
                Check::Error => ("Không kiểm tra được, xem lại mạng", pal().danger),
                _ => return,
            };
            ui.label(RichText::new(t).font(regular(13.5)).color(c));
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn releases() {
        assert!(ver("v0.10.0") > ver("0.9.9") && ver("0.2") > ver("0.1.9"));
        let j = |tag: &str| serde_json::json!({ "tag_name": tag, "body": " - Thêm SeedVR2\n" });
        assert_eq!(parse(&j("v0.1.0"), "0.1.0"), None);
        assert_eq!(parse(&j("v0.2.0"), "0.1.0").map(|r| r.version), Some("0.2.0".into()));
        assert_eq!(notes("## Có gì **mới**\n\n- Sửa `lỗi`\n-không gạch"), vec![(false, "Có gì mới".into()), (true, "Sửa lỗi".into()), (false, "-không gạch".into())]);
    }
}
