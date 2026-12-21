#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod engine;
mod mcp;
mod theme;
mod ui;
mod update;

use eframe::egui::*;
use egui_phosphor::regular as icon;
use engine::{MAX_EDGE, MIN_EDGE, MODELS, Msg, PRESETS, Res, Status};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Arc, mpsc};
use theme::*;
use ui::Kind;

#[derive(Serialize, Deserialize)]
#[serde(default)]
struct Prefs {
    out_dir: String,
    to_source: bool,
    model: usize,
    res: usize,
    custom: u32,
    format: usize,
    update_seen: String,
}

impl Default for Prefs {
    fn default() -> Self {
        Prefs { out_dir: String::new(), to_source: true, model: 0, res: 4, custom: 3000, format: 0, update_seen: String::new() }
    }
}

struct Item {
    path: PathBuf,
    size: Option<(u32, u32)>,
    status: Status,
}

struct App {
    prefs: Prefs,
    out_dir: String,
    to_source: bool,
    items: Vec<Item>,
    rx: Option<mpsc::Receiver<Msg>>,
    cancel: Arc<AtomicBool>,
    settings: bool,
    upd: update::Updater,
    /// file đã xong, lỗi của lượt vừa chạy
    result: Option<(Vec<PathBuf>, Vec<String>)>,
}

fn gb(b: u64) -> String {
    if b >= 1 << 30 { format!("{:.1} GB", b as f64 / (1u64 << 30) as f64) } else { format!("{} MB", b >> 20) }
}

/// Mở file bằng app mặc định
fn open(p: &Path) {
    #[cfg(windows)]
    let _ = std::process::Command::new("explorer").arg(p).spawn();
    #[cfg(target_os = "macos")]
    let _ = std::process::Command::new("open").arg(p).spawn();
    #[cfg(all(unix, not(target_os = "macos")))]
    let _ = std::process::Command::new("xdg-open").arg(p).spawn();
}

fn reveal(p: &Path) {
    #[cfg(windows)]
    let _ = std::process::Command::new("explorer").arg(if p.is_file() { format!("/select,{}", p.display()) } else { p.display().to_string() }).spawn();
    #[cfg(target_os = "macos")]
    let _ = std::process::Command::new("open").args(if p.is_file() { vec!["-R".into(), p.to_path_buf()] } else { vec![p.to_path_buf()] }).spawn();
    #[cfg(all(unix, not(target_os = "macos")))]
    let _ = std::process::Command::new("xdg-open").arg(if p.is_file() { p.parent().unwrap_or(p) } else { p }).spawn();
}

impl App {
    fn new(cc: &eframe::CreationContext) -> Self {
        install(&cc.egui_ctx);
        let mut prefs: Prefs = cc.storage.and_then(|s| eframe::get_value(s, eframe::APP_KEY)).unwrap_or_default();
        prefs.model = prefs.model.min(MODELS.len() - 1);
        prefs.res = prefs.res.min(PRESETS.len());
        prefs.custom = prefs.custom.clamp(MIN_EDGE, MAX_EDGE);
        let mut app = App { out_dir: prefs.out_dir.clone(), to_source: prefs.to_source, prefs, items: vec![], rx: None, cancel: Arc::default(), settings: std::env::var_os("KICKSCALE_SETTINGS").is_some(), upd: update::Updater::new(), result: None };
        app.upd.check(&cc.egui_ctx, true);
        app.add(std::env::args().skip(1).map(PathBuf::from));
        app
    }

    fn res(&self) -> Res {
        PRESETS.get(self.prefs.res).map_or(Res::Edge(self.prefs.custom), |p| p.1)
    }

    fn running(&self) -> bool {
        self.rx.is_some()
    }

    fn add(&mut self, paths: impl IntoIterator<Item = PathBuf>) {
        for p in engine::collect(paths) {
            if !self.items.iter().any(|i| i.path == p) {
                self.items.push(Item { size: image::image_dimensions(&p).ok(), path: p, status: Status::Wait });
            }
        }
    }

    fn start(&mut self, ctx: &Context) {
        if !self.to_source && self.out_dir.is_empty() {
            self.pick_out();
            if self.out_dir.is_empty() {
                return;
            }
        }
        let all_done = self.items.iter().all(|i| matches!(i.status, Status::Done(_)));
        let items: Vec<(usize, PathBuf)> = self.items.iter().enumerate().filter(|(_, i)| all_done || !matches!(i.status, Status::Done(_))).map(|(k, i)| (k, i.path.clone())).collect();
        if items.is_empty() {
            return;
        }
        for (k, _) in &items {
            self.items[*k].status = Status::Wait;
        }
        let (tx, rx) = mpsc::channel();
        self.rx = Some(rx);
        self.cancel = Arc::default();
        let job = engine::Job { items, model: self.prefs.model, res: self.res(), format: self.prefs.format, out: (!self.to_source).then(|| PathBuf::from(&self.out_dir)) };
        let ctx = ctx.clone();
        engine::spawn(job, tx, self.cancel.clone(), move || ctx.request_repaint());
    }

    fn poll(&mut self) {
        let Some(rx) = &self.rx else { return };
        let mut finished = false;
        while let Ok(m) = rx.try_recv() {
            match m {
                Msg::Item(i, s) => self.items[i].status = s,
                Msg::Finished => finished = true,
            }
        }
        if finished {
            self.rx = None;
            let done: Vec<PathBuf> = self.items.iter().filter_map(|i| if let Status::Done(d) = &i.status { Some(d.clone()) } else { None }).collect();
            let errs: Vec<String> = self.items.iter().filter_map(|i| if let Status::Err(e) = &i.status { Some(e.clone()) } else { None }).filter(|e| e != engine::CANCELLED).collect();
            if !done.is_empty() || !errs.is_empty() {
                self.items.retain(|i| !matches!(i.status, Status::Done(_)));
                self.result = Some((done, errs));
            }
        }
    }

    fn pick_out(&mut self) {
        if let Some(d) = rfd::FileDialog::new().pick_folder() {
            self.out_dir = d.display().to_string();
        }
    }

    fn header(&mut self, ui: &mut Ui) {
        ui.horizontal(|ui| {
            ui.label(RichText::new(if self.settings { "Cài đặt" } else { "KICK Scale" }).font(semibold(20.0)));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ui::icon_button(ui, if self.settings { icon::X } else { icon::GEAR_SIX }, 34.0).clicked() {
                    self.settings = !self.settings;
                }
            });
        });
        ui.add_space(12.0);
    }

    fn drop_zone(&mut self, ui: &mut Ui, h: f32) {
        let (r, resp) = ui.allocate_exact_size(vec2(ui.available_width(), h), Sense::click());
        let hot = resp.hovered() || ui.input(|i| !i.raw.hovered_files.is_empty());
        let p = ui.painter();
        p.rect(r, 12, if hot { pal().accent_bg } else { pal().surface }, Stroke::new(1.0, if hot { pal().accent } else { pal().outline }), StrokeKind::Inside);
        let big = h > 100.0;
        let c = r.center();
        if big {
            p.text(c - vec2(0.0, 22.0), Align2::CENTER_CENTER, icon::IMAGES, regular(36.0), if hot { pal().accent_soft } else { pal().text_soft });
            p.text(c + vec2(0.0, 20.0), Align2::CENTER_CENTER, "Thả ảnh hoặc thư mục vào đây", medium(15.0), pal().text);
            p.text(c + vec2(0.0, 42.0), Align2::CENTER_CENTER, "hoặc bấm để chọn", regular(13.0), pal().muted);
        } else {
            p.text(c, Align2::CENTER_CENTER, format!("{}  Thêm ảnh", icon::PLUS), medium(14.0), if hot { pal().accent_soft } else { pal().text_soft });
        }
        if resp.hovered() {
            ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
        }
        if resp.clicked()
            && let Some(f) = rfd::FileDialog::new().add_filter("Ảnh", &engine::EXTS).pick_files()
        {
            self.add(f);
        }
    }

    fn list(&mut self, ui: &mut Ui) {
        let running = self.running();
        let mut remove = None;
        let res = self.res();
        ScrollArea::vertical().max_height(ui.available_height() - 60.0).auto_shrink([false, true]).show(ui, |ui| {
            for (k, it) in self.items.iter().enumerate() {
                let (r, resp) = ui.allocate_exact_size(vec2(ui.available_width(), 52.0), Sense::click());
                let p = ui.painter();
                let done = if let Status::Done(d) = &it.status { Some(d.clone()) } else { None };
                p.rect_filled(r, 8, if resp.hovered() { pal().hover } else { pal().surface });
                if let Status::Download(f) | Status::Work(f) = it.status {
                    p.rect_filled(Rect::from_min_size(r.min, vec2(r.width() * f.clamp(0.0, 1.0), r.height())), 8, pal().accent_bg);
                }
                let name = it.path.file_name().unwrap_or_default().to_string_lossy();
                let f = medium(14.0);
                p.text(pos2(r.left() + 14.0, r.top() + 17.0), Align2::LEFT_CENTER, fit(p, &name, &f, r.width() - 200.0), f, pal().text);
                let dims = it.size.map(|(w, h)| {
                    let (tw, th) = engine::target(w, h, res);
                    format!("{w}×{h} → {tw}×{th}")
                });
                p.text(pos2(r.left() + 14.0, r.top() + 36.0), Align2::LEFT_CENTER, dims.unwrap_or_default(), regular(13.0), pal().muted);
                let (txt, col) = match &it.status {
                    Status::Wait => ("Chờ".to_string(), pal().muted),
                    Status::Download(f) => (format!("Tải model {:.0}%", f * 100.0), pal().accent_soft),
                    Status::Work(f) => (format!("{:.0}%", f * 100.0), pal().accent_soft),
                    Status::Done(_) => (format!("{}  Xong", icon::CHECK_CIRCLE), pal().ok),
                    Status::Err(_) => (format!("{}  Lỗi", icon::WARNING_CIRCLE), pal().danger),
                };
                let right = if running { r.right() - 14.0 } else { r.right() - 46.0 };
                p.text(pos2(right, r.center().y), Align2::RIGHT_CENTER, txt, medium(13.5), col);
                if !running {
                    let xr = Rect::from_center_size(pos2(r.right() - 24.0, r.center().y), vec2(30.0, 30.0));
                    let x = ui.interact(xr, ui.scope_id().with(("rm", k)), Sense::click());
                    if x.hovered() {
                        p.rect_filled(xr, 6, pal().field);
                    }
                    p.text(xr.center(), Align2::CENTER_CENTER, icon::X, regular(15.0), if x.hovered() { pal().text } else { pal().muted });
                    if x.clicked() {
                        remove = Some(k);
                    }
                }
                if let Status::Err(e) = &it.status {
                    resp.clone().on_hover_text(e);
                }
                if let Some(d) = done {
                    resp.clone().on_hover_text("Bấm để mở thư mục");
                    if resp.clicked() {
                        reveal(&d);
                    }
                    if resp.hovered() {
                        ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
                    }
                }
                ui.add_space(6.0);
            }
        });
        if let Some(k) = remove {
            self.items.remove(k);
        }
        ui.add_space(4.0);
        self.drop_zone(ui, 44.0);
    }

    fn controls(&mut self, ui: &mut Ui) {
        ui::label(ui, "Chất lượng");
        let names: Vec<String> = MODELS.iter().map(|m| if m.ready() { m.name.to_string() } else { format!("{}  ·  chưa tải, {}", m.name, gb(m.size())) }).collect();
        if let Some(i) = ui::select(ui, Id::unique("model"), &names, Some(self.prefs.model), "Chọn chất lượng") {
            self.prefs.model = i;
        }
        let w = ui.available_width();
        ui.horizontal(|ui| {
            ui.allocate_ui(vec2(w * 0.6, 80.0), |ui| {
                ui.vertical(|ui| {
                    ui::label(ui, "Độ phân giải");
                    let names: Vec<String> = PRESETS.iter().map(|p| p.0.to_string()).chain(["Tuỳ chỉnh".to_string()]).collect();
                    let custom = self.prefs.res == PRESETS.len();
                    let cw = ui.available_width();
                    ui.horizontal(|ui| {
                        ui.allocate_ui(vec2(if custom { cw * 0.52 } else { cw }, 40.0), |ui| {
                            if let Some(i) = ui::select(ui, Id::unique("res"), &names, Some(self.prefs.res), "Chọn") {
                                self.prefs.res = i;
                            }
                        });
                        if custom {
                            ui::number(ui, Id::unique("custom"), &mut self.prefs.custom, MIN_EDGE, MAX_EDGE, "px");
                        }
                    });
                })
            });
            ui.allocate_ui(vec2(ui.available_width(), 80.0), |ui| {
                ui.vertical(|ui| {
                    ui::label(ui, "Định dạng");
                    ui::pills(ui, &["PNG", "JPG"], &mut self.prefs.format);
                })
            });
        });
        ui::label(ui, "Thư mục xuất");
        if ui::path_row(ui, &self.out_dir, "Chưa chọn thư mục", !self.to_source) {
            self.pick_out();
        }
        ui.add_space(6.0);
        ui::check(ui, &mut self.to_source, "Xuất ra thư mục nguồn");
        ui.add_space(14.0);
        ui.horizontal(|ui| {
            let running = self.running();
            let done = self.items.iter().filter(|i| matches!(i.status, Status::Done(_))).count();
            if !self.items.is_empty() {
                ui.label(RichText::new(format!("{done}/{} ảnh", self.items.len())).font(regular(13.5)).color(pal().text_soft));
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if running {
                    if ui::button_w(ui, "Dừng", Kind::Danger, 140.0).clicked() {
                        self.cancel.store(true, Relaxed);
                    }
                } else if !self.items.is_empty() {
                    if ui::button_w(ui, "Bắt đầu", Kind::Primary, 140.0).clicked() {
                        self.start(ui.ctx());
                    }
                    if ui::button(ui, "Xoá danh sách", Kind::Ghost).clicked() {
                        self.items.clear();
                    }
                }
            });
        });
    }

    fn result_modal(&mut self, ctx: &Context) {
        let Some((done, errs)) = &self.result else { return };
        let mut close = false;
        let frame = Frame::new().fill(pal().surface).stroke(Stroke::new(1.0, pal().outline)).corner_radius(12).inner_margin(Margin::same(24));
        let r = Modal::new(Id::unique("result")).backdrop_color(Color32::from_black_alpha(150)).frame(frame).show(ctx, |ui| {
            ui.set_width(380.0);
            let title = match done.len() {
                0 => "Không phóng to được".to_string(),
                1 => "Xong".to_string(),
                n => format!("Xong {n} ảnh"),
            };
            ui.horizontal(|ui| {
                ui.label(RichText::new(title).font(semibold(20.0)).color(pal().text));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if ui::icon_button(ui, icon::X, 30.0).clicked() {
                        close = true;
                    }
                });
            });
            if let [f] = done.as_slice() {
                ui.add(Label::new(RichText::new(f.file_name().unwrap_or_default().to_string_lossy()).font(regular(14.0)).color(pal().muted)).truncate());
            }
            if let Some(e) = errs.first() {
                ui.add_space(6.0);
                ui.add(Label::new(RichText::new(format!("{} ảnh lỗi: {e}", errs.len())).font(regular(13.5)).color(pal().danger)).wrap());
            }
            if let Some(f) = done.first() {
                ui.add_space(20.0);
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let one = done.len() == 1;
                    if one && ui::button_w(ui, "Mở file", Kind::Primary, 120.0).clicked() {
                        open(f);
                        close = true;
                    }
                    if ui::button(ui, "Mở thư mục", if one { Kind::Ghost } else { Kind::Primary }).clicked() {
                        reveal(f);
                        close = true;
                    }
                });
            }
        });
        if close || r.should_close() {
            self.result = None;
        }
    }

    fn settings_page(&mut self, ui: &mut Ui) {
        ui::label(ui, "Thư mục xuất mặc định");
        if ui::path_row(ui, &self.prefs.out_dir, "Chưa chọn thư mục", true)
            && let Some(d) = rfd::FileDialog::new().pick_folder()
        {
            self.prefs.out_dir = d.display().to_string();
            self.out_dir = self.prefs.out_dir.clone();
        }
        ui.add_space(6.0);
        if ui::check(ui, &mut self.prefs.to_source, "Mặc định xuất ra thư mục nguồn").clicked() {
            self.to_source = self.prefs.to_source;
        }
        ui::label(ui, "Model");
        for m in MODELS {
            ui.horizontal(|ui| {
                ui.label(RichText::new(m.name).font(medium(14.0)));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let (t, c) = if m.ready() { ("Đã tải", pal().ok) } else { ("Chưa tải", pal().muted) };
                    ui.label(RichText::new(format!("{}  ·  {t}", gb(m.size()))).font(regular(13.5)).color(c));
                });
            });
            ui.add_space(4.0);
        }
        ui.add_space(8.0);
        if ui::button(ui, &format!("{}  Mở thư mục model", icon::FOLDER_OPEN), Kind::Ghost).clicked() {
            let d = engine::models_dir();
            std::fs::create_dir_all(&d).ok();
            reveal(&d);
        }
        ui::label(ui, "MCP cho Claude, Cursor…");
        let exe = std::env::current_exe().unwrap_or_default().display().to_string();
        let cfg = serde_json::to_string_pretty(&serde_json::json!({ "mcpServers": { "kickscale": { "command": exe, "args": ["--mcp"] } } })).unwrap_or_default();
        Frame::new().fill(pal().field).stroke(Stroke::new(1.0, pal().field_border)).corner_radius(8).inner_margin(Margin::same(12)).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(RichText::new(&cfg).font(FontId::monospace(13.0)).color(pal().text_soft));
        });
        ui.add_space(8.0);
        if ui::button(ui, &format!("{}  Sao chép cấu hình", icon::COPY), Kind::Ghost).clicked() {
            ui.ctx().copy_text(cfg);
        }
        ui.add_space(20.0);
        self.upd.row(ui);
        ui.add_space(4.0);
        ui.label(RichText::new("Model UltraSharpV2 © Kim2091").font(regular(13.0)).color(pal().muted));
    }
}

impl eframe::App for App {
    fn ui(&mut self, root: &mut Ui, _: &mut eframe::Frame) {
        let ctx = root.ctx().clone();
        self.poll();
        self.upd.poll(&self.prefs.update_seen);
        let dropped: Vec<PathBuf> = ctx.input(|i| i.raw.dropped_files.iter().map(|f| f.path().to_path_buf()).collect());
        if !dropped.is_empty() {
            self.settings = false;
            self.add(dropped);
        }
        Frame::new().fill(pal().app_bg).inner_margin(Margin::same(20)).show(root, |ui| {
            ui.set_min_size(ui.available_size());
            self.header(ui);
            if self.settings {
                self.settings_page(ui);
                return;
            }
            let controls_h = 330.0;
            let mut top = ui.new_child(UiBuilder::new().max_rect(Rect::from_min_size(ui.cursor().min, vec2(ui.available_width(), ui.available_height() - controls_h))));
            if self.items.is_empty() {
                let h = top.available_height();
                self.drop_zone(&mut top, h);
            } else {
                self.list(&mut top);
            }
            let mut bottom = ui.new_child(UiBuilder::new().max_rect(Rect::from_min_max(pos2(ui.min_rect().left(), ui.max_rect().bottom() - controls_h), ui.max_rect().right_bottom())));
            self.controls(&mut bottom);
        });
        self.result_modal(&ctx);
        self.upd.modal(&ctx, &mut self.prefs.update_seen);
    }

    fn save(&mut self, storage: &mut dyn eframe::Storage) {
        eframe::set_value(storage, eframe::APP_KEY, &self.prefs);
    }
}

fn main() -> eframe::Result {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).is_some_and(|a| a == "--mcp") {
        mcp::serve();
        return Ok(());
    }
    let vp = ViewportBuilder::default().with_title("KICK Scale").with_icon(eframe::icon_data::from_png_bytes(include_bytes!("../assets/icon.png")).unwrap_or_default()).with_inner_size([620.0, 760.0]).with_min_inner_size([520.0, 640.0]).with_drag_and_drop(true);
    eframe::run_native("kickscale", eframe::NativeOptions { viewport: vp, ..Default::default() }, Box::new(|cc| Ok(Box::new(App::new(cc)))))
}
