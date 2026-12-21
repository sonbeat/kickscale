use crate::theme::*;
use crate::ui::{self, Kind};
use eframe::egui::*;
use serde_json::Value;
use std::sync::mpsc;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");
const API: &str = "https://api.github.com/repos/sonbeat/kickscale/releases/latest";
const PAGE: &str = "https://sonbeat.github.io/kickscale/";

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

/// Báo bản mới từ GitHub Releases, bấm thì mở trang tải
pub struct Updater {
    found: Option<Release>,
    open: bool,
    check: Check,
    tx: mpsc::Sender<Found>,
    rx: mpsc::Receiver<Found>,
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
        Updater { found: None, open: false, check: Check::Idle, tx, rx }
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
        let mut close = false;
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
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ui::button_w(ui, "Tải bản mới", Kind::Primary, 140.0).clicked() {
                    ctx.open_url(OpenUrl::new_tab(PAGE));
                    close = true;
                }
                if ui::button(ui, "Để sau", Kind::Ghost).clicked() {
                    close = true;
                }
            });
        });
        if close || r.should_close() {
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
