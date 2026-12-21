use crate::theme::*;
use eframe::egui::*;

#[derive(Clone, Copy, PartialEq)]
pub enum Kind {
    Primary,
    Ghost,
    Danger,
}

pub fn button(ui: &mut Ui, label: &str, kind: Kind) -> Response {
    button_w(ui, label, kind, 0.0)
}

pub fn button_w(ui: &mut Ui, label: &str, kind: Kind, min_w: f32) -> Response {
    let font = semibold(13.5);
    let g = ui.painter().layout_no_wrap(label.into(), font.clone(), pal().text);
    let (r, resp) = ui.allocate_exact_size(vec2((g.size().x + 32.0).max(min_w), 40.0), Sense::click());
    let h = resp.hovered();
    let (a, b, border, text) = match kind {
        Kind::Primary => (pal().accent, pal().accent_hover, Color32::TRANSPARENT, pal().on_accent),
        Kind::Ghost => (Color32::TRANSPARENT, pal().hover, pal().outline, pal().text),
        Kind::Danger => (pal().danger, pal().danger.lerp_to_gamma(Color32::WHITE, 0.1), Color32::TRANSPARENT, Color32::WHITE),
    };
    ui.painter().rect(r, 8, if h { b } else { a }, Stroke::new(1.0, border), StrokeKind::Inside);
    ui.painter().text(r.center(), Align2::CENTER_CENTER, label, font, text);
    if h {
        ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
    }
    resp
}

pub fn icon_button(ui: &mut Ui, icon: &str, size: f32) -> Response {
    let (r, resp) = ui.allocate_exact_size(vec2(size, size), Sense::click());
    if resp.hovered() {
        ui.painter().rect_filled(r, 6, pal().hover);
        ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
    }
    ui.painter().text(r.center(), Align2::CENTER_CENTER, icon, regular(18.0), if resp.hovered() { pal().text } else { pal().text_soft });
    resp
}

pub fn label(ui: &mut Ui, text: &str) {
    ui.add_space(12.0);
    ui.label(RichText::new(text).font(medium(13.0)).color(pal().text_soft));
    ui.add_space(4.0);
}

/// Ô hiện đường dẫn + nút Chọn
pub fn path_row(ui: &mut Ui, path: &str, hint: &str, enabled: bool) -> bool {
    let w = ui.available_width();
    let mut clicked = false;
    ui.horizontal(|ui| {
        let (r, resp) = ui.allocate_exact_size(vec2(w - 84.0 - ui.spacing().item_spacing.x, 40.0), Sense::click());
        let p = ui.painter();
        p.rect(r, 8, pal().field, Stroke::new(1.0, if resp.hovered() && enabled { pal().outline } else { pal().field_border }), StrokeKind::Inside);
        let font = regular(14.0);
        let (s, c) = if path.is_empty() { (hint, pal().muted) } else { (path, if enabled { pal().text } else { pal().muted }) };
        p.text(pos2(r.left() + 12.0, r.center().y), Align2::LEFT_CENTER, fit(p, s, &font, r.width() - 24.0), font, c);
        let b = button_w(ui, "Chọn", Kind::Ghost, 84.0);
        clicked = enabled && (resp.clicked() || b.clicked());
        if !enabled {
            ui.painter().rect_filled(b.rect, 8, pal().app_bg.gamma_multiply(0.6));
        }
    });
    clicked
}

/// Checkbox tự vẽ: dấu tích tròn
pub fn check(ui: &mut Ui, on: &mut bool, text: &str) -> Response {
    let g = ui.painter().layout_no_wrap(text.into(), regular(14.0), pal().text);
    let (r, resp) = ui.allocate_exact_size(vec2(30.0 + g.size().x, 28.0), Sense::click());
    if resp.clicked() {
        *on = !*on;
    }
    let c = pos2(r.left() + 10.0, r.center().y);
    if *on {
        ui.painter().circle_filled(c, 10.0, pal().accent);
        ui.painter().text(c, Align2::CENTER_CENTER, egui_phosphor::regular::CHECK, regular(13.0), pal().on_accent);
    } else {
        ui.painter().circle_stroke(c, 9.5, Stroke::new(1.0, if resp.hovered() { pal().accent } else { pal().field_border }));
    }
    ui.painter().galley(pos2(r.left() + 30.0, r.center().y - g.size().y / 2.0), g, pal().text);
    if resp.hovered() {
        ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
    }
    resp
}

/// Ô nhập số tự vẽ; gõ số hợp lệ thì nhận ngay, rời ô thì kẹp về min..max
pub fn number(ui: &mut Ui, id: Id, v: &mut u32, min: u32, max: u32, suffix: &str) {
    let (r, _) = ui.allocate_exact_size(vec2(ui.available_width(), 40.0), Sense::hover());
    let bg = ui.painter().add(Shape::Noop);
    let mut s: String = ui.ctx().data(|d| d.get_temp(id)).unwrap_or_else(|| v.to_string());
    let font = regular(14.0);
    let sw = ui.painter().layout_no_wrap(suffix.into(), font.clone(), pal().muted).size().x;
    let te = ui.put(Rect::from_min_max(r.min + vec2(12.0, 0.0), r.max - vec2(sw + 18.0, 0.0)), TextEdit::singleline(&mut s).frame(Frame::NONE).font(font.clone()).char_limit(6).align(Align2::LEFT_CENTER));
    s.retain(|c| c.is_ascii_digit());
    if te.lost_focus() {
        *v = s.parse().unwrap_or(*v).clamp(min, max);
        s = v.to_string();
    } else if let Some(n) = s.parse().ok().filter(|n| (min..=max).contains(n)) {
        *v = n;
    }
    let border = if te.has_focus() || te.hovered() { pal().accent } else { pal().field_border };
    ui.painter().set(bg, Shape::rect_filled(r, 8, pal().field));
    ui.painter().rect_stroke(r, 8, Stroke::new(1.0, border), StrokeKind::Inside);
    ui.painter().text(pos2(r.right() - 12.0, r.center().y), Align2::RIGHT_CENTER, suffix, font, pal().muted);
    ui.ctx().data_mut(|d| d.insert_temp(id, s));
}

/// Chọn 1 trong vài lựa chọn ngắn
pub fn pills(ui: &mut Ui, options: &[&str], selected: &mut usize) -> bool {
    let mut changed = false;
    let w = ui.available_width();
    let (r, bg) = ui.allocate_exact_size(vec2(w, 40.0), Sense::hover());
    ui.painter().rect(r, 8, pal().field, Stroke::new(1.0, pal().field_border), StrokeKind::Inside);
    let pw = (w - 6.0) / options.len() as f32;
    let pill = |i: usize| Rect::from_min_size(pos2(r.left() + 3.0 + i as f32 * pw, r.top() + 3.0), vec2(pw, 34.0));
    for (i, o) in options.iter().enumerate() {
        let pr = pill(i);
        let resp = ui.interact(pr, bg.id.with(("pill", i)), Sense::click());
        let on = *selected == i;
        if on {
            ui.painter().rect_filled(pr, 6, pal().accent);
        } else if resp.hovered() {
            ui.painter().rect_filled(pr, 6, pal().hover);
        }
        ui.painter().text(pr.center(), Align2::CENTER_CENTER, *o, if on { semibold(13.5) } else { medium(13.5) }, if on { pal().on_accent } else { pal().text_soft });
        if resp.hovered() {
            ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
        }
        if resp.clicked() && !on {
            *selected = i;
            changed = true;
        }
    }
    changed
}

/// Bỏ dấu, chữ thường, bỏ khoảng trắng
pub fn fold(s: &str) -> String {
    const FROM: &str = "àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ";
    const TO: &str = "aaaaaaaaaaaaaaaaaeeeeeeeeeeeiiiiiooooooooooooooooouuuuuuuuuuuyyyyyd";
    s.to_lowercase().chars().filter(|c| !c.is_whitespace()).map(|c| FROM.chars().position(|f| f == c).and_then(|i| TO.chars().nth(i)).unwrap_or(c)).collect()
}

#[derive(Clone, Default)]
struct SelState {
    open: bool,
    search: String,
    scroll: f32,
    focus: bool,
}

const ROW: f32 = 32.0;
const MAX_ROWS: usize = 6;

/// Select tự vẽ (port từ KICK Terminal): >6 lựa chọn thì có ô tìm, Enter chọn kết quả đầu
pub fn select(ui: &mut Ui, id: Id, options: &[String], selected: Option<usize>, placeholder: &str) -> Option<usize> {
    let (r, resp) = ui.allocate_exact_size(vec2(ui.available_width(), 40.0), Sense::click());
    let ctx = ui.ctx().clone();
    let mut st: SelState = ctx.data(|d| d.get_temp(id)).unwrap_or_default();
    let p = ui.painter();
    p.rect(r, 8, pal().field, Stroke::new(1.0, if resp.hovered() || st.open { pal().accent } else { pal().field_border }), StrokeKind::Inside);
    let font = regular(14.0);
    let (label, color) = match selected.and_then(|i| options.get(i)) {
        Some(s) => (s.as_str(), pal().text),
        None => (placeholder, pal().muted),
    };
    p.text(pos2(r.left() + 12.0, r.center().y), Align2::LEFT_CENTER, fit(p, label, &font, r.width() - 40.0), font, color);
    p.text(pos2(r.right() - 16.0, r.center().y), Align2::CENTER_CENTER, egui_phosphor::regular::CARET_DOWN, regular(13.0), pal().text_soft);
    if resp.hovered() {
        ctx.set_cursor_icon(CursorIcon::PointingHand);
    }
    if resp.clicked() {
        st = SelState { open: !st.open, focus: true, ..Default::default() };
    }
    let mut picked = None;
    if st.open {
        let searchable = options.len() > MAX_ROWS;
        let q = fold(&st.search);
        let hits: Vec<usize> = (0..options.len()).filter(|&i| q.is_empty() || fold(&options[i]).contains(&q)).collect();
        let search_h = if searchable { 42.0 } else { 0.0 };
        let list_h = hits.len().clamp(1, MAX_ROWS) as f32 * ROW;
        let mut pr = Rect::from_min_size(pos2(r.left(), r.bottom() + 4.0), vec2(r.width(), search_h + list_h + 8.0));
        let screen = ctx.content_rect();
        if pr.bottom() > screen.bottom() - 8.0 {
            pr = pr.translate(vec2(0.0, r.top() - 4.0 - pr.bottom()));
        }
        Area::new(id.with("popup")).order(Order::Tooltip).fixed_pos(pr.min).show(&ctx, |ui| {
            ui.allocate_rect(pr, Sense::click());
            let p = ui.painter().clone();
            p.rect(pr, 8, pal().surface, Stroke::new(1.0, pal().outline), StrokeKind::Inside);
            if searchable {
                let sr = Rect::from_min_size(pr.min + vec2(6.0, 6.0), vec2(pr.width() - 12.0, 32.0));
                p.rect(sr, 6, pal().field, Stroke::new(1.0, pal().field_border), StrokeKind::Inside);
                let te = ui.put(sr.shrink2(vec2(8.0, 0.0)), TextEdit::singleline(&mut st.search).hint_text(RichText::new("Tìm…").color(pal().muted)).frame(Frame::NONE).font(regular(14.0)).align(Align2::LEFT_CENTER));
                if std::mem::take(&mut st.focus) {
                    te.request_focus();
                }
                if te.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter)) {
                    picked = hits.first().copied();
                }
            }
            let list = Rect::from_min_size(pr.min + vec2(4.0, 4.0 + search_h), vec2(pr.width() - 8.0, list_h));
            if ui.rect_contains_pointer(list) {
                st.scroll -= ui.input(|i| i.smooth_scroll_delta.y);
            }
            st.scroll = st.scroll.clamp(0.0, (hits.len() as f32 * ROW - list_h).max(0.0));
            let lp = p.with_clip_rect(list);
            if hits.is_empty() {
                lp.text(pos2(list.left() + 10.0, list.center().y), Align2::LEFT_CENTER, "Không có", regular(14.0), pal().muted);
            }
            for (k, &i) in hits.iter().enumerate() {
                let row = Rect::from_min_size(pos2(list.left(), list.top() + k as f32 * ROW - st.scroll), vec2(list.width(), ROW));
                if row.bottom() < list.top() || row.top() > list.bottom() {
                    continue;
                }
                let rr = ui.interact(row.intersect(list), id.with(("opt", i)), Sense::click());
                let sel = selected == Some(i);
                if sel {
                    lp.rect_filled(row.shrink(1.0), 5, pal().accent_bg);
                } else if rr.hovered() {
                    lp.rect_filled(row.shrink(1.0), 5, pal().hover);
                }
                let f = regular(14.0);
                lp.text(pos2(row.left() + 10.0, row.center().y), Align2::LEFT_CENTER, fit(&lp, &options[i], &f, row.width() - 20.0), f, if sel { pal().accent_soft } else { pal().text });
                if rr.clicked() {
                    picked = Some(i);
                }
            }
        });
        let (pressed, at) = ctx.input(|i| (i.pointer.primary_pressed(), i.pointer.interact_pos()));
        let esc = ctx.input_mut(|i| i.consume_key(Modifiers::NONE, Key::Escape));
        if picked.is_some() || esc || (pressed && at.is_some_and(|a| !pr.contains(a) && !r.contains(a))) {
            st.open = false;
            ctx.memory_mut(|m| m.stop_text_input());
        }
    }
    ctx.data_mut(|d| d.insert_temp(id, st));
    picked
}

#[cfg(test)]
mod tests {
    #[test]
    fn fold_bo_dau() {
        assert_eq!(super::fold("Máy Chủ  Đà Nẵng"), "maychudanang");
    }
}
