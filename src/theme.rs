use eframe::egui::*;
use std::sync::Arc;

pub const fn hex(c: u32) -> Color32 {
    Color32::from_rgb((c >> 16) as u8, (c >> 8) as u8, c as u8)
}

pub struct Pal {
    pub app_bg: Color32,
    pub surface: Color32,
    pub hover: Color32,
    pub field: Color32,
    pub field_border: Color32,
    pub outline: Color32,
    pub accent: Color32,
    pub accent_hover: Color32,
    pub accent_soft: Color32,
    pub accent_bg: Color32,
    pub on_accent: Color32,
    pub danger: Color32,
    pub ok: Color32,
    pub text: Color32,
    pub text_soft: Color32,
    pub muted: Color32,
}

static PAL: Pal = Pal {
    app_bg: hex(0x131313),
    surface: hex(0x1d1d1d),
    hover: hex(0x232323),
    field: hex(0x272727),
    field_border: hex(0x404040),
    outline: hex(0x3a3a3a),
    accent: hex(0x7c6dff),
    accent_hover: hex(0x9184ff),
    accent_soft: hex(0xb9b1ff),
    accent_bg: hex(0x2a2640),
    on_accent: Color32::BLACK,
    danger: hex(0xe5484d),
    ok: hex(0x59d685),
    text: hex(0xfefefe),
    text_soft: hex(0xb4b4b4),
    muted: hex(0x919191),
};

pub fn pal() -> &'static Pal {
    &PAL
}

pub fn install(ctx: &Context) {
    let mut f = FontDefinitions::default();
    let fonts: [(&str, &'static [u8]); 3] = [
        ("regular", include_bytes!("../assets/GoogleSansFlex-Regular.ttf")),
        ("medium", include_bytes!("../assets/GoogleSansFlex-Medium.ttf")),
        ("semibold", include_bytes!("../assets/GoogleSansFlex-SemiBold.ttf")),
    ];
    for (name, bytes) in fonts {
        f.font_data.insert(name.into(), Arc::new(FontData::from_static(bytes)));
    }
    let default = f.families[&FontFamily::Proportional].clone();
    egui_phosphor::add_to_fonts(&mut f, egui_phosphor::Variant::Regular);
    let chain = |first: &str| [vec![first.to_string(), "phosphor".into()], default.clone()].concat();
    for name in ["regular", "medium", "semibold"] {
        let fam = if name == "regular" { FontFamily::Proportional } else { FontFamily::Name(name.into()) };
        f.families.insert(fam, chain(name));
    }
    ctx.set_fonts(f);
    let c = pal();
    ctx.all_styles_mut(|s| {
        s.text_styles.insert(TextStyle::Body, regular(14.0));
        s.text_styles.insert(TextStyle::Button, regular(14.0));
        s.text_styles.insert(TextStyle::Small, regular(13.0));
        s.spacing.interact_size.y = 26.0;
        let v = &mut s.visuals;
        *v = Visuals::dark();
        v.panel_fill = c.app_bg;
        v.window_fill = c.surface;
        v.extreme_bg_color = c.field;
        v.override_text_color = Some(c.text);
        v.selection.bg_fill = c.accent.gamma_multiply(0.5);
        v.text_cursor.stroke.color = c.accent;
    });
}

pub fn regular(s: f32) -> FontId {
    FontId::proportional(s)
}

pub fn medium(s: f32) -> FontId {
    FontId::new(s, FontFamily::Name("medium".into()))
}

pub fn semibold(s: f32) -> FontId {
    FontId::new(s, FontFamily::Name("semibold".into()))
}

pub fn fit(p: &Painter, text: &str, font: &FontId, max_w: f32) -> String {
    let width = |s: &str| p.layout_no_wrap(s.to_string(), font.clone(), Color32::WHITE).size().x;
    if width(text) <= max_w {
        return text.to_string();
    }
    let mut chars: Vec<char> = text.chars().collect();
    while !chars.is_empty() {
        chars.pop();
        let s = format!("{}…", chars.iter().collect::<String>().trim_end());
        if width(&s) <= max_w {
            return s;
        }
    }
    "…".into()
}
