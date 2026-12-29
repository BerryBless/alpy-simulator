use egui::{Color32, FontData, FontDefinitions, FontFamily, Stroke};
use std::sync::Arc;

/// Installs native Windows Korean UI fonts (`Malgun Gothic`) into egui so all Korean
/// labels, presets, telemetry, and AI logs render crisply with zero missing glyphs.
pub fn configure_korean_fonts(ctx: &egui::Context) {
    let mut fonts = FontDefinitions::default();
    let candidates = [
        r"C:\Windows\Fonts\malgun.ttf",
        r"C:\Windows\Fonts\malgunsl.ttf",
        r"C:\Windows\Fonts\gulim.ttc",
    ];
    for path in candidates {
        if let Ok(bytes) = std::fs::read(path) {
            fonts
                .font_data
                .insert("korean_ui".to_owned(), Arc::new(FontData::from_owned(bytes)));
            fonts
                .families
                .entry(FontFamily::Proportional)
                .or_default()
                .insert(0, "korean_ui".to_owned());
            fonts
                .families
                .entry(FontFamily::Monospace)
                .or_default()
                .push("korean_ui".to_owned());
            break;
        }
    }
    ctx.set_fonts(fonts);
}

/// Applies Blender 5.0 measured neutral achromatic Pro DCC theme (`userdef_default_theme.c`):
/// Borders `#161616`, Tabs `#1D1D1D`, Outliner `#282828`, Properties `#303030`,
/// Cards `#3D3D3D`, Buttons `#545454`, Single Accent `#4772B3`, Text `#E6E6E6`.
pub fn apply_pro_dcc_theme(ctx: &egui::Context) {
    let mut visuals = egui::Visuals::dark();
    visuals.window_fill = Color32::from_rgb(0x30, 0x30, 0x30);
    visuals.panel_fill = Color32::from_rgb(0x28, 0x28, 0x28);
    visuals.extreme_bg_color = Color32::from_rgb(0x1D, 0x1D, 0x1D);
    visuals.faint_bg_color = Color32::from_rgb(0x3D, 0x3D, 0x3D);
    visuals.override_text_color = Some(Color32::from_rgb(0xE6, 0xE6, 0xE6));
    visuals.selection.bg_fill = Color32::from_rgb(0x47, 0x72, 0xB3);
    visuals.selection.stroke = Stroke::new(1.0, Color32::from_rgb(0x6D, 0x99, 0xD8));
    visuals.widgets.noninteractive.bg_fill = Color32::from_rgb(0x30, 0x30, 0x30);
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0, Color32::from_rgb(0x16, 0x16, 0x16));
    visuals.widgets.inactive.bg_fill = Color32::from_rgb(0x54, 0x54, 0x54);
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0, Color32::from_rgb(0x3D, 0x3D, 0x3D));
    visuals.widgets.hovered.bg_fill = Color32::from_rgb(0x65, 0x65, 0x65);
    visuals.widgets.active.bg_fill = Color32::from_rgb(0x47, 0x72, 0xB3);
    ctx.set_visuals(visuals);
}
