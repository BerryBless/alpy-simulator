use egui::{Align2, Color32, FontId, Pos2, Rect, Stroke, Vec2 as EguiVec2};
use forge_core::{ForgeDocument, NavPreset, ShadingMode, ViewportTool};
use forge_physics::SimulationEngine;
use forge_render::OrbitCamera;
use glam::{Mat4, Vec3, Vec4};

/// Exact proportional 0–32 mm sRGB stops + >32 mm overflow matching `character.wgsl::fem_colormap_srgb`!
pub const FEM_LEGEND_STOPS: [(f32, &str, Color32); 6] = [
    (0.0, "0 mm", Color32::from_rgb(26, 61, 148)),
    (8.0, "8 mm", Color32::from_rgb(18, 163, 199)),
    (16.0, "16 mm", Color32::from_rgb(61, 204, 97)),
    (24.0, "24 mm", Color32::from_rgb(245, 214, 41)),
    (32.0, "32 mm", Color32::from_rgb(240, 56, 36)),
    (40.0, ">32 mm", Color32::from_rgb(242, 41, 199)),
];

pub fn project_world_to_rect(vp: Mat4, rect: Rect, world: Vec3) -> Option<Pos2> {
    let clip = vp * Vec4::new(world.x, world.y, world.z, 1.0);
    if clip.w <= 1e-4 {
        return None;
    }
    let ndc = clip.truncate() / clip.w;
    if ndc.z < 0.0 || ndc.z > 1.0 {
        return None;
    }
    let sx = rect.left() + (ndc.x * 0.5 + 0.5) * rect.width();
    let sy = rect.top() + (0.5 - ndc.y * 0.5) * rect.height();
    Some(Pos2::new(sx, sy))
}

/// Renders calibrated 2D/3D overlays directly on top of the live `wgpu` viewport:
/// - Interactive 3D Axis Gizmo on selected bone (`[6]` BonePose tool)
/// - Calibrated 6-stop FEM Heatmap Colorbar Legend (`ShadingMode::FemHeatmap`)
/// - Compact Pro Viewport HUD (FPS, Actor stats, Peak mm, Active Tool & Nav Preset)
#[allow(clippy::too_many_arguments)]
pub fn draw_viewport_overlays(
    painter: &egui::Painter,
    rect: Rect,
    camera: &OrbitCamera,
    doc: &ForgeDocument,
    sim: &SimulationEngine,
    selected_bone: Option<usize>,
    fps: f32,
) {
    let aspect = rect.width() / rect.height().max(1.0);
    let vp = camera.view_proj(aspect);

    // 1. Interactive 3D Transform Axis Gizmo for selected bone
    if let Some(bi) = selected_bone
        && bi < sim.pose.world_mats.len()
    {
        let origin = sim.pose.world_pos(bi);
        if let Some(p0) = project_world_to_rect(vp, rect, origin) {
            let axis_len = (camera.state.radius * 0.11).clamp(0.06, 0.28);
            let axes = [
                (Vec3::X, Color32::from_rgb(235, 78, 86), "X"),
                (Vec3::Y, Color32::from_rgb(88, 220, 118), "Y"),
                (Vec3::Z, Color32::from_rgb(76, 152, 245), "Z"),
            ];
            for (dir, col, label) in axes {
                if let Some(p1) = project_world_to_rect(vp, rect, origin + dir * axis_len) {
                    painter.line_segment([p0, p1], Stroke::new(2.4, col));
                    painter.circle_filled(p1, 4.5, col);
                    painter.text(
                        p1 + EguiVec2::new(7.0, -7.0),
                        Align2::LEFT_CENTER,
                        label,
                        FontId::proportional(11.0),
                        col,
                    );
                }
            }
            painter.circle_filled(p0, 5.0, Color32::WHITE);
            let bname = &sim.actor.skeleton.bones[bi].name;
            painter.text(
                p0 + EguiVec2::new(10.0, 12.0),
                Align2::LEFT_TOP,
                bname,
                FontId::proportional(11.5),
                Color32::from_rgb(245, 224, 130),
            );
        }
    }

    // 2. Calibrated Continuous 0–32 mm (+ >32 mm overflow) Displacement Colorbar Legend
    // Matches `character.wgsl::fem_colormap_srgb` and `renderer.rs::burn_fem_colorbar_legend` identically!
    if doc.viewport.shading_mode == ShadingMode::FemHeatmap {
        let box_w = 132.0;
        let box_h = 236.0;
        let leg_rect = Rect::from_min_size(
            Pos2::new(rect.right() - box_w - 14.0, rect.top() + 14.0),
            EguiVec2::new(box_w, box_h),
        );
        painter.rect_filled(leg_rect, 6.0, Color32::from_rgba_unmultiplied(14, 18, 26, 224));
        painter.rect_stroke(
            leg_rect,
            6.0,
            Stroke::new(1.0, Color32::from_rgb(78, 92, 118)),
            egui::StrokeKind::Inside,
        );
        painter.text(
            Pos2::new(leg_rect.left() + 10.0, leg_rect.top() + 14.0),
            Align2::LEFT_CENTER,
            "본 스프링 변위 (mm)",
            FontId::proportional(11.0),
            Color32::from_rgb(230, 236, 248),
        );

        let bar_x = leg_rect.left() + 12.0;
        let bar_w = 18.0;
        // Top discrete >32mm overflow block (exact 242,41,199)
        let ov_top = leg_rect.top() + 28.0;
        let ov_h = 16.0;
        painter.rect_filled(
            Rect::from_min_size(Pos2::new(bar_x, ov_top), EguiVec2::new(bar_w, ov_h)),
            0.0,
            FEM_LEGEND_STOPS[5].2,
        );
        painter.text(
            Pos2::new(bar_x + bar_w + 10.0, ov_top + ov_h * 0.5),
            Align2::LEFT_CENTER,
            ">32 mm",
            FontId::monospace(10.5),
            Color32::from_rgb(248, 128, 224),
        );

        // Continuous 64-slice 32..0 mm gradient bar (matching PNG & WGSL shader!)
        let grad_top = ov_top + ov_h + 10.0;
        let grad_h = 160.0;
        let slices = 64usize;
        let slice_h = grad_h / slices as f32;
        for s in 0..slices {
            let u = 1.0 - (s as f32 / (slices - 1) as f32);
            let seg = (u * 4.0).clamp(0.0, 3.9999);
            let idx = seg as usize;
            let frac = seg - idx as f32;
            let a = FEM_LEGEND_STOPS[idx].2;
            let b = FEM_LEGEND_STOPS[idx + 1].2;
            let col = Color32::from_rgb(
                (a.r() as f32 + (b.r() as f32 - a.r() as f32) * frac).round() as u8,
                (a.g() as f32 + (b.g() as f32 - a.g() as f32) * frac).round() as u8,
                (a.b() as f32 + (b.b() as f32 - a.b() as f32) * frac).round() as u8,
            );
            painter.rect_filled(
                Rect::from_min_size(
                    Pos2::new(bar_x, grad_top + s as f32 * slice_h),
                    EguiVec2::new(bar_w, slice_h + 0.6),
                ),
                0.0,
                col,
            );
        }
        painter.rect_stroke(
            Rect::from_min_size(Pos2::new(bar_x, grad_top), EguiVec2::new(bar_w, grad_h)),
            0.0,
            Stroke::new(1.0, Color32::from_rgb(130, 145, 170)),
            egui::StrokeKind::Inside,
        );
        for i in 0..5 {
            let stop = FEM_LEGEND_STOPS[4 - i];
            let y = grad_top + (i as f32 / 4.0) * grad_h;
            painter.line_segment(
                [Pos2::new(bar_x + bar_w, y), Pos2::new(bar_x + bar_w + 5.0, y)],
                Stroke::new(1.0, Color32::from_rgb(200, 212, 230)),
            );
            painter.text(
                Pos2::new(bar_x + bar_w + 10.0, y),
                Align2::LEFT_CENTER,
                stop.1,
                FontId::monospace(10.5),
                Color32::from_rgb(225, 232, 245),
            );
        }
    }

    // 3. Top-Left Clean Auto-Sized Studio HUD (readable in under 3 seconds!)
    let peak_max = sim
        .soft_tissue
        .telemetry
        .peak_disp_mm
        .iter()
        .copied()
        .fold(0.0f32, f32::max);
    let live_max = sim
        .soft_tissue
        .telemetry
        .live_disp_mm
        .iter()
        .copied()
        .fold(0.0f32, f32::max);
    let shade_str = match doc.viewport.shading_mode {
        ShadingMode::StandardPbr => "PBR",
        ShadingMode::EndfieldNpr => "엔드필드",
        ShadingMode::SilverPalace => "실버팰리스",
        ShadingMode::FemHeatmap => "변위 열지도",
        ShadingMode::SolidClay => "점토",
        ShadingMode::Wireframe => "와이어",
    };
    let nav_str = match doc.viewport.nav_preset {
        NavPreset::Unity => "우클릭+WASD 이동 · Alt+드래그 회전",
        NavPreset::Blender => "휠드래그 회전 · Shift+휠드래그 이동",
    };
    let tool_str = match doc.viewport.active_tool {
        ViewportTool::Select => "선택 [1]",
        ViewportTool::Poke => "찌르기 [2]",
        ViewportTool::SkinDent => "압입 [3]",
        ViewportTool::ClothPin => "의상핀 [4]",
        ViewportTool::HairWind => "바람 [5]",
        ViewportTool::BonePose => "본포즈 [6]",
    };
    let line1 = format!(
        "{}  ·  {}  ·  {:.0} FPS  ·  탄성 {:.1}mm (피크 {:.1}mm)",
        sim.actor.name, shade_str, fps, live_max, peak_max
    );
    let clip_display = if let Some(ext_p) = doc.timeline.external_motion_path.as_deref() {
        let fname = std::path::Path::new(ext_p)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(ext_p);
        format!("외부: {fname}")
    } else {
        doc.timeline.clip.label_ko().to_string()
    };
    let line2 = format!(
        "도구: {tool_str}  ·  {nav_str}  ·  모션: {clip_display}"
    );
    let est_w = (line1.chars().count().max(line2.chars().count()) as f32 * 7.2 + 28.0)
        .clamp(320.0, (rect.width() - 24.0).max(320.0));
    let hud_rect = Rect::from_min_size(
        Pos2::new(rect.left() + 12.0, rect.top() + 12.0),
        EguiVec2::new(est_w, 50.0),
    );
    painter.rect_filled(hud_rect, 7.0, Color32::from_rgba_unmultiplied(14, 17, 24, 188));
    painter.rect_stroke(
        hud_rect,
        7.0,
        Stroke::new(1.0, Color32::from_rgb(56, 66, 86)),
        egui::StrokeKind::Inside,
    );
    painter.text(
        Pos2::new(hud_rect.left() + 12.0, hud_rect.top() + 16.0),
        Align2::LEFT_CENTER,
        line1,
        FontId::proportional(11.5),
        Color32::from_rgb(236, 242, 255),
    );
    painter.text(
        Pos2::new(hud_rect.left() + 12.0, hud_rect.top() + 35.0),
        Align2::LEFT_CENTER,
        line2,
        FontId::proportional(10.5),
        Color32::from_rgb(162, 180, 208),
    );

    // 4. Bottom Always-Visible Quick Keycap Bar (1-second readable camera & tool shortcuts!)
    let items: &[(&str, &str)] = match doc.viewport.nav_preset {
        NavPreset::Unity => &[
            ("우클릭+WASD/QE", "비행(Shift가속)"),
            ("Alt+좌드래그", "회전"),
            ("휠드래그", "이동"),
            ("휠", "줌"),
            ("F", "포커스"),
            ("Space", "재생"),
            ("1-6", "도구"),
            ("Ctrl+Z/Y", "취소/복구"),
            ("H", "전체 단축키"),
        ],
        NavPreset::Blender => &[
            ("휠드래그", "회전"),
            ("Shift+휠드래그", "이동"),
            ("휠", "줌"),
            ("F", "포커스"),
            ("Space", "재생"),
            ("1-6", "도구"),
            ("Ctrl+Z/Y", "취소/복구"),
            ("H", "전체 단축키"),
        ],
    };
    let bar_h = 28.0;
    let bar_margin = 10.0;
    let max_bar_w = (rect.width() - bar_margin * 2.0).max(160.0);
    let key_font = FontId::monospace(10.5);
    let desc_font = FontId::proportional(10.5);

    // Measure pills so the bar auto-fits cleanly without ever clipping off the viewport edge
    let mut laid_out: Vec<(egui::Galley, egui::Galley, f32)> = Vec::new();
    let mut total_w = 14.0f32;
    for &(key_txt, desc_txt) in items {
        let key_g = painter.layout_no_wrap(
            key_txt.to_string(),
            key_font.clone(),
            Color32::from_rgb(236, 244, 255),
        );
        let desc_g = painter.layout_no_wrap(
            desc_txt.to_string(),
            desc_font.clone(),
            Color32::from_rgb(176, 194, 218),
        );
        let pill_w = key_g.size().x + 10.0 + 4.0 + desc_g.size().x + 12.0;
        if total_w + pill_w > max_bar_w && !laid_out.is_empty() {
            break;
        }
        total_w += pill_w;
        laid_out.push(((*key_g).clone(), (*desc_g).clone(), pill_w));
    }

    if !laid_out.is_empty() {
        let bar_w = total_w.min(max_bar_w);
        let bar_x = rect.left() + bar_margin;
        let bar_y = rect.bottom() - bar_h - bar_margin;
        let bar_rect = Rect::from_min_size(Pos2::new(bar_x, bar_y), EguiVec2::new(bar_w, bar_h));
        painter.rect_filled(bar_rect, 7.0, Color32::from_rgba_unmultiplied(12, 16, 24, 214));
        painter.rect_stroke(
            bar_rect,
            7.0,
            Stroke::new(1.0, Color32::from_rgb(62, 76, 102)),
            egui::StrokeKind::Inside,
        );

        let mut cx = bar_rect.left() + 8.0;
        let cy = bar_rect.center().y;
        for (key_g, desc_g, pill_w) in laid_out {
            let cap_w = key_g.size().x + 10.0;
            let cap_h = 18.0;
            let cap_rect = Rect::from_min_size(
                Pos2::new(cx, cy - cap_h * 0.5),
                EguiVec2::new(cap_w, cap_h),
            );
            painter.rect_filled(cap_rect, 4.0, Color32::from_rgb(36, 48, 70));
            painter.rect_stroke(
                cap_rect,
                4.0,
                Stroke::new(1.0, Color32::from_rgb(92, 124, 174)),
                egui::StrokeKind::Inside,
            );
            let kw = key_g.size().x;
            let kh = key_g.size().y;
            painter.galley(
                Pos2::new(cap_rect.left() + (cap_w - kw) * 0.5, cy - kh * 0.5),
                std::sync::Arc::new(key_g),
                Color32::from_rgb(236, 244, 255),
            );
            let dh = desc_g.size().y;
            painter.galley(
                Pos2::new(cap_rect.right() + 4.0, cy - dh * 0.5),
                std::sync::Arc::new(desc_g),
                Color32::from_rgb(176, 194, 218),
            );
            cx += pill_w;
        }
    }
}
