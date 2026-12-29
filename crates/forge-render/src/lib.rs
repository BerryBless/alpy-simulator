#![forbid(unsafe_code)]

pub mod camera;
pub mod renderer;

pub use camera::OrbitCamera;
pub use renderer::{ForgeRenderer, OffscreenTargets, RenderError, create_headless_gpu};

/// Consecutive-frame GPU render temporal stability & flicker metrics.
#[derive(Debug, Clone, Default)]
pub struct ConsecutiveFlickerMetrics {
    pub frames_evaluated: u32,
    pub max_frame_luma_delta: f32,
    pub median_luma_delta: f32,
    pub min_centered_delta: f32,
    pub max_global_luma_strobe: f32,
    pub max_flash_revert_pixel_pct: f32,
    pub max_strobe_pixel_pct: f32,
    pub min_frame_luma_span: u8,
    pub min_active_pixel_pct: f32,
    pub max_single_frame_jump_pct: f32,
    pub active_motion_frames: u32,
    pub ok: bool,
}

/// Measures back-to-back pixel brightness continuity, real spatial motion across EVERY frame pair
/// (via mean-centered residual delta so uniform exposure oscillation cannot spoof motion),
/// global brightness oscillation rejection, single-frame flash rejection, and 4-frame temporal
/// strobe/flicker (pixels whose luminance oscillates in opposite directions across two consecutive
/// frame steps by `> 0.10`). Requires `>= 4` frames.
pub fn measure_consecutive_frame_flicker(
    frames: &[Vec<u8>],
    width: u32,
    height: u32,
) -> ConsecutiveFlickerMetrics {
    let px_count = (width as usize).saturating_mul(height as usize);
    // L-02: Require at least 4 frames so the 4-frame 2-sign-flip strobe window ALWAYS executes!
    if frames.len() < 4 || px_count == 0 {
        return ConsecutiveFlickerMetrics::default();
    }
    let expected_len = px_count * 4;
    let mut lumas: Vec<Vec<f32>> = Vec::with_capacity(frames.len());
    let mut frame_means: Vec<f32> = Vec::with_capacity(frames.len());
    let mut min_span = 255u8;
    let mut min_active_pixel_pct = 100.0f32;
    for buf in frames {
        if buf.len() != expected_len {
            return ConsecutiveFlickerMetrics::default();
        }
        let mut l = Vec::with_capacity(px_count);
        let mut lo = 255u8;
        let mut hi = 0u8;
        let mut mean_sum = 0.0f64;
        for px in buf.chunks_exact(4) {
            let y = 0.2126 * (px[0] as f32) + 0.7152 * (px[1] as f32) + 0.0722 * (px[2] as f32);
            let y_u8 = y.round().clamp(0.0, 255.0) as u8;
            lo = lo.min(y_u8);
            hi = hi.max(y_u8);
            let yn = y / 255.0;
            mean_sum += yn as f64;
            l.push(yn);
        }
        let bg_luma = l[0];
        let active_px = l.iter().filter(|&&y| (y - bg_luma).abs() > 0.05).count();
        min_active_pixel_pct = min_active_pixel_pct.min((active_px as f32 / px_count as f32) * 100.0);
        min_span = min_span.min(hi.saturating_sub(lo));
        frame_means.push((mean_sum / px_count as f64) as f32);
        lumas.push(l);
    }

    let mut max_frame_luma_delta = 0.0f32;
    let mut min_centered_delta = f32::INFINITY;
    let mut max_single_frame_jump_pct = 0.0f32;
    let mut frame_deltas: Vec<f32> = Vec::with_capacity(lumas.len().saturating_sub(1));
    let mut active_motion_frames = 0u32;
    for t in 1..lumas.len() {
        let signed_mean_shift = frame_means[t] - frame_means[t - 1];
        let mut sum = 0.0f64;
        let mut centered_sum = 0.0f64;
        let mut jump_px = 0usize;
        for i in 0..px_count {
            let diff = lumas[t][i] - lumas[t - 1][i];
            let ad = diff.abs();
            sum += ad as f64;
            centered_sum += (diff - signed_mean_shift).abs() as f64;
            if ad > 0.25 {
                jump_px += 1;
            }
        }
        let mean_delta = (sum / px_count as f64) as f32;
        let centered_delta = (centered_sum / px_count as f64) as f32;
        // H2-04: Count real spatial motion (mean-centered residual > 0.0002) so uniform brightness
        // oscillation on a static scene CANNOT masquerade as motion!
        if centered_delta > 0.0002 {
            active_motion_frames += 1;
        }
        min_centered_delta = min_centered_delta.min(centered_delta);
        frame_deltas.push(mean_delta);
        max_frame_luma_delta = max_frame_luma_delta.max(mean_delta);
        max_single_frame_jump_pct =
            max_single_frame_jump_pct.max((jump_px as f32 / px_count as f32) * 100.0);
    }
    if !min_centered_delta.is_finite() {
        min_centered_delta = 0.0;
    }
    let mut sorted_deltas = frame_deltas.clone();
    sorted_deltas.sort_by(|a, b| a.total_cmp(b));
    let median_delta = sorted_deltas[sorted_deltas.len() / 2];

    // H2-04: Global exposure / brightness oscillation detector (alternating frame-mean luma flips)
    let mut max_global_luma_strobe = 0.0f32;
    for t in 1..(frame_means.len().saturating_sub(1)) {
        let dm0 = frame_means[t] - frame_means[t - 1];
        let dm1 = frame_means[t + 1] - frame_means[t];
        if dm0 * dm1 < 0.0 {
            max_global_luma_strobe = max_global_luma_strobe.max(dm0.abs().min(dm1.abs()));
        }
    }

    // H2-04: Single-frame flash-and-revert detector (`|d0| > 0.20 && |d1| > 0.20 && d0 * d1 < 0`):
    // catches even a localized 1% white flash INSIDE a bright moving object (`RGB(200,190,180) -> white`,
    // luma delta 0.2494) without penalizing sub-0.20 thin hair/lace AA edges!
    let mut max_flash_revert_pixel_pct = 0.0f32;
    for t in 1..(lumas.len().saturating_sub(1)) {
        let mut revert = 0usize;
        for i in 0..px_count {
            let d0 = lumas[t][i] - lumas[t - 1][i];
            let d1 = lumas[t + 1][i] - lumas[t][i];
            if d0.abs() > 0.20 && d1.abs() > 0.20 && (d0 * d1) < 0.0 {
                revert += 1;
            }
        }
        let pct = (revert as f32 / px_count as f32) * 100.0;
        max_flash_revert_pixel_pct = max_flash_revert_pixel_pct.max(pct);
    }

    // True 4-frame alternating strobe/flicker detector (Z-fighting, alpha cutout strobe, bone ping-pong):
    // Requires TWO consecutive opposite-sign brightness jumps (`d0 * d1 < 0 && d1 * d2 < 0`, all |d| > 0.10),
    // cleanly distinguishing true flicker from a smooth 1px thin hair/lace strand moving across a pixel once!
    let mut max_strobe_pixel_pct = 0.0f32;
    for t in 1..(lumas.len().saturating_sub(2)) {
        let mut strobe = 0usize;
        for i in 0..px_count {
            let d0 = lumas[t][i] - lumas[t - 1][i];
            let d1 = lumas[t + 1][i] - lumas[t][i];
            let d2 = lumas[t + 2][i] - lumas[t + 1][i];
            if d0.abs() > 0.10
                && d1.abs() > 0.10
                && d2.abs() > 0.10
                && (d0 * d1) < 0.0
                && (d1 * d2) < 0.0
            {
                strobe += 1;
            }
        }
        let pct = (strobe as f32 / px_count as f32) * 100.0;
        max_strobe_pixel_pct = max_strobe_pixel_pct.max(pct);
    }

    // H-04 + H2-04: Reject blank/1-pixel frames (`min_active_pixel_pct >= 3.0%`), static/frozen pairs
    // (`active_motion_frames == frames.len() - 1` & `min_centered_delta > 0.0002` & `median_delta > 0.0003`),
    // global brightness oscillation (`max_global_luma_strobe < 0.008`), single-frame flash-and-revert
    // (`max_flash_revert_pixel_pct < 0.50%`), single-frame jumps (`max_single_frame_jump_pct < 2.0%`),
    // and 4-frame pixel strobe (`max_strobe_pixel_pct < 0.25%`)!
    let ok = min_span >= 16
        && min_active_pixel_pct >= 3.0
        && median_delta > 0.0003
        && min_centered_delta > 0.0002
        && (active_motion_frames as usize) == frames.len().saturating_sub(1)
        && max_global_luma_strobe < 0.008
        && max_flash_revert_pixel_pct < 0.50
        && max_single_frame_jump_pct < 2.0
        && max_frame_luma_delta < 0.05
        && max_frame_luma_delta <= (median_delta * 8.0).max(0.015)
        && max_strobe_pixel_pct < 0.25;
    ConsecutiveFlickerMetrics {
        frames_evaluated: frames.len() as u32,
        max_frame_luma_delta,
        median_luma_delta: median_delta,
        min_centered_delta,
        max_global_luma_strobe,
        max_flash_revert_pixel_pct,
        max_strobe_pixel_pct,
        min_frame_luma_span: min_span,
        min_active_pixel_pct,
        max_single_frame_jump_pct,
        active_motion_frames,
        ok,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_consecutive_16f_render_zero_flicker_verification() {
        let (device, queue, adapter_name, backend) =
            create_headless_gpu().expect("headless GPU for consecutive flicker test");
        println!("GPU FLICKER TEST: {adapter_name} ({backend})");
        let actor = forge_assets::load_actor_by_id_or_path("alet_default").expect("load Alet");
        let mut doc = forge_core::ForgeDocument::default();
        doc.timeline.clip = forge_core::MotionClipId::DeepSquat;
        doc.timeline.paused = false;
        doc.cloth.enabled = true;
        doc.hair.enabled = true;
        let mut sim = forge_physics::SimulationEngine::new(actor, &doc);
        let mut renderer = ForgeRenderer::new(&device, &queue, 640, 384);
        renderer.upload_actor(&device, &queue, &sim.actor);
        let camera = OrbitCamera::from_state(doc.camera.clone());

        // Warmup 6 frames so cloth/hair reach smooth motion before sampling consecutive frames
        for _ in 0..6 {
            sim.step(&mut doc, 1.0 / 60.0);
        }
        let mut frames = Vec::with_capacity(16);
        for _ in 0..16 {
            sim.step(&mut doc, 1.0 / 60.0);
            renderer.render_frame(&device, &queue, &camera, &doc, &sim);
            let rgba = renderer
                .read_resolve_rgba(&device, &queue)
                .expect("readback consecutive frame");
            frames.push(rgba);
        }
        let fm = measure_consecutive_frame_flicker(&frames, 640, 384);
        println!(
            "GPU 16F FLICKER: frames={} max_luma_delta={:.5} max_strobe_pct={:.4}% flash_revert={:.4}% min_span={}",
            fm.frames_evaluated, fm.max_frame_luma_delta, fm.max_strobe_pixel_pct, fm.max_flash_revert_pixel_pct, fm.min_frame_luma_span
        );
        assert_eq!(fm.frames_evaluated, 16);
        assert!(
            fm.ok,
            "consecutive GPU render flicker gate failed: luma_delta={:.5} strobe_pct={:.4}% flash_revert={:.4}% min_span={} active_px={:.2}% jump_pct={:.2}% motion_frames={}",
            fm.max_frame_luma_delta,
            fm.max_strobe_pixel_pct,
            fm.max_flash_revert_pixel_pct,
            fm.min_frame_luma_span,
            fm.min_active_pixel_pct,
            fm.max_single_frame_jump_pct,
            fm.active_motion_frames
        );
    }

    #[test]
    fn flicker_detector_rejects_blank_static_and_single_frame_flash_counterexamples() {
        let (w, h) = (640u32, 384u32);
        let len = (w * h * 4) as usize;

        // L-02: 3 frames must be rejected (requires >= 4 for 4-frame strobe window)
        let f3 = vec![vec![128u8; len]; 3];
        assert!(!measure_consecutive_frame_flicker(&f3, w, h).ok);

        // H-04 (1): Pure black
        let black = vec![vec![0u8; len]; 16];
        assert!(!measure_consecutive_frame_flicker(&black, w, h).ok);

        // H-04 (2): Black background + 1 fixed white pixel (span=255, delta=0)
        let mut one_px = vec![0u8; len];
        one_px[400] = 255;
        one_px[401] = 255;
        one_px[402] = 255;
        one_px[403] = 255;
        assert!(!measure_consecutive_frame_flicker(&vec![one_px; 16], w, h).ok);

        // H-04 (3): Identical high-contrast static checkerboard (span=255, zero motion)
        let mut checker = vec![0u8; len];
        for y in 0..h as usize {
            for x in 0..w as usize {
                let c = if ((x / 8) + (y / 8)) % 2 == 0 { 240 } else { 15 };
                let idx = (y * w as usize + x) * 4;
                checker[idx] = c;
                checker[idx + 1] = c;
                checker[idx + 2] = c;
                checker[idx + 3] = 255;
            }
        }
        assert!(!measure_consecutive_frame_flicker(&vec![checker.clone(); 16], w, h).ok);

        // H-04 (4): Smoothly moving scene with a single-frame 10,000-pixel bright flash!
        let mut flash_seq = Vec::with_capacity(16);
        for t in 0..16usize {
            let mut img = vec![20u8; len];
            for y in 40..320usize {
                for x in (100 + t * 2)..(260 + t * 2) {
                    let idx = (y * w as usize + x) * 4;
                    img[idx] = 200;
                    img[idx + 1] = 190;
                    img[idx + 2] = 180;
                    img[idx + 3] = 255;
                }
            }
            if t == 8 {
                for px_i in 0..10_000usize {
                    let idx = px_i * 4;
                    img[idx] = 255;
                    img[idx + 1] = 255;
                    img[idx + 2] = 255;
                    img[idx + 3] = 255;
                }
            }
            flash_seq.push(img);
        }
        let fm = measure_consecutive_frame_flicker(&flash_seq, w, h);
        assert!(
            !fm.ok,
            "H-04: single-frame 10,000-pixel flash must be rejected (jump_pct={:.2}%, max_delta={:.5})",
            fm.max_single_frame_jump_pct, fm.max_frame_luma_delta
        );

        // H2-04 (5): 4-frame static checkerboard where ONLY frame 1 has 1% pixels flashed white!
        let mut static_4_flash = vec![checker.clone(); 4];
        let one_pct_px = ((w * h) as usize) / 100;
        for px_i in 0..one_pct_px {
            let idx = px_i * 4;
            static_4_flash[1][idx] = 255;
            static_4_flash[1][idx + 1] = 255;
            static_4_flash[1][idx + 2] = 255;
            static_4_flash[1][idx + 3] = 255;
        }
        let fm5 = measure_consecutive_frame_flicker(&static_4_flash, w, h);
        assert!(
            !fm5.ok,
            "H2-04: 4-frame static grid with 1% single-frame white flash must be rejected (motion_frames={}, min_centered={:.6}, jump_pct={:.2}%)",
            fm5.active_motion_frames, fm5.min_centered_delta, fm5.max_single_frame_jump_pct
        );

        // H2-04 (6): 16-frame static checkerboard with global brightness oscillating +/-12 levels every frame!
        let mut global_osc = Vec::with_capacity(16);
        for t in 0..16usize {
            let mut img = checker.clone();
            let shift: i32 = if t % 2 == 0 { 0 } else { 12 };
            for px in img.chunks_exact_mut(4) {
                px[0] = (px[0] as i32 + shift).clamp(0, 255) as u8;
                px[1] = (px[1] as i32 + shift).clamp(0, 255) as u8;
                px[2] = (px[2] as i32 + shift).clamp(0, 255) as u8;
            }
            global_osc.push(img);
        }
        let fm6 = measure_consecutive_frame_flicker(&global_osc, w, h);
        assert!(
            !fm6.ok,
            "H2-04: 16-frame static grid with +/-12/255 global brightness oscillation must be rejected (min_centered={:.6}, global_strobe={:.5})",
            fm6.min_centered_delta, fm6.max_global_luma_strobe
        );

        // H2-04 (7): Smoothly moving scene with a localized 1% single-frame white flash (flash-and-revert)!
        let mut moving_1pct_flash = Vec::with_capacity(16);
        for t in 0..16usize {
            let mut img = vec![20u8; len];
            for y in 40..320usize {
                for x in (100 + t * 2)..(260 + t * 2) {
                    let idx = (y * w as usize + x) * 4;
                    img[idx] = 200;
                    img[idx + 1] = 190;
                    img[idx + 2] = 180;
                    img[idx + 3] = 255;
                }
            }
            if t == 6 {
                for px_i in 0..one_pct_px {
                    let idx = px_i * 4;
                    img[idx] = 255;
                    img[idx + 1] = 255;
                    img[idx + 2] = 255;
                    img[idx + 3] = 255;
                }
            }
            moving_1pct_flash.push(img);
        }
        let fm7 = measure_consecutive_frame_flicker(&moving_1pct_flash, w, h);
        assert!(
            !fm7.ok,
            "H2-04: moving scene with 1% single-frame flash must be rejected (flash_revert={:.2}%)",
            fm7.max_flash_revert_pixel_pct
        );

        // H2-04 (8): Exact 600x400 moving bright object `RGB(200,190,180)` with 1% (60x40 = 2400px)
        // white flash INSIDE the moving object itself (`delta = 0.249396`)!
        let (bw, bh) = (600u32, 400u32);
        let blen = (bw * bh * 4) as usize;
        let mut bright_obj_flash = Vec::with_capacity(16);
        for t in 0..16usize {
            let mut img = vec![20u8; blen];
            for y in 40..340usize {
                for x in (80 + t * 2)..(300 + t * 2) {
                    let idx = (y * bw as usize + x) * 4;
                    img[idx] = 200;
                    img[idx + 1] = 190;
                    img[idx + 2] = 180;
                    img[idx + 3] = 255;
                }
            }
            if t == 6 {
                for y in 120..160usize {
                    for x in (130 + t * 2)..(190 + t * 2) {
                        let idx = (y * bw as usize + x) * 4;
                        img[idx] = 255;
                        img[idx + 1] = 255;
                        img[idx + 2] = 255;
                        img[idx + 3] = 255;
                    }
                }
            }
            bright_obj_flash.push(img);
        }
        let fm8 = measure_consecutive_frame_flicker(&bright_obj_flash, bw, bh);
        assert!(
            !fm8.ok && fm8.max_flash_revert_pixel_pct >= 0.9,
            "H2-04: 1% white flash INSIDE bright moving object must be rejected (flash_revert={:.2}%)",
            fm8.max_flash_revert_pixel_pct
        );
    }
}
