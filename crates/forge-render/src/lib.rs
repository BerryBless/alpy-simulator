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
    use bytemuck::{Pod, Zeroable};
    use forge_core::{OpticsState, SpecimenKind};
    use forge_physics::optics::{build_optics_frame, split_hi_lo};
    use glam::DVec3;
    use wgpu::util::DeviceExt;

    #[repr(C)]
    #[derive(Clone, Copy, Pod, Zeroable)]
    struct OpticsUniformsTest {
        resolution_time: [f32; 4],
        view_right: [f32; 4],
        view_up: [f32; 4],
        view_dir: [f32; 4],
        origin_hi: [f32; 4],
        origin_lo: [f32; 4],
        center_hi: [f32; 4],
        center_lo: [f32; 4],
        lod_exposure: [f32; 4],
        scale_bar: [f32; 4],
        guard: [f32; 4],
    }

    #[repr(C)]
    #[derive(Clone, Copy, Pod, Zeroable)]
    struct GpuProbeOut {
        val0: f32,
        val1: f32,
        val2: f32,
        val3: f32,
    }

    #[test]
    fn gpu_optics_double_single_hardware_precision_verification() {
        let (device, queue, adapter_name, backend) =
            create_headless_gpu().expect("headless GPU for real hardware optics test");
        println!("GPU OPTICS HARDWARE TEST: {adapter_name} ({backend})");

        // Append a compute probe directly onto the REAL production `optics.wgsl` source so we test
        // the EXACT `ds_barrier`, `two_sum_f32`, `two_prod_f32`, `ds_add_1d`, `ds_plane_hit_z`,
        // `ds_cell_frac_1d`, `ds_cell_frac_exact_1d`, and `ds_phase_mod_tau` functions on real GPU hardware!
        let mut wgsl = include_str!("shaders/optics.wgsl").to_string();
        wgsl.push_str(
            r#"
struct ProbeIn {
    hi: f32,
    lo: f32,
    pitch: f32,
    mode: u32,
};
struct ProbeOut {
    val0: f32,
    val1: f32,
    val2: f32,
    val3: f32,
};
@group(1) @binding(0) var<storage, read> probe_in: array<ProbeIn>;
@group(1) @binding(1) var<storage, read_write> probe_out: array<ProbeOut>;

@compute @workgroup_size(1)
fn cs_probe(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let pin = probe_in[idx];
    if (pin.mode == 0u) {
        // Mode 0: Test `ds_cell_frac_exact_1d` at ultra-fine 26.53 nm nano pitch (>2^24 cells!)
        let c = ds_cell_frac_exact_1d(pin.hi, pin.lo, pin.pitch);
        probe_out[idx] = ProbeOut(bitcast<f32>(c.cell_i), c.frac, 0.0, 0.0);
    } else if (pin.mode == 1u) {
        // Mode 1: Test tilted `ds_plane_hit_z` + `corneum` 0.00085mm phase (k=4.3) + `cloth` 0.36mm phase (k=12.0)
        // pin.hi = pixel.x, pin.lo = pixel.y
        let res = opt.resolution_time.xy;
        let lifted_span = opt.view_right.w;
        let inv_lift = opt.view_up.w;
        let span_mm = lifted_span * inv_lift * 1000.0;
        let px = span_mm / max(res.y, 1.0);
        let v = vec2<f32>(pin.hi - 0.5 * res.x, 0.5 * res.y - pin.lo);
        let local_mm = (opt.view_right.xyz * v.x + opt.view_up.xyz * v.y) * px;
        let p_hi = opt.center_hi.xyz;
        let p_lo = opt.center_lo.xyz + local_mm;
        let rd = normalize(opt.view_dir.xyz);
        let hit = ds_plane_hit_z(p_hi, p_lo, rd);
        let cx_skin = ds_cell_frac_1d(hit.hi.x, hit.lo.x, 0.00085);
        let ang_skin = ds_phase_mod_tau(cx_skin.x, cx_skin.y, 4.3, 0.6843662262, 2.909886021e-8);
        let cx_cloth = ds_cell_frac_1d(hit.hi.x, hit.lo.x, 0.36);
        let ang_cloth = ds_phase_mod_tau(cx_cloth.x, cx_cloth.y, 12.0, 1.9098593, 1.7443014144e-8);
        probe_out[idx] = ProbeOut(hit.hi.x, hit.lo.x, ang_skin, ang_cloth);
    }
}
"#,
        );

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("optics_gpu_precision_probe"),
            source: wgpu::ShaderSource::Wgsl(wgsl.into()),
        });

        let opt_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("probe_opt_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let probe_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("probe_io_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("probe_pl"),
            bind_group_layouts: &[Some(&opt_bgl), Some(&probe_bgl)],
            immediate_size: 0,
        });
        let pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("probe_pipe"),
            layout: Some(&pl),
            module: &shader,
            entry_point: Some("cs_probe"),
            compilation_options: Default::default(),
            cache: None,
        });

        #[repr(C)]
        #[derive(Clone, Copy, Pod, Zeroable)]
        struct ProbeIn {
            hi: f32,
            lo: f32,
            pitch: f32,
            mode: u32,
        }

        let nano_pitch = 0.00026_f32 / 9.8_f32;
        let exact_pos_boundary = 26_384_653.0_f64 * (nano_pitch as f64);
        let exact_neg_boundary = -26_384_653.0_f64 * (nano_pitch as f64);
        let cell_cases: [(f64, Option<i32>, &str); 4] = [
            (699.999986_f64, None, "699.999986mm"),
            (-499.99999_f64, None, "-499.99999mm"),
            (exact_pos_boundary, Some(26_384_653), "+26,384,653 boundary"),
            (exact_neg_boundary, Some(-26_384_653), "-26,384,653 boundary"),
        ];

        for &pan_val in &[499.99999_f64, -499.99999_f64] {
            let st = OpticsState {
                enabled: true,
                specimen: SpecimenKind::Skin,
                span_mm: 0.002,
                yaw_rad: 0.5,
                pitch_rad: 0.3,
                pan_mm: [pan_val, -pan_val * 0.5, 0.0],
                ..OpticsState::default()
            };
            let (op, _) = build_optics_frame(&st, 1600, 960, 0.0);
            let gpu_op = OpticsUniformsTest {
                resolution_time: op.resolution_time,
                view_right: op.view_right,
                view_up: op.view_up,
                view_dir: op.view_dir,
                origin_hi: op.origin_hi,
                origin_lo: op.origin_lo,
                center_hi: op.center_hi,
                center_lo: op.center_lo,
                lod_exposure: op.lod_exposure,
                scale_bar: op.scale_bar,
                guard: op.guard,
            };

            let mut inputs = Vec::new();
            for &(val, _, _) in &cell_cases {
                let (h, l) = split_hi_lo(DVec3::new(val, 0.0, 0.0));
                inputs.push(ProbeIn {
                    hi: h.x,
                    lo: l.x,
                    pitch: nano_pitch,
                    mode: 0,
                });
            }
            let pixel_cols = [0.5_f32, 399.5, 799.5, 1200.5, 1599.5];
            for &px_x in &pixel_cols {
                inputs.push(ProbeIn {
                    hi: px_x,
                    lo: 480.5,
                    pitch: 0.0,
                    mode: 1,
                });
            }

            let opt_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("probe_opt_buf"),
                contents: bytemuck::bytes_of(&gpu_op),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let in_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("probe_in_buf"),
                contents: bytemuck::cast_slice(&inputs),
                usage: wgpu::BufferUsages::STORAGE,
            });
            let out_size = (inputs.len() * std::mem::size_of::<GpuProbeOut>()) as u64;
            let out_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("probe_out_buf"),
                size: out_size,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let read_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("probe_read_buf"),
                size: out_size,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });

            let opt_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("probe_opt_bg"),
                layout: &opt_bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: opt_buf.as_entire_binding(),
                }],
            });
            let io_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("probe_io_bg"),
                layout: &probe_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: in_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: out_buf.as_entire_binding(),
                    },
                ],
            });

            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            {
                let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                cpass.set_pipeline(&pipe);
                cpass.set_bind_group(0, &opt_bg, &[]);
                cpass.set_bind_group(1, &io_bg, &[]);
                cpass.dispatch_workgroups(inputs.len() as u32, 1, 1);
            }
            enc.copy_buffer_to_buffer(&out_buf, 0, &read_buf, 0, out_size);
            queue.submit(std::iter::once(enc.finish()));

            let slice = read_buf.slice(..);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            let _ = device.poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            });
            rx.recv().unwrap().unwrap();
            let mapped = slice.get_mapped_range().unwrap();
            let results: &[GpuProbeOut] = bytemuck::cast_slice(&mapped);

            // Verify 추가-01: Ultra-fine 26.53nm nano cell decomposition on REAL GPU hardware!
            for (ci, &(val_mm, expect_cell, label)) in cell_cases.iter().enumerate() {
                let cell_i = results[ci].val0.to_bits() as i32;
                let frac = results[ci].val1 as f64;
                if let Some(exp_c) = expect_cell {
                    assert_eq!(
                        cell_i, exp_c,
                        "GPU 추가-01 {label}: expected cell_i={exp_c}, got {cell_i} (frac={frac})"
                    );
                }
                let rec_mm = (cell_i as f64 + frac) * (nano_pitch as f64);
                let err_nm = (rec_mm - val_mm).abs() * 1_000_000.0;
                assert!(
                    err_nm < 0.001,
                    "GPU 추가-01 {label}: err={err_nm:.6} nm must be < 0.001 nm (cell_i={cell_i}, frac={frac})"
                );
            }

            // Verify 추가-02: Tilted `ds_plane_hit_z`, micro skin phase (0.00085mm), and macro cloth phase (0.36mm) on REAL GPU!
            let px = (op.view_right[3] * op.view_up[3] * 1000.0) / 960.0_f32;
            let rd = glam::Vec3::new(op.view_dir[0], op.view_dir[1], op.view_dir[2]).normalize();
            let dz = rd.z.min(-0.08_f32);
            let tau64 = std::f64::consts::TAU;
            for (pi, &px_x) in pixel_cols.iter().enumerate() {
                let r = results[cell_cases.len() + pi];
                let vx = px_x - 800.0;
                let vy = 480.0 - 480.5;
                let local = glam::Vec3::new(
                    (op.view_right[0] * vx + op.view_up[0] * vy) * px,
                    (op.view_right[1] * vx + op.view_up[1] * vy) * px,
                    (op.view_right[2] * vx + op.view_up[2] * vy) * px,
                );
                let px64 = op.center_hi[0] as f64 + (op.center_lo[0] + local.x) as f64;
                let pz64 = op.center_hi[2] as f64 + (op.center_lo[2] + local.z) as f64;
                let t64 = -pz64 / (dz as f64);
                let ex_x = px64 + (rd.x as f64) * t64;

                let gpu_x = r.val0 as f64 + r.val1 as f64;
                let hit_err_nm = (gpu_x - ex_x).abs() * 1_000_000.0;
                assert!(
                    hit_err_nm < 0.001,
                    "GPU tilted ds_plane_hit_z pan={pan_val} col={px_x}: err={hit_err_nm:.6} nm must be < 0.001 nm"
                );

                // Skin 0.00085 mm phase (k=4.3)
                let ex_skin = (ex_x / (0.00085_f32 as f64)) * 4.3_f64;
                let mut d_skin = (r.val2 as f64 - ex_skin).rem_euclid(tau64);
                if d_skin > std::f64::consts::PI {
                    d_skin -= tau64;
                }
                let skin_nm = (d_skin.abs() / 4.3_f64) * (0.00085_f32 as f64) * 1_000_000.0;
                assert!(
                    skin_nm < 0.001,
                    "GPU 추가-02 skin 0.00085mm phase pan={pan_val} col={px_x}: err={skin_nm:.6} nm must be < 0.001 nm"
                );

                // Cloth 0.36 mm phase (k=12.0)
                let ex_cloth = (ex_x / (0.36_f32 as f64)) * 12.0_f64;
                let mut d_cloth = (r.val3 as f64 - ex_cloth).rem_euclid(tau64);
                if d_cloth > std::f64::consts::PI {
                    d_cloth -= tau64;
                }
                let cloth_nm = (d_cloth.abs() / 12.0_f64) * (0.36_f32 as f64) * 1_000_000.0;
                assert!(
                    d_cloth.abs() < 1e-6 && cloth_nm < 0.05,
                    "GPU 추가-02 cloth 0.36mm phase pan={pan_val} col={px_x}: err={cloth_nm:.6} nm, d_rad={d_cloth:.3e}"
                );
            }
            drop(mapped);
            read_buf.unmap();
        }
    }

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
