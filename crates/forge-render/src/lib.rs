#![forbid(unsafe_code)]

pub mod camera;
pub mod renderer;

pub use camera::OrbitCamera;
pub use renderer::{ForgeRenderer, OffscreenTargets, RenderError, create_headless_gpu};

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
}
