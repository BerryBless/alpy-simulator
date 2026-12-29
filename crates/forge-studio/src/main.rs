#![forbid(unsafe_code)]

mod catalog;
mod cycles_bridge;
mod font;
mod gizmo;
mod nedo_bridge;
mod studio_state;
mod ui;

use crate::cycles_bridge::{
    PosedSceneSnapshot, render_snapshot_cycles, serve_mock_tripo_mcp_stdio,
};
use crate::studio_state::{StudioCore, StudioMcpAdapter, run_headless_proof_suite};
use crate::ui::ForgeStudioApp;
use forge_mcp::serve_stdio;
use forge_render::{ForgeRenderer, create_headless_gpu};
use std::path::PathBuf;

fn main() {
    let args: Vec<String> = std::env::args().collect();

    if args.iter().any(|a| a == "--mock-tripo-mcp") {
        if let Err(e) = serve_mock_tripo_mcp_stdio() {
            eprintln!("Mock Tripo MCP stdio error: {e}");
            std::process::exit(1);
        }
        return;
    }

    if args.iter().any(|a| a == "--precache-catalog-presets") {
        let workers = args
            .iter()
            .position(|a| a == "--workers")
            .and_then(|i| args.get(i + 1))
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(4);
        let cfg = crate::catalog::CatalogConfig::load_default();
        let idx = crate::catalog::CatalogIndex::load_from_config(cfg);
        let ef_n = idx.preset_indices(crate::catalog::CatalogPresetGroup::Endfield).len();
        let sp_n = idx
            .preset_indices(crate::catalog::CatalogPresetGroup::SilverPalace)
            .len();
        println!(
            "FORGE_PRECACHE_START endfield={ef_n} silver_palace={sp_n} total={} workers={workers}",
            ef_n + sp_n
        );
        let (cached, converted, errors) = idx.precache_character_presets(workers);
        println!(
            "FORGE_PRECACHE_DONE cached={cached} converted={converted} errors={errors}"
        );
        std::process::exit(if errors == 0 { 0 } else { 1 });
    }

    if let Some(pos) = args.iter().position(|a| a == "--render-cycles") {
        let out_raw = args
            .get(pos + 1)
            .filter(|s| !s.starts_with("--"))
            .map(String::as_str)
            .unwrap_or("Captures/cycles_render.png");
        let mut core = StudioCore::new("Headless".into(), "CyclesBridge".into())
            .expect("failed to initialize StudioCore for Cycles render");
        for _ in 0..8 {
            core.step_frame(1.0 / 60.0);
        }
        let snap = PosedSceneSnapshot::capture(
            &core.sim,
            core.loaded_weapon.as_ref(),
            &core.camera,
            core.doc.viewport.exposure,
        );
        match render_snapshot_cycles(&snap, out_raw, 1600, 960, 32) {
            Ok(res) => {
                println!(
                    "FORGE_CYCLES_RENDER_OK path={} version={} dims={}x{} verts={} tris={} luma_span={}",
                    res.output_path.display(),
                    res.blender_version,
                    res.width,
                    res.height,
                    res.exported_vertices,
                    res.exported_triangles,
                    res.luma_span
                );
                std::process::exit(0);
            }
            Err(err) => {
                eprintln!("FORGE_CYCLES_RENDER_ERROR: {err}");
                std::process::exit(1);
            }
        }
    }

    if args.iter().any(|a| a == "--proof") {
        let out_dir = args
            .iter()
            .position(|a| a == "--proof")
            .and_then(|i| args.get(i + 1))
            .filter(|s| !s.starts_with("--"))
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("Captures"));

        match run_headless_proof_suite(&out_dir) {
            Ok(report) => {
                println!(
                    "FORGE_RUST_PROOF: overall_pass={} gpu={} backend={} bones={} verts={} squat_diff={:.2}mm sole={:.2}mm toe={:.2}mm pen={:.2}mm slip={:.2}mm jump_pen={:.2}mm jump_land={:.2}mm wrist={:.2}mm cycles={} ext_mcp={} sheet={} nan={}",
                    report.overall_pass,
                    report.gpu_adapter,
                    report.backend,
                    report.unique_bone_count,
                    report.vertex_count,
                    report.squat_contact.max_heel_metatarsal_diff_mm,
                    report.squat_contact.max_sole_clearance_mm,
                    report.squat_contact.max_toe_clearance_mm,
                    report.squat_contact.max_penetration_mm,
                    report.squat_contact.max_horizontal_slip_mm,
                    report.jump_metrics.max_penetration_mm,
                    report.jump_metrics.landing_contact_clearance_mm,
                    report.jump_metrics.max_wrist_step_mm,
                    report.phase4.cycles_render_ok,
                    report.phase4.ext_mcp_roundtrip_ok,
                    report.phase4.contact_sheet_ok,
                    report.nan_count
                );
                if report.overall_pass {
                    println!("FORGE_PHASE1_RUST_PROOF_OK");
                    std::process::exit(0);
                } else {
                    eprintln!("FORGE_PHASE1_RUST_PROOF_FAILED: see {}/proof_report.json", out_dir.display());
                    std::process::exit(2);
                }
            }
            Err(err) => {
                eprintln!("FORGE_PHASE1_RUST_PROOF_ERROR: {err}");
                std::process::exit(1);
            }
        }
    }

    if args.iter().any(|a| a == "--mcp-stdio") {
        let (device, queue, adapter_name, backend_name) =
            create_headless_gpu().expect("failed to initialize headless GPU for MCP stdio");
        let mut core =
            StudioCore::new(adapter_name, backend_name).expect("failed to initialize StudioCore");
        let mut renderer = ForgeRenderer::new(&device, &queue, 1280, 720);
        renderer.upload_actor(&device, &queue, &core.sim.actor);
        core.actor_dirty_for_gpu = false;
        let mut backend = StudioMcpAdapter {
            core: &mut core,
            renderer: &mut renderer,
            device: &device,
            queue: &queue,
            gate: None,
        };
        if let Err(e) = serve_stdio(&mut backend) {
            eprintln!("MCP stdio error: {e}");
            std::process::exit(1);
        }
        return;
    }

    // Opt-in live GUI HTTP MCP bridge: pass `--mcp-bridge` (default 127.0.0.1:17420) or `--bridge-port <port>`.
    let bridge_port = args
        .iter()
        .position(|a| a == "--bridge-port")
        .and_then(|i| args.get(i + 1))
        .and_then(|s| s.parse::<u16>().ok())
        .or_else(|| args.iter().any(|a| a == "--mcp-bridge").then_some(17420));

    let native_options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Physics Forge Studio — Rust Native 3D Physics & Character IDE")
            .with_inner_size([1600.0, 960.0])
            .with_min_inner_size([1024.0, 640.0]),
        renderer: eframe::Renderer::Wgpu,
        ..Default::default()
    };

    eframe::run_native(
        "Physics Forge Studio",
        native_options,
        Box::new(move |cc| Ok(Box::new(ForgeStudioApp::new(cc, bridge_port)))),
    )
    .expect("eframe run_native failed");
}
