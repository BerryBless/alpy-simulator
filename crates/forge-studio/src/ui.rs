use crate::catalog::{
    CatalogConfig, CatalogIndex, CatalogMotionClip, CatalogMotionIndex, CatalogPresetGroup,
    CatalogSourceEntry, ModelFormat, MotionSourceKind, convert_blend_to_cached_glb_cancellable,
    find_cached_blend_glb,
};
use crate::cycles_bridge::{
    PosedSceneSnapshot, find_blender_executable, query_blender_version_cancellable,
    render_snapshot_cycles_cancellable, verify_external_mcp_host_roundtrip_cancellable,
};
use crate::font::{apply_pro_dcc_theme, configure_korean_fonts};
use crate::gizmo::draw_viewport_overlays;
use crate::studio_state::{StudioCore, StudioMcpAdapter};
use egui::{Color32, Key, PointerButton, RichText, TextureId};
use egui_dock::{DockArea, DockState, NodeIndex, Style, TabViewer};
use egui_plot::{Legend, Line, Plot, PlotPoints};
use forge_assets::BuiltinAssetPaths;
use forge_core::{
    ActionSource, BODY_CHANNEL_LABELS_KO, BODY_PRESET_NAMES, CameraState, ForgeCommand,
    ForgeDocument, ForgeRanges, HairPreset, LightingPreset, MotionClipId, NavPreset,
    SOFT_REGION_LABELS_KO, ShadingMode, SoftPhysicsPreset, TextileKind, ViewportTool,
};
use forge_mcp::{
    ExternalMcpCallArgs, ExternalMcpHost, JsonRpcResponse, LiveHttpBridge, RpcGate,
    dispatch_jsonrpc,
};
use forge_physics::{VTUBER_EXPRESSION_NAMES, VTUBER_VOWEL_NAMES, WAVEFORM_LEN};
use forge_render::ForgeRenderer;
use glam::Vec2;
use std::collections::HashSet;
use std::path::PathBuf;
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DockTab {
    Outliner,
    Catalog,
    Viewport,
    InspectorSoft,
    InspectorHairCloth,
    InspectorBody,
    InspectorMotion,
    InspectorVtuber,
    InspectorExt,
    TimelineWaveform,
    AiActionLog,
}

impl DockTab {
    fn title(self) -> &'static str {
        match self {
            DockTab::Outliner => "캐릭터",
            DockTab::Catalog => "카탈로그",
            DockTab::Viewport => "3D 뷰포트",
            DockTab::InspectorSoft => "연조직",
            DockTab::InspectorHairCloth => "헤어·옷",
            DockTab::InspectorBody => "체형",
            DockTab::InspectorMotion => "모션",
            DockTab::InspectorVtuber => "표정",
            DockTab::InspectorExt => "렌더·AI",
            DockTab::TimelineWaveform => "타임라인",
            DockTab::AiActionLog => "AI 로그",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CatalogFormatFilter {
    All,
    GlbVrm,
    FbxObj,
    Pmx,
    Blend,
}

struct CatalogUiState {
    index: CatalogIndex,
    motion_index: CatalogMotionIndex,
    motion_source_tab: MotionSourceKind,
    selected_motion_group: Option<usize>,
    cached_motion_group_idx: Option<usize>,
    cached_motion_clips: Vec<CatalogMotionClip>,
    motion_search: String,
    search: String,
    preset_search: String,
    source_filter: Option<String>,
    format_filter: CatalogFormatFilter,
    thumb_cache: std::collections::HashMap<PathBuf, Option<egui::TextureHandle>>,
}

impl CatalogUiState {
    fn load_default() -> Self {
        let cfg = CatalogConfig::load_default();
        let motion_index = CatalogMotionIndex::discover_from_config(&cfg);
        let first_sp = motion_index
            .group_indices(MotionSourceKind::SilverPalacePsa)
            .first()
            .copied();
        let first_ef = motion_index
            .group_indices(MotionSourceKind::EndfieldBin)
            .first()
            .copied();
        let (motion_source_tab, selected_motion_group) = if let Some(i) = first_sp {
            (MotionSourceKind::SilverPalacePsa, Some(i))
        } else if let Some(i) = first_ef {
            (MotionSourceKind::EndfieldBin, Some(i))
        } else {
            (MotionSourceKind::CatalogOther, None)
        };
        Self {
            index: CatalogIndex::load_from_config(cfg),
            motion_index,
            motion_source_tab,
            selected_motion_group,
            cached_motion_group_idx: None,
            cached_motion_clips: Vec::new(),
            motion_search: String::new(),
            search: String::new(),
            preset_search: String::new(),
            source_filter: None,
            format_filter: CatalogFormatFilter::All,
            thumb_cache: std::collections::HashMap::new(),
        }
    }

    fn reload(&mut self, cfg: CatalogConfig) {
        self.motion_index = CatalogMotionIndex::discover_from_config(&cfg);
        self.index = CatalogIndex::load_from_config(cfg);
        self.selected_motion_group = self
            .motion_index
            .group_indices(self.motion_source_tab)
            .first()
            .copied();
        self.cached_motion_group_idx = None;
        self.cached_motion_clips.clear();
        if let Some(ref sf) = self.source_filter
            && !self.index.source_labels.contains(sf)
        {
            self.source_filter = None;
        }
        self.thumb_cache.clear();
    }

    fn ensure_motion_group_loaded(&mut self) {
        if self.selected_motion_group == self.cached_motion_group_idx {
            return;
        }
        self.cached_motion_group_idx = self.selected_motion_group;
        self.cached_motion_clips = self
            .selected_motion_group
            .and_then(|idx| self.motion_index.groups.get(idx))
            .map(CatalogMotionIndex::scan_group_clips)
            .unwrap_or_default();
    }

    fn thumb_for(&mut self, ctx: &egui::Context, path: &PathBuf) -> Option<egui::TextureId> {
        if let Some(entry) = self.thumb_cache.get(path) {
            return entry.as_ref().map(|h| h.id());
        }
        if self.thumb_cache.len() >= 256 {
            self.thumb_cache.clear();
        }
        let handle = image::open(path).ok().map(|img| {
            let thumb = img.thumbnail(88, 88).to_rgba8();
            let (w, h) = thumb.dimensions();
            let color = egui::ColorImage::from_rgba_unmultiplied([w as usize, h as usize], thumb.as_raw());
            ctx.load_texture(
                format!("cat_thumb_{}", path.display()),
                color,
                egui::TextureOptions::LINEAR,
            )
        });
        let id = handle.as_ref().map(|h| h.id());
        self.thumb_cache.insert(path.clone(), handle);
        id
    }
}

enum BgJobOutcome {
    Message(String),
    LoadConvertedActor {
        actor_path: String,
        message: String,
        preferred_shading: Option<ShadingMode>,
    },
}

struct BgJobHandle {
    rx: std::sync::mpsc::Receiver<Result<BgJobOutcome, String>>,
    cancel: std::sync::Arc<std::sync::atomic::AtomicBool>,
    join: Option<std::thread::JoinHandle<()>>,
}

impl BgJobHandle {
    fn cancel_and_join(&mut self) {
        self.cancel
            .store(true, std::sync::atomic::Ordering::SeqCst);
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}

pub struct ForgeStudioApp {
    core: StudioCore,
    renderer: ForgeRenderer,
    viewport_tex_id: TextureId,
    dock_state: DockState<DockTab>,
    http_bridge: Option<LiveHttpBridge>,
    last_frame: Instant,
    fps_smooth: f32,
    pending_cmd: Vec<ForgeCommand>,
    session_path: PathBuf,
    viewport_drag_owner: Option<PointerButton>,
    camera_drag_start: Option<CameraState>,
    physical_keys_down: HashSet<Key>,
    bg_job: Option<BgJobHandle>,
    blender_probe_rx: Option<std::sync::mpsc::Receiver<String>>,
    blender_probe_cancel: std::sync::Arc<std::sync::atomic::AtomicBool>,
    blender_probe_join: Option<std::thread::JoinHandle<()>>,
    ext_mcp_jobs: Vec<(
        std::sync::Arc<std::sync::atomic::AtomicBool>,
        std::thread::JoinHandle<()>,
    )>,
    blender_label: String,
    catalog: CatalogUiState,
    show_shortcuts: bool,
}

impl Drop for ForgeStudioApp {
    fn drop(&mut self) {
        // M-05: Signal cancellation and join EVERY active background Cycles, Blender-probe, and
        // live external-MCP thread so `ChildGuard` kills & reaps all subprocesses and cleans tempdirs!
        if let Some(mut job) = self.bg_job.take() {
            job.cancel_and_join();
        }
        self.blender_probe_cancel
            .store(true, std::sync::atomic::Ordering::SeqCst);
        if let Some(j) = self.blender_probe_join.take() {
            let _ = j.join();
        }
        for (cancel, j) in self.ext_mcp_jobs.drain(..) {
            cancel.store(true, std::sync::atomic::Ordering::SeqCst);
            let _ = j.join();
        }
        self.core.nedo_cloth.shutdown();
    }
}

fn build_default_dock_state() -> DockState<DockTab> {
    // L-01: Blender 5.0 5-Zone Layout:
    // Left Outliner (full height) | Center Viewport (top) + Timeline/AiLog (bottom ONLY under viewport!) | Right Inspector (full height)
    let mut dock_state = DockState::new(vec![DockTab::Viewport]);
    let surface = dock_state.main_surface_mut();
    let [center_left, _right] = surface.split_right(
        NodeIndex::root(),
        0.76,
        vec![
            DockTab::InspectorSoft,
            DockTab::InspectorHairCloth,
            DockTab::InspectorBody,
            DockTab::InspectorMotion,
            DockTab::InspectorVtuber,
            DockTab::InspectorExt,
        ],
    );
    let [viewport_idx, _left] = surface.split_left(
        center_left,
        0.24,
        vec![DockTab::Outliner, DockTab::Catalog],
    );
    let [_, _bottom] = surface.split_below(
        viewport_idx,
        0.74,
        vec![DockTab::TimelineWaveform, DockTab::AiActionLog],
    );
    dock_state
}

impl ForgeStudioApp {
    pub fn new(cc: &eframe::CreationContext<'_>, bridge_port: Option<u16>) -> Self {
        configure_korean_fonts(&cc.egui_ctx);
        apply_pro_dcc_theme(&cc.egui_ctx);

        let wgpu_state = cc
            .wgpu_render_state
            .as_ref()
            .expect("eframe must run with wgpu backend");
        let adapter_info = wgpu_state.adapter.get_info();
        // H04: Graceful startup fallback if default assets are missing (never panics!)
        let mut core = StudioCore::new_with_fallback(
            adapter_info.name,
            format!("{:?}", adapter_info.backend),
        );
        // Auto-enable NVIDIA NeDO GPU cloth bridge when locally available (falls back cleanly to
        // Pure Rust on non-CUDA / non-NeDO machines!)
        if core.nedo_cloth.is_available() {
            core.set_nedo_cloth_enabled(true);
        }

        let mut renderer = ForgeRenderer::new(&wgpu_state.device, &wgpu_state.queue, 1024, 640);
        renderer.upload_actor(&wgpu_state.device, &wgpu_state.queue, &core.sim.actor);
        core.actor_dirty_for_gpu = false;

        let viewport_tex_id = wgpu_state.renderer.write().register_native_texture(
            &wgpu_state.device,
            &renderer.targets.resolve_view,
            wgpu::FilterMode::Linear,
        );

        let dock_state = build_default_dock_state();

        // H-02: NEVER print the Bearer auth token to stderr/stdout! Persist atomically and verify result!
        let http_bridge = bridge_port.and_then(|p| {
            let b = LiveHttpBridge::start(p).ok()?;
            let token_dir = PathBuf::from("Sessions");
            let save_res = std::fs::create_dir_all(&token_dir).and_then(|_| {
                let token_path = token_dir.join(".mcp_bridge_token");
                let mut tmp = tempfile::NamedTempFile::new_in(&token_dir)?;
                use std::io::Write;
                tmp.write_all(b.auth_token.as_bytes())?;
                tmp.as_file().sync_all()?;
                tmp.persist(&token_path).map_err(|e| e.error)?;
                Ok(())
            });
            match save_res {
                Ok(()) => eprintln!(
                    "FORGE_MCP_HTTP_BRIDGE listening on http://{} (Bearer token saved to Sessions/.mcp_bridge_token)",
                    b.bound_addr
                ),
                Err(e) => eprintln!(
                    "FORGE_MCP_HTTP_BRIDGE listening on http://{} (WARNING: failed to save Bearer token file: {e})",
                    b.bound_addr
                ),
            }
            Some(b)
        });
        let session_path = PathBuf::from("Sessions").join("last_session.forge.json");
        // L-01 + M-05: Probe Blender version asynchronously with cancellation support on shutdown!
        let (probe_tx, probe_rx) = std::sync::mpsc::channel();
        let probe_cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let probe_cancel_worker = std::sync::Arc::clone(&probe_cancel);
        let probe_join = std::thread::spawn(move || {
            let label = find_blender_executable()
                .and_then(|p| query_blender_version_cancellable(&p, Some(&probe_cancel_worker)).ok())
                .unwrap_or_else(|| "미탐지 (FORGE_BLENDER_EXE 설정 가능)".to_string());
            let _ = probe_tx.send(label);
        });

        Self {
            core,
            renderer,
            viewport_tex_id,
            dock_state,
            http_bridge,
            last_frame: Instant::now(),
            fps_smooth: 60.0,
            pending_cmd: Vec::new(),
            session_path,
            viewport_drag_owner: None,
            camera_drag_start: None,
            physical_keys_down: HashSet::new(),
            bg_job: None,
            blender_probe_rx: Some(probe_rx),
            blender_probe_cancel: probe_cancel,
            blender_probe_join: Some(probe_join),
            ext_mcp_jobs: Vec::new(),
            blender_label: "탐지 중...".to_string(),
            catalog: CatalogUiState::load_default(),
            show_shortcuts: false,
        }
    }

    fn process_pending_commands(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        let cmds = std::mem::take(&mut self.pending_cmd);
        for c in cmds {
            if let Err(err) = self.core.execute(c, ActionSource::Human) {
                self.core.status_banner = format!("오류: {err}");
            }
        }
        if self.core.actor_dirty_for_gpu {
            self.renderer
                .upload_actor(device, queue, &self.core.sim.actor);
            self.core.actor_dirty_for_gpu = false;
        }
        if self.core.weapon_dirty_for_gpu {
            self.renderer
                .upload_weapon_prop(device, queue, self.core.loaded_weapon.clone());
            self.core.weapon_dirty_for_gpu = false;
        }
    }

    fn poll_live_mcp_bridge(&mut self, wgpu_state: &egui_wgpu::RenderState) {
        let Some(bridge) = self.http_bridge.as_ref() else {
            return;
        };
        while let Ok(pending) = bridge.rx.try_recv() {
            // M4-06: Skip any RPC whose HTTP request already timed out before starting!
            {
                let g = pending.gate.lock().unwrap_or_else(|e| e.into_inner());
                if *g == RpcGate::TimedOut {
                    continue;
                }
            }
            // H05: Never block the UI render loop waiting on an external MCP subprocess!
            if pending.request.method == "tools/call"
                && pending
                    .request
                    .params
                    .get("name")
                    .and_then(|v| v.as_str())
                    == Some("forge_call_external_mcp")
            {
                let id = pending.request.id.clone();
                let args_val = pending
                    .request
                    .params
                    .get("arguments")
                    .cloned()
                    .unwrap_or_default();
                let parsed: Result<ExternalMcpCallArgs, _> = serde_json::from_value(args_val);
                let reply = pending.reply;
                match parsed {
                    Ok(args) => {
                        let cfg = self
                            .core
                            .trusted_mcps
                            .servers
                            .iter()
                            .find(|s| s.name == args.server_name)
                            .cloned();
                        let cancel_ext =
                            std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
                        let cancel_worker = std::sync::Arc::clone(&cancel_ext);
                        let join = std::thread::spawn(move || {
                            let resp = match cfg {
                                Some(server_cfg) => {
                                    match ExternalMcpHost::call_tool_cancellable(
                                        &server_cfg,
                                        &args.tool_name,
                                        args.arguments,
                                        std::time::Duration::from_secs(15),
                                        Some(&cancel_worker),
                                    ) {
                                        Ok(v) => {
                                            let txt = serde_json::to_string_pretty(&v)
                                                .unwrap_or_else(|_| v.to_string());
                                            JsonRpcResponse::ok(
                                                id,
                                                serde_json::json!({
                                                    "content": [{ "type": "text", "text": txt }],
                                                    "structuredContent": v,
                                                    "isError": false
                                                }),
                                            )
                                        }
                                        Err(e) => JsonRpcResponse::ok(
                                            id,
                                            serde_json::json!({
                                                "content": [{ "type": "text", "text": format!("ERROR: {e}") }],
                                                "isError": true
                                            }),
                                        ),
                                    }
                                }
                                None => JsonRpcResponse::ok(
                                    id,
                                    serde_json::json!({
                                        "content": [{ "type": "text", "text": format!("ERROR: unknown external MCP '{}' in trusted_mcp_hosts.json", args.server_name) }],
                                        "isError": true
                                    }),
                                ),
                            };
                            let _ = reply.send(resp);
                        });
                        self.ext_mcp_jobs.push((cancel_ext, join));
                    }
                    Err(e) => {
                        let _ = reply.send(JsonRpcResponse::err(
                            id,
                            -32602,
                            format!("invalid args: {e}"),
                        ));
                    }
                }
                continue;
            }
            let mut adapter = StudioMcpAdapter {
                core: &mut self.core,
                renderer: &mut self.renderer,
                device: &wgpu_state.device,
                queue: &wgpu_state.queue,
                gate: Some(&pending.gate),
            };
            let resp = dispatch_jsonrpc(&pending.request, &mut adapter);
            let _ = pending.reply.send(resp);
        }
    }

    fn handle_global_shortcuts(&mut self, ctx: &egui::Context) {
        apply_global_shortcuts(
            ctx,
            &mut self.core,
            &mut self.pending_cmd,
            &mut self.physical_keys_down,
            &mut self.show_shortcuts,
        );
    }

    fn draw_top_bar(&mut self, ui: &mut egui::Ui) {
        draw_studio_top_bar(
            ui,
            &mut self.core,
            &mut self.pending_cmd,
            &self.session_path,
            self.http_bridge.as_ref(),
            &mut self.show_shortcuts,
        );
    }
}

/// Shared production IME-independent physical keyboard shortcut handler used identically by BOTH
/// `ForgeStudioApp::update` AND `run_interactive_gui_e2e` (H-07: zero duplicated shortcut logic!).
fn apply_global_shortcuts(
    ctx: &egui::Context,
    core: &mut StudioCore,
    pending_cmd: &mut Vec<ForgeCommand>,
    physical_keys_down: &mut HashSet<Key>,
    show_shortcuts: &mut bool,
) {
    // Track physical key hold states for IME-immune WASD/Q/E camera fly (L03)
    ctx.input(|inp| {
        for ev in &inp.events {
            if let egui::Event::Key {
                key,
                physical_key,
                pressed,
                ..
            } = ev
            {
                let k = physical_key.unwrap_or(*key);
                if *pressed {
                    physical_keys_down.insert(k);
                } else {
                    physical_keys_down.remove(&k);
                }
            }
        }
    });

    if ctx.egui_wants_keyboard_input() {
        return;
    }
    ctx.input(|inp| {
        let phys_pressed = |target: Key| -> bool {
            inp.events.iter().any(|ev| {
                matches!(
                    ev,
                    egui::Event::Key {
                        key,
                        physical_key,
                        pressed: true,
                        repeat: false,
                        ..
                    } if *key == target || *physical_key == Some(target)
                )
            })
        };
        let phys_pressed_ctrl = |target: Key| -> (bool, bool) {
            for ev in &inp.events {
                if let egui::Event::Key {
                    key,
                    physical_key,
                    pressed: true,
                    repeat: false,
                    modifiers,
                } = ev
                    && (*key == target || *physical_key == Some(target))
                    && (inp.modifiers.ctrl || modifiers.ctrl)
                {
                    return (true, inp.modifiers.shift || modifiers.shift);
                }
            }
            (false, false)
        };

        let (ctrl_z, shift_z) = phys_pressed_ctrl(Key::Z);
        let (ctrl_y, _) = phys_pressed_ctrl(Key::Y);
        if ctrl_z {
            if shift_z {
                if let Err(e) = core.redo() {
                    core.status_banner = format!("다시실행 오류: {e}");
                }
            } else if let Err(e) = core.undo() {
                core.status_banner = format!("실행취소 오류: {e}");
            }
        } else if ctrl_y {
            if let Err(e) = core.redo() {
                core.status_banner = format!("다시실행 오류: {e}");
            }
        } else if phys_pressed(Key::Escape) && *show_shortcuts {
            *show_shortcuts = false;
        } else if !inp.modifiers.ctrl
            && !inp.modifiers.alt
            && (phys_pressed(Key::H) || phys_pressed(Key::F1))
        {
            *show_shortcuts = !*show_shortcuts;
        } else if phys_pressed(Key::Space) {
            pending_cmd.push(ForgeCommand::SetPaused {
                paused: !core.doc.timeline.paused,
            });
        } else if phys_pressed(Key::F) {
            let (bmin, bmax) = core.sim.compute_world_bounds();
            let mut focused = core.camera.clone();
            focused.focus_bounds(bmin, bmax);
            pending_cmd.push(ForgeCommand::SetCamera {
                camera: focused.state,
            });
        } else if !inp.modifiers.ctrl && !inp.modifiers.alt {
            // Physical number keys `1`–`6` switch viewport tools cleanly with ZERO conflict
            // against Unity camera fly (`RMB + WASD / QE`)!
            if phys_pressed(Key::Num1) {
                pending_cmd.push(ForgeCommand::SetActiveTool {
                    tool: ViewportTool::Select,
                });
            } else if phys_pressed(Key::Num2) {
                pending_cmd.push(ForgeCommand::SetActiveTool {
                    tool: ViewportTool::Poke,
                });
            } else if phys_pressed(Key::Num3) {
                pending_cmd.push(ForgeCommand::SetActiveTool {
                    tool: ViewportTool::SkinDent,
                });
            } else if phys_pressed(Key::Num4) {
                pending_cmd.push(ForgeCommand::SetActiveTool {
                    tool: ViewportTool::ClothPin,
                });
            } else if phys_pressed(Key::Num5) {
                pending_cmd.push(ForgeCommand::SetActiveTool {
                    tool: ViewportTool::HairWind,
                });
            } else if phys_pressed(Key::Num6) {
                pending_cmd.push(ForgeCommand::SetActiveTool {
                    tool: ViewportTool::BonePose,
                });
            }
        }
    });
}

/// Shared production top menu bar used identically by BOTH `ForgeStudioApp::update` AND
/// `run_interactive_gui_e2e` (H-07: zero duplicated top-bar rendering!).
fn draw_studio_top_bar(
    ui: &mut egui::Ui,
    core: &mut StudioCore,
    pending_cmd: &mut Vec<ForgeCommand>,
    session_path: &std::path::Path,
    http_bridge: Option<&LiveHttpBridge>,
    show_shortcuts: &mut bool,
) {
    egui::Panel::top("forge_top_bar").show(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            ui.label(
                RichText::new("ALPY STUDIO")
                    .strong()
                    .color(Color32::from_rgb(112, 194, 255)),
            );
            ui.separator();

            // 1. File dropdown menu (keeps top bar ultra-clean; ASCII-safe glyphs for Windows fonts!)
            ui.menu_button("파일", |ui| {
                if ui.button("캐릭터 열기 (FBX/VRM/GLB/PMX/OBJ)...").clicked() {
                    if let Some(path) = rfd::FileDialog::new()
                        .add_filter("3D 캐릭터", &["fbx", "vrm", "glb", "gltf", "pmx", "obj"])
                        .pick_file()
                    {
                        pending_cmd.push(ForgeCommand::LoadActor {
                            actor_id: path.to_string_lossy().to_string(),
                        });
                    }
                    ui.close();
                }
                ui.separator();
                if ui.button("세션 저장").clicked() {
                    core.doc.camera = core.camera.state.clone();
                    core.doc.normalize_for_save();
                    match core.doc.save_atomic(session_path) {
                        Ok(()) => core.status_banner = "세션 안전 저장 완료".into(),
                        Err(e) => core.status_banner = format!("저장 실패: {e}"),
                    }
                    ui.close();
                }
                if ui.button("세션 불러오기").clicked() {
                    match ForgeDocument::load_strict(session_path) {
                        Ok(d) => pending_cmd.push(ForgeCommand::ReplaceDocument {
                            document: Box::new(d),
                        }),
                        Err(e) => core.status_banner = format!("불러오기 실패: {e}"),
                    }
                    ui.close();
                }
            });

            if ui
                .add_enabled(
                    core.stack.can_undo(),
                    egui::Button::new(format!("↩ ({})", core.stack.undo_len())),
                )
                .on_hover_text("실행취소 (Ctrl+Z)")
                .clicked()
            {
                if let Err(e) = core.undo() {
                    core.status_banner = format!("실행취소 오류: {e}");
                }
            }
            if ui
                .add_enabled(
                    core.stack.can_redo(),
                    egui::Button::new(format!("↪ ({})", core.stack.redo_len())),
                )
                .on_hover_text("다시실행 (Ctrl+Y)")
                .clicked()
            {
                if let Err(e) = core.redo() {
                    core.status_banner = format!("다시실행 오류: {e}");
                }
            }

            ui.separator();
            ui.label(RichText::new("셰이더").small().color(Color32::from_rgb(148, 166, 192)));
            for (mode, label, tip) in [
                (ShadingMode::StandardPbr, "PBR", "표준 물리 기반 렌더링"),
                (ShadingMode::EndfieldNpr, "엔드필드", "엔드필드 HGRP 인게임 NPR 셰이더"),
                (ShadingMode::SilverPalace, "실버팰리스", "실버 팰리스 UE5 파스텔 PBR-Cel 셰이더"),
                (ShadingMode::FemHeatmap, "열지도", "연조직 변위 0–32 mm 히트맵"),
            ] {
                if ui
                    .selectable_label(core.doc.viewport.shading_mode == mode, label)
                    .on_hover_text(tip)
                    .clicked()
                {
                    pending_cmd.push(ForgeCommand::SetShadingMode { mode });
                }
            }
            ui.menu_button("기타", |ui| {
                for (mode, label) in [
                    (ShadingMode::SolidClay, "점토 (스컬프팅)"),
                    (ShadingMode::Wireframe, "와이어프레임"),
                ] {
                    if ui
                        .selectable_label(core.doc.viewport.shading_mode == mode, label)
                        .clicked()
                    {
                        pending_cmd.push(ForgeCommand::SetShadingMode { mode });
                        ui.close();
                    }
                }
            });

            ui.separator();
            ui.label(RichText::new("도구").small().color(Color32::from_rgb(148, 166, 192)));
            for (tool, label, tip) in [
                (ViewportTool::Select, "선택[1]", "본 선택 (단축키 1)"),
                (ViewportTool::Poke, "찌르기[2]", "드래그로 연조직 터치·흔들기 (단축키 2)"),
                (ViewportTool::SkinDent, "압입[3]", "클릭/드래그로 피부 눌림·올풀림 (단축키 3)"),
                (ViewportTool::ClothPin, "핀[4]", "캐릭터 의상·헤어 당기기 / 실크 정점 고정 (단축키 4)"),
                (ViewportTool::HairWind, "바람[5]", "드래그로 머리카락·의상 돌풍 불기 (단축키 5)"),
                (ViewportTool::BonePose, "포즈[6]", "선택한 본 회전 편집 (단축키 6)"),
            ] {
                if ui
                    .selectable_label(core.doc.viewport.active_tool == tool, label)
                    .on_hover_text(tip)
                    .clicked()
                {
                    pending_cmd.push(ForgeCommand::SetActiveTool { tool });
                }
            }

            ui.separator();
            {
                use crate::nedo_bridge::NedoStatus;
                let st = core.nedo_cloth.telemetry.status;
                let (label, color) = match st {
                    NedoStatus::Active => (
                        format!("의상: NeDO GPU ({:.1}ms)", core.nedo_cloth.telemetry.last_step_ms),
                        Color32::from_rgb(92, 232, 168),
                    ),
                    NedoStatus::Initializing => (
                        "의상: NeDO 준비 중...".to_string(),
                        Color32::from_rgb(245, 200, 96),
                    ),
                    NedoStatus::NoClothMesh => (
                        "의상: NeDO 대기 (Rust)".to_string(),
                        Color32::from_rgb(160, 182, 208),
                    ),
                    NedoStatus::Unavailable => (
                        "의상: Rust 기본".to_string(),
                        Color32::from_rgb(154, 174, 200),
                    ),
                    NedoStatus::Disabled => (
                        "의상: Rust 기본".to_string(),
                        Color32::from_rgb(180, 198, 220),
                    ),
                    NedoStatus::Error => (
                        "의상: Rust 폴백".to_string(),
                        Color32::from_rgb(245, 138, 128),
                    ),
                };
                let tip = format!(
                    "{}\n클릭하여 NVIDIA NeDO (CUDA 정점 천 시뮬) / Pure Rust 전환",
                    core.nedo_cloth.telemetry.status_note
                );
                if ui
                    .selectable_label(core.nedo_cloth.enabled, RichText::new(label).color(color))
                    .on_hover_text(tip)
                    .clicked()
                {
                    let next = !core.nedo_cloth.enabled;
                    core.set_nedo_cloth_enabled(next);
                }
            }

            ui.separator();
            ui.menu_button("표시 · 조작", |ui| {
                let mut bones = core.doc.viewport.show_bones;
                let mut nodes = core.doc.viewport.show_soft_nodes;
                let mut com = core.doc.viewport.show_com_fulcrum;
                if ui.checkbox(&mut bones, "뼈대 표시").changed() {
                    pending_cmd.push(ForgeCommand::SetOverlayFlags {
                        show_grid: None,
                        show_bones: Some(bones),
                        show_soft_nodes: None,
                        show_com_fulcrum: None,
                        show_trajectories: None,
                        show_wireframe_overlay: None,
                    });
                }
                if ui.checkbox(&mut nodes, "연조직 노드 표시").changed() {
                    pending_cmd.push(ForgeCommand::SetOverlayFlags {
                        show_grid: None,
                        show_bones: None,
                        show_soft_nodes: Some(nodes),
                        show_com_fulcrum: None,
                        show_trajectories: None,
                        show_wireframe_overlay: None,
                    });
                }
                if ui.checkbox(&mut com, "무게중심(CoM) · 지지면 표시").changed() {
                    pending_cmd.push(ForgeCommand::SetOverlayFlags {
                        show_grid: None,
                        show_bones: None,
                        show_soft_nodes: None,
                        show_com_fulcrum: Some(com),
                        show_trajectories: None,
                        show_wireframe_overlay: None,
                    });
                }
                ui.separator();
                let nav_label = match core.doc.viewport.nav_preset {
                    NavPreset::Unity => "카메라 조작: Unity (클릭해 Blender 전환)",
                    NavPreset::Blender => "카메라 조작: Blender (클릭해 Unity 전환)",
                };
                if ui.button(nav_label).clicked() {
                    let next = match core.doc.viewport.nav_preset {
                        NavPreset::Unity => NavPreset::Blender,
                        NavPreset::Blender => NavPreset::Unity,
                    };
                    pending_cmd.push(ForgeCommand::SetNavPreset { preset: next });
                }
            });

            ui.separator();
            if ui
                .selectable_label(
                    *show_shortcuts,
                    RichText::new("단축키 [H]")
                        .strong()
                        .color(if *show_shortcuts {
                            Color32::from_rgb(255, 224, 128)
                        } else {
                            Color32::from_rgb(138, 206, 255)
                        }),
                )
                .on_hover_text("전체 단축키 안내 창 열기 / 닫기 (단축키 H 또는 F1)")
                .clicked()
            {
                *show_shortcuts = !*show_shortcuts;
            }

            if let Some(b) = http_bridge {
                ui.separator();
                ui.label(
                    RichText::new(format!("MCP {}", b.bound_addr))
                        .color(Color32::from_rgb(95, 224, 150))
                        .small(),
                );
            }
        });
    });
}

fn draw_shortcuts_window(
    ctx: &egui::Context,
    core: &StudioCore,
    pending_cmd: &mut Vec<ForgeCommand>,
    show_shortcuts: &mut bool,
) {
    if !*show_shortcuts {
        return;
    }
    let mut open = *show_shortcuts;
    egui::Window::new("단축키 안내 (H / F1)")
        .id(egui::Id::NULL.with("forge_shortcuts_help_window"))
        .open(&mut open)
        .collapsible(false)
        .resizable(false)
        .default_width(520.0)
        .anchor(egui::Align2::CENTER_CENTER, egui::vec2(0.0, 0.0))
        .show(ctx, |ui| {
            let key_row = |ui: &mut egui::Ui, key: &str, desc: &str, active: bool| {
                ui.horizontal(|ui| {
                    let bg = if active {
                        Color32::from_rgb(48, 86, 138)
                    } else {
                        Color32::from_rgb(32, 40, 56)
                    };
                    egui::Frame::NONE
                        .fill(bg)
                        .stroke(egui::Stroke::new(
                            1.0,
                            if active {
                                Color32::from_rgb(120, 192, 255)
                            } else {
                                Color32::from_rgb(76, 92, 122)
                            },
                        ))
                        .corner_radius(4.0)
                        .inner_margin(egui::Margin::symmetric(7, 2))
                        .show(ui, |ui| {
                            ui.label(
                                RichText::new(key)
                                    .monospace()
                                    .strong()
                                    .color(Color32::from_rgb(236, 244, 255)),
                            );
                        });
                });
                ui.label(
                    RichText::new(desc).color(if active {
                        Color32::from_rgb(255, 232, 148)
                    } else {
                        Color32::from_rgb(208, 218, 234)
                    }),
                );
                ui.end_row();
            };

            ui.horizontal(|ui| {
                let mode_name = match core.doc.viewport.nav_preset {
                    NavPreset::Unity => "Unity 모드 (기본)",
                    NavPreset::Blender => "Blender 모드",
                };
                ui.label(
                    RichText::new(format!("1. 카메라 조작 — 현재 {mode_name}"))
                        .strong()
                        .color(Color32::from_rgb(138, 206, 255)),
                );
                if ui.small_button("Unity / Blender 전환").clicked() {
                    let next = match core.doc.viewport.nav_preset {
                        NavPreset::Unity => NavPreset::Blender,
                        NavPreset::Blender => NavPreset::Unity,
                    };
                    pending_cmd.push(ForgeCommand::SetNavPreset { preset: next });
                }
            });
            egui::Grid::new(egui::Id::NULL.with("sc_cam_grid"))
                .num_columns(2)
                .spacing([14.0, 5.0])
                .show(ui, |ui| match core.doc.viewport.nav_preset {
                    NavPreset::Unity => {
                        key_row(ui, "우클릭 드래그", "시점 둘러보기 (프리룩)", false);
                        key_row(ui, "우클릭 + W/A/S/D", "전·좌·후·우 비행 이동 (Shift 누르면 가속)", false);
                        key_row(ui, "우클릭 + Q / E", "카메라 하강 / 상승", false);
                        key_row(ui, "Alt + 좌클릭 드래그", "캐릭터 중심 궤도 회전", false);
                        key_row(ui, "중클릭(휠) 드래그", "화면 패닝 이동", false);
                        key_row(ui, "마우스 휠", "확대 / 축소", false);
                        key_row(ui, "F", "캐릭터 전신 포커스", false);
                    }
                    NavPreset::Blender => {
                        key_row(ui, "중클릭(휠) 드래그", "캐릭터 중심 궤도 회전", false);
                        key_row(ui, "Shift + 중클릭 드래그", "화면 패닝 이동", false);
                        key_row(ui, "마우스 휠", "확대 / 축소", false);
                        key_row(ui, "F", "캐릭터 전신 포커스", false);
                    }
                });

            ui.add_space(8.0);
            ui.label(
                RichText::new("2. 뷰포트 작업 도구 (숫자키 1–6 · 한영 전환 무관)")
                    .strong()
                    .color(Color32::from_rgb(138, 206, 255)),
            );
            let cur_tool = core.doc.viewport.active_tool;
            egui::Grid::new(egui::Id::NULL.with("sc_tool_grid"))
                .num_columns(2)
                .spacing([14.0, 5.0])
                .show(ui, |ui| {
                    key_row(ui, "1", "선택 — 클릭으로 뼈대(본) 선택", cur_tool == ViewportTool::Select);
                    key_row(ui, "2", "찌르기 — 좌드래그로 연조직 실시간 터치·흔들기", cur_tool == ViewportTool::Poke);
                    key_row(ui, "3", "압입 — 피부 눌림 (Shift+좌클릭: 나일론 올풀림)", cur_tool == ViewportTool::SkinDent);
                    key_row(ui, "4", "의상 핀 — 캐릭터 의상·헤어 체인 당기기 (실크 ON 시 정점 고정)", cur_tool == ViewportTool::ClothPin);
                    key_row(ui, "5", "바람 — 좌드래그로 머리카락·의상 돌풍", cur_tool == ViewportTool::HairWind);
                    key_row(ui, "6", "본 포즈 — 선택한 본 3축 기즈모 회전", cur_tool == ViewportTool::BonePose);
                });

            ui.add_space(8.0);
            ui.label(
                RichText::new("3. 재생 · 편집 · 파일")
                    .strong()
                    .color(Color32::from_rgb(138, 206, 255)),
            );
            egui::Grid::new(egui::Id::NULL.with("sc_edit_grid"))
                .num_columns(2)
                .spacing([14.0, 5.0])
                .show(ui, |ui| {
                    key_row(ui, "Space", "모션 재생 / 일시정지", false);
                    key_row(ui, "Ctrl + Z", "실행취소 (Undo)", false);
                    key_row(ui, "Ctrl + Y / Ctrl+Shift+Z", "다시실행 (Redo)", false);
                    key_row(ui, "파일 드래그 앤 드롭", "FBX / VRM / GLB / OBJ / BLEND / BVH / ANIM / PSA / BIN 즉시 열기", false);
                    key_row(ui, "H / F1 / Esc", "이 단축키 안내 창 열기 · 닫기", false);
                });
        });
    *show_shortcuts = open;
}

struct ForgeTabViewer<'a> {
    core: &'a mut StudioCore,
    renderer: &'a mut ForgeRenderer,
    viewport_tex_id: TextureId,
    device: &'a wgpu::Device,
    queue: &'a wgpu::Queue,
    egui_renderer: &'a mut egui_wgpu::Renderer,
    pending_cmd: &'a mut Vec<ForgeCommand>,
    viewport_drag_owner: &'a mut Option<PointerButton>,
    camera_drag_start: &'a mut Option<CameraState>,
    physical_keys_down: &'a HashSet<Key>,
    bg_job: &'a mut Option<BgJobHandle>,
    blender_label: &'a str,
    catalog: &'a mut CatalogUiState,
    fps: f32,
    dt: f32,
    last_viewport_rect: Option<egui::Rect>,
    rendered_tabs: Option<&'a mut HashSet<DockTab>>,
}

impl<'a> TabViewer for ForgeTabViewer<'a> {
    type Tab = DockTab;

    fn id(&mut self, tab: &mut Self::Tab) -> egui::Id {
        egui::Id::NULL.with(*tab as u8)
    }

    fn title(&mut self, tab: &mut Self::Tab) -> egui::WidgetText {
        tab.title().into()
    }

    fn scroll_bars(&self, tab: &Self::Tab) -> [bool; 2] {
        if *tab == DockTab::Viewport {
            [false, false]
        } else {
            [false, true]
        }
    }

    fn clear_background(&self, tab: &Self::Tab) -> bool {
        *tab != DockTab::Viewport
    }

    fn ui(&mut self, ui: &mut egui::Ui, tab: &mut Self::Tab) {
        if let Some(set) = self.rendered_tabs.as_mut() {
            set.insert(*tab);
        }
        match tab {
            DockTab::Viewport => self.ui_viewport(ui),
            DockTab::Outliner => self.ui_outliner(ui),
            DockTab::Catalog => self.ui_catalog(ui),
            DockTab::InspectorSoft => self.ui_inspector_soft(ui),
            DockTab::InspectorHairCloth => self.ui_inspector_hair_cloth(ui),
            DockTab::InspectorBody => self.ui_inspector_body(ui),
            DockTab::InspectorMotion => self.ui_inspector_motion(ui),
            DockTab::InspectorVtuber => self.ui_inspector_vtuber(ui),
            DockTab::InspectorExt => self.ui_inspector_ext(ui),
            DockTab::TimelineWaveform => self.ui_timeline_waveform(ui),
            DockTab::AiActionLog => self.ui_ai_log(ui),
        }
    }
}

impl<'a> ForgeTabViewer<'a> {
    fn ui_viewport(&mut self, ui: &mut egui::Ui) {
        let rect = ui.available_rect_before_wrap();
        self.last_viewport_rect = Some(rect);
        let ppp = ui.ctx().pixels_per_point();
        let px_w = (rect.width() * ppp).round().max(64.0) as u32;
        let px_h = (rect.height() * ppp).round().max(64.0) as u32;

        if self.renderer.resize_if_needed(self.device, px_w, px_h) {
            self.egui_renderer.update_egui_texture_from_wgpu_texture(
                self.device,
                &self.renderer.targets.resolve_view,
                wgpu::FilterMode::Linear,
                self.viewport_tex_id,
            );
        }

        // Render live 3D frame into 4x MSAA offscreen texture
        self.renderer.render_frame(
            self.device,
            self.queue,
            &self.core.camera,
            &self.core.doc,
            &self.core.sim,
        );

        let resp = ui.allocate_rect(rect, egui::Sense::click_and_drag());
        ui.painter().image(
            self.viewport_tex_id,
            rect,
            egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
            Color32::WHITE,
        );

        let inp = ui.input(|i| i.clone());

        // Scoped Unity-Easy / Blender Camera & Authoring Controls:
        // - L02: Lock drag ownership ONLY when None (second button never hijacks!)
        // - M03: Commit human camera changes onto unified Undo/Redo stack on release!
        // - L03: Use physical_keys_down for IME-immune WASD/Q/E camera fly!
        if resp.hovered() {
            let scroll = inp.smooth_scroll_delta.y;
            if scroll.abs() > 0.01 {
                let mut zoomed = self.core.camera.clone();
                zoomed.zoom(scroll);
                self.pending_cmd.push(ForgeCommand::SetCamera {
                    camera: zoomed.state,
                });
            }
            if self.viewport_drag_owner.is_none() {
                for btn in [
                    PointerButton::Primary,
                    PointerButton::Middle,
                    PointerButton::Secondary,
                ] {
                    if inp.pointer.button_pressed(btn) {
                        *self.viewport_drag_owner = Some(btn);
                        *self.camera_drag_start = Some(self.core.camera.state.clone());
                        break;
                    }
                }
            }
        }
        if let Some(owned) = *self.viewport_drag_owner
            && !inp.pointer.button_down(owned)
        {
            *self.viewport_drag_owner = None;
            if let Some(start_cam) = self.camera_drag_start.take()
                && start_cam != self.core.camera.state
            {
                let end_cam = self.core.camera.state.clone();
                self.core.doc.camera = start_cam;
                self.pending_cmd.push(ForgeCommand::SetCamera { camera: end_cam });
            }
        }

        if let Some(owned) = *self.viewport_drag_owner {
            let delta = Vec2::new(inp.pointer.delta().x, inp.pointer.delta().y);
            match self.core.doc.viewport.nav_preset {
                NavPreset::Unity => match owned {
                    PointerButton::Secondary => {
                        if delta.length_squared() > 0.0 {
                            self.core.camera.freelook(delta);
                        }
                        let fwd = (self.physical_keys_down.contains(&Key::W) as i32
                            - self.physical_keys_down.contains(&Key::S) as i32)
                            as f32;
                        let right = (self.physical_keys_down.contains(&Key::D) as i32
                            - self.physical_keys_down.contains(&Key::A) as i32)
                            as f32;
                        let up = (self.physical_keys_down.contains(&Key::E) as i32
                            - self.physical_keys_down.contains(&Key::Q) as i32)
                            as f32;
                        if fwd != 0.0 || right != 0.0 || up != 0.0 {
                            self.core
                                .camera
                                .fly(fwd, right, up, self.dt, inp.modifiers.shift);
                        }
                    }
                    PointerButton::Middle => {
                        self.core.camera.pan(delta, rect.height());
                    }
                    PointerButton::Primary => {
                        if inp.modifiers.alt {
                            self.core.camera.orbit(delta);
                        } else {
                            self.handle_viewport_lmb_tool(rect, &inp, delta);
                        }
                    }
                    _ => {}
                },
                NavPreset::Blender => match owned {
                    PointerButton::Middle => {
                        if inp.modifiers.shift {
                            self.core.camera.pan(delta, rect.height());
                        } else {
                            self.core.camera.orbit(delta);
                        }
                    }
                    PointerButton::Primary => {
                        self.handle_viewport_lmb_tool(rect, &inp, delta);
                    }
                    _ => {}
                },
            }
        }
        if !inp.pointer.primary_down() {
            self.core.sim.hair_sim.release_pin();
            self.core.sim.vrm_spring.release_pin();
        }

        draw_viewport_overlays(
            ui.painter(),
            rect,
            &self.core.camera,
            &self.core.doc,
            &self.core.sim,
            self.core.selected_bone,
            self.fps,
        );
    }

    fn handle_viewport_lmb_tool(&mut self, rect: egui::Rect, inp: &egui::InputState, delta: Vec2) {
        let Some(pos) = inp.pointer.interact_pos() else {
            return;
        };
        let uv = Vec2::new(
            ((pos.x - rect.left()) / rect.width().max(1.0)).clamp(0.0, 1.0),
            ((pos.y - rect.top()) / rect.height().max(1.0)).clamp(0.0, 1.0),
        );
        let aspect = rect.width() / rect.height().max(1.0);
        let (ray_o, ray_d) = self.core.camera.screen_ray(uv, aspect);

        match self.core.doc.viewport.active_tool {
            ViewportTool::Select => {
                // Interactive ray-to-bone picking for Select [1] across ANY rig (skinned first, unskinned fallback)
                if inp.pointer.button_pressed(PointerButton::Primary) {
                    let mut best: Option<(usize, f32)> = None;
                    for pass_skinned_only in [true, false] {
                        for (bi, b) in self.core.sim.actor.skeleton.bones.iter().enumerate() {
                            if pass_skinned_only && !b.is_skinned {
                                continue;
                            }
                            let wp = self.core.sim.pose.world_pos(bi);
                            let to_b = wp - ray_o;
                            if to_b.dot(ray_d) <= 0.0 {
                                continue;
                            }
                            let d = ray_d.cross(to_b).length();
                            if d < 0.085 && best.is_none_or(|(_, bd)| d < bd) {
                                best = Some((bi, d));
                            }
                        }
                        if best.is_some() {
                            break;
                        }
                    }
                    if let Some((bi, _)) = best {
                        self.core.selected_bone = Some(bi);
                        self.core.status_banner = format!(
                            "본 선택됨: {}",
                            self.core.sim.actor.skeleton.bones[bi].name
                        );
                    }
                }
            }
            ViewportTool::Poke => {
                let drag_world =
                    self.core.camera.right() * (delta.x * 0.015) - self.core.camera.up() * (delta.y * 0.015);
                if let Some(hit) = self
                    .core
                    .sim
                    .soft_tissue
                    .try_poke_ray(ray_o, ray_d, drag_world, 1.15)
                {
                    self.core.status_banner = format!("실시간 터치 반응: {hit}");
                }
            }
            ViewportTool::SkinDent => {
                // Raycast against ALL actor deformed body/stocking/cloth vertices for universal 180 Hz
                // Mexican-hat indentation + Shift+LMB stocking tear on ANY character!
                // When Shift is held (Stocking Tear), strongly prefer actual leg-bone-weighted vertices
                // (tight stockings/tights) over outer flared skirts!
                let (l_leg_bones, r_leg_bones) =
                    forge_physics::collect_leg_bone_sets(&self.core.sim.actor);
                let mut best: Option<(glam::Vec3, f32, usize, bool)> = None;
                for (si, (sm, def)) in self
                    .core
                    .sim
                    .actor
                    .submeshes
                    .iter()
                    .zip(self.core.sim.deformed.iter())
                    .enumerate()
                {
                    if !sm.is_body_mesh {
                        continue;
                    }
                    for (vi, &vp) in def.positions.iter().enumerate().step_by(2) {
                        let to_v = vp - ray_o;
                        let along = to_v.dot(ray_d);
                        if along <= 0.0 {
                            continue;
                        }
                        let perp = ray_d.cross(to_v).length();
                        if perp >= 0.040 {
                            continue;
                        }
                        let is_leg_v = vi < sm.skin_joints.len()
                            && vi < sm.skin_weights.len()
                            && forge_physics::vertex_leg_id(
                                sm.skin_joints[vi],
                                sm.skin_weights[vi],
                                &l_leg_bones,
                                &r_leg_bones,
                            ) > 0.5;
                        let better = match best {
                            None => true,
                            Some((_, bd, _, prev_leg)) => {
                                if inp.modifiers.shift && is_leg_v != prev_leg {
                                    is_leg_v
                                } else {
                                    along < bd
                                }
                            }
                        };
                        if better {
                            best = Some((vp, along, si, is_leg_v));
                        }
                    }
                }
                if let Some((hit_p, _, hit_si, _)) = best {
                    let pressed = inp.pointer.primary_pressed();
                    if pressed && inp.modifiers.shift {
                        if let Some(uv) = self.core.sim.nylon_snag.world_pos_to_leg_uv(hit_p) {
                            let hit_role = self
                                .core
                                .sim
                                .actor
                                .submeshes
                                .get(hit_si)
                                .and_then(|sm| self.core.sim.actor.materials.get(sm.material_index))
                                .map(|m| m.surface_role)
                                .unwrap_or(forge_assets::SurfaceRole::Skin);
                            let wears_native_stocking = hit_role != forge_assets::SurfaceRole::Skin;
                            let snag_cmd = ForgeCommand::TriggerNylonSnag {
                                uv,
                                severity: 0.90,
                            };
                            if !self.core.doc.cloth.nylon_enabled && !wears_native_stocking {
                                // Bare-leg character (Alet/Laevat/Beacon): auto-drape sheer nylon & snag it!
                                let mut next_cloth = self.core.doc.cloth.clone();
                                next_cloth.nylon_enabled = true;
                                self.pending_cmd.push(ForgeCommand::Batch {
                                    label: "나일론 스타킹 자동 활성화 및 올풀림".into(),
                                    commands: vec![
                                        ForgeCommand::SetClothState { cloth: next_cloth },
                                        snag_cmd,
                                    ],
                                });
                                self.core.status_banner =
                                    "나일론 올풀림 적용 (스타킹 시뮬 자동 활성화)".into();
                            } else {
                                // Native stocking character (Faessy/Xaihi/Alf) OR explicit nylon ON:
                                // directly rip open her OWN stockings revealing skin + ladder run!
                                self.pending_cmd.push(snag_cmd);
                                self.core.status_banner = format!(
                                    "스타킹 찢김·올풀림 적용: UV ({:.2}, {:.2}) (의상 탭에서 복구 가능)",
                                    uv[0], uv[1]
                                );
                            }
                        } else {
                            self.core.status_banner =
                                "다리 부위를 Shift+클릭하면 스타킹 찢김·올풀림이 적용됩니다".into();
                        }
                    } else if pressed || delta.length_squared() > 0.25 {
                        // N01: Only record SkinDent on click or drag movement (never spam stationary hold)
                        self.pending_cmd.push(ForgeCommand::ApplySkinDent {
                            world_pos: hit_p.to_array(),
                            depth_mm: 9.5,
                            radius_mm: 34.0,
                        });
                        self.core.status_banner = format!(
                            "피부 압입 적용: ({:.2}, {:.2}, {:.2})",
                            hit_p.x, hit_p.y, hit_p.z
                        );
                    }
                }
            }
            ViewportTool::ClothPin => {
                // Universal Cloth Pin [4]:
                // 1) When XPBD silk cloth is explicitly enabled, pin & pull free silk vertices (undoable).
                // 2) Otherwise, directly grab, pull & pin the character's OWN skirt/dress/cape/ribbon/hair
                //    dynamic chains via skin-weight-aware surface picking (NEVER auto-spawning a foreign
                //    crimson silk skirt on top of clothed characters like Laevat/Alf/Beacon!).
                // 3) Only on bare-body characters with zero native cloth chains (e.g. base Alet) does
                //    dragging the waist/skirt zone auto-enable the XPBD silk dress.
                let pressed = inp.pointer.primary_pressed();
                let pull = self.core.camera.right() * (delta.x * 0.008)
                    - self.core.camera.up() * (delta.y * 0.008);
                if self.core.doc.cloth.enabled {
                    if pull.length_squared() > 1e-6
                        && let Some(hit) = self.core.sim.silk_cloth.raycast_free_vertex(ray_o, ray_d)
                    {
                        self.pending_cmd.push(ForgeCommand::PinClothVertex {
                            world_pos: hit.to_array(),
                            pull_delta: pull.to_array(),
                        });
                        self.core.status_banner = "실크 의상 정점 고정·당기기".into();
                    }
                } else if pressed || pull.length_squared() > 1e-6 {
                    let has_native_chains = self.core.sim.hair_sim.chain_count() > 0
                        || self.core.sim.vrm_spring.group_count() > 0;
                    if let Some(hit_name) = self
                        .core
                        .sim
                        .hair_sim
                        .try_grab_or_pin_mesh_aware(
                            &self.core.sim.actor,
                            &self.core.sim.deformed,
                            ray_o,
                            ray_d,
                            pull * 2.2,
                            pressed,
                        )
                        .or_else(|| {
                            self.core.sim.vrm_spring.try_grab_or_pin_mesh_aware(
                                &self.core.sim.actor,
                                &self.core.sim.deformed,
                                ray_o,
                                ray_d,
                                pull * 2.2,
                                pressed,
                            )
                        })
                    {
                        if !self.core.doc.hair.enabled {
                            let mut next_hair = self.core.doc.hair.clone();
                            next_hair.enabled = true;
                            self.pending_cmd
                                .push(ForgeCommand::SetHairState { hair: next_hair });
                        }
                        self.core.status_banner =
                            format!("의상·헤어 체인 당기기: {hit_name} (손 떼면 복귀)");
                    } else if !has_native_chains
                        && pull.length_squared() > 1e-6
                        && let Some(hit) =
                            self.core.sim.silk_cloth.raycast_free_vertex(ray_o, ray_d)
                    {
                        let mut next_cloth = self.core.doc.cloth.clone();
                        next_cloth.enabled = true;
                        self.pending_cmd.push(ForgeCommand::Batch {
                            label: "실크 의상 자동 활성화 및 정점 핀".into(),
                            commands: vec![
                                ForgeCommand::SetClothState { cloth: next_cloth },
                                ForgeCommand::PinClothVertex {
                                    world_pos: hit.to_array(),
                                    pull_delta: pull.to_array(),
                                },
                            ],
                        });
                        self.core.status_banner =
                            "실크 의상 핀 적용 (실크 시뮬 자동 활성화)".into();
                    }
                }
            }
            ViewportTool::HairWind => {
                // Smooth live drag gust directly into all 3 solvers (zero Undo-stack spam per pixel!)
                if delta.length_squared() > 0.25 {
                    let imp = self.core.camera.right() * (delta.x * 0.14)
                        - self.core.camera.up() * (delta.y * 0.09);
                    if !self.core.doc.hair.enabled {
                        let mut next_hair = self.core.doc.hair.clone();
                        next_hair.enabled = true;
                        self.pending_cmd
                            .push(ForgeCommand::SetHairState { hair: next_hair });
                    }
                    self.core.sim.hair_sim.push_wind_impulse(imp);
                    self.core.sim.vrm_spring.push_wind_impulse(imp);
                    self.core.sim.silk_cloth.push_wind_impulse(imp);
                    self.core.status_banner = "머리카락·의상 돌풍 적용 중".into();
                }
            }
            ViewportTool::BonePose => {
                // Auto-pick clicked bone when none is selected so [6] works seamlessly on ANY rig!
                if inp.pointer.button_pressed(PointerButton::Primary)
                    && self.core.selected_bone.is_none()
                {
                    let mut best: Option<(usize, f32)> = None;
                    for (bi, b) in self.core.sim.actor.skeleton.bones.iter().enumerate() {
                        if !b.is_skinned {
                            continue;
                        }
                        let wp = self.core.sim.pose.world_pos(bi);
                        let to_b = wp - ray_o;
                        if to_b.dot(ray_d) <= 0.0 {
                            continue;
                        }
                        let d = ray_d.cross(to_b).length();
                        if d < 0.085 && best.is_none_or(|(_, bd)| d < bd) {
                            best = Some((bi, d));
                        }
                    }
                    if let Some((bi, _)) = best {
                        self.core.selected_bone = Some(bi);
                        self.core.status_banner = format!(
                            "포즈 편집 본 선택: {}",
                            self.core.sim.actor.skeleton.bones[bi].name
                        );
                    }
                }
                if let Some(bi) = self.core.selected_bone
                    && delta.length_squared() > 0.25
                {
                    let bname = self.core.sim.actor.skeleton.bones[bi].name.clone();
                    let cur = self
                        .core
                        .doc
                        .bone_overrides
                        .get(&bname)
                        .copied()
                        .unwrap_or([0.0; 3]);
                    let next = if inp.modifiers.shift {
                        [cur[0], cur[1], (cur[2] + delta.x * 0.4).clamp(-180.0, 180.0)]
                    } else {
                        [
                            (cur[0] + delta.y * 0.4).clamp(-180.0, 180.0),
                            (cur[1] + delta.x * 0.4).clamp(-180.0, 180.0),
                            cur[2],
                        ]
                    };
                    self.core.status_banner = format!(
                        "본 회전: {} ({:.0}°, {:.0}°, {:.0}°)",
                        bname, next[0], next[1], next[2]
                    );
                    self.pending_cmd.push(ForgeCommand::SetBoneEulerOverride {
                        bone: bname,
                        euler_deg: next,
                    });
                }
            }
        }
    }

    fn ui_outliner(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical().show(ui, |ui| {
            ui.label(
                RichText::new("기본 캐릭터 (클릭 시 전용 셰이더 자동 적용)")
                    .strong()
                    .color(Color32::from_rgb(220, 232, 248)),
            );
            ui.add_space(4.0);
            egui::Grid::new("preset_char_grid")
                .num_columns(2)
                .spacing([6.0, 6.0])
                .show(ui, |ui| {
                    let presets = [
                        ("alet_default", "알레트", "PBR · 연조직", ShadingMode::StandardPbr),
                        ("endfield_xaihi", "엔드필드 자이히", "엔드필드 NPR", ShadingMode::EndfieldNpr),
                        ("silver_palace_faessy", "실버팰리스 페시", "실버팰리스", ShadingMode::SilverPalace),
                        ("beacon_vrm", "비컨", "VRM 1.0", ShadingMode::StandardPbr),
                    ];
                    for (idx, (id, label, sub, rec_mode)) in presets.iter().enumerate() {
                        let active = self.core.doc.actor_id == *id;
                        let btn = egui::Button::new(
                            RichText::new(format!("{label}\n{sub}")).size(12.0),
                        )
                        .min_size(egui::vec2(106.0, 38.0))
                        .selected(active);
                        if ui.add(btn).clicked() {
                            self.pending_cmd.push(ForgeCommand::Batch {
                                label: format!("프리셋 전환: {label}"),
                                commands: vec![
                                    ForgeCommand::LoadActor {
                                        actor_id: (*id).to_string(),
                                    },
                                    ForgeCommand::SetShadingMode { mode: *rec_mode },
                                ],
                            });
                        }
                        if idx % 2 == 1 {
                            ui.end_row();
                        }
                    }
                });

            ui.add_space(8.0);
            if ui
                .add_sized(
                    [ui.available_width(), 30.0],
                    egui::Button::new(
                        RichText::new("+ 파일에서 모델 불러오기")
                            .strong()
                            .color(Color32::from_rgb(138, 214, 255)),
                    ),
                )
                .on_hover_text("FBX, VRM, GLB, GLTF, PMX(MMD), OBJ 파일을 직접 선택합니다")
                .clicked()
                && let Some(path) = rfd::FileDialog::new()
                    .add_filter("3D 캐릭터", &["fbx", "vrm", "glb", "gltf", "pmx", "obj"])
                    .pick_file()
            {
                self.pending_cmd.push(ForgeCommand::LoadActor {
                    actor_id: path.to_string_lossy().to_string(),
                });
            }
            ui.label(
                RichText::new("파일을 창에 드래그 앤 드롭하거나 위 '카탈로그' 탭에서 바로 꺼낼 수 있어요.")
                    .small()
                    .color(Color32::from_rgb(148, 166, 192)),
            );

            ui.add_space(6.0);
            let ef_presets = self.catalog.index.preset_indices(CatalogPresetGroup::Endfield);
            let sp_presets = self
                .catalog
                .index
                .preset_indices(CatalogPresetGroup::SilverPalace);
            let mut clicked_preset_idx: Option<usize> = None;

            if ef_presets.is_empty() && sp_presets.is_empty() {
                ui.label(
                    RichText::new(
                        "카탈로그 탭에서 로컬 폴더를 연결하면 엔드필드·실버 팰리스 전체 캐릭터가 자동으로 프리셋에 등록됩니다.",
                    )
                    .small()
                    .color(Color32::from_rgb(142, 160, 186)),
                );
            } else {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("프리셋 검색:").small());
                    ui.text_edit_singleline(&mut self.catalog.preset_search);
                    if !self.catalog.preset_search.is_empty() && ui.small_button("×").clicked() {
                        self.catalog.preset_search.clear();
                    }
                });
                let pq = self.catalog.preset_search.trim().to_ascii_lowercase();
                let ctx_clone = ui.ctx().clone();
                let busy = self.bg_job.is_some();

                for (group_title, id_salt, indices) in [
                    (
                        format!("엔드필드 전체 프리셋 ({}명)", ef_presets.len()),
                        "outliner_endfield_presets",
                        ef_presets,
                    ),
                    (
                        format!("실버 팰리스 전체 프리셋 ({}명)", sp_presets.len()),
                        "outliner_silver_palace_presets",
                        sp_presets,
                    ),
                ] {
                    if indices.is_empty() {
                        continue;
                    }
                    let visible: Vec<usize> = if pq.is_empty() {
                        indices
                    } else {
                        indices
                            .into_iter()
                            .filter(|&idx| self.catalog.index.items[idx].search_blob.contains(&pq))
                            .collect()
                    };
                    egui::CollapsingHeader::new(group_title)
                        .id_salt(id_salt)
                        .default_open(true)
                        .show(ui, |ui| {
                            if visible.is_empty() {
                                ui.label(
                                    RichText::new("검색 결과 없음")
                                        .small()
                                        .color(Color32::from_rgb(142, 156, 178)),
                                );
                                return;
                            }
                            egui::Grid::new(id_salt)
                                .num_columns(2)
                                .spacing([5.0, 5.0])
                                .show(ui, |ui| {
                                    for (pos, idx) in visible.iter().copied().enumerate() {
                                        let thumb_path =
                                            self.catalog.index.items[idx].thumb_path.clone();
                                        let thumb_id = thumb_path
                                            .as_ref()
                                            .and_then(|p| self.catalog.thumb_for(&ctx_clone, p));
                                        let it = &self.catalog.index.items[idx];
                                        let label = it.short_preset_label();
                                        let path_str = it.model_path.to_string_lossy().to_string();
                                        let cached = if it.format == ModelFormat::Blend {
                                            find_cached_blend_glb(&it.model_path)
                                        } else {
                                            None
                                        };
                                        let is_active = self.core.doc.actor_id == path_str
                                            || cached.as_ref().is_some_and(|c| {
                                                self.core.doc.actor_id
                                                    == c.to_string_lossy().as_ref()
                                            });
                                        let ready = it.format != ModelFormat::Blend || cached.is_some();
                                        let can_click = ready || !busy;
                                        let sub = if is_active {
                                            "적용됨"
                                        } else if ready {
                                            "즉시 로드"
                                        } else {
                                            "자동 변환"
                                        };
                                        let tip = format!(
                                            "{}\n[{}] {}\n상태: {}",
                                            it.name,
                                            it.id,
                                            path_str,
                                            sub
                                        );
                                        let btn_text =
                                            RichText::new(format!("{label}\n{sub}")).size(11.0);
                                        let btn = if let Some(tid) = thumb_id {
                                            egui::Button::image_and_text(
                                                egui::load::SizedTexture::new(
                                                    tid,
                                                    egui::vec2(26.0, 26.0),
                                                ),
                                                btn_text,
                                            )
                                        } else {
                                            egui::Button::new(btn_text)
                                        }
                                        .min_size(egui::vec2(108.0, 36.0))
                                        .selected(is_active);
                                        if ui
                                            .add_enabled(can_click, btn)
                                            .on_hover_text(tip)
                                            .clicked()
                                        {
                                            clicked_preset_idx = Some(idx);
                                        }
                                        if pos % 2 == 1 {
                                            ui.end_row();
                                        }
                                    }
                                });
                        });
                }
            }
            if let Some(idx) = clicked_preset_idx {
                self.load_catalog_item(idx);
            }

            ui.add_space(6.0);
            let extra_avatars: Vec<(String, PathBuf)> = self
                .core
                .local_avatars_cache
                .iter()
                .filter(|(name, _)| {
                    !name.eq_ignore_ascii_case("endfield_xaihi.glb")
                        && !name.eq_ignore_ascii_case("silver_palace_faessy.glb")
                        && !name.eq_ignore_ascii_case("BEACON_VRM1.vrm")
                })
                .cloned()
                .collect();
            egui::CollapsingHeader::new(format!("추가 로컬 아바타 ({}개)", extra_avatars.len()))
                .id_salt("outliner_local_avatars")
                .default_open(false)
                .show(ui, |ui| {
                    if ui.small_button("목록 새로고침").clicked() {
                        self.core.refresh_local_avatars();
                    }
                    if extra_avatars.is_empty() {
                        ui.label(
                            RichText::new("Assets/Avatars 폴더에 넣은 파일이 여기 표시됩니다.")
                                .small()
                                .color(Color32::from_rgb(142, 156, 178)),
                        );
                    } else {
                        for (name, path) in &extra_avatars {
                            let path_str = path.to_string_lossy().to_string();
                            let active = self.core.doc.actor_id == path_str;
                            if ui.selectable_label(active, name).clicked() {
                                self.pending_cmd.push(ForgeCommand::LoadActor {
                                    actor_id: path_str,
                                });
                            }
                        }
                    }
                });

            if !self.core.recent_actors.is_empty() {
                let recent = self.core.recent_actors.clone();
                egui::CollapsingHeader::new(format!("최근 불러온 모델 ({}개)", recent.len()))
                    .id_salt("outliner_recent_actors")
                    .default_open(true)
                    .show(ui, |ui| {
                        for item in &recent {
                            let short = std::path::Path::new(item)
                                .file_name()
                                .and_then(|s| s.to_str())
                                .unwrap_or(item);
                            let active = self.core.doc.actor_id == *item;
                            if ui.selectable_label(active, short).on_hover_text(item).clicked() {
                                self.pending_cmd.push(ForgeCommand::LoadActor {
                                    actor_id: item.clone(),
                                });
                            }
                        }
                    });
            }

            ui.separator();
            let bone_count = self.core.sim.actor.skeleton.unique_skinned_count();
            egui::CollapsingHeader::new(format!(
                "뼈대 계층 ({bone_count}본 · 고급 포즈용)"
            ))
            .id_salt("outliner_bone_hierarchy")
            .default_open(false)
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label("검색:");
                    ui.text_edit_singleline(&mut self.core.bone_filter);
                });
                if !self.core.doc.bone_overrides.is_empty()
                    && ui.button("본 포즈 오프셋 초기화").clicked()
                {
                    self.pending_cmd.push(ForgeCommand::ResetBoneOverrides);
                }
                let filter = self.core.bone_filter.to_ascii_lowercase();
                for (bi, b) in self.core.sim.actor.skeleton.bones.iter().enumerate() {
                    if !b.is_skinned {
                        continue;
                    }
                    if !filter.is_empty() && !b.name.to_ascii_lowercase().contains(&filter) {
                        continue;
                    }
                    let sel = self.core.selected_bone == Some(bi);
                    if ui.selectable_label(sel, &b.name).clicked() {
                        self.core.selected_bone = Some(bi);
                    }
                }
            });
        });
    }

    fn ui_catalog(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.heading(format!("3D 카탈로그 ({}개)", self.catalog.index.items.len()));
            if ui.small_button("+ 폴더 연결").clicked()
                && let Some(dir) = rfd::FileDialog::new().pick_folder()
            {
                let dir_str = dir.to_string_lossy().to_string();
                let label = dir
                    .file_name()
                    .and_then(|s| s.to_str())
                    .filter(|s| !s.is_empty())
                    .unwrap_or("로컬 카탈로그")
                    .to_string();
                let mut cfg = self.catalog.index.config.clone();
                if !cfg
                    .sources
                    .iter()
                    .any(|s| s.root_path.eq_ignore_ascii_case(&dir_str))
                {
                    cfg.sources.push(CatalogSourceEntry {
                        label,
                        root_path: dir_str,
                    });
                    let local_p = CatalogConfig::local_config_path();
                    if let Err(e) = cfg.save_atomic(&local_p) {
                        self.core.status_banner = format!("카탈로그 설정 저장 실패: {e}");
                    } else {
                        self.core.status_banner = "로컬 카탈로그 폴더 연결 완료".into();
                    }
                    self.catalog.reload(cfg);
                }
            }
            if ui.small_button("새로고침").clicked() {
                let cfg = self.catalog.index.config.clone();
                self.catalog.reload(cfg);
                self.core.status_banner = self.catalog.index.last_status.clone();
            }
        });

        // Connected source chips with disconnect buttons
        if !self.catalog.index.config.sources.is_empty() {
            let mut remove_idx: Option<usize> = None;
            ui.horizontal_wrapped(|ui| {
                for (idx, src) in self.catalog.index.config.sources.iter().enumerate() {
                    ui.label(
                        RichText::new(format!("폴더: {}", src.label))
                            .small()
                            .color(Color32::from_rgb(138, 210, 255)),
                    )
                    .on_hover_text(&src.root_path);
                    if ui
                        .small_button("해제")
                        .on_hover_text("이 카탈로그 폴더 연결을 해제합니다")
                        .clicked()
                    {
                        remove_idx = Some(idx);
                    }
                }
            });
            if let Some(ri) = remove_idx {
                let mut cfg = self.catalog.index.config.clone();
                cfg.sources.remove(ri);
                let local_p = CatalogConfig::local_config_path();
                let _ = cfg.save_atomic(&local_p);
                self.catalog.reload(cfg);
                self.core.status_banner = "카탈로그 연결 해제 완료".into();
            }
        }

        ui.label(
            RichText::new(&self.catalog.index.last_status)
                .small()
                .color(Color32::from_rgb(154, 170, 194)),
        );
        ui.separator();

        if self.catalog.index.items.is_empty() {
            ui.add_space(10.0);
            ui.label(
                RichText::new("연결된 카탈로그가 비어 있습니다.")
                    .strong()
                    .color(Color32::from_rgb(220, 230, 245)),
            );
            ui.label(
                RichText::new(
                    "위의 '+ 폴더 연결' 버튼을 눌러 로컬 3D 모델 폴더나 unified_catalog.json이 있는 카탈로그 루트를 연결하면 .glb / .vrm / .fbx / .pmx / .obj / .blend 모델을 여기서 자유롭게 검색하고 1클릭으로 불러올 수 있습니다.",
                )
                .small()
                .color(Color32::from_rgb(160, 174, 196)),
            );
            return;
        }

        // Search & filters
        ui.horizontal(|ui| {
            ui.label("검색:");
            ui.text_edit_singleline(&mut self.catalog.search);
            if !self.catalog.search.is_empty() && ui.small_button("지우기").clicked() {
                self.catalog.search.clear();
            }
        });

        ui.horizontal_wrapped(|ui| {
            for (ff, lbl) in [
                (CatalogFormatFilter::All, "전체 포맷"),
                (CatalogFormatFilter::GlbVrm, "GLB/VRM"),
                (CatalogFormatFilter::FbxObj, "FBX/OBJ"),
                (CatalogFormatFilter::Pmx, "PMX(MMD)"),
                (CatalogFormatFilter::Blend, "BLEND(자동변환)"),
            ] {
                if ui
                    .selectable_label(self.catalog.format_filter == ff, lbl)
                    .clicked()
                {
                    self.catalog.format_filter = ff;
                }
            }
        });

        if self.catalog.index.source_labels.len() > 1 {
            ui.horizontal_wrapped(|ui| {
                if ui
                    .selectable_label(self.catalog.source_filter.is_none(), "전체 출처")
                    .clicked()
                {
                    self.catalog.source_filter = None;
                }
                for sl in &self.catalog.index.source_labels {
                    let active = self.catalog.source_filter.as_deref() == Some(sl.as_str());
                    if ui.selectable_label(active, sl).clicked() {
                        self.catalog.source_filter = Some(sl.clone());
                    }
                }
            });
        }
        ui.separator();

        let query_terms: Vec<String> = self
            .catalog
            .search
            .split_whitespace()
            .map(|s| s.to_ascii_lowercase())
            .collect();
        let filtered_indices: Vec<usize> = self
            .catalog
            .index
            .items
            .iter()
            .enumerate()
            .filter(|(_, it)| {
                if let Some(ref sf) = self.catalog.source_filter
                    && &it.source_label != sf
                {
                    return false;
                }
                let fmt_ok = match self.catalog.format_filter {
                    CatalogFormatFilter::All => true,
                    CatalogFormatFilter::GlbVrm => {
                        matches!(
                            it.format,
                            ModelFormat::Glb | ModelFormat::Gltf | ModelFormat::Vrm
                        )
                    }
                    CatalogFormatFilter::FbxObj => {
                        matches!(it.format, ModelFormat::Fbx | ModelFormat::Obj)
                    }
                    CatalogFormatFilter::Pmx => it.format == ModelFormat::Pmx,
                    CatalogFormatFilter::Blend => it.format == ModelFormat::Blend,
                };
                if !fmt_ok {
                    return false;
                }
                query_terms.iter().all(|q| it.search_blob.contains(q))
            })
            .map(|(i, _)| i)
            .collect();

        ui.label(
            RichText::new(format!("표시 중: {}개 모델", filtered_indices.len()))
                .small()
                .color(Color32::from_rgb(156, 178, 206)),
        );

        let busy = self.bg_job.is_some();
        let ctx_clone = ui.ctx().clone();
        let mut clicked_load: Option<usize> = None;

        egui::ScrollArea::vertical()
            .id_salt("catalog_items_scroll")
            .show_rows(ui, 58.0, filtered_indices.len(), |ui, row_range| {
                for row in row_range {
                    let idx = filtered_indices[row];
                    let thumb_path = self.catalog.index.items[idx].thumb_path.clone();
                    let thumb_id = thumb_path
                        .as_ref()
                        .and_then(|p| self.catalog.thumb_for(&ctx_clone, p));
                    let it = &self.catalog.index.items[idx];
                    let path_str = it.model_path.to_string_lossy().to_string();
                    let cached_glb = if it.format == ModelFormat::Blend {
                        find_cached_blend_glb(&it.model_path)
                    } else {
                        None
                    };
                    let cached_blend = cached_glb.is_some();
                    let is_active = self.core.doc.actor_id == path_str
                        || cached_glb.as_ref().is_some_and(|c| {
                            self.core.doc.actor_id == c.to_string_lossy().as_ref()
                        });

                    ui.group(|ui| {
                        ui.horizontal(|ui| {
                            if let Some(tid) = thumb_id {
                                ui.image(egui::load::SizedTexture::new(tid, egui::vec2(44.0, 44.0)));
                            }
                            ui.vertical(|ui| {
                                ui.horizontal(|ui| {
                                    let badge_col = match it.format {
                                        ModelFormat::Vrm => Color32::from_rgb(120, 224, 168),
                                        ModelFormat::Glb | ModelFormat::Gltf => {
                                            Color32::from_rgb(108, 196, 255)
                                        }
                                        ModelFormat::Fbx | ModelFormat::Obj => {
                                            Color32::from_rgb(245, 196, 108)
                                        }
                                        ModelFormat::Pmx => Color32::from_rgb(226, 146, 255),
                                        ModelFormat::Blend => Color32::from_rgb(245, 146, 86),
                                    };
                                    ui.label(
                                        RichText::new(format!("[{}]", it.format.badge()))
                                            .small()
                                            .strong()
                                            .color(badge_col),
                                    );
                                    let hover_tip = if it.summary.is_empty() {
                                        format!("[{}] {}", it.id, path_str)
                                    } else {
                                        format!("[{}] {}\n{}", it.id, it.summary, path_str)
                                    };
                                    ui.label(RichText::new(&it.name).strong())
                                        .on_hover_text(hover_tip);
                                });
                                ui.horizontal(|ui| {
                                    ui.label(
                                        RichText::new(format!(
                                            "{} · {}",
                                            it.source_label,
                                            if it.category.is_empty() {
                                                "3D 모델"
                                            } else {
                                                it.category.as_str()
                                            }
                                        ))
                                        .small()
                                        .color(Color32::from_rgb(148, 164, 188)),
                                    );
                                    let btn_lbl = if is_active {
                                        "적용됨"
                                    } else if it.format == ModelFormat::Blend && !cached_blend {
                                        "변환·불러오기"
                                    } else {
                                        "불러오기"
                                    };
                                    let can_click =
                                        !(it.format == ModelFormat::Blend && !cached_blend && busy);
                                    if ui
                                        .add_enabled(can_click, egui::Button::new(btn_lbl).small())
                                        .on_hover_text(&path_str)
                                        .clicked()
                                    {
                                        clicked_load = Some(idx);
                                    }
                                });
                            });
                        });
                    });
                }
            });

        if let Some(idx) = clicked_load {
            self.load_catalog_item(idx);
        }
    }

    fn load_catalog_item(&mut self, idx: usize) {
        let Some(it) = self.catalog.index.items.get(idx).cloned() else {
            return;
        };
        let p_low = it.model_path.to_string_lossy().to_ascii_lowercase();
        let src_low = it.source_label.to_ascii_lowercase();
        let pref_mode = match it.preset_group() {
            Some(CatalogPresetGroup::Endfield) => Some(ShadingMode::EndfieldNpr),
            Some(CatalogPresetGroup::SilverPalace) => Some(ShadingMode::SilverPalace),
            None => {
                if p_low.contains("silver_palace") || src_low.contains("실버") {
                    Some(ShadingMode::SilverPalace)
                } else if p_low.contains("endfield") || src_low.contains("엔드필드") {
                    Some(ShadingMode::EndfieldNpr)
                } else {
                    None
                }
            }
        };
        if it.format == ModelFormat::Blend {
            if let Some(cached) = find_cached_blend_glb(&it.model_path) {
                let mut cmds = vec![ForgeCommand::LoadActor {
                    actor_id: cached.to_string_lossy().to_string(),
                }];
                if let Some(mode) = pref_mode {
                    cmds.push(ForgeCommand::SetShadingMode { mode });
                }
                self.pending_cmd.push(ForgeCommand::Batch {
                    label: format!("프리셋 불러오기: {}", it.short_preset_label()),
                    commands: cmds,
                });
                self.core.status_banner =
                    format!("프리셋 즉시 불러오기: {}", it.short_preset_label());
            } else {
                let blend_path = it.model_path.clone();
                let item_name = it.short_preset_label();
                let (tx, rx) = std::sync::mpsc::channel();
                let cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
                let cancel_worker = std::sync::Arc::clone(&cancel);
                self.core.status_banner = format!(
                    "Blender로 '{item_name}' (.blend -> .glb) 백그라운드 변환 중..."
                );
                let join = std::thread::spawn(move || {
                    let res =
                        convert_blend_to_cached_glb_cancellable(&blend_path, Some(&cancel_worker))
                            .map(|glb| BgJobOutcome::LoadConvertedActor {
                                actor_path: glb.to_string_lossy().to_string(),
                                message: format!(
                                    "프리셋 '{item_name}' 변환 및 불러오기 완료 (캐시 저장됨)"
                                ),
                                preferred_shading: pref_mode,
                            });
                    let _ = tx.send(res);
                });
                *self.bg_job = Some(BgJobHandle {
                    rx,
                    cancel,
                    join: Some(join),
                });
            }
        } else {
            let mut cmds = vec![ForgeCommand::LoadActor {
                actor_id: it.model_path.to_string_lossy().to_string(),
            }];
            if let Some(mode) = pref_mode {
                cmds.push(ForgeCommand::SetShadingMode { mode });
            }
            self.pending_cmd.push(ForgeCommand::Batch {
                label: format!("프리셋 불러오기: {}", it.short_preset_label()),
                commands: cmds,
            });
            self.core.status_banner = format!("모델 불러오는 중: {}", it.short_preset_label());
        }
    }

    fn ui_inspector_soft(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical().show(ui, |ui| {
            ui.label(
                RichText::new("가슴·둔부·복부·허벅지·팔뚝 5부위 실시간 탄성 물리를 조절합니다.")
                    .small()
                    .color(Color32::from_rgb(154, 174, 200)),
            );
            ui.label(
                RichText::new(format!(
                    "체적 TetFEM: {}사면체 · 바인딩 {}정점 (반전 {}건)",
                    self.core.sim.tet_fem.telemetry.tetra_count,
                    self.core.sim.tet_fem.telemetry.bound_skin_vertex_count,
                    self.core.sim.tet_fem.telemetry.inversion_count
                ))
                .small()
                .color(Color32::from_rgb(122, 198, 245)),
            );
            ui.separator();
            let mut en = self.core.doc.soft_tissue.enabled;
            if ui.checkbox(&mut en, "240 Hz 연조직 물리 활성화").changed() {
                self.pending_cmd
                    .push(ForgeCommand::SetSoftTissueEnabled { enabled: en });
            }

            ui.horizontal_wrapped(|ui| {
                for p in [
                    SoftPhysicsPreset::Off,
                    SoftPhysicsPreset::Realistic,
                    SoftPhysicsPreset::Soft,
                    SoftPhysicsPreset::Extreme,
                    SoftPhysicsPreset::JellyOverdrive,
                ] {
                    if ui
                        .selectable_label(self.core.doc.soft_tissue.preset == p, p.label_ko())
                        .clicked()
                    {
                        self.pending_cmd
                            .push(ForgeCommand::SetSoftTissuePreset { preset: p });
                    }
                }
            });

            if ui
                .button(RichText::new("전신 충격파 발사").strong())
                .clicked()
            {
                self.pending_cmd
                    .push(ForgeCommand::TriggerShockwave { strength: 1.25 });
            }

            let mut grav = self.core.doc.soft_tissue.gravity_scale;
            if ui
                .add(
                    egui::Slider::new(
                        &mut grav,
                        ForgeRanges::MIN_GRAVITY_SCALE..=ForgeRanges::MAX_GRAVITY_SCALE,
                    )
                    .text("중력 배율"),
                )
                .changed()
            {
                self.pending_cmd
                    .push(ForgeCommand::SetSoftGravity { gravity_scale: grav });
            }

            let mut coup = self.core.doc.soft_tissue.coupling;
            if ui
                .add(
                    egui::Slider::new(&mut coup, ForgeRanges::MIN_COUPLING..=ForgeRanges::MAX_COUPLING)
                        .text("이웃 파동 결합"),
                )
                .changed()
            {
                self.pending_cmd
                    .push(ForgeCommand::SetSoftCoupling { coupling: coup });
            }

            ui.separator();
            for r in 0..5 {
                let live = self.core.sim.soft_tissue.telemetry.live_disp_mm[r];
                let peak = self.core.sim.soft_tissue.telemetry.peak_disp_mm[r];
                // L04: Fixed id_salt so changing live/peak mm numbers never collapses the header!
                egui::CollapsingHeader::new(format!(
                    "{} — 실시간 {:.1}mm / 피크 {:.1}mm",
                    SOFT_REGION_LABELS_KO[r], live, peak
                ))
                .id_salt(("soft_region_card", r))
                .default_open(r == 0)
                .show(ui, |ui| {
                    let rp = self.core.doc.soft_tissue.regions[r].clone();
                    let mut inten = rp.intensity;
                    let mut stiff = rp.stiffness_scale;
                    let mut damp = rp.damping_scale;
                    if ui
                        .add(
                            egui::Slider::new(
                                &mut inten,
                                ForgeRanges::MIN_INTENSITY..=ForgeRanges::MAX_INTENSITY,
                            )
                            .text("강도"),
                        )
                        .changed()
                    {
                        self.pending_cmd.push(ForgeCommand::SetSoftRegionParam {
                            region_index: r,
                            intensity: Some(inten),
                            stiffness_scale: None,
                            damping_scale: None,
                            max_disp_scale: None,
                        });
                    }
                    if ui
                        .add(
                            egui::Slider::new(
                                &mut stiff,
                                ForgeRanges::MIN_STIFFNESS..=ForgeRanges::MAX_STIFFNESS,
                            )
                            .text("탄성 강성"),
                        )
                        .changed()
                    {
                        self.pending_cmd.push(ForgeCommand::SetSoftRegionParam {
                            region_index: r,
                            intensity: None,
                            stiffness_scale: Some(stiff),
                            damping_scale: None,
                            max_disp_scale: None,
                        });
                    }
                    if ui
                        .add(
                            egui::Slider::new(
                                &mut damp,
                                ForgeRanges::MIN_DAMPING..=ForgeRanges::MAX_DAMPING,
                            )
                            .text("감쇠"),
                        )
                        .changed()
                    {
                        self.pending_cmd.push(ForgeCommand::SetSoftRegionParam {
                            region_index: r,
                            intensity: None,
                            stiffness_scale: None,
                            damping_scale: Some(damp),
                            max_disp_scale: None,
                        });
                    }
                });
            }
        });
    }

    fn ui_inspector_hair_cloth(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical().show(ui, |ui| {
            ui.heading("헤어 (120 Hz) & VRM1 SpringBone");
            let mut h = self.core.doc.hair.clone();
            let mut hair_changed = false;
            hair_changed |= ui.checkbox(&mut h.enabled, "헤어 & 스프링본 물리 활성화").changed();

            ui.horizontal_wrapped(|ui| {
                for (preset, label) in [
                    (HairPreset::Standard, "스탠다드"),
                    (HairPreset::Silky, "실키"),
                    (HairPreset::Heavy, "헤비"),
                    (HairPreset::Bouncy, "바운시"),
                ] {
                    if ui.selectable_label(h.preset == preset, label).clicked() {
                        h.preset = preset;
                        hair_changed = true;
                    }
                }
            });
            hair_changed |= ui
                .add(egui::Slider::new(&mut h.wind_strength, 0.0..=6.0).text("바람 세기"))
                .changed();
            hair_changed |= ui
                .add(egui::Slider::new(&mut h.gust, 0.0..=2.0).text("돌풍 난류"))
                .changed();
            if hair_changed {
                self.pending_cmd.push(ForgeCommand::SetHairState { hair: h });
            }
            if ui.button("순간 돌풍 불기").clicked() {
                self.pending_cmd.push(ForgeCommand::PushHairWind {
                    impulse: [3.2, 0.4, 0.9],
                });
            }
            ui.label(format!(
                "헤어 {}체인 · 의상 {}체인 ({}본) · 최대 흔들림 {:.1}°",
                self.core.sim.hair_sim.hair_chain_count(),
                self.core.sim.hair_sim.cloth_chain_count(),
                self.core.sim.hair_sim.joint_count(),
                self.core.sim.hair_sim.max_sway_deg
            ));
            ui.label(format!(
                "VRM1 SpringBone: {}그룹 ({}본) · 최대 변위 {:.1}mm",
                self.core.sim.vrm_spring.group_count(),
                self.core.sim.vrm_spring.joint_count(),
                self.core.sim.vrm_spring.max_disp_mm
            ));

            ui.separator();
            ui.heading("NVIDIA NeDO GPU 정점 천 물리 (Apache-2.0)");
            let avail = self.core.nedo_cloth.is_available();
            let mut nedo_en = self.core.nedo_cloth.enabled;
            ui.add_enabled_ui(avail, |ui| {
                if ui
                    .checkbox(
                        &mut nedo_en,
                        "NVIDIA NeDO GPU 실시간 천 시뮬 (미설치 시 Pure Rust 폴백)",
                    )
                    .changed()
                {
                    self.core.set_nedo_cloth_enabled(nedo_en);
                }
            });
            ui.label(
                RichText::new(&self.core.nedo_cloth.telemetry.status_note)
                    .small()
                    .color(Color32::from_rgb(138, 214, 186)),
            );
            if self.core.nedo_cloth.telemetry.cloth_tris > 0 {
                ui.label(
                    RichText::new(format!(
                        "천 {}정점 ({}트라이 · 핀 {}개 · 케이지 {}정점 · 안감 {}/{}섬) · 바디 {}트라이 · 외피·안감 관통 {:.2}mm · 신장비 {:.2}x",
                        self.core.nedo_cloth.telemetry.cloth_verts,
                        self.core.nedo_cloth.telemetry.cloth_tris,
                        self.core.nedo_cloth.telemetry.pinned_verts,
                        self.core.nedo_cloth.telemetry.cage_verts,
                        self.core.nedo_cloth.telemetry.lining_islands_bound,
                        self.core.nedo_cloth.telemetry.lining_islands_detected,
                        self.core.nedo_cloth.telemetry.body_tris,
                        self.core.nedo_cloth.telemetry.max_body_depth_mm,
                        self.core.nedo_cloth.telemetry.max_edge_ratio
                    ))
                    .small()
                    .color(Color32::from_rgb(164, 184, 210)),
                );
                if ui.button("NeDO 의상 상태 초기화").clicked() {
                    self.core
                        .nedo_cloth
                        .reset_to_deformed(&self.core.sim.pose, &self.core.sim.deformed);
                }
            }

            ui.separator();
            ui.heading("실크 · 가터 (120 Hz XPBD)");
            let mut c = self.core.doc.cloth.clone();
            let mut cloth_changed = false;
            cloth_changed |= ui.checkbox(&mut c.enabled, "실크 드레이프 & 가터 활성화").changed();
            ui.horizontal_wrapped(|ui| {
                for (tk, label) in [
                    (TextileKind::Jacquard, "자카드 실크"),
                    (TextileKind::Chantilly, "샹티이 레이스"),
                    (TextileKind::Velvet, "벨벳"),
                ] {
                    if ui.selectable_label(c.textile == tk, label).clicked() {
                        c.textile = tk;
                        cloth_changed = true;
                    }
                }
            });
            cloth_changed |= ui
                .add(egui::Slider::new(&mut c.garter_tension, 0.0..=2.5).text("가터 압박 장력"))
                .changed();
            if ui.button("의상 핀 해제").clicked() {
                self.pending_cmd.push(ForgeCommand::ReleaseClothPin);
            }
            ui.label(format!(
                "실크 정점: {} · 최대 신장 {:.1}% · 최대 관통 {:.2}mm",
                self.core.sim.silk_cloth.total_vertex_count(),
                self.core.sim.silk_cloth.max_stretch_pct,
                self.core.sim.silk_cloth.max_penetration_mm
            ));

            ui.separator();
            ui.heading("나일론 스타킹 · 피부 압입 (180 Hz PBD)");
            cloth_changed |= ui.checkbox(&mut c.nylon_enabled, "나일론 스타킹 활성화").changed();
            cloth_changed |= ui
                .add(egui::Slider::new(&mut c.denier, 8.0..=120.0).text("데니어 (D)"))
                .changed();
            if cloth_changed {
                self.pending_cmd.push(ForgeCommand::SetClothState { cloth: c });
            }
            ui.horizontal_wrapped(|ui| {
                if ui.button("올풀림(Snag) 발생").clicked() {
                    self.pending_cmd.push(ForgeCommand::TriggerNylonSnag {
                        uv: [0.25, 0.30],
                        severity: 0.85,
                    });
                }
                if ui.button("스타킹 복구").clicked() {
                    self.pending_cmd.push(ForgeCommand::RepairNylon);
                }
                if ui.button("허벅지 압입").clicked() {
                    let pt = self.core.sim.nylon_snag.default_thigh_touch_point();
                    self.pending_cmd.push(ForgeCommand::ApplySkinDent {
                        world_pos: pt.to_array(),
                        depth_mm: 9.5,
                        radius_mm: 36.0,
                    });
                }
                if ui.button("압입 해제").clicked() {
                    self.pending_cmd.push(ForgeCommand::ClearSkinDent);
                }
            });
            ui.label(format!(
                "손상 이벤트: {}회 · 구멍 {}px · 올풀림 {}px · 압입 {:.1}mm",
                self.core.sim.nylon_snag.damage_events,
                self.core.sim.nylon_snag.aperture_pixels,
                self.core.sim.nylon_snag.run_pixels,
                self.core.sim.nylon_snag.skin_dent.current_depth_m * 1000.0
            ));
        });
    }

    fn ui_inspector_body(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical().show(ui, |ui| {
            let mut en = self.core.doc.body.enabled;
            if ui.checkbox(&mut en, "14채널 인체공학적 체형 변형").changed() {
                self.pending_cmd
                    .push(ForgeCommand::SetBodyEnabled { enabled: en });
            }
            ui.horizontal_wrapped(|ui| {
                for (i, name) in BODY_PRESET_NAMES.iter().enumerate() {
                    if ui
                        .selectable_label(self.core.doc.body.preset_index == i, *name)
                        .clicked()
                    {
                        self.pending_cmd
                            .push(ForgeCommand::SetBodyPreset { preset_index: i });
                    }
                }
            });
            ui.separator();
            for i in 0..14 {
                let mut v = self.core.doc.body.channels[i];
                if ui
                    .add(
                        egui::Slider::new(
                            &mut v,
                            ForgeRanges::MIN_BODY_SLIDER..=ForgeRanges::MAX_BODY_SLIDER,
                        )
                        .text(BODY_CHANNEL_LABELS_KO[i]),
                    )
                    .changed()
                {
                    self.pending_cmd.push(ForgeCommand::SetBodyChannel {
                        channel_index: i,
                        value: v,
                    });
                }
            }
        });
    }

    fn ui_inspector_motion(&mut self, ui: &mut egui::Ui) {
        let mut en = self.core.doc.timeline.motion_enabled;
        if ui.checkbox(&mut en, "2-Bone 맨발 IK & 모션 활성화").changed() {
            self.pending_cmd
                .push(ForgeCommand::SetMotionEnabled { enabled: en });
        }
        // L4-05: Only highlight a built-in clip when no external motion clip is overriding playback!
        if let Some(ext_path) = self.core.doc.timeline.external_motion_path.as_deref() {
            let short = std::path::Path::new(ext_path)
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or(ext_path);
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(format!("외부 모션 활성: {short}"))
                        .small()
                        .color(Color32::from_rgb(130, 210, 255)),
                )
                .on_hover_text(ext_path);
                if ui.small_button("해제").clicked() {
                    self.pending_cmd
                        .push(ForgeCommand::LoadExternalMotion { path: None });
                }
            });
        }
        let ext_active = self.core.doc.timeline.external_motion_path.is_some();
        ui.horizontal_wrapped(|ui| {
            for c in MotionClipId::ALL {
                if ui
                    .selectable_label(!ext_active && self.core.doc.timeline.clip == c, c.label_ko())
                    .clicked()
                {
                    self.pending_cmd.push(ForgeCommand::SetClip { clip: c });
                }
            }
        });
        ui.add_space(4.0);
        if ui
            .button("+ 모션 파일 직접 열기 (.psa / .bin / .bvh / .anim / .glb / .fbx)")
            .clicked()
            && let Some(path) = rfd::FileDialog::new()
                .add_filter("3D 모션", &["psa", "bin", "bvh", "anim", "glb", "gltf", "fbx"])
                .pick_file()
        {
            self.pending_cmd.push(ForgeCommand::LoadExternalMotion {
                path: Some(path.to_string_lossy().to_string()),
            });
        }

        ui.separator();
        ui.heading("카탈로그 모션 브라우저 (PSA · 엔드필드 BIN · BVH/GLB/FBX)");
        let sp_groups = self
            .catalog
            .motion_index
            .group_indices(MotionSourceKind::SilverPalacePsa);
        let ef_groups = self
            .catalog
            .motion_index
            .group_indices(MotionSourceKind::EndfieldBin);
        let other_cnt = self.catalog.motion_index.other_clips.len();

        if sp_groups.is_empty() && ef_groups.is_empty() && other_cnt == 0 {
            ui.label(
                RichText::new(
                    "카탈로그 탭에서 로컬 폴더를 연결하면 실버 팰리스(.psa)·엔드필드(.bin)·기타 3D 모션을 여기서 바로 재생할 수 있습니다.",
                )
                .small()
                .color(Color32::from_rgb(142, 160, 186)),
            );
        } else {
            ui.horizontal_wrapped(|ui| {
                for (kind, lbl) in [
                    (
                        MotionSourceKind::SilverPalacePsa,
                        format!("실버 팰리스 PSA ({}폴더)", sp_groups.len()),
                    ),
                    (
                        MotionSourceKind::EndfieldBin,
                        format!("엔드필드 BIN ({}폴더)", ef_groups.len()),
                    ),
                    (
                        MotionSourceKind::CatalogOther,
                        format!("기타 3D ({}건)", other_cnt),
                    ),
                ] {
                    if ui
                        .selectable_label(self.catalog.motion_source_tab == kind, lbl)
                        .clicked()
                    {
                        self.catalog.motion_source_tab = kind;
                        self.catalog.selected_motion_group =
                            self.catalog.motion_index.group_indices(kind).first().copied();
                    }
                }
            });

            if let Some(match_idx) = self.catalog.motion_index.find_matching_group_for_actor(
                &self.core.doc.actor_id,
                &self.core.sim.actor.name,
            ) {
                let match_lbl = self.catalog.motion_index.groups[match_idx].label.clone();
                let match_kind = self.catalog.motion_index.groups[match_idx].kind;
                if ui
                    .small_button(format!("현재 캐릭터 전용 모션 자동 선택 ({match_lbl})"))
                    .clicked()
                {
                    self.catalog.motion_source_tab = match_kind;
                    self.catalog.selected_motion_group = Some(match_idx);
                }
            }

            let active_group_list: Vec<usize> = match self.catalog.motion_source_tab {
                MotionSourceKind::SilverPalacePsa => sp_groups,
                MotionSourceKind::EndfieldBin => ef_groups,
                MotionSourceKind::CatalogOther => Vec::new(),
            };
            if self.catalog.motion_source_tab != MotionSourceKind::CatalogOther {
                if self
                    .catalog
                    .selected_motion_group
                    .is_none_or(|g| !active_group_list.contains(&g))
                {
                    self.catalog.selected_motion_group = active_group_list.first().copied();
                }
                let cur_lbl = self
                    .catalog
                    .selected_motion_group
                    .and_then(|i| self.catalog.motion_index.groups.get(i))
                    .map(|g| g.label.as_str())
                    .unwrap_or("폴더 선택");
                egui::ComboBox::from_id_salt("catalog_motion_group_combo")
                    .selected_text(cur_lbl)
                    .width(ui.available_width().max(180.0) - 8.0)
                    .show_ui(ui, |ui| {
                        for &gi in &active_group_list {
                            let lbl = self.catalog.motion_index.groups[gi].label.clone();
                            ui.selectable_value(
                                &mut self.catalog.selected_motion_group,
                                Some(gi),
                                lbl,
                            );
                        }
                    });
                self.catalog.ensure_motion_group_loaded();
            }

            ui.horizontal(|ui| {
                ui.label(RichText::new("검색:").small());
                ui.text_edit_singleline(&mut self.catalog.motion_search);
                if !self.catalog.motion_search.is_empty() && ui.small_button("×").clicked() {
                    self.catalog.motion_search.clear();
                }
            });

            let mterms: Vec<String> = self
                .catalog
                .motion_search
                .split_whitespace()
                .map(|s| s.to_ascii_lowercase())
                .collect();
            let clips_slice: &[CatalogMotionClip] =
                if self.catalog.motion_source_tab == MotionSourceKind::CatalogOther {
                    &self.catalog.motion_index.other_clips
                } else {
                    &self.catalog.cached_motion_clips
                };
            let matched_rows: Vec<usize> = clips_slice
                .iter()
                .enumerate()
                .filter(|(_, c)| mterms.iter().all(|q| c.search_blob.contains(q)))
                .map(|(i, _)| i)
                .collect();
            ui.label(
                RichText::new(format!(
                    "표시 중: {} / {}개 모션 클립",
                    matched_rows.len(),
                    clips_slice.len()
                ))
                .small()
                .color(Color32::from_rgb(154, 176, 204)),
            );

            let mut clicked_motion_path: Option<(String, String)> = None;
            egui::ScrollArea::vertical()
                .id_salt("catalog_motion_clips_scroll")
                .max_height(220.0)
                .show_rows(ui, 22.0, matched_rows.len(), |ui, row_range| {
                    for row in row_range {
                        let c = &clips_slice[matched_rows[row]];
                        let pstr = c.path.to_string_lossy().to_string();
                        let active =
                            self.core.doc.timeline.external_motion_path.as_deref() == Some(pstr.as_str());
                        let label = if c.rel_category.is_empty() {
                            format!("[{}] {}", c.format_badge, c.name)
                        } else {
                            format!("[{}] {}  ({})", c.format_badge, c.name, c.rel_category)
                        };
                        if ui
                            .selectable_label(active, label)
                            .on_hover_text(&pstr)
                            .clicked()
                        {
                            clicked_motion_path = Some((pstr, c.name.clone()));
                        }
                    }
                });
            if let Some((path, cname)) = clicked_motion_path {
                self.pending_cmd
                    .push(ForgeCommand::LoadExternalMotion { path: Some(path) });
                self.core.status_banner = format!("카탈로그 모션 재생 중: {cname}");
            }
        }
        ui.separator();
        ui.heading("False Ledger 액션 클립 (18종) · 무기 소품 (7종)");
        let cur_wep = self.core.doc.timeline.weapon_prop.as_deref();
        ui.horizontal_wrapped(|ui| {
            if ui.selectable_label(cur_wep.is_none(), "무기 없음").clicked() {
                self.pending_cmd
                    .push(ForgeCommand::SetWeaponProp { weapon: None });
            }
            for w in BuiltinAssetPaths::list_builtin_weapons() {
                if ui.selectable_label(cur_wep == Some(w.as_str()), &w).clicked() {
                    self.pending_cmd
                        .push(ForgeCommand::SetWeaponProp { weapon: Some(w) });
                }
            }
        });
        ui.horizontal_wrapped(|ui| {
            for clip_path in BuiltinAssetPaths::list_builtin_clips() {
                let stem = clip_path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("clip");
                let path_str = clip_path.to_string_lossy().to_string();
                let active = self.core.doc.timeline.external_motion_path.as_deref()
                    == Some(path_str.as_str());
                if ui.selectable_label(active, stem).clicked() {
                    self.pending_cmd.push(ForgeCommand::LoadExternalMotion {
                        path: Some(path_str),
                    });
                }
            }
        });
        if self.core.sim.retarget_metrics.is_false_ledger_action {
            let rm = &self.core.sim.retarget_metrics;
            let grip_text = if rm.left_hand_attached_to_grip {
                format!(
                    "양손 그립 오차 R {:.2}mm / L {:.2}mm (최대 {:.2}mm)",
                    rm.right_hand_grip_err_mm, rm.left_hand_grip_err_mm, rm.hand_grip_err_mm
                )
            } else {
                format!("오른손 그립 오차 {:.2}mm", rm.right_hand_grip_err_mm)
            };
            ui.label(
                RichText::new(format!(
                    "리타게팅 접지 오차 {:.2}mm · {grip_text}",
                    rm.foot_floor_err_mm,
                ))
                .small()
                .color(Color32::from_rgb(130, 230, 175)),
            );
        }

        ui.separator();
        ui.heading("조명 · 노출");
        ui.horizontal_wrapped(|ui| {
            for (lp, label) in [
                (LightingPreset::Studio3Point, "스튜디오 3점"),
                (LightingPreset::RimDramatic, "림 드라마틱"),
                (LightingPreset::SoftDaylight, "소프트 자연광"),
                (LightingPreset::LabNeutral, "과학 랩 중립"),
            ] {
                if ui
                    .selectable_label(self.core.doc.viewport.lighting_preset == lp, label)
                    .clicked()
                {
                    self.pending_cmd
                        .push(ForgeCommand::SetLightingPreset { preset: lp });
                }
            }
        });
        let mut exp = self.core.doc.viewport.exposure;
        if ui
            .add(
                egui::Slider::new(&mut exp, ForgeRanges::MIN_EXPOSURE..=ForgeRanges::MAX_EXPOSURE)
                    .text("노출"),
            )
            .changed()
        {
            self.pending_cmd
                .push(ForgeCommand::SetExposure { exposure: exp });
        }

        ui.separator();
        ui.heading("Cascadeur 생체역학 텔레메트리");
        let bm = &self.core.sim.motion_ik.biomech;
        ui.label(format!(
            "무게중심 (CoM): ({:.2}, {:.2}, {:.2}) m",
            bm.com_world.x, bm.com_world.y, bm.com_world.z
        ));
        ui.label(if bm.is_airborne {
            "지지면 상태: 공중 상태 (비접지)"
        } else if bm.com_in_support {
            "지지면 안정: 내부 (균형 안정)"
        } else {
            "지지면 경고: 외부 (동적 이동 중)"
        });
    }

    fn ui_inspector_vtuber(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical().show(ui, |ui| {
            ui.heading("VTuber 9종 표정 · 5모음 립싱크 · 시선");
            let mut vt = self.core.doc.vtuber.clone();
            let mut changed = false;

            ui.horizontal_wrapped(|ui| {
                for &expr in &VTUBER_EXPRESSION_NAMES {
                    if ui
                        .selectable_label(vt.expression.eq_ignore_ascii_case(expr), expr)
                        .clicked()
                    {
                        vt.expression = expr.to_string();
                        changed = true;
                    }
                }
            });
            changed |= ui
                .add(egui::Slider::new(&mut vt.expr_strength, 0.0..=1.0).text("표정 강도"))
                .changed();

            ui.separator();
            changed |= ui.checkbox(&mut vt.auto_blink, "자동 눈깜빡임 (윙크 시 자동 억제)").changed();
            changed |= ui.checkbox(&mut vt.vowel_auto, "자동 5모음 립싱크 파형").changed();
            changed |= ui
                .add(egui::Slider::new(&mut vt.lip_volume, 0.0..=1.5).text("발화 음량"))
                .changed();

            ui.horizontal_wrapped(|ui| {
                if ui.selectable_label(vt.vowel_index.is_none(), "수동 모음 없음").clicked() {
                    vt.vowel_index = None;
                    changed = true;
                }
                for (i, &vname) in VTUBER_VOWEL_NAMES.iter().enumerate() {
                    if ui
                        .selectable_label(vt.vowel_index == Some(i as u8), vname)
                        .clicked()
                    {
                        vt.vowel_index = Some(i as u8);
                        changed = true;
                    }
                }
            });

            ui.separator();
            changed |= ui
                .add(egui::Slider::new(&mut vt.gaze_xy[0], -1.0..=1.0).text("시선 좌/우"))
                .changed();
            changed |= ui
                .add(egui::Slider::new(&mut vt.gaze_xy[1], -1.0..=1.0).text("시선 상/하"))
                .changed();

            if changed {
                self.pending_cmd.push(ForgeCommand::SetVtuberState { vtuber: vt });
            }

            ui.separator();
            ui.label(format!(
                "활성 표정 모프: {}개 · 최대 얼굴 정점 변위: {:.2} mm",
                self.core.sim.vtuber.last_active_morphs,
                self.core.sim.vtuber.last_face_vertex_disp_mm
            ));
        });
    }

    fn ui_inspector_ext(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical().show(ui, |ui| {
            ui.heading("Blender 5.3 Cycles 오프라인 패스트레이싱 브리지");
            ui.label(format!("감지된 Blender: {}", self.blender_label));
            let busy = self.bg_job.is_some();
            if ui
                .add_enabled(
                    !busy,
                    egui::Button::new("현재 포즈 Cycles 원클릭 렌더 (Captures/cycles_render.png)"),
                )
                .clicked()
            {
                let snap = PosedSceneSnapshot::capture(
                    &self.core.sim,
                    self.core.loaded_weapon.as_ref(),
                    &self.core.camera,
                    self.core.doc.viewport.exposure,
                );
                let (tx, rx) = std::sync::mpsc::channel();
                let cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
                let cancel_worker = std::sync::Arc::clone(&cancel);
                self.core.status_banner = "Blender Cycles 백그라운드 렌더링 중...".into();
                let join = std::thread::spawn(move || {
                    let res = render_snapshot_cycles_cancellable(
                        &snap,
                        "Captures/cycles_render.png",
                        1600,
                        960,
                        32,
                        Some(&cancel_worker),
                    )
                    .map(|r| {
                        BgJobOutcome::Message(format!(
                            "Cycles 렌더 완료 ({} {}x{}, 정점 {}, 명암범위 {})",
                            r.blender_version, r.width, r.height, r.exported_vertices, r.luma_span
                        ))
                    })
                    .map_err(|e| e.to_string());
                    let _ = tx.send(res);
                });
                *self.bg_job = Some(BgJobHandle {
                    rx,
                    cancel,
                    join: Some(join),
                });
            }

            ui.separator();
            ui.heading("신뢰된 외부 MCP 호스트 (세션 문서와 분리됨)");
            ui.label("보안을 위해 외부 실행 명령은 세션(.forge.json)이 아닌 로컬 trusted_mcp_hosts.json에만 저장됩니다.");
            let mut changed = false;
            for srv in &mut self.core.trusted_mcps.servers {
                ui.group(|ui| {
                    ui.horizontal(|ui| {
                        if ui.checkbox(&mut srv.enabled, "").changed() {
                            changed = true;
                        }
                        ui.strong(&srv.name);
                        ui.label(format!("({} {})", srv.command, srv.args.join(" ")));
                    });
                });
            }
            if changed {
                match self
                    .core
                    .trusted_mcps
                    .save_atomic(&self.core.trusted_mcp_path)
                {
                    Ok(()) => {
                        self.core.status_banner = "신뢰된 외부 MCP 호스트 설정 저장 완료".into()
                    }
                    Err(e) => self.core.status_banner = format!("호스트 설정 저장 실패: {e}"),
                }
            }
            if ui
                .add_enabled(!busy, egui::Button::new("외부 MCP 연결 왕복 테스트 (Tripo3D Mock)"))
                .clicked()
            {
                let (tx, rx) = std::sync::mpsc::channel();
                let cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
                let cancel_worker = std::sync::Arc::clone(&cancel);
                self.core.status_banner = "외부 MCP 호스트 왕복 검증 중...".into();
                let join = std::thread::spawn(move || {
                    let res = verify_external_mcp_host_roundtrip_cancellable(Some(&cancel_worker))
                        .map(|v| {
                            BgJobOutcome::Message(format!(
                                "외부 MCP 왕복 검증 성공 (GLB 로드 정점 {v}개)"
                            ))
                        });
                    let _ = tx.send(res);
                });
                *self.bg_job = Some(BgJobHandle {
                    rx,
                    cancel,
                    join: Some(join),
                });
            }
            ui.separator();
            ui.label(format!("상태: {}", self.core.status_banner));
        });
    }

    fn ui_timeline_waveform(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            let play_txt = if self.core.doc.timeline.paused {
                "재생"
            } else {
                "일시정지"
            };
            if ui.button(play_txt).clicked() {
                self.pending_cmd.push(ForgeCommand::SetPaused {
                    paused: !self.core.doc.timeline.paused,
                });
            }
            if ui.button("-1f").clicked() {
                let prev = (self.core.doc.timeline.frame + ForgeRanges::TOTAL_FRAMES - 1)
                    % ForgeRanges::TOTAL_FRAMES;
                self.pending_cmd.push(ForgeCommand::SetPaused { paused: true });
                self.pending_cmd.push(ForgeCommand::SetFrame { frame: prev });
            }
            if ui.button("+1f").clicked() {
                let next = (self.core.doc.timeline.frame + 1) % ForgeRanges::TOTAL_FRAMES;
                self.pending_cmd.push(ForgeCommand::SetPaused { paused: true });
                self.pending_cmd.push(ForgeCommand::SetFrame { frame: next });
            }

            let mut f = self.core.doc.timeline.frame;
            if ui
                .add(egui::Slider::new(&mut f, 0..=(ForgeRanges::TOTAL_FRAMES - 1)).text("프레임"))
                .changed()
            {
                self.pending_cmd.push(ForgeCommand::SetPaused { paused: true });
                self.pending_cmd.push(ForgeCommand::SetFrame { frame: f });
            }

            let mut ts = self.core.doc.timeline.time_scale;
            if ui
                .add(
                    egui::Slider::new(&mut ts, ForgeRanges::MIN_TIME_SCALE..=ForgeRanges::MAX_TIME_SCALE)
                        .text("배속"),
                )
                .changed()
            {
                self.pending_cmd
                    .push(ForgeCommand::SetTimeScale { time_scale: ts });
            }
        });

        let colors = [
            Color32::from_rgb(255, 92, 132),
            Color32::from_rgb(255, 178, 72),
            Color32::from_rgb(102, 224, 146),
            Color32::from_rgb(84, 186, 255),
            Color32::from_rgb(192, 140, 255),
        ];
        Plot::new("soft_tissue_waveform")
            .height(ui.available_height().max(80.0))
            .legend(Legend::default())
            .show(ui, |plot_ui| {
                let head = self.core.sim.soft_tissue.history_head;
                for r in 0..5 {
                    let pts: PlotPoints = (0..WAVEFORM_LEN)
                        .map(|i| {
                            let idx = (head + i) % WAVEFORM_LEN;
                            [i as f64 / 60.0, self.core.sim.soft_tissue.waveform_history[r][idx] as f64]
                        })
                        .collect();
                    plot_ui.line(Line::new(SOFT_REGION_LABELS_KO[r], pts).color(colors[r]));
                }
            });
    }

    fn ui_ai_log(&mut self, ui: &mut egui::Ui) {
        ui.label("사람 UI 조작과 AI MCP 명령이 동일한 Undo/Redo 커맨드 스택에 실시간 기록됩니다.");
        ui.separator();
        egui::ScrollArea::vertical().stick_to_bottom(true).show(ui, |ui| {
            for entry in self.core.stack.action_log() {
                let (badge, col) = match &entry.source {
                    ActionSource::Human => ("[USER]", Color32::from_rgb(120, 195, 255)),
                    ActionSource::AiMcp { client } => {
                        let _ = client;
                        ("[AI-MCP]", Color32::from_rgb(110, 235, 155))
                    }
                    ActionSource::System => ("[SYS]", Color32::from_rgb(180, 185, 200)),
                };
                ui.horizontal(|ui| {
                    ui.label(RichText::new(format!("#{:03}", entry.seq)).monospace().weak());
                    ui.label(RichText::new(badge).monospace().color(col));
                    ui.label(&entry.summary);
                });
            }
        });
    }
}

impl eframe::App for ForgeStudioApp {
    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        let now = Instant::now();
        // L4-04: Measure displayed FPS from unclamped real frame duration so <20 FPS drops show honestly!
        let raw_dt = now.duration_since(self.last_frame).as_secs_f32().max(1e-4);
        self.last_frame = now;
        let inst_fps = 1.0 / raw_dt;
        self.fps_smooth = self.fps_smooth * 0.92 + inst_fps * 0.08;
        let dt = raw_dt.clamp(1.0 / 240.0, ForgeRanges::MAX_STEP_DT);

        let wgpu_state = frame
            .wgpu_render_state()
            .expect("eframe running with wgpu backend");

        // M-05: Reap completed HTTP-bridge external MCP threads cleanly each frame
        let mut i = 0;
        while i < self.ext_mcp_jobs.len() {
            if self.ext_mcp_jobs[i].1.is_finished() {
                let (_, j) = self.ext_mcp_jobs.swap_remove(i);
                let _ = j.join();
            } else {
                i += 1;
            }
        }
        if let Some(rx) = &self.blender_probe_rx
            && let Ok(lbl) = rx.try_recv()
        {
            self.blender_label = lbl;
            self.blender_probe_rx = None;
            if let Some(j) = self.blender_probe_join.take() {
                let _ = j.join();
            }
        }
        let finished_outcome = self.bg_job.as_ref().and_then(|job| match job.rx.try_recv() {
            Ok(Ok(outcome)) => Some(Some(outcome)),
            Ok(Err(err)) => Some(Some(BgJobOutcome::Message(format!(
                "백그라운드 작업 오류: {err}"
            )))),
            Err(std::sync::mpsc::TryRecvError::Disconnected) => Some(None),
            Err(std::sync::mpsc::TryRecvError::Empty) => None,
        });
        if let Some(maybe_outcome) = finished_outcome {
            if let Some(outcome) = maybe_outcome {
                match outcome {
                    BgJobOutcome::Message(msg) => {
                        self.core.status_banner = msg;
                    }
                    BgJobOutcome::LoadConvertedActor {
                        actor_path,
                        message,
                        preferred_shading,
                    } => {
                        self.pending_cmd.push(ForgeCommand::LoadActor {
                            actor_id: actor_path,
                        });
                        if let Some(mode) = preferred_shading {
                            self.pending_cmd.push(ForgeCommand::SetShadingMode { mode });
                        }
                        self.core.status_banner = message;
                    }
                }
            }
            if let Some(mut job) = self.bg_job.take() {
                job.cancel_and_join();
            }
        }

        self.poll_live_mcp_bridge(wgpu_state);
        self.handle_global_shortcuts(&ctx);

        // Drag & Drop support for 3D character models (.fbx/.vrm/.glb/.gltf/.obj) and external motions (.bvh/.anim)
        let (hovered_count, dropped_paths): (usize, Vec<PathBuf>) = ctx.input(|i| {
            let hov = i.raw.hovered_files.len();
            let drops = i
                .raw
                .dropped_files
                .iter()
                .map(|f| f.path().to_path_buf())
                .collect();
            (hov, drops)
        });
        for path in dropped_paths {
            let ext = path
                .extension()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            match ext.as_str() {
                "fbx" | "vrm" | "glb" | "gltf" | "obj" | "pmx" => {
                    self.pending_cmd.push(ForgeCommand::LoadActor {
                        actor_id: path.to_string_lossy().to_string(),
                    });
                    self.core.status_banner = format!(
                        "드래그 앤 드롭으로 캐릭터 불러오는 중: {}",
                        path.file_name()
                            .and_then(|s| s.to_str())
                            .unwrap_or("3D 모델")
                    );
                    break;
                }
                "blend" => {
                    let fname = path
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("Blender 모델")
                        .to_string();
                    if let Some(cached) = find_cached_blend_glb(&path) {
                        self.pending_cmd.push(ForgeCommand::LoadActor {
                            actor_id: cached.to_string_lossy().to_string(),
                        });
                        self.core.status_banner =
                            format!("드래그 앤 드롭 캐시 모델 즉시 불러오기: {fname}");
                    } else if self.bg_job.is_none() {
                        let (tx, rx) = std::sync::mpsc::channel();
                        let cancel =
                            std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
                        let cancel_worker = std::sync::Arc::clone(&cancel);
                        self.core.status_banner =
                            format!("Blender로 '{fname}' (.blend -> .glb) 백그라운드 변환 중...");
                        let join = std::thread::spawn(move || {
                            let res = convert_blend_to_cached_glb_cancellable(
                                &path,
                                Some(&cancel_worker),
                            )
                            .map(|glb| BgJobOutcome::LoadConvertedActor {
                                actor_path: glb.to_string_lossy().to_string(),
                                message: format!("'{fname}' 변환 및 불러오기 완료 (캐시 저장됨)"),
                                preferred_shading: None,
                            });
                            let _ = tx.send(res);
                        });
                        self.bg_job = Some(BgJobHandle {
                            rx,
                            cancel,
                            join: Some(join),
                        });
                    } else {
                        self.core.status_banner =
                            "다른 백그라운드 작업이 진행 중입니다. 완료 후 다시 놓아 주세요."
                                .into();
                    }
                    break;
                }
                "bvh" | "anim" | "psa" | "bin" => {
                    self.pending_cmd.push(ForgeCommand::LoadExternalMotion {
                        path: Some(path.to_string_lossy().to_string()),
                    });
                    self.core.status_banner = format!(
                        "드래그 앤 드롭으로 모션 불러오는 중: {}",
                        path.file_name()
                            .and_then(|s| s.to_str())
                            .unwrap_or("모션 클립")
                    );
                    break;
                }
                _ => {
                    self.core.status_banner = format!(
                        "지원하지 않는 파일 형식(.{ext})입니다 — FBX/VRM/GLB/GLTF/OBJ/BLEND 또는 PSA/BIN/BVH/ANIM을 놓아 주세요."
                    );
                }
            }
        }

        self.draw_top_bar(ui);
        self.process_pending_commands(&wgpu_state.device, &wgpu_state.queue);

        self.core.step_frame(dt);

        {
            let mut egui_r = wgpu_state.renderer.write();
            let mut viewer = ForgeTabViewer {
                core: &mut self.core,
                renderer: &mut self.renderer,
                viewport_tex_id: self.viewport_tex_id,
                device: &wgpu_state.device,
                queue: &wgpu_state.queue,
                egui_renderer: &mut egui_r,
                pending_cmd: &mut self.pending_cmd,
                viewport_drag_owner: &mut self.viewport_drag_owner,
                camera_drag_start: &mut self.camera_drag_start,
                physical_keys_down: &self.physical_keys_down,
                bg_job: &mut self.bg_job,
                blender_label: &self.blender_label,
                catalog: &mut self.catalog,
                fps: self.fps_smooth,
                dt,
                last_viewport_rect: None,
                rendered_tabs: None,
            };
            let dock_style = Style::from_egui(ctx.style_of(egui::Theme::Dark).as_ref());
            DockArea::new(&mut self.dock_state)
                .style(dock_style)
                .show_inside(ui, &mut viewer);
        }

        if hovered_count > 0 {
            let screen = ctx.content_rect();
            let painter = ctx.layer_painter(egui::LayerId::new(
                egui::Order::Foreground,
                egui::Id::NULL.with("forge_file_drop_overlay"),
            ));
            painter.rect_filled(screen, 0.0, Color32::from_rgba_unmultiplied(12, 20, 34, 175));
            painter.text(
                screen.center(),
                egui::Align2::CENTER_CENTER,
                "3D 캐릭터(.fbx / .vrm / .glb / .pmx / .obj / .blend) 또는 모션(.bvh / .anim) 파일을 놓으면 바로 불러옵니다",
                egui::FontId::proportional(20.0),
                Color32::from_rgb(138, 214, 255),
            );
        }

        draw_shortcuts_window(&ctx, &self.core, &mut self.pending_cmd, &mut self.show_shortcuts);

        self.process_pending_commands(&wgpu_state.device, &wgpu_state.queue);
        ctx.request_repaint();
    }
}

/// Phase 5: Real interactive 5-dock GUI E2E verification metrics.
#[derive(Debug, Clone)]
pub struct GuiE2eResult {
    pub ok: bool,
    pub width: u32,
    pub height: u32,
    pub actions_verified: u32,
    pub luma_span: u8,
}

/// Drives the REAL 5-dock `ForgeStudioApp` UI (`egui` + `egui_dock` + `egui_plot` + `ForgeRenderer` +
/// `egui_wgpu::Renderer`) offscreen on actual GPU hardware, exercising real mouse drag orbit,
/// IME-independent physical keyboard shortcuts, Undo/Redo, `[F]` bounds focus, and compositing
/// the full `width x height` Korean 5-dock IDE screenshot (`proof_18_gui_ide_e2e.png`).
pub fn run_interactive_gui_e2e(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    core: &mut StudioCore,
    renderer: &mut ForgeRenderer,
    width: u32,
    height: u32,
    out_png: Option<&std::path::Path>,
) -> Result<GuiE2eResult, String> {
    let ctx = egui::Context::default();
    configure_korean_fonts(&ctx);
    apply_pro_dcc_theme(&ctx);

    let mut egui_renderer = egui_wgpu::Renderer::new(
        device,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        egui_wgpu::RendererOptions::default(),
    );
    let viewport_tex_id = egui_renderer.register_native_texture(
        device,
        &renderer.targets.resolve_view,
        wgpu::FilterMode::Linear,
    );

    let mut dock_state = build_default_dock_state();
    let mut pending_cmd: Vec<ForgeCommand> = Vec::new();
    let mut viewport_drag_owner: Option<PointerButton> = None;
    let mut camera_drag_start: Option<CameraState> = None;
    let mut physical_keys_down: HashSet<Key> = HashSet::new();
    let mut show_shortcuts = false;
    let mut bg_job: Option<BgJobHandle> = None;
    let mut catalog = CatalogUiState {
        index: CatalogIndex::load_from_config(CatalogConfig::default()),
        motion_index: CatalogMotionIndex::default(),
        motion_source_tab: MotionSourceKind::SilverPalacePsa,
        selected_motion_group: None,
        cached_motion_group_idx: None,
        cached_motion_clips: Vec::new(),
        motion_search: String::new(),
        search: String::new(),
        preset_search: String::new(),
        source_filter: None,
        format_filter: CatalogFormatFilter::All,
        thumb_cache: std::collections::HashMap::new(),
    };
    let blender_label = "Blender 5.3.1 (E2E)".to_string();
    let e2e_session_path = std::env::temp_dir().join("forge_gui_e2e_session.forge.json");
    let screen_rect = egui::Rect::from_min_size(
        egui::pos2(0.0, 0.0),
        egui::vec2(width as f32, height as f32),
    );
    let mut sim_time_s = 0.0f64;
    let mut measured_fps = 60.0f32;
    let mut last_wall = std::time::Instant::now();

    let mut run_gui_frame = |events: Vec<egui::Event>,
                             _modifiers: egui::Modifiers,
                             core: &mut StudioCore,
                             renderer: &mut ForgeRenderer|
     -> (egui::FullOutput, Option<egui::Rect>, HashSet<DockTab>) {
        let wall_dt = last_wall.elapsed().as_secs_f32().max(1.0 / 240.0);
        last_wall = std::time::Instant::now();
        measured_fps = (1.0 / wall_dt).clamp(1.0, 240.0);
        sim_time_s += 1.0 / 60.0;
        let raw = egui::RawInput {
            screen_rect: Some(screen_rect),
            time: Some(sim_time_s),
            predicted_dt: 1.0 / 60.0,
            events,
            ..Default::default()
        };
        let mut vp_rect = None;
        let mut rendered_tabs = HashSet::new();
        let full_output = ctx.run_ui(raw, |ui| {
            let ctx_ref = ui.ctx().clone();
            // H-07: Invoke the EXACT shared production shortcut handler & top bar!
            apply_global_shortcuts(
                &ctx_ref,
                core,
                &mut pending_cmd,
                &mut physical_keys_down,
                &mut show_shortcuts,
            );
            draw_studio_top_bar(
                ui,
                core,
                &mut pending_cmd,
                &e2e_session_path,
                None,
                &mut show_shortcuts,
            );

            for c in std::mem::take(&mut pending_cmd) {
                let _ = core.execute(c, ActionSource::Human);
            }
            core.step_frame(1.0 / 60.0);

            let mut viewer = ForgeTabViewer {
                core,
                renderer,
                viewport_tex_id,
                device,
                queue,
                egui_renderer: &mut egui_renderer,
                pending_cmd: &mut pending_cmd,
                viewport_drag_owner: &mut viewport_drag_owner,
                camera_drag_start: &mut camera_drag_start,
                physical_keys_down: &physical_keys_down,
                bg_job: &mut bg_job,
                blender_label: &blender_label,
                catalog: &mut catalog,
                fps: measured_fps,
                dt: 1.0 / 60.0,
                last_viewport_rect: None,
                rendered_tabs: Some(&mut rendered_tabs),
            };
            let dock_style = Style::from_egui(ctx_ref.style_of(egui::Theme::Dark).as_ref());
            DockArea::new(&mut dock_state)
                .style(dock_style)
                .show_inside(ui, &mut viewer);
            vp_rect = viewer.last_viewport_rect;
            draw_shortcuts_window(&ctx_ref, core, &mut pending_cmd, &mut show_shortcuts);

            for c in std::mem::take(&mut pending_cmd) {
                let _ = core.execute(c, ActionSource::Human);
            }
        });
        for (id, deltas) in &full_output.textures_delta.set {
            for image_delta in deltas {
                egui_renderer.update_texture(device, queue, *id, image_delta);
            }
        }
        for id in &full_output.textures_delta.free {
            egui_renderer.free_texture(id);
        }
        (full_output, vp_rect, rendered_tabs)
    };

    let mut actions_verified = 0u32;

    // Reset to clean default state for deterministic GUI E2E
    core.execute(
        ForgeCommand::Batch {
            label: "GUI E2E Reset".into(),
            commands: vec![
                ForgeCommand::SetShadingMode {
                    mode: ShadingMode::StandardPbr,
                },
                ForgeCommand::SetActiveTool {
                    tool: ViewportTool::Select,
                },
                ForgeCommand::SetNavPreset {
                    preset: NavPreset::Unity,
                },
                ForgeCommand::SetPaused { paused: true },
                ForgeCommand::SetClip {
                    clip: MotionClipId::IdleBreath,
                },
                ForgeCommand::SetFrame { frame: 0 },
                ForgeCommand::SetCamera {
                    camera: CameraState {
                        yaw_deg: 16.0,
                        pitch_deg: 5.0,
                        radius: 2.90,
                        target: [0.0, 0.80, 0.0],
                        fov_y_deg: 36.0,
                    },
                },
            ],
        },
        ActionSource::System,
    )?;

    // Action 1: Initial 5-dock layout & verify ALL 4 active dock panes + viewport Rect rendered (H-07)
    let (out1, vp_rect1, tabs1) = run_gui_frame(vec![], egui::Modifiers::NONE, core, renderer);
    let vp_rect = vp_rect1.ok_or("GUI E2E: viewport dock rect not produced")?;
    let required_tabs = [
        DockTab::Outliner,
        DockTab::Viewport,
        DockTab::TimelineWaveform,
        DockTab::InspectorSoft,
    ];
    let missing_tabs: Vec<DockTab> = required_tabs
        .iter()
        .copied()
        .filter(|t| !tabs1.contains(t))
        .collect();
    if vp_rect.width() < 300.0
        || vp_rect.height() < 200.0
        || out1.shapes.len() < 40
        || !missing_tabs.is_empty()
    {
        return Err(format!(
            "GUI E2E layout invalid: vp_rect={vp_rect:?} shapes={} missing_tabs={missing_tabs:?}",
            out1.shapes.len()
        ));
    }
    actions_verified += 1;

    // Action 2: Real Unity RMB drag orbit on center 3D viewport -> yaw changes & commits to Undo stack!
    let vp_center = vp_rect.center();
    let yaw_before = core.camera.state.yaw_deg;
    let undo_before_orbit = core.stack.undo_len();
    let _ = run_gui_frame(
        vec![
            egui::Event::PointerMoved(vp_center),
            egui::Event::PointerButton {
                pos: vp_center,
                button: PointerButton::Secondary,
                pressed: true,
                modifiers: egui::Modifiers::NONE,
            },
        ],
        egui::Modifiers::NONE,
        core,
        renderer,
    );
    let drag_end = egui::pos2(vp_center.x + 80.0, vp_center.y - 25.0);
    let _ = run_gui_frame(
        vec![egui::Event::PointerMoved(drag_end)],
        egui::Modifiers::NONE,
        core,
        renderer,
    );
    let _ = run_gui_frame(
        vec![egui::Event::PointerButton {
            pos: drag_end,
            button: PointerButton::Secondary,
            pressed: false,
            modifiers: egui::Modifiers::NONE,
        }],
        egui::Modifiers::NONE,
        core,
        renderer,
    );
    if (core.camera.state.yaw_deg - yaw_before).abs() < 1.0
        || core.stack.undo_len() <= undo_before_orbit
    {
        return Err(format!(
            "GUI E2E RMB orbit failed: yaw {} -> {}, undo {} -> {}",
            yaw_before,
            core.camera.state.yaw_deg,
            undo_before_orbit,
            core.stack.undo_len()
        ));
    }
    actions_verified += 1;

    // Action 3: IME-independent physical `[Space]` toggles timeline pause
    let paused_before = core.doc.timeline.paused;
    let _ = run_gui_frame(
        vec![egui::Event::Key {
            key: Key::Space,
            physical_key: Some(Key::Space),
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::NONE,
        }],
        egui::Modifiers::NONE,
        core,
        renderer,
    );
    if core.doc.timeline.paused == paused_before {
        return Err("GUI E2E Space key did not toggle pause".into());
    }
    actions_verified += 1;

    // Action 4: Verify `[W]` NEVER hijacks tools (zero conflict with Unity WASD camera fly!)
    // and physical `[2]` switches active tool cleanly to `ViewportTool::Poke`
    let _ = run_gui_frame(
        vec![egui::Event::Key {
            key: Key::W,
            physical_key: Some(Key::W),
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::NONE,
        }],
        egui::Modifiers::NONE,
        core,
        renderer,
    );
    if core.doc.viewport.active_tool != ViewportTool::Select {
        return Err(format!(
            "GUI E2E [W] key conflicted with tool shortcut and switched to {:?}",
            core.doc.viewport.active_tool
        ));
    }
    let _ = run_gui_frame(
        vec![egui::Event::Key {
            key: Key::Num2,
            physical_key: Some(Key::Num2),
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::NONE,
        }],
        egui::Modifiers::NONE,
        core,
        renderer,
    );
    if core.doc.viewport.active_tool != ViewportTool::Poke {
        return Err(format!(
            "GUI E2E [2] key did not select Poke tool: {:?}",
            core.doc.viewport.active_tool
        ));
    }
    actions_verified += 1;

    // Action 5: `[Ctrl+Z]` Undo restores Select tool
    let _ = run_gui_frame(
        vec![egui::Event::Key {
            key: Key::Z,
            physical_key: Some(Key::Z),
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::CTRL,
        }],
        egui::Modifiers::CTRL,
        core,
        renderer,
    );
    if core.doc.viewport.active_tool != ViewportTool::Select {
        return Err(format!(
            "GUI E2E Ctrl+Z did not restore Select tool: {:?}",
            core.doc.viewport.active_tool
        ));
    }
    actions_verified += 1;

    // Action 6: `[Ctrl+Y]` Redo restores Poke tool
    let _ = run_gui_frame(
        vec![egui::Event::Key {
            key: Key::Y,
            physical_key: Some(Key::Y),
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::CTRL,
        }],
        egui::Modifiers::CTRL,
        core,
        renderer,
    );
    if core.doc.viewport.active_tool != ViewportTool::Poke {
        return Err(format!(
            "GUI E2E Ctrl+Y did not restore Poke tool: {:?}",
            core.doc.viewport.active_tool
        ));
    }
    actions_verified += 1;

    // Action 7: Character bounds focus (`[F]` reframes a displaced camera back onto the character)
    core.execute(
        ForgeCommand::SetCamera {
            camera: CameraState {
                yaw_deg: 45.0,
                pitch_deg: 20.0,
                radius: 8.5,
                target: [3.0, 2.5, -2.0],
                fov_y_deg: 36.0,
            },
        },
        ActionSource::Human,
    )?;
    let _ = run_gui_frame(
        vec![egui::Event::Key {
            key: Key::F,
            physical_key: Some(Key::F),
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::NONE,
        }],
        egui::Modifiers::NONE,
        core,
        renderer,
    );
    if (core.camera.state.radius - 8.5).abs() < 0.5 || core.camera.state.target[0].abs() > 1.5 {
        return Err(format!(
            "GUI E2E [F] character focus failed: radius={:.2}, target={:?}",
            core.camera.state.radius, core.camera.state.target
        ));
    }
    actions_verified += 1;

    // Action 8: Restore PBR showcase pose, settle 2 frames, and GPU-composite the FULL 1600x960 5-dock IDE!
    core.execute(
        ForgeCommand::Batch {
            label: "GUI E2E Showcase Capture".into(),
            commands: vec![
                ForgeCommand::SetActiveTool {
                    tool: ViewportTool::Select,
                },
                ForgeCommand::SetShadingMode {
                    mode: ShadingMode::StandardPbr,
                },
                ForgeCommand::SetPaused { paused: false },
                ForgeCommand::SetCamera {
                    camera: CameraState {
                        yaw_deg: 18.0,
                        pitch_deg: 5.0,
                        radius: 2.85,
                        target: [0.0, 0.80, 0.0],
                        fov_y_deg: 36.0,
                    },
                },
            ],
        },
        ActionSource::System,
    )?;
    let _ = run_gui_frame(vec![], egui::Modifiers::NONE, core, renderer);
    let (final_out, _, _) = run_gui_frame(vec![], egui::Modifiers::NONE, core, renderer);

    // Composite final egui FullOutput (including live 3D Alet viewport texture!) via real `egui_wgpu::Renderer`
    let clipped = ctx.tessellate(final_out.shapes, 1.0);
    let screen_desc = egui_wgpu::ScreenDescriptor {
        size_in_pixels: [width, height],
        pixels_per_point: 1.0,
    };

    let target_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("gui_e2e_target"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let target_view = target_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("gui_e2e_encoder"),
    });
    egui_renderer.update_buffers(device, queue, &mut enc, &clipped, &screen_desc);
    {
        let rpass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("gui_e2e_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &target_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: 0.08,
                        g: 0.09,
                        b: 0.11,
                        a: 1.0,
                    }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            ..Default::default()
        });
        egui_renderer.render(&mut rpass.forget_lifetime(), &clipped, &screen_desc);
    }

    let unpadded_bpr = width * 4;
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let padded_bpr = unpadded_bpr.div_ceil(align) * align;
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("gui_e2e_readback"),
        size: (padded_bpr * height) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    enc.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &target_tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &staging,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_bpr),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    queue.submit(std::iter::once(enc.finish()));

    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    rx.recv()
        .map_err(|e| format!("gui e2e readback recv: {e}"))?
        .map_err(|e| format!("gui e2e map_async: {e:?}"))?;
    let mapped = slice.get_mapped_range().map_err(|e| format!("map range: {e:?}"))?;
    let mut rgba = Vec::with_capacity((unpadded_bpr * height) as usize);
    for row in 0..height as usize {
        let st = row * padded_bpr as usize;
        rgba.extend_from_slice(&mapped[st..st + unpadded_bpr as usize]);
    }
    drop(mapped);
    staging.unmap();

    let (mut lo, mut hi) = (255u8, 0u8);
    for px in rgba.chunks_exact(4) {
        let y = (0.2126 * px[0] as f32 + 0.7152 * px[1] as f32 + 0.0722 * px[2] as f32)
            .round()
            .clamp(0.0, 255.0) as u8;
        lo = lo.min(y);
        hi = hi.max(y);
    }
    let luma_span = hi.saturating_sub(lo);
    if luma_span < 64 {
        return Err(format!("GUI E2E rendered image too flat: luma_span={luma_span}"));
    }
    if let Some(p) = out_png {
        if let Some(parent) = p.parent()
            && !parent.as_os_str().is_empty()
        {
            let _ = std::fs::create_dir_all(parent);
        }
        image::save_buffer(p, &rgba, width, height, image::ColorType::Rgba8)
            .map_err(|e| format!("save GUI E2E PNG failed: {e}"))?;
    }
    actions_verified += 1;

    Ok(GuiE2eResult {
        ok: actions_verified == 8 && luma_span >= 64,
        width,
        height,
        actions_verified,
        luma_span,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interactive_gui_e2e_5dock_ide_and_input_controls_pass() {
        let (device, queue, adapter_name, backend_name) =
            forge_render::create_headless_gpu().expect("headless GPU for GUI E2E");
        let mut core = StudioCore::new_with_fallback(adapter_name, backend_name);
        let mut renderer = ForgeRenderer::new(&device, &queue, 1024, 640);
        renderer.upload_actor(&device, &queue, &core.sim.actor);
        core.actor_dirty_for_gpu = false;

        let td = tempfile::tempdir().expect("tempdir");
        let out_png = td.path().join("gui_e2e_test.png");
        let res = run_interactive_gui_e2e(
            &device,
            &queue,
            &mut core,
            &mut renderer,
            1280,
            768,
            Some(&out_png),
        )
        .expect("interactive GUI E2E must succeed");
        assert!(res.ok);
        assert_eq!(res.actions_verified, 8);
        assert!(res.luma_span >= 64);
        assert!(out_png.is_file());
    }
}
