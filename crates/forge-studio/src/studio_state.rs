use crate::cycles_bridge::{
    PosedSceneSnapshot, build_contact_sheet_4x4, find_blender_executable, query_blender_version,
    render_snapshot_cycles, verify_external_mcp_host_roundtrip,
};
use crate::ui::run_interactive_gui_e2e;
use forge_assets::{
    BuiltinAssetPaths, ExternalMotionClip, ForgeActor, build_procedural_fallback_actor,
    load_actor_by_id_or_path, load_weapon_prop,
};
use forge_core::{
    ActionSource, BODY_CHANNEL_NAMES, CameraState, ClothState, CommandStack, ForgeCommand,
    ForgeDocument, HairPreset, HairState, LightingPreset, MotionClipId, OpticsState, Phase2Metrics,
    Phase3Metrics, Phase4Metrics, Phase5Metrics, ProofReport, ShadingMode, SoftPhysicsPreset,
    SpecimenKind, TextileKind, TransientImpulse, TrustedMcpRegistry, VtuberState,
};
use forge_mcp::{
    CaptureViewportArgs, ExecuteCommandArgs, ExternalMcpCallArgs, ExternalMcpHost, LiveHttpBridge,
    McpBackend, RpcGate, StepSimArgs, dispatch_jsonrpc,
};
use forge_physics::SimulationEngine;
use forge_render::{ForgeRenderer, OrbitCamera, measure_consecutive_frame_flicker};
use serde_json::{Value, json};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::{Component, Path, PathBuf};
use std::time::Instant;

pub const TRUSTED_MCP_REGISTRY_FILE: &str = "trusted_mcp_hosts.json";

/// Strictly sandboxes MCP file I/O paths (`forge_save_session`, `forge_load_session`,
/// `forge_capture_viewport`) to workspace `Captures/`, `Sessions/`, or OS temp directory.
/// H-01: Inspects EVERY prefix of the ORIGINAL (pre-canonicalization) path from the logical allowed
/// root down to the deepest existing component via `symlink_metadata`, rejecting any symlink or NTFS
/// junction BEFORE canonicalizing and verifying containment under the canonical root!
pub fn resolve_sandboxed_path(raw: &str, default_subdir: &str) -> Result<PathBuf, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("empty file path".into());
    }
    let p = Path::new(trimmed);
    for comp in p.components() {
        if matches!(comp, Component::ParentDir) {
            return Err("path traversal ('..') is forbidden in MCP file operations".into());
        }
    }
    let cwd = std::env::current_dir().map_err(|e| e.to_string())?;
    let captures_dir = cwd.join("Captures");
    let sessions_dir = cwd.join("Sessions");

    let norm_cwd = normalize_lexical(&cwd);
    let mut logical_roots: Vec<(PathBuf, Option<PathBuf>)> = Vec::new();
    for lr in [
        normalize_lexical(&captures_dir),
        normalize_lexical(&sessions_dir),
        normalize_lexical(&std::env::temp_dir()),
    ] {
        // M4-01 + M4-06: Inspect roots WITHOUT creating directories as a side-effect!
        match std::fs::symlink_metadata(&lr) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    continue;
                }
                let cr = std::fs::canonicalize(&lr).map_err(|e| {
                    format!("cannot canonicalize sandbox root '{}': {e}", lr.display())
                })?;
                logical_roots.push((lr, Some(cr)));
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                // Only construct deferred canonical root for direct workspace subdirs (Captures/, Sessions/)
                if lr.parent() == Some(norm_cwd.as_path()) {
                    let canon_cwd = std::fs::canonicalize(&cwd)
                        .map_err(|ce| format!("cannot canonicalize workspace cwd: {ce}"))?;
                    let sub = lr.file_name().map(|f| canon_cwd.join(f));
                    logical_roots.push((lr, sub));
                }
            }
            Err(e) => {
                return Err(format!("cannot inspect sandbox root '{}': {e}", lr.display()));
            }
        }
    }
    if logical_roots.is_empty() {
        return Err("unable to resolve canonical non-symlink sandbox roots".into());
    }

    let candidate = if p.is_absolute() {
        p.to_path_buf()
    } else if p.components().count() == 1 {
        cwd.join(default_subdir).join(p)
    } else {
        cwd.join(p)
    };
    let norm = normalize_lexical(&candidate);

    // 1. Match against logical roots FIRST and walk EVERY original prefix down to the target
    //    rejecting ANY symlink/junction BEFORE canonicalize() can silently follow it!
    let matched_logical = logical_roots
        .iter()
        .find(|(lr, _)| norm.starts_with(lr))
        .ok_or_else(|| {
            format!(
                "MCP path '{raw}' is outside allowed workspace directories (Captures/, Sessions/, temp)"
            )
        })?;

    if let Ok(rel) = norm.strip_prefix(&matched_logical.0) {
        let mut probe = matched_logical.0.clone();
        for comp in rel.components() {
            probe.push(comp.as_os_str());
            match std::fs::symlink_metadata(&probe) {
                Ok(meta) => {
                    if meta.file_type().is_symlink() {
                        return Err(format!(
                            "symlink/junction component rejected in original MCP sandbox path '{raw}'"
                        ));
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    // First genuinely non-existent tail component reached
                    break;
                }
                Err(e) => {
                    return Err(format!(
                        "cannot inspect sandbox path component '{}': {e}",
                        probe.display()
                    ));
                }
            }
        }
    }

    // 2. Walk up to the deepest existing ancestor (ONLY stepping up on ErrorKind::NotFound!)
    let mut existing = norm.clone();
    let mut tail: Vec<std::ffi::OsString> = Vec::new();
    loop {
        match std::fs::symlink_metadata(&existing) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    return Err(format!(
                        "symlinks/junctions are forbidden in MCP sandbox path '{raw}'"
                    ));
                }
                break;
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                let Some(name) = existing.file_name() else {
                    return Err(format!("invalid sandbox path '{raw}'"));
                };
                tail.push(name.to_os_string());
                if !existing.pop() {
                    return Err(format!("invalid sandbox path '{raw}'"));
                }
            }
            Err(e) => {
                return Err(format!(
                    "cannot inspect sandbox path '{}': {e}",
                    existing.display()
                ));
            }
        }
    }

    // 3. Canonicalize deepest existing ancestor and verify strict containment inside canonical root
    let canon_existing = std::fs::canonicalize(&existing)
        .map_err(|e| format!("cannot canonicalize sandbox path '{raw}': {e}"))?;
    let mut resolved = canon_existing;
    for part in tail.into_iter().rev() {
        resolved.push(part);
    }
    let Some(canon_root) = matched_logical.1.as_ref() else {
        return Err("missing canonical sandbox root".into());
    };
    if !resolved.starts_with(canon_root) {
        return Err(format!(
            "MCP path '{raw}' resolves outside allowed canonical sandbox root"
        ));
    }
    Ok(resolved)
}

fn normalize_lexical(p: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for c in p.components() {
        match c {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

pub struct StudioCore {
    pub doc: ForgeDocument,
    pub stack: CommandStack,
    pub sim: SimulationEngine,
    pub camera: OrbitCamera,
    pub trusted_mcps: TrustedMcpRegistry,
    pub trusted_mcp_path: PathBuf,
    pub selected_bone: Option<usize>,
    pub bone_filter: String,
    pub status_banner: String,
    pub actor_dirty_for_gpu: bool,
    pub loaded_weapon: Option<ForgeActor>,
    pub weapon_dirty_for_gpu: bool,
    pub recent_actors: Vec<String>,
    pub local_avatars_cache: Vec<(String, PathBuf)>,
}

impl StudioCore {
    pub fn new(gpu_adapter_name: String, gpu_backend_name: String) -> Result<Self, String> {
        let doc = ForgeDocument::default();
        let actor = load_actor_by_id_or_path(&doc.actor_id).map_err(|e| e.to_string())?;
        Ok(Self::from_loaded_actor(
            doc,
            actor,
            format!(
                "Physics Forge Studio (Rust Native wgpu · {gpu_adapter_name} / {gpu_backend_name}) 준비 완료"
            ),
        ))
    }

    /// Graceful GUI constructor (H04): never panics on missing assets; falls back to
    /// procedural mannequin with a clear recovery status banner.
    pub fn new_with_fallback(gpu_adapter_name: String, gpu_backend_name: String) -> Self {
        match Self::new(gpu_adapter_name.clone(), gpu_backend_name.clone()) {
            Ok(core) => core,
            Err(err) => {
                let mut doc = ForgeDocument::default();
                doc.actor_id = "fallback_mannequin".to_string();
                let actor = build_procedural_fallback_actor();
                Self::from_loaded_actor(
                    doc,
                    actor,
                    format!(
                        "기본 캐릭터 로드 실패({err}) — 내장 대체 마네킹으로 시작됨 ('파일 열기'로 캐릭터 로드 가능)"
                    ),
                )
            }
        }
    }

    fn from_loaded_actor(
        mut doc: ForgeDocument,
        actor: forge_assets::ForgeActor,
        status_banner: String,
    ) -> Self {
        let sim = SimulationEngine::new(actor, &doc);
        let mut camera = OrbitCamera::from_state(doc.camera.clone());
        let (bmin, bmax) = sim.compute_world_bounds();
        camera.focus_bounds(bmin, bmax);
        doc.camera = camera.state.clone();
        let trusted_mcp_path = PathBuf::from(TRUSTED_MCP_REGISTRY_FILE);
        let trusted_mcps = TrustedMcpRegistry::load_or_default(&trusted_mcp_path);
        Self {
            doc,
            stack: CommandStack::default(),
            sim,
            camera,
            trusted_mcps,
            trusted_mcp_path,
            selected_bone: None,
            bone_filter: String::new(),
            status_banner,
            actor_dirty_for_gpu: true,
            loaded_weapon: None,
            weapon_dirty_for_gpu: false,
            recent_actors: Vec::new(),
            local_avatars_cache: BuiltinAssetPaths::list_local_avatars(),
        }
    }

    pub fn refresh_local_avatars(&mut self) {
        self.local_avatars_cache = BuiltinAssetPaths::list_local_avatars();
    }

    fn record_recent_actor(&mut self, actor_id: &str) {
        let trimmed = actor_id.trim();
        if trimmed.is_empty()
            || matches!(
                trimmed,
                "alet_default"
                    | "alet"
                    | "endfield_xaihi"
                    | "xaihi"
                    | "endfield_laevat"
                    | "laevat"
                    | "silver_palace_faessy"
                    | "faessy"
                    | "silver_palace_alf"
                    | "alf"
                    | "beacon_vrm"
                    | "beacon"
                    | "fallback_mannequin"
            )
        {
            return;
        }
        self.recent_actors.retain(|s| s != trimmed);
        self.recent_actors.insert(0, trimmed.to_string());
        self.recent_actors.truncate(8);
    }

    /// Strictly transactional command execution (H03 + H-05 + M-01 + M02 + M12):
    /// 1. Validates command on cloned candidate document.
    /// 2. Pre-loads any requested Actor AND active External Motion BEFORE mutating `self.doc` or `self.stack`.
    /// 3. Computes auto-focused camera into `candidate.camera` BEFORE history commit (M-01) so Undo/Redo match!
    /// 4. Commits document, history, physics engine, external motion, and camera atomically on success!
    pub fn execute(&mut self, cmd: ForgeCommand, source: ActionSource) -> Result<(), String> {
        self.execute_with_gate(cmd, source, None)
    }

    /// Linearizable gated command execution (M4-06): checks `RpcGate` atomically right before
    /// committing so an HTTP request that timed out during slow asset loading NEVER mutates state!
    pub fn execute_with_gate(
        &mut self,
        cmd: ForgeCommand,
        source: ActionSource,
        gate: Option<&std::sync::Mutex<RpcGate>>,
    ) -> Result<(), String> {
        let (mut candidate, fx) = CommandStack::preview_command(&self.doc, &cmd)?;

        let preloaded_actor = if fx.actor_reload_requested {
            Some(load_actor_by_id_or_path(&candidate.actor_id).map_err(|e| e.to_string())?)
        } else {
            None
        };

        // H-05: Whenever actor reloads OR motion changed, pre-load active external_motion_path so
        // the newly constructed SimulationEngine NEVER loses the document's external motion!
        let need_motion_load = fx.motion_reload_requested || fx.actor_reload_requested;
        let preloaded_motion = if need_motion_load {
            match candidate.timeline.external_motion_path.as_deref() {
                Some(path) if !path.trim().is_empty() => Some(Some(
                    ExternalMotionClip::load(Path::new(path)).map_err(|e| e.to_string())?,
                )),
                _ => Some(None),
            }
        } else {
            None
        };

        // Phase 3: Transactionally pre-load weapon prop BEFORE committing to CommandStack!
        let preloaded_weapon = if fx.weapon_reload_requested {
            match candidate.timeline.weapon_prop.as_deref() {
                Some(w) if !w.trim().is_empty() => {
                    Some(Some(load_weapon_prop(w).map_err(|e| e.to_string())?))
                }
                _ => Some(None),
            }
        } else {
            None
        };

        // M-01: Build new SimulationEngine & auto-focus camera INTO `candidate.camera` BEFORE committing to CommandStack!
        let mut prepared_sim = if let Some(actor) = preloaded_actor {
            let mut new_sim = SimulationEngine::new(actor, &candidate);
            if let Some(motion_opt) = preloaded_motion.clone() {
                new_sim.set_external_motion(motion_opt);
                new_sim.last_pin_sync_ok = new_sim.apply_effects(
                    &candidate,
                    forge_core::ApplyEffects {
                        pose_discontinuity: true,
                        ..Default::default()
                    },
                );
            }
            if !fx.camera_changed {
                let mut temp_cam = OrbitCamera::from_state(candidate.camera.clone());
                let (bmin, bmax) = new_sim.compute_world_bounds();
                temp_cam.focus_bounds(bmin, bmax);
                candidate.camera = temp_cam.state;
            }
            Some(new_sim)
        } else {
            None
        };

        // M11 + M-04: Validate `cloth_pin` BEFORE committing to CommandStack:
        // - `(Some(pi), Some(vi))`: strictly validate in-range free vertex and PRESERVE untouched!
        // - `(Some(_), None) | (None, Some(_))`: REJECT incomplete half-specified pairs BEFORE commit!
        // - `(None, None)`: resolve against exact post-command pose and backfill both indices!
        if (fx.pin_validation_requested || fx.cloth_interaction_changed)
            && let Some(pin_spec) = candidate.cloth.cloth_pin.clone()
        {
            let target_silk = prepared_sim
                .as_ref()
                .map(|s| &s.silk_cloth)
                .unwrap_or(&self.sim.silk_cloth);
            match (pin_spec.panel_index, pin_spec.vertex_index) {
                (Some(pi), Some(vi)) => {
                    if !target_silk.is_valid_free_vertex(pi, vi) {
                        return Err("invalid or out-of-range cloth pin vertex index".into());
                    }
                    // Valid locked vertex -> preserve exact `(pi, vi)` untouched!
                }
                (Some(_), None) | (None, Some(_)) => {
                    return Err(
                        "incomplete cloth pin index pair: specify both panel_index and vertex_index or omit both"
                            .into(),
                    );
                }
                (None, None) => {
                    let pin_world = glam::Vec3::from(pin_spec.world_pos);
                    let resolved = if let Some(s) = prepared_sim.as_ref() {
                        s.silk_cloth
                            .resolve_pin_vertex_for_pose(&s.pose, pin_world)
                    } else if fx.pose_discontinuity {
                        let check_pose = self
                            .sim
                            .preview_pose_for_doc(&candidate, preloaded_motion.as_ref());
                        self.sim
                            .silk_cloth
                            .resolve_pin_vertex_for_pose(&check_pose, pin_world)
                    } else {
                        self.sim
                            .silk_cloth
                            .resolve_pin_vertex_for_pose(&self.sim.pose, pin_world)
                    };
                    let Some((pi, vi)) = resolved else {
                        return Err(
                            "no free silk cloth vertex within 0.45m of requested pin position"
                                .into(),
                        );
                    };
                    if let Some(pin) = candidate.cloth.cloth_pin.as_mut() {
                        pin.panel_index = Some(pi);
                        pin.vertex_index = Some(vi);
                    }
                }
            }
        }

        // M4-06: Atomically claim `RpcGate::Committed` right before mutating state!
        if let Some(g) = gate {
            let mut guard = g.lock().unwrap_or_else(|e| e.into_inner());
            if *guard == RpcGate::TimedOut {
                return Err("request timed out before state commit".into());
            }
            *guard = RpcGate::Committed;
        }

        // All validations, external I/O, and gate checks succeeded -> commit atomically!
        self.stack
            .commit_candidate(&mut self.doc, candidate, cmd.summary(), source);
        self.camera.state = self.doc.camera.clone();

        if let Some(w_opt) = preloaded_weapon {
            self.loaded_weapon = w_opt;
            self.weapon_dirty_for_gpu = true;
        }
        if let Some(mut s) = prepared_sim.take() {
            let loaded_id = self.doc.actor_id.clone();
            self.record_recent_actor(&loaded_id);
            s.last_pin_sync_ok = s.sync_interactive_state_from_doc(&self.doc);
            for imp in &fx.impulses {
                match *imp {
                    TransientImpulse::Shockwave { strength } => {
                        s.soft_tissue.inject_global_shockwave(strength);
                        s.tet_fem.inject_shockwave(strength);
                    }
                    TransientImpulse::HairWind { impulse } => {
                        let v = glam::Vec3::from(impulse);
                        s.hair_sim.push_wind_impulse(v);
                        s.vrm_spring.push_wind_impulse(v);
                        s.silk_cloth.push_wind_impulse(v);
                    }
                }
            }
            self.install_prepared_sim(s);
        } else {
            if let Some(motion_opt) = preloaded_motion {
                self.sim.set_external_motion(motion_opt);
            }
            if !self.sim.apply_effects(&self.doc, fx) {
                self.status_banner = "경고: 일부 천 핀 좌표를 복원하지 못했습니다.".into();
            }
        }
        Ok(())
    }

    pub fn undo(&mut self) -> Result<bool, String> {
        self.undo_with_gate(None)
    }

    /// Transactional Undo (H03 + H-05 + M4-06): builds new SimulationEngine & attaches external motion BEFORE popping undo stack!
    pub fn undo_with_gate(
        &mut self,
        gate: Option<&std::sync::Mutex<RpcGate>>,
    ) -> Result<bool, String> {
        let Some(target_doc) = self.stack.peek_undo_doc().cloned() else {
            return Ok(false);
        };
        let actor_changed = target_doc.actor_id != self.doc.actor_id;
        let motion_changed =
            target_doc.timeline.external_motion_path != self.doc.timeline.external_motion_path;
        let weapon_changed = target_doc.timeline.weapon_prop != self.doc.timeline.weapon_prop;

        let preloaded_actor = if actor_changed {
            Some(load_actor_by_id_or_path(&target_doc.actor_id).map_err(|e| e.to_string())?)
        } else {
            None
        };
        let preloaded_weapon = if weapon_changed {
            match target_doc.timeline.weapon_prop.as_deref() {
                Some(w) if !w.trim().is_empty() => {
                    Some(Some(load_weapon_prop(w).map_err(|e| e.to_string())?))
                }
                _ => Some(None),
            }
        } else {
            None
        };
        // H-05: Always reload external motion if actor changed OR motion path changed!
        let preloaded_motion = if motion_changed || actor_changed {
            match target_doc.timeline.external_motion_path.as_deref() {
                Some(path) if !path.trim().is_empty() => Some(Some(
                    ExternalMotionClip::load(Path::new(path)).map_err(|e| e.to_string())?,
                )),
                _ => Some(None),
            }
        } else {
            None
        };

        // Build new SimulationEngine & bind external motion BEFORE committing stack pop!
        let prepared_sim = if let Some(actor) = preloaded_actor {
            let mut new_sim = SimulationEngine::new(actor, &target_doc);
            if let Some(motion_opt) = preloaded_motion.clone() {
                new_sim.set_external_motion(motion_opt);
                new_sim.last_pin_sync_ok = new_sim.apply_effects(
                    &target_doc,
                    forge_core::ApplyEffects {
                        pose_discontinuity: true,
                        ..Default::default()
                    },
                );
            }
            Some(new_sim)
        } else {
            None
        };

        if let Some(g) = gate {
            let mut guard = g.lock().unwrap_or_else(|e| e.into_inner());
            if *guard == RpcGate::TimedOut {
                return Err("request timed out before undo commit".into());
            }
            *guard = RpcGate::Committed;
        }

        let Some(fx) = self.stack.undo(&mut self.doc) else {
            return Ok(false);
        };
        self.camera.state = self.doc.camera.clone();
        if let Some(w_opt) = preloaded_weapon {
            self.loaded_weapon = w_opt;
            self.weapon_dirty_for_gpu = true;
        }
        if let Some(new_sim) = prepared_sim {
            self.install_prepared_sim(new_sim);
        } else {
            if let Some(motion_opt) = preloaded_motion {
                self.sim.set_external_motion(motion_opt);
            }
            if !self.sim.apply_effects(&self.doc, fx) {
                self.status_banner = "경고: 실행 취소 중 천 핀 복원에 실패했습니다.".into();
            }
        }
        Ok(true)
    }

    pub fn redo(&mut self) -> Result<bool, String> {
        self.redo_with_gate(None)
    }

    /// Transactional Redo (H03 + H-05 + M4-06): builds new SimulationEngine & attaches external motion BEFORE popping redo stack!
    pub fn redo_with_gate(
        &mut self,
        gate: Option<&std::sync::Mutex<RpcGate>>,
    ) -> Result<bool, String> {
        let Some(target_doc) = self.stack.peek_redo_doc().cloned() else {
            return Ok(false);
        };
        let actor_changed = target_doc.actor_id != self.doc.actor_id;
        let motion_changed =
            target_doc.timeline.external_motion_path != self.doc.timeline.external_motion_path;
        let weapon_changed = target_doc.timeline.weapon_prop != self.doc.timeline.weapon_prop;

        let preloaded_actor = if actor_changed {
            Some(load_actor_by_id_or_path(&target_doc.actor_id).map_err(|e| e.to_string())?)
        } else {
            None
        };
        let preloaded_weapon = if weapon_changed {
            match target_doc.timeline.weapon_prop.as_deref() {
                Some(w) if !w.trim().is_empty() => {
                    Some(Some(load_weapon_prop(w).map_err(|e| e.to_string())?))
                }
                _ => Some(None),
            }
        } else {
            None
        };
        // H-05: Always reload external motion if actor changed OR motion path changed!
        let preloaded_motion = if motion_changed || actor_changed {
            match target_doc.timeline.external_motion_path.as_deref() {
                Some(path) if !path.trim().is_empty() => Some(Some(
                    ExternalMotionClip::load(Path::new(path)).map_err(|e| e.to_string())?,
                )),
                _ => Some(None),
            }
        } else {
            None
        };

        // Build new SimulationEngine & bind external motion BEFORE committing stack pop!
        let prepared_sim = if let Some(actor) = preloaded_actor {
            let mut new_sim = SimulationEngine::new(actor, &target_doc);
            if let Some(motion_opt) = preloaded_motion.clone() {
                new_sim.set_external_motion(motion_opt);
                new_sim.last_pin_sync_ok = new_sim.apply_effects(
                    &target_doc,
                    forge_core::ApplyEffects {
                        pose_discontinuity: true,
                        ..Default::default()
                    },
                );
            }
            Some(new_sim)
        } else {
            None
        };

        if let Some(g) = gate {
            let mut guard = g.lock().unwrap_or_else(|e| e.into_inner());
            if *guard == RpcGate::TimedOut {
                return Err("request timed out before redo commit".into());
            }
            *guard = RpcGate::Committed;
        }

        let Some(fx) = self.stack.redo(&mut self.doc) else {
            return Ok(false);
        };
        self.camera.state = self.doc.camera.clone();
        if let Some(w_opt) = preloaded_weapon {
            self.loaded_weapon = w_opt;
            self.weapon_dirty_for_gpu = true;
        }
        if let Some(new_sim) = prepared_sim {
            self.install_prepared_sim(new_sim);
        } else {
            if let Some(motion_opt) = preloaded_motion {
                self.sim.set_external_motion(motion_opt);
            }
            if !self.sim.apply_effects(&self.doc, fx) {
                self.status_banner = "경고: 다시 실행 중 천 핀 복원에 실패했습니다.".into();
            }
        }
        Ok(true)
    }

    fn install_prepared_sim(&mut self, sim: SimulationEngine) {
        let pin_ok = sim.last_pin_sync_ok;
        self.sim = sim;
        self.selected_bone = None;
        self.actor_dirty_for_gpu = true;
        self.status_banner = format!(
            "캐릭터 로드 완료: {} ({}본, {}정점){}",
            self.sim.actor.name,
            self.sim.actor.skeleton.unique_skinned_count(),
            self.sim.actor.total_vertex_count(),
            if pin_ok {
                ""
            } else {
                " | 경고: 천 핀 복원 실패"
            }
        );
    }

    pub fn detected_body_channel_count(&self) -> usize {
        BODY_CHANNEL_NAMES
            .iter()
            .filter(|ch| {
                let min_n = format!("Cust_{ch}_Min");
                let max_n = format!("Cust_{ch}_Max");
                self.sim.actor.submeshes.iter().any(|sm| {
                    let has_min = sm.morph_targets.iter().any(|m| m.name == min_n);
                    let has_max = sm.morph_targets.iter().any(|m| m.name == max_n);
                    has_min && has_max
                })
            })
            .count()
    }

    pub fn step_frame(&mut self, dt: f32) {
        self.doc.camera = self.camera.state.clone();
        self.sim.step(&mut self.doc, dt);
    }
}

/// Live or headless MCP Backend wired straight to `StudioCore` + `ForgeRenderer` + `wgpu`!
pub struct StudioMcpAdapter<'a> {
    pub core: &'a mut StudioCore,
    pub renderer: &'a mut ForgeRenderer,
    pub device: &'a wgpu::Device,
    pub queue: &'a wgpu::Queue,
    pub gate: Option<&'a std::sync::Mutex<RpcGate>>,
}

impl<'a> McpBackend for StudioMcpAdapter<'a> {
    fn inspect_scene(&mut self) -> Result<Value, String> {
        Ok(json!({
            "document": self.core.doc,
            "actor": {
                "name": self.core.sim.actor.name,
                "unique_skinned_bones": self.core.sim.actor.skeleton.unique_skinned_count(),
                "total_vertices": self.core.sim.actor.total_vertex_count(),
                "total_triangles": self.core.sim.actor.total_triangle_count(),
                "detected_body_channels": self.core.detected_body_channel_count(),
                "calibrated_barefoot": self.core.sim.motion_ik.calibrated,
            },
            "soft_tissue_telemetry": self.core.sim.soft_tissue.telemetry,
            "phase2": {
                "hair_chains": self.core.sim.hair_sim.chain_count(),
                "hair_joints": self.core.sim.hair_sim.joint_count(),
                "hair_max_sway_deg": self.core.sim.hair_sim.max_sway_deg,
                "vrm_spring_groups": self.core.sim.vrm_spring.group_count(),
                "vrm_spring_joints": self.core.sim.vrm_spring.joint_count(),
                "vrm_spring_max_disp_mm": self.core.sim.vrm_spring.max_disp_mm,
                "silk_vertices": self.core.sim.silk_cloth.total_vertex_count(),
                "silk_max_stretch_pct": self.core.sim.silk_cloth.max_stretch_pct,
                "silk_max_penetration_mm": self.core.sim.silk_cloth.max_penetration_mm,
                "nylon_damage_events": self.core.sim.nylon_snag.damage_events,
                "nylon_aperture_pixels": self.core.sim.nylon_snag.aperture_pixels,
                "nylon_run_pixels": self.core.sim.nylon_snag.run_pixels,
                "skin_dent_depth_mm": self.core.sim.nylon_snag.skin_dent.current_depth_m * 1000.0,
                "phase2_nan_count": self.core.sim.phase2_nan_count(),
            },
            "biomech": {
                "com_world": self.core.sim.motion_ik.biomech.com_world.to_array(),
                "com_in_support": self.core.sim.motion_ik.biomech.com_in_support,
                "is_airborne": self.core.sim.motion_ik.biomech.is_airborne,
                "left_grounded": self.core.sim.motion_ik.biomech.left_grounded,
                "right_grounded": self.core.sim.motion_ik.biomech.right_grounded,
            },
            "undo_len": self.core.stack.undo_len(),
            "redo_len": self.core.stack.redo_len(),
        }))
    }

    fn execute_command(&mut self, args: ExecuteCommandArgs) -> Result<Value, String> {
        self.core.execute_with_gate(
            args.command,
            ActionSource::AiMcp { client: args.client },
            self.gate,
        )?;
        if self.core.actor_dirty_for_gpu {
            self.renderer
                .upload_actor(self.device, self.queue, &self.core.sim.actor);
            self.core.actor_dirty_for_gpu = false;
        }
        Ok(json!({
            "ok": true,
            "undo_len": self.core.stack.undo_len(),
            "frame": self.core.doc.timeline.frame,
        }))
    }

    fn undo(&mut self) -> Result<Value, String> {
        let ok = self.core.undo_with_gate(self.gate)?;
        if self.core.actor_dirty_for_gpu {
            self.renderer
                .upload_actor(self.device, self.queue, &self.core.sim.actor);
            self.core.actor_dirty_for_gpu = false;
        }
        Ok(json!({ "undone": ok, "undo_len": self.core.stack.undo_len() }))
    }

    fn redo(&mut self) -> Result<Value, String> {
        let ok = self.core.redo_with_gate(self.gate)?;
        if self.core.actor_dirty_for_gpu {
            self.renderer
                .upload_actor(self.device, self.queue, &self.core.sim.actor);
            self.core.actor_dirty_for_gpu = false;
        }
        Ok(json!({ "redone": ok, "redo_len": self.core.stack.redo_len() }))
    }

    fn step_simulation(&mut self, args: StepSimArgs) -> Result<Value, String> {
        // M4-06: Claim RpcGate BEFORE mutating simulation state!
        if let Some(g) = self.gate {
            let mut guard = g.lock().unwrap_or_else(|e| e.into_inner());
            if *guard == RpcGate::TimedOut {
                return Err("request timed out before step_simulation".into());
            }
            *guard = RpcGate::Committed;
        }
        let frames = args.frames.clamp(1, 600);
        let dt = args.dt.clamp(1.0 / 240.0, forge_core::ForgeRanges::MAX_STEP_DT);
        for _ in 0..frames {
            self.core.step_frame(dt);
        }
        Ok(json!({
            "stepped_frames": frames,
            "current_frame": self.core.doc.timeline.frame,
            "live_disp_mm": self.core.sim.soft_tissue.telemetry.live_disp_mm,
            "peak_disp_mm": self.core.sim.soft_tissue.telemetry.peak_disp_mm,
            "nan_count": self.core.sim.soft_tissue.telemetry.nan_count,
        }))
    }

    fn capture_viewport(&mut self, args: CaptureViewportArgs) -> Result<Value, String> {
        let safe_path = resolve_sandboxed_path(&args.output_path, "Captures")?;
        // M4-06: Claim RpcGate BEFORE mutating renderer / writing capture PNG!
        if let Some(g) = self.gate {
            let mut guard = g.lock().unwrap_or_else(|e| e.into_inner());
            if *guard == RpcGate::TimedOut {
                return Err("request timed out before capture_viewport".into());
            }
            *guard = RpcGate::Committed;
        }
        // Ensure parent directory exists ONLY after RpcGate has been atomically claimed!
        if let Some(parent) = safe_path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let w = args.width.clamp(320, 3840);
        let h = args.height.clamp(240, 2160);
        self.renderer.resize_if_needed(self.device, w, h);
        if self.core.actor_dirty_for_gpu {
            self.renderer
                .upload_actor(self.device, self.queue, &self.core.sim.actor);
            self.core.actor_dirty_for_gpu = false;
        }
        if self.core.weapon_dirty_for_gpu {
            self.renderer.upload_weapon_prop(
                self.device,
                self.queue,
                self.core.loaded_weapon.clone(),
            );
            self.core.weapon_dirty_for_gpu = false;
        }
        self.renderer.render_frame(
            self.device,
            self.queue,
            &self.core.camera,
            &self.core.doc,
            &self.core.sim,
        );
        let legend_mode = if self.core.doc.optics.enabled {
            ShadingMode::StandardPbr
        } else {
            self.core.doc.viewport.shading_mode
        };
        self.renderer
            .save_resolve_to_png_with_legend(self.device, self.queue, &safe_path, legend_mode)
            .map_err(|e| e.to_string())?;
        Ok(json!({ "saved": safe_path.to_string_lossy(), "width": w, "height": h }))
    }

    fn save_session(&mut self, path: &str) -> Result<Value, String> {
        let safe_path = resolve_sandboxed_path(path, "Sessions")?;
        // M4-06: Claim RpcGate BEFORE writing session file to disk!
        if let Some(g) = self.gate {
            let mut guard = g.lock().unwrap_or_else(|e| e.into_inner());
            if *guard == RpcGate::TimedOut {
                return Err("request timed out before save_session".into());
            }
            *guard = RpcGate::Committed;
        }
        self.core.doc.camera = self.core.camera.state.clone();
        self.core.doc.normalize_for_save();
        self.core
            .doc
            .save_atomic(&safe_path)
            .map_err(|e| e.to_string())?;
        Ok(json!({ "saved": safe_path.to_string_lossy() }))
    }

    fn load_session(&mut self, path: &str) -> Result<Value, String> {
        let safe_path = resolve_sandboxed_path(path, "Sessions")?;
        let loaded = ForgeDocument::load_strict(&safe_path).map_err(|e| e.to_string())?;
        self.core.execute_with_gate(
            ForgeCommand::ReplaceDocument {
                document: Box::new(loaded),
            },
            ActionSource::AiMcp {
                client: "mcp-session".into(),
            },
            self.gate,
        )?;
        if self.core.actor_dirty_for_gpu {
            self.renderer
                .upload_actor(self.device, self.queue, &self.core.sim.actor);
            self.core.actor_dirty_for_gpu = false;
        }
        Ok(json!({ "loaded": safe_path.to_string_lossy() }))
    }

    fn list_external_mcps(&mut self) -> Result<Value, String> {
        // C01 + M4-15: Read ONLY from TrustedMcpRegistry and redact sensitive command/args/endpoint_url!
        let sanitized: Vec<Value> = self
            .core
            .trusted_mcps
            .servers
            .iter()
            .map(|s| {
                json!({
                    "name": s.name,
                    "transport": s.transport,
                    "enabled": s.enabled,
                })
            })
            .collect();
        Ok(Value::Array(sanitized))
    }

    fn call_external_mcp(&mut self, args: ExternalMcpCallArgs) -> Result<Value, String> {
        // C01: ONLY invoke explicitly user-enabled servers from TrustedMcpRegistry!
        let cfg = self
            .core
            .trusted_mcps
            .servers
            .iter()
            .find(|s| s.name == args.server_name)
            .ok_or_else(|| {
                format!(
                    "unknown external MCP '{}' in trusted_mcp_hosts.json",
                    args.server_name
                )
            })?
            .clone();
        ExternalMcpHost::call_tool(&cfg, &args.tool_name, args.arguments)
    }
}

/// Deterministic Phase 1 Headless GPU Proof Suite (`--proof [dir]`):
/// - Renders 8 high-res (1600x960) 4x MSAA PNGs on RTX 4080 covering all 6 shading modes & physics checks
/// - Measures full frame vertex-upload + GPU draw + submit FPS separately from physics & PNG disk encoding (L-02)
/// - Runs full 270-frame Squat (Heel + Metatarsal + Toe + Slip + Pen) & C¹ Jump boundary verification
/// - Verifies true atomic `.forge.json` round-trip in unique RAII tempdir (NEVER touches user's last_session!)
/// - Verifies REAL loopback HTTP MCP transport (Bearer auth, Origin rejection, JSON-RPC execute & undo!)
pub fn run_headless_proof_suite(output_dir: &Path) -> Result<ProofReport, String> {
    std::fs::create_dir_all(output_dir).map_err(|e| e.to_string())?;
    let (device, queue, adapter_name, backend_name) =
        forge_render::create_headless_gpu().map_err(|e| e.to_string())?;

    let width = 1600u32;
    let height = 960u32;
    let mut core = StudioCore::new(adapter_name.clone(), backend_name.clone())?;
    let mut renderer = ForgeRenderer::new(&device, &queue, width, height);
    renderer.upload_actor(&device, &queue, &core.sim.actor);
    core.actor_dirty_for_gpu = false;

    let mut gpu_render_secs = 0.0f64;
    let mut rendered_frames = 0u32;
    let mut captured_files = Vec::new();

    // Helper closure measuring full frame upload + GPU render_frame + submit wait (excluding physics & PNG disk I/O — L-02!)
    let mut capture_shot = |core: &mut StudioCore,
                            renderer: &mut ForgeRenderer,
                            fname: &str|
     -> Result<(), String> {
        let t0 = Instant::now();
        renderer.render_frame(&device, &queue, &core.camera, &core.doc, &core.sim);
        let _ = device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        gpu_render_secs += t0.elapsed().as_secs_f64();
        rendered_frames += 1;

        let full = output_dir.join(fname);
        let legend_mode = if core.doc.optics.enabled {
            ShadingMode::StandardPbr
        } else {
            core.doc.viewport.shading_mode
        };
        renderer
            .save_resolve_to_png_with_legend(&device, &queue, &full, legend_mode)
            .map_err(|e| e.to_string())?;
        captured_files.push(fname.to_string());
        Ok(())
    };

    // Shot 1: Standard PBR Full-Body Hero (JumpLand mid-action + Studio 3-Point)
    core.execute(
        ForgeCommand::Batch {
            label: "Proof 01 PBR".into(),
            commands: vec![
                ForgeCommand::SetShadingMode { mode: ShadingMode::StandardPbr },
                ForgeCommand::SetLightingPreset { preset: LightingPreset::Studio3Point },
                ForgeCommand::SetClip { clip: MotionClipId::JumpLand },
                ForgeCommand::SetSoftTissuePreset { preset: SoftPhysicsPreset::Extreme },
                ForgeCommand::SetPaused { paused: false },
                ForgeCommand::SetCamera {
                    camera: CameraState {
                        target: [0.0, 0.96, 0.0],
                        yaw_deg: 16.0,
                        pitch_deg: 6.0,
                        radius: 2.95,
                        fov_y_deg: 36.0,
                    },
                },
            ],
        },
        ActionSource::System,
    )?;
    for _ in 0..38 {
        core.step_frame(1.0 / 60.0);
    }
    capture_shot(&mut core, &mut renderer, "proof_01_layout_pbr.png")?;

    // Shot 2: Calibrated Linear-Scale Displacement Heatmap (Front Bust/Torso right after shockwave!)
    core.execute(
        ForgeCommand::Batch {
            label: "Proof 02 Displacement Bust".into(),
            commands: vec![
                ForgeCommand::SetShadingMode { mode: ShadingMode::FemHeatmap },
                ForgeCommand::SetClip { clip: MotionClipId::JumpLand },
                ForgeCommand::TriggerShockwave { strength: 1.45 },
                ForgeCommand::SetCamera {
                    camera: CameraState {
                        target: [0.0, 1.18, 0.0],
                        yaw_deg: 12.0,
                        pitch_deg: 4.0,
                        radius: 1.48,
                        fov_y_deg: 34.0,
                    },
                },
            ],
        },
        ActionSource::System,
    )?;
    for _ in 0..8 {
        core.step_frame(1.0 / 60.0);
    }
    capture_shot(&mut core, &mut renderer, "proof_02_fem_heatmap_bust.png")?;

    // Shot 3: Endfield Cel-NPR + Inverted-Hull Outline (Full Body, Zero Head/Foot Clipping!)
    core.execute(
        ForgeCommand::Batch {
            label: "Proof 03 Endfield".into(),
            commands: vec![
                ForgeCommand::SetShadingMode { mode: ShadingMode::EndfieldNpr },
                ForgeCommand::SetLightingPreset { preset: LightingPreset::Studio3Point },
                ForgeCommand::SetClip { clip: MotionClipId::Jogging },
                ForgeCommand::SetCamera {
                    camera: CameraState {
                        target: [0.0, 0.84, 0.0],
                        yaw_deg: -20.0,
                        pitch_deg: 6.0,
                        radius: 2.88,
                        fov_y_deg: 36.0,
                    },
                },
            ],
        },
        ActionSource::System,
    )?;
    for _ in 0..18 {
        core.step_frame(1.0 / 60.0);
    }
    capture_shot(&mut core, &mut renderer, "proof_03_endfield_npr.png")?;

    // Shot 4: Silver Palace Hybrid PBR-NPR Face Close-up (Porcelain SSS + Kajiya-Kay Hair + Emerald Eyes + Catchlight)
    core.execute(
        ForgeCommand::Batch {
            label: "Proof 04 Silver Palace Face".into(),
            commands: vec![
                ForgeCommand::SetShadingMode { mode: ShadingMode::SilverPalace },
                ForgeCommand::SetClip { clip: MotionClipId::IdleBreath },
                ForgeCommand::SetFrame { frame: 0 },
                ForgeCommand::SetPaused { paused: true },
                ForgeCommand::SetCamera {
                    camera: CameraState {
                        target: [0.0, 1.41, 0.02],
                        yaw_deg: 10.0,
                        pitch_deg: 3.0,
                        radius: 0.56,
                        fov_y_deg: 32.0,
                    },
                },
            ],
        },
        ActionSource::System,
    )?;
    core.step_frame(1.0 / 60.0);
    capture_shot(&mut core, &mut renderer, "proof_04_silver_palace_face.png")?;

    // Shot 5: Solid Studio Clay + 14-Channel Glamour Curvy Body Preset
    core.execute(
        ForgeCommand::Batch {
            label: "Proof 05 Clay Body".into(),
            commands: vec![
                ForgeCommand::SetShadingMode { mode: ShadingMode::SolidClay },
                ForgeCommand::SetBodyPreset { preset_index: 2 },
                ForgeCommand::SetClip { clip: MotionClipId::IdleBreath },
                ForgeCommand::SetFrame { frame: 0 },
                ForgeCommand::SetCamera {
                    camera: CameraState {
                        target: [0.0, 0.84, 0.0],
                        yaw_deg: 28.0,
                        pitch_deg: 6.0,
                        radius: 2.85,
                        fov_y_deg: 36.0,
                    },
                },
            ],
        },
        ActionSource::System,
    )?;
    core.step_frame(1.0 / 60.0);
    capture_shot(&mut core, &mut renderer, "proof_05_body_solid_clay.png")?;

    // Reset body preset to 0% for wireframe & squat verification
    core.execute(
        ForgeCommand::SetBodyPreset { preset_index: 0 },
        ActionSource::System,
    )?;

    // Shot 6: Density-Adaptive Barycentric Wireframe + 455 Bones + 20 Soft Nodes + Cascadeur CoM/Fulcrum
    core.execute(
        ForgeCommand::Batch {
            label: "Proof 06 Wireframe Bones CoM".into(),
            commands: vec![
                ForgeCommand::SetShadingMode { mode: ShadingMode::Wireframe },
                ForgeCommand::SetOverlayFlags {
                    show_grid: Some(true),
                    show_bones: Some(true),
                    show_soft_nodes: Some(true),
                    show_com_fulcrum: Some(true),
                    show_trajectories: None,
                    show_wireframe_overlay: None,
                },
                ForgeCommand::SetClip { clip: MotionClipId::IdleBreath },
                ForgeCommand::SetCamera {
                    camera: CameraState {
                        target: [0.0, 0.84, 0.0],
                        yaw_deg: 24.0,
                        pitch_deg: 10.0,
                        radius: 2.75,
                        fov_y_deg: 36.0,
                    },
                },
            ],
        },
        ActionSource::System,
    )?;
    core.step_frame(1.0 / 60.0);
    capture_shot(&mut core, &mut renderer, "proof_06_wireframe_bones_com.png")?;

    // Shot 7: Rear 3/4 Calibrated Displacement Heatmap (Glute + Thigh Wave Propagation AFTER shockwave!)
    core.execute(
        ForgeCommand::Batch {
            label: "Proof 07 Rear Glute Displacement".into(),
            commands: vec![
                ForgeCommand::SetShadingMode { mode: ShadingMode::FemHeatmap },
                ForgeCommand::SetOverlayFlags {
                    show_grid: Some(true),
                    show_bones: Some(false),
                    show_soft_nodes: Some(false),
                    show_com_fulcrum: Some(false),
                    show_trajectories: None,
                    show_wireframe_overlay: None,
                },
                ForgeCommand::SetClip { clip: MotionClipId::HipWhip },
                ForgeCommand::SetPaused { paused: false },
                ForgeCommand::TriggerShockwave { strength: 1.35 },
                ForgeCommand::SetCamera {
                    camera: CameraState {
                        target: [0.0, 0.78, 0.0],
                        yaw_deg: 160.0,
                        pitch_deg: 6.0,
                        radius: 1.38,
                        fov_y_deg: 35.0,
                    },
                },
            ],
        },
        ActionSource::System,
    )?;
    for _ in 0..8 {
        core.step_frame(1.0 / 60.0);
    }
    capture_shot(&mut core, &mut renderer, "proof_07_rear_glute_fem.png")?;

    // Shot 8: Side-Profile Deep Squat at Frame 45 (Deepest Squat!) proving Flat-Sole Barefoot Contact
    core.execute(
        ForgeCommand::Batch {
            label: "Proof 08 Side Squat Flatfoot".into(),
            commands: vec![
                ForgeCommand::SetShadingMode { mode: ShadingMode::StandardPbr },
                ForgeCommand::SetClip { clip: MotionClipId::DeepSquat },
                ForgeCommand::SetFrame { frame: 45 },
                ForgeCommand::SetPaused { paused: true },
                ForgeCommand::SetOverlayFlags {
                    show_grid: Some(true),
                    show_bones: Some(false),
                    show_soft_nodes: Some(false),
                    show_com_fulcrum: Some(true),
                    show_trajectories: None,
                    show_wireframe_overlay: None,
                },
                ForgeCommand::SetCamera {
                    camera: CameraState {
                        target: [0.0, 0.72, 0.0],
                        yaw_deg: 88.0,
                        pitch_deg: 5.0,
                        radius: 2.45,
                        fov_y_deg: 36.0,
                    },
                },
            ],
        },
        ActionSource::System,
    )?;
    core.step_frame(1.0 / 60.0);
    capture_shot(&mut core, &mut renderer, "proof_08_side_squat_flatfoot.png")?;

    let mut phase2 = Phase2Metrics {
        hair_chain_count: core.sim.hair_sim.chain_count(),
        hair_joint_count: core.sim.hair_sim.joint_count(),
        hair_max_sway_deg: core.sim.hair_sim.max_sway_deg,
        ..Default::default()
    };

    // Shot 9 (Phase 2): Cinder VRM 1.0 with 120 Hz VRMC_springBone live secondary physics + wind!
    core.execute(
        ForgeCommand::Batch {
            label: "Proof 09 Cinder VRM1 SpringBone".into(),
            commands: vec![
                ForgeCommand::LoadActor { actor_id: "cinder_vrm".into() },
                ForgeCommand::SetShadingMode { mode: ShadingMode::SilverPalace },
                ForgeCommand::SetLightingPreset { preset: LightingPreset::Studio3Point },
                ForgeCommand::SetOverlayFlags {
                    show_grid: Some(true),
                    show_bones: Some(false),
                    show_soft_nodes: Some(false),
                    show_com_fulcrum: Some(false),
                    show_trajectories: None,
                    show_wireframe_overlay: None,
                },
                ForgeCommand::SetPaused { paused: false },
                ForgeCommand::SetHairState {
                    hair: HairState {
                        enabled: true,
                        preset: HairPreset::Silky,
                        wind_dir: [1.0, 0.1, 0.25],
                        wind_strength: 2.8,
                        gust: 0.75,
                    },
                },
                ForgeCommand::SetCamera {
                    camera: CameraState {
                        target: [0.0, 0.90, 0.0],
                        yaw_deg: 18.0,
                        pitch_deg: 5.0,
                        radius: 3.30,
                        fov_y_deg: 35.0,
                    },
                },
            ],
        },
        ActionSource::System,
    )?;
    if core.actor_dirty_for_gpu {
        renderer.upload_actor(&device, &queue, &core.sim.actor);
        core.actor_dirty_for_gpu = false;
    }
    for _ in 0..45 {
        core.step_frame(1.0 / 60.0);
    }
    phase2.vrm_spring_groups_cinder = core.sim.vrm_spring.group_count();
    phase2.vrm_spring_joints_cinder = core.sim.vrm_spring.joint_count();
    phase2.vrm_spring_max_disp_mm = core.sim.vrm_spring.max_disp_mm;
    phase2.phase2_nan_count = phase2.phase2_nan_count.saturating_add(core.sim.phase2_nan_count());
    capture_shot(&mut core, &mut renderer, "proof_09_cinder_vrm1_spring.png")?;

    // Shot 10 (Phase 2): BEACON VRM 1.0 proving true AlphaMode::Blend translucency + VRM1 SpringBone!
    core.execute(
        ForgeCommand::Batch {
            label: "Proof 10 Beacon VRM1 Translucent".into(),
            commands: vec![
                ForgeCommand::LoadActor { actor_id: "beacon_vrm".into() },
                ForgeCommand::SetShadingMode { mode: ShadingMode::StandardPbr },
                ForgeCommand::SetPaused { paused: false },
                ForgeCommand::SetCamera {
                    camera: CameraState {
                        target: [0.0, 0.88, 0.0],
                        yaw_deg: -16.0,
                        pitch_deg: 5.0,
                        radius: 2.85,
                        fov_y_deg: 35.0,
                    },
                },
            ],
        },
        ActionSource::System,
    )?;
    if core.actor_dirty_for_gpu {
        renderer.upload_actor(&device, &queue, &core.sim.actor);
        core.actor_dirty_for_gpu = false;
    }
    for _ in 0..30 {
        core.step_frame(1.0 / 60.0);
    }
    phase2.beacon_blend_materials = core
        .sim
        .actor
        .materials
        .iter()
        .filter(|m| m.alpha_blend)
        .count();
    phase2.phase2_nan_count = phase2.phase2_nan_count.saturating_add(core.sim.phase2_nan_count());
    capture_shot(&mut core, &mut renderer, "proof_10_beacon_vrm1_translucent.png")?;

    // Shot 11 (Phase 2): Alet draped in 120 Hz XPBD Jacquard Silk + Chantilly Lace + Velvet Garter + 120 Hz Hair Wind!
    core.execute(
        ForgeCommand::Batch {
            label: "Proof 11 Silk Garter XPBD".into(),
            commands: vec![
                ForgeCommand::LoadActor { actor_id: "alet_default".into() },
                ForgeCommand::SetShadingMode { mode: ShadingMode::StandardPbr },
                ForgeCommand::SetLightingPreset { preset: LightingPreset::Studio3Point },
                ForgeCommand::SetClip { clip: MotionClipId::HipWhip },
                ForgeCommand::SetPaused { paused: false },
                ForgeCommand::SetHairState {
                    hair: HairState {
                        enabled: true,
                        preset: HairPreset::Silky,
                        wind_dir: [1.0, 0.0, 0.2],
                        wind_strength: 1.8,
                        gust: 0.55,
                    },
                },
                ForgeCommand::PushHairWind { impulse: [1.8, 0.1, 0.4] },
                ForgeCommand::SetClothState {
                    cloth: ClothState {
                        enabled: true,
                        textile: TextileKind::Jacquard,
                        garter_tension: 1.55,
                        denier: 42.0,
                        nylon_enabled: false,
                        ..ClothState::default()
                    },
                },
                ForgeCommand::SetCamera {
                    camera: CameraState {
                        target: [0.0, 0.85, 0.0],
                        yaw_deg: 22.0,
                        pitch_deg: 6.0,
                        radius: 2.95,
                        fov_y_deg: 35.0,
                    },
                },
            ],
        },
        ActionSource::System,
    )?;
    if core.actor_dirty_for_gpu {
        renderer.upload_actor(&device, &queue, &core.sim.actor);
        core.actor_dirty_for_gpu = false;
    }
    for _ in 0..42 {
        core.step_frame(1.0 / 60.0);
    }
    phase2.hair_chain_count = core.sim.hair_sim.chain_count();
    phase2.hair_joint_count = core.sim.hair_sim.joint_count();
    phase2.hair_max_sway_deg = phase2.hair_max_sway_deg.max(core.sim.hair_sim.max_sway_deg);
    phase2.silk_vertex_count = core.sim.silk_cloth.total_vertex_count();
    phase2.silk_max_stretch_pct = core.sim.silk_cloth.max_stretch_pct;
    phase2.silk_max_penetration_mm = core.sim.silk_cloth.max_penetration_mm;
    phase2.phase2_nan_count = phase2.phase2_nan_count.saturating_add(core.sim.phase2_nan_count());
    capture_shot(&mut core, &mut renderer, "proof_11_silk_garter_xpbd.png")?;

    // Shot 12 (Phase 2): Close-up 42D Beer-Lambert Nylon Stocking + Live PBD Snag/Ladder Run + 180 Hz Mexican-Hat Skin Dent!
    core.execute(
        ForgeCommand::Batch {
            label: "Proof 12 Nylon Snag Dent".into(),
            commands: vec![
                ForgeCommand::SetShadingMode { mode: ShadingMode::StandardPbr },
                ForgeCommand::SetLightingPreset { preset: LightingPreset::Studio3Point },
                ForgeCommand::SetClip { clip: MotionClipId::IdleBreath },
                ForgeCommand::SetFrame { frame: 0 },
                ForgeCommand::SetPaused { paused: false },
                ForgeCommand::SetClothState {
                    cloth: ClothState {
                        enabled: false,
                        textile: TextileKind::Jacquard,
                        garter_tension: 1.0,
                        denier: 42.0,
                        nylon_enabled: true,
                        ..ClothState::default()
                    },
                },
                ForgeCommand::TriggerNylonSnag {
                    uv: [0.25, 0.30],
                    severity: 0.88,
                },
                ForgeCommand::SetCamera {
                    camera: CameraState {
                        target: [0.02, 0.62, 0.04],
                        yaw_deg: 32.0,
                        pitch_deg: 7.0,
                        radius: 0.90,
                        fov_y_deg: 33.0,
                    },
                },
            ],
        },
        ActionSource::System,
    )?;
    let thigh_pt = core.sim.nylon_snag.outer_thigh_dent_point();
    core.execute(
        ForgeCommand::ApplySkinDent {
            world_pos: thigh_pt.to_array(),
            depth_mm: 14.0,
            radius_mm: 34.0,
        },
        ActionSource::System,
    )?;
    for _ in 0..36 {
        core.step_frame(1.0 / 60.0);
    }
    phase2.nylon_vertex_count = core.sim.nylon_snag.total_vertex_count();
    phase2.nylon_damage_events = core.sim.nylon_snag.damage_events;
    phase2.nylon_aperture_pixels = core.sim.nylon_snag.aperture_pixels;
    phase2.nylon_run_pixels = core.sim.nylon_snag.run_pixels;
    // High 3: Report ACTUAL measured deformed skin-surface inward displacement (mm)!
    phase2.skin_dent_depth_mm = core.sim.nylon_snag.measured_skin_dent_depth_mm;
    phase2.phase2_nan_count = phase2.phase2_nan_count.saturating_add(core.sim.phase2_nan_count());
    capture_shot(&mut core, &mut renderer, "proof_12_nylon_snag_dent.png")?;

    // Clear Phase 2 cloth/dent toggles before clean final biomech & session checks
    core.execute(
        ForgeCommand::Batch {
            label: "Reset Phase 2 Proof Toggles".into(),
            commands: vec![
                ForgeCommand::ClearSkinDent,
                ForgeCommand::SetClothState {
                    cloth: ClothState::default(),
                },
            ],
        },
        ActionSource::System,
    )?;

    // =========================================================================
    // PHASE 3 PROOF SHOTS (13–16): VTuber Expressions + False Ledger Retarget &
    // Textured Weapon Prop + 2 m – 2 µm Lifted-Origin Optics + Real f32 vs Lifted A/B!
    // =========================================================================
    // M-11: Actually load & validate all 18 local clips and all 7 local weapon props!
    let mut loaded_clip_count = 0usize;
    for cp in BuiltinAssetPaths::list_builtin_clips() {
        if ExternalMotionClip::load(&cp).is_ok() {
            loaded_clip_count += 1;
        }
    }
    let mut loaded_weapon_count = 0usize;
    for wn in BuiltinAssetPaths::list_builtin_weapons() {
        if load_weapon_prop(&wn).is_ok() {
            loaded_weapon_count += 1;
        }
    }
    let mut phase3 = Phase3Metrics {
        retarget_clip_count: loaded_clip_count,
        retarget_weapon_count: loaded_weapon_count,
        vtuber_expression_count: forge_physics::VTUBER_EXPRESSION_NAMES.len(),
        ..Default::default()
    };

    // Shot 13 (Phase 3): Cinder VRM 1.0 Close-Up VTuber Expression (`happy` + vowel `aa` + gaze)!
    core.execute(
        ForgeCommand::Batch {
            label: "Proof 13 VTuber Cinder Expression".into(),
            commands: vec![
                ForgeCommand::LoadActor { actor_id: "cinder_vrm".into() },
                ForgeCommand::SetShadingMode { mode: ShadingMode::SilverPalace },
                ForgeCommand::SetLightingPreset { preset: LightingPreset::Studio3Point },
                ForgeCommand::SetPaused { paused: true },
                ForgeCommand::SetVtuberState {
                    vtuber: VtuberState {
                        expression: "happy".to_string(),
                        expr_strength: 1.0,
                        vowel_auto: false,
                        vowel_index: Some(0), // aa
                        lip_volume: 1.0,
                        auto_blink: false,
                        gaze_xy: [0.35, 0.10],
                    },
                },
                ForgeCommand::SetCamera {
                    camera: CameraState {
                        target: [0.0, 1.56, 0.04],
                        yaw_deg: 10.0,
                        pitch_deg: 2.0,
                        radius: 0.88,
                        fov_y_deg: 32.0,
                    },
                },
            ],
        },
        ActionSource::System,
    )?;
    if core.actor_dirty_for_gpu {
        renderer.upload_actor(&device, &queue, &core.sim.actor);
        core.actor_dirty_for_gpu = false;
    }
    phase3.vtuber_active_morphs = core.sim.vtuber.last_active_morphs;
    phase3.vtuber_face_vertex_disp_mm = core.sim.vtuber.last_face_vertex_disp_mm;
    phase3.phase3_nan_count = phase3
        .phase3_nan_count
        .saturating_add(core.sim.phase3_nan_count());
    capture_shot(&mut core, &mut renderer, "proof_13_vtuber_cinder_expr.png")?;

    // Shot 14 (Phase 3): Alet Retargeted False Ledger `Fire_Pistol.anim` + Textured `Pistol.fbx` Two-Hand IK!
    let pistol_clip = BuiltinAssetPaths::clips_dir()
        .join("Fire_Pistol.anim")
        .to_string_lossy()
        .to_string();
    core.execute(
        ForgeCommand::Batch {
            label: "Proof 14 False Ledger Retarget & Weapon".into(),
            commands: vec![
                ForgeCommand::LoadActor { actor_id: "alet_default".into() },
                ForgeCommand::SetShadingMode { mode: ShadingMode::StandardPbr },
                ForgeCommand::SetLightingPreset { preset: LightingPreset::Studio3Point },
                ForgeCommand::SetVtuberState { vtuber: VtuberState::default() },
                ForgeCommand::LoadExternalMotion { path: Some(pistol_clip) },
                ForgeCommand::SetWeaponProp { weapon: Some("Pistol".to_string()) },
                ForgeCommand::SetPaused { paused: false },
                ForgeCommand::SetCamera {
                    camera: CameraState {
                        target: [0.0, 0.84, 0.05],
                        yaw_deg: 40.0,
                        pitch_deg: 5.0,
                        radius: 2.95,
                        fov_y_deg: 35.0,
                    },
                },
            ],
        },
        ActionSource::System,
    )?;
    if core.actor_dirty_for_gpu {
        renderer.upload_actor(&device, &queue, &core.sim.actor);
        core.actor_dirty_for_gpu = false;
    }
    if core.weapon_dirty_for_gpu {
        renderer.upload_weapon_prop(&device, &queue, core.loaded_weapon.clone());
        core.weapon_dirty_for_gpu = false;
    }
    // M-12: Accumulate Phase 3 NaN counts AND check ALL transformed weapon prop vertices on EVERY frame!
    for _ in 0..18 {
        core.step_frame(1.0 / 60.0);
        phase3.phase3_nan_count = phase3
            .phase3_nan_count
            .saturating_add(core.sim.phase3_nan_count());
        let w_mat = core.sim.retarget_metrics.weapon_world_mat();
        if let Some(w_actor) = core.loaded_weapon.as_ref() {
            for sm in &w_actor.submeshes {
                let m = w_mat * sm.static_world_mat;
                for &p in &sm.base_positions {
                    if !m.transform_point3(p).is_finite() {
                        phase3.phase3_nan_count = phase3.phase3_nan_count.saturating_add(1);
                    }
                }
            }
        }
    }
    phase3.retarget_weapon_vertices = core
        .loaded_weapon
        .as_ref()
        .map(|w| w.total_vertex_count())
        .unwrap_or(0);
    phase3.retarget_foot_measured = core.sim.retarget_metrics.foot_measured;
    phase3.retarget_foot_pen_mm = core.sim.retarget_metrics.foot_penetration_mm;
    phase3.retarget_foot_slip_mm = core.sim.retarget_metrics.foot_slip_mm;
    phase3.retarget_foot_floor_err_mm = core.sim.retarget_metrics.foot_floor_err_mm;
    phase3.retarget_hand_grip_err_mm = core.sim.retarget_metrics.hand_grip_err_mm;
    capture_shot(&mut core, &mut renderer, "proof_14_retarget_false_ledger_weapon.png")?;

    // Shot 15 (Phase 3): 2 m – 2 µm Lifted-Origin Optical Bench (`Skin` at `span_mm = 0.002` = 2 µm)!
    let skin_2um = OpticsState {
        enabled: true,
        specimen: SpecimenKind::Skin,
        span_mm: 0.002,
        split_mode: 0,
        split_x: 0.5,
        ..OpticsState::default()
    };
    core.execute(
        ForgeCommand::SetOpticsState { optics: skin_2um.clone() },
        ActionSource::System,
    )?;
    phase3.optics_min_span_mm = skin_2um.span_mm;
    phase3.optics_max_lift_exp = forge_physics::lifted_exponent(skin_2um.span_mm);
    capture_shot(&mut core, &mut renderer, "proof_15_optics_skin_2um.png")?;

    // M-11 + M-12: Verify ALL 5 specimens produce finite lifted-origin uniforms AND non-uniform GPU images!
    let mut specimens_ok = 0usize;
    for sp in SpecimenKind::ALL {
        let st = OpticsState {
            enabled: true,
            specimen: sp,
            span_mm: 0.04,
            ..OpticsState::default()
        };
        let (p, _) = forge_physics::build_optics_frame(&st, width, height, 0.0);
        let all_finite = [
            p.resolution_time,
            p.view_right,
            p.view_up,
            p.view_dir,
            p.origin_hi,
            p.origin_lo,
            p.center_hi,
            p.center_lo,
            p.lod_exposure,
            p.scale_bar,
        ]
        .iter()
        .all(|arr| arr.iter().all(|v| v.is_finite()));
        if !all_finite {
            phase3.phase3_nan_count = phase3.phase3_nan_count.saturating_add(1);
            continue;
        }
        core.doc.optics = st;
        let rgba = renderer
            .render_to_rgba(&device, &queue, &core.camera, &core.doc, &core.sim)
            .map_err(|e| e.to_string())?;
        // M-11: Sample ONLY the central specimen region (`x in [W/4..3W/4]`, `y in [H/4..3H/4]`),
        // strictly EXCLUDING the bottom-left scale-bar overlay so a flat/solid specimen ALWAYS fails!
        let mut lmin = 255u8;
        let mut lmax = 0u8;
        for y in (height / 4..(height * 3) / 4).step_by(4) {
            for x in (width / 4..(width * 3) / 4).step_by(4) {
                let idx = ((y * width + x) * 4) as usize;
                let l = ((rgba[idx] as u32 * 77 + rgba[idx + 1] as u32 * 150 + rgba[idx + 2] as u32 * 29) >> 8) as u8;
                lmin = lmin.min(l);
                lmax = lmax.max(l);
            }
        }
        if lmax.saturating_sub(lmin) >= 12 {
            specimens_ok += 1;
        }
    }
    phase3.optics_specimens_verified = specimens_ok;

    // H-05 + M-09: Render IDENTICAL Iris 6 µm (`span_mm = 0.006`) scene TWICE at identical (x, y) pixels:
    // (A) Pure Lifted Double-Single (`split_mode = 0`) vs (B) Pure Genuine Hardware IEEE-754 f32 (`split_mode = 2, split_x = 1.0`)!
    // Comparing Lifted vs Lifted yields 0.000000; comparing identical pixels proves real IEEE-754 f32 collapse!
    let iris_lifted = OpticsState {
        enabled: true,
        specimen: SpecimenKind::Iris,
        span_mm: 0.006,
        split_mode: 0,
        split_x: 0.5,
        ..OpticsState::default()
    };
    let iris_naive = OpticsState {
        enabled: true,
        specimen: SpecimenKind::Iris,
        span_mm: 0.006,
        split_mode: 2,
        split_x: 1.0, // entire frame uses genuine IEEE-754 f32 world-space arithmetic!
        ..OpticsState::default()
    };
    core.doc.optics = iris_lifted;
    let rgba_lifted = renderer
        .render_to_rgba(&device, &queue, &core.camera, &core.doc, &core.sim)
        .map_err(|e| e.to_string())?;
    core.doc.optics = iris_naive;
    let rgba_naive = renderer
        .render_to_rgba(&device, &queue, &core.camera, &core.doc, &core.sim)
        .map_err(|e| e.to_string())?;
    {
        let mut diff_sum = 0.0f64;
        let mut count = 0u64;
        let cy0 = height / 4;
        let cy1 = (height * 3) / 4;
        let cx0 = width / 4;
        let cx1 = (width * 3) / 4;
        for y in cy0..cy1 {
            for x in cx0..cx1 {
                let idx = ((y * width + x) * 4) as usize;
                let lum_a = (0.299 * rgba_lifted[idx] as f64
                    + 0.587 * rgba_lifted[idx + 1] as f64
                    + 0.114 * rgba_lifted[idx + 2] as f64)
                    / 255.0;
                let lum_b = (0.299 * rgba_naive[idx] as f64
                    + 0.587 * rgba_naive[idx + 1] as f64
                    + 0.114 * rgba_naive[idx + 2] as f64)
                    / 255.0;
                diff_sum += (lum_a - lum_b).abs();
                count += 1;
            }
        }
        if count > 0 {
            phase3.optics_ab_split_diff_luma = (diff_sum / count as f64) as f32;
        }
    }

    // Shot 16 (Phase 3): Iris Collagen Stroma (`span_mm = 0.006` = 6 µm) Side-by-Side A/B Split:
    // Left = Genuine Hardware IEEE-754 f32 World-Space Arithmetic vs Right = Double-Single Lifted!
    core.execute(
        ForgeCommand::SetOpticsState {
            optics: OpticsState {
                enabled: true,
                specimen: SpecimenKind::Iris,
                span_mm: 0.006,
                split_mode: 2,
                split_x: 0.5,
                ..OpticsState::default()
            },
        },
        ActionSource::System,
    )?;
    capture_shot(&mut core, &mut renderer, "proof_16_optics_iris_ab_split.png")?;

    // Restore clean Alet default state before biomech & Undo/Redo/Session round-trip verification!
    core.execute(
        ForgeCommand::Batch {
            label: "Restore Clean Default State".into(),
            commands: vec![
                ForgeCommand::SetOpticsState { optics: OpticsState::default() },
                ForgeCommand::SetWeaponProp { weapon: None },
                ForgeCommand::LoadExternalMotion { path: None },
                ForgeCommand::SetVtuberState { vtuber: VtuberState::default() },
                ForgeCommand::SetClip { clip: MotionClipId::FullShowcase },
                ForgeCommand::SetPaused { paused: false },
            ],
        },
        ActionSource::System,
    )?;
    if core.weapon_dirty_for_gpu {
        renderer.upload_weapon_prop(&device, &queue, None);
        core.weapon_dirty_for_gpu = false;
    }
    phase3.phase3_nan_count = phase3
        .phase3_nan_count
        .saturating_add(core.sim.phase3_nan_count());

    let avg_fps = (rendered_frames as f64 / gpu_render_secs.max(1e-4)) as f32;

    // Run full 270-frame Squat + Jump biomechanical verification
    let (squat_contact, jump_metrics) = core.sim.run_full_biomech_verification();

    // M-12: True atomic session round-trip check inside a unique RAII `tempfile::tempdir()`
    // (zero fixed filename collision, zero risk to pre-existing files, NEVER touches user session!)
    let session_roundtrip_ok = tempfile::tempdir()
        .ok()
        .map(|td| {
            let tmp_session = td.path().join("roundtrip.forge.json");
            core.doc.camera = core.camera.state.clone();
            core.doc.normalize_for_save();
            core.doc
                .save_atomic(&tmp_session)
                .and_then(|_| ForgeDocument::load_strict(&tmp_session))
                .map(|loaded| loaded == core.doc)
                .unwrap_or(false)
        })
        .unwrap_or(false);

    // REAL Loopback HTTP MCP Bridge transport round-trip (Auth + Origin + Execute + Undo + 204 Notif!)
    let undo_before = core.stack.undo_len();
    let mcp_roundtrip_ok = verify_live_http_bridge_roundtrip(
        &mut core,
        &mut renderer,
        &device,
        &queue,
        undo_before,
    );
    // H01 + M12: Verify BOTH Phase 1 Undo/Redo AND Phase 2 persistent snag & paused skin-dent Undo/Redo!
    let phase1_undo_ok = core.redo().unwrap_or(false) && core.undo().unwrap_or(false);
    let phase2_undo_ok = (|| -> bool {
        let before_zero = core.sim.nylon_snag.aperture_pixels == 0
            && core.doc.cloth.nylon_snags.is_empty();
        let ok_snag = core
            .execute(
                ForgeCommand::TriggerNylonSnag {
                    uv: [0.25, 0.35],
                    severity: 0.75,
                },
                ActionSource::System,
            )
            .is_ok();
        let has_px_after_snag = core.sim.nylon_snag.aperture_pixels > 20;
        let ok_undo = core.undo().unwrap_or(false);
        let cleared_after_undo = core.sim.nylon_snag.aperture_pixels == 0
            && core.doc.cloth.nylon_snags.is_empty();
        let ok_redo = core.redo().unwrap_or(false);
        let restored_after_redo = core.sim.nylon_snag.aperture_pixels > 20
            && core.doc.cloth.nylon_snags.len() == 1;
        let ok_cleanup = core.undo().unwrap_or(false);
        let cleaned_zero = core.sim.nylon_snag.aperture_pixels == 0
            && core.doc.cloth.nylon_snags.is_empty();

        // H01 + M12: Explicitly enter paused state BEFORE verifying ApplySkinDent -> ClearSkinDent -> Undo
        // restores LIVE indentation depth immediately while paused!
        let ok_pause = core
            .execute(
                ForgeCommand::SetPaused { paused: true },
                ActionSource::System,
            )
            .is_ok();
        let is_paused = core.doc.timeline.paused;
        let touch = core.sim.nylon_snag.default_thigh_touch_point();
        let ok_dent = core
            .execute(
                ForgeCommand::ApplySkinDent {
                    world_pos: touch.to_array(),
                    depth_mm: 9.0,
                    radius_mm: 34.0,
                },
                ActionSource::System,
            )
            .is_ok();
        let ok_clear = core
            .execute(ForgeCommand::ClearSkinDent, ActionSource::System)
            .is_ok();
        let depth_zero_after_clear = core.sim.nylon_snag.skin_dent.current_depth_m < 1e-4;
        let ok_undo_clear = core.undo().unwrap_or(false);
        let depth_restored_while_paused =
            core.doc.timeline.paused && core.sim.nylon_snag.skin_dent.current_depth_m * 1000.0 > 8.0;
        let ok_undo_dent = core.undo().unwrap_or(false);
        let ok_undo_pause = core.undo().unwrap_or(false);
        let depth_clean_end = core.sim.nylon_snag.skin_dent.current_depth_m < 1e-4;

        before_zero
            && ok_snag
            && has_px_after_snag
            && ok_undo
            && cleared_after_undo
            && ok_redo
            && restored_after_redo
            && ok_cleanup
            && cleaned_zero
            && ok_pause
            && is_paused
            && ok_dent
            && ok_clear
            && depth_zero_after_clear
            && ok_undo_clear
            && depth_restored_while_paused
            && ok_undo_dent
            && ok_undo_pause
            && depth_clean_end
    })();
    let phase3_undo_ok = (|| -> bool {
        let ok_opt = core
            .execute(
                ForgeCommand::SetOpticsState {
                    optics: OpticsState {
                        enabled: true,
                        specimen: SpecimenKind::Cloth,
                        span_mm: 0.34,
                        split_mode: 2,
                        split_x: 0.5,
                        ..OpticsState::default()
                    },
                },
                ActionSource::System,
            )
            .is_ok();
        let opt_on = core.doc.optics.enabled && core.doc.optics.specimen == SpecimenKind::Cloth;
        let ok_u1 = core.undo().unwrap_or(false);
        let opt_off = !core.doc.optics.enabled;
        let ok_r1 = core.redo().unwrap_or(false);
        let opt_re = core.doc.optics.enabled && core.doc.optics.specimen == SpecimenKind::Cloth;
        let ok_u2 = core.undo().unwrap_or(false);

        let ok_wep = core
            .execute(
                ForgeCommand::SetWeaponProp {
                    weapon: Some("MP7".to_string()),
                },
                ActionSource::System,
            )
            .is_ok();
        let wep_loaded = core.loaded_weapon.is_some();
        let ok_wu = core.undo().unwrap_or(false);
        let wep_cleared = core.loaded_weapon.is_none() && core.doc.timeline.weapon_prop.is_none();
        let ok_wr = core.redo().unwrap_or(false);
        let wep_reloaded = core.loaded_weapon.is_some();
        let ok_wu2 = core.undo().unwrap_or(false);
        let wep_end_clean = core.loaded_weapon.is_none();

        // M-11: Also verify Undo/Redo round-trip for SetVtuberState AND LoadExternalMotion!
        let ok_vt = core
            .execute(
                ForgeCommand::SetVtuberState {
                    vtuber: VtuberState {
                        expression: "Smug".into(),
                        expr_strength: 0.85,
                        vowel_auto: true,
                        vowel_index: None,
                        lip_volume: 1.1,
                        auto_blink: true,
                        gaze_xy: [-0.25, 0.15],
                    },
                },
                ActionSource::System,
            )
            .is_ok();
        let vt_set = core.doc.vtuber.expression == "Smug" && core.doc.vtuber.vowel_auto;
        let ok_vu = core.undo().unwrap_or(false);
        let vt_restored = core.doc.vtuber.expression == "neutral" && !core.doc.vtuber.vowel_auto;
        let ok_vr = core.redo().unwrap_or(false);
        let vt_redone = core.doc.vtuber.expression == "Smug";
        let ok_vu2 = core.undo().unwrap_or(false);

        let kick_clip = BuiltinAssetPaths::clips_dir()
            .join("DoorBreach_Kick.anim")
            .to_string_lossy()
            .to_string();
        let ok_mo = core
            .execute(
                ForgeCommand::LoadExternalMotion {
                    path: Some(kick_clip.clone()),
                },
                ActionSource::System,
            )
            .is_ok();
        let mo_set = core.doc.timeline.external_motion_path.as_deref() == Some(kick_clip.as_str())
            && core.sim.external_motion.is_some();
        let ok_mu = core.undo().unwrap_or(false);
        let mo_cleared = core.doc.timeline.external_motion_path.is_none()
            && core.sim.external_motion.is_none();
        let ok_mr = core.redo().unwrap_or(false);
        let mo_redone = core.sim.external_motion.is_some();
        let ok_mu2 = core.undo().unwrap_or(false);
        let mo_end_clean = core.sim.external_motion.is_none();

        ok_opt
            && opt_on
            && ok_u1
            && opt_off
            && ok_r1
            && opt_re
            && ok_u2
            && ok_wep
            && wep_loaded
            && ok_wu
            && wep_cleared
            && ok_wr
            && wep_reloaded
            && ok_wu2
            && wep_end_clean
            && ok_vt
            && vt_set
            && ok_vu
            && vt_restored
            && ok_vr
            && vt_redone
            && ok_vu2
            && ok_mo
            && mo_set
            && ok_mu
            && mo_cleared
            && ok_mr
            && mo_redone
            && ok_mu2
            && mo_end_clean
    })();
    let undo_redo_ok = phase1_undo_ok && phase2_undo_ok && phase3_undo_ok;

    // -----------------------------------------------------------------------
    // PHASE 4: Blender 5.3 Cycles Bridge + Live External MCP Host (Tripo3D Mock)
    //          + 4x4 Showcase Contact Sheet (`physics_forge_studio_contact_sheet.png`)
    // -----------------------------------------------------------------------
    let mut phase4 = Phase4Metrics::default();
    if let Some(blender_exe) = find_blender_executable()
        && let Ok(ver) = query_blender_version(&blender_exe)
    {
        phase4.blender_available = true;
        phase4.blender_version = ver;
    }

    // Frame Alet cleanly in flat-footed standing Hero 3/4 stance (`Squat` frame 0 = grounded stance)
    // for Cycles path-traced render (`proof_17_cycles_bridge.png`)
    core.execute(
        ForgeCommand::Batch {
            label: "Frame Cycles Hero Shot".into(),
            commands: vec![
                ForgeCommand::SetClip {
                    clip: MotionClipId::IdleBreath,
                },
                ForgeCommand::SetPaused { paused: true },
                ForgeCommand::SetFrame { frame: 0 },
                ForgeCommand::SetCamera {
                    camera: CameraState {
                        yaw_deg: 18.0,
                        pitch_deg: 6.0,
                        radius: 2.95,
                        target: [0.0, 0.80, 0.0],
                        fov_y_deg: 36.0,
                    },
                },
            ],
        },
        ActionSource::System,
    )?;
    core.step_frame(1.0 / 60.0);
    let cycles_snap = PosedSceneSnapshot::capture(
        &core.sim,
        core.loaded_weapon.as_ref(),
        &core.camera,
        core.doc.viewport.exposure,
    );
    phase4.phase4_nan_count = phase4.phase4_nan_count.saturating_add(cycles_snap.nan_count);
    let cycles_out_path = output_dir.join("proof_17_cycles_bridge.png");
    match render_snapshot_cycles(
        &cycles_snap,
        &cycles_out_path.to_string_lossy(),
        width,
        height,
        32,
    ) {
        Ok(cres) => {
            phase4.cycles_render_ok = true;
            phase4.blender_version = cres.blender_version;
            phase4.cycles_width = cres.width;
            phase4.cycles_height = cres.height;
            phase4.cycles_exported_vertices = cres.exported_vertices;
            phase4.cycles_exported_triangles = cres.exported_triangles;
            phase4.cycles_non_blank_luma_span = cres.luma_span;
            phase4.phase4_nan_count = phase4.phase4_nan_count.saturating_add(cres.nan_count);
            captured_files.push("proof_17_cycles_bridge.png".to_string());
        }
        Err(cerr) => {
            // M-02: Preserve export-stage non-finite count even on Cycles failure!
            phase4.phase4_nan_count = phase4.phase4_nan_count.saturating_add(cerr.nan_count);
        }
    }

    // Live External MCP Host round-trip (`ExternalMcpHost::call_tool` -> `--mock-tripo-mcp` -> GLB load)
    if let Ok(loaded_verts) = verify_external_mcp_host_roundtrip() {
        phase4.ext_mcp_roundtrip_ok = true;
        phase4.ext_mcp_loaded_vertices = loaded_verts;
    }

    // Compose 4x4 showcase contact sheet (`3200x1920`) from proof_01..proof_16
    if let Ok((_sheet_path, sw, sh)) = build_contact_sheet_4x4(
        output_dir,
        &captured_files,
        "physics_forge_studio_contact_sheet.png",
    ) {
        phase4.contact_sheet_ok = true;
        phase4.contact_sheet_width = sw;
        phase4.contact_sheet_height = sh;
    }

    // Phase 5 Verification:
    // 1) P5-1 3D Tetrahedral Neo-Hookean XPBD FEM (5 zones, 1,600 tets, 3G shock 60f + sustained 10G crush 15f @ 20FPS 2x)
    let mut phase5 = Phase5Metrics::default();
    {
        let mut fem_doc = ForgeDocument::default();
        fem_doc.soft_tissue.apply_preset(SoftPhysicsPreset::Realistic);
        let mut fem = forge_physics::TetFem240HzSolver::default();
        fem.bind(&core.sim.actor, &core.sim.pose);
        fem.inject_shockwave(3.0);
        let mut shock_inv = 0u32;
        let mut shock_min_det = f32::INFINITY;
        let mut shock_vol_err = 0.0f32;
        let mut shock_disp_mm = 0.0f32;
        let mut shock_min_z_margin_mm = f32::INFINITY;
        let mut shock_nans = 0u32;
        for _ in 0..60 {
            fem.step(&core.sim.pose, &fem_doc.soft_tissue, 1.0 / 60.0, 1.0);
            shock_inv = shock_inv.saturating_add(fem.telemetry.inversion_count);
            shock_min_det = shock_min_det.min(fem.telemetry.min_det);
            shock_vol_err = shock_vol_err.max(fem.telemetry.max_vol_err_pct);
            shock_disp_mm = shock_disp_mm.max(fem.telemetry.max_disp_mm);
            shock_min_z_margin_mm = shock_min_z_margin_mm.min(fem.telemetry.min_z_margin_mm);
            shock_nans = shock_nans.saturating_add(fem.telemetry.nan_count);
        }
        // H-03 + L2-01: Independently record sustained -10G direct posterior crush at 20 FPS, 2.0x, JellyOverdrive!
        let mut crush_doc = ForgeDocument::default();
        crush_doc
            .soft_tissue
            .apply_preset(SoftPhysicsPreset::JellyOverdrive);
        let mut fem_crush = forge_physics::TetFem240HzSolver::default();
        fem_crush.bind(&core.sim.actor, &core.sim.pose);
        fem_crush.inject_shockwave(10.0);
        fem_crush.set_sustained_external_accel(glam::Vec3::new(0.0, 0.0, -98.1));
        let mut crush_inv = 0u32;
        let mut crush_min_det = f32::INFINITY;
        let mut crush_vol_err = 0.0f32;
        let mut crush_disp_mm = 0.0f32;
        let mut crush_min_z_margin_mm = f32::INFINITY;
        let mut crush_nans = 0u32;
        for _ in 0..15 {
            fem_crush.step(&core.sim.pose, &crush_doc.soft_tissue, 1.0 / 20.0, 2.0);
            crush_inv = crush_inv.saturating_add(fem_crush.telemetry.inversion_count);
            crush_min_det = crush_min_det.min(fem_crush.telemetry.min_det);
            crush_vol_err = crush_vol_err.max(fem_crush.telemetry.max_vol_err_pct);
            crush_disp_mm = crush_disp_mm.max(fem_crush.telemetry.max_disp_mm);
            crush_min_z_margin_mm =
                crush_min_z_margin_mm.min(fem_crush.telemetry.min_z_margin_mm);
            crush_nans = crush_nans.saturating_add(fem_crush.telemetry.nan_count);
        }
        let worst_inv = shock_inv.saturating_add(crush_inv);
        let worst_min_det = shock_min_det.min(crush_min_det);
        let worst_vol_err = shock_vol_err.max(crush_vol_err);
        let worst_disp_mm = shock_disp_mm.max(crush_disp_mm);
        let worst_min_z_margin_mm = shock_min_z_margin_mm.min(crush_min_z_margin_mm);
        let fem_nans = shock_nans.saturating_add(crush_nans);

        phase5.tet_fem_zone_count = fem.telemetry.zone_count;
        phase5.tet_fem_tetra_count = fem.telemetry.tetra_count;
        phase5.tet_fem_bound_skin_vertices = fem.telemetry.bound_skin_vertex_count;
        phase5.tet_fem_inversion_count = worst_inv;
        phase5.tet_fem_min_det = if worst_min_det.is_finite() {
            worst_min_det
        } else {
            0.0
        };
        phase5.tet_fem_max_vol_err_pct = worst_vol_err;
        phase5.tet_fem_max_disp_mm = worst_disp_mm;
        phase5.tet_fem_min_z_margin_mm = if worst_min_z_margin_mm.is_finite() {
            worst_min_z_margin_mm
        } else {
            -1.0
        };
        phase5.tet_fem_shock_3g_pass = fem.telemetry.zone_count == 5
            && fem.telemetry.tetra_count == 1600
            && fem.telemetry.bound_skin_vertex_count > 1000
            && shock_inv == 0
            && shock_nans == 0
            && shock_min_det >= 0.35
            && shock_vol_err < 2.0
            && shock_disp_mm <= 45.0
            && shock_min_z_margin_mm >= -1e-4;
        phase5.tet_fem_crush_10g_min_det = if crush_min_det.is_finite() {
            crush_min_det
        } else {
            0.0
        };
        phase5.tet_fem_crush_10g_max_vol_err_pct = crush_vol_err;
        phase5.tet_fem_crush_10g_max_disp_mm = crush_disp_mm;
        phase5.tet_fem_crush_10g_pass = crush_inv == 0
            && crush_nans == 0
            && crush_min_det >= 0.35
            && crush_vol_err < 2.0
            && crush_disp_mm <= 45.0
            && crush_min_z_margin_mm >= -1e-4;
        phase5.phase5_nan_count = phase5.phase5_nan_count.saturating_add(fem_nans);
    }

    // 2) Physics 60-frame consecutive temporal jitter & continuity gate
    {
        let mut jdoc = ForgeDocument::default();
        jdoc.timeline.clip = MotionClipId::DeepSquat;
        jdoc.timeline.paused = false;
        jdoc.cloth.enabled = true;
        jdoc.hair.enabled = true;
        let jm = core.sim.verify_consecutive_frame_temporal_jitter(&jdoc, 60);
        phase5.temporal_jitter_frames = jm.frames_evaluated;
        phase5.temporal_max_bone_step_mm = jm.max_bone_step_mm;
        phase5.temporal_max_bone_jitter_mm = jm.max_bone_jitter_mm;
        phase5.temporal_max_cloth_step_mm = jm.max_cloth_step_mm;
        phase5.temporal_max_hair_step_deg = jm.max_hair_step_deg;
        phase5.temporal_jitter_ok = jm.ok;
        phase5.phase5_nan_count = phase5.phase5_nan_count.saturating_add(jm.nan_count);
    }

    // 3) GPU 16-frame consecutive render flicker & temporal strobe gate (actual RTX 4080 Vulkan)
    {
        let mut fdoc = ForgeDocument::default();
        fdoc.timeline.clip = MotionClipId::DeepSquat;
        fdoc.timeline.paused = false;
        fdoc.cloth.enabled = true;
        fdoc.hair.enabled = true;
        let mut fsim = SimulationEngine::new(core.sim.actor.clone(), &fdoc);
        let mut frend = ForgeRenderer::new(&device, &queue, 640, 384);
        frend.upload_actor(&device, &queue, &fsim.actor);
        let fcam = OrbitCamera::from_state(fdoc.camera.clone());
        for _ in 0..6 {
            fsim.step(&mut fdoc, 1.0 / 60.0);
        }
        let mut fframes = Vec::with_capacity(16);
        for _ in 0..16 {
            fsim.step(&mut fdoc, 1.0 / 60.0);
            phase5.phase5_nan_count = phase5
                .phase5_nan_count
                .saturating_add(fsim.phase3_nan_count())
                .saturating_add(fsim.tet_fem.telemetry.nan_count);
            frend.render_frame(&device, &queue, &fcam, &fdoc, &fsim);
            if let Ok(rgba) = frend.read_resolve_rgba(&device, &queue) {
                fframes.push(rgba);
            }
        }
        let fm = measure_consecutive_frame_flicker(&fframes, 640, 384);
        phase5.render_flicker_frames = fm.frames_evaluated;
        phase5.render_max_frame_luma_delta = fm.max_frame_luma_delta;
        phase5.render_median_luma_delta = fm.median_luma_delta;
        phase5.render_min_centered_delta = fm.min_centered_delta;
        phase5.render_max_single_frame_jump_pct = fm.max_single_frame_jump_pct;
        phase5.render_max_global_luma_strobe = fm.max_global_luma_strobe;
        phase5.render_max_flash_revert_pixel_pct = fm.max_flash_revert_pixel_pct;
        phase5.render_min_frame_luma_span = fm.min_frame_luma_span;
        phase5.render_min_active_pixel_pct = fm.min_active_pixel_pct;
        phase5.render_active_motion_frames = fm.active_motion_frames;
        phase5.render_max_strobe_pixel_pct = fm.max_strobe_pixel_pct;
        phase5.render_flicker_ok = fm.ok && fm.frames_evaluated == 16;
    }

    // 4) Interactive 5-dock Korean GUI E2E + live GPU-composited full IDE screenshot (`proof_18_gui_ide_e2e.png`)
    {
        let gui_png = output_dir.join("proof_18_gui_ide_e2e.png");
        let mut gui_core = StudioCore::new_with_fallback(adapter_name.clone(), backend_name.clone());
        let mut gui_rend = ForgeRenderer::new(&device, &queue, 1024, 640);
        gui_rend.upload_actor(&device, &queue, &gui_core.sim.actor);
        gui_core.actor_dirty_for_gpu = false;
        if let Ok(gres) = run_interactive_gui_e2e(
            &device,
            &queue,
            &mut gui_core,
            &mut gui_rend,
            width,
            height,
            Some(&gui_png),
        ) {
            phase5.gui_e2e_ok = gres.ok;
            phase5.gui_e2e_width = gres.width;
            phase5.gui_e2e_height = gres.height;
            phase5.gui_e2e_actions_verified = gres.actions_verified;
            phase5.gui_e2e_luma_span = gres.luma_span;
            if gres.ok {
                captured_files.push("proof_18_gui_ide_e2e.png".to_string());
            }
        }
    }

    let detected_body_channels = core.detected_body_channel_count();
    // M-13 + Phase 2 + Phase 3 + Phase 4 + Phase 5 gates: verify ALL 18 proof shots & all solver telemetry!
    let overall_pass = captured_files.len() == 18
        && core.sim.soft_tissue.telemetry.nan_count == 0
        && detected_body_channels == 14
        && squat_contact.measured
        && squat_contact.max_heel_metatarsal_diff_mm < 1.5
        && squat_contact.max_sole_clearance_mm < 1.5
        && squat_contact.max_toe_clearance_mm < 2.0
        && squat_contact.max_penetration_mm < 0.5
        && squat_contact.max_horizontal_slip_mm < 1.0
        && jump_metrics.measured
        && jump_metrics.max_penetration_mm < 0.5
        && jump_metrics.takeoff_contact_clearance_mm < 5.0
        && jump_metrics.landing_contact_clearance_mm < 5.0
        && jump_metrics.max_wrist_step_mm < 42.0
        && jump_metrics.max_spine_step_deg < 10.0
        && phase2.phase2_nan_count == 0
        && phase2.hair_chain_count > 0
        && phase2.hair_max_sway_deg > 1.0
        && phase2.hair_max_sway_deg <= 34.0
        && phase2.vrm_spring_groups_cinder > 0
        && phase2.vrm_spring_joints_cinder > 0
        && phase2.vrm_spring_max_disp_mm > 0.5
        && phase2.beacon_blend_materials == 3
        && phase2.silk_vertex_count > 600
        && phase2.silk_max_stretch_pct < 15.0
        && phase2.silk_max_penetration_mm < 1.0
        && phase2.nylon_vertex_count > 1000
        && phase2.nylon_damage_events >= 1
        && phase2.nylon_aperture_pixels > 20
        && phase2.nylon_run_pixels > 40
        && phase2.skin_dent_depth_mm > 2.0
        && phase3.phase3_nan_count == 0
        && phase3.retarget_foot_measured
        && phase3.retarget_clip_count >= 18
        && phase3.retarget_weapon_count >= 7
        && phase3.retarget_weapon_vertices > 1000
        && phase3.retarget_foot_floor_err_mm < 1.5
        && phase3.retarget_foot_pen_mm < 0.5
        && phase3.retarget_foot_slip_mm < 1.0
        && phase3.retarget_hand_grip_err_mm < 5.0
        && phase3.vtuber_expression_count == 9
        && phase3.vtuber_active_morphs > 0
        && phase3.vtuber_face_vertex_disp_mm > 2.0
        && phase3.optics_min_span_mm <= 0.0021
        && phase3.optics_max_lift_exp >= 18
        && phase3.optics_specimens_verified == 5
        && phase3.optics_ab_split_diff_luma > 0.005
        && phase4.blender_available
        && phase4.blender_version.starts_with("Blender 5.")
        && phase4.cycles_render_ok
        && phase4.cycles_width == width
        && phase4.cycles_height == height
        && phase4.cycles_exported_vertices > 10_000
        && phase4.cycles_exported_triangles > 10_000
        && phase4.cycles_non_blank_luma_span >= 16
        && phase4.ext_mcp_roundtrip_ok
        && phase4.ext_mcp_loaded_vertices == 6
        && phase4.contact_sheet_ok
        && phase4.contact_sheet_width == 3200
        && phase4.contact_sheet_height == 1920
        && phase4.phase4_nan_count == 0
        && phase5.tet_fem_shock_3g_pass
        && phase5.tet_fem_crush_10g_pass
        && phase5.tet_fem_bound_skin_vertices > 1000
        && phase5.tet_fem_max_disp_mm <= 45.0
        && phase5.tet_fem_min_z_margin_mm >= -1e-4
        && phase5.tet_fem_inversion_count == 0
        && phase5.temporal_jitter_ok
        && phase5.temporal_jitter_frames == 60
        && phase5.render_flicker_ok
        && phase5.render_flicker_frames == 16
        && phase5.render_active_motion_frames == 15
        && phase5.render_max_flash_revert_pixel_pct < 0.50
        && phase5.render_min_frame_luma_span >= 16
        && phase5.render_min_active_pixel_pct >= 3.0
        && phase5.gui_e2e_ok
        && phase5.gui_e2e_actions_verified == 8
        && phase5.gui_e2e_width == width
        && phase5.gui_e2e_height == height
        && phase5.gui_e2e_luma_span >= 64
        && phase5.phase5_nan_count == 0
        && session_roundtrip_ok
        && mcp_roundtrip_ok
        && undo_redo_ok;

    let report = ProofReport {
        engine: "Physics Forge Studio (Rust Native wgpu 30.0 + egui_dock 0.23; FBX via ufbx)"
            .to_string(),
        backend: backend_name,
        gpu_adapter: adapter_name,
        actor_name: core.sim.actor.name.clone(),
        vertex_count: core.sim.actor.total_vertex_count(),
        unique_bone_count: core.sim.actor.skeleton.unique_skinned_count(),
        body_channel_count: detected_body_channels,
        soft_node_count: core.sim.soft_tissue.nodes.len(),
        render_width: width,
        render_height: height,
        viewport_rect_norm: [0.0, 0.0, 1.0, 1.0],
        average_fps: avg_fps,
        fps_scope: "vertex_upload_and_gpu_draw_submit_only_excl_physics_and_png".to_string(),
        nan_count: core.sim.soft_tissue.telemetry.nan_count,
        region_peak_mm: core.sim.soft_tissue.telemetry.peak_disp_mm,
        squat_contact,
        jump_metrics,
        phase2,
        phase3,
        phase4,
        phase5,
        session_roundtrip_ok,
        mcp_roundtrip_ok,
        undo_redo_ok,
        captured_files,
        overall_pass,
    };

    let report_json = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
    std::fs::write(output_dir.join("proof_report.json"), report_json).map_err(|e| e.to_string())?;
    Ok(report)
}

fn verify_live_http_bridge_roundtrip(
    core: &mut StudioCore,
    renderer: &mut ForgeRenderer,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    undo_before: usize,
) -> bool {
    let Ok(bridge) = LiveHttpBridge::start(0) else {
        return false;
    };
    let addr = bridge.bound_addr.clone();
    let token = bridge.auth_token.clone();

    let client_handle = std::thread::spawn(move || -> Option<bool> {
        let send = |body: &str, auth: Option<&str>, origin: Option<&str>| -> Option<String> {
            let mut s = TcpStream::connect(&addr).ok()?;
            let mut req = format!(
                "POST / HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n",
                body.len()
            );
            if let Some(a) = auth {
                req.push_str(&format!("Authorization: Bearer {a}\r\n"));
            }
            if let Some(o) = origin {
                req.push_str(&format!("Origin: {o}\r\n"));
            }
            req.push_str("\r\n");
            req.push_str(body);
            s.write_all(req.as_bytes()).ok()?;
            let mut resp = String::new();
            let _ = s.read_to_string(&mut resp);
            Some(resp)
        };

        // 1. Unauthorized must fail 401
        let r_unauth = send(r#"{"jsonrpc":"2.0","id":1,"method":"ping"}"#, None, None)?;
        if !r_unauth.starts_with("HTTP/1.1 401") {
            return Some(false);
        }
        // 2. Evil cross-origin must fail 403
        let r_origin = send(
            r#"{"jsonrpc":"2.0","id":1,"method":"ping"}"#,
            Some(&token),
            Some("https://attacker.invalid"),
        )?;
        if !r_origin.starts_with("HTTP/1.1 403") {
            return Some(false);
        }
        // 3. Authorized initialize
        let r_init = send(
            r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}"#,
            Some(&token),
            Some("http://127.0.0.1"),
        )?;
        if !r_init.starts_with("HTTP/1.1 200") || !r_init.contains("physics-forge-studio") {
            return Some(false);
        }
        // 4. Notification returns 204 No Content
        let r_notif = send(
            r#"{"jsonrpc":"2.0","method":"notifications/initialized","params":{}}"#,
            Some(&token),
            None,
        )?;
        if !r_notif.starts_with("HTTP/1.1 204") {
            return Some(false);
        }
        // 5. Execute command over real HTTP
        let exec_body = serde_json::to_string(&json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "forge_execute_command",
                "arguments": {
                    "command": ForgeCommand::SetExposure { exposure: 1.42 },
                    "client": "proof-http"
                }
            }
        }))
        .ok()?;
        let r_exec = send(&exec_body, Some(&token), None)?;
        if !r_exec.starts_with("HTTP/1.1 200") || !r_exec.contains("\"isError\":false") {
            return Some(false);
        }
        // 6. Undo over real HTTP
        let r_undo = send(
            r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"forge_undo","arguments":{}}}"#,
            Some(&token),
            None,
        )?;
        Some(r_undo.starts_with("HTTP/1.1 200") && r_undo.contains("\"undone\":true"))
    });

    // Pump the 4 authorized RPCs arriving on the bridge receiver
    for _ in 0..4 {
        let Ok(pending) = bridge.rx.recv_timeout(std::time::Duration::from_secs(5)) else {
            return false;
        };
        let mut adapter = StudioMcpAdapter {
            core,
            renderer,
            device,
            queue,
            gate: Some(&pending.gate),
        };
        let resp = dispatch_jsonrpc(&pending.request, &mut adapter);
        let _ = pending.reply.send(resp);
    }

    let client_ok = client_handle.join().ok().flatten().unwrap_or(false);
    client_ok && core.stack.undo_len() == undo_before
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_core::ClothPinSpec;

    #[test]
    fn batch_command_preserves_locked_pin_and_rejects_out_of_range_index() {
        let mut core = StudioCore::new("Test".into(), "Test".into()).expect("init StudioCore");
        core.execute(
            ForgeCommand::SetClothState {
                cloth: ClothState {
                    enabled: true,
                    ..ClothState::default()
                },
            },
            ActionSource::System,
        )
        .expect("enable cloth");

        let pin_world = core
            .sim
            .silk_cloth
            .build_render_surfaces(&core.doc.cloth)
            .first()
            .and_then(|s| s.positions.get(202).copied())
            .expect("silk vertex 202");

        // 1. Lock explicit pin `(0, 202)` via PinClothVertex -> backfill
        core.execute(
            ForgeCommand::PinClothVertex {
                world_pos: pin_world.to_array(),
                pull_delta: [0.02, 0.0, 0.02],
            },
            ActionSource::System,
        )
        .expect("pin vertex");
        let locked = core.doc.cloth.cloth_pin.clone().expect("locked pin");
        assert!(locked.panel_index.is_some() && locked.vertex_index.is_some());
        let saved_doc = core.doc.clone();

        // 2. Move pose to DeepSquat frame 45
        core.execute(
            ForgeCommand::Batch {
                label: "Squat 45".into(),
                commands: vec![
                    ForgeCommand::SetClip {
                        clip: MotionClipId::DeepSquat,
                    },
                    ForgeCommand::SetFrame { frame: 45 },
                ],
            },
            ActionSource::System,
        )
        .expect("seek squat 45");

        // 3. M-04 counterexample: Batch([SetClothState without indices, ReplaceDocument with locked (pi, vi)])
        //    MUST preserve the exact locked `(panel_index, vertex_index)` untouched!
        let mut unindexed_cloth = saved_doc.cloth.clone();
        if let Some(p) = unindexed_cloth.cloth_pin.as_mut() {
            p.panel_index = None;
            p.vertex_index = None;
        }
        core.execute(
            ForgeCommand::Batch {
                label: "M-04 Batch Preserve Locked Pin".into(),
                commands: vec![
                    ForgeCommand::SetClothState {
                        cloth: unindexed_cloth,
                    },
                    ForgeCommand::ReplaceDocument {
                        document: Box::new(saved_doc.clone()),
                    },
                ],
            },
            ActionSource::System,
        )
        .expect("batch preserve locked pin");
        let after = core.doc.cloth.cloth_pin.clone().expect("pin after batch");
        assert_eq!(
            (after.panel_index, after.vertex_index),
            (locked.panel_index, locked.vertex_index),
            "M-04: Batch([SetClothState without indices, ReplaceDocument]) must NOT overwrite locked pin indices!"
        );

        // 4. Out-of-range explicit `(4, 22)` AND half-specified pairs `(Some(4), None)`,
        //    `(None, Some(9999))`, `(Some(0), None)`, `(None, Some(10))` MUST all be rejected BEFORE commit!
        let undo_before = core.stack.undo_len();
        for (bad_pi, bad_vi) in [
            (Some(4), Some(22)),
            (Some(4), None),
            (None, Some(9999)),
            (Some(0), None),
            (None, Some(10)),
        ] {
            let mut bad_cloth = core.doc.cloth.clone();
            bad_cloth.cloth_pin = Some(ClothPinSpec {
                world_pos: pin_world.to_array(),
                pull_delta: [0.0, 0.0, 0.0],
                panel_index: bad_pi,
                vertex_index: bad_vi,
            });
            let err = core.execute(
                ForgeCommand::SetClothState { cloth: bad_cloth },
                ActionSource::System,
            );
            assert!(
                err.is_err(),
                "M-04: invalid or incomplete pin index ({bad_pi:?}, {bad_vi:?}) must be rejected cleanly!"
            );
            assert_eq!(
                core.stack.undo_len(),
                undo_before,
                "M-04: rejected pin command must NOT grow undo stack!"
            );
        }
    }
}
