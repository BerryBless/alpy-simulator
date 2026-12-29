use crate::document::*;
use crate::ranges::ForgeRanges;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum ActionSource {
    Human,
    AiMcp { client: String },
    System,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ActionLogEntry {
    pub seq: u64,
    pub source: ActionSource,
    pub summary: String,
}

#[derive(Debug, Clone, PartialEq)]
pub enum TransientImpulse {
    Shockwave { strength: f32 },
    HairWind { impulse: [f32; 3] },
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct ApplyEffects {
    pub pose_discontinuity: bool,
    pub body_changed: bool,
    pub soft_tissue_changed: bool,
    pub camera_changed: bool,
    pub actor_reload_requested: bool,
    pub motion_reload_requested: bool,
    pub weapon_reload_requested: bool,
    pub vtuber_changed: bool,
    pub cloth_interaction_changed: bool,
    pub pin_validation_requested: bool,
    pub impulses: Vec<TransientImpulse>,
    pub poke_requested: bool,
}

impl ApplyEffects {
    pub fn merge(&mut self, other: ApplyEffects) {
        self.pose_discontinuity |= other.pose_discontinuity;
        self.body_changed |= other.body_changed;
        self.soft_tissue_changed |= other.soft_tissue_changed;
        self.camera_changed |= other.camera_changed;
        self.actor_reload_requested |= other.actor_reload_requested;
        self.motion_reload_requested |= other.motion_reload_requested;
        self.weapon_reload_requested |= other.weapon_reload_requested;
        self.vtuber_changed |= other.vtuber_changed;
        self.cloth_interaction_changed |= other.cloth_interaction_changed;
        self.pin_validation_requested |= other.pin_validation_requested;
        self.impulses.extend(other.impulses);
        self.poke_requested |= other.poke_requested;
    }
}

/// Every authoring mutation—whether triggered by Human UI or AI MCP—runs through `ForgeCommand`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "cmd", rename_all = "snake_case")]
pub enum ForgeCommand {
    SetShadingMode { mode: ShadingMode },
    SetLightingPreset { preset: LightingPreset },
    SetExposure { exposure: f32 },
    SetOverlayFlags {
        show_grid: Option<bool>,
        show_bones: Option<bool>,
        show_soft_nodes: Option<bool>,
        show_com_fulcrum: Option<bool>,
        show_trajectories: Option<bool>,
        show_wireframe_overlay: Option<bool>,
    },
    SetNavPreset { preset: NavPreset },
    SetActiveTool { tool: ViewportTool },
    SetCamera { camera: CameraState },
    SetMotionEnabled { enabled: bool },
    SetClip { clip: MotionClipId },
    SetFrame { frame: u32 },
    SetPaused { paused: bool },
    SetTimeScale { time_scale: f32 },
    SetBodyEnabled { enabled: bool },
    SetBodyPreset { preset_index: usize },
    SetBodyChannel { channel_index: usize, value: f32 },
    SetSoftTissueEnabled { enabled: bool },
    SetSoftTissuePreset { preset: SoftPhysicsPreset },
    SetSoftGravity { gravity_scale: f32 },
    SetSoftCoupling { coupling: f32 },
    SetSoftRegionParam {
        region_index: usize,
        intensity: Option<f32>,
        stiffness_scale: Option<f32>,
        damping_scale: Option<f32>,
        max_disp_scale: Option<f32>,
    },
    SetBoneEulerOverride { bone: String, euler_deg: [f32; 3] },
    ResetBoneOverrides,
    SetHairState { hair: HairState },
    SetClothState { cloth: ClothState },
    SetVtuberState { vtuber: VtuberState },
    SetOpticsState { optics: OpticsState },
    TriggerShockwave { strength: f32 },
    ApplySkinDent {
        world_pos: [f32; 3],
        depth_mm: f32,
        radius_mm: f32,
    },
    ClearSkinDent,
    TriggerNylonSnag {
        uv: [f32; 2],
        severity: f32,
    },
    RepairNylon,
    PinClothVertex {
        world_pos: [f32; 3],
        pull_delta: [f32; 3],
    },
    ReleaseClothPin,
    PushHairWind {
        impulse: [f32; 3],
    },
    LoadActor { actor_id: String },
    LoadExternalMotion { path: Option<String> },
    SetWeaponProp { weapon: Option<String> },
    ReplaceDocument { document: Box<ForgeDocument> },
    Batch { label: String, commands: Vec<ForgeCommand> },
}

impl ForgeCommand {
    pub fn summary(&self) -> String {
        match self {
            ForgeCommand::SetShadingMode { mode } => format!("셰이딩 변경: {mode:?}"),
            ForgeCommand::SetLightingPreset { preset } => format!("조명 변경: {preset:?}"),
            ForgeCommand::SetExposure { exposure } => format!("노출 설정: {exposure:.2}"),
            ForgeCommand::SetOverlayFlags { .. } => "뷰포트 오버레이 토글".to_string(),
            ForgeCommand::SetNavPreset { preset } => format!("조작 방식: {preset:?}"),
            ForgeCommand::SetActiveTool { tool } => format!("도구 전환: {tool:?}"),
            ForgeCommand::SetCamera { .. } => "카메라 이동".to_string(),
            ForgeCommand::SetMotionEnabled { enabled } => format!("모션/IK: {enabled}"),
            ForgeCommand::SetClip { clip } => format!("클립 변경: {}", clip.label_ko()),
            ForgeCommand::SetFrame { frame } => format!("프레임 이동: {frame}"),
            ForgeCommand::SetPaused { paused } => {
                if *paused { "일시정지" } else { "재생" }.to_string()
            }
            ForgeCommand::SetTimeScale { time_scale } => format!("배속: {time_scale:.2}x"),
            ForgeCommand::SetBodyEnabled { enabled } => format!("체형 변형: {enabled}"),
            ForgeCommand::SetBodyPreset { preset_index } => format!(
                "체형 프리셋: {}",
                BODY_PRESET_NAMES.get(*preset_index).copied().unwrap_or("?")
            ),
            ForgeCommand::SetBodyChannel { channel_index, value } => format!(
                "체형 {}: {value:+.2}",
                BODY_CHANNEL_NAMES.get(*channel_index).copied().unwrap_or("?")
            ),
            ForgeCommand::SetSoftTissueEnabled { enabled } => format!("연조직 물리: {enabled}"),
            ForgeCommand::SetSoftTissuePreset { preset } => {
                format!("연조직 프리셋: {}", preset.label_ko())
            }
            ForgeCommand::SetSoftGravity { gravity_scale } => {
                format!("중력 배율: {gravity_scale:.2}")
            }
            ForgeCommand::SetSoftCoupling { coupling } => format!("커플링: {coupling:.2}"),
            ForgeCommand::SetSoftRegionParam { region_index, .. } => format!(
                "부위 파라미터: {}",
                SOFT_REGION_NAMES.get(*region_index).copied().unwrap_or("?")
            ),
            ForgeCommand::SetBoneEulerOverride { bone, .. } => format!("본 포즈 편집: {bone}"),
            ForgeCommand::ResetBoneOverrides => "본 포즈 오프셋 초기화".to_string(),
            ForgeCommand::SetHairState { .. } => "헤어 물리 설정".to_string(),
            ForgeCommand::SetClothState { .. } => "실크/가터/나일론 설정".to_string(),
            ForgeCommand::SetVtuberState { .. } => "VTuber 표정/시선 설정".to_string(),
            ForgeCommand::SetOpticsState { .. } => "2m–2µm 현미경 설정".to_string(),
            ForgeCommand::TriggerShockwave { strength } => format!("전신 충격파 ({strength:.2}x)"),
            ForgeCommand::ApplySkinDent { depth_mm, .. } => format!("피부 압입 ({depth_mm:.1}mm)"),
            ForgeCommand::ClearSkinDent => "피부 압입 해제".to_string(),
            ForgeCommand::TriggerNylonSnag { severity, .. } => {
                format!("나일론 올풀림 발생 ({:.0}%)", severity * 100.0)
            }
            ForgeCommand::RepairNylon => "나일론 스타킹 복구".to_string(),
            ForgeCommand::PinClothVertex { .. } => "의상 핀 당김".to_string(),
            ForgeCommand::ReleaseClothPin => "의상 핀 해제".to_string(),
            ForgeCommand::PushHairWind { .. } => "헤어 돌풍 적용".to_string(),
            ForgeCommand::LoadActor { actor_id } => format!("캐릭터 로드: {actor_id}"),
            ForgeCommand::LoadExternalMotion { path } => format!("외부 모션: {path:?}"),
            ForgeCommand::SetWeaponProp { weapon } => format!("무기 소품: {weapon:?}"),
            ForgeCommand::ReplaceDocument { .. } => "세션 문서 복원".to_string(),
            ForgeCommand::Batch { label, .. } => label.clone(),
        }
    }

    pub fn apply_to(&self, doc: &mut ForgeDocument) -> Result<ApplyEffects, String> {
        let mut fx = ApplyEffects::default();
        match self {
            ForgeCommand::SetShadingMode { mode } => doc.viewport.shading_mode = *mode,
            ForgeCommand::SetLightingPreset { preset } => doc.viewport.lighting_preset = *preset,
            ForgeCommand::SetExposure { exposure } => {
                if !exposure.is_finite() {
                    return Err("non-finite exposure".into());
                }
                doc.viewport.exposure =
                    exposure.clamp(ForgeRanges::MIN_EXPOSURE, ForgeRanges::MAX_EXPOSURE);
            }
            ForgeCommand::SetOverlayFlags {
                show_grid,
                show_bones,
                show_soft_nodes,
                show_com_fulcrum,
                show_trajectories,
                show_wireframe_overlay,
            } => {
                if let Some(v) = show_grid {
                    doc.viewport.show_grid = *v;
                }
                if let Some(v) = show_bones {
                    doc.viewport.show_bones = *v;
                }
                if let Some(v) = show_soft_nodes {
                    doc.viewport.show_soft_nodes = *v;
                }
                if let Some(v) = show_com_fulcrum {
                    doc.viewport.show_com_fulcrum = *v;
                }
                if let Some(v) = show_trajectories {
                    doc.viewport.show_trajectories = *v;
                }
                if let Some(v) = show_wireframe_overlay {
                    doc.viewport.show_wireframe_overlay = *v;
                }
            }
            ForgeCommand::SetNavPreset { preset } => doc.viewport.nav_preset = *preset,
            ForgeCommand::SetActiveTool { tool } => {
                doc.viewport.active_tool = *tool;
            }
            ForgeCommand::SetCamera { camera } => {
                if !ForgeRanges::is_finite_vec3(camera.target)
                    || camera.target.iter().any(|c| c.abs() > 10_000.0)
                    || !camera.yaw_deg.is_finite()
                    || camera.yaw_deg.abs() > 1_000_000.0
                    || !camera.pitch_deg.is_finite()
                    || !camera.radius.is_finite()
                    || !camera.fov_y_deg.is_finite()
                {
                    return Err("non-finite or out-of-range camera state".into());
                }
                doc.camera = CameraState {
                    target: camera.target,
                    yaw_deg: ForgeRanges::normalize_yaw_deg(camera.yaw_deg),
                    pitch_deg: camera.pitch_deg.clamp(
                        ForgeRanges::MIN_CAMERA_PITCH_DEG,
                        ForgeRanges::MAX_CAMERA_PITCH_DEG,
                    ),
                    radius: camera
                        .radius
                        .clamp(ForgeRanges::MIN_CAMERA_RADIUS, ForgeRanges::MAX_CAMERA_RADIUS),
                    fov_y_deg: camera.fov_y_deg.clamp(
                        ForgeRanges::MIN_CAMERA_FOV_DEG,
                        ForgeRanges::MAX_CAMERA_FOV_DEG,
                    ),
                };
                fx.camera_changed = true;
            }
            ForgeCommand::SetMotionEnabled { enabled } => {
                if doc.timeline.motion_enabled != *enabled {
                    doc.timeline.motion_enabled = *enabled;
                    // M09: Clear stale world-space cloth pin & dent on pose discontinuity (undoable via doc!)
                    doc.cloth.cloth_pin = None;
                    doc.cloth.skin_dent = None;
                    fx.cloth_interaction_changed = true;
                    fx.pose_discontinuity = true;
                }
            }
            ForgeCommand::SetClip { clip } => {
                // Switching to a built-in procedural clip clears any active external motion path!
                let ext_was_set = doc.timeline.external_motion_path.take().is_some();
                if ext_was_set {
                    fx.motion_reload_requested = true;
                    fx.pose_discontinuity = true;
                }
                if doc.timeline.clip != *clip {
                    doc.timeline.clip = *clip;
                    fx.pose_discontinuity = true;
                }
                if fx.pose_discontinuity {
                    doc.cloth.cloth_pin = None;
                    doc.cloth.skin_dent = None;
                    fx.cloth_interaction_changed = true;
                }
            }
            ForgeCommand::SetFrame { frame } => {
                doc.timeline.frame = frame % ForgeRanges::TOTAL_FRAMES;
                doc.cloth.cloth_pin = None;
                doc.cloth.skin_dent = None;
                fx.cloth_interaction_changed = true;
                fx.pose_discontinuity = true;
            }
            ForgeCommand::SetPaused { paused } => doc.timeline.paused = *paused,
            ForgeCommand::SetTimeScale { time_scale } => {
                if !time_scale.is_finite() {
                    return Err("non-finite time_scale".into());
                }
                doc.timeline.time_scale =
                    time_scale.clamp(ForgeRanges::MIN_TIME_SCALE, ForgeRanges::MAX_TIME_SCALE);
            }
            ForgeCommand::SetBodyEnabled { enabled } => {
                doc.body.enabled = *enabled;
                fx.body_changed = true;
            }
            ForgeCommand::SetBodyPreset { preset_index } => {
                if *preset_index >= BODY_PRESET_VALUES.len() {
                    return Err("preset_index out of range".into());
                }
                doc.body.preset_index = *preset_index;
                doc.body.channels = BODY_PRESET_VALUES[*preset_index];
                fx.body_changed = true;
            }
            ForgeCommand::SetBodyChannel {
                channel_index,
                value,
            } => {
                if *channel_index >= 14 || !value.is_finite() {
                    return Err("invalid body channel".into());
                }
                doc.body.channels[*channel_index] =
                    value.clamp(ForgeRanges::MIN_BODY_SLIDER, ForgeRanges::MAX_BODY_SLIDER);
                fx.body_changed = true;
            }
            ForgeCommand::SetSoftTissueEnabled { enabled } => {
                doc.soft_tissue.enabled = *enabled;
                fx.pose_discontinuity = true;
                fx.soft_tissue_changed = true;
            }
            ForgeCommand::SetSoftTissuePreset { preset } => {
                doc.soft_tissue.apply_preset(*preset);
                fx.soft_tissue_changed = true;
                if *preset == SoftPhysicsPreset::Off {
                    fx.pose_discontinuity = true;
                }
            }
            ForgeCommand::SetSoftGravity { gravity_scale } => {
                if !gravity_scale.is_finite() {
                    return Err("non-finite gravity_scale".into());
                }
                doc.soft_tissue.gravity_scale = gravity_scale.clamp(
                    ForgeRanges::MIN_GRAVITY_SCALE,
                    ForgeRanges::MAX_GRAVITY_SCALE,
                );
                fx.soft_tissue_changed = true;
            }
            ForgeCommand::SetSoftCoupling { coupling } => {
                if !coupling.is_finite() {
                    return Err("non-finite coupling".into());
                }
                doc.soft_tissue.coupling =
                    coupling.clamp(ForgeRanges::MIN_COUPLING, ForgeRanges::MAX_COUPLING);
                fx.soft_tissue_changed = true;
            }
            ForgeCommand::SetSoftRegionParam {
                region_index,
                intensity,
                stiffness_scale,
                damping_scale,
                max_disp_scale,
            } => {
                if *region_index >= 5 {
                    return Err("region_index out of range".into());
                }
                let r = &mut doc.soft_tissue.regions[*region_index];
                if let Some(v) = intensity {
                    if !v.is_finite() {
                        return Err("non-finite intensity".into());
                    }
                    r.intensity = v.clamp(ForgeRanges::MIN_INTENSITY, ForgeRanges::MAX_INTENSITY);
                }
                if let Some(v) = stiffness_scale {
                    if !v.is_finite() {
                        return Err("non-finite stiffness_scale".into());
                    }
                    r.stiffness_scale =
                        v.clamp(ForgeRanges::MIN_STIFFNESS, ForgeRanges::MAX_STIFFNESS);
                }
                if let Some(v) = damping_scale {
                    if !v.is_finite() {
                        return Err("non-finite damping_scale".into());
                    }
                    r.damping_scale = v.clamp(ForgeRanges::MIN_DAMPING, ForgeRanges::MAX_DAMPING);
                }
                if let Some(v) = max_disp_scale {
                    if !v.is_finite() {
                        return Err("non-finite max_disp_scale".into());
                    }
                    r.max_disp_scale =
                        v.clamp(ForgeRanges::MIN_MAX_DISP, ForgeRanges::MAX_MAX_DISP);
                }
                fx.soft_tissue_changed = true;
            }
            ForgeCommand::SetBoneEulerOverride { bone, euler_deg } => {
                if !ForgeRanges::is_finite_vec3(*euler_deg) {
                    return Err("non-finite bone euler".into());
                }
                doc.bone_overrides.insert(
                    bone.clone(),
                    [
                        euler_deg[0].clamp(-180.0, 180.0),
                        euler_deg[1].clamp(-180.0, 180.0),
                        euler_deg[2].clamp(-180.0, 180.0),
                    ],
                );
                // N02: Clear stale world-space pin & dent when bone pose changes (undoable!)
                if doc.cloth.cloth_pin.is_some() || doc.cloth.skin_dent.is_some() {
                    doc.cloth.cloth_pin = None;
                    doc.cloth.skin_dent = None;
                    fx.cloth_interaction_changed = true;
                }
                fx.pose_discontinuity = true;
            }
            ForgeCommand::ResetBoneOverrides => {
                doc.bone_overrides.clear();
                if doc.cloth.cloth_pin.is_some() || doc.cloth.skin_dent.is_some() {
                    doc.cloth.cloth_pin = None;
                    doc.cloth.skin_dent = None;
                    fx.cloth_interaction_changed = true;
                }
                fx.pose_discontinuity = true;
            }
            ForgeCommand::SetHairState { hair } => {
                if !ForgeRanges::is_finite_vec3(hair.wind_dir)
                    || !ForgeRanges::is_finite_in_range(hair.wind_strength, 0.0, 10.0)
                    || !ForgeRanges::is_finite_in_range(hair.gust, 0.0, 2.5)
                {
                    return Err("invalid hair state".into());
                }
                doc.hair = hair.clone();
            }
            ForgeCommand::SetClothState { cloth } => {
                if !ForgeRanges::is_finite_in_range(cloth.garter_tension, 0.0, 2.5)
                    || !ForgeRanges::is_finite_in_range(cloth.denier, 8.0, 120.0)
                {
                    return Err("invalid cloth state".into());
                }
                doc.cloth = cloth.clone();
                fx.cloth_interaction_changed = true;
                if doc.cloth.enabled
                    && doc
                        .cloth
                        .cloth_pin
                        .as_ref()
                        .is_some_and(|p| p.panel_index.is_none() || p.vertex_index.is_none())
                {
                    fx.pin_validation_requested = true;
                }
            }
            ForgeCommand::SetVtuberState { vtuber } => {
                if vtuber.expression.len() > 64
                    || !ForgeRanges::is_finite_in_range(vtuber.expr_strength, 0.0, 1.0)
                    || vtuber.vowel_index.is_some_and(|v| v > 4)
                    || !ForgeRanges::is_finite_in_range(vtuber.lip_volume, 0.0, 1.5)
                    || !ForgeRanges::is_finite_in_range(vtuber.gaze_xy[0], -1.0, 1.0)
                    || !ForgeRanges::is_finite_in_range(vtuber.gaze_xy[1], -1.0, 1.0)
                {
                    return Err("invalid vtuber state".into());
                }
                doc.vtuber = vtuber.clone();
                fx.vtuber_changed = true;
            }
            ForgeCommand::SetOpticsState { optics } => {
                if !optics.span_mm.is_finite()
                    || !optics.split_x.is_finite()
                    || optics.split_mode > 3
                    || !ForgeRanges::is_finite_in_range(
                        optics.yaw_rad,
                        -std::f32::consts::PI,
                        std::f32::consts::PI,
                    )
                    || !ForgeRanges::is_finite_in_range(optics.pitch_rad, -1.4, 1.4)
                    || !optics
                        .pan_mm
                        .iter()
                        .all(|&v| v.is_finite() && (-500.0..=500.0).contains(&v))
                    || !ForgeRanges::is_finite_in_range(optics.lamp_deg, -180.0, 180.0)
                    || !ForgeRanges::is_finite_in_range(optics.exposure, -2.0, 2.0)
                    || !ForgeRanges::is_finite_in_range(optics.pressure, 0.0, 1.0)
                {
                    return Err("invalid optics state".into());
                }
                let mut o = optics.clone();
                o.span_mm = o
                    .span_mm
                    .clamp(ForgeRanges::MIN_OPTICS_SPAN_MM, ForgeRanges::MAX_OPTICS_SPAN_MM);
                o.split_x = o.split_x.clamp(0.0, 1.0);
                doc.optics = o;
            }
            ForgeCommand::TriggerShockwave { strength } => {
                if !strength.is_finite() {
                    return Err("non-finite shockwave strength".into());
                }
                let clamped = strength.clamp(0.0, ForgeRanges::MAX_SHOCKWAVE_STRENGTH);
                fx.impulses
                    .push(TransientImpulse::Shockwave { strength: clamped });
            }
            ForgeCommand::ApplySkinDent {
                world_pos,
                depth_mm,
                radius_mm,
            } => {
                if !ForgeRanges::is_finite_vec3(*world_pos)
                    || !depth_mm.is_finite()
                    || !radius_mm.is_finite()
                {
                    return Err("non-finite skin dent parameters".into());
                }
                let d = depth_mm.clamp(0.0, 18.0);
                let r = radius_mm.clamp(6.0, 80.0);
                // H01 + M01: Persist in document in exact command order for full Undo/Redo & Batch fidelity!
                doc.cloth.skin_dent = if d > 0.05 {
                    Some(SkinDentSpec {
                        world_pos: *world_pos,
                        depth_mm: d,
                        radius_mm: r,
                    })
                } else {
                    None
                };
                fx.cloth_interaction_changed = true;
            }
            ForgeCommand::ClearSkinDent => {
                doc.cloth.skin_dent = None;
                fx.cloth_interaction_changed = true;
            }
            ForgeCommand::TriggerNylonSnag { uv, severity } => {
                if !uv[0].is_finite() || !uv[1].is_finite() || !severity.is_finite() {
                    return Err("non-finite nylon snag parameters".into());
                }
                if doc.cloth.nylon_snags.len() >= 64 {
                    return Err("maximum 64 nylon snags reached; repair before adding more".into());
                }
                doc.cloth.nylon_snags.push(NylonSnagSpec {
                    uv: [uv[0].clamp(0.0, 1.0), uv[1].clamp(0.05, 0.95)],
                    severity: severity.clamp(0.15, 1.0),
                });
                fx.cloth_interaction_changed = true;
            }
            ForgeCommand::RepairNylon => {
                doc.cloth.nylon_snags.clear();
                fx.cloth_interaction_changed = true;
            }
            ForgeCommand::PinClothVertex {
                world_pos,
                pull_delta,
            } => {
                if !ForgeRanges::is_finite_vec3(*world_pos)
                    || !ForgeRanges::is_finite_vec3(*pull_delta)
                {
                    return Err("non-finite cloth pin parameters".into());
                }
                if !doc.cloth.enabled {
                    return Err("cannot pin cloth vertex while silk cloth simulation is disabled".into());
                }
                doc.cloth.cloth_pin = Some(ClothPinSpec {
                    world_pos: *world_pos,
                    pull_delta: [
                        pull_delta[0].clamp(-0.6, 0.6),
                        pull_delta[1].clamp(-0.6, 0.6),
                        pull_delta[2].clamp(-0.6, 0.6),
                    ],
                    panel_index: None,
                    vertex_index: None,
                });
                fx.cloth_interaction_changed = true;
                fx.pin_validation_requested = true;
            }
            ForgeCommand::ReleaseClothPin => {
                doc.cloth.cloth_pin = None;
                fx.cloth_interaction_changed = true;
            }
            ForgeCommand::PushHairWind { impulse } => {
                if !ForgeRanges::is_finite_vec3(*impulse) {
                    return Err("non-finite hair wind impulse".into());
                }
                fx.impulses.push(TransientImpulse::HairWind {
                    impulse: [
                        impulse[0].clamp(-8.0, 8.0),
                        impulse[1].clamp(-8.0, 8.0),
                        impulse[2].clamp(-8.0, 8.0),
                    ],
                });
            }
            ForgeCommand::LoadActor { actor_id } => {
                if actor_id.trim().is_empty() {
                    return Err("empty actor_id".into());
                }
                doc.actor_id = actor_id.clone();
                doc.cloth.cloth_pin = None;
                doc.cloth.skin_dent = None;
                doc.cloth.nylon_snags.clear();
                fx.cloth_interaction_changed = true;
                fx.actor_reload_requested = true;
                fx.pose_discontinuity = true;
            }
            ForgeCommand::LoadExternalMotion { path } => {
                doc.timeline.external_motion_path = path.clone();
                // N02: Clear stale world-space pin & dent when loading external motion (undoable!)
                if doc.cloth.cloth_pin.is_some() || doc.cloth.skin_dent.is_some() {
                    doc.cloth.cloth_pin = None;
                    doc.cloth.skin_dent = None;
                    fx.cloth_interaction_changed = true;
                }
                fx.motion_reload_requested = true;
                fx.pose_discontinuity = true;
            }
            ForgeCommand::SetWeaponProp { weapon } => {
                if let Some(w) = weapon {
                    if w.is_empty()
                        || w.len() > 64
                        || !w
                            .chars()
                            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
                    {
                        return Err("invalid weapon_prop identifier".into());
                    }
                }
                doc.timeline.weapon_prop = weapon.clone();
                fx.weapon_reload_requested = true;
            }
            ForgeCommand::ReplaceDocument { document } => {
                document.validate().map_err(|e| e.to_string())?;
                let actor_changed = doc.actor_id != document.actor_id;
                let motion_changed =
                    doc.timeline.external_motion_path != document.timeline.external_motion_path;
                let weapon_changed = doc.timeline.weapon_prop != document.timeline.weapon_prop;
                *doc = (**document).clone();
                fx.pose_discontinuity = true;
                fx.body_changed = true;
                fx.vtuber_changed = true;
                fx.camera_changed = true;
                fx.cloth_interaction_changed = true;
                if doc.cloth.enabled
                    && doc
                        .cloth
                        .cloth_pin
                        .as_ref()
                        .is_some_and(|p| p.panel_index.is_none() || p.vertex_index.is_none())
                {
                    fx.pin_validation_requested = true;
                }
                fx.actor_reload_requested = actor_changed;
                fx.motion_reload_requested = motion_changed;
                fx.weapon_reload_requested = weapon_changed;
            }
            ForgeCommand::Batch { commands, .. } => {
                let mut candidate = doc.clone();
                for c in commands {
                    let sub = c.apply_to(&mut candidate)?;
                    fx.merge(sub);
                }
                *doc = candidate;
            }
        }
        Ok(fx)
    }
}

struct HistoryFrame {
    before: ForgeDocument,
    after: ForgeDocument,
    summary: String,
}

/// Shared Undo/Redo CommandStack covering BOTH Human UI and AI MCP actions.
pub struct CommandStack {
    undo_stack: VecDeque<HistoryFrame>,
    redo_stack: Vec<HistoryFrame>,
    action_log: VecDeque<ActionLogEntry>,
    max_history: usize,
    next_seq: u64,
}

impl Default for CommandStack {
    fn default() -> Self {
        Self::new(128)
    }
}

impl CommandStack {
    pub fn new(max_history: usize) -> Self {
        Self {
            undo_stack: VecDeque::with_capacity(max_history),
            redo_stack: Vec::new(),
            action_log: VecDeque::with_capacity(256),
            max_history: max_history.max(16),
            next_seq: 1,
        }
    }

    /// Previews a command on a cloned candidate document (strictly transactional: zero partial mutation on error!).
    pub fn preview_command(
        doc: &ForgeDocument,
        cmd: &ForgeCommand,
    ) -> Result<(ForgeDocument, ApplyEffects), String> {
        let mut candidate = doc.clone();
        let fx = cmd.apply_to(&mut candidate)?;
        candidate.validate().map_err(|e| e.to_string())?;
        Ok((candidate, fx))
    }

    /// Commits a pre-validated candidate document onto the shared Undo/Redo history stack.
    pub fn commit_candidate(
        &mut self,
        doc: &mut ForgeDocument,
        candidate: ForgeDocument,
        summary: String,
        source: ActionSource,
    ) {
        let before = std::mem::replace(doc, candidate);
        if *doc != before {
            self.redo_stack.clear();
            if self.undo_stack.len() >= self.max_history {
                self.undo_stack.pop_front();
            }
            self.undo_stack.push_back(HistoryFrame {
                before,
                after: doc.clone(),
                summary: summary.clone(),
            });
        }
        self.push_log(source, summary);
    }

    pub fn execute(
        &mut self,
        doc: &mut ForgeDocument,
        cmd: ForgeCommand,
        source: ActionSource,
    ) -> Result<ApplyEffects, String> {
        let (candidate, fx) = Self::preview_command(doc, &cmd)?;
        self.commit_candidate(doc, candidate, cmd.summary(), source);
        Ok(fx)
    }

    pub fn peek_undo_doc(&self) -> Option<&ForgeDocument> {
        self.undo_stack.back().map(|f| &f.before)
    }

    pub fn peek_redo_doc(&self) -> Option<&ForgeDocument> {
        self.redo_stack.last().map(|f| &f.after)
    }

    pub fn undo(&mut self, doc: &mut ForgeDocument) -> Option<ApplyEffects> {
        let frame = self.undo_stack.pop_back()?;
        let actor_changed = doc.actor_id != frame.before.actor_id;
        let motion_changed =
            doc.timeline.external_motion_path != frame.before.timeline.external_motion_path;
        let weapon_changed = doc.timeline.weapon_prop != frame.before.timeline.weapon_prop;
        *doc = frame.before.clone();
        self.push_log(ActionSource::System, format!("실행 취소: {}", frame.summary));
        self.redo_stack.push(frame);
        Some(ApplyEffects {
            pose_discontinuity: true,
            body_changed: true,
            vtuber_changed: true,
            camera_changed: true,
            cloth_interaction_changed: true,
            actor_reload_requested: actor_changed,
            motion_reload_requested: motion_changed,
            weapon_reload_requested: weapon_changed,
            ..Default::default()
        })
    }

    pub fn redo(&mut self, doc: &mut ForgeDocument) -> Option<ApplyEffects> {
        let frame = self.redo_stack.pop()?;
        let actor_changed = doc.actor_id != frame.after.actor_id;
        let motion_changed =
            doc.timeline.external_motion_path != frame.after.timeline.external_motion_path;
        let weapon_changed = doc.timeline.weapon_prop != frame.after.timeline.weapon_prop;
        *doc = frame.after.clone();
        self.push_log(ActionSource::System, format!("다시 실행: {}", frame.summary));
        self.undo_stack.push_back(frame);
        Some(ApplyEffects {
            pose_discontinuity: true,
            body_changed: true,
            vtuber_changed: true,
            camera_changed: true,
            cloth_interaction_changed: true,
            actor_reload_requested: actor_changed,
            motion_reload_requested: motion_changed,
            weapon_reload_requested: weapon_changed,
            ..Default::default()
        })
    }

    pub fn can_undo(&self) -> bool {
        !self.undo_stack.is_empty()
    }

    pub fn can_redo(&self) -> bool {
        !self.redo_stack.is_empty()
    }

    pub fn undo_len(&self) -> usize {
        self.undo_stack.len()
    }

    pub fn redo_len(&self) -> usize {
        self.redo_stack.len()
    }

    pub fn action_log(&self) -> &VecDeque<ActionLogEntry> {
        &self.action_log
    }

    pub fn last_entry(&self) -> Option<&ActionLogEntry> {
        self.action_log.back()
    }

    fn push_log(&mut self, source: ActionSource, summary: String) {
        if self.action_log.len() >= 200 {
            self.action_log.pop_front();
        }
        let seq = self.next_seq;
        self.next_seq += 1;
        self.action_log.push_back(ActionLogEntry {
            seq,
            source,
            summary,
        });
    }
}
