use crate::ranges::ForgeRanges;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::io::Write;
use std::path::Path;
use thiserror::Error;

pub const BODY_CHANNEL_NAMES: [&str; 14] = [
    "Breast_Size",
    "Breast_Gravity",
    "Breast_Spacing",
    "Breast_UpperFull",
    "Waist_Width",
    "Belly_Fullness",
    "Hip_Width",
    "Glute_Fullness",
    "Glute_Lift",
    "Mons_Fullness",
    "Thigh_Thickness",
    "Thigh_Gap",
    "Shoulder_Width",
    "Calf_Thickness",
];

pub const BODY_CHANNEL_LABELS_KO: [&str; 14] = [
    "가슴 볼륨",
    "가슴 중력 처짐",
    "가슴 간격",
    "상부 볼륨",
    "허리 너비",
    "복부 볼륨",
    "골반 너비",
    "둔부 볼륨",
    "둔부 리프트",
    "하복부 윤곽",
    "허벅지 두께",
    "허벅지 간격",
    "어깨 너비",
    "종아리 두께",
];

pub const BODY_PRESET_NAMES: [&str; 5] = [
    "Alet 원본 (0%)",
    "슬림 · 아담",
    "글래머 · 커비",
    "애슬레틱",
    "실버 팰리스",
];

pub const BODY_PRESET_VALUES: [[f32; 14]; 5] = [
    [0.0; 14],
    [
        -0.6, -0.1, 0.05, -0.3, -0.45, -0.35, -0.25, -0.35, 0.1, -0.1, -0.35, 0.25, -0.2, -0.25,
    ],
    [
        0.75, 0.25, -0.15, 0.45, -0.25, 0.15, 0.5, 0.55, 0.2, 0.15, 0.35, -0.1, 0.0, 0.1,
    ],
    [
        -0.05, -0.3, 0.0, 0.1, -0.25, -0.45, 0.1, 0.25, 0.4, 0.0, 0.35, 0.05, 0.35, 0.35,
    ],
    [
        0.35, -0.12, -0.1, 0.25, -0.35, -0.15, 0.25, 0.25, 0.22, 0.0, 0.1, 0.1, -0.05, 0.0,
    ],
];

pub const SOFT_REGION_NAMES: [&str; 5] = ["breast", "butt", "belly", "thigh", "arm"];
pub const SOFT_REGION_LABELS_KO: [&str; 5] = [
    "가슴 (8본 파동)",
    "둔부 (4본 파동)",
    "복부 (2본)",
    "허벅지 (4본)",
    "팔뚝 (2본)",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum ShadingMode {
    StandardPbr,
    EndfieldNpr,
    SilverPalace,
    FemHeatmap,
    SolidClay,
    Wireframe,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum LightingPreset {
    Studio3Point,
    RimDramatic,
    SoftDaylight,
    LabNeutral,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum NavPreset {
    Unity,
    Blender,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum ViewportTool {
    Select,
    Poke,
    SkinDent,
    ClothPin,
    HairWind,
    BonePose,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum MotionClipId {
    IdleBreath,
    Jogging,
    JumpLand,
    HipWhip,
    DeepSquat,
    FullShowcase,
    ImpulseStress,
}

impl MotionClipId {
    pub const ALL: [MotionClipId; 7] = [
        MotionClipId::FullShowcase,
        MotionClipId::IdleBreath,
        MotionClipId::Jogging,
        MotionClipId::JumpLand,
        MotionClipId::HipWhip,
        MotionClipId::DeepSquat,
        MotionClipId::ImpulseStress,
    ];

    pub fn label_ko(self) -> &'static str {
        match self {
            MotionClipId::IdleBreath => "호흡",
            MotionClipId::Jogging => "조깅",
            MotionClipId::JumpLand => "점프",
            MotionClipId::HipWhip => "힙스웨이",
            MotionClipId::DeepSquat => "스쿼트",
            MotionClipId::FullShowcase => "쇼케이스",
            MotionClipId::ImpulseStress => "충격파",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum SoftPhysicsPreset {
    Off,
    Realistic,
    Soft,
    Extreme,
    JellyOverdrive,
}

impl SoftPhysicsPreset {
    pub fn label_ko(self) -> &'static str {
        match self {
            SoftPhysicsPreset::Off => "끄기",
            SoftPhysicsPreset::Realistic => "리얼",
            SoftPhysicsPreset::Soft => "소프트",
            SoftPhysicsPreset::Extreme => "익스트림",
            SoftPhysicsPreset::JellyOverdrive => "젤리 극한",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum HairPreset {
    Standard,
    Silky,
    Heavy,
    Bouncy,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum TextileKind {
    Jacquard,
    Chantilly,
    Velvet,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum SpecimenKind {
    Skin,
    Cloth,
    Carpet,
    Hair,
    Iris,
}

impl SpecimenKind {
    pub const ALL: [SpecimenKind; 5] = [
        SpecimenKind::Skin,
        SpecimenKind::Cloth,
        SpecimenKind::Carpet,
        SpecimenKind::Hair,
        SpecimenKind::Iris,
    ];
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ViewportSettings {
    pub shading_mode: ShadingMode,
    pub lighting_preset: LightingPreset,
    pub exposure: f32,
    pub show_grid: bool,
    pub show_bones: bool,
    pub show_soft_nodes: bool,
    pub show_com_fulcrum: bool,
    pub show_trajectories: bool,
    pub show_wireframe_overlay: bool,
    pub nav_preset: NavPreset,
    pub active_tool: ViewportTool,
}

impl Default for ViewportSettings {
    fn default() -> Self {
        Self {
            shading_mode: ShadingMode::StandardPbr,
            lighting_preset: LightingPreset::Studio3Point,
            exposure: 1.08,
            show_grid: true,
            show_bones: false,
            show_soft_nodes: false,
            show_com_fulcrum: false,
            show_trajectories: false,
            show_wireframe_overlay: false,
            nav_preset: NavPreset::Unity,
            active_tool: ViewportTool::Poke,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CameraState {
    pub target: [f32; 3],
    pub yaw_deg: f32,
    pub pitch_deg: f32,
    pub radius: f32,
    pub fov_y_deg: f32,
}

impl Default for CameraState {
    fn default() -> Self {
        Self {
            target: [0.0, 0.92, 0.0],
            yaw_deg: 0.0,
            pitch_deg: 8.0,
            radius: 2.35,
            fov_y_deg: 36.0,
        }
    }
}

fn default_one_f32() -> f32 {
    1.0
}

fn default_half_f32() -> f32 {
    0.5
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TimelineState {
    pub motion_enabled: bool,
    pub clip: MotionClipId,
    pub frame: u32,
    pub time_scale: f32,
    pub paused: bool,
    pub external_motion_path: Option<String>,
    #[serde(default)]
    pub weapon_prop: Option<String>,
}

impl Default for TimelineState {
    fn default() -> Self {
        Self {
            motion_enabled: true,
            clip: MotionClipId::FullShowcase,
            frame: 0,
            time_scale: 1.0,
            paused: false,
            external_motion_path: None,
            weapon_prop: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BodyState {
    pub enabled: bool,
    pub preset_index: usize,
    pub channels: [f32; 14],
}

impl Default for BodyState {
    fn default() -> Self {
        Self {
            enabled: true,
            preset_index: 0,
            channels: [0.0; 14],
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SoftRegionParams {
    pub intensity: f32,
    pub stiffness_scale: f32,
    pub damping_scale: f32,
    pub max_disp_scale: f32,
}

impl Default for SoftRegionParams {
    fn default() -> Self {
        Self {
            intensity: 1.0,
            stiffness_scale: 0.82,
            damping_scale: 0.72,
            max_disp_scale: 1.32,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SoftTissueState {
    pub enabled: bool,
    pub preset: SoftPhysicsPreset,
    pub gravity_scale: f32,
    pub coupling: f32,
    pub regions: [SoftRegionParams; 5],
}

impl SoftTissueState {
    pub fn apply_preset(&mut self, preset: SoftPhysicsPreset) {
        self.preset = preset;
        let (f, d, m, g, intensity) = match preset {
            SoftPhysicsPreset::Off => (1.0, 1.0, 0.0, 0.0, 0.0),
            SoftPhysicsPreset::Realistic => (1.12, 1.25, 0.72, 0.80, 1.0),
            SoftPhysicsPreset::Soft => (0.94, 0.92, 1.05, 1.00, 1.0),
            SoftPhysicsPreset::Extreme => (0.82, 0.72, 1.32, 1.15, 1.0),
            SoftPhysicsPreset::JellyOverdrive => (0.68, 0.52, 1.65, 1.35, 1.0),
        };
        self.gravity_scale = g;
        for r in &mut self.regions {
            r.stiffness_scale = f;
            r.damping_scale = d;
            r.max_disp_scale = m;
            r.intensity = intensity;
        }
    }
}

impl Default for SoftTissueState {
    fn default() -> Self {
        let mut s = Self {
            enabled: true,
            preset: SoftPhysicsPreset::Extreme,
            gravity_scale: 1.15,
            coupling: 0.34,
            regions: std::array::from_fn(|_| SoftRegionParams::default()),
        };
        s.apply_preset(SoftPhysicsPreset::Extreme);
        s
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct HairState {
    pub enabled: bool,
    pub preset: HairPreset,
    pub wind_dir: [f32; 3],
    pub wind_strength: f32,
    pub gust: f32,
}

impl Default for HairState {
    fn default() -> Self {
        Self {
            enabled: true,
            preset: HairPreset::Standard,
            wind_dir: [1.0, 0.0, 0.2],
            wind_strength: 0.35,
            gust: 0.45,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SkinDentSpec {
    pub world_pos: [f32; 3],
    pub depth_mm: f32,
    pub radius_mm: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct NylonSnagSpec {
    pub uv: [f32; 2],
    pub severity: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ClothPinSpec {
    pub world_pos: [f32; 3],
    pub pull_delta: [f32; 3],
    #[serde(default)]
    pub panel_index: Option<usize>,
    #[serde(default)]
    pub vertex_index: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ClothState {
    pub enabled: bool,
    pub textile: TextileKind,
    pub garter_tension: f32,
    pub denier: f32,
    #[serde(default)]
    pub nylon_enabled: bool,
    #[serde(default)]
    pub skin_dent: Option<SkinDentSpec>,
    #[serde(default)]
    pub nylon_snags: Vec<NylonSnagSpec>,
    #[serde(default)]
    pub cloth_pin: Option<ClothPinSpec>,
}

impl Default for ClothState {
    fn default() -> Self {
        Self {
            enabled: false,
            textile: TextileKind::Jacquard,
            garter_tension: 1.0,
            denier: 42.0,
            nylon_enabled: false,
            skin_dent: None,
            nylon_snags: Vec::new(),
            cloth_pin: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct VtuberState {
    pub expression: String,
    #[serde(default = "default_one_f32")]
    pub expr_strength: f32,
    pub vowel_auto: bool,
    #[serde(default)]
    pub vowel_index: Option<u8>,
    #[serde(default = "default_one_f32")]
    pub lip_volume: f32,
    #[serde(default = "default_true")]
    pub auto_blink: bool,
    pub gaze_xy: [f32; 2],
}

impl Default for VtuberState {
    fn default() -> Self {
        Self {
            expression: "neutral".to_string(),
            expr_strength: 1.0,
            vowel_auto: false,
            vowel_index: None,
            lip_volume: 1.0,
            auto_blink: true,
            gaze_xy: [0.0, 0.0],
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OpticsState {
    pub enabled: bool,
    pub specimen: SpecimenKind,
    pub span_mm: f64,
    pub split_mode: u32,
    pub split_x: f32,
    #[serde(default)]
    pub yaw_rad: f32,
    #[serde(default)]
    pub pitch_rad: f32,
    #[serde(default)]
    pub pan_mm: [f64; 3],
    #[serde(default)]
    pub lamp_deg: f32,
    #[serde(default)]
    pub exposure: f32,
    #[serde(default = "default_half_f32")]
    pub pressure: f32,
}

impl Default for OpticsState {
    fn default() -> Self {
        Self {
            enabled: false,
            specimen: SpecimenKind::Skin,
            span_mm: 24.0,
            split_mode: 0,
            split_x: 0.5,
            yaw_rad: 0.0,
            pitch_rad: 0.0,
            pan_mm: [0.0, 0.0, 0.0],
            lamp_deg: 0.0,
            exposure: 0.0,
            pressure: 0.5,
        }
    }
}

/// Configuration for an external MCP server stored EXCLUSIVELY in the local trusted host registry
/// (`trusted_mcp_hosts.json`), NEVER loaded from untrusted `.forge.json` session documents!
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ExternalMcpConfig {
    pub name: String,
    pub transport: ExternalMcpTransport,
    pub command: String,
    pub args: Vec<String>,
    pub endpoint_url: Option<String>,
    pub enabled: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum ExternalMcpTransport {
    Stdio,
    StreamableHttp,
}

/// Local user-trusted registry of external MCP executables (completely decoupled from `.forge.json` sessions).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TrustedMcpRegistry {
    pub schema_version: u32,
    pub servers: Vec<ExternalMcpConfig>,
}

impl Default for TrustedMcpRegistry {
    fn default() -> Self {
        Self {
            schema_version: 1,
            servers: vec![ExternalMcpConfig {
                name: "tripo3d".to_string(),
                transport: ExternalMcpTransport::Stdio,
                command: "uvx".to_string(),
                args: vec!["tripo-mcp".to_string()],
                endpoint_url: None,
                enabled: false,
            }],
        }
    }
}

impl TrustedMcpRegistry {
    pub fn load_or_default(path: &Path) -> Self {
        if !path.exists() {
            return Self::default();
        }
        fs::read_to_string(path)
            .ok()
            .and_then(|raw| {
                verify_no_duplicate_json_keys(&raw).ok()?;
                serde_json::from_str::<Self>(&raw).ok()
            })
            .unwrap_or_default()
    }

    pub fn save_atomic(&self, path: &Path) -> Result<(), DocumentError> {
        let json = serde_json::to_string_pretty(self)?;
        write_atomic_file(path, json.as_bytes())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ForgeDocument {
    pub schema_version: u32,
    pub actor_id: String,
    pub viewport: ViewportSettings,
    pub camera: CameraState,
    pub timeline: TimelineState,
    pub body: BodyState,
    pub soft_tissue: SoftTissueState,
    pub hair: HairState,
    pub cloth: ClothState,
    pub vtuber: VtuberState,
    pub optics: OpticsState,
    pub bone_overrides: BTreeMap<String, [f32; 3]>,
}

impl Default for ForgeDocument {
    fn default() -> Self {
        Self {
            schema_version: ForgeRanges::SCHEMA_VERSION,
            actor_id: "alet_default".to_string(),
            viewport: ViewportSettings::default(),
            camera: CameraState::default(),
            timeline: TimelineState::default(),
            body: BodyState::default(),
            soft_tissue: SoftTissueState::default(),
            hair: HairState::default(),
            cloth: ClothState::default(),
            vtuber: VtuberState::default(),
            optics: OpticsState::default(),
            bone_overrides: BTreeMap::new(),
        }
    }
}

#[derive(Debug, Error)]
pub enum DocumentError {
    #[error("JSON syntax error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("Duplicate JSON key rejected at {path}: '{key}'")]
    DuplicateKey { path: String, key: String },
    #[error("Validation error: {0}")]
    Validation(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

impl ForgeDocument {
    pub fn validate(&self) -> Result<(), DocumentError> {
        if self.schema_version != ForgeRanges::SCHEMA_VERSION {
            return Err(DocumentError::Validation(format!(
                "unsupported schema_version {}",
                self.schema_version
            )));
        }
        if self.actor_id.trim().is_empty() {
            return Err(DocumentError::Validation("actor_id is empty".into()));
        }
        if !ForgeRanges::is_finite_in_range(
            self.viewport.exposure,
            ForgeRanges::MIN_EXPOSURE,
            ForgeRanges::MAX_EXPOSURE,
        ) {
            return Err(DocumentError::Validation("viewport.exposure out of range".into()));
        }
        if !ForgeRanges::is_finite_vec3(self.camera.target)
            || self.camera.target.iter().any(|c| c.abs() > 10_000.0)
        {
            return Err(DocumentError::Validation(
                "camera.target non-finite or out of range [-10000, 10000]".into(),
            ));
        }
        if !self.camera.yaw_deg.is_finite() || self.camera.yaw_deg.abs() > 1_000_000.0 {
            return Err(DocumentError::Validation(
                "camera.yaw_deg non-finite or out of range [-1e6, 1e6]".into(),
            ));
        }
        if !ForgeRanges::is_finite_in_range(
            self.camera.pitch_deg,
            ForgeRanges::MIN_CAMERA_PITCH_DEG,
            ForgeRanges::MAX_CAMERA_PITCH_DEG,
        ) {
            return Err(DocumentError::Validation("camera.pitch_deg out of range".into()));
        }
        if !ForgeRanges::is_finite_in_range(
            self.camera.radius,
            ForgeRanges::MIN_CAMERA_RADIUS,
            ForgeRanges::MAX_CAMERA_RADIUS,
        ) {
            return Err(DocumentError::Validation("camera.radius out of range".into()));
        }
        if !ForgeRanges::is_finite_in_range(
            self.camera.fov_y_deg,
            ForgeRanges::MIN_CAMERA_FOV_DEG,
            ForgeRanges::MAX_CAMERA_FOV_DEG,
        ) {
            return Err(DocumentError::Validation("camera.fov_y_deg out of range".into()));
        }
        if self.timeline.frame >= ForgeRanges::TOTAL_FRAMES {
            return Err(DocumentError::Validation("timeline.frame out of range".into()));
        }
        if !ForgeRanges::is_finite_in_range(
            self.timeline.time_scale,
            ForgeRanges::MIN_TIME_SCALE,
            ForgeRanges::MAX_TIME_SCALE,
        ) {
            return Err(DocumentError::Validation("timeline.time_scale out of range".into()));
        }
        if self.body.preset_index >= BODY_PRESET_NAMES.len() {
            return Err(DocumentError::Validation("body.preset_index out of range".into()));
        }
        for (i, &v) in self.body.channels.iter().enumerate() {
            if !ForgeRanges::is_finite_in_range(
                v,
                ForgeRanges::MIN_BODY_SLIDER,
                ForgeRanges::MAX_BODY_SLIDER,
            ) {
                return Err(DocumentError::Validation(format!(
                    "body.channels[{i}] out of range"
                )));
            }
        }
        if !ForgeRanges::is_finite_in_range(
            self.soft_tissue.gravity_scale,
            ForgeRanges::MIN_GRAVITY_SCALE,
            ForgeRanges::MAX_GRAVITY_SCALE,
        ) {
            return Err(DocumentError::Validation(
                "soft_tissue.gravity_scale out of range".into(),
            ));
        }
        if !ForgeRanges::is_finite_in_range(
            self.soft_tissue.coupling,
            ForgeRanges::MIN_COUPLING,
            ForgeRanges::MAX_COUPLING,
        ) {
            return Err(DocumentError::Validation(
                "soft_tissue.coupling out of range".into(),
            ));
        }
        for (i, r) in self.soft_tissue.regions.iter().enumerate() {
            if !ForgeRanges::is_finite_in_range(
                r.intensity,
                ForgeRanges::MIN_INTENSITY,
                ForgeRanges::MAX_INTENSITY,
            ) || !ForgeRanges::is_finite_in_range(
                r.stiffness_scale,
                ForgeRanges::MIN_STIFFNESS,
                ForgeRanges::MAX_STIFFNESS,
            ) || !ForgeRanges::is_finite_in_range(
                r.damping_scale,
                ForgeRanges::MIN_DAMPING,
                ForgeRanges::MAX_DAMPING,
            ) || !ForgeRanges::is_finite_in_range(
                r.max_disp_scale,
                ForgeRanges::MIN_MAX_DISP,
                ForgeRanges::MAX_MAX_DISP,
            ) {
                return Err(DocumentError::Validation(format!(
                    "soft_tissue.regions[{i}] out of range"
                )));
            }
        }
        if !ForgeRanges::is_finite_vec3(self.hair.wind_dir) {
            return Err(DocumentError::Validation("hair.wind_dir non-finite".into()));
        }
        if !ForgeRanges::is_finite_in_range(self.hair.wind_strength, 0.0, 10.0) {
            return Err(DocumentError::Validation("hair.wind_strength out of range".into()));
        }
        if !ForgeRanges::is_finite_in_range(self.hair.gust, 0.0, 2.5) {
            return Err(DocumentError::Validation("hair.gust out of range".into()));
        }
        if !ForgeRanges::is_finite_in_range(self.cloth.garter_tension, 0.0, 2.5) {
            return Err(DocumentError::Validation("cloth.garter_tension out of range".into()));
        }
        if !ForgeRanges::is_finite_in_range(self.cloth.denier, 8.0, 120.0) {
            return Err(DocumentError::Validation("cloth.denier out of range".into()));
        }
        if let Some(d) = &self.cloth.skin_dent {
            if !ForgeRanges::is_finite_vec3(d.world_pos)
                || !ForgeRanges::is_finite_in_range(d.depth_mm, 0.0, 18.0)
                || !ForgeRanges::is_finite_in_range(d.radius_mm, 6.0, 80.0)
            {
                return Err(DocumentError::Validation("cloth.skin_dent out of range".into()));
            }
        }
        if self.cloth.nylon_snags.len() > 64 {
            return Err(DocumentError::Validation("cloth.nylon_snags exceeds max 64".into()));
        }
        for (i, s) in self.cloth.nylon_snags.iter().enumerate() {
            if !ForgeRanges::is_finite_in_range(s.uv[0], 0.0, 1.0)
                || !ForgeRanges::is_finite_in_range(s.uv[1], 0.0, 1.0)
                || !ForgeRanges::is_finite_in_range(s.severity, 0.15, 1.0)
            {
                return Err(DocumentError::Validation(format!(
                    "cloth.nylon_snags[{i}] out of range"
                )));
            }
        }
        if let Some(p) = &self.cloth.cloth_pin {
            if !ForgeRanges::is_finite_vec3(p.world_pos)
                || !ForgeRanges::is_finite_vec3(p.pull_delta)
                || p.pull_delta.iter().any(|&v| !(-0.6..=0.6).contains(&v))
            {
                return Err(DocumentError::Validation("cloth.cloth_pin out of range".into()));
            }
        }
        if let Some(w) = &self.timeline.weapon_prop {
            if w.is_empty()
                || w.len() > 64
                || !w
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
            {
                return Err(DocumentError::Validation(
                    "timeline.weapon_prop must be a clean ASCII identifier".into(),
                ));
            }
        }
        if self.vtuber.expression.len() > 64 {
            return Err(DocumentError::Validation("vtuber.expression too long".into()));
        }
        if !ForgeRanges::is_finite_in_range(self.vtuber.expr_strength, 0.0, 1.0) {
            return Err(DocumentError::Validation(
                "vtuber.expr_strength out of range".into(),
            ));
        }
        if let Some(v) = self.vtuber.vowel_index
            && v > 4
        {
            return Err(DocumentError::Validation(
                "vtuber.vowel_index out of range 0..=4".into(),
            ));
        }
        if !ForgeRanges::is_finite_in_range(self.vtuber.lip_volume, 0.0, 1.5) {
            return Err(DocumentError::Validation(
                "vtuber.lip_volume out of range".into(),
            ));
        }
        if !ForgeRanges::is_finite_in_range(self.vtuber.gaze_xy[0], -1.0, 1.0)
            || !ForgeRanges::is_finite_in_range(self.vtuber.gaze_xy[1], -1.0, 1.0)
        {
            return Err(DocumentError::Validation("vtuber.gaze_xy out of range".into()));
        }
        if !self.optics.span_mm.is_finite()
            || self.optics.span_mm < ForgeRanges::MIN_OPTICS_SPAN_MM
            || self.optics.span_mm > ForgeRanges::MAX_OPTICS_SPAN_MM
        {
            return Err(DocumentError::Validation("optics.span_mm out of range".into()));
        }
        if self.optics.split_mode > 3 {
            return Err(DocumentError::Validation("optics.split_mode out of range".into()));
        }
        if !ForgeRanges::is_finite_in_range(self.optics.split_x, 0.0, 1.0) {
            return Err(DocumentError::Validation("optics.split_x out of range".into()));
        }
        if !ForgeRanges::is_finite_in_range(
            self.optics.yaw_rad,
            -std::f32::consts::PI,
            std::f32::consts::PI,
        ) || !ForgeRanges::is_finite_in_range(self.optics.pitch_rad, -1.4, 1.4)
            || !self
                .optics
                .pan_mm
                .iter()
                .all(|&v| v.is_finite() && (-500.0..=500.0).contains(&v))
            || !ForgeRanges::is_finite_in_range(self.optics.lamp_deg, -180.0, 180.0)
            || !ForgeRanges::is_finite_in_range(self.optics.exposure, -2.0, 2.0)
            || !ForgeRanges::is_finite_in_range(self.optics.pressure, 0.0, 1.0)
        {
            return Err(DocumentError::Validation(
                "optics camera/lighting parameters out of range".into(),
            ));
        }
        for (bone, &euler) in &self.bone_overrides {
            if !ForgeRanges::is_finite_vec3(euler)
                || euler.iter().any(|&a| !(-180.0..=180.0).contains(&a))
            {
                return Err(DocumentError::Validation(format!(
                    "bone_overrides[{bone}] out of range [-180, 180]"
                )));
            }
        }
        Ok(())
    }

    pub fn normalize_for_save(&mut self) {
        self.camera.yaw_deg = ForgeRanges::normalize_yaw_deg(self.camera.yaw_deg);
        self.camera.pitch_deg = self
            .camera
            .pitch_deg
            .clamp(ForgeRanges::MIN_CAMERA_PITCH_DEG, ForgeRanges::MAX_CAMERA_PITCH_DEG);
        self.camera.radius = self
            .camera
            .radius
            .clamp(ForgeRanges::MIN_CAMERA_RADIUS, ForgeRanges::MAX_CAMERA_RADIUS);
        self.camera.fov_y_deg = self
            .camera
            .fov_y_deg
            .clamp(ForgeRanges::MIN_CAMERA_FOV_DEG, ForgeRanges::MAX_CAMERA_FOV_DEG);
        self.viewport.exposure = self
            .viewport
            .exposure
            .clamp(ForgeRanges::MIN_EXPOSURE, ForgeRanges::MAX_EXPOSURE);
        self.timeline.time_scale = self
            .timeline
            .time_scale
            .clamp(ForgeRanges::MIN_TIME_SCALE, ForgeRanges::MAX_TIME_SCALE);
        self.timeline.frame %= ForgeRanges::TOTAL_FRAMES;
    }

    pub fn to_json_pretty(&self) -> Result<String, DocumentError> {
        self.validate()?;
        Ok(serde_json::to_string_pretty(self)?)
    }

    /// Parses `.forge.json` strictly: rejects duplicate JSON keys anywhere (including unicode escapes
    /// and same-line keys), unknown fields are not silently dropped on critical checks, and validates all numeric ranges.
    pub fn from_json_strict(raw: &str) -> Result<Self, DocumentError> {
        verify_no_duplicate_json_keys(raw)?;
        let doc: ForgeDocument = serde_json::from_str(raw)?;
        doc.validate()?;
        Ok(doc)
    }

    /// True atomic single-operation save: validates BEFORE writing, writes to a same-directory
    /// `NamedTempFile`, calls `sync_all()`, and atomically replaces the target via `persist()`
    /// (`MoveFileExW(MOVEFILE_REPLACE_EXISTING)` on Windows) with ZERO window where target disappears.
    pub fn save_atomic(&self, path: &Path) -> Result<(), DocumentError> {
        let json = self.to_json_pretty()?;
        write_atomic_file(path, json.as_bytes())
    }

    pub fn load_strict(path: &Path) -> Result<Self, DocumentError> {
        let raw = fs::read_to_string(path)?;
        Self::from_json_strict(&raw)
    }
}

fn write_atomic_file(path: &Path, data: &[u8]) -> Result<(), DocumentError> {
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    fs::create_dir_all(parent)?;
    let mut tmp = tempfile::NamedTempFile::new_in(parent)?;
    tmp.write_all(data)?;
    tmp.as_file().sync_all()?;
    tmp.persist(path).map_err(|e| DocumentError::Io(e.error))?;
    Ok(())
}

const MAX_JSON_DEPTH: usize = 128;

/// Non-recursive (iterative heap-stack) JSON parser pass that detects duplicate object keys
/// at ANY nesting level after full JSON string unescaping (`\uXXXX` escapes included),
/// enforcing `MAX_JSON_DEPTH = 128` to prevent stack overflow on deeply nested inputs.
pub fn verify_no_duplicate_json_keys(input: &str) -> Result<(), DocumentError> {
    enum Frame {
        Object {
            path: String,
            seen: HashSet<String>,
            expect_key: bool,
        },
        Array {
            path: String,
            next_idx: usize,
        },
    }

    let bytes = input.as_bytes();
    let mut pos = 0usize;

    let skip_ws = |p: &mut usize| {
        while *p < bytes.len() && matches!(bytes[*p], b' ' | b'\t' | b'\r' | b'\n') {
            *p += 1;
        }
    };

    let parse_str = |p: &mut usize| -> Result<String, DocumentError> {
        let start = *p;
        if bytes.get(*p) != Some(&b'"') {
            return Err(DocumentError::Validation(format!(
                "expected JSON string at byte {start}"
            )));
        }
        *p += 1;
        while *p < bytes.len() {
            match bytes[*p] {
                b'\\' => {
                    *p += 1;
                    if *p >= bytes.len() {
                        return Err(DocumentError::Validation("unterminated JSON escape".into()));
                    }
                    *p += 1;
                }
                b'"' => {
                    *p += 1;
                    let slice = std::str::from_utf8(&bytes[start..*p]).map_err(|_| {
                        DocumentError::Validation("invalid UTF-8 in JSON string".into())
                    })?;
                    let s: String = serde_json::from_str(slice)?;
                    return Ok(s);
                }
                0x00..=0x1F => {
                    return Err(DocumentError::Validation(
                        "unescaped control character in JSON string".into(),
                    ));
                }
                _ => *p += 1,
            }
        }
        Err(DocumentError::Validation("unterminated JSON string".into()))
    };

    let mut stack: Vec<Frame> = Vec::new();
    let mut expecting_value = true;
    let mut current_path = "$".to_string();

    loop {
        skip_ws(&mut pos);
        if expecting_value {
            match bytes.get(pos).copied() {
                Some(b'{') => {
                    if stack.len() >= MAX_JSON_DEPTH {
                        return Err(DocumentError::Validation(format!(
                            "JSON nesting depth exceeds limit {MAX_JSON_DEPTH}"
                        )));
                    }
                    pos += 1;
                    skip_ws(&mut pos);
                    if bytes.get(pos) == Some(&b'}') {
                        pos += 1;
                        expecting_value = false;
                    } else {
                        stack.push(Frame::Object {
                            path: std::mem::take(&mut current_path),
                            seen: HashSet::new(),
                            expect_key: true,
                        });
                        expecting_value = false;
                    }
                }
                Some(b'[') => {
                    if stack.len() >= MAX_JSON_DEPTH {
                        return Err(DocumentError::Validation(format!(
                            "JSON nesting depth exceeds limit {MAX_JSON_DEPTH}"
                        )));
                    }
                    pos += 1;
                    skip_ws(&mut pos);
                    if bytes.get(pos) == Some(&b']') {
                        pos += 1;
                        expecting_value = false;
                    } else {
                        let base = std::mem::take(&mut current_path);
                        current_path = format!("{base}[0]");
                        stack.push(Frame::Array {
                            path: base,
                            next_idx: 1,
                        });
                        expecting_value = true;
                    }
                }
                Some(b'"') => {
                    let _ = parse_str(&mut pos)?;
                    expecting_value = false;
                }
                Some(b't') | Some(b'f') | Some(b'n') | Some(b'-') | Some(b'0'..=b'9') => {
                    let start = pos;
                    while pos < bytes.len()
                        && !matches!(
                            bytes[pos],
                            b',' | b']' | b'}' | b' ' | b'\t' | b'\r' | b'\n'
                        )
                    {
                        pos += 1;
                    }
                    let slice = std::str::from_utf8(&bytes[start..pos]).map_err(|_| {
                        DocumentError::Validation("invalid UTF-8 in JSON literal".into())
                    })?;
                    let _: serde_json::Value = serde_json::from_str(slice)?;
                    expecting_value = false;
                }
                _ => {
                    return Err(DocumentError::Validation(format!(
                        "unexpected JSON token at byte {pos}"
                    )));
                }
            }
            continue;
        }

        // Not expecting a value: either parse next object key or consume container delimiter
        match stack.last_mut() {
            None => {
                skip_ws(&mut pos);
                if pos != bytes.len() {
                    return Err(DocumentError::Validation(format!(
                        "trailing JSON content at byte {pos}"
                    )));
                }
                return Ok(());
            }
            Some(Frame::Object {
                path,
                seen,
                expect_key,
            }) => {
                if *expect_key {
                    let key = parse_str(&mut pos)?;
                    if !seen.insert(key.clone()) {
                        return Err(DocumentError::DuplicateKey {
                            path: path.clone(),
                            key,
                        });
                    }
                    skip_ws(&mut pos);
                    if bytes.get(pos) != Some(&b':') {
                        return Err(DocumentError::Validation(format!(
                            "expected ':' after JSON key at byte {pos}"
                        )));
                    }
                    pos += 1;
                    *expect_key = false;
                    current_path = format!("{path}.{key}");
                    expecting_value = true;
                } else {
                    match bytes.get(pos).copied() {
                        Some(b',') => {
                            pos += 1;
                            *expect_key = true;
                        }
                        Some(b'}') => {
                            pos += 1;
                            stack.pop();
                        }
                        _ => {
                            return Err(DocumentError::Validation(format!(
                                "expected ',' or '}}' in JSON object at byte {pos}"
                            )));
                        }
                    }
                }
            }
            Some(Frame::Array { path, next_idx }) => match bytes.get(pos).copied() {
                Some(b',') => {
                    pos += 1;
                    current_path = format!("{path}[{}]", *next_idx);
                    *next_idx += 1;
                    expecting_value = true;
                }
                Some(b']') => {
                    pos += 1;
                    stack.pop();
                }
                _ => {
                    return Err(DocumentError::Validation(format!(
                        "expected ',' or ']' in JSON array at byte {pos}"
                    )));
                }
            },
        }
    }
}
