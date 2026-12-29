//! Unified numeric bounds shared across UI, physics solvers, camera, MCP, and `.forge.json` validation.

pub struct ForgeRanges;

impl ForgeRanges {
    pub const SCHEMA_VERSION: u32 = 2;

    pub const CLIP_DURATION_SEC: f32 = 4.5;
    pub const TOTAL_FRAMES: u32 = 270;
    pub const FPS: f32 = 60.0;
    pub const SUBSTEP_HZ: f32 = 240.0;
    pub const SUB_DT: f32 = 1.0 / 240.0;
    /// Shared upper bound for single-frame simulation delta time across external motion, IK, and 240 Hz soft tissue (M4-14).
    pub const MAX_STEP_DT: f32 = 1.0 / 15.0;

    pub const MIN_TIME_SCALE: f32 = 0.05;
    pub const MAX_TIME_SCALE: f32 = 2.0;

    pub const MIN_BODY_SLIDER: f32 = -1.0;
    pub const MAX_BODY_SLIDER: f32 = 1.0;

    pub const MIN_CAMERA_RADIUS: f32 = 0.20;
    pub const MAX_CAMERA_RADIUS: f32 = 12.0;
    pub const MIN_CAMERA_PITCH_DEG: f32 = -80.0;
    pub const MAX_CAMERA_PITCH_DEG: f32 = 80.0;
    pub const MIN_CAMERA_FOV_DEG: f32 = 15.0;
    pub const MAX_CAMERA_FOV_DEG: f32 = 90.0;

    pub const MIN_EXPOSURE: f32 = 0.25;
    pub const MAX_EXPOSURE: f32 = 3.0;

    pub const MIN_INTENSITY: f32 = 0.0;
    pub const MAX_INTENSITY: f32 = 2.0;
    pub const MIN_STIFFNESS: f32 = 0.4;
    pub const MAX_STIFFNESS: f32 = 2.0;
    pub const MIN_DAMPING: f32 = 0.2;
    pub const MAX_DAMPING: f32 = 2.0;
    pub const MIN_MAX_DISP: f32 = 0.0;
    pub const MAX_MAX_DISP: f32 = 2.0;
    pub const MIN_GRAVITY_SCALE: f32 = 0.0;
    pub const MAX_GRAVITY_SCALE: f32 = 2.5;
    pub const MIN_COUPLING: f32 = 0.0;
    pub const MAX_COUPLING: f32 = 1.0;

    pub const MAX_SHOCKWAVE_STRENGTH: f32 = 3.0;

    pub const MIN_OPTICS_SPAN_MM: f64 = 0.002;
    pub const MAX_OPTICS_SPAN_MM: f64 = 2000.0;

    /// Normalizes a finite yaw angle in degrees to `[-180.0, 180.0]`.
    pub fn normalize_yaw_deg(yaw: f32) -> f32 {
        if !yaw.is_finite() {
            return 0.0;
        }
        let mut y = (yaw + 180.0).rem_euclid(360.0) - 180.0;
        if y == -180.0 && yaw > 0.0 {
            y = 180.0;
        }
        y
    }

    pub fn is_finite_in_range(v: f32, min: f32, max: f32) -> bool {
        v.is_finite() && v >= min && v <= max
    }

    pub fn is_finite_vec3(v: [f32; 3]) -> bool {
        v[0].is_finite() && v[1].is_finite() && v[2].is_finite()
    }

    /// Validates normalized viewport rectangle `[x, y, w, h]` within `[0, 1]` and `x + w <= 1`, `y + h <= 1`.
    pub fn is_valid_viewport_rect(r: [f32; 4]) -> bool {
        r.iter().all(|v| v.is_finite())
            && r[0] >= 0.0
            && r[1] >= 0.0
            && r[2] > 0.0
            && r[3] > 0.0
            && r[0] + r[2] <= 1.0001
            && r[1] + r[3] <= 1.0001
    }
}
