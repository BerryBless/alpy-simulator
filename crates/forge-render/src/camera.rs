use forge_core::{CameraState, ForgeRanges};
use glam::{Mat4, Vec2, Vec3};

#[derive(Debug, Clone)]
pub struct OrbitCamera {
    pub state: CameraState,
}

impl Default for OrbitCamera {
    fn default() -> Self {
        Self {
            state: CameraState::default(),
        }
    }
}

impl OrbitCamera {
    pub fn from_state(state: CameraState) -> Self {
        Self { state }
    }

    pub fn eye_pos(&self) -> Vec3 {
        let yaw = self.state.yaw_deg.to_radians();
        let pitch = self.state.pitch_deg.to_radians();
        let cp = pitch.cos();
        let offset = Vec3::new(yaw.sin() * cp, pitch.sin(), yaw.cos() * cp) * self.state.radius;
        Vec3::from_array(self.state.target) + offset
    }

    pub fn forward(&self) -> Vec3 {
        (Vec3::from_array(self.state.target) - self.eye_pos()).normalize_or_zero()
    }

    pub fn right(&self) -> Vec3 {
        let f = self.forward();
        f.cross(Vec3::Y).normalize_or_zero()
    }

    pub fn up(&self) -> Vec3 {
        self.right().cross(self.forward()).normalize_or_zero()
    }

    pub fn view_matrix(&self) -> Mat4 {
        Mat4::look_at_rh(self.eye_pos(), Vec3::from_array(self.state.target), Vec3::Y)
    }

    pub fn proj_matrix(&self, aspect: f32) -> Mat4 {
        Mat4::perspective_rh(
            self.state.fov_y_deg.to_radians(),
            aspect.max(0.1),
            0.02,
            120.0,
        )
    }

    pub fn view_proj(&self, aspect: f32) -> Mat4 {
        self.proj_matrix(aspect) * self.view_matrix()
    }

    pub fn orbit(&mut self, delta_px: Vec2) {
        self.state.yaw_deg = ForgeRanges::normalize_yaw_deg(self.state.yaw_deg - delta_px.x * 0.32);
        self.state.pitch_deg = (self.state.pitch_deg + delta_px.y * 0.28).clamp(
            ForgeRanges::MIN_CAMERA_PITCH_DEG,
            ForgeRanges::MAX_CAMERA_PITCH_DEG,
        );
    }

    /// Unity RMB freelook rotates the camera around the eye position (moving target cleanly).
    pub fn freelook(&mut self, delta_px: Vec2) {
        let eye = self.eye_pos();
        self.state.yaw_deg = ForgeRanges::normalize_yaw_deg(self.state.yaw_deg - delta_px.x * 0.25);
        self.state.pitch_deg = (self.state.pitch_deg + delta_px.y * 0.22).clamp(
            ForgeRanges::MIN_CAMERA_PITCH_DEG,
            ForgeRanges::MAX_CAMERA_PITCH_DEG,
        );
        let yaw = self.state.yaw_deg.to_radians();
        let pitch = self.state.pitch_deg.to_radians();
        let cp = pitch.cos();
        let dir_to_eye = Vec3::new(yaw.sin() * cp, pitch.sin(), yaw.cos() * cp);
        let new_target = eye - dir_to_eye * self.state.radius;
        self.state.target = new_target.to_array();
    }

    pub fn pan(&mut self, delta_px: Vec2, viewport_h: f32) {
        let scale = (self.state.radius * 1.15) / viewport_h.max(1.0);
        let r = self.right();
        let u = self.up();
        let shift = (-r * delta_px.x + u * delta_px.y) * scale;
        let t = Vec3::from_array(self.state.target) + shift;
        self.state.target = t.to_array();
    }

    pub fn fly(&mut self, move_fwd: f32, move_right: f32, move_up: f32, dt: f32, fast: bool) {
        let speed = (if fast { 4.2 } else { 1.45 }) * (self.state.radius * 0.35).clamp(0.4, 3.0);
        let delta =
            (self.forward() * move_fwd + self.right() * move_right + Vec3::Y * move_up) * (speed * dt);
        let t = Vec3::from_array(self.state.target) + delta;
        self.state.target = t.to_array();
    }

    pub fn zoom(&mut self, scroll_delta: f32) {
        let factor = (-scroll_delta * 0.0022).exp();
        self.state.radius = (self.state.radius * factor)
            .clamp(ForgeRanges::MIN_CAMERA_RADIUS, ForgeRanges::MAX_CAMERA_RADIUS);
    }

    pub fn focus_bounds(&mut self, bmin: Vec3, bmax: Vec3) {
        let center = 0.5 * (bmin + bmax);
        let extents = (bmax - bmin).max(Vec3::splat(0.2));
        let radius = (extents.y * 1.42).clamp(
            ForgeRanges::MIN_CAMERA_RADIUS,
            ForgeRanges::MAX_CAMERA_RADIUS,
        );
        self.state.target = center.to_array();
        self.state.radius = radius;
    }

    /// Casts a world-space ray through normalized viewport coordinates `uv in [0, 1]^2` (top-left origin).
    pub fn screen_ray(&self, uv_top_left: Vec2, aspect: f32) -> (Vec3, Vec3) {
        let ndc_x = uv_top_left.x * 2.0 - 1.0;
        let ndc_y = 1.0 - uv_top_left.y * 2.0;
        let inv_vp = self.view_proj(aspect).inverse();
        let near_h = inv_vp * glam::Vec4::new(ndc_x, ndc_y, 0.0, 1.0);
        let far_h = inv_vp * glam::Vec4::new(ndc_x, ndc_y, 1.0, 1.0);
        let near = near_h.truncate() / near_h.w.max(1e-6);
        let far = far_h.truncate() / far_h.w.max(1e-6);
        (self.eye_pos(), (far - near).normalize_or_zero())
    }
}
