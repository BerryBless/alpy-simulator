use serde::{Deserialize, Serialize};

/// Forensic barefoot contact metrics with strict anatomical separation of:
/// - Heel (behind ankle, foot-bone weighted)
/// - Metatarsal / Ball of Foot (strictly BEHIND toe joint & weighted to foot bone, NOT toe bones)
/// - Toe-Tip (frontmost toe-bone weighted vertices)
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FootContactMetrics {
    pub measured: bool,
    pub frames_evaluated: u32,
    pub left_heel_clr_mm: f32,
    pub left_metatarsal_clr_mm: f32,
    pub left_toe_clr_mm: f32,
    pub right_heel_clr_mm: f32,
    pub right_metatarsal_clr_mm: f32,
    pub right_toe_clr_mm: f32,
    pub max_sole_clearance_mm: f32,
    pub max_toe_clearance_mm: f32,
    pub max_penetration_mm: f32,
    pub max_heel_metatarsal_diff_mm: f32,
    pub max_horizontal_slip_mm: f32,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct JumpTransitionMetrics {
    pub measured: bool,
    pub frames_evaluated: u32,
    pub max_penetration_mm: f32,
    pub takeoff_contact_clearance_mm: f32,
    pub landing_contact_clearance_mm: f32,
    pub max_wrist_step_mm: f32,
    pub max_spine_step_deg: f32,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SoftTissueTelemetry {
    pub live_disp_mm: [f32; 5],
    pub peak_disp_mm: [f32; 5],
    pub peak_vel_ms: [f32; 5],
    pub nan_count: u32,
    pub active_nodes: usize,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Phase2Metrics {
    pub hair_chain_count: usize,
    pub hair_joint_count: usize,
    pub hair_max_sway_deg: f32,
    pub vrm_spring_groups_cinder: usize,
    pub vrm_spring_joints_cinder: usize,
    pub vrm_spring_max_disp_mm: f32,
    pub beacon_blend_materials: usize,
    pub silk_vertex_count: usize,
    pub silk_max_stretch_pct: f32,
    pub silk_max_penetration_mm: f32,
    pub nylon_vertex_count: usize,
    pub nylon_damage_events: u32,
    pub nylon_aperture_pixels: u32,
    pub nylon_run_pixels: u32,
    pub skin_dent_depth_mm: f32,
    pub phase2_nan_count: u32,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Phase3Metrics {
    pub retarget_clip_count: usize,
    pub retarget_weapon_count: usize,
    pub retarget_weapon_vertices: usize,
    pub retarget_foot_measured: bool,
    pub retarget_foot_floor_err_mm: f32,
    pub retarget_foot_pen_mm: f32,
    pub retarget_foot_slip_mm: f32,
    pub retarget_hand_grip_err_mm: f32,
    pub vtuber_expression_count: usize,
    pub vtuber_active_morphs: usize,
    pub vtuber_face_vertex_disp_mm: f32,
    pub optics_min_span_mm: f64,
    pub optics_max_lift_exp: i32,
    pub optics_specimens_verified: usize,
    pub optics_ab_split_diff_luma: f32,
    pub phase3_nan_count: u32,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Phase4Metrics {
    pub blender_available: bool,
    pub blender_version: String,
    pub cycles_render_ok: bool,
    pub cycles_width: u32,
    pub cycles_height: u32,
    pub cycles_exported_vertices: usize,
    pub cycles_exported_triangles: usize,
    pub cycles_non_blank_luma_span: u8,
    pub ext_mcp_roundtrip_ok: bool,
    pub ext_mcp_loaded_vertices: usize,
    pub contact_sheet_ok: bool,
    pub contact_sheet_width: u32,
    pub contact_sheet_height: u32,
    pub phase4_nan_count: u32,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Phase5Metrics {
    pub tet_fem_zone_count: usize,
    pub tet_fem_tetra_count: usize,
    pub tet_fem_bound_skin_vertices: usize,
    pub tet_fem_inversion_count: u32,
    pub tet_fem_min_det: f32,
    pub tet_fem_max_vol_err_pct: f32,
    pub tet_fem_max_disp_mm: f32,
    pub tet_fem_min_z_margin_mm: f32,
    pub tet_fem_shock_3g_pass: bool,
    pub tet_fem_crush_10g_pass: bool,
    pub tet_fem_crush_10g_min_det: f32,
    pub tet_fem_crush_10g_max_vol_err_pct: f32,
    pub tet_fem_crush_10g_max_disp_mm: f32,
    pub temporal_jitter_frames: u32,
    pub temporal_max_bone_step_mm: f32,
    pub temporal_max_bone_jitter_mm: f32,
    pub temporal_max_cloth_step_mm: f32,
    pub temporal_max_hair_step_deg: f32,
    pub temporal_jitter_ok: bool,
    pub render_flicker_frames: u32,
    pub render_max_frame_luma_delta: f32,
    pub render_median_luma_delta: f32,
    pub render_min_centered_delta: f32,
    pub render_max_single_frame_jump_pct: f32,
    pub render_max_global_luma_strobe: f32,
    pub render_max_flash_revert_pixel_pct: f32,
    pub render_min_frame_luma_span: u8,
    pub render_min_active_pixel_pct: f32,
    pub render_active_motion_frames: u32,
    pub render_max_strobe_pixel_pct: f32,
    pub render_flicker_ok: bool,
    pub gui_e2e_ok: bool,
    pub gui_e2e_width: u32,
    pub gui_e2e_height: u32,
    pub gui_e2e_actions_verified: u32,
    pub gui_e2e_luma_span: u8,
    pub phase5_nan_count: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProofReport {
    pub engine: String,
    pub backend: String,
    pub gpu_adapter: String,
    pub actor_name: String,
    pub vertex_count: usize,
    pub unique_bone_count: usize,
    pub body_channel_count: usize,
    pub soft_node_count: usize,
    pub render_width: u32,
    pub render_height: u32,
    pub viewport_rect_norm: [f32; 4],
    pub average_fps: f32,
    pub fps_scope: String,
    pub nan_count: u32,
    pub region_peak_mm: [f32; 5],
    pub squat_contact: FootContactMetrics,
    pub jump_metrics: JumpTransitionMetrics,
    pub phase2: Phase2Metrics,
    pub phase3: Phase3Metrics,
    pub phase4: Phase4Metrics,
    #[serde(default)]
    pub phase5: Phase5Metrics,
    pub session_roundtrip_ok: bool,
    pub mcp_roundtrip_ok: bool,
    pub undo_redo_ok: bool,
    pub captured_files: Vec<String>,
    pub overall_pass: bool,
}
