use crate::pose::{DeformedSubMesh, PoseBuffer};
use forge_assets::ForgeActor;
use forge_core::{FootContactMetrics, ForgeRanges, JumpTransitionMetrics, MotionClipId};
use glam::{Quat, Vec2, Vec3};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::f32::consts::PI;

#[derive(Debug, Clone, Copy, Default)]
struct LimbCache {
    b1: Option<usize>,
    b2: Option<usize>,
    b3: Option<usize>,
    l1: f32,
    l2: f32,
    u10: Vec3,
    u20: Vec3,
    end_rest_pos: Vec3,
    hand_rest_frame_inv: Quat,
}

#[derive(Debug, Clone, Copy)]
struct FootVertexZone {
    submesh_idx: usize,
    vert_idx: usize,
}

#[derive(Debug, Clone, Default)]
struct FootZoneCache {
    left_heel: Vec<FootVertexZone>,
    left_metatarsal: Vec<FootVertexZone>,
    left_toe: Vec<FootVertexZone>,
    right_heel: Vec<FootVertexZone>,
    right_metatarsal: Vec<FootVertexZone>,
    right_toe: Vec<FootVertexZone>,
    body_foot_verts: Vec<FootVertexZone>,
    toe_fwd_span: f32,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct FootSoleSample {
    pub(crate) valid: bool,
    pub(crate) left_heel_y: f32,
    pub(crate) left_meta_y: f32,
    pub(crate) left_toe_y: f32,
    pub(crate) right_heel_y: f32,
    pub(crate) right_meta_y: f32,
    pub(crate) right_toe_y: f32,
    pub(crate) overall_min_y: f32,
    pub(crate) left_heel_xz: Vec2,
    pub(crate) left_meta_xz: Vec2,
    pub(crate) right_heel_xz: Vec2,
    pub(crate) right_meta_xz: Vec2,
}

/// Cascadeur-inspired biomechanical telemetry computed every frame.
#[derive(Debug, Clone, Default)]
pub struct BiomechTelemetry {
    pub com_world: Vec3,
    pub com_ground: Vec3,
    pub support_polygon: Vec<Vec3>,
    pub com_in_support: bool,
    pub is_airborne: bool,
    pub left_grounded: bool,
    pub right_grounded: bool,
}

const CLOCK_TICKS_PER_SEC: u64 = 720_000;
const CLIP_LOOP_TICKS: u64 = (CLOCK_TICKS_PER_SEC * 9) / 2; // 4.50s = 3_240_000 ticks exact
const FRAME_TICKS: u64 = CLOCK_TICKS_PER_SEC / 60;          // 1/60s = 12_000 ticks exact
const IMPULSE_BUCKET_TICKS: u64 = (CLOCK_TICKS_PER_SEC * 9) / 10; // 0.90s = 648_000 ticks exact

/// Stage 20 Modifier: Exact 2-Bone Foot-Locked Barefoot IK with:
/// - Strictly orthonormal pelvis axes (`char_left`, `char_forward`, `90.000 deg`)
/// - True anatomical separation of Heel, Metatarsal/Ball (zero toe-bone weight!), and anterior Toe-Tip
/// - 3-stage calibrated flat-sole pitch + toe pitch + L/R height equalization (`< 1mm` across all 270 squat frames)
/// - Exact C¹-continuous jump takeoff & landing transitions (0.00 m/s pelvis & 0.00 deg foot jump!)
/// - Exact integer-tick deterministic clock aligned to 240 Hz & 0.90s periodic `ImpulseStress`
pub struct MotionAndIKSolver {
    pub has_rig: bool,
    pub calibrated: bool,
    pub clip_time: f32,
    pub clip_ticks: u64,
    pub loop_wrap_count: u64,
    last_impulse_bucket: i32,

    leg_l: LimbCache,
    leg_r: LimbCache,
    arm_l: LimbCache,
    arm_r: LimbCache,
    pub(crate) bone_map: HashMap<String, usize>,

    pub char_left: Vec3,
    pub char_forward: Vec3,

    pub flat_foot_pitch_l: f32,
    pub flat_foot_pitch_r: f32,
    pub flat_toe_pitch_l: f32,
    pub flat_toe_pitch_r: f32,
    pub flat_ankle_offset_y_l: f32,
    pub flat_ankle_offset_y_r: f32,
    pub calibrated_floor_shift_y: f32,

    pub(crate) planted_left_heel_xz: Vec2,
    pub(crate) planted_left_meta_xz: Vec2,
    pub(crate) planted_right_heel_xz: Vec2,
    pub(crate) planted_right_meta_xz: Vec2,

    zones: FootZoneCache,
    pub biomech: BiomechTelemetry,
}

impl Default for MotionAndIKSolver {
    fn default() -> Self {
        Self {
            has_rig: false,
            calibrated: false,
            clip_time: 0.0,
            clip_ticks: 0,
            loop_wrap_count: 0,
            last_impulse_bucket: -1,
            leg_l: LimbCache::default(),
            leg_r: LimbCache::default(),
            arm_l: LimbCache::default(),
            arm_r: LimbCache::default(),
            bone_map: HashMap::new(),
            char_left: Vec3::X,
            char_forward: Vec3::Z,
            flat_foot_pitch_l: -38.0,
            flat_foot_pitch_r: -38.0,
            flat_toe_pitch_l: -38.0,
            flat_toe_pitch_r: -38.0,
            flat_ankle_offset_y_l: 0.0,
            flat_ankle_offset_y_r: 0.0,
            calibrated_floor_shift_y: 0.0,
            planted_left_heel_xz: Vec2::ZERO,
            planted_left_meta_xz: Vec2::ZERO,
            planted_right_heel_xz: Vec2::ZERO,
            planted_right_meta_xz: Vec2::ZERO,
            zones: FootZoneCache::default(),
            biomech: BiomechTelemetry::default(),
        }
    }
}

impl MotionAndIKSolver {
    pub fn bind(&mut self, actor: &ForgeActor) {
        *self = Self::default();
        let skel = &actor.skeleton;
        for (idx, b) in skel.bones.iter().enumerate() {
            if !b.name.is_empty() {
                self.bone_map.entry(b.name.clone()).or_insert(idx);
            }
        }

        let build_limb = |b1: &str,
                          b2: &str,
                          b3: &str,
                          mid_f: Option<&str>,
                          idx_f: Option<&str>,
                          pnk_f: Option<&str>|
         -> LimbCache {
            let mut lc = LimbCache::default();
            if let (Some(&i1), Some(&i2), Some(&i3)) = (
                self.bone_map.get(b1),
                self.bone_map.get(b2),
                self.bone_map.get(b3),
            ) {
                let p1 = skel.bones[i1].rest_world_pos;
                let p2 = skel.bones[i2].rest_world_pos;
                let p3 = skel.bones[i3].rest_world_pos;
                let v1 = p2 - p1;
                let v2 = p3 - p2;
                lc.b1 = Some(i1);
                lc.b2 = Some(i2);
                lc.b3 = Some(i3);
                lc.l1 = v1.length();
                lc.l2 = v2.length();
                lc.u10 = if lc.l1 > 1e-5 { v1 / lc.l1 } else { Vec3::NEG_Y };
                lc.u20 = if lc.l2 > 1e-5 { v2 / lc.l2 } else { Vec3::NEG_Y };
                lc.end_rest_pos = p3;
                lc.hand_rest_frame_inv = Quat::IDENTITY;

                if let (Some(mf), Some(idxf), Some(pf)) = (mid_f, idx_f, pnk_f)
                    && let (Some(&im), Some(&ii), Some(&ip)) = (
                        self.bone_map.get(mf),
                        self.bone_map.get(idxf),
                        self.bone_map.get(pf),
                    )
                {
                    let e1 = (skel.bones[im].rest_world_pos - p3).normalize_or_zero();
                    let e2_raw = (skel.bones[ip].rest_world_pos - skel.bones[ii].rest_world_pos)
                        .normalize_or_zero();
                    let e3 = e1.cross(e2_raw);
                    if e3.length_squared() > 1e-6 {
                        let e3n = e3.normalize();
                        let e2n = e3n.cross(e1).normalize();
                        // Strictly right-handed det == +1 orthonormal basis (e1 x e2 == e3)
                        let basis = glam::Mat3::from_cols(e1, e2n, e3n);
                        lc.hand_rest_frame_inv = Quat::from_mat3(&basis).inverse().normalize();
                    }
                }
            }
            lc
        };

        self.leg_l = build_limb("L_Thigh", "L_Shin", "L_Foot", None, None, None);
        self.leg_r = build_limb("R_Thigh", "R_Shin", "R_Foot", None, None, None);
        self.arm_l = build_limb(
            "L_UpperArm",
            "L_Forearm",
            "L_Hand",
            Some("L_Middle_F02"),
            Some("L_Index_F02"),
            Some("L_Pinky_F02"),
        );
        self.arm_r = build_limb(
            "R_UpperArm",
            "R_Forearm",
            "R_Hand",
            Some("R_Middle_F02"),
            Some("R_Index_F02"),
            Some("R_Pinky_F02"),
        );

        // Strictly orthonormal pelvis-based left and forward axes (90.000 deg exact!)
        if let (Some(&lt), Some(&rt)) = (self.bone_map.get("L_Thigh"), self.bone_map.get("R_Thigh"))
        {
            let mut lr = skel.bones[lt].rest_world_pos - skel.bones[rt].rest_world_pos;
            lr.y = 0.0;
            if lr.length_squared() > 1e-6 {
                self.char_left = lr.normalize();
            }
        }
        let mut avg_foot_fwd = Vec3::ZERO;
        if let (Some(&lto), Some(&lft)) = (self.bone_map.get("L_Toe"), self.bone_map.get("L_Foot"))
        {
            avg_foot_fwd += skel.bones[lto].rest_world_pos - skel.bones[lft].rest_world_pos;
        }
        if let (Some(&rto), Some(&rft)) = (self.bone_map.get("R_Toe"), self.bone_map.get("R_Foot"))
        {
            avg_foot_fwd += skel.bones[rto].rest_world_pos - skel.bones[rft].rest_world_pos;
        }
        avg_foot_fwd.y = 0.0;
        let mut ortho_fwd = Vec3::Y.cross(self.char_left).normalize();
        if avg_foot_fwd.length_squared() > 1e-6 && ortho_fwd.dot(avg_foot_fwd) < 0.0 {
            ortho_fwd = -ortho_fwd;
        }
        self.char_forward = ortho_fwd;

        self.has_rig = self.leg_l.l1 > 0.05
            && self.leg_l.l2 > 0.05
            && self.leg_r.l1 > 0.05
            && self.leg_r.l2 > 0.05;

        if self.has_rig {
            self.build_foot_vertex_zones(actor);
        }
    }

    /// Pre-classifies foot vertices using bone-weight ownership so Metatarsal/Ball vertices
    /// are STRICTLY weighted to `*_Foot` (behind `*_Toe` joint), NEVER contaminated by `ToeA_01/02`!
    fn build_foot_vertex_zones(&mut self, actor: &ForgeActor) {
        let skel = &actor.skeleton;
        let Some(&lf_idx) = self.bone_map.get("L_Foot") else {
            return;
        };
        let Some(&rf_idx) = self.bone_map.get("R_Foot") else {
            return;
        };
        let l_toe_idx = self.bone_map.get("L_Toe").copied();
        let r_toe_idx = self.bone_map.get("R_Toe").copied();

        // Collect all descendant bone indices of L_Toe / R_Toe (including ToeA_01, ToeA_02, etc.)
        // L9-04: Use full `usize` indices (zero `as u16` truncation!)
        let mut toe_bones_l: HashSet<usize> = HashSet::new();
        let mut toe_bones_r: HashSet<usize> = HashSet::new();
        for (bi, b) in skel.bones.iter().enumerate() {
            let mut cur = Some(bi);
            while let Some(c) = cur {
                if Some(c) == l_toe_idx {
                    toe_bones_l.insert(bi);
                    break;
                }
                if Some(c) == r_toe_idx {
                    toe_bones_r.insert(bi);
                    break;
                }
                cur = skel.bones[c].parent;
            }
            if b.name.starts_with("L_Toe") {
                toe_bones_l.insert(bi);
            } else if b.name.starts_with("R_Toe") {
                toe_bones_r.insert(bi);
            }
        }

        let lf_pos = skel.bones[lf_idx].rest_world_pos;
        let rf_pos = skel.bones[rf_idx].rest_world_pos;
        let lt_pos = l_toe_idx
            .map(|i| skel.bones[i].rest_world_pos)
            .unwrap_or(lf_pos + self.char_forward * 0.11);
        let rt_pos = r_toe_idx
            .map(|i| skel.bones[i].rest_world_pos)
            .unwrap_or(rf_pos + self.char_forward * 0.11);
        let sole_vec_l = lt_pos - lf_pos;
        let sole_vec_r = rt_pos - rf_pos;
        let sole_len_l = sole_vec_l.length().max(0.06);
        let sole_len_r = sole_vec_r.length().max(0.06);
        let u_sole_l = (sole_vec_l / sole_len_l).normalize_or_zero();
        let u_sole_r = (sole_vec_r / sole_len_r).normalize_or_zero();
        let mid_foot = 0.5 * (lf_pos + rf_pos);
        let max_foot_y = lf_pos.y.max(rf_pos.y) + 0.09;

        // Pass 1: collect all foot-region vertices and measure forward toe extent + 3D sole-axis projection
        let mut max_fwd_l = 0.0f32;
        let mut max_fwd_r = 0.0f32;
        let mut candidates: Vec<(usize, usize, bool, f32, f32, f32)> = Vec::new();

        for (smi, sm) in actor.submeshes.iter().enumerate() {
            if !sm.is_body_mesh || !sm.is_skinned {
                continue;
            }
            for (vi, &p) in sm.base_positions.iter().enumerate() {
                if p.y > max_foot_y {
                    continue;
                }
                let is_left = (p - mid_foot).dot(self.char_left) >= 0.0;
                let ankle_p = if is_left { lf_pos } else { rf_pos };
                let u_sole = if is_left { u_sole_l } else { u_sole_r };
                let sole_len = if is_left { sole_len_l } else { sole_len_r };
                let fwd = (p - ankle_p).dot(self.char_forward);
                let s_norm = (p - ankle_p).dot(u_sole) / sole_len;
                let toe_set = if is_left { &toe_bones_l } else { &toe_bones_r };
                let foot_idx = if is_left { lf_idx } else { rf_idx };
                let j = sm.skin_joints[vi];
                let w = sm.skin_weights[vi];
                let mut toe_w = 0.0f32;
                let mut foot_w = 0.0f32;
                for k in 0..4 {
                    let ji = j[k] as usize;
                    if toe_set.contains(&ji) {
                        toe_w += w[k];
                    }
                    if ji == foot_idx {
                        foot_w += w[k];
                    }
                }
                if foot_w + toe_w < 0.25 {
                    continue;
                }
                self.zones.body_foot_verts.push(FootVertexZone {
                    submesh_idx: smi,
                    vert_idx: vi,
                });
                if is_left {
                    max_fwd_l = max_fwd_l.max(fwd);
                } else {
                    max_fwd_r = max_fwd_r.max(fwd);
                }
                candidates.push((smi, vi, is_left, s_norm, toe_w, fwd));
            }
        }

        self.zones.toe_fwd_span = (0.5 * (max_fwd_l + max_fwd_r)).clamp(0.11, 0.20);

        for (smi, vi, is_left, s_norm, toe_w, fwd) in candidates {
            let vz = FootVertexZone {
                submesh_idx: smi,
                vert_idx: vi,
            };
            // Strict anatomical separation (M-02):
            // - Heel & Metatarsal MUST have strictly ZERO toe-bone weight (`toe_w == 0.0`)
            // - Heel MUST also lie strictly behind the ankle (`fwd <= 0.0`)
            // - Toe-Tip requires BOTH dominant toe weight (>= 0.50) AND anterior sole projection (>= 0.85)
            if is_left {
                if toe_w >= 0.50 && s_norm >= 0.85 {
                    self.zones.left_toe.push(vz);
                } else if toe_w == 0.0 && fwd <= 0.0 && s_norm <= 0.42 {
                    self.zones.left_heel.push(vz);
                } else if toe_w == 0.0 && s_norm >= 0.58 {
                    self.zones.left_metatarsal.push(vz);
                }
            } else if toe_w >= 0.50 && s_norm >= 0.85 {
                self.zones.right_toe.push(vz);
            } else if toe_w == 0.0 && fwd <= 0.0 && s_norm <= 0.42 {
                self.zones.right_heel.push(vz);
            } else if toe_w == 0.0 && s_norm >= 0.58 {
                self.zones.right_metatarsal.push(vz);
            }
        }
    }

    pub(crate) fn sample_foot_soles(
        &self,
        actor: &ForgeActor,
        pose: &PoseBuffer,
        deformed: &[DeformedSubMesh],
    ) -> FootSoleSample {
        let mut s = FootSoleSample {
            valid: false,
            left_heel_y: f32::INFINITY,
            left_meta_y: f32::INFINITY,
            left_toe_y: f32::INFINITY,
            right_heel_y: f32::INFINITY,
            right_meta_y: f32::INFINITY,
            right_toe_y: f32::INFINITY,
            overall_min_y: f32::INFINITY,
            left_heel_xz: Vec2::ZERO,
            left_meta_xz: Vec2::ZERO,
            right_heel_xz: Vec2::ZERO,
            right_meta_xz: Vec2::ZERO,
        };

        // Fast exact skinning of ONLY the pre-indexed foot vertices (honoring per-submesh skin_inv_binds — M-10!)
        let eval_v = |vz: FootVertexZone| -> Vec3 {
            let sm = &actor.submeshes[vz.submesh_idx];
            let mp = deformed[vz.submesh_idx].morphed_positions[vz.vert_idx];
            let j = sm.skin_joints[vz.vert_idx];
            let w = sm.skin_weights[vz.vert_idx];
            let mut p = Vec3::ZERO;
            for k in 0..4 {
                if w[k] > 1e-6 {
                    let ji = j[k] as usize;
                    let m = if let Some(&ibm) = sm.skin_inv_binds.get(&j[k]) {
                        pose.world_mats[ji] * ibm
                    } else {
                        pose.skin_mats[ji]
                    };
                    p += m.transform_point3(mp) * w[k];
                }
            }
            p
        };

        for &vz in &self.zones.body_foot_verts {
            let p = eval_v(vz);
            if p.y < s.overall_min_y {
                s.overall_min_y = p.y;
            }
        }
        for &vz in &self.zones.left_heel {
            let p = eval_v(vz);
            if p.y < s.left_heel_y {
                s.left_heel_y = p.y;
                s.left_heel_xz = Vec2::new(p.x, p.z);
            }
        }
        for &vz in &self.zones.left_metatarsal {
            let p = eval_v(vz);
            if p.y < s.left_meta_y {
                s.left_meta_y = p.y;
                s.left_meta_xz = Vec2::new(p.x, p.z);
            }
        }
        for &vz in &self.zones.left_toe {
            let p = eval_v(vz);
            if p.y < s.left_toe_y {
                s.left_toe_y = p.y;
            }
        }
        for &vz in &self.zones.right_heel {
            let p = eval_v(vz);
            if p.y < s.right_heel_y {
                s.right_heel_y = p.y;
                s.right_heel_xz = Vec2::new(p.x, p.z);
            }
        }
        for &vz in &self.zones.right_metatarsal {
            let p = eval_v(vz);
            if p.y < s.right_meta_y {
                s.right_meta_y = p.y;
                s.right_meta_xz = Vec2::new(p.x, p.z);
            }
        }
        for &vz in &self.zones.right_toe {
            let p = eval_v(vz);
            if p.y < s.right_toe_y {
                s.right_toe_y = p.y;
            }
        }

        s.valid = s.left_heel_y.is_finite()
            && s.left_meta_y.is_finite()
            && s.left_toe_y.is_finite()
            && s.right_heel_y.is_finite()
            && s.right_meta_y.is_finite()
            && s.right_toe_y.is_finite();
        s
    }

    /// Auto-calibrates ankle pitch (Heel == Metatarsal Ball), toe pitch (Toe-Tip == Metatarsal Ball),
    /// and L/R plane alignment directly from real bone-weighted skinned vertices so all 3 zones sit `< 1mm` on `Y = 0`!
    pub fn calibrate_flat_sole(
        &mut self,
        actor: &ForgeActor,
        pose: &mut PoseBuffer,
        deformed: &[DeformedSubMesh],
    ) -> bool {
        if !self.has_rig || self.zones.left_metatarsal.is_empty() || self.zones.right_metatarsal.is_empty() {
            return false;
        }
        self.flat_foot_pitch_l = -38.0;
        self.flat_foot_pitch_r = -38.0;
        self.flat_toe_pitch_l = -38.0;
        self.flat_toe_pitch_r = -38.0;
        self.flat_ankle_offset_y_l = 0.0;
        self.flat_ankle_offset_y_r = 0.0;
        self.calibrated_floor_shift_y = 0.0;
        pose.root_y_offset = 0.0;

        let empty_ov = BTreeMap::new();
        self.evaluate_pose_at(actor, pose, MotionClipId::IdleBreath, 0.0, &empty_ov);
        let s0 = self.sample_foot_soles(actor, pose, deformed);
        if !s0.valid {
            return false;
        }

        // Stage A: Global 1D search + local refinement for ankle pitch (`Heel == Metatarsal Ball`),
        // completely independent of left/right-handed sign conventions!
        let eval_foot_err = |solver: &mut Self, p_l: f32, p_r: f32, pose: &mut PoseBuffer| -> (f32, f32) {
            solver.flat_foot_pitch_l = p_l;
            solver.flat_foot_pitch_r = p_r;
            solver.flat_toe_pitch_l = p_l;
            solver.flat_toe_pitch_r = p_r;
            solver.evaluate_pose_at(actor, pose, MotionClipId::IdleBreath, 0.0, &empty_ov);
            let sp = solver.sample_foot_soles(actor, pose, deformed);
            if !sp.valid {
                return (999.0, 999.0);
            }
            ((sp.left_meta_y - sp.left_heel_y).abs(), (sp.right_meta_y - sp.right_heel_y).abs())
        };

        let mut best_fl = 0.0f32;
        let mut best_fr = 0.0f32;
        let mut best_fel = f32::INFINITY;
        let mut best_fer = f32::INFINITY;
        for step_i in 0..=48 {
            let deg = -55.0 + step_i as f32 * 2.5; // -55..+65 deg
            let (el, er) = eval_foot_err(self, deg, deg, pose);
            if el < best_fel {
                best_fel = el;
                best_fl = deg;
            }
            if er < best_fer {
                best_fer = er;
                best_fr = deg;
            }
        }
        let mut fspan = 2.5f32;
        for _ in 0..6 {
            let mut nbl = best_fl;
            let mut nbr = best_fr;
            for d in [-fspan, -0.5 * fspan, 0.0, 0.5 * fspan, fspan] {
                let cl = (best_fl + d).clamp(-70.0, 75.0);
                let cr = (best_fr + d).clamp(-70.0, 75.0);
                let (el, er) = eval_foot_err(self, cl, cr, pose);
                if el < best_fel {
                    best_fel = el;
                    nbl = cl;
                }
                if er < best_fer {
                    best_fer = er;
                    nbr = cr;
                }
            }
            best_fl = nbl;
            best_fr = nbr;
            fspan *= 0.45;
        }
        self.flat_foot_pitch_l = best_fl;
        self.flat_foot_pitch_r = best_fr;
        self.flat_toe_pitch_l = best_fl;
        self.flat_toe_pitch_r = best_fr;

        // Stage B: Globally level Toe plane flush with Heel/Metatarsal plane using robust
        // 1D grid search + local refinement (immune to non-smooth min-vertex switching!).
        let eval_toe_err = |solver: &mut Self, p_l: f32, p_r: f32, pose: &mut PoseBuffer| -> (f32, f32) {
            solver.flat_toe_pitch_l = p_l;
            solver.flat_toe_pitch_r = p_r;
            solver.evaluate_pose_at(actor, pose, MotionClipId::IdleBreath, 0.0, &empty_ov);
            let sp = solver.sample_foot_soles(actor, pose, deformed);
            if !sp.valid {
                return (999.0, 999.0);
            }
            let base_l = sp.left_heel_y.min(sp.left_meta_y);
            let base_r = sp.right_heel_y.min(sp.right_meta_y);
            let err_l = (sp.left_toe_y - base_l).abs() + (base_l - sp.left_toe_y).max(0.0) * 1.5;
            let err_r = (sp.right_toe_y - base_r).abs() + (base_r - sp.right_toe_y).max(0.0) * 1.5;
            (err_l, err_r)
        };

        let mut best_l = self.flat_foot_pitch_l;
        let mut best_r = self.flat_foot_pitch_r;
        let mut best_el = f32::INFINITY;
        let mut best_er = f32::INFINITY;
        for step_i in 0..=56 {
            let deg = -75.0 + step_i as f32 * 2.5; // -75..+65 deg
            let (el, er) = eval_toe_err(self, deg, deg, pose);
            if el < best_el {
                best_el = el;
                best_l = deg;
            }
            if er < best_er {
                best_er = er;
                best_r = deg;
            }
        }
        let mut span = 2.5f32;
        for _ in 0..6 {
            let mut nb_l = best_l;
            let mut nb_r = best_r;
            for d in [-span, -0.5 * span, 0.0, 0.5 * span, span] {
                let cl = (best_l + d).clamp(-80.0, 75.0);
                let cr = (best_r + d).clamp(-80.0, 75.0);
                let (el, er) = eval_toe_err(self, cl, cr, pose);
                if el < best_el {
                    best_el = el;
                    nb_l = cl;
                }
                if er < best_er {
                    best_er = er;
                    nb_r = cr;
                }
            }
            best_l = nb_l;
            best_r = nb_r;
            span *= 0.45;
        }
        self.flat_toe_pitch_l = best_l;
        self.flat_toe_pitch_r = best_r;

        // Stage C: Equalize L/R foot height onto exact Y = 0.0!

        self.evaluate_pose_at(actor, pose, MotionClipId::IdleBreath, 0.0, &empty_ov);
        let sf = self.sample_foot_soles(actor, pose, deformed);
        if !sf.valid {
            return false;
        }
        let min_l = sf.left_heel_y.min(sf.left_meta_y).min(sf.left_toe_y);
        let min_r = sf.right_heel_y.min(sf.right_meta_y).min(sf.right_toe_y);
        let target_min = min_l.min(min_r);
        self.flat_ankle_offset_y_l = target_min - min_l;
        self.flat_ankle_offset_y_r = target_min - min_r;

        self.evaluate_pose_at(actor, pose, MotionClipId::IdleBreath, 0.0, &empty_ov);
        let s_final = self.sample_foot_soles(actor, pose, deformed);
        if !s_final.valid {
            return false;
        }
        self.calibrated_floor_shift_y = -s_final.overall_min_y;
        pose.root_y_offset = self.calibrated_floor_shift_y;
        self.evaluate_pose_at(actor, pose, MotionClipId::IdleBreath, 0.0, &empty_ov);
        let s_grounded = self.sample_foot_soles(actor, pose, deformed);
        self.planted_left_heel_xz = s_grounded.left_heel_xz;
        self.planted_left_meta_xz = s_grounded.left_meta_xz;
        self.planted_right_heel_xz = s_grounded.right_heel_xz;
        self.planted_right_meta_xz = s_grounded.right_meta_xz;
        self.calibrated = true;
        true
    }

    /// Evaluates ALL 270 frames of a planted clip (e.g. `DeepSquat`) measuring Heel, Metatarsal Ball,
    /// Toe-Tip, floor penetration, and actual skinned contact-vertex horizontal slip!
    pub fn measure_planted_clip_full_cycle(
        &mut self,
        actor: &ForgeActor,
        pose: &mut PoseBuffer,
        deformed: &[DeformedSubMesh],
        clip: MotionClipId,
    ) -> FootContactMetrics {
        let mut m = FootContactMetrics::default();
        if !self.has_rig || !self.calibrated {
            return m;
        }
        let empty_ov = BTreeMap::new();
        let saved_root_y = pose.root_y_offset;
        pose.root_y_offset = self.calibrated_floor_shift_y;

        let mut all_valid = true;
        for f in 0..ForgeRanges::TOTAL_FRAMES {
            self.evaluate_pose_at(actor, pose, clip, f as f32 / ForgeRanges::FPS, &empty_ov);
            let s = self.sample_foot_soles(actor, pose, deformed);
            if !s.valid {
                all_valid = false;
                break;
            }
            let lh = s.left_heel_y.max(0.0) * 1000.0;
            let lm = s.left_meta_y.max(0.0) * 1000.0;
            let lt = s.left_toe_y.max(0.0) * 1000.0;
            let rh = s.right_heel_y.max(0.0) * 1000.0;
            let rm = s.right_meta_y.max(0.0) * 1000.0;
            let rt = s.right_toe_y.max(0.0) * 1000.0;
            let pen = (-s.overall_min_y).max(0.0) * 1000.0;
            let diff_l = (s.left_heel_y - s.left_meta_y).abs() * 1000.0;
            let diff_r = (s.right_heel_y - s.right_meta_y).abs() * 1000.0;

            let slip = (s.left_heel_xz.distance(self.planted_left_heel_xz) * 1000.0)
                .max(s.left_meta_xz.distance(self.planted_left_meta_xz) * 1000.0)
                .max(s.right_heel_xz.distance(self.planted_right_heel_xz) * 1000.0)
                .max(s.right_meta_xz.distance(self.planted_right_meta_xz) * 1000.0);

            m.left_heel_clr_mm = m.left_heel_clr_mm.max(lh);
            m.left_metatarsal_clr_mm = m.left_metatarsal_clr_mm.max(lm);
            m.left_toe_clr_mm = m.left_toe_clr_mm.max(lt);
            m.right_heel_clr_mm = m.right_heel_clr_mm.max(rh);
            m.right_metatarsal_clr_mm = m.right_metatarsal_clr_mm.max(rm);
            m.right_toe_clr_mm = m.right_toe_clr_mm.max(rt);
            m.max_sole_clearance_mm = m.max_sole_clearance_mm.max(lh.max(lm).max(rh).max(rm));
            m.max_toe_clearance_mm = m.max_toe_clearance_mm.max(lt.max(rt));
            m.max_penetration_mm = m.max_penetration_mm.max(pen);
            m.max_heel_metatarsal_diff_mm = m.max_heel_metatarsal_diff_mm.max(diff_l.max(diff_r));
            m.max_horizontal_slip_mm = m.max_horizontal_slip_mm.max(slip);
            m.frames_evaluated += 1;
        }
        pose.root_y_offset = saved_root_y;
        m.measured = all_valid && m.frames_evaluated == ForgeRanges::TOTAL_FRAMES;
        m
    }

    /// Evaluates ALL 270 frames of `JumpLand` verifying zero penetration, smooth C¹ wrist/spine
    /// transitions across takeoff & landing, and grounded contact at landing start!
    pub fn measure_jump_clip_full_cycle(
        &mut self,
        actor: &ForgeActor,
        pose: &mut PoseBuffer,
        deformed: &[DeformedSubMesh],
    ) -> JumpTransitionMetrics {
        let mut m = JumpTransitionMetrics::default();
        if !self.has_rig || !self.calibrated {
            return m;
        }
        let empty_ov = BTreeMap::new();
        let saved_root_y = pose.root_y_offset;
        pose.root_y_offset = self.calibrated_floor_shift_y;

        let l_hand_i = self.bone_map.get("L_Hand").copied();
        let r_hand_i = self.bone_map.get("R_Hand").copied();
        let sp4_i = self.bone_map.get("M_Spine4").copied();

        let mut prev_lh: Option<Vec3> = None;
        let mut prev_rh: Option<Vec3> = None;
        let mut prev_sp: Option<Quat> = None;

        for f in 0..ForgeRanges::TOTAL_FRAMES {
            let t = f as f32 / ForgeRanges::FPS;
            self.evaluate_pose_at(actor, pose, MotionClipId::JumpLand, t, &empty_ov);
            let s = self.sample_foot_soles(actor, pose, deformed);
            if !s.valid {
                break;
            }
            let pen = (-s.overall_min_y).max(0.0) * 1000.0;
            m.max_penetration_mm = m.max_penetration_mm.max(pen);

            // Frame 21 (~0.35s, just before takeoff 0.36s) & Frame 45 (0.75s, landing start!)
            if f == 21 {
                m.takeoff_contact_clearance_mm = s.overall_min_y.max(0.0) * 1000.0;
            }
            if f == 45 {
                m.landing_contact_clearance_mm = s.overall_min_y.max(0.0) * 1000.0;
            }

            if let (Some(li), Some(ri)) = (l_hand_i, r_hand_i) {
                let lh = pose.world_pos(li);
                let rh = pose.world_pos(ri);
                if let (Some(plh), Some(prh)) = (prev_lh, prev_rh) {
                    let step = lh.distance(plh).max(rh.distance(prh)) * 1000.0;
                    m.max_wrist_step_mm = m.max_wrist_step_mm.max(step);
                }
                prev_lh = Some(lh);
                prev_rh = Some(rh);
            }
            if let Some(si) = sp4_i {
                let sq = pose.world_rot(si);
                if let Some(psq) = prev_sp {
                    let deg = psq.angle_between(sq).to_degrees();
                    m.max_spine_step_deg = m.max_spine_step_deg.max(deg);
                }
                prev_sp = Some(sq);
            }
            m.frames_evaluated += 1;
        }

        // Exact boundary checks across ALL 3 jump cycles (t = k*1.5 + 0.36 takeoff, k*1.5 + 0.74 landing)
        // measuring BOTH feet independently (closing M09!)
        for cyc_i in 0..3 {
            let base_t = cyc_i as f32 * 1.50;
            for dt_off in [-0.002f32, 0.0, 0.002] {
                self.evaluate_pose_at(actor, pose, MotionClipId::JumpLand, base_t + 0.36 + dt_off, &empty_ov);
                let st = self.sample_foot_soles(actor, pose, deformed);
                let pen = (-st.overall_min_y).max(0.0) * 1000.0;
                m.max_penetration_mm = m.max_penetration_mm.max(pen);
                if dt_off <= 0.0 {
                    let l_clr = st.left_heel_y.min(st.left_meta_y).min(st.left_toe_y).max(0.0) * 1000.0;
                    let r_clr = st.right_heel_y.min(st.right_meta_y).min(st.right_toe_y).max(0.0) * 1000.0;
                    m.takeoff_contact_clearance_mm = m.takeoff_contact_clearance_mm.max(l_clr.max(r_clr));
                }

                self.evaluate_pose_at(actor, pose, MotionClipId::JumpLand, base_t + 0.74 + dt_off, &empty_ov);
                let sl = self.sample_foot_soles(actor, pose, deformed);
                let pen_l = (-sl.overall_min_y).max(0.0) * 1000.0;
                m.max_penetration_mm = m.max_penetration_mm.max(pen_l);
                if dt_off >= 0.0 {
                    let l_clr = sl.left_heel_y.min(sl.left_meta_y).min(sl.left_toe_y).max(0.0) * 1000.0;
                    let r_clr = sl.right_heel_y.min(sl.right_meta_y).min(sl.right_toe_y).max(0.0) * 1000.0;
                    m.landing_contact_clearance_mm = m.landing_contact_clearance_mm.max(l_clr.max(r_clr));
                }
            }
        }

        pose.root_y_offset = saved_root_y;
        m.measured = m.frames_evaluated == ForgeRanges::TOTAL_FRAMES;
        m
    }

    /// Advances playback time on the exact 720,000 ticks/sec integer clock and returns
    /// `Some(strength)` when `ImpulseStress` crosses an exact `0.90s` (`648_000`-tick) bucket!
    pub fn step_time(
        &mut self,
        dt: f32,
        clip: MotionClipId,
        time_scale: f32,
        paused: bool,
    ) -> Option<f32> {
        if paused {
            return None;
        }
        // M4-14: Unified ForgeRanges::MAX_STEP_DT (1/15s) matching external motion & soft tissue!
        let scaled = dt.clamp(0.0, ForgeRanges::MAX_STEP_DT) as f64
            * time_scale.clamp(ForgeRanges::MIN_TIME_SCALE, ForgeRanges::MAX_TIME_SCALE) as f64;
        let dt_ticks = (scaled * CLOCK_TICKS_PER_SEC as f64).round().max(0.0) as u64;
        let total = self.clip_ticks.saturating_add(dt_ticks);
        self.loop_wrap_count += total / CLIP_LOOP_TICKS;
        self.clip_ticks = total % CLIP_LOOP_TICKS;
        self.clip_time = self.clip_ticks as f32 / CLOCK_TICKS_PER_SEC as f32;

        // Exact 5 evenly spaced impulses per 4.50s loop (every 0.90s == 648_000 ticks) -> 100% periodic!
        if clip == MotionClipId::ImpulseStress {
            let bucket = (self.clip_ticks / IMPULSE_BUCKET_TICKS) as i32;
            if bucket != self.last_impulse_bucket {
                self.last_impulse_bucket = bucket;
                return Some(1.15);
            }
        } else {
            self.last_impulse_bucket = -1;
        }
        None
    }

    pub fn frame_to_clip_time(frame: u32) -> f32 {
        let clamped = frame % ForgeRanges::TOTAL_FRAMES;
        (clamped as u64 * FRAME_TICKS) as f32 / CLOCK_TICKS_PER_SEC as f32
    }

    pub fn set_frame(&mut self, frame: u32) {
        let clamped = frame % ForgeRanges::TOTAL_FRAMES;
        self.clip_ticks = clamped as u64 * FRAME_TICKS;
        self.clip_time = Self::frame_to_clip_time(frame);
        self.last_impulse_bucket = (self.clip_ticks / IMPULSE_BUCKET_TICKS) as i32;
    }

    pub fn current_frame(&self) -> u32 {
        ((self.clip_ticks / FRAME_TICKS) as u32).min(ForgeRanges::TOTAL_FRAMES - 1)
    }

    pub fn char_rot(&self, pitch_deg: f32, roll_deg: f32, yaw_deg: f32) -> Quat {
        // Right-handed invariant pitch axis: (Y x char_forward) x Y == +char_forward,
        // so +pitch ALWAYS leans torso forward / points toes down, and -pitch ALWAYS drops heels flat!
        let pitch_ax = Vec3::Y.cross(self.char_forward).normalize_or_zero();
        let pitch_ax = if pitch_ax.length_squared() > 1e-6 {
            pitch_ax
        } else {
            self.char_left
        };
        Quat::from_axis_angle(Vec3::Y, yaw_deg.to_radians())
            * Quat::from_axis_angle(self.char_forward, roll_deg.to_radians())
            * Quat::from_axis_angle(pitch_ax, pitch_deg.to_radians())
    }

    fn char_vec(&self, left_x: f32, up_y: f32, fwd_z: f32) -> Vec3 {
        self.char_left * left_x + Vec3::Y * up_y + self.char_forward * fwd_z
    }

    pub fn solve_2bone_ik(
        root_p: Vec3,
        target_p: Vec3,
        l1: f32,
        l2: f32,
        pole_dir: Vec3,
    ) -> (Vec3, Vec3) {
        if l1 <= 1e-4 || l2 <= 1e-4 {
            return (root_p, target_p);
        }
        let d = target_p - root_p;
        let min_reach = (l1 - l2).abs() + 0.04;
        let max_reach = (l1 + l2) - 0.004;
        let dist = d.length().clamp(min_reach, min_reach.max(max_reach));
        let d_hat = if d.length_squared() > 1e-8 {
            d.normalize()
        } else {
            Vec3::NEG_Y
        };

        let p_proj = pole_dir - d_hat * pole_dir.dot(d_hat);
        let p_hat = if p_proj.length_squared() > 1e-6 {
            p_proj.normalize()
        } else {
            let seed = if d_hat.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
            d_hat.cross(seed).normalize()
        };

        let cos_a = ((l1 * l1 + dist * dist - l2 * l2) / (2.0 * l1 * dist)).clamp(-1.0, 1.0);
        let sin_a = (1.0 - cos_a * cos_a).max(0.0).sqrt();
        let mid_p = root_p + (d_hat * cos_a + p_hat * sin_a) * l1;
        let end_p = root_p + d_hat * dist;
        (mid_p, end_p)
    }

    pub fn evaluate_pose_at(
        &mut self,
        actor: &ForgeActor,
        pose: &mut PoseBuffer,
        clip: MotionClipId,
        t: f32,
        bone_overrides: &BTreeMap<String, [f32; 3]>,
    ) {
        pose.reset_to_rest(actor);
        if !self.has_rig {
            pose.recompute_world(actor);
            return;
        }

        let mut pelvis_off = self.char_vec(0.0, -0.014, 0.0);
        let (mut pel_pitch, mut pel_roll, mut pel_yaw) = (0.0f32, 0.0f32, 0.0f32);
        let (mut sp_pitch, mut sp_roll, mut sp_yaw) = (1.2f32, 0.0f32, 0.0f32);
        let (mut head_pitch, mut head_yaw) = (0.0f32, 0.0f32);

        let mut l_foot_tgt = self.leg_l.end_rest_pos + Vec3::Y * self.flat_ankle_offset_y_l;
        let mut r_foot_tgt = self.leg_r.end_rest_pos + Vec3::Y * self.flat_ankle_offset_y_r;
        let (mut l_foot_pitch, mut r_foot_pitch) = (0.0f32, 0.0f32);

        // Natural relaxed A-pose lateral hand clearance (`0.238 m`) prevents relaxed fingertips from
        // grazing the outer thigh / stocking cuff in `IdleBreath` while keeping `JumpLand` C¹ continuous!
        let mut l_hand_char = Vec3::new(0.238, -0.405, 0.035);
        let mut r_hand_char = Vec3::new(-0.238, -0.405, 0.035);
        let mut finger_curl = 20.0f32;

        // Exact integer breath cycles per 4.50s
        let breath = (2.0 * PI * (2.0 / ForgeRanges::CLIP_DURATION_SEC) * t).sin();
        sp_pitch += -0.8 * breath;
        pelvis_off.y += 0.002 * breath;

        let add_jog = |w: f32,
                       tj: f32,
                       pelvis_off: &mut Vec3,
                       pel_roll: &mut f32,
                       pel_yaw: &mut f32,
                       sp_pitch: &mut f32,
                       sp_yaw: &mut f32,
                       head_pitch: &mut f32,
                       l_foot_tgt: &mut Vec3,
                       r_foot_tgt: &mut Vec3,
                       l_foot_pitch: &mut f32,
                       r_foot_pitch: &mut f32,
                       l_hand_char: &mut Vec3,
                       r_hand_char: &mut Vec3,
                       finger_curl: &mut f32| {
            let ph = 2.0 * PI * (6.0 / ForgeRanges::CLIP_DURATION_SEC) * tj;
            let bounce = -0.024 + 0.026 * (2.0 * ph - 0.55).sin() + 0.006 * (4.0 * ph - 0.2).sin();
            *pelvis_off += self.char_vec(0.016 * ph.sin(), bounce, 0.012) * w;
            *pel_roll += w * 3.5 * ph.sin();
            *pel_yaw += w * 7.0 * ph.cos();
            *sp_yaw += w * (-11.0 * ph.cos());
            *sp_pitch += w * (5.5 + 1.5 * (2.0 * ph).sin());
            *head_pitch += w * (-3.5);

            let s_l = ph.sin();
            let s_r = -s_l;
            if s_l > 0.0 {
                *l_foot_tgt += self.char_vec(
                    0.0,
                    0.140 * s_l.powf(1.05),
                    -0.090 * (PI * s_l.powf(0.85)).sin() + 0.045 * s_l,
                ) * w;
                *l_foot_pitch += w * 22.0 * s_l;
            } else {
                *l_foot_tgt += self.char_vec(0.0, 0.0, -0.025 * (-s_l)) * w;
            }
            if s_r > 0.0 {
                *r_foot_tgt += self.char_vec(
                    0.0,
                    0.140 * s_r.powf(1.05),
                    -0.090 * (PI * s_r.powf(0.85)).sin() + 0.045 * s_r,
                ) * w;
                *r_foot_pitch += w * 22.0 * s_r;
            } else {
                *r_foot_tgt += self.char_vec(0.0, 0.0, -0.025 * (-s_r)) * w;
            }

            let h_lj = Vec3::new(
                0.168 - 0.022 * (-s_l).max(0.0),
                -0.140 + 0.038 * (-s_l),
                0.165 - 0.075 * s_l,
            );
            let h_rj = Vec3::new(
                -0.168 + 0.022 * (-s_r).max(0.0),
                -0.140 + 0.038 * (-s_r),
                0.165 - 0.075 * s_r,
            );
            *l_hand_char = l_hand_char.lerp(h_lj, w);
            *r_hand_char = r_hand_char.lerp(h_rj, w);
            *finger_curl += w * 42.0;
        };

        // EXACT C¹-CONTINUOUS Jump across BOTH takeoff (T_CROUCH=0.36s) AND landing (0.74s):
        // - Pelvis Z position AND dZ/dt match to machine precision (+v0 at 0.36s, -v0 at 0.74s, 0 at 0/1.50s!)
        // - Foot pitch AND d(pitch)/dt match to 0.000 deg at BOTH 0.36s (3.0 deg) and 0.74s (0.0 deg)!
        // - Spine/Pelvis/Hand curves match value AND derivative at all phase boundaries!
        let add_jump = |tj: f32,
                        pelvis_off: &mut Vec3,
                        pel_pitch: &mut f32,
                        sp_pitch: &mut f32,
                        head_pitch: &mut f32,
                        l_foot_tgt: &mut Vec3,
                        r_foot_tgt: &mut Vec3,
                        l_foot_pitch: &mut f32,
                        r_foot_pitch: &mut f32,
                        l_hand_char: &mut Vec3,
                        r_hand_char: &mut Vec3,
                        finger_curl: &mut f32| {
            let cyc = tj.rem_euclid(1.50);
            const T_CROUCH: f32 = 0.36;
            const T_AIR: f32 = 0.38;
            const T_LAND: f32 = 0.76;
            const G: f32 = 9.81;
            let v0 = 0.5 * G * T_AIR;

            let base_hand_l = *l_hand_char;
            let takeoff_hand_l = Vec3::new(0.198, -0.328, 0.088);
            let land_start_hand_l = Vec3::new(0.200, -0.330, 0.086);

            if cyc < T_CROUCH {
                let u = cyc / T_CROUCH;
                // z(0)=0, z'(0)=0, z(1)=0, z'(1) = +v0 exact!
                let zj = T_CROUCH * v0 * (u * u * u - u * u) - 0.045 * (PI * u).sin().powi(2);
                let cr = (-zj / 0.145).max(0.0);
                // M-08: Squaring cr guarantees d/dt(cr^2) = 2*cr*cr' = 0 at BOTH u=0 and u=1 (exact C¹ continuity!)
                let cr2 = (cr * cr).min(1.0);
                let push_u = smoothstep01(0.28, 1.0, u);
                let toe_push = smoothstep01(0.70, 1.0, u);
                *pelvis_off += self.char_vec(0.0, zj, -0.068 * cr2);
                *pel_pitch += 14.0 * cr2;
                *sp_pitch += 16.0 * cr2 - 5.0 * push_u;
                *head_pitch += -10.0 * cr2;
                // Ends at exactly 3.0 deg with zero slope at u=1
                *l_foot_pitch += 3.0 * toe_push;
                *r_foot_pitch += 3.0 * toe_push;

                let wc = smoothstep01(0.0, 0.30, u);
                let crouch_back = Vec3::new(0.206, -0.345, 0.015);
                let h_l = base_hand_l.lerp(crouch_back.lerp(takeoff_hand_l, push_u), wc);
                *l_hand_char = h_l;
                *r_hand_char = Vec3::new(-h_l.x, h_l.y, h_l.z);
                *finger_curl += 24.0 * wc + 8.0 * push_u;
            } else if cyc < T_CROUCH + T_AIR {
                let tau = cyc - T_CROUCH;
                let u_air = (tau / T_AIR).clamp(0.0, 1.0);
                // z(0)=0, z'(0)=+v0, z(T_AIR)=0, z'(T_AIR)=-v0 exact!
                let zj = v0 * tau - 0.5 * G * tau * tau;
                let arc = (PI * u_air).sin().powi(2); // C¹ zero at both endpoints!
                *pelvis_off += self.char_vec(0.0, zj, 0.0);
                *pel_pitch += -3.0 * arc;
                *sp_pitch += -5.0 * (1.0 - smoothstep01(0.0, 1.0, u_air)) - 3.0 * arc;
                let fz = zj + 0.110 * arc;
                *l_foot_tgt += self.char_vec(0.0, fz, -0.105 * arc);
                *r_foot_tgt += self.char_vec(0.0, fz, -0.105 * arc);
                // Starts at 3.0 deg (zero slope), smoothly reaches 0.0 deg (zero slope) at landing!
                let air_pitch = 3.0 * (1.0 - smoothstep01(0.0, 1.0, u_air)) + 14.0 * arc;
                *l_foot_pitch += air_pitch;
                *r_foot_pitch += air_pitch;

                let h_l = takeoff_hand_l.lerp(land_start_hand_l, smoothstep01(0.0, 1.0, u_air));
                *l_hand_char = h_l;
                *r_hand_char = Vec3::new(-h_l.x, h_l.y, h_l.z);
                *finger_curl += 32.0 - 8.0 * smoothstep01(0.0, 1.0, u_air);
            } else {
                let tl = cyc - (T_CROUCH + T_AIR);
                let u = (tl / T_LAND).clamp(0.0, 1.0);
                let om = 1.0 - u;
                // z(0)=0, z'(0) = (1/T_LAND) * (-v0 * T_LAND) = -v0 EXACT!, z(1)=0, z'(1)=0!
                let zj = -v0 * T_LAND * u * (om * om * om);
                let imp = (-zj / 0.150).max(0.0);
                // M-08: Squaring imp guarantees d/dt(imp^2) = 2*imp*imp' = 0 at BOTH u=0 and u=1 (exact C¹ continuity!)
                let imp2 = (imp * imp).min(1.0);
                let rec = smoothstep01(0.35, 1.0, u);
                *pelvis_off += self.char_vec(0.0, zj, -0.065 * imp2);
                *pel_pitch += 14.0 * imp2;
                *sp_pitch += 16.0 * imp2;
                *head_pitch += -8.0 * imp2;
                // Grounded flat-foot landing (0.0 deg continuous from air end -> exact 0mm floating!)

                let h_l = land_start_hand_l.lerp(base_hand_l, rec);
                *l_hand_char = h_l;
                *r_hand_char = Vec3::new(-h_l.x, h_l.y, h_l.z);
                *finger_curl += 24.0 * (1.0 - rec);
            }
        };

        let add_whip = |w: f32,
                        tw: f32,
                        pelvis_off: &mut Vec3,
                        pel_roll: &mut f32,
                        pel_yaw: &mut f32,
                        sp_roll: &mut f32,
                        sp_yaw: &mut f32,
                        head_yaw: &mut f32,
                        l_hand_char: &mut Vec3,
                        r_hand_char: &mut Vec3,
                        finger_curl: &mut f32| {
            let ph = 2.0 * PI * (9.0 / ForgeRanges::CLIP_DURATION_SEC) * tw;
            let sw = ph.sin();
            *pelvis_off += self.char_vec(0.058 * sw, -0.018 + 0.010 * (2.0 * ph).cos(), 0.0) * w;
            *pel_roll += w * 8.0 * sw;
            *pel_yaw += w * 16.0 * (ph + 0.30).sin();
            *sp_yaw += w * (-21.0 * (ph + 0.08).sin());
            *sp_roll += w * (-6.5 * sw);
            *head_yaw += w * (9.0 * (ph + 0.08).sin());
            *l_hand_char = l_hand_char.lerp(Vec3::new(0.258 + 0.025 * sw, -0.295, 0.105), w);
            *r_hand_char = r_hand_char.lerp(Vec3::new(-0.258 + 0.025 * sw, -0.295, 0.105), w);
            *finger_curl += w * 12.0;
        };

        match clip {
            MotionClipId::IdleBreath | MotionClipId::ImpulseStress => {}
            MotionClipId::Jogging => add_jog(
                1.0,
                t,
                &mut pelvis_off,
                &mut pel_roll,
                &mut pel_yaw,
                &mut sp_pitch,
                &mut sp_yaw,
                &mut head_pitch,
                &mut l_foot_tgt,
                &mut r_foot_tgt,
                &mut l_foot_pitch,
                &mut r_foot_pitch,
                &mut l_hand_char,
                &mut r_hand_char,
                &mut finger_curl,
            ),
            MotionClipId::JumpLand => add_jump(
                t,
                &mut pelvis_off,
                &mut pel_pitch,
                &mut sp_pitch,
                &mut head_pitch,
                &mut l_foot_tgt,
                &mut r_foot_tgt,
                &mut l_foot_pitch,
                &mut r_foot_pitch,
                &mut l_hand_char,
                &mut r_hand_char,
                &mut finger_curl,
            ),
            MotionClipId::HipWhip => add_whip(
                1.0,
                t,
                &mut pelvis_off,
                &mut pel_roll,
                &mut pel_yaw,
                &mut sp_roll,
                &mut sp_yaw,
                &mut head_yaw,
                &mut l_hand_char,
                &mut r_hand_char,
                &mut finger_curl,
            ),
            MotionClipId::DeepSquat => {
                let s = (0.5 - 0.5 * (2.0 * PI * (3.0 / ForgeRanges::CLIP_DURATION_SEC) * t).cos())
                    .powf(1.25);
                pelvis_off += self.char_vec(0.0, -0.19 * s, -0.065 * s);
                pel_pitch += 12.0 * s;
                sp_pitch += 14.0 * s;
                head_pitch += -9.0 * s;
                l_hand_char = l_hand_char.lerp(Vec3::new(0.18, -0.15, 0.26), s);
                r_hand_char = r_hand_char.lerp(Vec3::new(-0.18, -0.15, 0.26), s);
                finger_curl += 22.0 * s;
            }
            MotionClipId::FullShowcase => {
                let lt = t.rem_euclid(ForgeRanges::CLIP_DURATION_SEC);
                let w_j = smoothstep01(0.36, 0.56, lt) * (1.0 - smoothstep01(1.52, 1.72, lt));
                if w_j > 1e-4 {
                    add_jog(
                        w_j,
                        lt - 0.38,
                        &mut pelvis_off,
                        &mut pel_roll,
                        &mut pel_yaw,
                        &mut sp_pitch,
                        &mut sp_yaw,
                        &mut head_pitch,
                        &mut l_foot_tgt,
                        &mut r_foot_tgt,
                        &mut l_foot_pitch,
                        &mut r_foot_pitch,
                        &mut l_hand_char,
                        &mut r_hand_char,
                        &mut finger_curl,
                    );
                }
                if (1.72..3.22).contains(&lt) {
                    add_jump(
                        lt - 1.72,
                        &mut pelvis_off,
                        &mut pel_pitch,
                        &mut sp_pitch,
                        &mut head_pitch,
                        &mut l_foot_tgt,
                        &mut r_foot_tgt,
                        &mut l_foot_pitch,
                        &mut r_foot_pitch,
                        &mut l_hand_char,
                        &mut r_hand_char,
                        &mut finger_curl,
                    );
                }
                let w_w = smoothstep01(3.22, 3.40, lt) * (1.0 - smoothstep01(3.90, 4.10, lt));
                if w_w > 1e-4 {
                    add_whip(
                        w_w,
                        lt - 3.22,
                        &mut pelvis_off,
                        &mut pel_roll,
                        &mut pel_yaw,
                        &mut sp_roll,
                        &mut sp_yaw,
                        &mut head_yaw,
                        &mut l_hand_char,
                        &mut r_hand_char,
                        &mut finger_curl,
                    );
                }
            }
        }

        // 1. Spine Chain
        let q_pel = self.char_rot(pel_pitch, pel_roll, pel_yaw);
        self.set_world_pos(actor, pose, "M_Hips", pelvis_off);
        self.set_world_rot(actor, pose, "M_Hips", q_pel);
        let mut q_cum = q_pel;
        for (sn, fr) in [
            ("M_Spine1", 0.20f32),
            ("M_Spine2", 0.25),
            ("M_Spine3", 0.28),
            ("M_Spine4", 0.27),
        ] {
            let q_seg = self.char_rot(sp_pitch * fr, sp_roll * fr, sp_yaw * fr);
            self.set_world_rot(actor, pose, sn, q_seg);
            q_cum = (q_cum * q_seg).normalize();
        }
        let q_sp4 = q_cum;
        self.set_world_rot(actor, pose, "M_Neck", self.char_rot(head_pitch * 0.4, 0.0, head_yaw * 0.4));
        self.set_world_rot(actor, pose, "M_Head", self.char_rot(head_pitch * 0.6, 0.0, head_yaw * 0.6));

        // Update world matrices so hip & shoulder positions reflect updated spine!
        pose.recompute_world(actor);

        // 2. 2-Bone Foot-Locked Barefoot Leg IK
        self.solve_leg(
            actor,
            pose,
            "L",
            self.leg_l,
            l_foot_tgt,
            l_foot_pitch,
            self.flat_foot_pitch_l,
            self.flat_toe_pitch_l,
            q_pel,
        );
        self.solve_leg(
            actor,
            pose,
            "R",
            self.leg_r,
            r_foot_tgt,
            r_foot_pitch,
            self.flat_foot_pitch_r,
            self.flat_toe_pitch_r,
            q_pel,
        );

        // 3. 2-Bone Anatomical Arm IK
        let sp4_p = self
            .bone_map
            .get("M_Spine4")
            .map(|&i| pose.world_pos(i))
            .unwrap_or(Vec3::Y * 1.15);
        self.solve_arm(actor, pose, "L", self.arm_l, l_hand_char, finger_curl, sp4_p, q_sp4);
        self.solve_arm(actor, pose, "R", self.arm_r, r_hand_char, finger_curl, sp4_p, q_sp4);

        // 4. Apply user / AI interactive Bone Pose Authoring Euler Overrides!
        for (bname, &euler_deg) in bone_overrides {
            if let Some(&bi) = self.bone_map.get(bname) {
                let q_ov = Quat::from_euler(
                    glam::EulerRot::YXZ,
                    euler_deg[1].to_radians(),
                    euler_deg[0].to_radians(),
                    euler_deg[2].to_radians(),
                );
                pose.local_rot[bi] = (pose.local_rot[bi] * q_ov).normalize();
            }
        }

        pose.recompute_world(actor);
        self.update_biomech_telemetry(actor, pose, None);
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_leg(
        &self,
        actor: &ForgeActor,
        pose: &mut PoseBuffer,
        side: &str,
        lc: LimbCache,
        mut f_tgt: Vec3,
        f_pitch: f32,
        base_flat_pitch: f32,
        base_toe_pitch: f32,
        q_pel: Quat,
    ) {
        let Some(th_i) = lc.b1 else { return };
        let sgn = if side == "L" { 1.0f32 } else { -1.0 };

        // Exact calibrated geometric toe-span lift during plantarflexion (f_pitch > 0)
        // so toes NEVER penetrate floor AND landing starts flush without 25mm float!
        if f_pitch > 0.01 {
            let span = self.zones.toe_fwd_span.max(0.14);
            f_tgt += Vec3::Y * (span * f_pitch.clamp(0.0, 50.0).to_radians().sin());
        }

        // Convert world foot target into unshifted skeleton world space (pose.world_pos includes root_y_offset)
        let hip_p = pose.world_pos(th_i) - Vec3::Y * pose.root_y_offset;
        let pole_k = self.char_vec(sgn * 0.11, 0.0, 1.0);
        let (knee_p, ankle_p) = Self::solve_2bone_ik(hip_p, f_tgt, lc.l1, lc.l2, pole_k);

        let q_th = Quat::from_rotation_arc(lc.u10, (knee_p - hip_p).normalize_or_zero());
        let q_sh = Quat::from_rotation_arc(lc.u20, (ankle_p - knee_p).normalize_or_zero());

        self.set_world_rot_exact(actor, pose, &format!("{side}_Thigh"), q_th, q_pel);
        self.set_world_rot_exact(actor, pose, &format!("{side}_Thigh_twistX1"), q_th, q_pel);
        self.set_world_rot_exact(
            actor,
            pose,
            &format!("{side}_Thigh_SR"),
            Quat::IDENTITY.slerp(q_th, 0.45),
            q_pel,
        );
        self.set_world_rot_exact(actor, pose, &format!("{side}_Shin"), q_sh, q_th);
        self.set_world_rot_exact(
            actor,
            pose,
            &format!("{side}_Knee_SR"),
            q_th.slerp(q_sh, 0.45),
            q_th,
        );

        let q_ft = self.char_rot(base_flat_pitch + f_pitch, 0.0, sgn * 4.0);
        self.set_world_rot_exact(actor, pose, &format!("{side}_Foot"), q_ft, q_sh);
        self.set_world_rot_exact(
            actor,
            pose,
            &format!("{side}_Toe"),
            self.char_rot(base_toe_pitch + f_pitch * 0.65, 0.0, sgn * 4.0),
            q_ft,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_arm(
        &self,
        actor: &ForgeActor,
        pose: &mut PoseBuffer,
        side: &str,
        ac: LimbCache,
        h_char: Vec3,
        finger_curl: f32,
        sp4_p_shifted: Vec3,
        q_sp4: Quat,
    ) {
        let Some(ua_i) = ac.b1 else { return };
        let sgn = if side == "L" { 1.0f32 } else { -1.0 };
        let q_clav = (q_sp4 * self.char_rot((h_char.z * 16.0).clamp(-4.0, 6.0), sgn * 3.5, 0.0))
            .normalize();
        self.set_world_rot_exact(actor, pose, &format!("{side}_Clavicle"), q_clav, q_sp4);

        // Update clavicle child world pos
        pose.recompute_world(actor);
        let sh_p = pose.world_pos(ua_i);
        let w_tgt = sp4_p_shifted + q_sp4 * self.char_vec(h_char.x, h_char.y, h_char.z);
        let pole_e = q_sp4 * self.char_vec(sgn * 0.34, -0.28, -1.0);
        let (elbow_p, wrist_p) = Self::solve_2bone_ik(sh_p, w_tgt, ac.l1, ac.l2, pole_e);

        let u_ua = (elbow_p - sh_p).normalize_or_zero();
        let u_fa = (wrist_p - elbow_p).normalize_or_zero();
        let q_ua = Quat::from_rotation_arc(ac.u10, u_ua);
        let q_fa = Quat::from_rotation_arc(ac.u20, u_fa);

        self.set_world_rot_exact(actor, pose, &format!("{side}_UpperArm"), q_ua, q_clav);
        self.set_world_rot_exact(actor, pose, &format!("{side}_UpperArm_twistX1"), q_ua, q_clav);
        self.set_world_rot_exact(
            actor,
            pose,
            &format!("{side}_UpperArm_SR"),
            q_clav.slerp(q_ua, 0.50),
            q_clav,
        );
        self.set_world_rot_exact(actor, pose, &format!("{side}_Forearm"), q_fa, q_ua);

        // Strictly right-handed det == +1 target hand basis matching build_limb (e1=distal, e2=pinky-index, e3=e1 x e2)
        let back_dir = q_sp4 * self.char_vec(0.0, -0.15, -1.0);
        let e2_raw = back_dir - u_fa * back_dir.dot(u_fa);
        let e2_t = if e2_raw.length_squared() > 1e-5 {
            e2_raw.normalize()
        } else {
            -self.char_forward
        };
        let e3_t = u_fa.cross(e2_t).normalize_or_zero();
        let e2_ortho = e3_t.cross(u_fa).normalize_or_zero();
        let basis = glam::Mat3::from_cols(u_fa, e2_ortho, e3_t);
        let q_hand = (Quat::from_mat3(&basis) * ac.hand_rest_frame_inv).normalize();

        self.set_world_rot_exact(
            actor,
            pose,
            &format!("{side}_Forearm_twistX1"),
            q_fa.slerp(q_hand, 0.55),
            q_fa,
        );
        self.set_world_rot_exact(actor, pose, &format!("{side}_Hand"), q_hand, q_fa);

        // Anatomical inward finger curl toward the palm:
        // palm_dir points inward toward body centerline (-sgn * char_left),
        // curl_ax = u_fa x palm_dir guarantees +curl_rad ALWAYS curls fingertips toward palm (NEVER backwards!).
        let palm_dir = (q_sp4 * self.char_vec(-sgn, 0.0, 0.12)).normalize_or_zero();
        let curl_ax_raw = u_fa.cross(palm_dir);
        let curl_ax = if curl_ax_raw.length_squared() > 1e-5 {
            curl_ax_raw.normalize()
        } else {
            e2_ortho
        };

        let smul = [0.65f32, 0.85, 0.55];
        for (fi, fname) in ["Index", "Middle", "Ring", "Pinky"].iter().enumerate() {
            let fs = 0.85 + 0.10 * fi as f32;
            let mut qp = q_hand;
            for (si, seg) in ["F02", "F03", "F04"].iter().enumerate() {
                let qs = (Quat::from_axis_angle(curl_ax, (finger_curl * fs * smul[si]).to_radians())
                    * qp)
                    .normalize();
                self.set_world_rot_exact(actor, pose, &format!("{side}_{fname}_{seg}"), qs, qp);
                qp = qs;
            }
        }
        let mut qtp = q_hand;
        let th_ax = (curl_ax * 0.72 + palm_dir * 0.45).normalize_or_zero();
        let t_mul = [0.45f32, 0.55, 0.40];
        for (si, seg) in ["F01", "F02", "F03"].iter().enumerate() {
            let qs = (Quat::from_axis_angle(th_ax, (finger_curl * t_mul[si]).to_radians()) * qtp)
                .normalize();
            self.set_world_rot_exact(actor, pose, &format!("{side}_Thumb_{seg}"), qs, qtp);
            qtp = qs;
        }
    }

    fn set_world_rot(&self, actor: &ForgeActor, pose: &mut PoseBuffer, name: &str, world_delta: Quat) {
        let Some(&bi) = self.bone_map.get(name) else {
            return;
        };
        let b = &actor.skeleton.bones[bi];
        let q_loc = b.rest_world_rot.inverse() * world_delta * b.rest_world_rot;
        pose.local_rot[bi] = (b.rest_local_rot * q_loc).normalize();
    }

    fn set_world_rot_exact(
        &self,
        actor: &ForgeActor,
        pose: &mut PoseBuffer,
        name: &str,
        desired_world_delta: Quat,
        parent_world_delta: Quat,
    ) {
        let Some(&bi) = self.bone_map.get(name) else {
            return;
        };
        let b = &actor.skeleton.bones[bi];
        let local_delta = parent_world_delta.inverse() * desired_world_delta;
        let q_loc = b.rest_world_rot.inverse() * local_delta * b.rest_world_rot;
        pose.local_rot[bi] = (b.rest_local_rot * q_loc).normalize();
    }

    fn set_world_pos(&self, actor: &ForgeActor, pose: &mut PoseBuffer, name: &str, world_offset: Vec3) {
        let Some(&bi) = self.bone_map.get(name) else {
            return;
        };
        let b = &actor.skeleton.bones[bi];
        let local_off = match b.parent {
            Some(pi) => actor.skeleton.bones[pi]
                .rest_world_mat
                .inverse()
                .transform_vector3(world_offset),
            None => world_offset,
        };
        pose.local_pos[bi] = b.rest_local_pos + local_off;
    }

    /// Unified 15 mm ground-contact threshold used identically for grounding AND support polygon (M-06).
    pub const GROUND_CONTACT_TOL_M: f32 = 0.015;

    /// Computes symmetric Winter CoM, post-morph/post-skinning ground contacts, airborne flag,
    /// and exact 2D convex-hull support polygon for ALL avatars and ALL motion paths (M-06, M-07).
    pub fn update_biomech_telemetry(
        &mut self,
        actor: &ForgeActor,
        pose: &PoseBuffer,
        deformed: Option<&[DeformedSubMesh]>,
    ) {
        // Strictly symmetric Winter anatomical segment weights summing to 1.000!
        let weights: [(&str, f32); 16] = [
            ("M_Hips", 0.142),
            ("M_Spine2", 0.205),
            ("M_Spine4", 0.136),
            ("M_Head", 0.081),
            ("L_Thigh", 0.100),
            ("R_Thigh", 0.100),
            ("L_Shin", 0.0465),
            ("R_Shin", 0.0465),
            ("L_Foot", 0.0145),
            ("R_Foot", 0.0145),
            ("L_UpperArm", 0.028),
            ("R_UpperArm", 0.028),
            ("L_Forearm", 0.022),
            ("R_Forearm", 0.022),
            ("L_Hand", 0.007),
            ("R_Hand", 0.007),
        ];
        let mut sum_w = 0.0f32;
        let mut com = Vec3::ZERO;
        for (bn, w) in weights {
            if let Some(&bi) = self.bone_map.get(bn) {
                com += pose.world_pos(bi) * w;
                sum_w += w;
            }
        }
        if sum_w > 1e-4 {
            com /= sum_w;
        } else if let Some(vrm) = actor.vrm_meta.as_ref() {
            let vrm_weights: [(&str, f32); 16] = [
                ("hips", 0.142),
                ("spine", 0.205),
                ("chest", 0.136),
                ("head", 0.081),
                ("leftUpperLeg", 0.100),
                ("rightUpperLeg", 0.100),
                ("leftLowerLeg", 0.0465),
                ("rightLowerLeg", 0.0465),
                ("leftFoot", 0.0145),
                ("rightFoot", 0.0145),
                ("leftUpperArm", 0.028),
                ("rightUpperArm", 0.028),
                ("leftLowerArm", 0.022),
                ("rightLowerArm", 0.022),
                ("leftHand", 0.007),
                ("rightHand", 0.007),
            ];
            for (bn, w) in vrm_weights {
                if let Some(&bi) = vrm.humanoid_bones.get(bn) {
                    if bi < pose.world_mats.len() {
                        com += pose.world_pos(bi) * w;
                        sum_w += w;
                    }
                }
            }
            if sum_w > 1e-4 {
                com /= sum_w;
            }
        }
        if sum_w <= 1e-4 {
            // Generic mesh centroid fallback for static/custom actors
            let mut acc = Vec3::ZERO;
            let mut cnt = 0u64;
            if let Some(defs) = deformed {
                for d in defs {
                    for &p in &d.positions {
                        acc += p;
                        cnt += 1;
                    }
                }
            } else {
                for sm in &actor.submeshes {
                    for &p in &sm.base_positions {
                        acc += p + Vec3::new(0.0, pose.root_y_offset, 0.0);
                        cnt += 1;
                    }
                }
            }
            if cnt > 0 {
                com = acc / cnt as f32;
            }
        }
        let com_ground = Vec3::new(com.x, 0.002, com.z);

        let tol = Self::GROUND_CONTACT_TOL_M;
        let has_foot_zones = !self.zones.left_heel.is_empty()
            || !self.zones.left_metatarsal.is_empty()
            || !self.zones.right_heel.is_empty()
            || !self.zones.right_metatarsal.is_empty();

        let (left_grounded, right_grounded, all_contacts) = if has_foot_zones {
            let eval_zone_contacts = |zones: &[FootVertexZone], out_pts: &mut Vec<Vec2>| -> f32 {
                let mut min_y = f32::INFINITY;
                for &vz in zones {
                    // M-06: Prefer exact post-morph, post-skinning world positions when available!
                    let p = if let Some(defs) = deformed {
                        defs[vz.submesh_idx].positions[vz.vert_idx]
                    } else {
                        let sm = &actor.submeshes[vz.submesh_idx];
                        let mp = sm.base_positions[vz.vert_idx];
                        let j = sm.skin_joints[vz.vert_idx];
                        let w = sm.skin_weights[vz.vert_idx];
                        let mut wp = Vec3::ZERO;
                        for k in 0..4 {
                            if w[k] > 1e-6 {
                                let ji = j[k] as usize;
                                let m = if let Some(&ibm) = sm.skin_inv_binds.get(&j[k]) {
                                    pose.world_mats[ji] * ibm
                                } else {
                                    pose.skin_mats[ji]
                                };
                                wp += m.transform_point3(mp) * w[k];
                            }
                        }
                        wp
                    };
                    if p.y < min_y {
                        min_y = p.y;
                    }
                    // Unified 15 mm threshold for BOTH grounding and support polygon!
                    if p.y <= tol {
                        out_pts.push(Vec2::new(p.x, p.z));
                    }
                }
                min_y
            };

            let mut contact_pts_l = Vec::new();
            let mut contact_pts_r = Vec::new();
            let l_min_y = eval_zone_contacts(&self.zones.left_heel, &mut contact_pts_l)
                .min(eval_zone_contacts(&self.zones.left_metatarsal, &mut contact_pts_l))
                .min(eval_zone_contacts(&self.zones.left_toe, &mut contact_pts_l));
            let r_min_y = eval_zone_contacts(&self.zones.right_heel, &mut contact_pts_r)
                .min(eval_zone_contacts(&self.zones.right_metatarsal, &mut contact_pts_r))
                .min(eval_zone_contacts(&self.zones.right_toe, &mut contact_pts_r));

            let lg = l_min_y <= tol && !contact_pts_l.is_empty();
            let rg = r_min_y <= tol && !contact_pts_r.is_empty();
            let mut pts = Vec::new();
            if lg {
                pts.extend_from_slice(&contact_pts_l);
            }
            if rg {
                pts.extend_from_slice(&contact_pts_r);
            }
            (lg, rg, pts)
        } else {
            // M-07: Generic/VRM1 avatar ground contact detection using actual left/right foot bone weights
            // (so crossed legs or trailing skirts NEVER misclassify foot grounding!).
            let mut left_foot_bones: Vec<usize> = Vec::new();
            let mut right_foot_bones: Vec<usize> = Vec::new();
            if let Some(vrm) = actor.vrm_meta.as_ref() {
                for k in ["leftFoot", "leftToes"] {
                    if let Some(&bi) = vrm.humanoid_bones.get(k) {
                        left_foot_bones.push(bi);
                    }
                }
                for k in ["rightFoot", "rightToes"] {
                    if let Some(&bi) = vrm.humanoid_bones.get(k) {
                        right_foot_bones.push(bi);
                    }
                }
            }
            if left_foot_bones.is_empty() && right_foot_bones.is_empty() {
                for (bi, b) in actor.skeleton.bones.iter().enumerate() {
                    let low = b.name.to_ascii_lowercase();
                    if low.contains("foot") || low.contains("toe") || low.contains("ankle") {
                        // M4-04: Recognize Blender (.L/.R), Mixamo/Unity (Left/Right), Maya/UE (_L/_R, -L/-R)!
                        let is_left = low.contains("left")
                            || low.starts_with("l_")
                            || low.starts_with("l.")
                            || low.ends_with("_l")
                            || low.ends_with(".l")
                            || low.ends_with("-l");
                        let is_right = low.contains("right")
                            || low.starts_with("r_")
                            || low.starts_with("r.")
                            || low.ends_with("_r")
                            || low.ends_with(".r")
                            || low.ends_with("-r");
                        if is_left && !is_right {
                            left_foot_bones.push(bi);
                        } else if is_right && !is_left {
                            right_foot_bones.push(bi);
                        }
                    }
                }
            }
            // M4-04: Fill any missing side independently from the OPPOSITE X-side of `com.x`
            // (distinct from already-matched foot bones!) so neither side is silently left empty or duplicated!
            if (left_foot_bones.is_empty() || right_foot_bones.is_empty())
                && !actor.skeleton.bones.is_empty()
            {
                let mut bone_heights: Vec<(usize, f32, f32)> = actor
                    .skeleton
                    .bones
                    .iter()
                    .enumerate()
                    .filter(|(_, b)| b.is_skinned)
                    .map(|(bi, _)| {
                        let wp = pose.world_pos(bi);
                        (bi, wp.y, wp.x)
                    })
                    .collect();
                bone_heights.sort_by(|a, b| a.1.total_cmp(&b.1));
                if left_foot_bones.is_empty() {
                    // M4-04 + M7-02 + L8-02: Pick strictly on the opposite side of com.x using full `usize` indices!
                    let want_gt_com = if !right_foot_bones.is_empty() {
                        let rx = right_foot_bones
                            .iter()
                            .map(|&bi| pose.world_pos(bi).x)
                            .sum::<f32>()
                            / right_foot_bones.len() as f32;
                        rx < com.x
                    } else {
                        true
                    };
                    if let Some((bi, _, _)) = bone_heights.iter().copied().find(|(bi, _, bx)| {
                        let side_ok = if want_gt_com {
                            *bx > com.x + 1e-4
                        } else {
                            *bx < com.x - 1e-4
                        };
                        side_ok && !right_foot_bones.contains(bi)
                    }) {
                        left_foot_bones.push(bi);
                    }
                }
                if right_foot_bones.is_empty() {
                    // M4-04 + M7-02 + L8-02: Pick strictly on the opposite side of com.x using full `usize` indices!
                    let want_gt_com = if !left_foot_bones.is_empty() {
                        let lx = left_foot_bones
                            .iter()
                            .map(|&bi| pose.world_pos(bi).x)
                            .sum::<f32>()
                            / left_foot_bones.len() as f32;
                        lx < com.x
                    } else {
                        false
                    };
                    if let Some((bi, _, _)) = bone_heights.iter().copied().find(|(bi, _, bx)| {
                        let side_ok = if want_gt_com {
                            *bx > com.x + 1e-4
                        } else {
                            *bx < com.x - 1e-4
                        };
                        side_ok && !left_foot_bones.contains(bi)
                    }) {
                        right_foot_bones.push(bi);
                    }
                }
            }
            let has_named_feet = !left_foot_bones.is_empty() || !right_foot_bones.is_empty();
            let mut pts_l = Vec::new();
            let mut pts_r = Vec::new();
            if let Some(defs) = deformed {
                for (sm, d) in actor.submeshes.iter().zip(defs.iter()) {
                    if has_named_feet && sm.is_skinned {
                        for (vi, &p) in d.positions.iter().enumerate() {
                            if p.y > tol {
                                continue;
                            }
                            let j = sm.skin_joints[vi];
                            let w = sm.skin_weights[vi];
                            let mut lw = 0.0f32;
                            let mut rw = 0.0f32;
                            for k in 0..4 {
                                let ji = j[k] as usize;
                                if left_foot_bones.contains(&ji) {
                                    lw += w[k];
                                }
                                if right_foot_bones.contains(&ji) {
                                    rw += w[k];
                                }
                            }
                            if lw >= 0.25 && lw >= rw {
                                pts_l.push(Vec2::new(p.x, p.z));
                            } else if rw >= 0.25 {
                                pts_r.push(Vec2::new(p.x, p.z));
                            }
                        }
                    } else if !has_named_feet {
                        // Unskinned static mesh / procedural fallback mannequin: use body vertices <= 15mm
                        for &p in &d.positions {
                            if p.y <= tol {
                                if p.x >= com.x {
                                    pts_l.push(Vec2::new(p.x, p.z));
                                } else {
                                    pts_r.push(Vec2::new(p.x, p.z));
                                }
                            }
                        }
                    }
                }
            }
            let lg = !pts_l.is_empty();
            let rg = !pts_r.is_empty();
            let mut pts = pts_l;
            pts.extend_from_slice(&pts_r);
            (lg, rg, pts)
        };

        let is_airborne = !left_grounded && !right_grounded;
        let hull_2d = convex_hull_2d(&all_contacts);
        let poly: Vec<Vec3> = hull_2d.iter().map(|p| Vec3::new(p.x, 0.002, p.y)).collect();
        let in_support =
            !is_airborne && point_in_convex_polygon_2d(Vec2::new(com.x, com.z), &hull_2d);

        self.biomech = BiomechTelemetry {
            com_world: com,
            com_ground,
            support_polygon: poly,
            com_in_support: in_support,
            is_airborne,
            left_grounded,
            right_grounded,
        };
    }

    /// Universal rig-agnostic procedural motion evaluator for ALL non-Alet humanoid rigs
    /// (Endfield `Bip001_*`, Silver Palace UE5 `pelvis`/`spine_01`/`thigh_l`, VRM 1.0, Mixamo,
    /// and custom catalog characters) so built-in showcase/jog/jump/whip/squat/idle clips drive
    /// real clothing chains, soft-tissue 240 Hz jiggle, and 3D TetFEM on EVERY character!
    pub fn evaluate_universal_procedural_pose(
        &mut self,
        actor: &ForgeActor,
        rig: &crate::rig_resolver::UniversalRigMap,
        pose: &mut PoseBuffer,
        clip: MotionClipId,
        t: f32,
        allow_arm_relax: bool,
    ) {
        pose.reset_to_rest(actor);
        if !rig.is_humanoid() {
            pose.recompute_world(actor);
            return;
        }
        let skel = &actor.skeleton;
        let (char_left, char_fwd) = rig.char_axes(actor);
        let pitch_ax = Vec3::Y.cross(char_fwd).normalize_or_zero();
        let pitch_ax = if pitch_ax.length_squared() > 1e-6 {
            pitch_ax
        } else {
            char_left
        };
        let u_rot = |pitch_deg: f32, roll_deg: f32, yaw_deg: f32| -> Quat {
            Quat::from_axis_angle(Vec3::Y, yaw_deg.to_radians())
                * Quat::from_axis_angle(char_fwd, roll_deg.to_radians())
                * Quat::from_axis_angle(pitch_ax, pitch_deg.to_radians())
        };
        let u_vec = |left_m: f32, up_m: f32, fwd_m: f32| -> Vec3 {
            char_left * left_m + Vec3::Y * up_m + char_fwd * fwd_m
        };
        // Exact parent-rest-frame similarity transform: works identically on UE5, Bip001, and VRM!
        let apply_bone_delta = |pose: &mut PoseBuffer, bi_opt: Option<usize>, world_dq: Quat| {
            let Some(bi) = bi_opt else {
                return;
            };
            if world_dq.angle_between(Quat::IDENTITY) < 1e-5 {
                return;
            }
            let p_rest_rot = skel.bones[bi]
                .parent
                .map(|p| skel.bones[p].rest_world_rot)
                .unwrap_or(Quat::IDENTITY);
            let local_dq = (p_rest_rot.inverse() * world_dq * p_rest_rot).normalize();
            pose.local_rot[bi] = (local_dq * pose.local_rot[bi]).normalize();
        };
        let apply_pelvis_shift = |pose: &mut PoseBuffer, hips_bi: usize, world_off: Vec3| {
            if world_off.length_squared() < 1e-10 {
                return;
            }
            let (p_rest_rot, p_scale) = skel.bones[hips_bi]
                .parent
                .map(|p| {
                    let s = skel.bones[p]
                        .rest_world_mat
                        .x_axis
                        .truncate()
                        .length()
                        .max(1e-4);
                    (skel.bones[p].rest_world_rot, s)
                })
                .unwrap_or((Quat::IDENTITY, 1.0));
            let local_off = (p_rest_rot.inverse() * world_off) / p_scale;
            if local_off.is_finite() {
                pose.local_pos[hips_bi] = skel.bones[hips_bi].rest_local_pos + local_off;
            }
        };

        let h_scale = (actor.height().clamp(0.9, 2.2) / 1.62).clamp(0.6, 1.35);

        let mut pelvis_off = Vec3::ZERO;
        let (mut pel_pitch, mut pel_roll, mut pel_yaw) = (0.0f32, 0.0f32, 0.0f32);
        let (mut sp_pitch, mut sp_roll, mut sp_yaw) = (0.8f32, 0.0f32, 0.0f32);
        let (mut head_pitch, mut head_yaw) = (0.0f32, 0.0f32);
        let (mut l_hip_pitch, mut r_hip_pitch) = (0.0f32, 0.0f32);
        let (mut l_knee_bend, mut r_knee_bend) = (0.0f32, 0.0f32);
        let (mut l_arm_swing, mut r_arm_swing) = (0.0f32, 0.0f32);
        let (mut l_elbow_bend, mut r_elbow_bend) = (10.0f32, 10.0f32);
        let mut air_y = 0.0f32;

        // Subtle breathing baseline on every clip
        let breath = (2.0 * PI * (2.0 / ForgeRanges::CLIP_DURATION_SEC) * t).sin();
        sp_pitch += -1.0 * breath;
        pelvis_off += u_vec(0.0, 0.0025 * h_scale * breath, 0.0);

        let add_jog = |w: f32,
                       tj: f32,
                       pelvis_off: &mut Vec3,
                       pel_roll: &mut f32,
                       pel_yaw: &mut f32,
                       sp_pitch: &mut f32,
                       sp_yaw: &mut f32,
                       head_pitch: &mut f32,
                       l_hip_pitch: &mut f32,
                       r_hip_pitch: &mut f32,
                       l_knee_bend: &mut f32,
                       r_knee_bend: &mut f32,
                       l_arm_swing: &mut f32,
                       r_arm_swing: &mut f32,
                       l_elbow_bend: &mut f32,
                       r_elbow_bend: &mut f32| {
            let ph = 2.0 * PI * (6.0 / ForgeRanges::CLIP_DURATION_SEC) * tj;
            let bounce = (-0.018 + 0.028 * (2.0 * ph - 0.55).sin()) * h_scale;
            *pelvis_off += u_vec(0.018 * h_scale * ph.sin(), bounce, 0.010 * h_scale) * w;
            *pel_roll += w * 4.5 * ph.sin();
            *pel_yaw += w * 8.0 * ph.cos();
            *sp_yaw += w * (-12.0 * ph.cos());
            *sp_pitch += w * (5.5 + 1.8 * (2.0 * ph).sin());
            *head_pitch += w * (-3.0);

            let s_l = ph.sin();
            let s_r = -s_l;
            // Negative thigh pitch swings thigh forward; positive knee bend flexes calf backward!
            *l_hip_pitch += w * (-28.0 * s_l);
            *r_hip_pitch += w * (-28.0 * s_r);
            *l_knee_bend += w * (10.0 + 38.0 * s_l.max(0.0) + 12.0 * (-s_l).max(0.0));
            *r_knee_bend += w * (10.0 + 38.0 * s_r.max(0.0) + 12.0 * (-s_r).max(0.0));
            // Counter-swing arms
            *l_arm_swing += w * (-26.0 * s_r);
            *r_arm_swing += w * (-26.0 * s_l);
            *l_elbow_bend += w * 38.0;
            *r_elbow_bend += w * 38.0;
        };

        let add_jump = |tj: f32,
                        pelvis_off: &mut Vec3,
                        pel_pitch: &mut f32,
                        sp_pitch: &mut f32,
                        head_pitch: &mut f32,
                        l_hip_pitch: &mut f32,
                        r_hip_pitch: &mut f32,
                        l_knee_bend: &mut f32,
                        r_knee_bend: &mut f32,
                        l_arm_swing: &mut f32,
                        r_arm_swing: &mut f32,
                        l_elbow_bend: &mut f32,
                        r_elbow_bend: &mut f32,
                        air_y: &mut f32| {
            let cyc = tj.rem_euclid(1.50);
            const T_CROUCH: f32 = 0.36;
            const T_AIR: f32 = 0.38;
            const T_LAND: f32 = 0.76;
            const G: f32 = 9.81;
            let v0 = 0.5 * G * T_AIR;
            if cyc < T_CROUCH {
                let u = cyc / T_CROUCH;
                let zj = (T_CROUCH * v0 * (u * u * u - u * u) - 0.045 * (PI * u).sin().powi(2))
                    * h_scale;
                let cr2 = ((-zj / (0.145 * h_scale)).max(0.0)).powi(2).min(1.0);
                *pelvis_off += u_vec(0.0, zj, -0.055 * h_scale * cr2);
                *pel_pitch += 12.0 * cr2;
                *sp_pitch += 14.0 * cr2;
                *head_pitch += -8.0 * cr2;
                *l_hip_pitch += -34.0 * cr2;
                *r_hip_pitch += -34.0 * cr2;
                *l_knee_bend += 58.0 * cr2;
                *r_knee_bend += 58.0 * cr2;
                *l_arm_swing += 18.0 * cr2;
                *r_arm_swing += 18.0 * cr2;
            } else if cyc < T_CROUCH + T_AIR {
                let tau = cyc - T_CROUCH;
                let u_air = (tau / T_AIR).clamp(0.0, 1.0);
                let zj = (v0 * tau - 0.5 * G * tau * tau) * h_scale;
                let arc = (PI * u_air).sin().powi(2);
                *air_y = zj.max(0.0);
                *pelvis_off += u_vec(0.0, zj, 0.0);
                *pel_pitch += -4.0 * arc;
                *sp_pitch += -6.0 * arc;
                *l_hip_pitch += -22.0 * arc;
                *r_hip_pitch += -22.0 * arc;
                *l_knee_bend += 46.0 * arc;
                *r_knee_bend += 46.0 * arc;
                *l_arm_swing += -36.0 * arc;
                *r_arm_swing += -36.0 * arc;
                *l_elbow_bend += 24.0 * arc;
                *r_elbow_bend += 24.0 * arc;
            } else {
                let u = ((cyc - (T_CROUCH + T_AIR)) / T_LAND).clamp(0.0, 1.0);
                let om = 1.0 - u;
                let zj = (-v0 * T_LAND * u * (om * om * om)) * h_scale;
                let imp2 = ((-zj / (0.150 * h_scale)).max(0.0)).powi(2).min(1.0);
                *pelvis_off += u_vec(0.0, zj, -0.055 * h_scale * imp2);
                *pel_pitch += 12.0 * imp2;
                *sp_pitch += 14.0 * imp2;
                *head_pitch += -7.0 * imp2;
                *l_hip_pitch += -34.0 * imp2;
                *r_hip_pitch += -34.0 * imp2;
                *l_knee_bend += 58.0 * imp2;
                *r_knee_bend += 58.0 * imp2;
            }
        };

        let add_whip = |w: f32,
                        tw: f32,
                        pelvis_off: &mut Vec3,
                        pel_roll: &mut f32,
                        pel_yaw: &mut f32,
                        sp_roll: &mut f32,
                        sp_yaw: &mut f32,
                        head_yaw: &mut f32,
                        l_hip_pitch: &mut f32,
                        r_hip_pitch: &mut f32,
                        l_knee_bend: &mut f32,
                        r_knee_bend: &mut f32| {
            let ph = 2.0 * PI * (9.0 / ForgeRanges::CLIP_DURATION_SEC) * tw;
            let sw = ph.sin();
            *pelvis_off +=
                u_vec(0.058 * h_scale * sw, (-0.014 + 0.010 * (2.0 * ph).cos()) * h_scale, 0.0) * w;
            *pel_roll += w * 9.0 * sw;
            *pel_yaw += w * 18.0 * (ph + 0.30).sin();
            *sp_yaw += w * (-22.0 * (ph + 0.08).sin());
            *sp_roll += w * (-7.0 * sw);
            *head_yaw += w * (10.0 * (ph + 0.08).sin());
            *l_hip_pitch += w * (-6.0 * sw);
            *r_hip_pitch += w * (6.0 * sw);
            *l_knee_bend += w * (8.0 + 6.0 * sw.max(0.0));
            *r_knee_bend += w * (8.0 + 6.0 * (-sw).max(0.0));
        };

        match clip {
            MotionClipId::IdleBreath | MotionClipId::ImpulseStress => {
                let sway = (2.0 * PI * (1.0 / ForgeRanges::CLIP_DURATION_SEC) * t).sin();
                pelvis_off += u_vec(0.012 * h_scale * sway, 0.0, 0.0);
                pel_roll += 1.6 * sway;
                sp_roll += -1.4 * sway;
                head_yaw += 2.2 * sway;
            }
            MotionClipId::Jogging => add_jog(
                1.0,
                t,
                &mut pelvis_off,
                &mut pel_roll,
                &mut pel_yaw,
                &mut sp_pitch,
                &mut sp_yaw,
                &mut head_pitch,
                &mut l_hip_pitch,
                &mut r_hip_pitch,
                &mut l_knee_bend,
                &mut r_knee_bend,
                &mut l_arm_swing,
                &mut r_arm_swing,
                &mut l_elbow_bend,
                &mut r_elbow_bend,
            ),
            MotionClipId::JumpLand => add_jump(
                t,
                &mut pelvis_off,
                &mut pel_pitch,
                &mut sp_pitch,
                &mut head_pitch,
                &mut l_hip_pitch,
                &mut r_hip_pitch,
                &mut l_knee_bend,
                &mut r_knee_bend,
                &mut l_arm_swing,
                &mut r_arm_swing,
                &mut l_elbow_bend,
                &mut r_elbow_bend,
                &mut air_y,
            ),
            MotionClipId::HipWhip => add_whip(
                1.0,
                t,
                &mut pelvis_off,
                &mut pel_roll,
                &mut pel_yaw,
                &mut sp_roll,
                &mut sp_yaw,
                &mut head_yaw,
                &mut l_hip_pitch,
                &mut r_hip_pitch,
                &mut l_knee_bend,
                &mut r_knee_bend,
            ),
            MotionClipId::DeepSquat => {
                let s = (0.5 - 0.5 * (2.0 * PI * (3.0 / ForgeRanges::CLIP_DURATION_SEC) * t).cos())
                    .powf(1.25);
                pelvis_off += u_vec(0.0, -0.18 * h_scale * s, -0.06 * h_scale * s);
                pel_pitch += 12.0 * s;
                sp_pitch += 14.0 * s;
                head_pitch += -9.0 * s;
                l_hip_pitch += -48.0 * s;
                r_hip_pitch += -48.0 * s;
                l_knee_bend += 82.0 * s;
                r_knee_bend += 82.0 * s;
                l_arm_swing += -40.0 * s;
                r_arm_swing += -40.0 * s;
            }
            MotionClipId::FullShowcase => {
                let lt = t.rem_euclid(ForgeRanges::CLIP_DURATION_SEC);
                let w_j = smoothstep01(0.36, 0.56, lt) * (1.0 - smoothstep01(1.52, 1.72, lt));
                if w_j > 1e-4 {
                    add_jog(
                        w_j,
                        lt - 0.38,
                        &mut pelvis_off,
                        &mut pel_roll,
                        &mut pel_yaw,
                        &mut sp_pitch,
                        &mut sp_yaw,
                        &mut head_pitch,
                        &mut l_hip_pitch,
                        &mut r_hip_pitch,
                        &mut l_knee_bend,
                        &mut r_knee_bend,
                        &mut l_arm_swing,
                        &mut r_arm_swing,
                        &mut l_elbow_bend,
                        &mut r_elbow_bend,
                    );
                }
                if (1.72..3.22).contains(&lt) {
                    add_jump(
                        lt - 1.72,
                        &mut pelvis_off,
                        &mut pel_pitch,
                        &mut sp_pitch,
                        &mut head_pitch,
                        &mut l_hip_pitch,
                        &mut r_hip_pitch,
                        &mut l_knee_bend,
                        &mut r_knee_bend,
                        &mut l_arm_swing,
                        &mut r_arm_swing,
                        &mut l_elbow_bend,
                        &mut r_elbow_bend,
                        &mut air_y,
                    );
                }
                let w_w = smoothstep01(3.22, 3.40, lt) * (1.0 - smoothstep01(3.90, 4.10, lt));
                if w_w > 1e-4 {
                    add_whip(
                        w_w,
                        lt - 3.22,
                        &mut pelvis_off,
                        &mut pel_roll,
                        &mut pel_yaw,
                        &mut sp_roll,
                        &mut sp_yaw,
                        &mut head_yaw,
                        &mut l_hip_pitch,
                        &mut r_hip_pitch,
                        &mut l_knee_bend,
                        &mut r_knee_bend,
                    );
                }
            }
        }

        // 1. Pelvis, Spine, Chest, Neck, Head
        if let Some(hips_bi) = rig.hips {
            apply_pelvis_shift(pose, hips_bi, pelvis_off);
            apply_bone_delta(pose, Some(hips_bi), u_rot(pel_pitch, pel_roll, pel_yaw));
        }
        let has_distinct_chest = rig.chest.is_some() && rig.chest != rig.spine;
        if has_distinct_chest {
            apply_bone_delta(pose, rig.spine, u_rot(sp_pitch * 0.45, sp_roll * 0.45, sp_yaw * 0.45));
            apply_bone_delta(pose, rig.chest, u_rot(sp_pitch * 0.55, sp_roll * 0.55, sp_yaw * 0.55));
        } else {
            apply_bone_delta(pose, rig.spine.or(rig.chest), u_rot(sp_pitch, sp_roll, sp_yaw));
        }
        apply_bone_delta(pose, rig.neck, u_rot(head_pitch * 0.4, 0.0, head_yaw * 0.4));
        apply_bone_delta(pose, rig.head, u_rot(head_pitch * 0.6, 0.0, head_yaw * 0.6));

        // 2. Legs (counter-rotate thighs against pelvis pitch/roll so stance stays upright)
        apply_bone_delta(
            pose,
            rig.l_thigh,
            u_rot(l_hip_pitch - pel_pitch * 0.75, -pel_roll * 0.65, -pel_yaw * 0.45),
        );
        apply_bone_delta(
            pose,
            rig.r_thigh,
            u_rot(r_hip_pitch - pel_pitch * 0.75, -pel_roll * 0.65, -pel_yaw * 0.45),
        );
        apply_bone_delta(pose, rig.l_shin, u_rot(l_knee_bend, 0.0, 0.0));
        apply_bone_delta(pose, rig.r_shin, u_rot(r_knee_bend, 0.0, 0.0));
        apply_bone_delta(pose, rig.l_foot, u_rot(-(l_hip_pitch + l_knee_bend) * 0.65, 0.0, 0.0));
        apply_bone_delta(pose, rig.r_foot, u_rot(-(r_hip_pitch + r_knee_bend) * 0.65, 0.0, 0.0));

        // 3. Arms (natural T-pose/A-pose relaxation + dynamic swing)
        if allow_arm_relax {
            for (ua_opt, fa_opt, swing_deg, elbow_deg) in [
                (rig.l_upper_arm, rig.l_forearm, l_arm_swing, l_elbow_bend),
                (rig.r_upper_arm, rig.r_forearm, r_arm_swing, r_elbow_bend),
            ] {
                if let (Some(ua), Some(fa)) = (ua_opt, fa_opt) {
                    let arm_dir = (skel.bones[fa].rest_world_pos - skel.bones[ua].rest_world_pos)
                        .normalize_or_zero();
                    let mut q_ua = u_rot(swing_deg, 0.0, 0.0);
                    if arm_dir.length_squared() > 0.5 && arm_dir.y > -0.58 {
                        let down_ax = arm_dir.cross(Vec3::NEG_Y).normalize_or_zero();
                        if down_ax.length_squared() > 0.25 {
                            let relax_deg = ((-0.68 - arm_dir.y).clamp(0.0, 0.75) * 48.0).min(38.0);
                            q_ua = (q_ua * Quat::from_axis_angle(down_ax, relax_deg.to_radians()))
                                .normalize();
                        }
                    }
                    apply_bone_delta(pose, Some(ua), q_ua);
                    // Bend elbow naturally forward (`-pitch` lifts forearm forward/up)
                    apply_bone_delta(pose, Some(fa), u_rot(-elbow_deg, 0.0, 0.0));
                }
            }
        }

        // 4. Floor contact compensation: keep feet above floor on crouch/squat/jog while preserving jump arc!
        pose.recompute_world(actor);
        if let (Some(hips_bi), Some(lf), Some(rf)) = (rig.hips, rig.l_foot, rig.r_foot) {
            let rest_min_y = skel.bones[lf]
                .rest_world_pos
                .y
                .min(skel.bones[rf].rest_world_pos.y);
            let cur_min_y =
                (pose.world_pos(lf).y - pose.root_y_offset).min(pose.world_pos(rf).y - pose.root_y_offset);
            let desired_min_y = rest_min_y + air_y;
            let corr_y = desired_min_y - cur_min_y;
            if corr_y.abs() > 1e-4 && corr_y.is_finite() {
                let adj = pelvis_off + Vec3::Y * corr_y.clamp(-0.35 * h_scale, 0.45 * h_scale);
                apply_pelvis_shift(pose, hips_bi, adj);
                pose.recompute_world(actor);
            }
        }
    }
}

/// Andrew's monotone chain 2D convex hull (CCW order) for exact ground support polygon.
fn convex_hull_2d(points: &[Vec2]) -> Vec<Vec2> {
    if points.len() < 3 {
        return points.to_vec();
    }
    let mut pts = points.to_vec();
    pts.sort_by(|a, b| a.x.total_cmp(&b.x).then_with(|| a.y.total_cmp(&b.y)));
    pts.dedup_by(|a, b| (*a - *b).length_squared() < 1e-8);
    if pts.len() < 3 {
        return pts;
    }
    let cross = |o: Vec2, a: Vec2, b: Vec2| (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
    let mut lower = Vec::new();
    for p in &pts {
        while lower.len() >= 2 && cross(lower[lower.len() - 2], lower[lower.len() - 1], *p) <= 0.0 {
            lower.pop();
        }
        lower.push(*p);
    }
    let mut upper = Vec::new();
    for p in pts.iter().rev() {
        while upper.len() >= 2 && cross(upper[upper.len() - 2], upper[upper.len() - 1], *p) <= 0.0 {
            upper.pop();
        }
        upper.push(*p);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

/// Exact CCW convex polygon containment check (zero arbitrary bounding-box margin!).
fn point_in_convex_polygon_2d(p: Vec2, poly: &[Vec2]) -> bool {
    if poly.len() < 3 {
        return false;
    }
    for i in 0..poly.len() {
        let a = poly[i];
        let b = poly[(i + 1) % poly.len()];
        let cross = (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x);
        if cross < -1e-6 {
            return false;
        }
    }
    true
}

fn smoothstep01(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}
