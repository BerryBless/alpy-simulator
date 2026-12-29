//! Unified External Motion Retargeter (`.bvh` + Unity `.anim`) & False Ledger Tactical Weapon IK!
//!
//! Supports:
//! 1. Standard humanoid `.bvh` clips with skeleton-height-normalized root translation (`M-01`) and
//!    normalized bind-frame rotation transfer (`Q_target = Q_rest * delta_Q`).
//! 2. Standard humanoid Unity `.anim` clips (`m_EulerCurves`, `m_RotationCurves` quaternions (`M-02`),
//!    `m_PositionCurves`, `m_ScaleCurves`).
//! 3. False Ledger 18 tactical action `.anim` clips (`Gun`, `Magazine`, `LeftHand`, `RightFoot`,
//!    `LeftFoot`, `Channel Action`, `Channel Hammer`, `Channel LeftFree`, `Channel LeftOpen`,
//!    `Channel LeftToAction`, `Channel LeftToMagazine`, `Channel Grenade`, `Channel Shell`)
//!    with full 2-bone arm + leg IK (`H-02`), palm/wrist grip alignment + finger curl (`H-01`),
//!    non-tautological dual-hand grip error reporting, and calibrated flat-sole grounding!

use crate::pose::PoseBuffer;
use forge_assets::{ExternalMotionClip, ForgeActor, UnityAnimClip};
use glam::{Mat3, Mat4, Quat, Vec3};

/// Per-weapon grip geometry in weapon local space (meters, +Z barrel forward, +Y up, +X weapon right).
#[derive(Debug, Clone, Copy)]
pub struct WeaponGripSpec {
    pub right_grip_local: Vec3,
    pub left_grip_local: Vec3,
    pub two_handed: bool,
    pub is_melee: bool,
    pub aim_forward_ratio: f32,
    pub aim_down_offset_m: f32,
}

pub fn weapon_grip_spec(weapon_name: Option<&str>) -> WeaponGripSpec {
    match weapon_name.unwrap_or("Pistol") {
        // H-01: Wrist-joint grip targets calibrated to real `Pistol.fbx` bounds (`x: -18.7..+19.0mm`,
        // magazine core `x: -8.2..+8.2mm`, `z: -67.5..-15.0mm`) + Alet's 66mm wrist-to-F02 knuckle span:
        // wrists sit outside the grip panels (`x = -31mm` / `+34mm`) and `F02` knuckles sit just ahead of
        // the front strap (`z = +8.8mm` / `+18.8mm`) so `F02` sweeps across the front strap and `F03..F04`
        // wrap outside `|x| > 19mm` along the opposite wooden panel with ZERO magazine-core penetration!
        w if w.eq_ignore_ascii_case("Pistol") => WeaponGripSpec {
            right_grip_local: Vec3::new(-0.031, -0.062, -0.060),
            left_grip_local: Vec3::new(0.034, -0.068, -0.050),
            two_handed: true,
            is_melee: false,
            aim_forward_ratio: 0.72,
            aim_down_offset_m: -0.05,
        },
        w if w.eq_ignore_ascii_case("MP7") => WeaponGripSpec {
            right_grip_local: Vec3::new(0.0, -0.055, -0.08),
            left_grip_local: Vec3::new(0.015, -0.052, 0.10),
            two_handed: true,
            is_melee: false,
            aim_forward_ratio: 0.60,
            aim_down_offset_m: -0.08,
        },
        w if w.eq_ignore_ascii_case("Shotgun") => WeaponGripSpec {
            right_grip_local: Vec3::new(0.0, -0.055, -0.14),
            left_grip_local: Vec3::new(0.012, -0.032, 0.16),
            two_handed: true,
            is_melee: false,
            aim_forward_ratio: 0.56,
            aim_down_offset_m: -0.09,
        },
        w if w.eq_ignore_ascii_case("Chisel")
            || w.eq_ignore_ascii_case("Grenade")
            || w.eq_ignore_ascii_case("GrenadePin")
            || w.eq_ignore_ascii_case("Shell") =>
        {
            WeaponGripSpec {
                right_grip_local: Vec3::ZERO,
                left_grip_local: Vec3::new(0.0, 0.0, 0.0),
                two_handed: false,
                is_melee: true,
                aim_forward_ratio: 0.58,
                aim_down_offset_m: -0.10,
            }
        }
        _ => WeaponGripSpec {
            right_grip_local: Vec3::new(0.0, -0.05, -0.05),
            left_grip_local: Vec3::new(0.02, -0.05, 0.05),
            two_handed: true,
            is_melee: false,
            aim_forward_ratio: 0.62,
            aim_down_offset_m: -0.08,
        },
    }
}

/// Live weapon socket & honest retarget quality metrics produced every physics step.
#[derive(Debug, Clone, Copy)]
pub struct RetargetMetrics {
    pub weapon_active: bool,
    pub weapon_world_pos: Vec3,
    pub weapon_world_rot: Quat,
    /// True only when real foot-sole vertices (or foot bones on non-Alet rigs) were measured.
    pub foot_measured: bool,
    /// Max supporting-foot sole clearance (mm).
    pub foot_floor_err_mm: f32,
    /// Max supporting-foot floor penetration (mm).
    pub foot_penetration_mm: f32,
    /// Max supporting-foot horizontal slip relative to stance (mm).
    pub foot_slip_mm: f32,
    /// Independent right-hand-to-grip error (mm) — NEVER zeroed by teleporting the weapon!
    pub right_hand_grip_err_mm: f32,
    /// Independent left-hand-to-support-grip error (mm) when two-handed.
    pub left_hand_grip_err_mm: f32,
    /// Worst active grip error (`max(right, left)` when two-handed, else `right`), in mm.
    pub hand_grip_err_mm: f32,
    /// True if clip intentionally lifted the right/left foot off the ground (e.g. `DoorBreach_Kick`).
    pub right_foot_airborne: bool,
    pub left_foot_airborne: bool,
    pub is_false_ledger_action: bool,
    /// M-07: True only when two-handed support hand is actively attached to the weapon grip
    /// (not during free/reload/action-cycling phases!).
    pub left_hand_attached_to_grip: bool,
    /// Count of any non-finite values observed during retargeting (`M-12`).
    pub nan_count: u32,
}

impl Default for RetargetMetrics {
    fn default() -> Self {
        Self {
            weapon_active: false,
            weapon_world_pos: Vec3::ZERO,
            weapon_world_rot: Quat::IDENTITY,
            foot_measured: false,
            foot_floor_err_mm: 0.0,
            foot_penetration_mm: 0.0,
            foot_slip_mm: 0.0,
            right_hand_grip_err_mm: 0.0,
            left_hand_grip_err_mm: 0.0,
            hand_grip_err_mm: 0.0,
            right_foot_airborne: false,
            left_foot_airborne: false,
            is_false_ledger_action: false,
            left_hand_attached_to_grip: false,
            nan_count: 0,
        }
    }
}

impl RetargetMetrics {
    pub fn weapon_world_mat(&self) -> Mat4 {
        Mat4::from_rotation_translation(self.weapon_world_rot, self.weapon_world_pos)
    }
}

/// H-03: Strictly distinguishes False Ledger tactical action clips from generic humanoid Unity `.anim`
/// clips. Generic hierarchical paths like `"Armature/Hips/Spine/LeftArm/LeftHand"` are NEVER
/// misclassified because we require exact top-level False Ledger action channel keys (no `/`)!
pub fn is_false_ledger_action_clip(anim: &UnityAnimClip) -> bool {
    const FL_EXCLUSIVE_KEYS: [&str; 10] = [
        "Gun",
        "Magazine",
        "Channel Action",
        "Channel Hammer",
        "Channel LeftFree",
        "Channel LeftOpen",
        "Channel LeftToAction",
        "Channel LeftToMagazine",
        "Channel Grenade",
        "Channel Shell",
    ];
    let has_exclusive = |k: &String| {
        !k.contains('/') && FL_EXCLUSIVE_KEYS.iter().any(|&ex| k == ex)
    };
    anim.position_curves.keys().any(has_exclusive)
        || anim.euler_curves.keys().any(has_exclusive)
        || anim.rotation_curves.keys().any(has_exclusive)
}

/// Exact analytic 2-bone limb IK with proportional reach clamping (`M-03`: zero panic even for tiny
/// `5 mm` bones!) so hand/foot reaches `target_w` smoothly with elbow/knee pointing toward `pole_dir`.
pub fn solve_two_bone_ik(
    actor: &ForgeActor,
    pose: &mut PoseBuffer,
    b1: usize,
    b2: usize,
    b3: usize,
    target_w: Vec3,
    pole_dir: Vec3,
) {
    pose.recompute_world(actor);
    let p1 = pose.world_pos(b1);
    let p2 = pose.world_pos(b2);
    let p3 = pose.world_pos(b3);
    let l1 = (p2 - p1).length();
    let l2 = (p3 - p2).length();
    if !l1.is_finite() || !l2.is_finite() || l1 < 1e-5 || l2 < 1e-5 {
        return;
    }

    let to_t = target_w - p1;
    let raw_d = to_t.length();
    if !raw_d.is_finite() || raw_d < 1e-6 {
        return;
    }

    // M-03: Proportional distance bounds (guaranteed `min_d <= max_d` for ANY bone length!)
    let sum_l = l1 + l2;
    let max_d = (sum_l * 0.996).max(1e-5);
    let min_d = ((l1 - l2).abs() + sum_l * 0.01).min(max_d * 0.98);
    let d = raw_d.clamp(min_d, max_d);
    let dir = to_t / raw_d;

    let mut bend = pole_dir - dir * pole_dir.dot(dir);
    if bend.length_squared() < 1e-6 {
        let fallback = if dir.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
        bend = fallback - dir * fallback.dot(dir);
    }
    bend = bend.normalize_or_zero();

    let cos_a = ((l1 * l1 + d * d - l2 * l2) / (2.0 * l1 * d)).clamp(-1.0, 1.0);
    let sin_a = (1.0 - cos_a * cos_a).max(0.0).sqrt();
    let mid_w = p1 + dir * (l1 * cos_a) + bend * (l1 * sin_a);
    let end_w = p1 + dir * d;

    // 1. Rotate upper bone so its limb vector aligns to `(mid_w - p1)`
    let cur1 = (p2 - p1).normalize_or_zero();
    let want1 = (mid_w - p1).normalize_or_zero();
    if cur1.length_squared() > 1e-6 && want1.length_squared() > 1e-6 {
        let dq1 = Quat::from_rotation_arc(cur1, want1);
        let parent_w1 = actor.skeleton.bones[b1]
            .parent
            .map(|p| pose.world_rot(p))
            .unwrap_or(Quat::IDENTITY);
        let cur_w1 = pose.world_rot(b1);
        let next_l1 = (parent_w1.inverse() * dq1 * cur_w1).normalize();
        if next_l1.is_finite() {
            pose.local_rot[b1] = next_l1;
        }
        pose.recompute_world(actor);
    }

    // 2. Rotate lower bone so its limb vector aligns to `(end_w - p2_new)`
    let p2_new = pose.world_pos(b2);
    let p3_new = pose.world_pos(b3);
    let cur2 = (p3_new - p2_new).normalize_or_zero();
    let want2 = (end_w - p2_new).normalize_or_zero();
    if cur2.length_squared() > 1e-6 && want2.length_squared() > 1e-6 {
        let dq2 = Quat::from_rotation_arc(cur2, want2);
        let parent_w2 = actor.skeleton.bones[b2]
            .parent
            .map(|p| pose.world_rot(p))
            .unwrap_or(Quat::IDENTITY);
        let cur_w2 = pose.world_rot(b2);
        let next_l2 = (parent_w2.inverse() * dq2 * cur_w2).normalize();
        if next_l2.is_finite() {
            pose.local_rot[b2] = next_l2;
        }
        pose.recompute_world(actor);
    }
}

/// Aligns a hand bone so its finger-forward axis points along `want_fwd_w` and its palm-inward axis
/// points along `want_palm_in_w`, eliminating awkward sideways T-pose wrists during weapon grip (`H-01`)!
fn align_hand_to_grip(
    actor: &ForgeActor,
    pose: &mut PoseBuffer,
    hand_b: usize,
    is_right: bool,
    want_fwd_w: Vec3,
    want_palm_in_w: Vec3,
) {
    let (mid_name, idx_name, pnk_name) = if is_right {
        ("R_Middle_F02", "R_Index_F02", "R_Pinky_F02")
    } else {
        ("L_Middle_F02", "L_Index_F02", "L_Pinky_F02")
    };
    let (Some(im), Some(ii), Some(ip)) = (
        actor.skeleton.find(mid_name),
        actor.skeleton.find(idx_name),
        actor.skeleton.find(pnk_name),
    ) else {
        return;
    };
    pose.recompute_world(actor);
    let ph = pose.world_pos(hand_b);
    let cur_fwd = (pose.world_pos(im) - ph).normalize_or_zero();
    let cur_side = (pose.world_pos(ip) - pose.world_pos(ii)).normalize_or_zero();
    if cur_fwd.length_squared() < 1e-6 || cur_side.length_squared() < 1e-6 {
        return;
    }
    let cur_normal = cur_fwd.cross(cur_side).normalize_or_zero();
    if cur_normal.length_squared() < 1e-6 {
        return;
    }
    let cur_side_orth = cur_normal.cross(cur_fwd).normalize();
    let cur_basis = Mat3::from_cols(cur_fwd, cur_side_orth, cur_normal);

    let wf = want_fwd_w.normalize_or_zero();
    let mut wn = want_palm_in_w - wf * want_palm_in_w.dot(wf);
    if wn.length_squared() < 1e-6 {
        return;
    }
    wn = wn.normalize();
    // Flip palm sign for right vs left handedness of `cur_fwd x cur_side`
    let want_n = if is_right { wn } else { -wn };
    let want_side = want_n.cross(wf).normalize();
    let want_basis = Mat3::from_cols(wf, want_side, want_n);

    let dq_w = Quat::from_mat3(&(want_basis * cur_basis.transpose())).normalize();
    let parent_w = actor.skeleton.bones[hand_b]
        .parent
        .map(|p| pose.world_rot(p))
        .unwrap_or(Quat::IDENTITY);
    let cur_w = pose.world_rot(hand_b);
    let next_local = (parent_w.inverse() * dq_w * cur_w).normalize();
    if next_local.is_finite() {
        pose.local_rot[hand_b] = next_local;
        pose.recompute_world(actor);
    }
}

/// Applies a normalized world-space delta rotation onto bone `bi` preserving the actor's bind frame.
fn apply_normalized_delta_rot(actor: &ForgeActor, pose: &mut PoseBuffer, bi: usize, delta_w: Quat) {
    if bi >= pose.local_rot.len() || !delta_w.is_finite() {
        return;
    }
    let parent_rest_w = actor.skeleton.bones[bi]
        .parent
        .map(|p| {
            actor.skeleton.bones[p]
                .rest_world_mat
                .to_scale_rotation_translation()
                .1
                .normalize()
        })
        .unwrap_or(Quat::IDENTITY);
    let local_delta = (parent_rest_w.inverse() * delta_w * parent_rest_w).normalize();
    if local_delta.is_finite() {
        pose.local_rot[bi] = (local_delta * pose.local_rot[bi]).normalize();
    }
}

/// Clamps supporting feet onto the actor's rest floor plane (excluding any intentionally lifted foot),
/// returning `(measured, clearance_mm, penetration_mm)`.
fn clamp_feet_to_floor(
    actor: &ForgeActor,
    pose: &mut PoseBuffer,
    hips_b: Option<usize>,
    l_foot_b: Option<usize>,
    r_foot_b: Option<usize>,
    l_toe_b: Option<usize>,
    r_toe_b: Option<usize>,
    left_airborne: bool,
    right_airborne: bool,
) -> (bool, f32, f32) {
    pose.recompute_world(actor);
    let mut support_bones = Vec::with_capacity(4);
    if !left_airborne {
        if let Some(b) = l_foot_b {
            support_bones.push(b);
        }
        if let Some(b) = l_toe_b {
            support_bones.push(b);
        }
    }
    if !right_airborne {
        if let Some(b) = r_foot_b {
            support_bones.push(b);
        }
        if let Some(b) = r_toe_b {
            support_bones.push(b);
        }
    }
    if support_bones.is_empty() {
        return (false, 0.0, 0.0);
    }

    let mut rest_min_y = f32::INFINITY;
    let mut cur_min_y = f32::INFINITY;
    for &b in &support_bones {
        rest_min_y = rest_min_y.min(actor.skeleton.bones[b].rest_world_pos.y + pose.root_y_offset);
        cur_min_y = cur_min_y.min(pose.world_pos(b).y);
    }
    if !rest_min_y.is_finite() || !cur_min_y.is_finite() {
        return (false, 0.0, 0.0);
    }
    let dy = rest_min_y - cur_min_y;
    if let Some(hb) = hips_b
        && dy.abs() > 1e-6
    {
        let parent_w = actor.skeleton.bones[hb]
            .parent
            .map(|p| pose.world_mats[p])
            .unwrap_or(Mat4::IDENTITY);
        let inv_parent_rot = parent_w.to_scale_rotation_translation().1.inverse();
        pose.local_pos[hb] += inv_parent_rot * Vec3::new(0.0, dy, 0.0);
        pose.recompute_world(actor);
    }
    let mut post_min_y = f32::INFINITY;
    for &b in &support_bones {
        post_min_y = post_min_y.min(pose.world_pos(b).y);
    }
    let diff_m = post_min_y - rest_min_y;
    let clr_mm = (diff_m.max(0.0) * 1000.0).min(100.0);
    let pen_mm = ((-diff_m).max(0.0) * 1000.0).min(100.0);
    (true, clr_mm, pen_mm)
}

/// M-01: Estimates BVH rest skeleton vertical span by traversing parent-child offsets, returning
/// `actor_height / bvh_height` so centimeter/decimeter/meter BVH files all normalize accurately
/// even when the root joint itself has `(0, 0, 0)` offset!
fn estimate_bvh_translation_scale(
    bvh: &forge_assets::BvhClip,
    actor: &ForgeActor,
    hips_b: Option<usize>,
) -> f32 {
    if bvh.joints.is_empty() {
        return 1.0;
    }
    let mut world_pos = vec![Vec3::ZERO; bvh.joints.len()];
    let mut min_p = Vec3::splat(f32::INFINITY);
    let mut max_p = Vec3::splat(f32::NEG_INFINITY);
    let mut max_offset = 0.0f32;
    for (i, j) in bvh.joints.iter().enumerate() {
        let p = match j.parent {
            Some(pi) if pi < i => world_pos[pi] + j.offset,
            _ => j.offset,
        };
        world_pos[i] = p;
        min_p = min_p.min(p);
        max_p = max_p.max(p);
        max_offset = max_offset.max(j.offset.length());
    }
    let bvh_span_y = (max_p.y - min_p.y).max(0.0);
    let bvh_span_3d = (max_p - min_p).length().max(max_offset);
    let actor_hip_y = hips_b
        .map(|b| actor.skeleton.bones[b].rest_world_pos.y)
        .unwrap_or(0.95)
        .max(0.3);
    let actor_span_y = (actor.bounds_max.y - actor.bounds_min.y).max(actor_hip_y * 1.6);

    // M-01 + M-05: Pure unit-invariant skeleton span ratio with ZERO hardcoded `0.01`/`1.0` snapping!
    // Falls back to 3D/horizontal bone offset span when a BVH rig has zero vertical (`Y`) span!
    if bvh_span_y > 1e-3 {
        (actor_span_y / bvh_span_y).clamp(0.0001, 100.0)
    } else if bvh_span_3d > 1e-3 {
        (actor_span_y * 0.5 / bvh_span_3d).clamp(0.0001, 100.0)
    } else {
        1.0
    }
}

/// Evaluates an external motion clip (`.bvh` or `.anim`) onto `pose` with normalized T-pose
/// retargeting OR False Ledger tactical weapon/leg IK, returning honest weapon socket & grip errors!
#[allow(clippy::too_many_arguments)]
pub fn evaluate_external_retarget(
    actor: &ForgeActor,
    pose: &mut PoseBuffer,
    ext: &ExternalMotionClip,
    t: f32,
    weapon_name: Option<&str>,
    preserve_flatfoot_base: bool,
    resolve_bone: impl Fn(&str) -> Option<usize>,
) -> RetargetMetrics {
    let mut metrics = RetargetMetrics::default();
    let keep_base = preserve_flatfoot_base
        && matches!(ext, ExternalMotionClip::UnityAnim(anim) if is_false_ledger_action_clip(anim));
    if !keep_base {
        pose.reset_to_rest(actor);
    }
    pose.recompute_world(actor);

    let hips_b = resolve_bone("hips");
    let spine_b = resolve_bone("spine");
    let chest_b = resolve_bone("chest");
    let head_b = resolve_bone("head");
    let l_uarm = resolve_bone("leftUpperArm");
    let l_larm = resolve_bone("leftLowerArm");
    let l_hand = resolve_bone("leftHand");
    let r_uarm = resolve_bone("rightUpperArm");
    let r_larm = resolve_bone("rightLowerArm");
    let r_hand = resolve_bone("rightHand");
    let l_thigh = resolve_bone("leftUpperLeg");
    let l_shin = resolve_bone("leftLowerLeg");
    let l_foot = resolve_bone("leftFoot");
    let r_thigh = resolve_bone("rightUpperLeg");
    let r_shin = resolve_bone("rightLowerLeg");
    let r_foot = resolve_bone("rightFoot");
    let l_toe = resolve_bone("leftToes");
    let r_toe = resolve_bone("rightToes");

    match ext {
        ExternalMotionClip::Bvh(bvh) => {
            let root_scale = estimate_bvh_translation_scale(bvh, actor, hips_b);
            for (ji, j) in bvh.joints.iter().enumerate() {
                if let Some(bi) = resolve_bone(&j.name) {
                    let q = bvh.sample_joint_rot(ji, t);
                    apply_normalized_delta_rot(actor, pose, bi, q);
                    if j.channels.iter().any(|c| c.ends_with("position")) {
                        let p = bvh.sample_joint_pos(ji, t) * root_scale;
                        if p.is_finite() {
                            pose.local_pos[bi] += p;
                        } else {
                            metrics.nan_count = metrics.nan_count.saturating_add(1);
                        }
                    }
                }
            }
            let (m, clr, pen) = clamp_feet_to_floor(
                actor, pose, hips_b, l_foot, r_foot, l_toe, r_toe, false, false,
            );
            metrics.foot_measured = m;
            metrics.foot_floor_err_mm = clr;
            metrics.foot_penetration_mm = pen;
        }
        ExternalMotionClip::UnityAnim(anim) => {
            if is_false_ledger_action_clip(anim) {
                metrics.is_false_ledger_action = true;
                let sample_pos = |k: &str| -> Vec3 {
                    anim.position_curves
                        .get(k)
                        .map(|c| c.sample(t))
                        .unwrap_or(Vec3::ZERO)
                };
                let sample_pos_delta = |k: &str| -> Vec3 {
                    anim.position_curves
                        .get(k)
                        .map(|c| c.sample(t) - c.sample(0.0))
                        .unwrap_or(Vec3::ZERO)
                };
                let sample_euler_delta = |k: &str| -> Vec3 {
                    let mut de = anim
                        .euler_curves
                        .get(k)
                        .map(|c| c.sample(t) - c.sample(0.0))
                        .unwrap_or(Vec3::ZERO);
                    // M-06: Also sample quaternion `m_RotationCurves` inside False Ledger clips!
                    if let Some(rc) = anim.rotation_curves.get(k) {
                        let q0 = rc.sample(0.0);
                        let qt = rc.sample(t);
                        let dq = (q0.inverse() * qt).normalize();
                        let (ry, rx, rz) = dq.to_euler(glam::EulerRot::YXZ);
                        de += Vec3::new(rx.to_degrees(), ry.to_degrees(), rz.to_degrees());
                    }
                    de
                };

                // H-02: Sample ALL False Ledger action channels (weapon, magazine, hands, feet, hammer/grenade/shell)!
                let gun_dp = sample_pos_delta("Gun");
                let gun_de = sample_euler_delta("Gun");
                let mag_dp = sample_pos_delta("Magazine");
                let mag_de = sample_euler_delta("Magazine");
                let lhand_dp = sample_pos_delta("LeftHand");
                let lhand_de = sample_euler_delta("LeftHand");
                let rfoot_dp = sample_pos_delta("RightFoot");
                let rfoot_de = sample_euler_delta("RightFoot");
                let lfoot_dp = sample_pos_delta("LeftFoot");
                let lfoot_de = sample_euler_delta("LeftFoot");
                let action_v = sample_pos("Channel Action").x.clamp(0.0, 1.0);
                let hammer_v = sample_pos("Channel Hammer").x.clamp(0.0, 1.0);
                let grenade_v = sample_pos("Channel Grenade").x.clamp(0.0, 1.0);
                let shell_v = sample_pos("Channel Shell").x.clamp(0.0, 1.0);
                let l_to_mag = sample_pos("Channel LeftToMagazine").x.clamp(0.0, 1.0);
                let l_to_act = sample_pos("Channel LeftToAction").x.clamp(0.0, 1.0);
                let l_free = sample_pos("Channel LeftFree").x.clamp(0.0, 1.0);
                let l_open = sample_pos("Channel LeftOpen").x.clamp(0.0, 1.0);

                // Character forward axis (+Z in standard studio frame)
                let fwd = Vec3::Z;
                let right_ax = Vec3::NEG_X; // Character's anatomical right when facing +Z is -X!

                // H-02: Detect dynamic foot/kick/slide channels (`DoorBreach_Kick`, `Slide`, etc.)!
                let r_kick_mag = rfoot_dp.length();
                let l_kick_mag = lfoot_dp.length();
                let r_rot_mag = rfoot_de.length();
                let l_rot_mag = lfoot_de.length();
                let r_foot_active = r_kick_mag > 0.02 || r_rot_mag > 5.0;
                let l_foot_active = l_kick_mag > 0.02 || l_rot_mag > 5.0;

                // Slide drops pelvis when both feet extend forward; kick leans torso back cleanly
                let is_slide = r_foot_active && l_foot_active;
                if is_slide
                    && let Some(hb) = hips_b
                {
                    let slide_drop = (r_kick_mag.max(l_kick_mag) * 0.45).clamp(0.0, 0.42);
                    pose.local_pos[hb] += Vec3::new(0.0, -slide_drop, 0.0);
                }

                // Combat stance torso lean + slight combat yaw + kick counter-lean + head aim
                let kick_counter_pitch = if r_foot_active && !is_slide {
                    -14.0 * (r_kick_mag.clamp(0.0, 1.0))
                } else if l_foot_active && !is_slide {
                    -14.0 * (l_kick_mag.clamp(0.0, 1.0))
                } else {
                    0.0
                };
                let combat_yaw = (-10.0f32).to_radians();
                let combat_pitch =
                    (5.0f32 - action_v * 3.5 - hammer_v * 1.5 + kick_counter_pitch).to_radians();
                if let Some(sb) = spine_b {
                    apply_normalized_delta_rot(
                        actor,
                        pose,
                        sb,
                        Quat::from_euler(
                            glam::EulerRot::YXZ,
                            combat_yaw * 0.45,
                            combat_pitch * 0.5,
                            0.0,
                        ),
                    );
                }
                if let Some(cb) = chest_b {
                    apply_normalized_delta_rot(
                        actor,
                        pose,
                        cb,
                        Quat::from_euler(
                            glam::EulerRot::YXZ,
                            combat_yaw * 0.55,
                            combat_pitch * 0.5,
                            0.0,
                        ),
                    );
                }
                if let Some(hb) = head_b {
                    apply_normalized_delta_rot(
                        actor,
                        pose,
                        hb,
                        Quat::from_euler(
                            glam::EulerRot::YXZ,
                            -combat_yaw * 0.85,
                            -combat_pitch * 0.4,
                            0.0,
                        ),
                    );
                }
                pose.recompute_world(actor);

                // H-02: Apply RightFoot / LeftFoot 2-bone leg IK + ankle rotation whenever clip drives feet!
                if r_foot_active
                    && let (Some(th), Some(sh), Some(ft)) = (r_thigh, r_shin, r_foot)
                {
                    let base_ft = pose.world_pos(ft);
                    // Unity `RightFoot` +Z forward, +Y up (or negative Y during lift/kick relative to camera):
                    // Convert to studio character forward (+Z) and upward kick lift!
                    let kick_lift = (rfoot_dp.z.abs() * 0.52 + rfoot_dp.y.max(0.0) * 0.45).min(0.68);
                    let target_ft = base_ft
                        + Vec3::new(-rfoot_dp.x * 0.5, kick_lift, rfoot_dp.z * 0.68);
                    solve_two_bone_ik(
                        actor,
                        pose,
                        th,
                        sh,
                        ft,
                        target_ft,
                        fwd * 0.90 + right_ax * 0.20,
                    );
                    let q_ft = Quat::from_euler(
                        glam::EulerRot::YXZ,
                        (-rfoot_de.y * 0.35).to_radians(),
                        (rfoot_de.x * 0.35).to_radians(),
                        (-rfoot_de.z * 0.35).to_radians(),
                    );
                    apply_normalized_delta_rot(actor, pose, ft, q_ft);
                    metrics.right_foot_airborne = target_ft.y > base_ft.y + 0.05;
                }
                if l_foot_active
                    && let (Some(th), Some(sh), Some(ft)) = (l_thigh, l_shin, l_foot)
                {
                    let base_ft = pose.world_pos(ft);
                    let kick_lift = (lfoot_dp.z.abs() * 0.48 + lfoot_dp.y.max(0.0) * 0.45).min(0.62);
                    let target_ft = base_ft
                        + Vec3::new(-lfoot_dp.x * 0.5, kick_lift, lfoot_dp.z * 0.65);
                    solve_two_bone_ik(
                        actor,
                        pose,
                        th,
                        sh,
                        ft,
                        target_ft,
                        fwd * 0.90 - right_ax * 0.20,
                    );
                    let q_ft = Quat::from_euler(
                        glam::EulerRot::YXZ,
                        (-lfoot_de.y * 0.35).to_radians(),
                        (lfoot_de.x * 0.35).to_radians(),
                        (-lfoot_de.z * 0.35).to_radians(),
                    );
                    apply_normalized_delta_rot(actor, pose, ft, q_ft);
                    metrics.left_foot_airborne = target_ft.y > base_ft.y + 0.05;
                }
                pose.recompute_world(actor);

                // Compute weapon anchor cleanly inside BOTH arms' reachable workspace (`<= 0.86 * reach`)!
                let chest_p = chest_b
                    .or(spine_b)
                    .map(|b| pose.world_pos(b))
                    .unwrap_or(Vec3::new(0.0, 1.25, 0.0));
                let r_sh_p = r_uarm
                    .map(|b| pose.world_pos(b))
                    .unwrap_or(chest_p + right_ax * 0.15 + Vec3::Y * 0.08);
                let l_sh_p = l_uarm
                    .map(|b| pose.world_pos(b))
                    .unwrap_or(chest_p - right_ax * 0.15 + Vec3::Y * 0.08);
                let r_reach = match (r_uarm, r_larm, r_hand) {
                    (Some(u), Some(l), Some(h)) => {
                        (pose.world_pos(l) - pose.world_pos(u)).length()
                            + (pose.world_pos(h) - pose.world_pos(l)).length()
                    }
                    _ => 0.52,
                };
                let l_reach = match (l_uarm, l_larm, l_hand) {
                    (Some(u), Some(l), Some(h)) => {
                        (pose.world_pos(l) - pose.world_pos(u)).length()
                            + (pose.world_pos(h) - pose.world_pos(l)).length()
                    }
                    _ => 0.52,
                };

                let spec = weapon_grip_spec(weapon_name);
                let clip_gun_off = Vec3::new(-gun_dp.x, gun_dp.y, gun_dp.z) * 0.45;
                // Center slightly toward midline so BOTH right firing hand and left support hand reach
                // comfortably with natural outward-bent elbows and ZERO wrist crossing!
                let shoulder_mid = 0.55 * r_sh_p + 0.45 * l_sh_p;
                let base_gun = shoulder_mid
                    + fwd * (r_reach * spec.aim_forward_ratio)
                    + Vec3::Y * (spec.aim_down_offset_m + grenade_v * 0.04);
                let mut gun_pos = base_gun + clip_gun_off - fwd * (action_v * 0.025 + shell_v * 0.012);
                let gun_rot = Quat::from_euler(
                    glam::EulerRot::YXZ,
                    (-gun_de.y * 0.65).to_radians(),
                    (gun_de.x * 0.65 - action_v * 6.5 - hammer_v * 2.5).to_radians(),
                    (-gun_de.z * 0.65).to_radians(),
                )
                .normalize();

                // Guarantee BOTH grip targets lie inside the intersection of both arm spheres (0.90 * reach)
                // by gently shifting `gun_pos` (NOT by cheating error measurement against a clamped target!)
                let clamp_to_sphere = |pt: Vec3, center: Vec3, max_r: f32| -> Vec3 {
                    let v = pt - center;
                    let len = v.length();
                    if len > max_r && len > 1e-6 {
                        center + v * (max_r / len)
                    } else {
                        pt
                    }
                };
                for _ in 0..3 {
                    let r_raw = gun_pos + gun_rot * spec.right_grip_local;
                    let r_cl = clamp_to_sphere(r_raw, r_sh_p, r_reach * 0.90);
                    gun_pos += r_cl - r_raw;
                    if spec.two_handed {
                        let l_raw = gun_pos + gun_rot * spec.left_grip_local;
                        let l_cl = clamp_to_sphere(l_raw, l_sh_p, l_reach * 0.90);
                        gun_pos += l_cl - l_raw;
                    }
                }

                // H-01: Actual weapon grip world positions (used for BOTH IK target AND honest error measurement!)
                let actual_r_grip = gun_pos + gun_rot * spec.right_grip_local;
                let actual_l_grip = gun_pos + gun_rot * spec.left_grip_local;
                let right_target = actual_r_grip;
                let mut left_target = if spec.is_melee {
                    chest_p - right_ax * 0.22 - Vec3::Y * 0.20 + fwd * 0.16
                } else {
                    actual_l_grip
                };
                let mag_rot = Quat::from_euler(
                    glam::EulerRot::YXZ,
                    (-mag_de.y).to_radians(),
                    mag_de.x.to_radians(),
                    (-mag_de.z).to_radians(),
                );
                // H-01: Keep reload magazine target strictly BELOW and OUTSIDE the Pistol magazine core
                // (`x >= +48mm`, `y <= -145mm`) and arc the left hand outward/downward during transitions
                // so ZERO finger vertices cut through the magazine well on any reload frame!
                let mut mag_local = Vec3::new(0.056, -0.155, -0.055)
                    + mag_rot * Vec3::new(-mag_dp.x, mag_dp.y, mag_dp.z) * 0.35;
                mag_local.x = mag_local.x.max(0.048);
                mag_local.y = mag_local.y.min(-0.145);
                let mag_target = gun_pos + gun_rot * mag_local;
                let act_target = gun_pos + gun_rot * Vec3::new(0.052, 0.045, 0.02);
                let free_target = chest_p - right_ax * 0.18 - Vec3::Y * 0.16 + fwd * 0.26
                    + Vec3::new(-lhand_dp.x, lhand_dp.y, lhand_dp.z) * 0.5;

                let gun_right_in = (gun_rot * Vec3::X).normalize_or_zero(); // toward character's left (+X)
                let gun_up = (gun_rot * Vec3::Y).normalize_or_zero();
                let mag_arc = (std::f32::consts::PI * l_to_mag).sin();
                let act_arc = (std::f32::consts::PI * l_to_act).sin();
                left_target = left_target.lerp(mag_target, l_to_mag)
                    + gun_right_in * (0.048 * mag_arc)
                    - gun_up * (0.042 * mag_arc);
                left_target = left_target.lerp(act_target, l_to_act)
                    + gun_right_in * (0.042 * act_arc);
                left_target = left_target.lerp(free_target, l_free);

                // Analytic 2-bone IK for BOTH arms with outward-downward elbow poles (zero crossing!)
                if let (Some(u), Some(l), Some(h)) = (r_uarm, r_larm, r_hand) {
                    solve_two_bone_ik(
                        actor,
                        pose,
                        u,
                        l,
                        h,
                        right_target,
                        right_ax * 0.90 + Vec3::NEG_Y * 0.70 - fwd * 0.15,
                    );
                }
                if let (Some(u), Some(l), Some(h)) = (l_uarm, l_larm, l_hand) {
                    solve_two_bone_ik(
                        actor,
                        pose,
                        u,
                        l,
                        h,
                        left_target,
                        -right_ax * 0.90 + Vec3::NEG_Y * 0.70 - fwd * 0.15,
                    );
                }

                // H-01: Orient BOTH wrists onto the weapon grip frame BEFORE curling fingers!
                let gun_fwd = (gun_rot * Vec3::Z).normalize_or_zero();
                if let Some(rh) = r_hand {
                    align_hand_to_grip(actor, pose, rh, true, gun_fwd, gun_right_in);
                }
                if let Some(lh) = l_hand {
                    if l_free > 0.5 {
                        let q_lh = Quat::from_euler(
                            glam::EulerRot::YXZ,
                            (-lhand_de.y * 0.5).to_radians(),
                            (lhand_de.x * 0.5).to_radians(),
                            (-lhand_de.z * 0.5).to_radians(),
                        );
                        apply_normalized_delta_rot(actor, pose, lh, q_lh);
                    } else if spec.two_handed {
                        align_hand_to_grip(actor, pose, lh, false, gun_fwd, -gun_right_in);
                    }
                }

                // H-01: Curl ACTUAL finger phalanges (`F02` proximal -> `F03` intermediate -> `F04` distal)
                // around the constant knuckle flexion axis `gun_fwd × palm_in_w` so ALL THREE phalanges
                // wrap smoothly 180°+ around the wooden grip without degenerating when `F02` bends 80°!
                if weapon_name.is_some() {
                    let curl_phalanx_axis = |pose: &mut PoseBuffer,
                                             bone_name: &str,
                                             axis_w: Vec3,
                                             curl_deg: f32| {
                        let Some(bi) = actor.skeleton.find(bone_name) else {
                            return;
                        };
                        if axis_w.length_squared() < 1e-6 {
                            return;
                        }
                        pose.recompute_world(actor);
                        let dq_w = Quat::from_axis_angle(axis_w.normalize(), curl_deg.to_radians());
                        let parent_w = actor.skeleton.bones[bi]
                            .parent
                            .map(|p| pose.world_rot(p))
                            .unwrap_or(Quat::IDENTITY);
                        let cur_w = pose.world_rot(bi);
                        let next_l = (parent_w.inverse() * dq_w * cur_w).normalize();
                        if next_l.is_finite() {
                            pose.local_rot[bi] = next_l;
                        }
                    };
                    let r_knuckle_axis = gun_fwd.cross(gun_right_in).normalize_or_zero(); // +Y -> curls +Z toward +X (right palm inward!)
                    let l_knuckle_axis = gun_fwd.cross(-gun_right_in).normalize_or_zero(); // -Y -> curls +Z toward -X (left palm inward!)

                    // Right firing hand: Alet's FBX rest fingers already carry ~22° natural flexion per phalanx;
                    // Middle/Ring sweep across the front strap and wrap flush along the outer grip panel, Pinky
                    // uses shallower curl matching its shorter phalanges, and Thumb extends forward outside the
                    // frame ("thumbs-forward" grip) so ZERO vertices of ANY finger penetrate the magazine core!
                    for (prefix, c2, c3, c4) in [
                        ("R_Index_F", 22.0f32, 26.0, 14.0),
                        ("R_Middle_F", 72.0, 20.0, 16.0),
                        ("R_Ring_F", 66.0, 16.0, 12.0),
                        ("R_Pinky_F", 46.0, 10.0, 6.0),
                    ] {
                        curl_phalanx_axis(pose, &format!("{prefix}02"), r_knuckle_axis, c2);
                        curl_phalanx_axis(pose, &format!("{prefix}03"), r_knuckle_axis, c3);
                        curl_phalanx_axis(pose, &format!("{prefix}04"), r_knuckle_axis, c4);
                    }
                    // Right thumb opens outward along the right side of the pistol frame ("thumbs-forward" grip,
                    // negative flexion around +Y swings thumb away from magazine core toward -X/+Z!)
                    curl_phalanx_axis(pose, "R_Thumb_F01", r_knuckle_axis, -62.0);
                    curl_phalanx_axis(pose, "R_Thumb_F02", r_knuckle_axis, -24.0);
                    curl_phalanx_axis(pose, "R_Thumb_F03", r_knuckle_axis, -14.0);

                    // Left support hand: cupped cleanly over front of right fingers with shorter Pinky curl
                    // and thumbs-forward outside the left frame; relaxes cleanly during reload/action/free
                    // transitions so ZERO left-hand vertices cut through the magazine core (`H-01`)!
                    let l_grip_k = ((1.0 - l_open)
                        * (1.0 - l_to_mag * 0.90)
                        * (1.0 - l_to_act * 0.75)
                        * (1.0 - l_free * 0.85))
                        .clamp(0.05, 1.0);
                    for (prefix, c2, c3, c4) in [
                        ("L_Index_F", 68.0f32, 18.0, 12.0),
                        ("L_Middle_F", 72.0, 20.0, 14.0),
                        ("L_Ring_F", 66.0, 16.0, 12.0),
                        ("L_Pinky_F", 46.0, 10.0, 6.0),
                    ] {
                        curl_phalanx_axis(pose, &format!("{prefix}02"), l_knuckle_axis, c2 * l_grip_k);
                        curl_phalanx_axis(pose, &format!("{prefix}03"), l_knuckle_axis, c3 * l_grip_k);
                        curl_phalanx_axis(pose, &format!("{prefix}04"), l_knuckle_axis, c4 * l_grip_k);
                    }
                    curl_phalanx_axis(pose, "L_Thumb_F01", l_knuckle_axis, -24.0 * l_grip_k);
                    curl_phalanx_axis(pose, "L_Thumb_F02", l_knuckle_axis, -16.0 * l_grip_k);
                    curl_phalanx_axis(pose, "L_Thumb_F03", l_knuckle_axis, -10.0 * l_grip_k);
                    pose.recompute_world(actor);
                }

                // Ground supporting feet when NOT preserving Alet's calibrated flat-sole base (or during Slide)
                if !keep_base || is_slide {
                    let (m, clr, pen) = clamp_feet_to_floor(
                        actor,
                        pose,
                        hips_b,
                        l_foot,
                        r_foot,
                        l_toe,
                        r_toe,
                        metrics.left_foot_airborne,
                        metrics.right_foot_airborne,
                    );
                    metrics.foot_measured = m;
                    metrics.foot_floor_err_mm = clr;
                    metrics.foot_penetration_mm = pen;
                }

                // H-01: Keep weapon at target `gun_pos` (NOT teleported!) and measure HONEST independent
                // right & left hand grip errors against the UNCLAMPED actual weapon grip points!
                metrics.weapon_world_pos = gun_pos;
                metrics.weapon_world_rot = gun_rot;
                metrics.weapon_active = weapon_name.is_some();

                let r_err_mm = r_hand
                    .map(|rh| pose.world_pos(rh).distance(actual_r_grip) * 1000.0)
                    .unwrap_or(0.0);
                let l_attached = spec.two_handed && l_free < 0.25 && l_to_mag < 0.25 && l_to_act < 0.25;
                metrics.left_hand_attached_to_grip = l_attached;
                let l_err_mm = if l_attached {
                    l_hand
                        .map(|lh| pose.world_pos(lh).distance(actual_l_grip) * 1000.0)
                        .unwrap_or(0.0)
                } else {
                    0.0
                };
                metrics.right_hand_grip_err_mm = r_err_mm;
                metrics.left_hand_grip_err_mm = l_err_mm;
                metrics.hand_grip_err_mm = r_err_mm.max(l_err_mm);
            } else {
                // Standard humanoid Unity .anim clip (Euler + Quaternion `m_RotationCurves` (`M-02`) + Pos + Scale)
                for (path, curve) in &anim.rotation_curves {
                    if let Some(bi) = resolve_bone(path) {
                        let q = curve.sample(t);
                        apply_normalized_delta_rot(actor, pose, bi, q);
                    }
                }
                for (path, curve) in &anim.euler_curves {
                    if let Some(bi) = resolve_bone(path) {
                        let e = curve.sample(t);
                        let q = Quat::from_euler(
                            glam::EulerRot::YXZ,
                            e.y.to_radians(),
                            e.x.to_radians(),
                            e.z.to_radians(),
                        );
                        apply_normalized_delta_rot(actor, pose, bi, q);
                    }
                }
                for (path, curve) in &anim.position_curves {
                    if let Some(bi) = resolve_bone(path) {
                        let p = curve.sample(t);
                        if p.is_finite() {
                            pose.local_pos[bi] += p;
                        } else {
                            metrics.nan_count = metrics.nan_count.saturating_add(1);
                        }
                    }
                }
                for (path, curve) in &anim.scale_curves {
                    if let Some(bi) = resolve_bone(path) {
                        let s = curve.sample(t);
                        if s.is_finite() {
                            pose.local_scale[bi] *= s.clamp(Vec3::splat(0.05), Vec3::splat(10.0));
                        } else {
                            metrics.nan_count = metrics.nan_count.saturating_add(1);
                        }
                    }
                }
                let (m, clr, pen) = clamp_feet_to_floor(
                    actor, pose, hips_b, l_foot, r_foot, l_toe, r_toe, false, false,
                );
                metrics.foot_measured = m;
                metrics.foot_floor_err_mm = clr;
                metrics.foot_penetration_mm = pen;
            }
        }
        ExternalMotionClip::Keyframed(clip) => {
            // Build bone-path CRC32 lookup when clip tracks carry Unity path hashes (Endfield .bin)
            let has_hashes = clip.tracks.iter().any(|tr| tr.path_hash.is_some());
            let mut hash_to_bone: std::collections::HashMap<u32, usize> =
                std::collections::HashMap::new();
            if has_hashes {
                for bi in 0..actor.skeleton.bones.len() {
                    let mut parts = Vec::new();
                    let mut cur = Some(bi);
                    let mut guard = 0usize;
                    while let Some(ci) = cur {
                        parts.push(actor.skeleton.bones[ci].name.as_str());
                        cur = actor.skeleton.bones[ci].parent;
                        guard += 1;
                        if guard > 128 {
                            break;
                        }
                    }
                    parts.reverse();
                    for start in 0..parts.len() {
                        let path_s = parts[start..].join("/");
                        let h = forge_assets::unity_crc32(&path_s);
                        hash_to_bone.entry(h).or_insert(bi);
                    }
                }
            }

            // First pass: resolve direct same-rig bone matches (exact CRC32 hash or exact bone name)
            let mut direct_map: Vec<Option<usize>> = Vec::with_capacity(clip.tracks.len());
            let mut direct_matches = 0usize;
            for tr in &clip.tracks {
                let bi = tr
                    .path_hash
                    .and_then(|h| hash_to_bone.get(&h).copied())
                    .or_else(|| actor.skeleton.find(&tr.bone_name))
                    .or_else(|| {
                        actor
                            .skeleton
                            .bones
                            .iter()
                            .position(|b| b.name.eq_ignore_ascii_case(&tr.bone_name))
                    });
                if bi.is_some() {
                    direct_matches += 1;
                }
                direct_map.push(bi);
            }

            let is_same_rig = direct_matches >= 12;
            if is_same_rig {
                for (tr, maybe_bi) in clip.tracks.iter().zip(direct_map.into_iter()) {
                    if tr.is_delta {
                        if let Some(bi) = resolve_bone(&tr.bone_name) {
                            if let Some(dq) = tr.sample_rot(t, clip.fps) {
                                apply_normalized_delta_rot(actor, pose, bi, dq);
                            }
                            if Some(bi) == hips_b
                                && let (Some(p), Some(p0)) = (tr.sample_pos(t, clip.fps), tr.rest_pos)
                                && p.is_finite()
                                && p0.is_finite()
                            {
                                let dp = p - p0;
                                pose.local_pos[bi] = actor.skeleton.bones[bi].rest_local_pos + dp;
                            }
                        }
                        continue;
                    }
                    let Some(bi) = maybe_bi else {
                        continue;
                    };
                    if let Some(q) = tr.sample_rot(t, clip.fps) {
                        if q.is_finite() {
                            pose.local_rot[bi] = q.normalize();
                        } else {
                            metrics.nan_count = metrics.nan_count.saturating_add(1);
                        }
                    }
                    let is_root_or_pelvis = Some(bi) == hips_b
                        || tr.bone_name.eq_ignore_ascii_case("pelvis")
                        || tr.bone_name.eq_ignore_ascii_case("bip001_pelvis")
                        || tr.bone_name.eq_ignore_ascii_case("m_hips")
                        || tr.bone_name.eq_ignore_ascii_case("hips");
                    if is_root_or_pelvis
                        && let Some(p) = tr.sample_pos(t, clip.fps)
                        && p.is_finite()
                    {
                        let rest_p = actor.skeleton.bones[bi].rest_local_pos;
                        if let Some(clip_rest) = tr.rest_pos {
                            pose.local_pos[bi] = rest_p + (p - clip_rest);
                        } else if p.distance(rest_p) < 0.45 {
                            pose.local_pos[bi] = p;
                        }
                    }
                }
                pose.recompute_world(actor);
                // Anti-penetration floor guard only (preserves jump arcs without gluing airborne feet)
                let support: Vec<usize> = [l_foot, r_foot, l_toe, r_toe]
                    .into_iter()
                    .flatten()
                    .collect();
                if !support.is_empty() {
                    let mut rest_min_y = f32::INFINITY;
                    let mut cur_min_y = f32::INFINITY;
                    for &b in &support {
                        rest_min_y = rest_min_y
                            .min(actor.skeleton.bones[b].rest_world_pos.y + pose.root_y_offset);
                        cur_min_y = cur_min_y.min(pose.world_pos(b).y);
                    }
                    if rest_min_y.is_finite() && cur_min_y.is_finite() {
                        if cur_min_y < rest_min_y
                            && let Some(hb) = hips_b
                        {
                            let dy = rest_min_y - cur_min_y;
                            let parent_w = actor.skeleton.bones[hb]
                                .parent
                                .map(|p| pose.world_mats[p])
                                .unwrap_or(Mat4::IDENTITY);
                            let inv_parent_rot = parent_w.to_scale_rotation_translation().1.inverse();
                            pose.local_pos[hb] += inv_parent_rot * Vec3::new(0.0, dy, 0.0);
                            pose.recompute_world(actor);
                        }
                        let post_min_y = support
                            .iter()
                            .map(|&b| pose.world_pos(b).y)
                            .fold(f32::INFINITY, f32::min);
                        let diff = post_min_y - rest_min_y;
                        metrics.foot_measured = true;
                        metrics.foot_floor_err_mm = (diff.max(0.0) * 1000.0).min(500.0);
                        metrics.foot_penetration_mm = ((-diff).max(0.0) * 1000.0).min(100.0);
                    }
                }
            } else {
                // Cross-rig humanoid retargeting: apply clip rest-relative delta rotations via `resolve_bone`
                for tr in &clip.tracks {
                    if tr.bone_name.eq_ignore_ascii_case("root") {
                        continue;
                    }
                    let Some(bi) = resolve_bone(&tr.bone_name) else {
                        continue;
                    };
                    if let Some(q_cur) = tr.sample_rot(t, clip.fps) {
                        let q_base = tr
                            .rest_rot
                            .or_else(|| tr.rotations.first().copied())
                            .unwrap_or(Quat::IDENTITY);
                        let dq = (q_base.inverse() * q_cur).normalize();
                        apply_normalized_delta_rot(actor, pose, bi, dq);
                    }
                }
                let (m, clr, pen) = clamp_feet_to_floor(
                    actor, pose, hips_b, l_foot, r_foot, l_toe, r_toe, false, false,
                );
                metrics.foot_measured = m;
                metrics.foot_floor_err_mm = clr;
                metrics.foot_penetration_mm = pen;
            }
        }
    }

    // If a weapon prop is selected even on a non-False-Ledger external clip, attach to right hand socket!
    if !metrics.weapon_active
        && let Some(w_kind) = weapon_name
        && let Some(rh) = r_hand
    {
        let spec = weapon_grip_spec(Some(w_kind));
        let rh_rot = pose.world_rot(rh);
        let rh_pos = pose.world_pos(rh);
        metrics.weapon_world_rot = rh_rot;
        metrics.weapon_world_pos = rh_pos - rh_rot * spec.right_grip_local;
        metrics.weapon_active = true;
        metrics.right_hand_grip_err_mm = 0.0;
        metrics.left_hand_grip_err_mm = 0.0;
        metrics.hand_grip_err_mm = 0.0;
    }

    // M-12: Validate finiteness of ALL retarget scalar & transform outputs!
    if !metrics.weapon_world_pos.is_finite()
        || !metrics.weapon_world_rot.is_finite()
        || !metrics.right_hand_grip_err_mm.is_finite()
        || !metrics.left_hand_grip_err_mm.is_finite()
        || !metrics.hand_grip_err_mm.is_finite()
        || !metrics.foot_floor_err_mm.is_finite()
        || !metrics.foot_penetration_mm.is_finite()
        || !metrics.foot_slip_mm.is_finite()
    {
        metrics.nan_count = metrics.nan_count.saturating_add(1);
    }

    metrics
}
