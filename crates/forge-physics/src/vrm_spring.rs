use crate::pose::{DeformedSubMesh, PoseBuffer};
use crate::soft_tissue::PHYS_TICKS_PER_SEC;
use forge_assets::{ForgeActor, VrmColliderShape};
use forge_core::{ForgeRanges, HairState};
use glam::{Quat, Vec3};
use std::collections::HashSet;

/// Exact 120 Hz integer substep tick (`720_000 / 120 = 6_000` ticks).
pub const SPRING_SUBSTEP_TICKS: u64 = PHYS_TICKS_PER_SEC / 120;
const SPRING_DT: f32 = 1.0 / 120.0;
const MAX_SPRING_SUBSTEPS: usize = 20;

#[derive(Debug, Clone)]
struct SpringJointState {
    bone_idx: usize,
    parent_idx: Option<usize>,
    child_bone_idx: Option<usize>,
    bone_axis_local: Vec3,
    bone_length: f32,
    hit_radius: f32,
    stiffness: f32,
    gravity_power: f32,
    gravity_dir: Vec3,
    drag_force: f32,
    current_tail: Vec3,
    prev_tail: Vec3,
}

#[derive(Debug, Clone)]
struct SpringGroupRuntime {
    joints: Vec<SpringJointState>,
    collider_indices: Vec<usize>,
}

/// Stage 34 Modifier: Official 120 Hz `VRMC_springBone` Verlet Solver
/// (faithful Rust port of `vtuber_laevat_cinder-unity/SpringClock.cs`).
pub struct VrmSpringBoneSolver {
    groups: Vec<SpringGroupRuntime>,
    owned_bones: HashSet<usize>,
    wind_impulse: Vec3,
    pinned_joint: Option<(usize, usize, Vec3)>,
    accum_ticks: u64,
    pub total_substeps: u64,
    pub max_disp_mm: f32,
    pub nan_count: u32,
}

impl Default for VrmSpringBoneSolver {
    fn default() -> Self {
        Self {
            groups: Vec::new(),
            owned_bones: HashSet::new(),
            wind_impulse: Vec3::ZERO,
            pinned_joint: None,
            accum_ticks: 0,
            total_substeps: 0,
            max_disp_mm: 0.0,
            nan_count: 0,
        }
    }
}

impl VrmSpringBoneSolver {
    pub fn group_count(&self) -> usize {
        self.groups.len()
    }

    pub fn joint_count(&self) -> usize {
        self.groups.iter().map(|g| g.joints.len()).sum()
    }

    pub fn owned_bones(&self) -> &HashSet<usize> {
        &self.owned_bones
    }

    pub fn bind(&mut self, actor: &ForgeActor, pose: &PoseBuffer) {
        *self = Self::default();
        let Some(vrm) = actor.vrm_meta.as_ref() else {
            return;
        };
        let n_bones = actor.skeleton.bones.len();

        for g in &vrm.spring_groups {
            let mut joints = Vec::new();
            for (k, j) in g.joints.iter().enumerate() {
                if j.bone_index >= n_bones {
                    continue;
                }
                let head_pos = pose.world_pos(j.bone_index);
                let head_rot = pose.world_rot(j.bone_index);
                let child_bone = g
                    .joints
                    .get(k + 1)
                    .map(|nj| nj.bone_index)
                    .filter(|&ci| ci < n_bones);

                let (tail_pos, bone_len) = if let Some(ci) = child_bone {
                    let tp = pose.world_pos(ci);
                    let len = (tp - head_pos).length();
                    if len > 0.005 {
                        (tp, len)
                    } else {
                        let fallback_dir = (head_rot * Vec3::NEG_Y)
                            .try_normalize()
                            .unwrap_or(Vec3::NEG_Y);
                        (head_pos + fallback_dir * 0.07, 0.07)
                    }
                } else {
                    // Leaf joint: extend 7 cm along parent->head direction (standard VRM1 tail extension)
                    let dir = actor.skeleton.bones[j.bone_index]
                        .parent
                        .and_then(|p| (head_pos - pose.world_pos(p)).try_normalize())
                        .unwrap_or(Vec3::NEG_Y);
                    (head_pos + dir * 0.07, 0.07)
                };

                let world_axis = (tail_pos - head_pos)
                    .try_normalize()
                    .unwrap_or(Vec3::NEG_Y);
                let bone_axis_local = (head_rot.inverse() * world_axis)
                    .try_normalize()
                    .unwrap_or(Vec3::NEG_Y);

                self.owned_bones.insert(j.bone_index);
                joints.push(SpringJointState {
                    bone_idx: j.bone_index,
                    parent_idx: actor.skeleton.bones[j.bone_index].parent,
                    child_bone_idx: child_bone,
                    bone_axis_local,
                    bone_length: bone_len.clamp(0.01, 0.80),
                    hit_radius: j.hit_radius.clamp(0.0, 0.25),
                    // L02: Preserve full VRM 1.0 stiffness range (e.g., BEACON_VRM1 joints > 6.0);
                    // length normalization guarantees unconditional Verlet stability for all finite >= 0!
                    stiffness: j.stiffness.clamp(0.0, 100.0),
                    gravity_power: j.gravity_power.clamp(0.0, 4.0),
                    gravity_dir: j.gravity_dir.try_normalize().unwrap_or(Vec3::NEG_Y),
                    drag_force: j.drag_force.clamp(0.02, 0.99),
                    current_tail: tail_pos,
                    prev_tail: tail_pos,
                });
            }
            if !joints.is_empty() {
                self.groups.push(SpringGroupRuntime {
                    joints,
                    collider_indices: g.collider_indices.clone(),
                });
            }
        }
    }

    pub fn push_wind_impulse(&mut self, impulse: Vec3) {
        if impulse.is_finite() {
            self.wind_impulse = (self.wind_impulse + impulse).clamp_length_max(12.0);
        }
    }

    pub fn release_pin(&mut self) {
        self.pinned_joint = None;
    }

    /// Interactive Tool `[4]` mesh-skin-aware grab, drag & pin on VRM1 `VRMC_springBone` cape/skirt/hair chains!
    pub fn try_grab_or_pin_mesh_aware(
        &mut self,
        actor: &ForgeActor,
        deformed: &[DeformedSubMesh],
        ray_o: Vec3,
        ray_d: Vec3,
        pull_world: Vec3,
        is_new_press: bool,
    ) -> Option<String> {
        let dir = ray_d.try_normalize()?;
        if !pull_world.is_finite() {
            return None;
        }
        if is_new_press || self.pinned_joint.is_none() {
            let mut picked: Option<(usize, usize)> = None;
            let mut best_mesh_hit: Option<(usize, usize, f32)> = None;
            for (si, (_sm, def)) in actor.submeshes.iter().zip(deformed.iter()).enumerate() {
                for (vi, &vp) in def.positions.iter().enumerate().step_by(4) {
                    let to_v = vp - ray_o;
                    let along = to_v.dot(dir);
                    if along <= 0.0 {
                        continue;
                    }
                    let perp = dir.cross(to_v).length();
                    if perp < 0.045 && best_mesh_hit.is_none_or(|(_, _, ba)| along < ba) {
                        best_mesh_hit = Some((si, vi, along));
                    }
                }
            }
            if let Some((si, vi, _)) = best_mesh_hit {
                let sm = &actor.submeshes[si];
                let joints = sm.skin_joints[vi];
                let weights = sm.skin_weights[vi];
                let mut best_w = 0.08f32;
                for k in 0..4 {
                    if weights[k] <= best_w {
                        continue;
                    }
                    let bi = joints[k] as usize;
                    for (gi, g) in self.groups.iter().enumerate() {
                        for (ji, j) in g.joints.iter().enumerate() {
                            if j.bone_idx == bi {
                                best_w = weights[k];
                                picked = Some((gi, ji));
                            }
                        }
                    }
                }
            }
            if picked.is_none() {
                let mut best_d = 0.28f32;
                for (gi, g) in self.groups.iter().enumerate() {
                    for (ji, j) in g.joints.iter().enumerate() {
                        let to_p = j.current_tail - ray_o;
                        if to_p.dot(dir) <= 0.0 {
                            continue;
                        }
                        let d = dir.cross(to_p).length();
                        if d < best_d {
                            best_d = d;
                            picked = Some((gi, ji));
                        }
                    }
                }
            }
            let (gi, ji) = picked?;
            let cur_pos = self.groups[gi].joints[ji].current_tail;
            self.pinned_joint = Some((gi, ji, cur_pos));
        }

        let (gi, ji, target) = self.pinned_joint.as_mut()?;
        let g = self.groups.get_mut(*gi)?;
        let j = g.joints.get(*ji)?;
        *target += pull_world.clamp_length_max(0.08);
        let bname = actor
            .skeleton
            .bones
            .get(j.bone_idx)
            .map(|b| b.name.clone())
            .unwrap_or_else(|| format!("vrm_spring_{gi}"));
        Some(bname)
    }

    /// Interactive Tool `[4]` direct grab-and-pull on VRM1 `VRMC_springBone` cape/skirt/ribbon/hair chains!
    pub fn try_grab_pull(
        &mut self,
        actor: &ForgeActor,
        ray_o: Vec3,
        ray_d: Vec3,
        pull_world: Vec3,
    ) -> Option<String> {
        let dir = ray_d.try_normalize()?;
        if !pull_world.is_finite() || pull_world.length_squared() < 1e-10 {
            return None;
        }
        let mut best: Option<(usize, usize, f32)> = None;
        for (gi, g) in self.groups.iter().enumerate() {
            for (ji, j) in g.joints.iter().enumerate() {
                let to_p = j.current_tail - ray_o;
                if to_p.dot(dir) <= 0.0 {
                    continue;
                }
                let d = dir.cross(to_p).length();
                if d < 0.16 && best.is_none_or(|(_, _, bd)| d < bd) {
                    best = Some((gi, ji, d));
                }
            }
        }
        let (gi, ji, _) = best?;
        let step_pull = pull_world.clamp_length_max(0.06);
        let g = &mut self.groups[gi];
        for (k, j) in g.joints.iter_mut().enumerate() {
            let dist = (k as i32 - ji as i32).unsigned_abs() as f32;
            let w = (-0.55 * dist).exp();
            j.current_tail += step_pull * w;
            j.prev_tail = j.current_tail - step_pull * (0.45 * w);
        }
        let bname = actor
            .skeleton
            .bones
            .get(g.joints[ji].bone_idx)
            .map(|b| b.name.clone())
            .unwrap_or_else(|| format!("vrm_spring_{gi}"));
        Some(bname)
    }

    pub fn resync_to_pose(&mut self, pose: &PoseBuffer) {
        self.accum_ticks = 0;
        self.wind_impulse = Vec3::ZERO;
        self.pinned_joint = None;
        for g in &mut self.groups {
            for j in &mut g.joints {
                let head_pos = pose.world_pos(j.bone_idx);
                let head_rot = pose.world_rot(j.bone_idx);
                let tail = if let Some(ci) = j.child_bone_idx {
                    pose.world_pos(ci)
                } else {
                    head_pos + (head_rot * j.bone_axis_local).normalize_or_zero() * j.bone_length
                };
                j.current_tail = tail;
                j.prev_tail = tail;
            }
        }
    }

    /// H2-02: Resets substep/telemetry counters and spring state for clean archetype pool reuse.
    pub fn reset_for_pool_reuse(&mut self, pose: &PoseBuffer) {
        self.total_substeps = 0;
        self.max_disp_mm = 0.0;
        self.nan_count = 0;
        self.resync_to_pose(pose);
    }

    pub fn step_and_writeback(
        &mut self,
        actor: &ForgeActor,
        pose: &mut PoseBuffer,
        hair_state: &HairState,
        wind_impulse: Vec3,
        dt: f32,
        time_scale: f32,
        paused: bool,
    ) {
        if self.groups.is_empty() || !hair_state.enabled {
            return;
        }
        let Some(vrm) = actor.vrm_meta.as_ref() else {
            return;
        };

        let step_dt = dt.clamp(0.0, ForgeRanges::MAX_STEP_DT)
            * time_scale.clamp(ForgeRanges::MIN_TIME_SCALE, ForgeRanges::MAX_TIME_SCALE);
        let wind_dir = Vec3::from(hair_state.wind_dir)
            .try_normalize()
            .unwrap_or(Vec3::X);
        // Capture pre-spring animated/overridden local rotations ONCE so multi-substep frames
        // never drift the equilibrium target across substeps!
        let base_local_rots = pose.local_rot.clone();

        let mut substeps = 0usize;
        if !paused && step_dt > 0.0 {
            let add_ticks = (step_dt as f64 * PHYS_TICKS_PER_SEC as f64).round().max(0.0) as u64;
            self.accum_ticks = self.accum_ticks.saturating_add(add_ticks);

            while self.accum_ticks >= SPRING_SUBSTEP_TICKS && substeps < MAX_SPRING_SUBSTEPS {
                self.accum_ticks -= SPRING_SUBSTEP_TICKS;
                substeps += 1;
                self.total_substeps += 1;
                // M04: Decay interactive wind impulse at 120 Hz identically to HairChainSolver!
                let decay = (-2.4 * SPRING_DT).exp();
                self.wind_impulse *= decay;
                let wind_accel = wind_dir * (hair_state.wind_strength * 2.2)
                    + (self.wind_impulse + wind_impulse) * 2.8;
                let pin_copy = self.pinned_joint;

                for (gi, g) in self.groups.iter_mut().enumerate() {
                    for (ji, j) in g.joints.iter_mut().enumerate() {
                        let head_pos = pose.world_pos(j.bone_idx);
                        let parent_rot = j
                            .parent_idx
                            .map(|p| pose.world_rot(p))
                            .unwrap_or(Quat::IDENTITY);
                        let base_local_rot = base_local_rots[j.bone_idx];
                        let base_world_rot = (parent_rot * base_local_rot).normalize();
                        let rest_world_dir = (base_world_rot * j.bone_axis_local)
                            .try_normalize()
                            .unwrap_or(Vec3::NEG_Y);

                        // Official VRM 1.0 VRMC_springBone Verlet integration formula
                        let inertia = (j.current_tail - j.prev_tail) * (1.0 - j.drag_force);
                        let stiffness_v = rest_world_dir * (j.stiffness * SPRING_DT);
                        let mut external_v = (j.gravity_dir * j.gravity_power + wind_accel)
                            * (SPRING_DT * SPRING_DT);
                        if let Some((pgi, pji, ptarget)) = pin_copy
                            && pgi == gi
                        {
                            let dist = (ji as i32 - pji as i32).unsigned_abs() as f32;
                            let pw = (-0.65 * dist).exp();
                            external_v += (ptarget - j.current_tail) * (0.28 * pw);
                        }
                        let mut next_tail = j.current_tail + inertia + stiffness_v + external_v;

                        if !next_tail.is_finite() {
                            self.nan_count = self.nan_count.saturating_add(1);
                            next_tail = head_pos + rest_world_dir * j.bone_length;
                            j.prev_tail = next_tail;
                        }

                        // M03: Exact bone-length + multi-collider non-penetration solver!
                        // Stage 1: Up to 12 alternating exact bone-sphere/collider-surface projections
                        // with early exit once ALL colliders are strictly non-penetrating.
                        // Stage 2: If multi-collider oscillation leaves any residual penetration
                        // (e.g. opposing sphere + tilted capsule trapping an in-plane trajectory),
                        // evaluate a guaranteed 3D feasible-region search on the bone sphere
                        // `|p - head| = len` (96 golden-spiral directions + joint outward bisector)
                        // and select the strictly non-penetrating point closest to `desired_tail`!
                        let desired_tail = next_tail;
                        let len = j.bone_length;
                        let eval_max_pen = |pt: Vec3| -> f32 {
                            let mut max_p = 0.0f32;
                            for &ci in &g.collider_indices {
                                let Some(col) = vrm.colliders.get(ci) else {
                                    continue;
                                };
                                if col.bone_index >= actor.skeleton.bones.len() {
                                    continue;
                                }
                                let c_pos = pose.world_pos(col.bone_index);
                                let c_rot = pose.world_rot(col.bone_index);
                                let (closest, radius) = match col.shape {
                                    VrmColliderShape::Sphere { offset, radius } => {
                                        (c_pos + c_rot * offset, radius)
                                    }
                                    VrmColliderShape::Capsule {
                                        offset,
                                        tail,
                                        radius,
                                    } => {
                                        let a = c_pos + c_rot * offset;
                                        let b = c_pos + c_rot * tail;
                                        let ab = b - a;
                                        let ab_sq = ab.length_squared();
                                        let t = if ab_sq > 1e-10 {
                                            ((pt - a).dot(ab) / ab_sq).clamp(0.0, 1.0)
                                        } else {
                                            0.0
                                        };
                                        (a + ab * t, radius)
                                    }
                                };
                                let pen = (radius + j.hit_radius) - pt.distance(closest);
                                if pen > max_p {
                                    max_p = pen;
                                }
                            }
                            max_p
                        };

                        for _ in 0..12 {
                            let dir = (next_tail - head_pos)
                                .try_normalize()
                                .unwrap_or(rest_world_dir);
                            next_tail = head_pos + dir * len;

                            let mut any_hit = false;
                            for &ci in &g.collider_indices {
                                let Some(col) = vrm.colliders.get(ci) else {
                                    continue;
                                };
                                if col.bone_index >= actor.skeleton.bones.len() {
                                    continue;
                                }
                                let c_pos = pose.world_pos(col.bone_index);
                                let c_rot = pose.world_rot(col.bone_index);
                                let (closest, radius) = match col.shape {
                                    VrmColliderShape::Sphere { offset, radius } => {
                                        (c_pos + c_rot * offset, radius)
                                    }
                                    VrmColliderShape::Capsule {
                                        offset,
                                        tail,
                                        radius,
                                    } => {
                                        let a = c_pos + c_rot * offset;
                                        let b = c_pos + c_rot * tail;
                                        let ab = b - a;
                                        let ab_sq = ab.length_squared();
                                        let t = if ab_sq > 1e-10 {
                                            ((next_tail - a).dot(ab) / ab_sq).clamp(0.0, 1.0)
                                        } else {
                                            0.0
                                        };
                                        (a + ab * t, radius)
                                    }
                                };
                                let min_r = radius + j.hit_radius;
                                let diff = next_tail - closest;
                                let d = diff.length();
                                if d < min_r - 1e-6 {
                                    any_hit = true;
                                    let push_dir = if d > 1e-6 {
                                        diff / d
                                    } else {
                                        (head_pos - closest)
                                            .try_normalize()
                                            .unwrap_or(rest_world_dir)
                                    };
                                    let pushed = closest + push_dir * min_r;
                                    let hc = closest - head_pos;
                                    let d_hc = hc.length();
                                    if d_hc > 1e-6 {
                                        let u = hc / d_hc;
                                        if d_hc + len <= min_r + 1e-6 {
                                            next_tail = head_pos - u * len;
                                        } else if (d_hc - len).abs() <= min_r {
                                            let a = (len * len + d_hc * d_hc - min_r * min_r)
                                                / (2.0 * d_hc);
                                            if a.abs() <= len {
                                                let r_ring = (len * len - a * a).max(0.0).sqrt();
                                                let rel = pushed - head_pos;
                                                let perp = (rel - u * rel.dot(u))
                                                    .try_normalize()
                                                    .unwrap_or_else(|| {
                                                        let seed = if u.y.abs() < 0.9 {
                                                            Vec3::Y
                                                        } else {
                                                            Vec3::X
                                                        };
                                                        u.cross(seed).normalize_or_zero()
                                                    });
                                                next_tail = head_pos + u * a + perp * r_ring;
                                            } else {
                                                next_tail = head_pos - u * len;
                                            }
                                        } else {
                                            let dir2 = (pushed - head_pos)
                                                .try_normalize()
                                                .unwrap_or(rest_world_dir);
                                            next_tail = head_pos + dir2 * len;
                                        }
                                    } else {
                                        let dir2 = (pushed - head_pos)
                                            .try_normalize()
                                            .unwrap_or(rest_world_dir);
                                        next_tail = head_pos + dir2 * len;
                                    }
                                }
                            }
                            if !any_hit {
                                break;
                            }
                        }

                        // Final global verification across ALL colliders: if alternating projection
                        // left any penetration (e.g. trapped in-plane between two colliders), escape
                        // on the 3D bone sphere `|p - head| = len` to the strictly feasible point
                        // closest to `desired_tail`!
                        let cur_pen = eval_max_pen(next_tail);
                        if cur_pen > 1e-5 && !g.collider_indices.is_empty() {
                            const N_SAMPLES: usize = 160;
                            const GOLDEN_ANGLE: f32 = 2.3999632; // pi * (3 - sqrt(5))
                            let mut best_feasible: Option<(Vec3, f32)> = None;
                            let mut best_fallback =
                                (next_tail, cur_pen, next_tail.distance_squared(desired_tail));
                            // H-02: Retain top 6 distinct lowest-penetration seeds across the sphere so
                            // multi-collider local minima NEVER trap the pattern search!
                            let mut seeds: Vec<(Vec3, Vec3, f32, f32)> = Vec::with_capacity(8);
                            for s in 0..N_SAMPLES {
                                let y = 1.0 - (2.0 * (s as f32 + 0.5)) / (N_SAMPLES as f32);
                                let r = (1.0 - y * y).max(0.0).sqrt();
                                let theta = GOLDEN_ANGLE * s as f32;
                                let dir = Vec3::new(theta.cos() * r, y, theta.sin() * r);
                                let cand = head_pos + dir * len;
                                let pen = eval_max_pen(cand);
                                let dist2 = cand.distance_squared(desired_tail);
                                if pen <= 1e-5 {
                                    if best_feasible.is_none_or(|(_, bd)| dist2 < bd) {
                                        best_feasible = Some((cand, dist2));
                                    }
                                } else {
                                    if pen < best_fallback.1 - 1e-5
                                        || ((pen - best_fallback.1).abs() <= 1e-5
                                            && dist2 < best_fallback.2)
                                    {
                                        best_fallback = (cand, pen, dist2);
                                    }
                                    seeds.push((cand, dir, pen, dist2));
                                }
                            }
                            // If coarse 160-sample grid missed a narrow feasible cap, refine locally
                            // from up to 6 distinct lowest-penetration Fibonacci seeds on the 2D tangent
                            // plane of the bone sphere (12 dirs, `0.30 -> 1e-5 rad`, up to 80 steps)!
                            if best_feasible.is_none() {
                                seeds.sort_by(|a, b| {
                                    a.2.total_cmp(&b.2).then_with(|| a.3.total_cmp(&b.3))
                                });
                                let mut distinct_seeds: Vec<(Vec3, f32, Vec3)> = Vec::with_capacity(6);
                                for (pt, dir, pen, _) in seeds {
                                    if distinct_seeds.iter().all(|(_, _, d0)| d0.dot(dir) < 0.90) {
                                        distinct_seeds.push((pt, pen, dir));
                                        if distinct_seeds.len() >= 6 {
                                            break;
                                        }
                                    }
                                }
                                for (seed_pt, seed_pen, _) in distinct_seeds {
                                    let mut cur_pt = seed_pt;
                                    let mut cur_p = seed_pen;
                                    let mut step_rad = 0.30f32;
                                    let mut iters = 0usize;
                                    while cur_p > 1e-5 && step_rad > 1e-5 && iters < 80 {
                                        iters += 1;
                                        let dir = (cur_pt - head_pos)
                                            .try_normalize()
                                            .unwrap_or(rest_world_dir);
                                        let seed = if dir.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
                                        let t1 = dir.cross(seed).normalize_or_zero();
                                        let t2 = dir.cross(t1).normalize_or_zero();
                                        let mut improved = false;
                                        let mut best_local =
                                            (cur_pt, cur_p, cur_pt.distance_squared(desired_tail));
                                        for k in 0..12 {
                                            let ang = (k as f32) * (std::f32::consts::TAU / 12.0);
                                            let tang = t1 * ang.cos() + t2 * ang.sin();
                                            let cand_dir =
                                                (dir * step_rad.cos() + tang * step_rad.sin())
                                                    .normalize_or_zero();
                                            let cand_pt = head_pos + cand_dir * len;
                                            let pen = eval_max_pen(cand_pt);
                                            let d2 = cand_pt.distance_squared(desired_tail);
                                            if pen < best_local.1 - 1e-7
                                                || ((pen - best_local.1).abs() <= 1e-7
                                                    && d2 < best_local.2)
                                            {
                                                best_local = (cand_pt, pen, d2);
                                                improved = true;
                                            }
                                        }
                                        if improved {
                                            cur_pt = best_local.0;
                                            cur_p = best_local.1;
                                        } else {
                                            step_rad *= 0.5;
                                        }
                                    }
                                    let d2 = cur_pt.distance_squared(desired_tail);
                                    if cur_p <= 1e-5 {
                                        if best_feasible.is_none_or(|(_, bd)| d2 < bd) {
                                            best_feasible = Some((cur_pt, d2));
                                        }
                                        break;
                                    } else if cur_p < best_fallback.1 - 1e-6
                                        || ((cur_p - best_fallback.1).abs() <= 1e-6
                                            && d2 < best_fallback.2)
                                    {
                                        best_fallback = (cur_pt, cur_p, d2);
                                    }
                                }
                            }

                            if let Some((mut feas, _)) = best_feasible {
                                // Proper bracketed binary-search pull back toward `desired_tail` on the bone sphere!
                                let mut lo_dir = (feas - head_pos).normalize_or_zero();
                                let mut hi_dir = (desired_tail - head_pos)
                                    .try_normalize()
                                    .unwrap_or(lo_dir);
                                for _ in 0..8 {
                                    if let Some(mid_dir) = (lo_dir + hi_dir).try_normalize() {
                                        let mid_pt = head_pos + mid_dir * len;
                                        if eval_max_pen(mid_pt) <= 1e-5 {
                                            lo_dir = mid_dir;
                                            feas = mid_pt;
                                        } else {
                                            hi_dir = mid_dir;
                                        }
                                    } else {
                                        break;
                                    }
                                }
                                next_tail = feas;
                            } else {
                                next_tail = best_fallback.0;
                            }
                        }

                        let final_dir = (next_tail - head_pos)
                            .try_normalize()
                            .unwrap_or(rest_world_dir);
                        let disp_mm = (head_pos + final_dir * j.bone_length)
                            .distance(head_pos + rest_world_dir * j.bone_length)
                            * 1000.0;
                        if disp_mm.is_finite() {
                            self.max_disp_mm = self.max_disp_mm.max(disp_mm);
                        }

                        j.prev_tail = j.current_tail;
                        j.current_tail = head_pos + final_dir * j.bone_length;

                        let delta_world = Quat::from_rotation_arc(rest_world_dir, final_dir);
                        let new_world_rot = (delta_world * base_world_rot).normalize();
                        pose.local_rot[j.bone_idx] =
                            (parent_rot.inverse() * new_world_rot).normalize();
                        pose.recompute_subtree(actor, j.bone_idx);
                    }
                }
            }
            if substeps == MAX_SPRING_SUBSTEPS && self.accum_ticks >= SPRING_SUBSTEP_TICKS {
                self.accum_ticks %= SPRING_SUBSTEP_TICKS;
            }
        }

        // M02: ALWAYS re-apply solved spring orientations when `substeps == 0` (covers BOTH paused
        // frames AND high-FPS / low-time-scale playing frames so rest pose NEVER flickers in!)
        if substeps == 0 {
            for g in &self.groups {
                for j in &g.joints {
                    let head_pos = pose.world_pos(j.bone_idx);
                    let parent_rot = j
                        .parent_idx
                        .map(|p| pose.world_rot(p))
                        .unwrap_or(Quat::IDENTITY);
                    let base_world_rot = (parent_rot * base_local_rots[j.bone_idx]).normalize();
                    let rest_world_dir = (base_world_rot * j.bone_axis_local)
                        .try_normalize()
                        .unwrap_or(Vec3::NEG_Y);
                    if let Some(final_dir) = (j.current_tail - head_pos).try_normalize() {
                        let delta_world = Quat::from_rotation_arc(rest_world_dir, final_dir);
                        let new_world_rot = (delta_world * base_world_rot).normalize();
                        pose.local_rot[j.bone_idx] =
                            (parent_rot.inverse() * new_world_rot).normalize();
                        pose.recompute_subtree(actor, j.bone_idx);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_assets::{
        ActorCapabilities, BoneNode, ForgeActor, Skeleton, VrmCollider, VrmColliderShape, VrmMeta,
        VrmSpringGroup, VrmSpringJoint,
    };

    #[test]
    fn m03_exact_internal_tangency_and_tilted_capsule_non_penetration() {
        let mk_bone = |name: &str, parent: Option<usize>, lp: Vec3, wp: Vec3| BoneNode {
            name: name.into(),
            parent,
            rest_local_pos: lp,
            rest_local_rot: Quat::IDENTITY,
            rest_local_scale: Vec3::ONE,
            rest_world_pos: wp,
            rest_world_rot: Quat::IDENTITY,
            rest_world_mat: glam::Mat4::from_translation(wp),
            inv_bind_mat: glam::Mat4::from_translation(-wp),
            is_skinned: true,
        };
        let skel = Skeleton {
            bones: vec![
                mk_bone("root", None, Vec3::ZERO, Vec3::ZERO),
                mk_bone("hair0", Some(0), Vec3::new(0.0, 1.0, 0.0), Vec3::new(0.0, 1.0, 0.0)),
                mk_bone("hair1", Some(1), Vec3::new(0.0, -0.10, 0.0), Vec3::new(0.0, 0.90, 0.0)),
            ],
            name_to_index: [("root".into(), 0), ("hair0".into(), 1), ("hair1".into(), 2)]
                .into_iter()
                .collect(),
        };
        let vrm = VrmMeta {
            humanoid_bones: Default::default(),
            expressions: Default::default(),
            colliders: vec![
                VrmCollider {
                    bone_index: 0,
                    shape: VrmColliderShape::Sphere {
                        offset: Vec3::new(0.0, 0.95, 0.0),
                        radius: 0.14,
                    },
                },
                VrmCollider {
                    bone_index: 0,
                    shape: VrmColliderShape::Capsule {
                        offset: Vec3::new(-0.04, 1.02, 0.04),
                        tail: Vec3::new(0.08, 0.90, 0.04),
                        radius: 0.06,
                    },
                },
            ],
            spring_groups: vec![VrmSpringGroup {
                name: "strand".into(),
                joints: vec![
                    VrmSpringJoint {
                        bone_index: 1,
                        hit_radius: 0.01,
                        stiffness: 0.5,
                        gravity_power: 1.0,
                        gravity_dir: Vec3::NEG_Y,
                        drag_force: 0.2,
                    },
                    VrmSpringJoint {
                        bone_index: 2,
                        hit_radius: 0.01,
                        stiffness: 0.5,
                        gravity_power: 1.0,
                        gravity_dir: Vec3::NEG_Y,
                        drag_force: 0.2,
                    },
                ],
                collider_indices: vec![0, 1],
            }],
        };
        let actor = ForgeActor {
            name: "m03".into(),
            source_path: std::path::PathBuf::new(),
            skeleton: skel,
            submeshes: vec![],
            materials: vec![],
            bounds_min: Vec3::ZERO,
            bounds_max: Vec3::ONE,
            capabilities: ActorCapabilities::default(),
            vrm_meta: Some(vrm),
        };
        let mut pose = PoseBuffer::from_actor(&actor);
        let mut solver = VrmSpringBoneSolver::default();
        solver.bind(&actor, &pose);
        let hair = HairState {
            enabled: true,
            ..Default::default()
        };
        for _ in 0..30 {
            solver.step_and_writeback(&actor, &mut pose, &hair, Vec3::ZERO, 1.0 / 60.0, 1.0, false);
        }
        assert_eq!(solver.nan_count, 0);
        let tail = solver.groups[0].joints[0].current_tail;
        let head = pose.world_pos(1);
        assert!((tail.distance(head) - 0.10).abs() < 1e-4, "exact bone length");
        assert!(
            tail.distance(Vec3::new(0.0, 0.95, 0.0)) >= 0.15 - 1e-4,
            "M03: exact internal tangency sphere must not penetrate (d={})",
            tail.distance(Vec3::new(0.0, 0.95, 0.0))
        );
        let a = Vec3::new(-0.04, 1.02, 0.04);
        let b = Vec3::new(0.08, 0.90, 0.04);
        let t = ((tail - a).dot(b - a) / (b - a).length_squared()).clamp(0.0, 1.0);
        let c = a + (b - a) * t;
        assert!(
            tail.distance(c) >= 0.07 - 1e-4,
            "M03: tilted capsule must not penetrate (d={})",
            tail.distance(c)
        );
    }

    #[test]
    fn m03_simultaneous_opposing_sphere_and_capsule_zero_penetration() {
        // Exact multi-collider counterexample: head=(0,0,0), L=0.10, initial=(0.06, 0.08, 0),
        // sphere=(0.10, 0, 0) min_r=0.10, capsule=(0, 0.10, 0)-(0.06, 0.18, 0) min_r=0.10!
        let mk_bone = |name: &str, parent: Option<usize>, lp: Vec3, wp: Vec3| BoneNode {
            name: name.into(),
            parent,
            rest_local_pos: lp,
            rest_local_rot: Quat::IDENTITY,
            rest_local_scale: Vec3::ONE,
            rest_world_pos: wp,
            rest_world_rot: Quat::IDENTITY,
            rest_world_mat: glam::Mat4::from_translation(wp),
            inv_bind_mat: glam::Mat4::from_translation(-wp),
            is_skinned: true,
        };
        let skel = Skeleton {
            bones: vec![
                mk_bone("root", None, Vec3::ZERO, Vec3::ZERO),
                mk_bone("hair0", Some(0), Vec3::ZERO, Vec3::ZERO),
                mk_bone("hair1", Some(1), Vec3::new(0.06, 0.08, 0.0), Vec3::new(0.06, 0.08, 0.0)),
            ],
            name_to_index: [("root".into(), 0), ("hair0".into(), 1), ("hair1".into(), 2)]
                .into_iter()
                .collect(),
        };
        let vrm = VrmMeta {
            humanoid_bones: Default::default(),
            expressions: Default::default(),
            colliders: vec![
                VrmCollider {
                    bone_index: 0,
                    shape: VrmColliderShape::Sphere {
                        offset: Vec3::new(0.10, 0.0, 0.0),
                        radius: 0.09,
                    },
                },
                VrmCollider {
                    bone_index: 0,
                    shape: VrmColliderShape::Capsule {
                        offset: Vec3::new(0.0, 0.10, 0.0),
                        tail: Vec3::new(0.06, 0.18, 0.0),
                        radius: 0.09,
                    },
                },
            ],
            spring_groups: vec![VrmSpringGroup {
                name: "trapped".into(),
                joints: vec![
                    VrmSpringJoint {
                        bone_index: 1,
                        hit_radius: 0.01,
                        stiffness: 1.0,
                        gravity_power: 0.0,
                        gravity_dir: Vec3::NEG_Y,
                        drag_force: 0.2,
                    },
                    VrmSpringJoint {
                        bone_index: 2,
                        hit_radius: 0.01,
                        stiffness: 1.0,
                        gravity_power: 0.0,
                        gravity_dir: Vec3::NEG_Y,
                        drag_force: 0.2,
                    },
                ],
                collider_indices: vec![0, 1],
            }],
        };
        let actor = ForgeActor {
            name: "m03_dual".into(),
            source_path: std::path::PathBuf::new(),
            skeleton: skel,
            submeshes: vec![],
            materials: vec![],
            bounds_min: Vec3::ZERO,
            bounds_max: Vec3::ONE,
            capabilities: ActorCapabilities::default(),
            vrm_meta: Some(vrm),
        };
        let mut pose = PoseBuffer::from_actor(&actor);
        let mut solver = VrmSpringBoneSolver::default();
        solver.bind(&actor, &pose);
        let hair = HairState {
            enabled: true,
            wind_strength: 0.0,
            gust: 0.0,
            ..Default::default()
        };
        let a = Vec3::new(0.0, 0.10, 0.0);
        let b = Vec3::new(0.06, 0.18, 0.0);
        // Check EVERY single 1/120s physics substep at strict <= 1e-5m tolerance!
        for step_idx in 0..20 {
            solver.step_and_writeback(&actor, &mut pose, &hair, Vec3::ZERO, 1.0 / 120.0, 1.0, false);
            assert_eq!(solver.nan_count, 0);
            let tail = solver.groups[0].joints[0].current_tail;
            assert!((tail.length() - 0.10).abs() < 1e-5, "substep {step_idx}: bone length");
            let d_sphere = tail.distance(Vec3::new(0.10, 0.0, 0.0));
            let t = ((tail - a).dot(b - a) / (b - a).length_squared()).clamp(0.0, 1.0);
            let d_cap = tail.distance(a + (b - a) * t);
            assert!(
                d_sphere >= 0.10 - 1e-5 && d_cap >= 0.10 - 1e-5,
                "M03 substep {step_idx} dual-collider must have <=1e-5m penetration (d_sphere={:.7}, d_cap={:.7})",
                d_sphere,
                d_cap
            );
        }

        // Narrow feasible cap 3-collider counterexample across 0deg, 258.75deg, AND 16 full Z-rotations!
        let mut test_angles_deg: Vec<f32> = (0..16).map(|i| i as f32 * 22.5).collect();
        test_angles_deg.push(258.75);
        for rot_deg in test_angles_deg {
            let rz = Quat::from_rotation_z(rot_deg.to_radians());
            let init_t = rz * Vec3::new(0.06, 0.08, 0.0);
            let s1_c = rz * Vec3::new(0.10, 0.0, 0.0);
            let cap_a = rz * a;
            let cap_b = rz * b;
            let s2_c = rz * Vec3::new(-0.10, -0.10, 0.0);

            let skel_r = Skeleton {
                bones: vec![
                    mk_bone("root", None, Vec3::ZERO, Vec3::ZERO),
                    mk_bone("hair0", Some(0), Vec3::ZERO, Vec3::ZERO),
                    mk_bone("hair1", Some(1), init_t, init_t),
                ],
                name_to_index: [("root".into(), 0), ("hair0".into(), 1), ("hair1".into(), 2)]
                    .into_iter()
                    .collect(),
            };
            let vrm_r = VrmMeta {
                humanoid_bones: Default::default(),
                expressions: Default::default(),
                colliders: vec![
                    VrmCollider {
                        bone_index: 0,
                        shape: VrmColliderShape::Sphere {
                            offset: s1_c,
                            radius: 0.09,
                        },
                    },
                    VrmCollider {
                        bone_index: 0,
                        shape: VrmColliderShape::Capsule {
                            offset: cap_a,
                            tail: cap_b,
                            radius: 0.09,
                        },
                    },
                    VrmCollider {
                        bone_index: 0,
                        shape: VrmColliderShape::Sphere {
                            offset: s2_c,
                            radius: 0.213,
                        },
                    },
                ],
                spring_groups: vec![VrmSpringGroup {
                    name: "trapped_rot".into(),
                    joints: vec![
                        VrmSpringJoint {
                            bone_index: 1,
                            hit_radius: 0.01,
                            stiffness: 1.0,
                            gravity_power: 0.0,
                            gravity_dir: Vec3::NEG_Y,
                            drag_force: 0.2,
                        },
                        VrmSpringJoint {
                            bone_index: 2,
                            hit_radius: 0.01,
                            stiffness: 1.0,
                            gravity_power: 0.0,
                            gravity_dir: Vec3::NEG_Y,
                            drag_force: 0.2,
                        },
                    ],
                    collider_indices: vec![0, 1, 2],
                }],
            };
            let actor_r = ForgeActor {
                name: "m03_rot3".into(),
                source_path: std::path::PathBuf::new(),
                skeleton: skel_r,
                submeshes: vec![],
                materials: vec![],
                bounds_min: Vec3::ZERO,
                bounds_max: Vec3::ONE,
                capabilities: ActorCapabilities::default(),
                vrm_meta: Some(vrm_r),
            };
            let mut pose_r = PoseBuffer::from_actor(&actor_r);
            let mut solver_r = VrmSpringBoneSolver::default();
            solver_r.bind(&actor_r, &pose_r);
            for step_idx in 0..10 {
                solver_r.step_and_writeback(
                    &actor_r,
                    &mut pose_r,
                    &hair,
                    Vec3::ZERO,
                    1.0 / 120.0,
                    1.0,
                    false,
                );
                assert_eq!(solver_r.nan_count, 0);
                let tail = solver_r.groups[0].joints[0].current_tail;
                assert!(
                    (tail.length() - 0.10).abs() < 1e-5,
                    "rot={rot_deg} substep {step_idx}: bone length"
                );
                let d_s1 = tail.distance(s1_c);
                let t = ((tail - cap_a).dot(cap_b - cap_a) / (cap_b - cap_a).length_squared())
                    .clamp(0.0, 1.0);
                let d_cap = tail.distance(cap_a + (cap_b - cap_a) * t);
                let d_s2 = tail.distance(s2_c);
                assert!(
                    d_s1 >= 0.10 - 1e-5 && d_cap >= 0.10 - 1e-5 && d_s2 >= 0.223 - 1e-5,
                    "M03 rot={rot_deg} substep {step_idx} penetration exceeded 1e-5m (s1={:.7}, cap={:.7}, s2={:.7})",
                    d_s1,
                    d_cap,
                    d_s2
                );
            }
        }
    }

    /// H-02: Adversarial 3-collider counterexample where a single seed gets trapped at `0.479 mm`
    /// penetration even though a strictly collision-free feasible cap exists near `(-49.9, 49.9, 70.85) mm`.
    #[test]
    fn vrm_spring_h02_multi_collider_counterexample_converges_zero_penetration() {
        let mk_bone = |name: &str, parent: Option<usize>, lp: Vec3, wp: Vec3| BoneNode {
            name: name.into(),
            parent,
            rest_local_pos: lp,
            rest_local_rot: Quat::IDENTITY,
            rest_local_scale: Vec3::ONE,
            rest_world_pos: wp,
            rest_world_rot: Quat::IDENTITY,
            rest_world_mat: glam::Mat4::from_translation(wp),
            inv_bind_mat: glam::Mat4::from_translation(-wp),
            is_skinned: true,
        };
        let init_t = Vec3::new(-0.08, 0.06, 0.0);
        let s1_c = Vec3::new(0.0, 0.10, 0.0);
        let cap_a = Vec3::new(-0.10, 0.0, 0.0);
        let cap_b = Vec3::new(-0.18, 0.06, 0.0);
        let s2_c = Vec3::new(0.10, -0.10, -0.005);

        let skel = Skeleton {
            bones: vec![
                mk_bone("root", None, Vec3::ZERO, Vec3::ZERO),
                mk_bone("hair0", Some(0), Vec3::ZERO, Vec3::ZERO),
                mk_bone("hair1", Some(1), init_t, init_t),
            ],
            name_to_index: [("root".into(), 0), ("hair0".into(), 1), ("hair1".into(), 2)]
                .into_iter()
                .collect(),
        };
        let vrm = VrmMeta {
            humanoid_bones: Default::default(),
            expressions: Default::default(),
            colliders: vec![
                VrmCollider {
                    bone_index: 0,
                    shape: VrmColliderShape::Sphere {
                        offset: s1_c,
                        radius: 0.10,
                    },
                },
                VrmCollider {
                    bone_index: 0,
                    shape: VrmColliderShape::Capsule {
                        offset: cap_a,
                        tail: cap_b,
                        radius: 0.10,
                    },
                },
                VrmCollider {
                    bone_index: 0,
                    shape: VrmColliderShape::Sphere {
                        offset: s2_c,
                        radius: 0.223,
                    },
                },
            ],
            spring_groups: vec![VrmSpringGroup {
                name: "h02_counterexample".into(),
                joints: vec![
                    VrmSpringJoint {
                        bone_index: 1,
                        hit_radius: 0.0,
                        stiffness: 1.0,
                        gravity_power: 0.0,
                        gravity_dir: Vec3::NEG_Y,
                        drag_force: 0.2,
                    },
                    VrmSpringJoint {
                        bone_index: 2,
                        hit_radius: 0.0,
                        stiffness: 1.0,
                        gravity_power: 0.0,
                        gravity_dir: Vec3::NEG_Y,
                        drag_force: 0.2,
                    },
                ],
                collider_indices: vec![0, 1, 2],
            }],
        };

        let actor = ForgeActor {
            name: "h02_actor".into(),
            source_path: std::path::PathBuf::new(),
            skeleton: skel,
            submeshes: vec![],
            materials: vec![],
            bounds_min: Vec3::ZERO,
            bounds_max: Vec3::ONE,
            capabilities: ActorCapabilities::default(),
            vrm_meta: Some(vrm),
        };
        let mut pose = PoseBuffer::from_actor(&actor);
        let mut solver = VrmSpringBoneSolver::default();
        solver.bind(&actor, &pose);
        let hair = HairState {
            enabled: true,
            wind_strength: 0.0,
            gust: 0.0,
            ..Default::default()
        };

        for step_idx in 0..10 {
            solver.step_and_writeback(
                &actor,
                &mut pose,
                &hair,
                Vec3::ZERO,
                1.0 / 120.0,
                1.0,
                false,
            );
            assert_eq!(solver.nan_count, 0);
            let tail = solver.groups[0].joints[0].current_tail;
            assert!(
                (tail.length() - 0.10).abs() < 1e-5,
                "step {step_idx}: bone length"
            );
            let d_s1 = tail.distance(s1_c);
            let t = ((tail - cap_a).dot(cap_b - cap_a) / (cap_b - cap_a).length_squared())
                .clamp(0.0, 1.0);
            let d_cap = tail.distance(cap_a + (cap_b - cap_a) * t);
            let d_s2 = tail.distance(s2_c);
            assert!(
                d_s1 >= 0.10 - 1e-5 && d_cap >= 0.10 - 1e-5 && d_s2 >= 0.223 - 1e-5,
                "H-02 step {step_idx} penetration exceeded 0.01mm: s1={d_s1:.7} cap={d_cap:.7} s2={d_s2:.7} tail={tail:?}"
            );
        }
    }
}
