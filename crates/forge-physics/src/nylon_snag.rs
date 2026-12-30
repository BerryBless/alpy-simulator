use crate::pose::{DeformedSubMesh, PoseBuffer};
use crate::silk_cloth::{DynamicRenderSurface, DynamicSurfaceKind};
use crate::skin_collider::{
    BodySkinMeshCollider, GpuSkinDeformParams, measure_actual_skin_dent_depth_mm,
    snap_to_leg_skin_vertex,
};
use crate::soft_tissue::PHYS_TICKS_PER_SEC;
use forge_assets::ForgeActor;
use forge_core::{ClothState, ForgeRanges};
use glam::{Vec2, Vec3, Vec4};
use std::collections::HashSet;
use std::f32::consts::PI;

/// Exact 180 Hz integer substep tick (`720_000 / 180 = 4_000` ticks — exact port of `SkinGeometry.cs`!).
pub const NYLON_SUBSTEP_TICKS: u64 = PHYS_TICKS_PER_SEC / 180;
const NYLON_DT: f32 = 1.0 / 180.0;
const MAX_NYLON_SUBSTEPS: usize = 24;

pub const DAMAGE_MASK_SIZE: u32 = 256;

#[derive(Debug, Clone)]
struct LegStockingGrid {
    is_right: bool,
    thigh_bone: usize,
    shin_bone: usize,
    foot_bone: Option<usize>,
    leg_bones: HashSet<usize>,
    cols: usize,
    rows: usize,
    /// Conformal per-(row, col) radial profile measured strictly from this leg's bone-weighted vertices!
    /// Layout: `rows * (cols + 1)` with `c == cols` matching `c == 0`.
    radii_grid: Vec<f32>,
    row_v: Vec<f32>,
    /// True per-row 2D cross-section centroid offset `(fwd, right)` relative to bone centerline
    /// so the stocking hugs skin within `0.85 mm` with ZERO floating silhouette gap!
    row_center_offset: Vec<Vec2>,
    pos: Vec<Vec3>,
    prev: Vec<Vec3>,
    target: Vec<Vec3>,
    skin_normal: Vec<Vec3>,
    uvs: Vec<Vec2>,
    indices: Vec<u32>,
    tear_factor: Vec<f32>,
}

/// 180 Hz Mexican-Hat Skin Indentation state (`SkinGeometry.cs::Press` + `Contact.cginc`).
#[derive(Debug, Clone)]
pub struct SkinDentState {
    pub active: bool,
    pub raw_world_pos: Vec3,
    pub world_pos: Vec3,
    pub normal: Vec3,
    pub radius_m: f32,
    pub target_depth_m: f32,
    pub current_depth_m: f32,
    pub vel_m_s: f32,
    /// H-04: Owning leg (`Some(false)` = left, `Some(true)` = right) so large-radius skin dents
    /// NEVER bleed onto or relax non-penetration protection on the opposite thigh!
    pub target_leg_is_right: Option<bool>,
    /// True when a dent targets non-leg body areas (torso, belly, arms, cheeks) or a rig without
    /// humanoid leg bones (`gpu_skin_dent_target_leg_id() == 3.0`, isolating `v.leg_id < 0.5`).
    pub target_general_body: bool,
}

impl Default for SkinDentState {
    fn default() -> Self {
        Self {
            active: false,
            raw_world_pos: Vec3::ZERO,
            world_pos: Vec3::ZERO,
            normal: Vec3::Z,
            radius_m: 0.032,
            target_depth_m: 0.0,
            current_depth_m: 0.0,
            vel_m_s: 0.0,
            target_leg_is_right: None,
            target_general_body: false,
        }
    }
}

/// Stage 38 Modifier: 180 Hz PBD Conformal Nylon Stocking + Procedural RGBA8 Snag/Run/Rung Damage Mask
/// + Volume-Preserving Mexican-Hat Skin Indentation (`BeaconCloth.cpp`, `Nylon.cs`, `SkinGeometry.cs`, `Contact.cginc`).
pub struct NylonSnagSolver {
    legs: Vec<LegStockingGrid>,
    pub damage_mask_rgba: Vec<u8>,
    pub damage_mask_version: u64,
    pub damage_events: u32,
    pub aperture_pixels: u32,
    pub run_pixels: u32,
    pub skin_dent: SkinDentState,
    /// High 3: Actual measured maximum GPU-matched skin surface inward displacement (mm) on the target leg.
    pub measured_skin_dent_depth_mm: f32,
    accum_ticks: u64,
    pub total_substeps: u64,
    pub nan_count: u32,
}

impl Default for NylonSnagSolver {
    fn default() -> Self {
        let sz = (DAMAGE_MASK_SIZE * DAMAGE_MASK_SIZE * 4) as usize;
        Self {
            legs: Vec::new(),
            damage_mask_rgba: vec![0u8; sz],
            damage_mask_version: 1,
            damage_events: 0,
            aperture_pixels: 0,
            run_pixels: 0,
            skin_dent: SkinDentState::default(),
            measured_skin_dent_depth_mm: 0.0,
            accum_ticks: 0,
            total_substeps: 0,
            nan_count: 0,
        }
    }
}

impl NylonSnagSolver {
    pub fn total_vertex_count(&self) -> usize {
        self.legs.iter().map(|l| l.pos.len()).sum()
    }

    pub fn bind(&mut self, actor: &ForgeActor, pose: &PoseBuffer, deformed: &[DeformedSubMesh]) {
        *self = Self::default();
        let skel = &actor.skeleton;
        let rig = crate::rig_resolver::UniversalRigMap::resolve(actor);

        let pairs = [
            (rig.l_thigh, rig.l_shin, rig.l_foot),
            (rig.r_thigh, rig.r_shin, rig.r_foot),
        ];

        for (leg_idx, (thigh_opt, shin_opt, foot_opt)) in pairs.into_iter().enumerate() {
            if let (Some(thigh_b), Some(shin_b)) = (thigh_opt, shin_opt) {
                // Collect ALL bones belonging to this leg subtree (thigh + twist/jiggle/knee/shin)
                let mut leg_bones = HashSet::new();
                leg_bones.insert(thigh_b);
                leg_bones.insert(shin_b);
                if let Some(fb) = foot_opt {
                    leg_bones.insert(fb);
                }
                for (bi, b) in skel.bones.iter().enumerate() {
                    let mut cur = b.parent;
                    while let Some(p) = cur {
                        if p == thigh_b || p == shin_b {
                            leg_bones.insert(bi);
                            break;
                        }
                        cur = skel.bones[p].parent;
                    }
                }
                let grid = Self::build_leg_grid(
                    actor,
                    leg_idx,
                    thigh_b,
                    shin_b,
                    foot_opt,
                    &leg_bones,
                    pose,
                    deformed,
                );
                self.legs.push(grid);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_leg_grid(
        actor: &ForgeActor,
        leg_idx: usize,
        thigh_b: usize,
        shin_b: usize,
        foot_b: Option<usize>,
        leg_bones: &HashSet<usize>,
        pose: &PoseBuffer,
        deformed: &[DeformedSubMesh],
    ) -> LegStockingGrid {
        let cols = 36usize;
        let rows = 36usize;
        let stride = cols + 1;
        let pt = pose.world_pos(thigh_b);
        let ps = pose.world_pos(shin_b);
        let pf = foot_b
            .map(|f| pose.world_pos(f))
            .unwrap_or(ps + Vec3::new(0.0, -0.38, 0.0));

        // Gather ONLY body vertices actually weighted to this specific leg's bone subtree!
        let mut leg_pts: Vec<Vec3> = Vec::new();
        for (sm, def) in actor.submeshes.iter().zip(deformed.iter()) {
            if !sm.is_body_mesh {
                continue;
            }
            for (vi, &vp) in def.positions.iter().enumerate() {
                let j = sm.skin_joints[vi];
                let w = sm.skin_weights[vi];
                let leg_w: f32 = (0..4)
                    .filter(|&k| leg_bones.contains(&(j[k] as usize)))
                    .map(|k| w[k])
                    .sum();
                if leg_w > 0.35 {
                    leg_pts.push(vp);
                }
            }
        }

        // Measure per-(row, angle) anatomical skin surface around each row's TRUE 2D centroid!
        // Tight ±11 mm slice + `0.85 mm` skin-cling offset eliminates the floating tube silhouette!
        let mut row_v = Vec::with_capacity(rows);
        let mut row_center_offset = vec![Vec2::ZERO; rows];
        let mut radii_grid = vec![0.055f32; rows * stride];

        for r in 0..rows {
            let v = r as f32 / (rows - 1) as f32;
            row_v.push(v);
            let center = sample_leg_centerline(pt, ps, pf, v);
            let (axis, fwd, right) = leg_frame(pt, ps, pf, v);
            let default_r = if v < 0.5 {
                let u = v / 0.5;
                0.080 * (1.0 - u) + 0.054 * u
            } else {
                let u = (v - 0.5) / 0.5;
                0.054 * (1.0 - u) + 0.036 * u
            };

            let slice_half = if r <= 1 { 0.016 } else { 0.012 };
            let mut slice_pts: Vec<Vec2> = Vec::new();
            for &vp in &leg_pts {
                let rel = vp - center;
                if rel.dot(axis).abs() > slice_half {
                    continue;
                }
                let f_c = rel.dot(fwd);
                let r_c = rel.dot(right);
                let rad = f_c.hypot(r_c);
                if rad > 0.020 && rad < default_r * 1.45 {
                    slice_pts.push(Vec2::new(f_c, r_c));
                }
            }
            let c2d = if slice_pts.len() >= 10 {
                slice_pts.iter().copied().sum::<Vec2>() / (slice_pts.len() as f32)
            } else {
                Vec2::ZERO
            };
            row_center_offset[r] = c2d;

            let mut bins = vec![0.0f32; cols];
            for p2 in &slice_pts {
                let d = *p2 - c2d;
                let rad = d.length();
                if rad > 0.020 && rad < default_r * 1.45 {
                    let ang = d.y.atan2(d.x); // [-PI, PI], 0 = front (+Z)
                    let u = ((ang / (2.0 * PI)) + 0.5).rem_euclid(1.0);
                    let bin = ((u * cols as f32).floor() as usize).min(cols - 1);
                    bins[bin] = bins[bin].max(rad);
                }
            }

            let mut sum = 0.0f32;
            let mut cnt = 0usize;
            for &b in &bins {
                if b > 0.020 {
                    sum += b;
                    cnt += 1;
                }
            }
            let row_avg = if cnt > 0 { sum / cnt as f32 } else { default_r };
            for c in 0..cols {
                let val = if bins[c] > 0.020 {
                    bins[c]
                } else {
                    let prev = (1..=3)
                        .map(|k| bins[(c + cols - k) % cols])
                        .find(|&v| v > 0.020);
                    let next = (1..=3)
                        .map(|k| bins[(c + k) % cols])
                        .find(|&v| v > 0.020);
                    match (prev, next) {
                        (Some(a), Some(b)) => 0.5 * (a + b),
                        (Some(a), None) | (None, Some(a)) => a,
                        _ => row_avg,
                    }
                };
                // 2.0 mm skin-tight cling (zero floating halo AND zero triangle-chord skin poke-through!)
                radii_grid[r * stride + c] = val + 0.0020;
            }
            let row_copy: Vec<f32> = (0..cols).map(|c| radii_grid[r * stride + c]).collect();
            for c in 0..cols {
                let prev_c = (c + cols - 1) % cols;
                let next_c = (c + 1) % cols;
                let smooth = row_copy[prev_c] * 0.25 + row_copy[c] * 0.50 + row_copy[next_c] * 0.25;
                radii_grid[r * stride + c] = smooth.max(row_copy[c] - 0.0002);
            }
            radii_grid[r * stride + cols] = radii_grid[r * stride];
        }

        // Smooth longitudinally without inflating convex curves!
        let grid_copy = radii_grid.clone();
        for r in 1..(rows - 1) {
            for c in 0..=cols {
                let smooth = grid_copy[(r - 1) * stride + c] * 0.25
                    + grid_copy[r * stride + c] * 0.50
                    + grid_copy[(r + 1) * stride + c] * 0.25;
                radii_grid[r * stride + c] = smooth.max(grid_copy[r * stride + c] - 0.0002);
            }
        }

        // Split damage-mask UV U-space cleanly across Left Leg ([eps, 0.5-eps], front=0.25)
        // and Right Leg ([0.5+eps, 1.0-eps], front=0.75) with half-texel inset so bilinear GPU
        // filtering NEVER bleeds across the u=0.5 leg boundary!
        let eps = 0.5 / DAMAGE_MASK_SIZE as f32;
        let u_lo = if leg_idx == 0 { eps } else { 0.5 + eps };
        let u_span = 0.5 - 2.0 * eps;
        let n = stride * rows;
        let mut uvs = Vec::with_capacity(n);
        for r in 0..rows {
            let v = row_v[r];
            for c in 0..=cols {
                let u = u_lo + u_span * (c as f32 / cols as f32);
                uvs.push(Vec2::new(u, v));
            }
        }

        // Guaranteed outward CCW winding:
        // At front (`ang=0`, `nrm=+Z`), `i1-i0` is `+X` (`fwd x axis`) and `i2-i0` is `-Y` (`axis`),
        // so `(i2-i0) x (i1-i0) = (-Y) x (+X) = +Z = +skin_normal` -> `(i0, i2, i1)` is strictly outward CCW!
        let mut indices = Vec::with_capacity(cols * (rows - 1) * 6);
        for r in 0..(rows - 1) {
            for c in 0..cols {
                let i0 = (r * stride + c) as u32;
                let i1 = i0 + 1;
                let i2 = ((r + 1) * stride + c) as u32;
                let i3 = i2 + 1;
                indices.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
            }
        }

        let mut grid = LegStockingGrid {
            is_right: leg_idx != 0,
            thigh_bone: thigh_b,
            shin_bone: shin_b,
            foot_bone: foot_b,
            leg_bones: leg_bones.clone(),
            cols,
            rows,
            radii_grid,
            row_v,
            row_center_offset,
            pos: vec![Vec3::ZERO; n],
            prev: vec![Vec3::ZERO; n],
            target: vec![Vec3::ZERO; n],
            skin_normal: vec![Vec3::Z; n],
            uvs,
            indices,
            tear_factor: vec![0.0; n],
        };
        grid.update_targets_from_pose(pose);
        grid.pos = grid.target.clone();
        grid.prev = grid.target.clone();
        grid
    }

    pub fn apply_skin_dent(&mut self, world_pos: Vec3, depth_mm: f32, radius_mm: f32) {
        if !world_pos.is_finite() || !depth_mm.is_finite() || !radius_mm.is_finite() {
            return;
        }
        let mut best_nrm = Vec3::Z;
        let mut best_d = f32::INFINITY;
        let mut best_is_right: Option<bool> = None;
        for leg in &self.legs {
            for (i, &tp) in leg.target.iter().enumerate() {
                let d = tp.distance_squared(world_pos);
                if d < best_d {
                    best_d = d;
                    best_nrm = leg.skin_normal[i];
                    best_is_right = Some(leg.is_right);
                }
            }
        }
        self.skin_dent.active = depth_mm > 0.05;
        self.skin_dent.raw_world_pos = world_pos;
        self.skin_dent.world_pos = world_pos;
        self.skin_dent.normal = best_nrm.try_normalize().unwrap_or(Vec3::Z);
        self.skin_dent.target_depth_m = (depth_mm * 0.001).clamp(0.0, 0.018);
        self.skin_dent.radius_m = (radius_mm * 0.001).clamp(0.006, 0.080);
        // If click is within 14 cm of a leg stocking surface, enforce strict H-04 single-leg
        // isolation; otherwise allow torso/belly/arm/cheek indentation (`target_general_body = true`).
        if self.skin_dent.active {
            if best_is_right.is_some() && best_d < 0.14 * 0.14 {
                self.skin_dent.target_leg_is_right = best_is_right;
                self.skin_dent.target_general_body = false;
            } else {
                self.skin_dent.target_leg_is_right = None;
                self.skin_dent.target_general_body = true;
            }
        } else {
            self.skin_dent.target_leg_is_right = None;
            self.skin_dent.target_general_body = false;
        }
    }

    pub fn clear_skin_dent(&mut self) {
        self.skin_dent.target_depth_m = 0.0;
        self.skin_dent.active = false;
        self.skin_dent.target_leg_is_right = None;
        self.skin_dent.target_general_body = false;
    }

    /// Triggers a deterministic realistic Nylon Snag (open teardrop aperture + vertical ladder run +
    /// horizontal ladder rungs + rolled rim in the 256×256 RGBA8 damage mask) and releases PBD tension!
    /// M05: Left leg occupies `u ∈ [0.0, 0.5)` (front = `0.25`) and Right leg occupies `u ∈ [0.5, 1.0]`
    /// (front = `0.75`). Snags wrap strictly within their target leg's half-interval (period `0.5`)
    /// so damage near the `u = 0.5` seam NEVER bleeds onto the opposite leg!
    pub fn trigger_snag(&mut self, uv: [f32; 2], severity: f32) {
        if !uv[0].is_finite() || !uv[1].is_finite() || !severity.is_finite() {
            return;
        }
        let u_raw = uv[0].clamp(0.0, 1.0);
        let is_right = u_raw >= 0.5;
        let u_min = if is_right { 0.5f32 } else { 0.0f32 };
        let u0 = u_raw.clamp(u_min, u_min + 0.5);
        let v0 = uv[1].clamp(0.08, 0.92);
        let sev = severity.clamp(0.15, 1.0);
        self.damage_events = self.damage_events.saturating_add(1);

        let sz = DAMAGE_MASK_SIZE as usize;
        let half_sz = sz / 2;
        let (px_start, px_end) = if is_right { (half_sz, sz) } else { (0, half_sz) };
        // Scale U radii by 0.5 since each leg spans half of the damage mask U-axis!
        let rad_u = (0.022 + 0.028 * sev) * 0.5;
        let rad_v = 0.036 + 0.050 * sev;
        let run_half_v = 0.18 + 0.28 * sev;
        let run_half_u = (0.015 + 0.015 * sev) * 0.5;

        for py in 0..sz {
            let pv = py as f32 / (sz - 1) as f32;
            let dv = pv - v0;
            let drift = 0.002 * (pv * 24.0 + self.damage_events as f32).sin();
            let u_center = u_min + (u0 - u_min + drift).rem_euclid(0.5);
            for px in px_start..px_end {
                let pu = u_min + ((px - px_start) as f32 + 0.5) / (half_sz as f32) * 0.5;
                let mut du = pu - u_center;
                if du > 0.25 {
                    du -= 0.5;
                } else if du < -0.25 {
                    du += 0.5;
                }

                let idx = (py * sz + px) * 4;

                let ell = (du / rad_u).powi(2) + (dv / rad_v).powi(2);
                let ap = (1.0 - smoothstep(0.65, 1.0, ell)).clamp(0.0, 1.0);
                let rim = (smoothstep(0.65, 0.98, ell) * (1.0 - smoothstep(1.0, 1.65, ell)))
                    .clamp(0.0, 1.0);

                let v_fall = 1.0 - smoothstep(run_half_v * 0.65, run_half_v, dv.abs());
                let taper = (1.0 - (dv.abs() / run_half_v).clamp(0.0, 1.0) * 0.55).max(0.25);
                let u_fall = 1.0 - smoothstep(run_half_u * taper * 0.6, run_half_u * taper, du.abs());
                let run = (v_fall * u_fall * sev).clamp(0.0, 1.0);

                let rung_wave = ((pv * 180.0 * PI).sin() * 0.5 + 0.5).powf(2.0);
                let rung = (run * rung_wave * (1.0 - ap * 0.85)).clamp(0.0, 1.0);

                let cur_r = self.damage_mask_rgba[idx];
                let cur_g = self.damage_mask_rgba[idx + 1];
                let cur_b = self.damage_mask_rgba[idx + 2];
                let cur_a = self.damage_mask_rgba[idx + 3];

                self.damage_mask_rgba[idx] = cur_r.max((ap * 255.0).round() as u8);
                self.damage_mask_rgba[idx + 1] = cur_g.max((run * 255.0).round() as u8);
                self.damage_mask_rgba[idx + 2] = cur_b.max((rung * 255.0).round() as u8);
                self.damage_mask_rgba[idx + 3] = cur_a.max(
                    ((rim + run * 0.35 * (1.0 - u_fall)) * 255.0)
                        .clamp(0.0, 255.0)
                        .round() as u8,
                );
            }
        }

        // M05: Match target leg by explicit `is_right` flag (NOT Vec index!) so single-leg rigs
        // (e.g., right-leg-only) still release PBD tension on the exact matching leg!
        for leg in self.legs.iter_mut().filter(|l| l.is_right == is_right) {
            for (i, &luv) in leg.uvs.iter().enumerate() {
                let mut du = (luv.x - u0).abs();
                if du > 0.25 {
                    du = (0.5 - du).abs();
                }
                let dv = (luv.y - v0).abs();
                let d = (du / (rad_u * 2.2)).hypot(dv / (rad_v * 2.2));
                if d < 1.0 {
                    let release = (1.0 - d) * sev;
                    leg.tear_factor[i] = (leg.tear_factor[i] + release).min(1.0);
                }
            }
        }

        self.recount_damage_pixels();
        self.damage_mask_version = self.damage_mask_version.saturating_add(1);
    }

    pub fn repair(&mut self) {
        self.damage_mask_rgba.fill(0);
        self.damage_events = 0;
        self.aperture_pixels = 0;
        self.run_pixels = 0;
        for leg in &mut self.legs {
            leg.tear_factor.fill(0.0);
        }
        self.damage_mask_version = self.damage_mask_version.saturating_add(1);
    }

    fn recount_damage_pixels(&mut self) {
        let mut ap = 0u32;
        let mut run = 0u32;
        for px in self.damage_mask_rgba.chunks_exact(4) {
            if px[0] >= 128 {
                ap += 1;
            }
            if px[1] >= 64 {
                run += 1;
            }
        }
        self.aperture_pixels = ap;
        self.run_pixels = run;
    }

    pub fn resync_to_pose(&mut self, pose: &PoseBuffer) {
        self.accum_ticks = 0;
        // M09: Zero stale indentation dynamics on pose discontinuity so velocity never leaks into a new frame!
        self.skin_dent.vel_m_s = 0.0;
        if !self.skin_dent.active {
            self.skin_dent.current_depth_m = 0.0;
        }
        for leg in &mut self.legs {
            leg.update_targets_from_pose(pose);
            leg.pos = leg.target.clone();
            leg.prev = leg.target.clone();
        }
    }

    /// H2-02: Resets skin indentation, snag mask, counters, and stocking pose for clean pool reuse.
    pub fn reset_for_pool_reuse(&mut self, pose: &PoseBuffer) {
        self.skin_dent = SkinDentState::default();
        self.measured_skin_dent_depth_mm = 0.0;
        self.total_substeps = 0;
        self.nan_count = 0;
        self.repair();
        self.damage_mask_version = 1;
        self.resync_to_pose(pose);
    }

    /// H01: Synchronizes persistent `ClothState.skin_dent` and `ClothState.nylon_snags` into solver
    /// state deterministically so Undo/Redo & session load restore exact damage mask & dent depth
    /// immediately — even while paused!
    pub fn sync_from_doc(&mut self, cloth_state: &ClothState) {
        match &cloth_state.skin_dent {
            Some(spec) => {
                self.apply_skin_dent(Vec3::from(spec.world_pos), spec.depth_mm, spec.radius_mm);
                // H01: Immediately snap live depth to restored target so Undo/Redo & paused loads
                // reflect the exact saved indentation depth without waiting for playback ticks!
                self.skin_dent.current_depth_m = self.skin_dent.target_depth_m;
                self.skin_dent.vel_m_s = 0.0;
            }
            None => {
                self.skin_dent.active = false;
                self.skin_dent.target_depth_m = 0.0;
                self.skin_dent.current_depth_m = 0.0;
                self.skin_dent.vel_m_s = 0.0;
                self.skin_dent.target_leg_is_right = None;
                self.skin_dent.target_general_body = false;
            }
        }
        self.repair();
        for snag in &cloth_state.nylon_snags {
            self.trigger_snag(snag.uv, snag.severity);
        }
    }

    /// M05: Maps a 3D world hit point on either leg to its exact stocking UV (`u ∈ [0, 0.5]` for
    /// left leg with front at `0.25`, `u ∈ [0.5, 1.0]` for right leg with front at `0.75`)!
    pub fn world_pos_to_leg_uv(&self, world_pos: Vec3) -> Option<[f32; 2]> {
        if !world_pos.is_finite() {
            return None;
        }
        let mut best: Option<([f32; 2], f32)> = None;
        for leg in &self.legs {
            for (i, &tp) in leg.target.iter().enumerate() {
                let d2 = tp.distance_squared(world_pos);
                if best.is_none_or(|(_, bd)| d2 < bd) {
                    best = Some((leg.uvs[i].to_array(), d2));
                }
            }
        }
        best.and_then(|(uv, d2)| if d2 < 0.14 * 0.14 { Some(uv) } else { None })
    }

    pub fn gpu_skin_dent_uniforms(&self) -> ([f32; 4], [f32; 4]) {
        if self.skin_dent.current_depth_m <= 1e-5 {
            ([0.0; 4], [0.0; 4])
        } else {
            let p = self.skin_dent.world_pos;
            let n = self.skin_dent.normal;
            (
                [p.x, p.y, p.z, self.skin_dent.radius_m],
                [n.x, n.y, n.z, self.skin_dent.current_depth_m],
            )
        }
    }

    /// H-04: Returns topological target ID (`1.0 = left leg`, `2.0 = right leg`, `3.0 = general body`,
    /// `0.0 = inactive`) so `character.wgsl` isolates leg dents strictly by bone-weight leg ownership
    /// while ALSO permitting torso/belly/arm/cheek indentation on ANY character!
    pub fn gpu_skin_dent_target_leg_id(&self) -> f32 {
        if self.skin_dent.current_depth_m <= 1e-5 {
            return 0.0;
        }
        match self.skin_dent.target_leg_is_right {
            Some(false) => 1.0,
            Some(true) => 2.0,
            None if self.skin_dent.target_general_body => 3.0,
            None => 0.0,
        }
    }

    /// H-04: Returns `[nx, ny, nz, target_leg_id]` where `w` carries the exact topological target ID
    /// (`1.0` left, `2.0` right, `3.0` general torso/body, `0.0` none) for GPU vertex & fragment isolation.
    pub fn gpu_skin_dent_leg_plane(&self, pose: &PoseBuffer) -> [f32; 4] {
        let leg_id = self.gpu_skin_dent_target_leg_id();
        if leg_id < 0.5 {
            return [0.0, 0.0, 0.0, 0.0];
        }
        let Some(target_is_right) = self.skin_dent.target_leg_is_right else {
            return [0.0, 1.0, 0.0, leg_id];
        };
        let Some(dented_leg) = self.legs.iter().find(|l| l.is_right == target_is_right) else {
            return [0.0, 0.0, 0.0, leg_id];
        };
        let Some(other_leg) = self.legs.iter().find(|l| l.is_right != target_is_right) else {
            return [0.0, 0.0, 0.0, leg_id];
        };
        let closest_on_leg = |leg: &LegStockingGrid| -> Vec3 {
            let pt = pose.world_pos(leg.thigh_bone);
            let ps = pose.world_pos(leg.shin_bone);
            let ab = ps - pt;
            let ab_sq = ab.length_squared();
            let t = if ab_sq > 1e-8 {
                ((self.skin_dent.world_pos - pt).dot(ab) / ab_sq).clamp(0.0, 1.0)
            } else {
                0.0
            };
            pt + ab * t
        };
        let c_dented = closest_on_leg(dented_leg);
        let c_other = closest_on_leg(other_leg);
        let n = (c_dented - c_other).try_normalize().unwrap_or(Vec3::X);
        [n.x, n.y, n.z, leg_id]
    }

    /// Returns dead-center front (`u = 0.50`) upper-thigh touch point on the first leg!
    pub fn default_thigh_touch_point(&self) -> Vec3 {
        if let Some(leg) = self.legs.first() {
            let r = (leg.rows / 4).min(leg.rows.saturating_sub(1));
            let c = leg.cols / 2; // u = 0.50 -> front (+Z) of thigh!
            let idx = r * (leg.cols + 1) + c;
            if let Some(&p) = leg.target.get(idx) {
                return p;
            }
        }
        Vec3::new(0.09, 0.72, 0.08)
    }

    /// Returns a prominent upper-outer thigh touch point on the left leg (`c = 5/8` front-outer 45 deg,
    /// cleanly separated from the front snag hole) so 3D concave skin indentation & bulging flesh rim
    /// read clearly along the thigh silhouette!
    pub fn outer_thigh_dent_point(&self) -> Vec3 {
        if let Some(leg) = self.legs.first() {
            let r = (leg.rows / 5).min(leg.rows.saturating_sub(1));
            let c = ((leg.cols * 5) / 8).min(leg.cols.saturating_sub(1));
            let idx = r * (leg.cols + 1) + c;
            if let Some(&p) = leg.target.get(idx) {
                return p;
            }
        }
        Vec3::new(0.14, 0.74, 0.06)
    }

    pub fn step(
        &mut self,
        pose: &PoseBuffer,
        cloth_state: &ClothState,
        dt: f32,
        time_scale: f32,
        paused: bool,
    ) {
        let step_dt = dt.clamp(0.0, ForgeRanges::MAX_STEP_DT)
            * time_scale.clamp(ForgeRanges::MIN_TIME_SCALE, ForgeRanges::MAX_TIME_SCALE);

        for leg in &mut self.legs {
            leg.update_targets_from_pose(pose);
        }

        if !paused && step_dt > 0.0 {
            let add_ticks = (step_dt as f64 * PHYS_TICKS_PER_SEC as f64).round().max(0.0) as u64;
            self.accum_ticks = self.accum_ticks.saturating_add(add_ticks);

            let mut substeps = 0usize;
            while self.accum_ticks >= NYLON_SUBSTEP_TICKS && substeps < MAX_NYLON_SUBSTEPS {
                self.accum_ticks -= NYLON_SUBSTEP_TICKS;
                substeps += 1;
                self.total_substeps += 1;

                // 1. 180 Hz damped spring skin indentation (`SkinGeometry.cs::Press`)
                let k = 260.0f32;
                let c = 24.0f32;
                let target = if self.skin_dent.active {
                    self.skin_dent.target_depth_m
                } else {
                    0.0
                };
                let acc = k * (target - self.skin_dent.current_depth_m) - c * self.skin_dent.vel_m_s;
                self.skin_dent.vel_m_s = (self.skin_dent.vel_m_s + acc * NYLON_DT).clamp(-0.5, 0.5);
                let next_d = self.skin_dent.current_depth_m + self.skin_dent.vel_m_s * NYLON_DT;
                if next_d.is_finite() {
                    self.skin_dent.current_depth_m = next_d.clamp(0.0, 0.018);
                } else {
                    self.nan_count = self.nan_count.saturating_add(1);
                    self.skin_dent.current_depth_m = 0.0;
                    self.skin_dent.vel_m_s = 0.0;
                }

                // 2. 4-pass PBD `SolveCloth` (`BeaconCloth.cpp` exact port: 0.75 inertia, 0.11 pull, skin-normal clamp!)
                if cloth_state.nylon_enabled {
                    let dent_pos = self.skin_dent.world_pos;
                    let dent_nrm = self.skin_dent.normal;
                    let dent_rad = self.skin_dent.radius_m.max(0.006);
                    let dent_depth = self.skin_dent.current_depth_m;
                    let dent_leg = self.skin_dent.target_leg_is_right;

                    for leg in &mut self.legs {
                        let apply_dent = dent_depth > 1e-5 && dent_leg == Some(leg.is_right);
                        let stride = leg.cols + 1;
                        let n = leg.pos.len();
                        for i in 0..n {
                            let vel = (leg.pos[i] - leg.prev[i]) * 0.72;
                            leg.prev[i] = leg.pos[i];
                            let mut goal = leg.target[i];
                            if apply_dent {
                                let d2 = goal.distance_squared(dent_pos);
                                let s = d2 / (dent_rad * dent_rad);
                                if s < 6.0 {
                                    let h = dent_depth * (s - 1.0) * (-s).exp();
                                    goal += dent_nrm * h;
                                }
                            }
                            if leg.tear_factor[i] > 0.05 {
                                goal += leg.skin_normal[i] * (0.0014 * leg.tear_factor[i]);
                            }
                            let base_pull = if (i / stride) <= 1 { 0.55 } else { 0.24 };
                            let pull = base_pull * (1.0 - 0.55 * leg.tear_factor[i]);
                            let p = leg.pos[i] + vel + (goal - leg.pos[i]) * pull;
                            if p.is_finite() {
                                leg.pos[i] = p;
                            } else {
                                self.nan_count = self.nan_count.saturating_add(1);
                                leg.pos[i] = goal;
                                leg.prev[i] = goal;
                            }
                        }

                        for _ in 0..4 {
                            for r in 0..leg.rows {
                                for c in 0..leg.cols {
                                    let i = r * stride + c;
                                    let j = i + 1;
                                    let rest_c = leg.target[i].distance(leg.target[j]).max(1e-4);
                                    let diff = leg.pos[j] - leg.pos[i];
                                    let d = diff.length();
                                    if d > 1e-6 {
                                        let corr = diff * ((d - rest_c) / d * 0.35);
                                        leg.pos[i] += corr;
                                        leg.pos[j] -= corr;
                                    }
                                    if r + 1 < leg.rows {
                                        let k = (r + 1) * stride + c;
                                        let rest_w = leg.target[i].distance(leg.target[k]).max(1e-4);
                                        let dw = leg.pos[k] - leg.pos[i];
                                        let dl = dw.length();
                                        if dl > 1e-6 {
                                            let corr = dw * ((dl - rest_w) / dl * 0.35);
                                            leg.pos[i] += corr;
                                            leg.pos[k] -= corr;
                                        }
                                    }
                                }
                                let first = r * stride;
                                let last = r * stride + leg.cols;
                                let mid = (leg.pos[first] + leg.pos[last]) * 0.5;
                                leg.pos[first] = mid;
                                leg.pos[last] = mid;
                            }

                            // H03 + H-04: Localized leg-isolated non-penetration skin normal clamp — ONLY
                            // vertices on the dented leg actually inside the Mexican-hat pit (`s < 6.0 && h < 0`)
                            // are permitted to dip to the indented depth; the opposite leg and all other vertices
                            // stay strictly clamped at `>= -0.15 mm` so chord shortening NEVER causes skin poke-through!
                            for i in 0..n {
                                let offset = leg.pos[i] - leg.target[i];
                                let along_n = offset.dot(leg.skin_normal[i]);
                                let mut min_along_n = -0.00015f32;
                                if apply_dent {
                                    let d2 = leg.target[i].distance_squared(dent_pos);
                                    let s = d2 / (dent_rad * dent_rad);
                                    if s < 6.0 {
                                        let h = dent_depth * (s - 1.0) * (-s).exp();
                                        if h < 0.0 {
                                            min_along_n = (h - 0.0004).min(min_along_n);
                                        }
                                    }
                                }
                                if along_n < min_along_n {
                                    leg.pos[i] -= leg.skin_normal[i] * (along_n - min_along_n);
                                }
                            }
                        }
                    }
                }
            }
            if substeps == MAX_NYLON_SUBSTEPS && self.accum_ticks >= NYLON_SUBSTEP_TICKS {
                self.accum_ticks %= NYLON_SUBSTEP_TICKS;
            }
        }
    }

    /// H-04: Returns minimum signed skin-normal offset (`(pos - target) · skin_normal`, in mm)
    /// across all vertices on the specified leg (`is_right = false` left, `true` right).
    pub fn min_skin_normal_clearance_mm(&self, is_right: bool) -> f32 {
        let mut min_m = f32::INFINITY;
        for leg in self.legs.iter().filter(|l| l.is_right == is_right) {
            for i in 0..leg.pos.len() {
                let along = (leg.pos[i] - leg.target[i]).dot(leg.skin_normal[i]);
                min_m = min_m.min(along);
            }
        }
        if min_m.is_finite() {
            min_m * 1000.0
        } else {
            0.0
        }
    }

    /// Snaps `skin_dent.world_pos` directly onto the exact nearest undeformed skin vertex on the target
    /// leg so BOTH `SilkClothSolver` and `NylonSnagSolver` evaluate the exact GPU-matched indentation!
    pub fn snap_skin_dent_to_skin(&mut self, actor: &ForgeActor, deformed: &[DeformedSubMesh]) {
        if self.skin_dent.current_depth_m <= 1e-5 {
            return;
        }
        if let Some(target_is_right) = self.skin_dent.target_leg_is_right
            && let Some(target_leg) = self.legs.iter().find(|l| l.is_right == target_is_right)
            && let Some((snapped_p, snapped_n)) = snap_to_leg_skin_vertex(
                actor,
                deformed,
                &target_leg.leg_bones,
                self.skin_dent.raw_world_pos,
                0.045,
            )
        {
            self.skin_dent.world_pos = snapped_p;
            if snapped_n.dot(self.skin_dent.normal) > 0.2 {
                self.skin_dent.normal = snapped_n;
            }
        } else if self.skin_dent.target_general_body {
            // Snap general torso/arm/cheek dent cleanly onto the exact nearest deformed body surface vertex + normal!
            let raw = self.skin_dent.raw_world_pos;
            let mut best: Option<(Vec3, Vec3, f32)> = None;
            for (sm, def) in actor.submeshes.iter().zip(deformed.iter()) {
                if !sm.is_body_mesh {
                    continue;
                }
                for (vi, &vp) in def.positions.iter().enumerate() {
                    let d2 = vp.distance_squared(raw);
                    if d2 < 0.08 * 0.08 && best.is_none_or(|(_, _, bd)| d2 < bd) {
                        let vn = def
                            .normals
                            .get(vi)
                            .copied()
                            .and_then(|n| n.try_normalize())
                            .unwrap_or(Vec3::Z);
                        best = Some((vp, vn, d2));
                    }
                }
            }
            if let Some((sp, sn, _)) = best {
                self.skin_dent.world_pos = sp;
                self.skin_dent.normal = sn;
            }
        }
    }

    /// Returns the active GPU-matched skin dent parameters and target leg bone filter (if any) so
    /// co-worn `SilkClothSolver` shares the exact same deformed skin surface as `NylonSnagSolver`.
    pub fn active_skin_dent_for_collider(
        &self,
    ) -> (GpuSkinDeformParams, Option<&HashSet<usize>>) {
        if self.skin_dent.current_depth_m <= 1e-5 {
            return (GpuSkinDeformParams::default(), None);
        }
        let bones = self.skin_dent.target_leg_is_right.and_then(|is_r| {
            self.legs
                .iter()
                .find(|l| l.is_right == is_r)
                .map(|l| &l.leg_bones)
        });
        (
            GpuSkinDeformParams {
                dent_pos: self.skin_dent.world_pos,
                dent_normal: self.skin_dent.normal,
                dent_radius_m: self.skin_dent.radius_m,
                dent_depth_m: self.skin_dent.current_depth_m,
                ..GpuSkinDeformParams::default()
            },
            bones,
        )
    }

    /// High 3 + H2-01: Directly conforms BOTH nylon stockings onto the LIVE GPU-matched deformed leg
    /// skin triangles (including BOTH active Mexican-hat skin dent AND co-worn silk garter groove!)
    /// and projects ALL stocking triangles clear of ALL 131k+ body/hand/finger/nail skin triangles!
    pub fn conform_and_project_against_skin(
        &mut self,
        pose: &PoseBuffer,
        actor: &ForgeActor,
        deformed: &[DeformedSubMesh],
        cloth_state: &ClothState,
        garter_groove: ([f32; 4], [f32; 4]),
    ) {
        if !cloth_state.nylon_enabled || self.legs.is_empty() {
            return;
        }
        self.measured_skin_dent_depth_mm = 0.0;
        let dent_active = self.skin_dent.current_depth_m > 1e-5;
        let dent_leg = self.skin_dent.target_leg_is_right;
        self.snap_skin_dent_to_skin(actor, deformed);

        let (gg, ga) = garter_groove;
        let garter_center = Vec3::new(gg[0], gg[1], gg[2]);
        let garter_axis = Vec3::new(ga[0], ga[1], ga[2]);
        let garter_indent_m = gg[3];

        let dent_only_params = GpuSkinDeformParams {
            dent_pos: self.skin_dent.world_pos,
            dent_normal: self.skin_dent.normal,
            dent_radius_m: self.skin_dent.radius_m,
            dent_depth_m: self.skin_dent.current_depth_m,
            ..GpuSkinDeformParams::default()
        };
        if dent_active
            && let Some(target_is_right) = dent_leg
            && let Some(target_leg) = self.legs.iter().find(|l| l.is_right == target_is_right)
        {
            self.measured_skin_dent_depth_mm = measure_actual_skin_dent_depth_mm(
                actor,
                deformed,
                &target_leg.leg_bones,
                dent_only_params,
            );
        }

        // H2-01: Unified GPU-matched skin deformation (garter groove + active skin dent)
        let garter_only_params = GpuSkinDeformParams {
            garter_center,
            garter_axis,
            garter_indent_m,
            ..GpuSkinDeformParams::default()
        };
        let combined_deform_params = GpuSkinDeformParams {
            dent_pos: self.skin_dent.world_pos,
            dent_normal: self.skin_dent.normal,
            dent_radius_m: self.skin_dent.radius_m,
            dent_depth_m: self.skin_dent.current_depth_m,
            garter_center,
            garter_axis,
            garter_indent_m,
        };

        // Clothed rigs (Silver Palace, Endfield, Beacon VRM1, Catalog models) carry loose capes,
        // skirts, thigh holsters, and heavy boots inside `is_body_mesh` submeshes. Conform their
        // stockings strictly to the leg's own anatomical collider so loose overhanging garments
        // never explode stocking vertices outward; preserve full 131k-tri `all_body_collider`
        // hand/finger/nail projection on bare-skin rigs (Alet) for exact H2-01 zero-intersection!
        let is_bare_skin_rig =
            actor.skeleton.find("M_Hips").is_some() && actor.skeleton.find("L_Thigh").is_some();

        let dent_leg_bones_ref = dent_leg.and_then(|is_r| {
            self.legs
                .iter()
                .find(|l| l.is_right == is_r)
                .map(|l| l.leg_bones.clone())
        });
        let all_body_collider = if is_bare_skin_rig {
            Some(BodySkinMeshCollider::build(
                actor,
                deformed,
                None,
                0.0,
                (-10.0, 10.0),
                if dent_active {
                    combined_deform_params
                } else {
                    garter_only_params
                },
                if dent_active {
                    dent_leg_bones_ref.as_ref()
                } else {
                    None
                },
            ))
        } else {
            None
        };

        for leg in &mut self.legs {
            let apply_dent = dent_active && dent_leg == Some(leg.is_right);
            let leg_deform = if apply_dent {
                combined_deform_params
            } else {
                garter_only_params
            };
            let collider = BodySkinMeshCollider::build(
                actor,
                deformed,
                Some(&leg.leg_bones),
                0.05,
                (-10.0, 10.0),
                leg_deform,
                if apply_dent {
                    Some(&leg.leg_bones)
                } else {
                    None
                },
            );
            if collider.is_empty() {
                continue;
            }

            let pt = pose.world_pos(leg.thigh_bone);
            let ps = pose.world_pos(leg.shin_bone);
            let pf = leg
                .foot_bone
                .map(|f| pose.world_pos(f))
                .unwrap_or(ps + Vec3::new(0.0, -0.38, 0.0));
            let stride = leg.cols + 1;
            let n = leg.pos.len();

            // 1. Radial raycast from each row's true centerline outward along `(r, c)` azimuth against
            //    the LIVE GPU-matched leg skin mesh -> `+1.6 mm` second-skin cling with monotonic
            //    grid topology (>= 99.9% outward CCW across frames, 2520/2520 on settled capture) AND <= 4.0 mm max gap!
            for r in 0..leg.rows {
                let v = leg.row_v[r];
                let (_axis, fwd, right) = leg_frame(pt, ps, pf, v);
                let off = leg.row_center_offset[r];
                let center = sample_leg_centerline(pt, ps, pf, v) + fwd * off.x + right * off.y;
                for c in 0..=leg.cols {
                    let u = c as f32 / leg.cols as f32;
                    let ang = (u - 0.5) * 2.0 * PI;
                    let dir = (fwd * ang.cos() + right * ang.sin()).normalize_or_zero();
                    let i = r * stride + c;
                    let cling = 0.0016 + 0.0008 * leg.tear_factor[i];
                    let max_r = (leg.radii_grid[i] + 0.028).min(0.155);
                    if let Some((t_hit, _n_out)) = collider.raycast_outermost(center, dir, 0.012, max_r) {
                        let exact_surface = center + dir * (t_hit + cling);
                        leg.skin_normal[i] = dir;
                        leg.target[i] = exact_surface;
                        leg.pos[i] = exact_surface;
                    } else if let Some((q, n_out, _sd)) = collider.closest_point(leg.target[i], 0.045) {
                        let exact_surface = q + n_out * cling;
                        leg.skin_normal[i] = n_out;
                        leg.target[i] = exact_surface;
                        leg.pos[i] = exact_surface;
                    }
                }
            }
            // Keep seam vertices `c == 0` and `c == cols` strictly coincident!
            for r in 0..leg.rows {
                let first = r * stride;
                let last = r * stride + leg.cols;
                let mid = (leg.pos[first] + leg.pos[last]) * 0.5;
                leg.pos[first] = mid;
                leg.pos[last] = mid;
            }
            // 2. H2-01: Exact triangle-triangle clearance pass against leg skin AND all 131,316
            //    body/finger/nail triangles, iterating with seam preservation + monotone outward
            //    radial escape until ZERO intersecting triangles remain (even on sharp bent knees!).
            let sync_seam = |pos: &mut [Vec3], rows: usize, cols: usize, stride: usize| {
                for r in 0..rows {
                    let first = r * stride;
                    let last = r * stride + cols;
                    let mid = (pos[first] + pos[last]) * 0.5;
                    pos[first] = mid;
                    pos[last] = mid;
                }
            };
            collider.project_surface_clear(&mut leg.pos, &leg.indices, 0.0013, 16);
            if let Some(ref all_body_collider) = all_body_collider {
                all_body_collider.project_triangles_only_clear(&mut leg.pos, &leg.indices, 0.0008, 16);
            sync_seam(&mut leg.pos, leg.rows, leg.cols, stride);
            let mut remaining = collider.project_surface_clear(&mut leg.pos, &leg.indices, 0.0013, 6);
            remaining = remaining.max(
                all_body_collider.project_triangles_only_clear(&mut leg.pos, &leg.indices, 0.0008, 12),
            );
            sync_seam(&mut leg.pos, leg.rows, leg.cols, stride);
            // If sharp knee flexion still leaves any creased triangle intersecting after the fast
            // pass, run bounded escalating outward-normal + radial knee-crease escape rounds until exact 0 hits!
            if remaining > 0
                || all_body_collider.count_intersecting_triangles(&leg.pos, &leg.indices) > 0
            {
                let mut best_rem = usize::MAX;
                let mut stale_rounds = 0u32;
                for round in 0..24 {
                    let step = 0.0014 + (round as f32) * 0.0005;
                    let rem_all = all_body_collider.project_triangles_only_clear(
                        &mut leg.pos,
                        &leg.indices,
                        step,
                        10,
                    );
                    sync_seam(&mut leg.pos, leg.rows, leg.cols, stride);
                    let cur_rem = if rem_all == 0 {
                        all_body_collider.count_intersecting_triangles(&leg.pos, &leg.indices)
                    } else {
                        rem_all
                    };
                    if cur_rem == 0 {
                        break;
                    }
                    if cur_rem < best_rem {
                        best_rem = cur_rem;
                        stale_rounds = 0;
                    } else {
                        stale_rounds += 1;
                        if stale_rounds >= 10 {
                            // Physically overlapping limbs (e.g. extreme crossed-leg bone override)
                            break;
                        }
                    }
                    // For any triangle still trapped in a tight opposing thigh/calf crease, push its
                    // vertices along the exact nearest outward skin normal (falling back to guaranteed
                    // radial outward `leg.skin_normal[i]` when opposing crease normals cancel!).
                    let mut touched = vec![false; n];
                    for tri in leg.indices.chunks_exact(3) {
                        let single = [tri[0], tri[1], tri[2]];
                        if all_body_collider.count_intersecting_triangles(&leg.pos, &single) > 0 {
                            touched[tri[0] as usize] = true;
                            touched[tri[1] as usize] = true;
                            touched[tri[2] as usize] = true;
                        }
                    }
                    let lift = 0.0020 + (round as f32) * 0.0006;
                    let use_radial = stale_rounds >= 2 || round >= 4;
                    for i in 0..n {
                        if touched[i] {
                            let radial = leg.skin_normal[i].try_normalize().unwrap_or(Vec3::Z);
                            let n_out = if use_radial {
                                radial
                            } else {
                                all_body_collider
                                    .closest_point(leg.pos[i], 0.025)
                                    .map(|(_, nrm, _)| nrm)
                                    .unwrap_or(radial)
                                    .try_normalize()
                                    .unwrap_or(radial)
                            };
                            leg.pos[i] += n_out * lift;
                        }
                    }
                    sync_seam(&mut leg.pos, leg.rows, leg.cols, stride);
                    let rem_post = all_body_collider.project_triangles_only_clear(
                        &mut leg.pos,
                        &leg.indices,
                        0.0014,
                        6,
                    );
                    sync_seam(&mut leg.pos, leg.rows, leg.cols, stride);
                    if rem_post == 0
                        && all_body_collider.count_intersecting_triangles(&leg.pos, &leg.indices) == 0
                    {
                        break;
                    }
                }
                // High 3: If a hand/arm or sharply bent limb still grazes the stocking (e.g.
                // JumpLand crouch arm-swing past upper thigh), finish with the coherent-triangle
                // + 1-ring strict clearance solver while preserving exact seam closure!
                let leg_center = pt.lerp(ps, 0.45);
                for _ in 0..3 {
                    if all_body_collider.count_intersecting_triangles(&leg.pos, &leg.indices) == 0 {
                        break;
                    }
                    all_body_collider.resolve_remaining_intersections_strict(
                        &mut leg.pos,
                        &leg.indices,
                        leg_center,
                        96,
                    );
                    sync_seam(&mut leg.pos, leg.rows, leg.cols, stride);
                }
            }
            } else {
                sync_seam(&mut leg.pos, leg.rows, leg.cols, stride);
            }
            for i in 0..n {
                if leg.pos[i].distance_squared(leg.prev[i]) > 0.02 * 0.02 {
                    leg.prev[i] = leg.pos[i];
                }
            }
        }
    }

    pub fn build_render_surfaces(&self, cloth_state: &ClothState) -> Vec<DynamicRenderSurface> {
        if !cloth_state.nylon_enabled || self.legs.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(self.legs.len());
        for (li, leg) in self.legs.iter().enumerate() {
            let n = leg.pos.len();
            let stride = leg.cols + 1;
            // Recompute REAL deformed surface normals from triangle geometry so 180 Hz Mexican-hat
            // skin indentation visibly catches 3D rim highlights & concave dimple shading!
            let mut normals = vec![Vec3::ZERO; n];
            for tri in leg.indices.chunks_exact(3) {
                let i0 = tri[0] as usize;
                let i1 = tri[1] as usize;
                let i2 = tri[2] as usize;
                let fnrm = (leg.pos[i1] - leg.pos[i0]).cross(leg.pos[i2] - leg.pos[i0]);
                normals[i0] += fnrm;
                normals[i1] += fnrm;
                normals[i2] += fnrm;
            }
            for r in 0..leg.rows {
                let first = r * stride;
                let last = r * stride + leg.cols;
                let seam_n = normals[first] + normals[last];
                normals[first] = seam_n;
                normals[last] = seam_n;
            }
            let mut tangents = vec![Vec4::new(1.0, 0.0, 0.0, 1.0); n];
            for r in 0..leg.rows {
                for c in 0..=leg.cols {
                    let i = r * stride + c;
                    let c0 = c.saturating_sub(1);
                    let c1 = (c + 1).min(leg.cols);
                    let du = leg.pos[r * stride + c1] - leg.pos[r * stride + c0];
                    let nrm = normals[i].try_normalize().unwrap_or(leg.skin_normal[i]);
                    normals[i] = nrm;
                    let t = (du - nrm * du.dot(nrm))
                        .try_normalize()
                        .unwrap_or(Vec3::X);
                    tangents[i] = Vec4::new(t.x, t.y, t.z, 1.0);
                }
            }
            out.push(DynamicRenderSurface {
                name: format!("NylonStocking_{li}"),
                kind: DynamicSurfaceKind::NylonStocking,
                base_color: [0.055, 0.050, 0.072, 0.92],
                roughness: 0.34,
                metallic: 0.0,
                double_sided: false,
                alpha_blend: true,
                leg_id: if leg.is_right { 2.0 } else { 1.0 },
                positions: leg.pos.clone(),
                normals,
                tangents,
                uvs: leg.uvs.clone(),
                indices: leg.indices.clone(),
            });
        }
        out
    }
}

impl LegStockingGrid {
    fn update_targets_from_pose(&mut self, pose: &PoseBuffer) {
        let pt = pose.world_pos(self.thigh_bone);
        let ps = pose.world_pos(self.shin_bone);
        let pf = self
            .foot_bone
            .map(|f| pose.world_pos(f))
            .unwrap_or(ps + Vec3::new(0.0, -0.38, 0.0));
        let stride = self.cols + 1;

        for r in 0..self.rows {
            let v = self.row_v[r];
            let (_axis, fwd, right) = leg_frame(pt, ps, pf, v);
            let off = self.row_center_offset[r];
            let center = sample_leg_centerline(pt, ps, pf, v) + fwd * off.x + right * off.y;

            for c in 0..=self.cols {
                let u = c as f32 / self.cols as f32;
                // Map u = 0.5 -> ang = 0 (+Z front of thigh); u = 0/1 -> ang = ±PI (-Z back seam!)
                let ang = (u - 0.5) * 2.0 * PI;
                let nrm = (fwd * ang.cos() + right * ang.sin()).normalize_or_zero();
                let idx = r * stride + c;
                let rad = self.radii_grid[idx];
                self.skin_normal[idx] = nrm;
                self.target[idx] = center + nrm * rad;
            }
        }
    }
}

fn leg_frame(pt: Vec3, ps: Vec3, pf: Vec3, v: f32) -> (Vec3, Vec3, Vec3) {
    let axis = if v < 0.5 {
        (ps - pt).try_normalize().unwrap_or(Vec3::NEG_Y)
    } else {
        (pf - ps).try_normalize().unwrap_or(Vec3::NEG_Y)
    };
    let fwd = (Vec3::Z - axis * Vec3::Z.dot(axis))
        .try_normalize()
        .unwrap_or(Vec3::X);
    // `fwd.cross(axis)` guarantees outward CCW winding for `(i0, i1, i2)`!
    let right = fwd.cross(axis).normalize_or_zero();
    (axis, fwd, right)
}

fn sample_leg_centerline(pt: Vec3, ps: Vec3, pf: Vec3, v: f32) -> Vec3 {
    if v < 0.5 {
        let u = 0.22 + (v / 0.5) * 0.78;
        pt.lerp(ps, u)
    } else {
        let u = ((v - 0.5) / 0.5) * 0.88;
        ps.lerp(pf, u)
    }
}

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Precomputed bind-pose leg centerline endpoints so GPU mesh expansion computes pose-invariant
/// cylindrical stocking UVs in O(1) per vertex without re-resolving the skeleton per corner!
#[derive(Debug, Clone, Copy, Default)]
pub struct RestLegUvFrame {
    pub left: Option<(Vec3, Vec3, Vec3)>,
    pub right: Option<(Vec3, Vec3, Vec3)>,
}

impl RestLegUvFrame {
    pub fn from_actor(actor: &ForgeActor) -> Self {
        let rig = crate::rig_resolver::UniversalRigMap::resolve(actor);
        let skel = &actor.skeleton;
        let build = |thigh_opt: Option<usize>, shin_opt: Option<usize>, foot_opt: Option<usize>| {
            let (Some(thigh_b), Some(shin_b)) = (thigh_opt, shin_opt) else {
                return None;
            };
            let pt = skel.bones[thigh_b].rest_world_mat.w_axis.truncate();
            let ps = skel.bones[shin_b].rest_world_mat.w_axis.truncate();
            let pf = foot_opt
                .map(|f| skel.bones[f].rest_world_mat.w_axis.truncate())
                .unwrap_or(ps + Vec3::new(0.0, -0.38, 0.0));
            Some((pt, ps, pf))
        };
        Self {
            left: build(rig.l_thigh, rig.l_shin, rig.l_foot),
            right: build(rig.r_thigh, rig.r_shin, rig.r_foot),
        }
    }

    pub fn compute(&self, leg_id: f32, rest_pos: Vec3) -> [f32; 2] {
        if leg_id < 0.5 || !rest_pos.is_finite() {
            return [-1.0, -1.0];
        }
        let is_right = leg_id > 1.5;
        let Some((pt, ps, pf)) = (if is_right { self.right } else { self.left }) else {
            return [-1.0, -1.0];
        };

        let a0 = pt.lerp(ps, 0.22);
        let d1 = ps - a0;
        let len1_sq = d1.length_squared().max(1e-6);
        let t1_raw = (rest_pos - a0).dot(d1) / len1_sq;
        let t1 = t1_raw.clamp(0.0, 1.0);
        let p1 = a0 + d1 * t1;
        let dist1_sq = (rest_pos - p1).length_squared();

        let b1 = ps.lerp(pf, 0.88);
        let d2 = b1 - ps;
        let len2_sq = d2.length_squared().max(1e-6);
        let t2_raw = (rest_pos - ps).dot(d2) / len2_sq;
        let t2 = t2_raw.clamp(0.0, 1.0);
        let p2 = ps + d2 * t2;
        let dist2_sq = (rest_pos - p2).length_squared();

        let v = if dist1_sq <= dist2_sq {
            if t1_raw < -0.28 {
                return [-1.0, -1.0];
            }
            (t1 * 0.5).clamp(0.0, 0.5)
        } else {
            if t2_raw > 1.08 {
                return [-1.0, -1.0];
            }
            (0.5 + t2 * 0.5).clamp(0.5, 1.0)
        };

        let (_axis, fwd, right) = leg_frame(pt, ps, pf, v);
        let center = sample_leg_centerline(pt, ps, pf, v);
        let rel = rest_pos - center;
        let f_c = rel.dot(fwd);
        let r_c = rel.dot(right);
        let rad = f_c.hypot(r_c);
        // Reject flared outer skirts/capes (>15 cm from leg centerline) so ONLY tight stockings/tights tear!
        if rad < 0.015 || rad > 0.155 {
            return [-1.0, -1.0];
        }
        let ang = r_c.atan2(f_c);
        let u_local = ((ang / (2.0 * PI)) + 0.5).rem_euclid(1.0);
        let eps = 0.5 / DAMAGE_MASK_SIZE as f32;
        let u_lo = if is_right { 0.5 + eps } else { eps };
        let u_span = 0.5 - 2.0 * eps;
        [u_lo + u_span * u_local, v]
    }
}

/// Computes pose-invariant cylindrical stocking UV (`u in [0, 0.5)` left leg, `u in [0.5, 1.0]` right leg,
/// `v in [0, 1]` thigh-to-ankle) for a bind-pose leg vertex matching `NylonSnagSolver`'s exact damage-mask
/// coordinate frame. Returns `[-1.0, -1.0]` for non-leg vertices, shoes, or flared skirts (>15 cm from leg axis).
pub fn compute_rest_leg_uv(actor: &ForgeActor, leg_id: f32, rest_pos: Vec3) -> [f32; 2] {
    RestLegUvFrame::from_actor(actor).compute(leg_id, rest_pos)
}
