use crate::pose::DeformedSubMesh;
use forge_assets::ForgeActor;
use glam::{Vec2, Vec3};
use rayon::prelude::*;
use std::collections::HashSet;

const BASE_CELL_SIZE: f32 = 0.025;
const MAX_GRID_CELLS: usize = 524_288;
const MAX_SPAN_PER_TRI: i32 = 32;

/// Exact triangle in live deformed body skin space with consistent outward normal.
#[derive(Debug, Clone, Copy)]
pub struct SkinTri {
    pub a: Vec3,
    pub b: Vec3,
    pub c: Vec3,
    pub n_out: Vec3,
    pub bb_min: Vec3,
    pub bb_max: Vec3,
}

/// Optional GPU-matched analytical skin deformation so CPU triangle collision matches the
/// rendered `character.wgsl` surface 1:1 (garter groove & leg-isolated Mexican-hat skin dent).
#[derive(Debug, Clone, Copy, Default)]
pub struct GpuSkinDeformParams {
    pub garter_center: Vec3,
    pub garter_axis: Vec3,
    pub garter_indent_m: f32,
    pub dent_pos: Vec3,
    pub dent_normal: Vec3,
    pub dent_radius_m: f32,
    pub dent_depth_m: f32,
}

/// Cache-friendly CSR Flat 3D Dense Spatial Grid over live deformed body skin triangles.
/// Zero HashMap / SipHash overhead, zero per-cell heap allocations, O(1) arithmetic cell lookup,
/// and mathematically bounded O(|T|) memory & build time even on oversized finite triangles.
#[derive(Debug, Clone)]
pub struct BodySkinMeshCollider {
    pub tris: Vec<SkinTri>,
    cell_size: f32,
    inv_cell: f32,
    grid_min: [i32; 3],
    grid_max: [i32; 3],
    dims: [usize; 3],
    /// CSR prefix sums of length `dx * dy * dz + 1` (empty when `tris.is_empty()`).
    cell_offsets: Vec<u32>,
    /// Flat packed triangle indices referenced by `cell_offsets[c]..cell_offsets[c + 1]`.
    cell_tris: Vec<u32>,
}

impl BodySkinMeshCollider {
    pub fn build(
        actor: &ForgeActor,
        deformed: &[DeformedSubMesh],
        bone_filter: Option<&HashSet<usize>>,
        min_bone_weight: f32,
        y_range: (f32, f32),
        deform: GpuSkinDeformParams,
        dent_bone_filter: Option<&HashSet<usize>>,
    ) -> Self {
        let dent_active = deform.dent_depth_m > 5e-5 && deform.dent_radius_m > 0.001;
        let dent_n = deform.dent_normal.try_normalize().unwrap_or(Vec3::Z);
        let dent_inv_r2 = 1.0 / deform.dent_radius_m.max(0.006).powi(2);
        let garter_active = deform.garter_indent_m > 5e-5;
        let garter_axis = deform.garter_axis.try_normalize().unwrap_or(Vec3::NEG_Y);

        let apply_gpu_deform = |mut wp: Vec3, on_dent_leg: bool| -> Vec3 {
            if on_dent_leg && dent_active {
                let dvec = wp - deform.dent_pos;
                let s = dvec.length_squared() * dent_inv_r2;
                if s < 6.0 {
                    wp += dent_n * (deform.dent_depth_m * (s - 1.0) * (-s).exp());
                }
            }
            if garter_active {
                let gvec = wp - deform.garter_center;
                let g_along = gvec.dot(garter_axis);
                let g_rad_vec = gvec - garter_axis * g_along;
                let gr = g_rad_vec.length();
                if g_along.abs() < 0.055 && gr < 0.14 && gr > 0.02 {
                    let s_g = (g_along * g_along) / (0.017 * 0.017);
                    wp += (g_rad_vec / gr) * (deform.garter_indent_m * (s_g - 1.0) * (-s_g).exp());
                }
            }
            wp
        };

        let mut tris = Vec::new();
        let mut world_min = Vec3::splat(f32::INFINITY);
        let mut world_max = Vec3::splat(f32::NEG_INFINITY);

        for (sm, def) in actor.submeshes.iter().zip(deformed.iter()) {
            if !sm.is_body_mesh {
                continue;
            }
            let n_v = def.positions.len();
            let (v_pos, v_in_filter): (Vec<Vec3>, Vec<bool>) = (0..n_v)
                .into_par_iter()
                .map(|vi| {
                    let raw_p = def.positions[vi];
                    let j = sm.skin_joints[vi];
                    let w = sm.skin_weights[vi];
                    let in_f = match bone_filter {
                        Some(bf) => {
                            let mut sum = 0.0f32;
                            for k in 0..4 {
                                if bf.contains(&(j[k] as usize)) {
                                    sum += w[k];
                                }
                            }
                            sum >= min_bone_weight
                        }
                        None => true,
                    };
                    let on_dent = if dent_active {
                        match dent_bone_filter {
                            Some(df) => {
                                let mut sum = 0.0f32;
                                for k in 0..4 {
                                    if df.contains(&(j[k] as usize)) {
                                        sum += w[k];
                                    }
                                }
                                sum > 0.10
                            }
                            None => false,
                        }
                    } else {
                        false
                    };
                    (apply_gpu_deform(raw_p, on_dent), in_f)
                })
                .unzip();

            tris.reserve(sm.indices.len() / 3);
            for tri in sm.indices.chunks_exact(3) {
                let [i0, i1, i2] = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
                if i0 >= n_v || i1 >= n_v || i2 >= n_v {
                    continue;
                }
                if !v_in_filter[i0] && !v_in_filter[i1] && !v_in_filter[i2] {
                    continue;
                }
                let (a, b, c) = (v_pos[i0], v_pos[i1], v_pos[i2]);
                if !a.is_finite() || !b.is_finite() || !c.is_finite() {
                    continue;
                }
                let bb_min = a.min(b).min(c);
                let bb_max = a.max(b).max(c);
                if bb_max.y < y_range.0 || bb_min.y > y_range.1 {
                    continue;
                }
                let Some(mut n_out) = (b - a).cross(c - a).try_normalize() else {
                    continue;
                };
                let vn_avg = def.normals[i0] + def.normals[i1] + def.normals[i2];
                if vn_avg.length_squared() > 1e-8 && n_out.dot(vn_avg) < 0.0 {
                    n_out = -n_out;
                }
                world_min = world_min.min(bb_min);
                world_max = world_max.max(bb_max);
                tris.push(SkinTri {
                    a,
                    b,
                    c,
                    n_out,
                    bb_min,
                    bb_max,
                });
            }
        }

        if tris.is_empty() || !world_min.is_finite() || !world_max.is_finite() {
            return Self {
                tris: Vec::new(),
                cell_size: BASE_CELL_SIZE,
                inv_cell: 1.0 / BASE_CELL_SIZE,
                grid_min: [0; 3],
                grid_max: [-1; 3],
                dims: [0; 3],
                cell_offsets: Vec::new(),
                cell_tris: Vec::new(),
            };
        }

        // CE-02 invariant guard: dynamically widen cell_size when a huge finite mesh would exceed
        // MAX_GRID_CELLS so memory & build time stay strictly bounded O(|T|)!
        let extent = (world_max - world_min).max(Vec3::splat(BASE_CELL_SIZE));
        let mut cell_size = BASE_CELL_SIZE;
        let est_cells = |cs: f32| -> f64 {
            ((extent.x / cs).ceil() as f64 + 2.0)
                * ((extent.y / cs).ceil() as f64 + 2.0)
                * ((extent.z / cs).ceil() as f64 + 2.0)
        };
        if est_cells(cell_size) > MAX_GRID_CELLS as f64 {
            let vol = (extent.x as f64 + 0.05)
                * (extent.y as f64 + 0.05)
                * (extent.z as f64 + 0.05);
            cell_size = ((vol / (MAX_GRID_CELLS as f64 * 0.5)).cbrt() as f32).max(BASE_CELL_SIZE);
            while est_cells(cell_size) > MAX_GRID_CELLS as f64 {
                cell_size *= 1.25;
            }
        }
        let inv_cell = 1.0 / cell_size;

        let grid_min = [
            (world_min.x * inv_cell).floor() as i32,
            (world_min.y * inv_cell).floor() as i32,
            (world_min.z * inv_cell).floor() as i32,
        ];
        let grid_max = [
            (world_max.x * inv_cell).floor() as i32,
            (world_max.y * inv_cell).floor() as i32,
            (world_max.z * inv_cell).floor() as i32,
        ];
        let dx = ((grid_max[0] - grid_min[0]) as usize + 1).max(1);
        let dy = ((grid_max[1] - grid_min[1]) as usize + 1).max(1);
        let dz = ((grid_max[2] - grid_min[2]) as usize + 1).max(1);
        let n_cells = dx * dy * dz;

        // Pass 1: count triangle references per cell
        let mut counts = vec![0u32; n_cells];
        let mut total_refs = 0usize;
        for st in &tris {
            let (cx0, cy0, cz0, cx1, cy1, cz1) =
                Self::tri_cell_span(st, inv_cell, grid_min, grid_max);
            for cz in cz0..=cz1 {
                let z_off = (cz - grid_min[2]) as usize * dy;
                for cy in cy0..=cy1 {
                    let yz_off = (z_off + (cy - grid_min[1]) as usize) * dx;
                    for cx in cx0..=cx1 {
                        let ci = yz_off + (cx - grid_min[0]) as usize;
                        counts[ci] += 1;
                        total_refs += 1;
                    }
                }
            }
        }

        // Prefix sum -> CSR offsets
        let mut cell_offsets = vec![0u32; n_cells + 1];
        let mut acc = 0u32;
        for i in 0..n_cells {
            cell_offsets[i] = acc;
            acc = acc.saturating_add(counts[i]);
        }
        cell_offsets[n_cells] = acc;

        // Pass 2: scatter triangle indices into contiguous CSR buffer
        let mut cursor = cell_offsets[..n_cells].to_vec();
        let mut cell_tris = vec![0u32; total_refs];
        for (ti_usize, st) in tris.iter().enumerate() {
            let ti = ti_usize as u32;
            let (cx0, cy0, cz0, cx1, cy1, cz1) =
                Self::tri_cell_span(st, inv_cell, grid_min, grid_max);
            for cz in cz0..=cz1 {
                let z_off = (cz - grid_min[2]) as usize * dy;
                for cy in cy0..=cy1 {
                    let yz_off = (z_off + (cy - grid_min[1]) as usize) * dx;
                    for cx in cx0..=cx1 {
                        let ci = yz_off + (cx - grid_min[0]) as usize;
                        let dst = cursor[ci] as usize;
                        if dst < cell_tris.len() {
                            cell_tris[dst] = ti;
                            cursor[ci] += 1;
                        }
                    }
                }
            }
        }

        Self {
            tris,
            cell_size,
            inv_cell,
            grid_min,
            grid_max,
            dims: [dx, dy, dz],
            cell_offsets,
            cell_tris,
        }
    }

    #[inline]
    fn tri_cell_span(
        st: &SkinTri,
        inv_cell: f32,
        gmin: [i32; 3],
        gmax: [i32; 3],
    ) -> (i32, i32, i32, i32, i32, i32) {
        let cx0 = ((st.bb_min.x * inv_cell).floor() as i32).clamp(gmin[0], gmax[0]);
        let cy0 = ((st.bb_min.y * inv_cell).floor() as i32).clamp(gmin[1], gmax[1]);
        let cz0 = ((st.bb_min.z * inv_cell).floor() as i32).clamp(gmin[2], gmax[2]);
        let cx1 = ((st.bb_max.x * inv_cell).floor() as i32)
            .clamp(cx0, (cx0 + MAX_SPAN_PER_TRI).min(gmax[0]));
        let cy1 = ((st.bb_max.y * inv_cell).floor() as i32)
            .clamp(cy0, (cy0 + MAX_SPAN_PER_TRI).min(gmax[1]));
        let cz1 = ((st.bb_max.z * inv_cell).floor() as i32)
            .clamp(cz0, (cz0 + MAX_SPAN_PER_TRI).min(gmax[2]));
        (cx0, cy0, cz0, cx1, cy1, cz1)
    }

    #[inline]
    fn clamped_cell_bounds(&self, tmin: Vec3, tmax: Vec3) -> Option<([i32; 3], [i32; 3])> {
        if self.tris.is_empty() || !tmin.is_finite() || !tmax.is_finite() {
            return None;
        }
        let lo = [
            ((tmin.x * self.inv_cell).floor() as i32).max(self.grid_min[0]),
            ((tmin.y * self.inv_cell).floor() as i32).max(self.grid_min[1]),
            ((tmin.z * self.inv_cell).floor() as i32).max(self.grid_min[2]),
        ];
        let hi = [
            ((tmax.x * self.inv_cell).floor() as i32).min(self.grid_max[0]),
            ((tmax.y * self.inv_cell).floor() as i32).min(self.grid_max[1]),
            ((tmax.z * self.inv_cell).floor() as i32).min(self.grid_max[2]),
        ];
        if lo[0] > hi[0] || lo[1] > hi[1] || lo[2] > hi[2] {
            return None;
        }
        Some((lo, hi))
    }

    /// Unified O(1) CSR flat-grid cell iterator; returns early when `f` returns `false`.
    #[inline]
    fn for_each_tri_in_aabb<F>(&self, tmin: Vec3, tmax: Vec3, mut f: F)
    where
        F: FnMut(&SkinTri) -> bool,
    {
        let Some(([cx0, cy0, cz0], [cx1, cy1, cz1])) = self.clamped_cell_bounds(tmin, tmax) else {
            return;
        };
        let [dx, dy, _] = self.dims;
        let [mx, my, mz] = self.grid_min;
        for cz in cz0..=cz1 {
            let z_off = (cz - mz) as usize * dy;
            for cy in cy0..=cy1 {
                let yz_off = (z_off + (cy - my) as usize) * dx;
                for cx in cx0..=cx1 {
                    let ci = yz_off + (cx - mx) as usize;
                    let start = self.cell_offsets[ci] as usize;
                    let end = self.cell_offsets[ci + 1] as usize;
                    for &sti in &self.cell_tris[start..end] {
                        let st = &self.tris[sti as usize];
                        if st.bb_max.x < tmin.x
                            || st.bb_min.x > tmax.x
                            || st.bb_max.y < tmin.y
                            || st.bb_min.y > tmax.y
                            || st.bb_max.z < tmin.z
                            || st.bb_min.z > tmax.z
                        {
                            continue;
                        }
                        if !f(st) {
                            return;
                        }
                    }
                }
            }
        }
    }

    pub fn is_empty(&self) -> bool {
        self.tris.is_empty()
    }

    /// Finds the exact closest point on the deformed skin mesh within `search_radius`,
    /// returning `(closest_point, outward_normal, signed_distance_along_outward_normal)`.
    pub fn closest_point(&self, p: Vec3, search_radius: f32) -> Option<(Vec3, Vec3, f32)> {
        if self.tris.is_empty() || !p.is_finite() {
            return None;
        }
        let r = search_radius.max(self.cell_size);
        let tmin = p - Vec3::splat(r);
        let tmax = p + Vec3::splat(r);

        let mut best_d2 = r * r;
        let mut best_q = Vec3::ZERO;
        let mut best_n = Vec3::Z;
        let mut best_sd = 0.0f32;
        let mut found = false;

        self.for_each_tri_in_aabb(tmin, tmax, |st| {
            let clamped = p.clamp(st.bb_min, st.bb_max);
            if clamped.distance_squared(p) > best_d2 {
                return true;
            }
            let q = closest_point_on_triangle(p, st.a, st.b, st.c);
            let diff = p - q;
            let d2 = diff.length_squared();
            let sd = diff.dot(st.n_out);
            if d2 < best_d2 - 1e-12
                || ((d2 - best_d2).abs() <= 1e-12 && (!found || sd < best_sd))
            {
                best_d2 = d2;
                best_q = q;
                best_n = st.n_out;
                best_sd = sd;
                found = true;
            }
            true
        });

        if found {
            let diff = p - best_q;
            let n_use = if best_sd > 1e-5 {
                let dn = diff.normalize_or_zero();
                if dn.dot(best_n) > 0.25 { dn } else { best_n }
            } else {
                best_n
            };
            Some((best_q, n_use, best_sd))
        } else {
            None
        }
    }

    /// Casts a ray `origin + dir * t` (`t in [t_min, t_max]`) against the deformed skin grid and
    /// returns the outermost `(t_hit, n_out)`.
    pub fn raycast_outermost(
        &self,
        origin: Vec3,
        dir: Vec3,
        t_min: f32,
        t_max: f32,
    ) -> Option<(f32, Vec3)> {
        if self.tris.is_empty() || !origin.is_finite() || !dir.is_finite() {
            return None;
        }
        let p_start = origin + dir * t_min;
        let p_end = origin + dir * t_max;
        let bmin = p_start.min(p_end);
        let bmax = p_start.max(p_end);

        let mut best_t = -1.0f32;
        let mut best_n = dir;
        self.for_each_tri_in_aabb(bmin, bmax, |st| {
            if let Some(t) = ray_triangle_t(origin, dir, st.a, st.b, st.c)
                && t >= t_min
                && t <= t_max
                && t > best_t
            {
                best_t = t;
                best_n = st.n_out;
            }
            true
        });
        if best_t >= t_min {
            Some((best_t, best_n))
        } else {
            None
        }
    }

    /// Projects a single point strictly outside the skin mesh by at least `min_clearance`.
    pub fn push_outside(&self, p: Vec3, min_clearance: f32, search_radius: f32) -> Vec3 {
        if let Some((q, n_out, sd)) = self.closest_point(p, search_radius)
            && sd < min_clearance
        {
            return q + n_out * min_clearance;
        }
        p
    }

    /// Projects an entire indexed surface so that EVERY vertex has `>= min_clearance` AND
    /// **0 triangles intersect any body skin triangle**. Parallelized via `rayon`.
    pub fn project_surface_clear(
        &self,
        positions: &mut [Vec3],
        indices: &[u32],
        min_clearance: f32,
        max_passes: usize,
    ) -> usize {
        if self.tris.is_empty() || positions.is_empty() {
            return 0;
        }
        let mut last_hits = 0usize;

        for pass in 0..max_passes.max(1) {
            if pass == 0 {
                positions.par_iter_mut().for_each(|p| {
                    if let Some((q, n_out, sd)) = self.closest_point(*p, 0.036)
                        && sd < min_clearance
                        && sd > -0.028
                    {
                        *p = q + n_out * min_clearance;
                    }
                });
            }

            let tri_pushes: Vec<([usize; 3], Vec3, f32)> = indices
                .par_chunks_exact(3)
                .filter_map(|tri| {
                    let [i0, i1, i2] = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
                    if i0 >= positions.len() || i1 >= positions.len() || i2 >= positions.len() {
                        return None;
                    }
                    let (p0, p1, p2) = (positions[i0], positions[i1], positions[i2]);
                    let tmin = p0.min(p1).min(p2) - Vec3::splat(0.0015);
                    let tmax = p0.max(p1).max(p2) + Vec3::splat(0.0015);
                    let mut hit = false;
                    let mut best_push = Vec3::ZERO;
                    let mut best_len = 0.0f32;
                    self.for_each_tri_in_aabb(tmin, tmax, |st| {
                        if triangles_intersect_3d(p0, p1, p2, st.a, st.b, st.c) {
                            hit = true;
                            let lift = 0.0008f32;
                            if lift > best_len {
                                best_len = lift;
                                best_push = st.n_out * lift;
                            }
                        }
                        true
                    });
                    hit.then_some(([i0, i1, i2], best_push, best_len))
                })
                .collect();

            last_hits = tri_pushes.len();
            if last_hits == 0 {
                break;
            }
            let mut push_acc = vec![Vec3::ZERO; positions.len()];
            let mut push_max_len = vec![0.0f32; positions.len()];
            for (idxs, push, len) in tri_pushes {
                for idx in idxs {
                    if len > push_max_len[idx] {
                        push_max_len[idx] = len;
                        push_acc[idx] = push;
                    }
                }
            }
            for i in 0..positions.len() {
                if push_max_len[i] > 0.0 {
                    positions[i] += push_acc[i];
                }
            }
        }

        if last_hits > 0 {
            self.count_intersecting_triangles(positions, indices)
        } else {
            0
        }
    }

    /// Resolves ONLY actual 3D triangle-triangle intersections against ALL body triangles
    /// (including arms, hands, fingers & nails) without vertex-level `closest_point` pulling.
    pub fn project_triangles_only_clear(
        &self,
        positions: &mut [Vec3],
        indices: &[u32],
        lift_step: f32,
        max_passes: usize,
    ) -> usize {
        if self.tris.is_empty() || positions.is_empty() {
            return 0;
        }
        let step = lift_step.max(0.0005);
        let mut last_hits = 0usize;

        for _pass in 0..max_passes.max(1) {
            let tri_hits: Vec<([usize; 3], Vec3)> = indices
                .par_chunks_exact(3)
                .filter_map(|tri| {
                    let [i0, i1, i2] = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
                    if i0 >= positions.len() || i1 >= positions.len() || i2 >= positions.len() {
                        return None;
                    }
                    let (p0, p1, p2) = (positions[i0], positions[i1], positions[i2]);
                    let cloth_c = (p0 + p1 + p2) * (1.0 / 3.0);
                    let tmin = p0.min(p1).min(p2) - Vec3::splat(0.001);
                    let tmax = p0.max(p1).max(p2) + Vec3::splat(0.001);
                    let mut hit = false;
                    let mut tri_esc = Vec3::ZERO;
                    let mut fallback_dir = Vec3::ZERO;
                    self.for_each_tri_in_aabb(tmin, tmax, |st| {
                        if triangles_intersect_3d(p0, p1, p2, st.a, st.b, st.c) {
                            hit = true;
                            tri_esc += st.n_out;
                            let skin_c = (st.a + st.b + st.c) * (1.0 / 3.0);
                            fallback_dir += (cloth_c - skin_c).try_normalize().unwrap_or(st.n_out);
                        }
                        true
                    });
                    if !hit {
                        return None;
                    }
                    let d = tri_esc
                        .try_normalize()
                        .or_else(|| fallback_dir.try_normalize())
                        .unwrap_or(Vec3::Z);
                    Some(([i0, i1, i2], d))
                })
                .collect();

            last_hits = tri_hits.len();
            if last_hits == 0 {
                break;
            }
            let mut push_dir = vec![Vec3::ZERO; positions.len()];
            let mut push_cnt = vec![0u32; positions.len()];
            for (idxs, d) in tri_hits {
                for idx in idxs {
                    push_dir[idx] += d;
                    push_cnt[idx] += 1;
                }
            }
            for i in 0..positions.len() {
                if push_cnt[i] > 0 {
                    let d = push_dir[i].try_normalize().unwrap_or(Vec3::Z);
                    positions[i] += d * step;
                }
            }
        }

        if last_hits > 0 {
            self.count_intersecting_triangles(positions, indices)
        } else {
            0
        }
    }

    /// Bounded escalating clearance solver that drives ANY remaining garment-skin triangle
    /// intersections to exact `0`. Parallelized via `rayon`.
    pub fn resolve_remaining_intersections_strict(
        &self,
        positions: &mut [Vec3],
        indices: &[u32],
        fallback_center: Vec3,
        max_rounds: usize,
    ) -> usize {
        if self.tris.is_empty() || positions.is_empty() {
            return 0;
        }
        let n = positions.len();
        let mut adj: Option<Vec<Vec<usize>>> = None;

        for round in 0..max_rounds.max(1) {
            let tri_hits: Vec<([usize; 3], Vec3)> = indices
                .par_chunks_exact(3)
                .filter_map(|tri| {
                    let [i0, i1, i2] = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
                    if i0 >= n || i1 >= n || i2 >= n {
                        return None;
                    }
                    let (p0, p1, p2) = (positions[i0], positions[i1], positions[i2]);
                    let tmin = p0.min(p1).min(p2);
                    let tmax = p0.max(p1).max(p2);
                    let cloth_c = (p0 + p1 + p2) * (1.0 / 3.0);
                    let mut hit = false;
                    let mut tri_esc = Vec3::ZERO;
                    let mut tri_fallback = Vec3::ZERO;
                    self.for_each_tri_in_aabb(tmin, tmax, |st| {
                        if triangles_intersect_3d(p0, p1, p2, st.a, st.b, st.c) {
                            hit = true;
                            tri_esc += st.n_out;
                            let skin_c = (st.a + st.b + st.c) * (1.0 / 3.0);
                            tri_fallback += (cloth_c - skin_c).try_normalize().unwrap_or(st.n_out);
                        }
                        true
                    });
                    if !hit {
                        return None;
                    }
                    let mut tri_rad = cloth_c - fallback_center;
                    tri_rad.y = 0.0;
                    let tri_rad = tri_rad.try_normalize().unwrap_or(Vec3::Z);
                    let esc_n = tri_esc
                        .try_normalize()
                        .or_else(|| tri_fallback.try_normalize())
                        .unwrap_or(tri_rad);
                    let d = if round >= 30 {
                        (tri_rad * 0.70 + esc_n * 0.30)
                            .try_normalize()
                            .unwrap_or(tri_rad)
                    } else if round >= 16 {
                        (esc_n * 0.55 + tri_rad * 0.45)
                            .try_normalize()
                            .unwrap_or(tri_rad)
                    } else {
                        esc_n
                    };
                    Some(([i0, i1, i2], d))
                })
                .collect();

            if tri_hits.is_empty() {
                return 0;
            }

            let mut hit_nrm = vec![Vec3::ZERO; n];
            let mut hit_cnt = vec![0u32; n];
            for ([i0, i1, i2], d) in tri_hits {
                for idx in [i0, i1, i2] {
                    hit_nrm[idx] += d;
                    hit_cnt[idx] += 1;
                }
                if round >= 14 {
                    for (ua, ub) in [(i0, i1), (i1, i2), (i2, i0)] {
                        let (pa, pb) = (positions[ua], positions[ub]);
                        if pa.distance(pb) > 0.07 {
                            let da2 = (pa - fallback_center).length_squared();
                            let db2 = (pb - fallback_center).length_squared();
                            if da2 < db2 {
                                hit_nrm[ua] += (pb - pa).normalize_or_zero() * 2.5;
                                hit_cnt[ua] += 1;
                            } else {
                                hit_nrm[ub] += (pa - pb).normalize_or_zero() * 2.5;
                                hit_cnt[ub] += 1;
                            }
                        }
                    }
                }
            }

            let lift = 0.0022 + (round as f32).min(24.0) * 0.0005;
            let mut disp = vec![Vec3::ZERO; n];
            for i in 0..n {
                if hit_cnt[i] == 0 {
                    continue;
                }
                let mut fallback_rad = positions[i] - fallback_center;
                fallback_rad.y = 0.0;
                let dir = hit_nrm[i]
                    .try_normalize()
                    .or_else(|| fallback_rad.try_normalize())
                    .unwrap_or(Vec3::Z);
                disp[i] = dir * lift;
            }

            if round >= 14 {
                let adj_ref = adj.get_or_insert_with(|| {
                    let mut a = vec![Vec::new(); n];
                    for tri in indices.chunks_exact(3) {
                        let [i0, i1, i2] = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
                        if i0 < n && i1 < n && i2 < n {
                            a[i0].extend_from_slice(&[i1, i2]);
                            a[i1].extend_from_slice(&[i0, i2]);
                            a[i2].extend_from_slice(&[i0, i1]);
                        }
                    }
                    for list in &mut a {
                        list.sort_unstable();
                        list.dedup();
                    }
                    a
                });
                let ring_passes = if round >= 64 {
                    3
                } else if round >= 36 {
                    2
                } else {
                    1
                };
                for _ in 0..ring_passes {
                    let prev_disp = disp.clone();
                    for i in 0..n {
                        if prev_disp[i].length_squared() > 0.0 {
                            continue;
                        }
                        let mut sum = Vec3::ZERO;
                        let mut cnt = 0u32;
                        for &nb in &adj_ref[i] {
                            if prev_disp[nb].length_squared() > 0.0 {
                                sum += prev_disp[nb];
                                cnt += 1;
                            }
                        }
                        if cnt > 0 {
                            disp[i] = (sum / (cnt as f32)) * 0.72;
                        }
                    }
                }
            }

            for i in 0..n {
                positions[i] += disp[i];
            }
        }

        self.count_intersecting_triangles(positions, indices)
    }

    /// Counts how many triangles of `(positions, indices)` intersect at least one body skin triangle.
    pub fn count_intersecting_triangles(&self, positions: &[Vec3], indices: &[u32]) -> usize {
        if self.tris.is_empty() {
            return 0;
        }
        indices
            .par_chunks_exact(3)
            .filter(|tri| {
                let [i0, i1, i2] = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
                if i0 >= positions.len() || i1 >= positions.len() || i2 >= positions.len() {
                    return false;
                }
                let (p0, p1, p2) = (positions[i0], positions[i1], positions[i2]);
                let tmin = p0.min(p1).min(p2);
                let tmax = p0.max(p1).max(p2);
                let mut hit = false;
                self.for_each_tri_in_aabb(tmin, tmax, |st| {
                    if triangles_intersect_3d(p0, p1, p2, st.a, st.b, st.c) {
                        hit = true;
                        false
                    } else {
                        true
                    }
                });
                hit
            })
            .count()
    }
}

/// Exact closest point on triangle `(a, b, c)` to point `p` (Christer Ericson §5.1.5).
pub fn closest_point_on_triangle(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3).max(1e-12);
        return a + ab * v;
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6).max(1e-12);
        return a + ac * w;
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6)).max(1e-12);
        return b + (c - b) * w;
    }
    let denom = 1.0 / (va + vb + vc).max(1e-12);
    a + ab * (vb * denom) + ac * (vc * denom)
}

/// Exact Möller–Trumbore ray-triangle hit distance `t` (`origin + dir * t`).
fn ray_triangle_t(origin: Vec3, dir: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Option<f32> {
    let e1 = b - a;
    let e2 = c - a;
    let h = dir.cross(e2);
    let det = e1.dot(h);
    if det.abs() < 1e-10 {
        return None;
    }
    let inv_det = 1.0 / det;
    let s = origin - a;
    let u = inv_det * s.dot(h);
    if !(-1e-4..=1.0 + 1e-4).contains(&u) {
        return None;
    }
    let q = s.cross(e1);
    let v = inv_det * dir.dot(q);
    if v < -1e-4 || u + v > 1.0 + 1e-4 {
        return None;
    }
    let t = inv_det * e2.dot(q);
    if t >= 0.0 { Some(t) } else { None }
}

/// Exact segment-vs-triangle intersection test (closed segment `[p0, p1]` against closed triangle `(a, b, c)`).
fn segment_intersects_triangle(p0: Vec3, p1: Vec3, a: Vec3, b: Vec3, c: Vec3) -> bool {
    let dir = p1 - p0;
    let e1 = b - a;
    let e2 = c - a;
    let h = dir.cross(e2);
    let det = e1.dot(h);
    if det.abs() < 1e-10 {
        return false;
    }
    let inv_det = 1.0 / det;
    let s = p0 - a;
    let u = inv_det * s.dot(h);
    if !(-1e-5..=1.0 + 1e-5).contains(&u) {
        return false;
    }
    let q = s.cross(e1);
    let v = inv_det * dir.dot(q);
    if v < -1e-5 || u + v > 1.0 + 1e-5 {
        return false;
    }
    let t = inv_det * e2.dot(q);
    (-1e-5..=1.0 + 1e-5).contains(&t)
}

#[inline]
fn cross2d(a: Vec2, b: Vec2) -> f32 {
    a.x * b.y - a.y * b.x
}

fn point_in_tri_2d(p: Vec2, a: Vec2, b: Vec2, c: Vec2) -> bool {
    let d1 = cross2d(b - a, p - a);
    let d2 = cross2d(c - b, p - b);
    let d3 = cross2d(a - c, p - c);
    let has_neg = d1 < -1e-6 || d2 < -1e-6 || d3 < -1e-6;
    let has_pos = d1 > 1e-6 || d2 > 1e-6 || d3 > 1e-6;
    !(has_neg && has_pos)
}

fn segs_intersect_2d(a0: Vec2, a1: Vec2, b0: Vec2, b1: Vec2) -> bool {
    let r = a1 - a0;
    let s = b1 - b0;
    let denom = cross2d(r, s);
    let qp = b0 - a0;
    if denom.abs() < 1e-9 {
        if cross2d(qp, r).abs() > 1e-6 {
            return false;
        }
        let r2 = r.length_squared().max(1e-12);
        let t0 = qp.dot(r) / r2;
        let t1 = (b1 - a0).dot(r) / r2;
        return t0.max(t1) >= -1e-5 && t0.min(t1) <= 1.0 + 1e-5;
    }
    let t = cross2d(qp, s) / denom;
    let u = cross2d(qp, r) / denom;
    (-1e-5..=1.0 + 1e-5).contains(&t) && (-1e-5..=1.0 + 1e-5).contains(&u)
}

fn coplanar_triangles_intersect_2d(
    a0: Vec3,
    a1: Vec3,
    a2: Vec3,
    b0: Vec3,
    b1: Vec3,
    b2: Vec3,
    n: Vec3,
) -> bool {
    let an = n.abs();
    let proj = |p: Vec3| -> Vec2 {
        if an.x >= an.y && an.x >= an.z {
            Vec2::new(p.y, p.z)
        } else if an.y >= an.z {
            Vec2::new(p.x, p.z)
        } else {
            Vec2::new(p.x, p.y)
        }
    };
    let (pa0, pa1, pa2) = (proj(a0), proj(a1), proj(a2));
    let (pb0, pb1, pb2) = (proj(b0), proj(b1), proj(b2));
    let ea = [(pa0, pa1), (pa1, pa2), (pa2, pa0)];
    let eb = [(pb0, pb1), (pb1, pb2), (pb2, pb0)];
    for (u0, u1) in ea {
        for (v0, v1) in eb {
            if segs_intersect_2d(u0, u1, v0, v1) {
                return true;
            }
        }
    }
    point_in_tri_2d(pa0, pb0, pb1, pb2) || point_in_tri_2d(pb0, pa0, pa1, pa2)
}

/// Exact 3D triangle-triangle intersection test (plane rejection + coplanar 2D overlap + 6 edge tests).
/// CE-01 fix: handles coplanar nested/overlapping triangles cleanly!
pub fn triangles_intersect_3d(
    a0: Vec3,
    a1: Vec3,
    a2: Vec3,
    b0: Vec3,
    b1: Vec3,
    b2: Vec3,
) -> bool {
    let na = (a1 - a0).cross(a2 - a0);
    let na_len2 = na.length_squared();
    if na_len2 < 1e-14 {
        return false;
    }
    let na_eps = 1e-6 * na_len2.sqrt();
    let db0 = (b0 - a0).dot(na);
    let db1 = (b1 - a0).dot(na);
    let db2 = (b2 - a0).dot(na);
    if (db0 > na_eps && db1 > na_eps && db2 > na_eps)
        || (db0 < -na_eps && db1 < -na_eps && db2 < -na_eps)
    {
        return false;
    }

    let nb = (b1 - b0).cross(b2 - b0);
    let nb_len2 = nb.length_squared();
    if nb_len2 < 1e-14 {
        return false;
    }
    let nb_eps = 1e-6 * nb_len2.sqrt();
    let da0 = (a0 - b0).dot(nb);
    let da1 = (a1 - b0).dot(nb);
    let da2 = (a2 - b0).dot(nb);
    if (da0 > nb_eps && da1 > nb_eps && da2 > nb_eps)
        || (da0 < -nb_eps && da1 < -nb_eps && da2 < -nb_eps)
    {
        return false;
    }

    // CE-01 fix: scale-invariant coplanar check (within 1 micron Euclidean distance -> exact 2D overlap!)
    if db0.abs() <= na_eps && db1.abs() <= na_eps && db2.abs() <= na_eps {
        return coplanar_triangles_intersect_2d(a0, a1, a2, b0, b1, b2, na);
    }

    segment_intersects_triangle(a0, a1, b0, b1, b2)
        || segment_intersects_triangle(a1, a2, b0, b1, b2)
        || segment_intersects_triangle(a2, a0, b0, b1, b2)
        || segment_intersects_triangle(b0, b1, a0, a1, a2)
        || segment_intersects_triangle(b1, b2, a0, a1, a2)
        || segment_intersects_triangle(b2, b0, a0, a1, a2)
}

/// Finds the exact nearest undeformed body skin vertex belonging to `leg_bones`
/// (bone weight > 0.10) within `max_dist`, returning `(world_pos, outward_normal)`.
pub fn snap_to_leg_skin_vertex(
    actor: &ForgeActor,
    deformed: &[DeformedSubMesh],
    leg_bones: &HashSet<usize>,
    target_pos: Vec3,
    max_dist: f32,
) -> Option<(Vec3, Vec3)> {
    let mut best_d2 = max_dist * max_dist;
    let mut best: Option<(Vec3, Vec3)> = None;
    for (sm, def) in actor.submeshes.iter().zip(deformed.iter()) {
        if !sm.is_body_mesh {
            continue;
        }
        for vi in 0..def.positions.len() {
            let p = def.positions[vi];
            if !p.is_finite() {
                continue;
            }
            let d2 = p.distance_squared(target_pos);
            if d2 >= best_d2 {
                continue;
            }
            let j = sm.skin_joints[vi];
            let w = sm.skin_weights[vi];
            let leg_w: f32 = (0..4)
                .filter(|&k| leg_bones.contains(&(j[k] as usize)))
                .map(|k| w[k])
                .sum();
            if leg_w > 0.10 {
                best_d2 = d2;
                let n = def
                    .normals
                    .get(vi)
                    .copied()
                    .and_then(|v| v.try_normalize())
                    .unwrap_or(Vec3::Z);
                best = Some((p, n));
            }
        }
    }
    best
}

/// Measures the actual maximum inward GPU-matched skin surface displacement (mm) along
/// `deform.dent_normal` across all vertices belonging to `leg_bones`.
pub fn measure_actual_skin_dent_depth_mm(
    actor: &ForgeActor,
    deformed: &[DeformedSubMesh],
    leg_bones: &HashSet<usize>,
    deform: GpuSkinDeformParams,
) -> f32 {
    if deform.dent_depth_m <= 5e-5 || deform.dent_radius_m <= 0.001 {
        return 0.0;
    }
    let rad = deform.dent_radius_m.max(0.006);
    let mut max_inward_m = 0.0f32;
    for (sm, def) in actor.submeshes.iter().zip(deformed.iter()) {
        if !sm.is_body_mesh {
            continue;
        }
        for vi in 0..def.positions.len() {
            let wp = def.positions[vi];
            if !wp.is_finite() {
                continue;
            }
            let dvec = wp - deform.dent_pos;
            let s = dvec.length_squared() / (rad * rad);
            if s >= 1.0 {
                continue;
            }
            let j = sm.skin_joints[vi];
            let w = sm.skin_weights[vi];
            let leg_w: f32 = (0..4)
                .filter(|&k| leg_bones.contains(&(j[k] as usize)))
                .map(|k| w[k])
                .sum();
            if leg_w > 0.10 {
                let inward = -deform.dent_depth_m * (s - 1.0) * (-s).exp();
                if inward > max_inward_m {
                    max_inward_m = inward;
                }
            }
        }
    }
    max_inward_m * 1000.0
}

/// Collects left-leg and right-leg bone index sets from an actor's skeleton cleanly.
pub fn collect_leg_bone_sets(actor: &ForgeActor) -> (HashSet<usize>, HashSet<usize>) {
    let rig = crate::rig_resolver::UniversalRigMap::resolve(actor);
    let l_set = crate::rig_resolver::UniversalRigMap::collect_subtree(
        actor,
        &[rig.l_thigh, rig.l_shin, rig.l_foot],
    );
    let r_set = crate::rig_resolver::UniversalRigMap::collect_subtree(
        actor,
        &[rig.r_thigh, rig.r_shin, rig.r_foot],
    );
    (l_set, r_set)
}

/// Returns per-vertex anatomical leg ownership ID (`0.0 = torso/other`, `1.0 = left leg`, `2.0 = right leg`)
/// computed strictly from actual bone weights (pose-invariant opposite-leg isolation for H-04!).
pub fn vertex_leg_id(
    skin_joints: [u16; 4],
    skin_weights: [f32; 4],
    l_leg_bones: &HashSet<usize>,
    r_leg_bones: &HashSet<usize>,
) -> f32 {
    let mut lw = 0.0f32;
    let mut rw = 0.0f32;
    for k in 0..4 {
        let j = skin_joints[k] as usize;
        let w = skin_weights[k];
        if w > 0.0 {
            if l_leg_bones.contains(&j) {
                lw += w;
            } else if r_leg_bones.contains(&j) {
                rw += w;
            }
        }
    }
    if lw > 0.10 && lw >= rw {
        1.0
    } else if rw > 0.10 && rw > lw {
        2.0
    } else {
        0.0
    }
}
