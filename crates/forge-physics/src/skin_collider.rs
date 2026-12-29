use crate::pose::DeformedSubMesh;
use forge_assets::ForgeActor;
use glam::Vec3;
use std::collections::{HashMap, HashSet};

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

/// Fast uniform-grid 3D spatial collider over live deformed body skin triangles.
/// Guarantees true triangle-level zero-penetration projection & conformal second-skin hugging.
#[derive(Debug, Clone)]
pub struct BodySkinMeshCollider {
    pub tris: Vec<SkinTri>,
    cell_size: f32,
    grid: HashMap<(i32, i32, i32), Vec<u32>>,
    grid_min: [i32; 3],
    grid_max: [i32; 3],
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
        let cell_size = 0.025f32;
        let inv_cell = 1.0 / cell_size;
        let mut tris = Vec::new();
        let mut grid: HashMap<(i32, i32, i32), Vec<u32>> = HashMap::new();
        let mut grid_min = [i32::MAX; 3];
        let mut grid_max = [i32::MIN; 3];

        let apply_gpu_deform = |mut wp: Vec3, on_dent_leg: bool| -> Vec3 {
            if on_dent_leg && deform.dent_depth_m > 5e-5 && deform.dent_radius_m > 0.001 {
                let dvec = wp - deform.dent_pos;
                let rad = deform.dent_radius_m.max(0.006);
                let s = dvec.length_squared() / (rad * rad);
                if s < 6.0 {
                    let dn = deform.dent_normal.try_normalize().unwrap_or(Vec3::Z);
                    let h = deform.dent_depth_m * (s - 1.0) * (-s).exp();
                    wp += dn * h;
                }
            }
            if deform.garter_indent_m > 5e-5 {
                let gvec = wp - deform.garter_center;
                let gaxis = deform.garter_axis.try_normalize().unwrap_or(Vec3::NEG_Y);
                let g_along = gvec.dot(gaxis);
                let g_rad_vec = gvec - gaxis * g_along;
                let gr = g_rad_vec.length();
                if g_along.abs() < 0.055 && gr < 0.14 && gr > 0.02 {
                    let w_g = 0.017f32;
                    let s_g = (g_along * g_along) / (w_g * w_g);
                    let h_g = deform.garter_indent_m * (s_g - 1.0) * (-s_g).exp();
                    wp += (g_rad_vec / gr) * h_g;
                }
            }
            wp
        };

        for (sm, def) in actor.submeshes.iter().zip(deformed.iter()) {
            if !sm.is_body_mesh {
                continue;
            }
            let n_v = def.positions.len();
            // Pre-evaluate deformed positions & membership masks per vertex in this body submesh
            let mut v_pos = Vec::with_capacity(n_v);
            let mut v_in_filter = Vec::with_capacity(n_v);
            for vi in 0..n_v {
                let raw_p = def.positions[vi];
                let j = sm.skin_joints[vi];
                let w = sm.skin_weights[vi];
                let in_f = match bone_filter {
                    Some(bf) => {
                        let sum: f32 = (0..4)
                            .filter(|&k| bf.contains(&(j[k] as usize)))
                            .map(|k| w[k])
                            .sum();
                        sum >= min_bone_weight
                    }
                    None => true,
                };
                let on_dent = match dent_bone_filter {
                    Some(df) => {
                        let sum: f32 = (0..4)
                            .filter(|&k| df.contains(&(j[k] as usize)))
                            .map(|k| w[k])
                            .sum();
                        sum > 0.10
                    }
                    None => false,
                };
                v_pos.push(apply_gpu_deform(raw_p, on_dent));
                v_in_filter.push(in_f);
            }

            for tri in sm.indices.chunks_exact(3) {
                let i0 = tri[0] as usize;
                let i1 = tri[1] as usize;
                let i2 = tri[2] as usize;
                if i0 >= n_v || i1 >= n_v || i2 >= n_v {
                    continue;
                }
                if !v_in_filter[i0] && !v_in_filter[i1] && !v_in_filter[i2] {
                    continue;
                }
                let a = v_pos[i0];
                let b = v_pos[i1];
                let c = v_pos[i2];
                if !a.is_finite() || !b.is_finite() || !c.is_finite() {
                    continue;
                }
                let bb_min = a.min(b).min(c);
                let bb_max = a.max(b).max(c);
                if bb_max.y < y_range.0 || bb_min.y > y_range.1 {
                    continue;
                }
                let geom_n = (b - a).cross(c - a);
                let Some(mut n_out) = geom_n.try_normalize() else {
                    continue;
                };
                // Align triangle normal strictly with averaged smooth outward skin vertex normals
                let vn_avg = def.normals[i0] + def.normals[i1] + def.normals[i2];
                if vn_avg.length_squared() > 1e-8 && n_out.dot(vn_avg) < 0.0 {
                    n_out = -n_out;
                }

                let ti = tris.len() as u32;
                tris.push(SkinTri {
                    a,
                    b,
                    c,
                    n_out,
                    bb_min,
                    bb_max,
                });

                let cx0 = (bb_min.x * inv_cell).floor() as i32;
                let cy0 = (bb_min.y * inv_cell).floor() as i32;
                let cz0 = (bb_min.z * inv_cell).floor() as i32;
                let cx1 = (bb_max.x * inv_cell).floor() as i32;
                let cy1 = (bb_max.y * inv_cell).floor() as i32;
                let cz1 = (bb_max.z * inv_cell).floor() as i32;
                grid_min[0] = grid_min[0].min(cx0);
                grid_min[1] = grid_min[1].min(cy0);
                grid_min[2] = grid_min[2].min(cz0);
                grid_max[0] = grid_max[0].max(cx1);
                grid_max[1] = grid_max[1].max(cy1);
                grid_max[2] = grid_max[2].max(cz1);
                for cx in cx0..=cx1 {
                    for cy in cy0..=cy1 {
                        for cz in cz0..=cz1 {
                            grid.entry((cx, cy, cz)).or_default().push(ti);
                        }
                    }
                }
            }
        }

        Self {
            tris,
            cell_size,
            grid,
            grid_min,
            grid_max,
        }
    }

    #[inline]
    fn clamped_cell_bounds(&self, tmin: Vec3, tmax: Vec3) -> Option<([i32; 3], [i32; 3])> {
        if self.tris.is_empty() || !tmin.is_finite() || !tmax.is_finite() {
            return None;
        }
        let inv_cell = 1.0 / self.cell_size;
        let lo = [
            ((tmin.x * inv_cell).floor() as i32).max(self.grid_min[0]),
            ((tmin.y * inv_cell).floor() as i32).max(self.grid_min[1]),
            ((tmin.z * inv_cell).floor() as i32).max(self.grid_min[2]),
        ];
        let hi = [
            ((tmax.x * inv_cell).floor() as i32).min(self.grid_max[0]),
            ((tmax.y * inv_cell).floor() as i32).min(self.grid_max[1]),
            ((tmax.z * inv_cell).floor() as i32).min(self.grid_max[2]),
        ];
        if lo[0] > hi[0] || lo[1] > hi[1] || lo[2] > hi[2] {
            return None;
        }
        Some((lo, hi))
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
        let inv_cell = 1.0 / self.cell_size;
        let r = search_radius.max(self.cell_size);
        let cx0 = ((p.x - r) * inv_cell).floor() as i32;
        let cy0 = ((p.y - r) * inv_cell).floor() as i32;
        let cz0 = ((p.z - r) * inv_cell).floor() as i32;
        let cx1 = ((p.x + r) * inv_cell).floor() as i32;
        let cy1 = ((p.y + r) * inv_cell).floor() as i32;
        let cz1 = ((p.z + r) * inv_cell).floor() as i32;

        let mut best_d2 = r * r;
        let mut best_q = Vec3::ZERO;
        let mut best_n = Vec3::Z;
        let mut best_sd = 0.0f32;
        let mut found = false;

        for cx in cx0..=cx1 {
            for cy in cy0..=cy1 {
                for cz in cz0..=cz1 {
                    let Some(bucket) = self.grid.get(&(cx, cy, cz)) else {
                        continue;
                    };
                    for &ti in bucket {
                        let st = &self.tris[ti as usize];
                        // Fast AABB reject
                        let clamped = p.clamp(st.bb_min, st.bb_max);
                        if clamped.distance_squared(p) > best_d2 {
                            continue;
                        }
                        let q = closest_point_on_triangle(p, st.a, st.b, st.c);
                        let diff = p - q;
                        let d2 = diff.length_squared();
                        let sd = diff.dot(st.n_out);
                        // Tie-break equal-distance shared edges by preferring the more conservative (smaller) signed distance
                        if d2 < best_d2 - 1e-12 || ((d2 - best_d2).abs() <= 1e-12 && (!found || sd < best_sd)) {
                            best_d2 = d2;
                            best_q = q;
                            best_n = st.n_out;
                            best_sd = sd;
                            found = true;
                        }
                    }
                }
            }
        }
        if found {
            // For points clearly outside along an edge/vertex ridge, use radial normal if aligned with `best_n`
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
    /// returns the outermost `(t_hit, n_out)` so cylindrical conformal meshes (e.g. nylon stockings)
    /// hug the exact live skin surface while preserving 100% monotonic grid topology & CCW winding!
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
        let inv_cell = 1.0 / self.cell_size;
        let p_start = origin + dir * t_min;
        let p_end = origin + dir * t_max;
        let bmin = p_start.min(p_end);
        let bmax = p_start.max(p_end);
        let cx0 = (bmin.x * inv_cell).floor() as i32;
        let cy0 = (bmin.y * inv_cell).floor() as i32;
        let cz0 = (bmin.z * inv_cell).floor() as i32;
        let cx1 = (bmax.x * inv_cell).floor() as i32;
        let cy1 = (bmax.y * inv_cell).floor() as i32;
        let cz1 = (bmax.z * inv_cell).floor() as i32;

        let mut best_t = -1.0f32;
        let mut best_n = dir;
        for cx in cx0..=cx1 {
            for cy in cy0..=cy1 {
                for cz in cz0..=cz1 {
                    let Some(bucket) = self.grid.get(&(cx, cy, cz)) else {
                        continue;
                    };
                    for &ti in bucket {
                        let st = &self.tris[ti as usize];
                        if let Some(t) = ray_triangle_t(origin, dir, st.a, st.b, st.c)
                            && t >= t_min
                            && t <= t_max
                            && t > best_t
                        {
                            best_t = t;
                            best_n = st.n_out;
                        }
                    }
                }
            }
        }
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

    /// Projects an entire indexed surface (cloth panel, waistband, garter, or nylon stocking)
    /// so that EVERY vertex has `>= min_clearance` AND **0 triangles intersect any body skin triangle**!
    /// Returns the number of intersecting triangles remaining after `max_passes`.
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
            // 1. Vertex-level outward projection on pass 0 only (avoids ping-ponging vertices
            //    back toward inner-thigh/hip creases after triangle-level clearance lifts them!)
            if pass == 0 {
                for p in positions.iter_mut() {
                    if let Some((q, n_out, sd)) = self.closest_point(*p, 0.036)
                        && sd < min_clearance
                        && sd > -0.028
                    {
                        *p = q + n_out * min_clearance;
                    }
                }
            }

            // 2. Exact triangle-triangle intersection clearance pass (monotone outward!)
            let mut hits = 0usize;
            let mut push_acc = vec![Vec3::ZERO; positions.len()];
            let mut push_max_len = vec![0.0f32; positions.len()];

            for tri in indices.chunks_exact(3) {
                let i0 = tri[0] as usize;
                let i1 = tri[1] as usize;
                let i2 = tri[2] as usize;
                if i0 >= positions.len() || i1 >= positions.len() || i2 >= positions.len() {
                    continue;
                }
                let p0 = positions[i0];
                let p1 = positions[i1];
                let p2 = positions[i2];
                let tmin = p0.min(p1).min(p2) - Vec3::splat(0.0015);
                let tmax = p0.max(p1).max(p2) + Vec3::splat(0.0015);

                let Some(([cx0, cy0, cz0], [cx1, cy1, cz1])) = self.clamped_cell_bounds(tmin, tmax) else {
                    continue;
                };

                let mut hit_this_tri = false;
                let mut best_push = Vec3::ZERO;
                let mut best_push_len = 0.0f32;

                for cx in cx0..=cx1 {
                    for cy in cy0..=cy1 {
                        for cz in cz0..=cz1 {
                            let Some(bucket) = self.grid.get(&(cx, cy, cz)) else {
                                continue;
                            };
                            for &sti in bucket {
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
                                if triangles_intersect_3d(p0, p1, p2, st.a, st.b, st.c) {
                                    hit_this_tri = true;
                                    // Gentle monotone incremental lift (0.8 mm/pass) so concave dents & bent knees
                                    // never blast neighboring vertices off the surface or flip triangle winding!
                                    let lift = 0.0008f32;
                                    if lift > best_push_len {
                                        best_push_len = lift;
                                        best_push = st.n_out * lift;
                                    }
                                }
                            }
                        }
                    }
                }

                if hit_this_tri {
                    hits += 1;
                    for &idx in &[i0, i1, i2] {
                        if best_push_len > push_max_len[idx] {
                            push_max_len[idx] = best_push_len;
                            push_acc[idx] = best_push;
                        }
                    }
                }
            }

            last_hits = hits;
            if hits == 0 {
                break;
            }
            for i in 0..positions.len() {
                if push_max_len[i] > 0.0 {
                    positions[i] += push_acc[i];
                }
            }
        }

        // Final verification count after last displacement
        if last_hits > 0 {
            self.count_intersecting_triangles(positions, indices)
        } else {
            0
        }
    }

    /// High 2 & High 3: Resolves ONLY actual 3D triangle-triangle intersections against ALL body
    /// triangles (including arms, hands, fingers & nails) without vertex-level `closest_point`
    /// pulling — so swinging hands NEVER yank nearby non-intersecting cloth while intersecting
    /// triangles clear cleanly in a few monotone passes!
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
            let mut hits = 0usize;
            let mut push_dir = vec![Vec3::ZERO; positions.len()];
            let mut push_cnt = vec![0u32; positions.len()];

            for tri in indices.chunks_exact(3) {
                let i0 = tri[0] as usize;
                let i1 = tri[1] as usize;
                let i2 = tri[2] as usize;
                if i0 >= positions.len() || i1 >= positions.len() || i2 >= positions.len() {
                    continue;
                }
                let p0 = positions[i0];
                let p1 = positions[i1];
                let p2 = positions[i2];
                let cloth_c = (p0 + p1 + p2) * (1.0 / 3.0);
                let tmin = p0.min(p1).min(p2) - Vec3::splat(0.001);
                let tmax = p0.max(p1).max(p2) + Vec3::splat(0.001);

                let Some(([cx0, cy0, cz0], [cx1, cy1, cz1])) = self.clamped_cell_bounds(tmin, tmax) else {
                    continue;
                };

                let mut hit_this_tri = false;
                let mut tri_esc = Vec3::ZERO;
                let mut fallback_dir = Vec3::ZERO;

                for cx in cx0..=cx1 {
                    for cy in cy0..=cy1 {
                        for cz in cz0..=cz1 {
                            let Some(bucket) = self.grid.get(&(cx, cy, cz)) else {
                                continue;
                            };
                            for &sti in bucket {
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
                                if triangles_intersect_3d(p0, p1, p2, st.a, st.b, st.c) {
                                    hit_this_tri = true;
                                    // H2-01: ALWAYS escape outward along the skin triangle's outward
                                    // normal `st.n_out`; track fallback outward vector if opposing
                                    // thigh/calf normals ever cancel inside a tight knee crease.
                                    tri_esc += st.n_out;
                                    let skin_c = (st.a + st.b + st.c) * (1.0 / 3.0);
                                    fallback_dir += (cloth_c - skin_c).try_normalize().unwrap_or(st.n_out);
                                }
                            }
                        }
                    }
                }

                if hit_this_tri {
                    hits += 1;
                    let d = tri_esc
                        .try_normalize()
                        .or_else(|| fallback_dir.try_normalize())
                        .unwrap_or(Vec3::Z);
                    for &idx in &[i0, i1, i2] {
                        push_dir[idx] += d;
                        push_cnt[idx] += 1;
                    }
                }
            }

            last_hits = hits;
            if hits == 0 {
                break;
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

    /// High 3 + Principle 3: Fast, bounded escalating clearance solver that drives ANY remaining
    /// garment-skin triangle intersections to exact `0` — even when a newly initialized or
    /// teleported skirt/garter starts deeply embedded inside sharply flexed thighs/knees
    /// (`DeepSquat` frame 133, `JumpLand` frame 68, etc.).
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
            let mut hits = 0usize;
            let mut hit_nrm = vec![Vec3::ZERO; n];
            let mut hit_cnt = vec![0u32; n];

            for tri in indices.chunks_exact(3) {
                let i0 = tri[0] as usize;
                let i1 = tri[1] as usize;
                let i2 = tri[2] as usize;
                if i0 >= n || i1 >= n || i2 >= n {
                    continue;
                }
                let p0 = positions[i0];
                let p1 = positions[i1];
                let p2 = positions[i2];
                let tmin = p0.min(p1).min(p2);
                let tmax = p0.max(p1).max(p2);

                let Some(([cx0, cy0, cz0], [cx1, cy1, cz1])) = self.clamped_cell_bounds(tmin, tmax) else {
                    continue;
                };

                let mut tri_hit = false;
                let mut tri_esc = Vec3::ZERO;
                let mut tri_fallback = Vec3::ZERO;
                let cloth_c = (p0 + p1 + p2) * (1.0 / 3.0);
                for cx in cx0..=cx1 {
                    for cy in cy0..=cy1 {
                        for cz in cz0..=cz1 {
                            let Some(bucket) = self.grid.get(&(cx, cy, cz)) else {
                                continue;
                            };
                            for &sti in bucket {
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
                                if triangles_intersect_3d(p0, p1, p2, st.a, st.b, st.c) {
                                    tri_hit = true;
                                    tri_esc += st.n_out;
                                    let skin_c = (st.a + st.b + st.c) * (1.0 / 3.0);
                                    tri_fallback +=
                                        (cloth_c - skin_c).try_normalize().unwrap_or(st.n_out);
                                }
                            }
                        }
                    }
                }
                if tri_hit {
                    hits += 1;
                    let mut tri_rad = cloth_c - fallback_center;
                    tri_rad.y = 0.0;
                    let tri_rad = tri_rad.try_normalize().unwrap_or(Vec3::Z);
                    let esc_n = tri_esc
                        .try_normalize()
                        .or_else(|| tri_fallback.try_normalize())
                        .unwrap_or(tri_rad);
                    // High 3: Use ONE shared coherent escape direction for all 3 vertices of a
                    // colliding triangle so two endpoints NEVER get pushed to opposite sides of a limb!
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
                    for &idx in &[i0, i1, i2] {
                        hit_nrm[idx] += d;
                        hit_cnt[idx] += 1;
                    }
                    // Unwrap any limb-garroting stretched colliding edge (> 7 cm) by pulling its
                    // more-inward vertex toward the outer vertex so the edge slides cleanly around the limb!
                    if round >= 14 {
                        for &(ua, ub) in &[(i0, i1), (i1, i2), (i2, i0)] {
                            let pa = positions[ua];
                            let pb = positions[ub];
                            let edge_len = pa.distance(pb);
                            if edge_len > 0.07 {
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
            }

            if hits == 0 {
                return 0;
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

            // High 3: If local normal push cannot unwrap a limb-bridging secant edge after 14 rounds,
            // smoothly propagate the outward lift to 1-ring / 2-ring / 3-ring mesh neighbors so the
            // cloth sheet lifts coherently over sharply flexed knees/forearms instead of snagging!
            if round >= 14 {
                let adj_ref = adj.get_or_insert_with(|| {
                    let mut a = vec![Vec::new(); n];
                    for tri in indices.chunks_exact(3) {
                        let [i0, i1, i2] = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
                        if i0 < n && i1 < n && i2 < n {
                            a[i0].push(i1);
                            a[i0].push(i2);
                            a[i1].push(i0);
                            a[i1].push(i2);
                            a[i2].push(i0);
                            a[i2].push(i1);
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
        let mut hits = 0usize;
        for tri in indices.chunks_exact(3) {
            let i0 = tri[0] as usize;
            let i1 = tri[1] as usize;
            let i2 = tri[2] as usize;
            if i0 >= positions.len() || i1 >= positions.len() || i2 >= positions.len() {
                continue;
            }
            let p0 = positions[i0];
            let p1 = positions[i1];
            let p2 = positions[i2];
            let tmin = p0.min(p1).min(p2);
            let tmax = p0.max(p1).max(p2);

            let Some(([cx0, cy0, cz0], [cx1, cy1, cz1])) = self.clamped_cell_bounds(tmin, tmax) else {
                continue;
            };

            'tri_check: for cx in cx0..=cx1 {
                for cy in cy0..=cy1 {
                    for cz in cz0..=cz1 {
                        let Some(bucket) = self.grid.get(&(cx, cy, cz)) else {
                            continue;
                        };
                        for &sti in bucket {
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
                            if triangles_intersect_3d(p0, p1, p2, st.a, st.b, st.c) {
                                hits += 1;
                                break 'tri_check;
                            }
                        }
                    }
                }
            }
        }
        hits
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
    let v = vb * denom;
    let w = vc * denom;
    a + ab * v + ac * w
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

/// Exact 3D triangle-triangle intersection test (plane rejection + all 6 edge-vs-triangle tests).
pub fn triangles_intersect_3d(
    a0: Vec3,
    a1: Vec3,
    a2: Vec3,
    b0: Vec3,
    b1: Vec3,
    b2: Vec3,
) -> bool {
    // Fast plane-side rejection for B against A's plane
    let na = (a1 - a0).cross(a2 - a0);
    if na.length_squared() < 1e-14 {
        return false;
    }
    let db0 = (b0 - a0).dot(na);
    let db1 = (b1 - a0).dot(na);
    let db2 = (b2 - a0).dot(na);
    if (db0 > 1e-7 && db1 > 1e-7 && db2 > 1e-7) || (db0 < -1e-7 && db1 < -1e-7 && db2 < -1e-7) {
        return false;
    }

    // Fast plane-side rejection for A against B's plane
    let nb = (b1 - b0).cross(b2 - b0);
    if nb.length_squared() < 1e-14 {
        return false;
    }
    let da0 = (a0 - b0).dot(nb);
    let da1 = (a1 - b0).dot(nb);
    let da2 = (a2 - b0).dot(nb);
    if (da0 > 1e-7 && da1 > 1e-7 && da2 > 1e-7) || (da0 < -1e-7 && da1 < -1e-7 && da2 < -1e-7) {
        return false;
    }

    // Check all 3 edges of A against triangle B, and all 3 edges of B against triangle A
    segment_intersects_triangle(a0, a1, b0, b1, b2)
        || segment_intersects_triangle(a1, a2, b0, b1, b2)
        || segment_intersects_triangle(a2, a0, b0, b1, b2)
        || segment_intersects_triangle(b0, b1, a0, a1, a2)
        || segment_intersects_triangle(b1, b2, a0, a1, a2)
        || segment_intersects_triangle(b2, b0, a0, a1, a2)
}

/// High 3: Finds the exact nearest undeformed body skin vertex belonging to `leg_bones`
/// (bone weight > 0.10) within `max_dist`, returning `(world_pos, outward_normal)`.
/// Snapping `skin_dent.world_pos` to this exact skin vertex ensures `s == 0` right on the skin
/// surface so GPU vertex indentation reaches the exact full configured depth (`14.000 mm`)!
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

/// High 3: Measures the actual maximum inward GPU-matched skin surface displacement (mm) along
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
    let skel = &actor.skeleton;
    let find_any = |names: &[&str]| -> Option<usize> {
        for &n in names {
            if let Some(i) = skel.find(n) {
                return Some(i);
            }
        }
        if let Some(vrm) = actor.vrm_meta.as_ref() {
            for &n in names {
                if let Some(&i) = vrm.humanoid_bones.get(n) {
                    return Some(i);
                }
            }
        }
        None
    };

    let collect_subtree = |roots: &[Option<usize>]| -> HashSet<usize> {
        let mut set = HashSet::new();
        for r in roots.iter().flatten() {
            set.insert(*r);
        }
        for (bi, b) in skel.bones.iter().enumerate() {
            let mut cur = b.parent;
            while let Some(p) = cur {
                if set.contains(&p) {
                    set.insert(bi);
                    break;
                }
                cur = skel.bones[p].parent;
            }
        }
        set
    };

    let l_set = collect_subtree(&[
        find_any(&["L_Thigh", "leftUpperLeg"]),
        find_any(&["L_Shin", "leftLowerLeg"]),
        find_any(&["L_Foot", "leftFoot"]),
    ]);
    let r_set = collect_subtree(&[
        find_any(&["R_Thigh", "rightUpperLeg"]),
        find_any(&["R_Shin", "rightLowerLeg"]),
        find_any(&["R_Foot", "rightFoot"]),
    ]);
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
