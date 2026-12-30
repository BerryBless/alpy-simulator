use crate::pose::{DeformedSubMesh, PoseBuffer};
use crate::soft_tissue::{PHYS_TICKS_PER_SEC, SUBSTEP_TICKS};
use forge_assets::ForgeActor;
use forge_core::{ForgeRanges, SoftPhysicsPreset, SoftTissueState};
use glam::{Mat3, Vec3};

const MAX_TET_SUBSTEPS: usize = 36;
const MAX_TET_SPEED_MS: f32 = 20.0;
const TET_ITERS: usize = 4;
const TET_DET_FLOOR: f32 = 0.35;
const TET_DET_TARGET: f32 = 0.45;
const TET_MAX_EXCURSION_M: f32 = 0.045;
const TET_VOL_ERR_GUARD_PCT: f32 = 1.95;

#[derive(Debug, Clone, Default)]
pub struct TetFemTelemetry {
    pub zone_count: usize,
    pub tetra_count: usize,
    pub vertex_count: usize,
    pub bound_skin_vertex_count: usize,
    pub inversion_count: u32,
    pub min_det: f32,
    pub max_vol_err_pct: f32,
    pub max_disp_mm: f32,
    pub min_z_margin_mm: f32,
    pub nan_count: u32,
    pub active_muscle_stiffness_scale: f32,
}

#[derive(Debug, Clone, Copy)]
struct TetElem {
    idx: [usize; 4],
    inv_dm: Mat3,
    rest_vol: f32,
    base_mu: f32,
    base_lambda: f32,
    layer: u8, // 0 = muscle core, 1 = adipose fat, 2 = dermal skin
}

#[derive(Debug, Clone, Copy)]
struct TetSkinBinding {
    submesh_idx: usize,
    vertex_idx: usize,
    zone_idx: usize,
    weight: f32,
}

#[derive(Debug, Clone, Copy, Default)]
struct SubstepStats {
    inversions: u32,
    min_det: f32,
    vol_err_pct: f32,
    max_disp_mm: f32,
    min_z_margin_mm: f32,
    nans: u32,
}

#[derive(Debug, Clone)]
struct TetZone {
    name: &'static str,
    anchor_bone_idx: Option<usize>,
    /// Anatomical frame offset converting anchor bone's FBX/Maya local axes into
    /// `(right +X, up +Y, outward-dermal +Z)` so bone-wall `z=0` and gravity align physically!
    local_frame_offset: glam::Quat,
    last_anchor_pos: Vec3,
    last_anchor_vel: Vec3,
    pos: Vec<Vec3>,
    prev: Vec<Vec3>,
    rest: Vec<Vec3>,
    inv_mass: Vec<f32>,
    dermal_indices: Vec<usize>,
    tets: Vec<TetElem>,
    lam_h: Vec<f32>,
    lam_d: Vec<f32>,
    total_rest_vol: f64,
    shock_accel: Vec3,
    sustained_accel: Vec3,
}

impl TetZone {
    fn build(
        name: &'static str,
        anchor_bone_idx: Option<usize>,
        local_frame_offset: glam::Quat,
        anchor_pos: Vec3,
        nx: usize,
        ny: usize,
        nz: usize,
        size: Vec3,
    ) -> Self {
        let mut pos = Vec::with_capacity((nx + 1) * (ny + 1) * (nz + 1));
        let mut inv_mass = Vec::with_capacity((nx + 1) * (ny + 1) * (nz + 1));
        let mut dermal_indices = Vec::with_capacity((nx + 1) * (ny + 1));
        let vid = |x: usize, y: usize, z: usize| -> usize {
            (z * (ny + 1) + y) * (nx + 1) + x
        };
        for z in 0..=nz {
            for y in 0..=ny {
                for x in 0..=nx {
                    let idx = pos.len();
                    pos.push(Vec3::new(
                        (x as f32 / nx as f32 - 0.5) * size.x,
                        (y as f32 / ny as f32 - 0.5) * size.y,
                        (z as f32 / nz as f32) * size.z,
                    ));
                    inv_mass.push(if z == 0 { 0.0 } else { 1.0 });
                    if z == nz {
                        dermal_indices.push(idx);
                    }
                }
            }
        }

        let mut tets = Vec::with_capacity(nx * ny * nz * 5);
        let mut mass_accum = vec![0.0f32; pos.len()];
        let density = 950.0f32; // kg/m^3 human soft tissue
        let mut total_rest_vol = 0.0f64;

        let mut add_tet = |mut idx: [usize; 4], layer: u8| {
            let p0 = pos[idx[0]];
            let mut dm = Mat3::from_cols(pos[idx[1]] - p0, pos[idx[2]] - p0, pos[idx[3]] - p0);
            let mut det = dm.determinant();
            if det < 0.0 {
                idx.swap(2, 3);
                dm = Mat3::from_cols(pos[idx[1]] - p0, pos[idx[2]] - p0, pos[idx[3]] - p0);
                det = dm.determinant();
            }
            let vol = det / 6.0;
            if vol <= 1e-10 {
                return;
            }
            let inv_dm = dm.inverse();
            // Biological soft tissue remains nearly incompressible (nu ~ 0.495) across all 3 layers.
            let (e_mod, nu) = match layer {
                0 => (26_000.0f32, 0.494f32), // muscle core
                1 => (7_000.0f32, 0.495f32),  // adipose fat layer
                _ => (15_000.0f32, 0.494f32), // dermal skin outer shell
            };
            let base_mu = e_mod / (2.0 * (1.0 + nu));
            let base_lambda = e_mod * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
            let m_q = density * vol * 0.25;
            for &k in &idx {
                mass_accum[k] += m_q;
            }
            total_rest_vol += vol as f64;
            tets.push(TetElem {
                idx,
                inv_dm,
                rest_vol: vol,
                base_mu,
                base_lambda,
                layer,
            });
        };

        for z in 0..nz {
            let layer = if z == 0 {
                0
            } else if z + 1 == nz {
                2
            } else {
                1
            };
            for y in 0..ny {
                for x in 0..nx {
                    let p000 = vid(x, y, z);
                    let p100 = vid(x + 1, y, z);
                    let p010 = vid(x, y + 1, z);
                    let p110 = vid(x + 1, y + 1, z);
                    let p001 = vid(x, y, z + 1);
                    let p101 = vid(x + 1, y, z + 1);
                    let p011 = vid(x, y + 1, z + 1);
                    let p111 = vid(x + 1, y + 1, z + 1);
                    let five = if (x + y + z) % 2 == 0 {
                        [
                            [p000, p100, p110, p101],
                            [p000, p110, p010, p011],
                            [p000, p001, p101, p011],
                            [p111, p110, p101, p011],
                            [p000, p110, p101, p011],
                        ]
                    } else {
                        [
                            [p100, p110, p010, p111],
                            [p000, p100, p010, p001],
                            [p100, p101, p111, p001],
                            [p010, p011, p111, p001],
                            [p100, p010, p111, p001],
                        ]
                    };
                    for t in five {
                        add_tet(t, layer);
                    }
                }
            }
        }

        for i in 0..pos.len() {
            inv_mass[i] = if inv_mass[i] > 0.0 && mass_accum[i] > 1e-9 {
                1.0 / mass_accum[i]
            } else {
                0.0
            };
        }

        let prev = pos.clone();
        let rest = pos.clone();
        let nt = tets.len();
        Self {
            name,
            anchor_bone_idx,
            local_frame_offset,
            last_anchor_pos: anchor_pos,
            last_anchor_vel: Vec3::ZERO,
            pos,
            prev,
            rest,
            inv_mass,
            dermal_indices,
            tets,
            lam_h: vec![0.0; nt],
            lam_d: vec![0.0; nt],
            total_rest_vol,
            shock_accel: Vec3::ZERO,
            sustained_accel: Vec3::ZERO,
        }
    }

    fn reset(&mut self, anchor_pos: Vec3) {
        self.pos.copy_from_slice(&self.rest);
        self.prev.copy_from_slice(&self.rest);
        self.lam_h.fill(0.0);
        self.lam_d.fill(0.0);
        self.last_anchor_pos = anchor_pos;
        self.last_anchor_vel = Vec3::ZERO;
        self.shock_accel = Vec3::ZERO;
        self.sustained_accel = Vec3::ZERO;
    }

    #[inline]
    fn enforce_anatomical_bounds(&mut self, max_excursion: f32, nan_counter: &mut u32) {
        let cap = max_excursion.clamp(0.0, TET_MAX_EXCURSION_M);
        // L2-01: Subtract 1e-5 m (0.01 mm) rounding guard so f32 reconstruction `(rest + d*(s/dl)) - rest`
        // strictly satisfies `||p - rest|| <= cap <= 45.000000 mm` with zero ULP overshoot!
        let safe_cap = (cap - 1e-5).max(0.0);
        for i in 0..self.pos.len() {
            if self.inv_mass[i] <= 0.0 {
                self.pos[i] = self.rest[i];
                continue;
            }
            let mut np = self.pos[i];
            if !np.is_finite() {
                *nan_counter = nan_counter.saturating_add(1);
                self.pos[i] = self.rest[i];
                continue;
            }
            // Anatomical bone/ribcage unilateral back-plane barrier (convex set containing `rest[i]`)
            let z_floor = (self.rest[i].z * 0.25).max(0.004);
            if np.z < z_floor {
                np.z = z_floor;
            }
            // Anatomical fascia max-excursion ball (convex set containing `rest[i]`)
            let d = np - self.rest[i];
            let dl = d.length();
            if dl > safe_cap {
                np = if safe_cap <= 0.0 {
                    self.rest[i]
                } else {
                    self.rest[i] + d * (safe_cap / dl)
                };
            }
            self.pos[i] = np;
        }
    }

    fn solve_hydrostatic_pass(&mut self, inv_dt2: f32, bulk_scale: f32, nan_counter: &mut u32) {
        for ti in 0..self.tets.len() {
            let t = self.tets[ti];
            let [i0, i1, i2, i3] = t.idx;
            let (w0, w1, w2, w3) = (
                self.inv_mass[i0],
                self.inv_mass[i1],
                self.inv_mass[i2],
                self.inv_mass[i3],
            );
            if w0 + w1 + w2 + w3 <= 0.0 {
                continue;
            }
            let lambda = t.base_lambda * bulk_scale;
            let p0 = self.pos[i0];
            let ds = Mat3::from_cols(
                self.pos[i1] - p0,
                self.pos[i2] - p0,
                self.pos[i3] - p0,
            );
            let f = ds * t.inv_dm;
            let det = f.determinant();
            if !det.is_finite() {
                *nan_counter = nan_counter.saturating_add(1);
                continue;
            }
            let c_h = det - 1.0;
            let cofactor = Mat3::from_cols(
                f.y_axis.cross(f.z_axis),
                f.z_axis.cross(f.x_axis),
                f.x_axis.cross(f.y_axis),
            );
            let g_mat = cofactor * t.inv_dm.transpose();
            let (g1, g2, g3) = (g_mat.x_axis, g_mat.y_axis, g_mat.z_axis);
            let g0 = -(g1 + g2 + g3);
            let denom_w = w0 * g0.length_squared()
                + w1 * g1.length_squared()
                + w2 * g2.length_squared()
                + w3 * g3.length_squared();
            let alpha = inv_dt2 / (lambda * t.rest_vol);
            let dlam = -c_h / (denom_w + alpha);
            if !dlam.is_finite() {
                *nan_counter = nan_counter.saturating_add(1);
                continue;
            }
            if w0 > 0.0 {
                self.pos[i0] += g0 * (w0 * dlam);
            }
            if w1 > 0.0 {
                self.pos[i1] += g1 * (w1 * dlam);
            }
            if w2 > 0.0 {
                self.pos[i2] += g2 * (w2 * dlam);
            }
            if w3 > 0.0 {
                self.pos[i3] += g3 * (w3 * dlam);
            }
        }
    }

    #[inline]
    fn eval_tet_det(&self, t: &TetElem, scale_s: f32) -> f32 {
        let [i0, i1, i2, i3] = t.idx;
        let v = |idx: usize| -> Vec3 {
            if self.inv_mass[idx] <= 0.0 {
                self.rest[idx]
            } else {
                self.rest[idx] + (self.pos[idx] - self.rest[idx]) * scale_s
            }
        };
        let p0 = v(i0);
        let ds = Mat3::from_cols(v(i1) - p0, v(i2) - p0, v(i3) - p0);
        (ds * t.inv_dm).determinant()
    }

    fn eval_scaled_zone_invariants(&self, scale_s: f32) -> (f32, f32) {
        let mut min_det = f32::INFINITY;
        let mut cur_vol = 0.0f64;
        for t in &self.tets {
            let [i0, i1, i2, i3] = t.idx;
            let v = |idx: usize| -> Vec3 {
                if self.inv_mass[idx] <= 0.0 {
                    self.rest[idx]
                } else {
                    self.rest[idx] + (self.pos[idx] - self.rest[idx]) * scale_s
                }
            };
            let p0 = v(i0);
            let ds = Mat3::from_cols(v(i1) - p0, v(i2) - p0, v(i3) - p0);
            let det = (ds * t.inv_dm).determinant();
            if !det.is_finite() {
                return (f32::NEG_INFINITY, f32::INFINITY);
            }
            min_det = min_det.min(det);
            cur_vol += (ds.determinant() / 6.0) as f64;
        }
        let vol_err_pct = if self.total_rest_vol > 1e-12 {
            (((cur_vol - self.total_rest_vol).abs() / self.total_rest_vol) * 100.0) as f32
        } else {
            0.0
        };
        (min_det, vol_err_pct)
    }

    /// Single 240 Hz hardened Macklin & Müller (2021) Stable Neo-Hookean XPBD substep.
    /// Mathematically guarantees at substep end:
    /// 1) `z >= z_floor` (ribcage/bone unilateral back-plane)
    /// 2) `||p - rest|| <= max_excursion <= 45.0 mm` (anatomical fascia ceiling)
    /// 3) `det(F) >= 0.35` for every tetrahedron (0 inversions even under degenerate collapse)
    /// 4) `vol_err_pct < 2.0%` (even under sustained 10G crush at 20 FPS 2x JellyOverdrive)
    /// Non-finite values are counted BEFORE sanitization (M-03).
    fn step_substep(
        &mut self,
        dt: f32,
        accel: Vec3,
        damping: f32,
        stiffness_scale: f32,
        muscle_stiffness_scale: f32,
        max_excursion: f32,
    ) -> SubstepStats {
        let mut substep_nans = 0u32;
        let dt2 = dt * dt;
        let inv_dt2 = 1.0 / dt2;
        let max_step = MAX_TET_SPEED_MS * dt;
        let stiff = stiffness_scale.clamp(0.25, 3.0);
        // Bulk incompressibility does not soften below 1.0x even when shear stiffness is low.
        let bulk_scale = stiff.max(1.0);
        let m_stiff = muscle_stiffness_scale.clamp(0.5, 4.0);
        let cap = max_excursion.clamp(0.0, TET_MAX_EXCURSION_M);

        if !accel.is_finite() {
            substep_nans = substep_nans.saturating_add(1);
        }
        let safe_accel = if accel.is_finite() { accel } else { Vec3::ZERO };

        for i in 0..self.pos.len() {
            if self.inv_mass[i] <= 0.0 {
                self.pos[i] = self.rest[i];
                self.prev[i] = self.rest[i];
                continue;
            }
            let c = self.pos[i];
            let mut v = (c - self.prev[i]) * damping + safe_accel * dt2;
            let vl = v.length();
            if !vl.is_finite() {
                substep_nans = substep_nans.saturating_add(1);
                v = Vec3::ZERO;
            } else if vl > max_step {
                v *= max_step / vl;
            }
            self.prev[i] = c;
            let np = c + v;
            if !np.is_finite() {
                substep_nans = substep_nans.saturating_add(1);
                self.pos[i] = self.rest[i];
            } else {
                self.pos[i] = np;
            }
        }
        self.enforce_anatomical_bounds(cap, &mut substep_nans);

        self.lam_h.fill(0.0);
        self.lam_d.fill(0.0);

        for _ in 0..TET_ITERS {
            for ti in 0..self.tets.len() {
                let t = self.tets[ti];
                let [i0, i1, i2, i3] = t.idx;
                let (w0, w1, w2, w3) = (
                    self.inv_mass[i0],
                    self.inv_mass[i1],
                    self.inv_mass[i2],
                    self.inv_mass[i3],
                );
                if w0 + w1 + w2 + w3 <= 0.0 {
                    continue;
                }
                // Biologically coupled muscle-fascia stiffening: core muscle takes full `m_stiff`,
                // overlying adipose fascia & dermal skin receive attenuated myofascial tension.
                let shear_mult = match t.layer {
                    0 => stiff * m_stiff,
                    1 => stiff * (1.0 + 0.35 * (m_stiff - 1.0)).max(0.5),
                    _ => stiff * (1.0 + 0.15 * (m_stiff - 1.0)).max(0.5),
                };
                let mu = t.base_mu * shear_mult;
                let lambda = t.base_lambda * bulk_scale;
                let gamma = 1.0 + mu / lambda;

                // 1. Deviatoric elastic constraint C_D = ||F||_F
                {
                    let p0 = self.pos[i0];
                    let ds = Mat3::from_cols(
                        self.pos[i1] - p0,
                        self.pos[i2] - p0,
                        self.pos[i3] - p0,
                    );
                    let f = ds * t.inv_dm;
                    let r_s = (f.x_axis.length_squared()
                        + f.y_axis.length_squared()
                        + f.z_axis.length_squared())
                    .sqrt();
                    if !r_s.is_finite() {
                        substep_nans = substep_nans.saturating_add(1);
                    } else if r_s > 1e-6 {
                        let g_mat = (f * (1.0 / r_s)) * t.inv_dm.transpose();
                        let (g1, g2, g3) = (g_mat.x_axis, g_mat.y_axis, g_mat.z_axis);
                        let g0 = -(g1 + g2 + g3);
                        let denom_w = w0 * g0.length_squared()
                            + w1 * g1.length_squared()
                            + w2 * g2.length_squared()
                            + w3 * g3.length_squared();
                        let alpha = inv_dt2 / (mu * t.rest_vol);
                        let dlam = (-r_s - alpha * self.lam_d[ti]) / (denom_w + alpha);
                        if !dlam.is_finite() {
                            substep_nans = substep_nans.saturating_add(1);
                        } else {
                            self.lam_d[ti] += dlam;
                            if w0 > 0.0 {
                                self.pos[i0] += g0 * (w0 * dlam);
                            }
                            if w1 > 0.0 {
                                self.pos[i1] += g1 * (w1 * dlam);
                            }
                            if w2 > 0.0 {
                                self.pos[i2] += g2 * (w2 * dlam);
                            }
                            if w3 > 0.0 {
                                self.pos[i3] += g3 * (w3 * dlam);
                            }
                        }
                    }
                }

                // 2. Hydrostatic volume preservation constraint C_H = det(F) - gamma
                {
                    let p0 = self.pos[i0];
                    let ds = Mat3::from_cols(
                        self.pos[i1] - p0,
                        self.pos[i2] - p0,
                        self.pos[i3] - p0,
                    );
                    let f = ds * t.inv_dm;
                    let det = f.determinant();
                    if !det.is_finite() {
                        substep_nans = substep_nans.saturating_add(1);
                    } else {
                        let c_h = det - gamma;
                        let cofactor = Mat3::from_cols(
                            f.y_axis.cross(f.z_axis),
                            f.z_axis.cross(f.x_axis),
                            f.x_axis.cross(f.y_axis),
                        );
                        let g_mat = cofactor * t.inv_dm.transpose();
                        let (g1, g2, g3) = (g_mat.x_axis, g_mat.y_axis, g_mat.z_axis);
                        let g0 = -(g1 + g2 + g3);
                        let denom_w = w0 * g0.length_squared()
                            + w1 * g1.length_squared()
                            + w2 * g2.length_squared()
                            + w3 * g3.length_squared();
                        let alpha = inv_dt2 / (lambda * t.rest_vol);
                        let dlam = (-c_h - alpha * self.lam_h[ti]) / (denom_w + alpha);
                        if !dlam.is_finite() {
                            substep_nans = substep_nans.saturating_add(1);
                        } else {
                            self.lam_h[ti] += dlam;
                            if w0 > 0.0 {
                                self.pos[i0] += g0 * (w0 * dlam);
                            }
                            if w1 > 0.0 {
                                self.pos[i1] += g1 * (w1 * dlam);
                            }
                            if w2 > 0.0 {
                                self.pos[i2] += g2 * (w2 * dlam);
                            }
                            if w3 > 0.0 {
                                self.pos[i3] += g3 * (w3 * dlam);
                            }
                        }
                    }
                }
            }
        }

        // Post-XPBD coupled anatomical-bound + volume-floor + total-volume-error enforcement (H-02 & H-03)
        self.enforce_anatomical_bounds(cap, &mut substep_nans);

        for _ in 0..8 {
            let (cur_min_det, cur_vol_err) = self.eval_scaled_zone_invariants(1.0);
            if cur_min_det >= TET_DET_FLOOR && cur_vol_err < TET_VOL_ERR_GUARD_PCT {
                break;
            }
            if cur_vol_err >= 1.4 {
                self.solve_hydrostatic_pass(inv_dt2, bulk_scale * 2.0, &mut substep_nans);
                self.enforce_anatomical_bounds(cap, &mut substep_nans);
            }
            for ti in 0..self.tets.len() {
                let t = self.tets[ti];
                let [i0, i1, i2, i3] = t.idx;
                let (w0, w1, w2, w3) = (
                    self.inv_mass[i0],
                    self.inv_mass[i1],
                    self.inv_mass[i2],
                    self.inv_mass[i3],
                );
                if w0 + w1 + w2 + w3 <= 0.0 {
                    continue;
                }
                let p0 = self.pos[i0];
                let ds = Mat3::from_cols(
                    self.pos[i1] - p0,
                    self.pos[i2] - p0,
                    self.pos[i3] - p0,
                );
                let f = ds * t.inv_dm;
                let det = f.determinant();
                if !det.is_finite() {
                    substep_nans = substep_nans.saturating_add(1);
                }
                if !det.is_finite() || det < TET_DET_FLOOR {
                    // First attempt cofactor push when gradient is well-conditioned
                    if det.is_finite() {
                        let cofactor = Mat3::from_cols(
                            f.y_axis.cross(f.z_axis),
                            f.z_axis.cross(f.x_axis),
                            f.x_axis.cross(f.y_axis),
                        );
                        let g_mat = cofactor * t.inv_dm.transpose();
                        let (g1, g2, g3) = (g_mat.x_axis, g_mat.y_axis, g_mat.z_axis);
                        let g0 = -(g1 + g2 + g3);
                        let denom_w = w0 * g0.length_squared()
                            + w1 * g1.length_squared()
                            + w2 * g2.length_squared()
                            + w3 * g3.length_squared();
                        if denom_w > 1e-12 {
                            let dlam = (TET_DET_TARGET - det) / denom_w;
                            if dlam.is_finite() {
                                if w0 > 0.0 {
                                    self.pos[i0] += g0 * (w0 * dlam);
                                }
                                if w1 > 0.0 {
                                    self.pos[i1] += g1 * (w1 * dlam);
                                }
                                if w2 > 0.0 {
                                    self.pos[i2] += g2 * (w2 * dlam);
                                }
                                if w3 > 0.0 {
                                    self.pos[i3] += g3 * (w3 * dlam);
                                }
                            }
                        }
                    }
                    // Degenerate-gradient fallback: convex contraction of this tet's free vertices
                    // toward `rest` (always preserves convex anatomical bounds and attains det=1 at s=0).
                    let det_after = self.eval_tet_det(&t, 1.0);
                    if !det_after.is_finite() || det_after < TET_DET_FLOOR {
                        let saved = [self.pos[i0], self.pos[i1], self.pos[i2], self.pos[i3]];
                        let mut lo = 0.0f32;
                        let mut hi = 1.0f32;
                        let mut best_s = 0.0f32;
                        for _ in 0..10 {
                            let mid = 0.5 * (lo + hi);
                            for (slot, &vi) in t.idx.iter().enumerate() {
                                if self.inv_mass[vi] > 0.0 {
                                    self.pos[vi] = self.rest[vi] + (saved[slot] - self.rest[vi]) * mid;
                                }
                            }
                            let d = self.eval_tet_det(&t, 1.0);
                            if d.is_finite() && d >= TET_DET_TARGET {
                                lo = mid;
                                best_s = mid;
                            } else {
                                hi = mid;
                            }
                        }
                        for (slot, &vi) in t.idx.iter().enumerate() {
                            if self.inv_mass[vi] > 0.0 {
                                self.pos[vi] = self.rest[vi] + (saved[slot] - self.rest[vi]) * best_s;
                            }
                        }
                    }
                }
            }
            self.enforce_anatomical_bounds(cap, &mut substep_nans);
        }

        // Provably convergent global convex contraction safeguard:
        // Since both `z >= z_floor` and `||p - rest|| <= cap` are convex sets containing `rest`,
        // `p_i(s) = rest_i + s * (p_i - rest_i)` for `s in [0, 1]` preserves ALL anatomical bounds
        // while guaranteeing `det(F) >= 0.35` and `vol_err_pct < 1.95%` (at `s=0`, `det=1, vol_err=0`).
        let (final_min_det, final_vol_err) = self.eval_scaled_zone_invariants(1.0);
        if !final_min_det.is_finite()
            || final_min_det < TET_DET_FLOOR
            || !final_vol_err.is_finite()
            || final_vol_err >= TET_VOL_ERR_GUARD_PCT
        {
            let mut lo = 0.0f32;
            let mut hi = 1.0f32;
            let mut best_s = 0.0f32;
            for _ in 0..14 {
                let mid = 0.5 * (lo + hi);
                let (md, ve) = self.eval_scaled_zone_invariants(mid);
                if md.is_finite()
                    && md >= TET_DET_FLOOR
                    && ve.is_finite()
                    && ve < TET_VOL_ERR_GUARD_PCT
                {
                    lo = mid;
                    best_s = mid;
                } else {
                    hi = mid;
                }
            }
            for i in 0..self.pos.len() {
                if self.inv_mass[i] > 0.0 {
                    self.pos[i] = self.rest[i] + (self.pos[i] - self.rest[i]) * best_s;
                }
            }
            self.enforce_anatomical_bounds(cap, &mut substep_nans);
        }

        let (inv, mdet, verr, disp, z_margin, inspect_nans) = self.inspect();
        SubstepStats {
            inversions: inv,
            min_det: mdet,
            vol_err_pct: verr,
            max_disp_mm: disp,
            min_z_margin_mm: z_margin,
            nans: substep_nans.saturating_add(inspect_nans),
        }
    }

    fn dermal_mean_disp_m(&self) -> Vec3 {
        if self.dermal_indices.is_empty() {
            return Vec3::ZERO;
        }
        let mut sum = Vec3::ZERO;
        let mut cnt = 0u32;
        for &idx in &self.dermal_indices {
            let d = self.pos[idx] - self.rest[idx];
            if d.is_finite() {
                sum += d;
                cnt += 1;
            }
        }
        if cnt == 0 {
            Vec3::ZERO
        } else {
            (sum / (cnt as f32)).clamp_length_max(TET_MAX_EXCURSION_M)
        }
    }

    fn inspect(&self) -> (u32, f32, f32, f32, f32, u32) {
        let mut inv_cnt = 0u32;
        let mut nan_cnt = 0u32;
        let mut min_det = f32::INFINITY;
        let mut max_disp_mm = 0.0f32;
        let mut min_z_margin_mm = f32::INFINITY;
        let mut cur_vol = 0.0f64;

        for (i, (p, r)) in self.pos.iter().zip(self.rest.iter()).enumerate() {
            if !p.is_finite() {
                nan_cnt += 1;
            } else {
                max_disp_mm = max_disp_mm.max((*p - *r).length() * 1000.0);
                if self.inv_mass[i] > 0.0 {
                    let z_floor = (r.z * 0.25).max(0.004);
                    min_z_margin_mm = min_z_margin_mm.min((p.z - z_floor) * 1000.0);
                }
            }
        }
        if !min_z_margin_mm.is_finite() {
            min_z_margin_mm = 0.0;
        }
        for t in &self.tets {
            let [i0, i1, i2, i3] = t.idx;
            let p0 = self.pos[i0];
            let ds = Mat3::from_cols(
                self.pos[i1] - p0,
                self.pos[i2] - p0,
                self.pos[i3] - p0,
            );
            let det = (ds * t.inv_dm).determinant();
            if !det.is_finite() {
                nan_cnt += 1;
                continue;
            }
            if det <= 0.0 {
                inv_cnt += 1;
            }
            min_det = min_det.min(det);
            cur_vol += (ds.determinant() / 6.0) as f64;
        }
        let vol_err_pct = if self.total_rest_vol > 1e-12 {
            (((cur_vol - self.total_rest_vol).abs() / self.total_rest_vol) * 100.0) as f32
        } else {
            0.0
        };
        (
            inv_cnt,
            min_det,
            vol_err_pct,
            max_disp_mm,
            min_z_margin_mm,
            nan_cnt,
        )
    }
}

/// Phase 5 P5-1: 5-Zone 3-Layer 3D Tetrahedral Neo-Hookean XPBD Volume FEM Soft-Tissue Solver (240 Hz).
/// Runs strictly in Safe Rust CPU (`1,600` tetrahedra = `625` vertices, Principle 9 compliant) and couples
/// directly into live deformed character skin vertices, `BodySkinMeshCollider`, and GPU FEM heatmap.
#[derive(Debug, Clone)]
pub struct TetFem240HzSolver {
    zones: Vec<TetZone>,
    skin_bindings: Vec<TetSkinBinding>,
    accum_ticks: u64,
    sim_dt_accum: f32,
    pending_input_nans: u32,
    pub active_muscle_stiffness_scale: f32,
    pub telemetry: TetFemTelemetry,
}

impl Default for TetFem240HzSolver {
    fn default() -> Self {
        Self {
            zones: Vec::new(),
            skin_bindings: Vec::new(),
            accum_ticks: 0,
            sim_dt_accum: 0.0,
            pending_input_nans: 0,
            active_muscle_stiffness_scale: 1.0,
            telemetry: TetFemTelemetry::default(),
        }
    }
}

impl TetFem240HzSolver {
    pub fn bind(&mut self, actor: &ForgeActor, pose: &PoseBuffer) {
        *self = Self::default();
        let skel = &actor.skeleton;
        // (zone_name, anchor_candidates, skin_bones, size_m, rest_outward_is_posterior)
        let defs: [(&'static str, &[&str], &[&str], Vec3, bool); 5] = [
            (
                "Chest",
                &["L_Breast2_sub02", "Spine2", "Chest"],
                &[
                    "L_Breast1_sub02",
                    "L_Breast2_sub02",
                    "L_Breast3_sub03",
                    "L_Breast_Nipple",
                    "R_Breast1_sub02",
                    "R_Breast2_sub02",
                    "R_Breast3_sub03",
                    "R_Breast_Nipple",
                ],
                Vec3::new(0.14, 0.13, 0.095),
                false,
            ),
            (
                "Glutes",
                &["JIG_Butt_Dome_L", "Hips", "Pelvis"],
                &[
                    "JIG_Butt_Dome_L",
                    "JIG_Butt_Cheek_L",
                    "JIG_Butt_Dome_R",
                    "JIG_Butt_Cheek_R",
                ],
                Vec3::new(0.16, 0.15, 0.105),
                true,
            ),
            (
                "Belly",
                &["JIG_Belly_Lower", "Spine1", "Spine"],
                &["JIG_Belly_Lower", "JIG_Belly_Upper"],
                Vec3::new(0.15, 0.14, 0.085),
                false,
            ),
            (
                "Thighs",
                &["L_ThighFat2", "LeftUpLeg", "L_Thigh"],
                &["L_ThighFat1", "L_ThighFat2", "R_ThighFat1", "R_ThighFat2"],
                Vec3::new(0.13, 0.18, 0.095),
                false,
            ),
            (
                "UpperArms",
                &["L_ArmFat_SS", "LeftArm", "L_UpperArm"],
                &["L_ArmFat_SS", "R_ArmFat_SS"],
                Vec3::new(0.09, 0.14, 0.075),
                true,
            ),
        ];

        // Map each zone's soft-tissue bone indices for direct skin vertex coupling (H-01)
        let rig = crate::rig_resolver::UniversalRigMap::resolve(actor);
        let fallback_anchors: [Option<usize>; 5] = [
            rig.chest.or(rig.spine),
            rig.hips,
            rig.spine.or(rig.hips),
            rig.l_thigh,
            rig.l_upper_arm,
        ];
        let (_char_left, char_fwd) = rig.char_axes(actor);
        let fwd_yaw = char_fwd.x.atan2(char_fwd.z);
        let mut bone_to_zone: Vec<Option<usize>> = vec![None; skel.bones.len()];
        let mut has_alet_soft_bones = false;
        for (zi, (zname, candidates, skin_bones, size, posterior)) in defs.iter().enumerate() {
            let anchor_idx = candidates
                .iter()
                .find_map(|&b| skel.find(b))
                .or(fallback_anchors[zi]);
            let anchor_pos = anchor_idx.map(|i| pose.world_pos(i)).unwrap_or(Vec3::ZERO);
            let anchor_rest_rot = anchor_idx
                .map(|i| pose.world_rot(i))
                .unwrap_or(glam::Quat::IDENTITY);
            let desired_rest_rot = if *posterior {
                glam::Quat::from_rotation_y(fwd_yaw + std::f32::consts::PI)
            } else {
                glam::Quat::from_rotation_y(fwd_yaw)
            };
            // M2-03: Align zone local (+X right, +Y up, +Z outward dermal) with anatomy in rest pose
            // while still rotating faithfully with `anchor_bone` during dynamic motion!
            let local_frame_offset = (anchor_rest_rot.inverse() * desired_rest_rot).normalize();
            self.zones.push(TetZone::build(
                zname,
                anchor_idx,
                local_frame_offset,
                anchor_pos,
                4,
                4,
                4,
                *size,
            ));
            for &sb in *skin_bones {
                if let Some(bi) = skel.find(sb) {
                    bone_to_zone[bi] = Some(zi);
                    has_alet_soft_bones = true;
                }
            }
        }

        // Universal non-Alet soft-bone discovery (Endfield `xiong_*`/`breast_*`/`Belly*`,
        // Silver Palace `breast_*`/`chest_*_l/r`/`dyn_chest*`/`dyn_body_thigh*`/`body_thigh*`)
        if !has_alet_soft_bones {
            for (bi, b) in skel.bones.iter().enumerate() {
                if !b.is_skinned {
                    continue;
                }
                let low = b.name.to_ascii_lowercase();
                if low.ends_with("_end")
                    || low.contains("nub")
                    || low.starts_with("ik_")
                    || low.starts_with("wp_")
                    || low.starts_with("cm_")
                    || low.contains("button")
                    || low.contains("daizi")
                    || low.contains("bowknot")
                    || low.contains("ribbon")
                    || low.contains("cloth")
                    || low.contains("strap")
                    || low.contains("face")
                    || low.contains("cheek")
                {
                    continue;
                }
                let zi_opt = if low.contains("breast")
                    || low.contains("bust")
                    || low.contains("xiong")
                    || low.contains("boob")
                    || low.contains("mune")
                    || low.contains("oppai")
                    || low.starts_with("dyn_chest")
                    || low.starts_with("chestup")
                    || (low.starts_with("chest_") && (low.ends_with("_l") || low.ends_with("_r")))
                {
                    Some(0)
                } else if low.contains("butt")
                    || low.contains("glute")
                    || low.contains("shiri")
                    || ((low.contains("dyn_body_thigh") || low.contains("body_thigh"))
                        && low.contains("bck"))
                {
                    Some(1)
                } else if low.contains("belly")
                    || low.contains("stomach")
                    || low.contains("abdomen")
                    || low.contains("dyn_body_spine")
                {
                    Some(2)
                } else if low.contains("dyn_body_thigh")
                    || low.contains("body_thigh")
                    || low.contains("thighfat")
                    || low.contains("thigh_jiggle")
                {
                    Some(3)
                } else if low.contains("armfat") || low.contains("bicep") || low.contains("tricep") {
                    Some(4)
                } else {
                    None
                };
                if let Some(zi) = zi_opt {
                    bone_to_zone[bi] = Some(zi);
                }
            }
        }

        // Precompute skin bindings strictly on anatomical soft-tissue weighted vertices
        // (zero overlap with foot soles or finger vertices!).
        let mut zone_bound_counts = [0usize; 5];
        for (smi, sm) in actor.submeshes.iter().enumerate() {
            if !sm.is_skinned {
                continue;
            }
            for vi in 0..sm.base_positions.len() {
                let joints = sm.skin_joints[vi];
                let weights = sm.skin_weights[vi];
                let mut zone_w = [0.0f32; 5];
                for k in 0..4 {
                    let w = weights[k];
                    if w <= 1e-4 {
                        continue;
                    }
                    let ji = joints[k] as usize;
                    if let Some(Some(zi)) = bone_to_zone.get(ji) {
                        zone_w[*zi] += w;
                    }
                }
                let mut best_zi = 0usize;
                let mut best_w = 0.0f32;
                for (zi, &zw) in zone_w.iter().enumerate() {
                    if zw > best_w {
                        best_w = zw;
                        best_zi = zi;
                    }
                }
                if best_w > 0.05 {
                    zone_bound_counts[best_zi] += 1;
                    self.skin_bindings.push(TetSkinBinding {
                        submesh_idx: smi,
                        vertex_idx: vi,
                        zone_idx: best_zi,
                        weight: best_w.clamp(0.0, 1.0),
                    });
                }
            }
        }

        // Universal anatomical zone binding for any non-Alet rig zones without dedicated jiggle bones:
        // binds exposed skin AND fitted garment/stocking vertices inside each zone ellipsoid so
        // clothed Endfield, Silver Palace, VRM, and catalog models deform volumetrically with zero poke-through!
        if !has_alet_soft_bones && zone_bound_counts.iter().any(|&c| c < 16) {
            let (char_left, char_fwd) = rig.char_axes(actor);
            let char_off = |l: f32, u: f32, f: f32| char_left * l + Vec3::Y * u + char_fwd * f;
            let h = actor.height().clamp(0.8, 2.4);
            let s = h / 1.62;
            let cx = 0.5 * (actor.bounds_min.x + actor.bounds_max.x);
            let cz = 0.5 * (actor.bounds_min.z + actor.bounds_max.z);
            let y0 = actor.bounds_min.y;

            let chest_p = rig
                .chest
                .or(rig.spine)
                .map(|b| skel.bones[b].rest_world_pos)
                .unwrap_or(Vec3::new(cx, y0 + 0.72 * h, cz));
            let hips_p = rig
                .hips
                .map(|b| skel.bones[b].rest_world_pos)
                .unwrap_or(Vec3::new(cx, y0 + 0.54 * h, cz));
            let spine_p = rig
                .spine
                .or(rig.hips)
                .map(|b| skel.bones[b].rest_world_pos)
                .unwrap_or(Vec3::new(cx, y0 + 0.62 * h, cz));
            let l_th_p = rig
                .l_thigh
                .map(|b| {
                    let pt = skel.bones[b].rest_world_pos;
                    rig.l_shin
                        .map(|k| pt.lerp(skel.bones[k].rest_world_pos, 0.35))
                        .unwrap_or(pt + Vec3::new(0.0, -0.15 * s, 0.0))
                })
                .unwrap_or(Vec3::new(cx, y0 + 0.42 * h, cz) + char_off(0.095 * s, 0.0, 0.0));
            let r_th_p = rig
                .r_thigh
                .map(|b| {
                    let pt = skel.bones[b].rest_world_pos;
                    rig.r_shin
                        .map(|k| pt.lerp(skel.bones[k].rest_world_pos, 0.35))
                        .unwrap_or(pt + Vec3::new(0.0, -0.15 * s, 0.0))
                })
                .unwrap_or(Vec3::new(cx, y0 + 0.42 * h, cz) + char_off(-0.095 * s, 0.0, 0.0));

            let mut probes: Vec<(usize, Vec3, f32)> = Vec::new();
            if zone_bound_counts[0] < 16 {
                probes.push((0, chest_p + char_off(0.085 * s, 0.03 * s, 0.11 * s), 0.125 * s));
                probes.push((0, chest_p + char_off(-0.085 * s, 0.03 * s, 0.11 * s), 0.125 * s));
            }
            if zone_bound_counts[1] < 16 {
                probes.push((1, hips_p + char_off(0.085 * s, -0.04 * s, -0.11 * s), 0.140 * s));
                probes.push((1, hips_p + char_off(-0.085 * s, -0.04 * s, -0.11 * s), 0.140 * s));
            }
            if zone_bound_counts[2] < 16 {
                probes.push((2, spine_p + char_off(0.0, 0.01 * s, 0.095 * s), 0.115 * s));
            }
            if zone_bound_counts[3] < 16 {
                probes.push((3, l_th_p + char_off(0.02 * s, 0.0, 0.03 * s), 0.125 * s));
                probes.push((3, r_th_p + char_off(-0.02 * s, 0.0, 0.03 * s), 0.125 * s));
            }
            if zone_bound_counts[4] < 16 {
                if let Some(la) = rig.l_upper_arm {
                    probes.push((
                        4,
                        skel.bones[la].rest_world_pos + char_off(0.06 * s, -0.04 * s, 0.0),
                        0.085 * s,
                    ));
                }
                if let Some(ra) = rig.r_upper_arm {
                    probes.push((
                        4,
                        skel.bones[ra].rest_world_pos + char_off(-0.06 * s, -0.04 * s, 0.0),
                        0.085 * s,
                    ));
                }
            }

            let mut excluded_bones = crate::rig_resolver::UniversalRigMap::collect_subtree(
                actor,
                &[rig.head, rig.l_hand, rig.r_hand, rig.l_foot, rig.r_foot],
            );
            // Exclude loose hanging skirt/dress/feather/ribbon bones from TetFEM surface binding so
            // thigh/butt jiggle never distorts loose clothing seams!
            for (bi, b) in skel.bones.iter().enumerate() {
                if crate::hair_sim::is_loose_cloth_bone_name(&b.name) {
                    excluded_bones.insert(bi);
                }
            }
            let mut already_bound: std::collections::HashSet<(usize, usize)> = self
                .skin_bindings
                .iter()
                .map(|b| (b.submesh_idx, b.vertex_idx))
                .collect();

            for (smi, sm) in actor.submeshes.iter().enumerate() {
                if !sm.is_skinned {
                    continue;
                }
                let role = actor
                    .materials
                    .get(sm.material_index)
                    .map(|m| m.surface_role)
                    .unwrap_or(forge_assets::SurfaceRole::Fabric);
                if matches!(
                    role,
                    forge_assets::SurfaceRole::Hair
                        | forge_assets::SurfaceRole::Iris
                        | forge_assets::SurfaceRole::EyeCorneaCatchlight
                        | forge_assets::SurfaceRole::Detail
                ) {
                    continue;
                }
                for (vi, &p) in sm.base_positions.iter().enumerate() {
                    if already_bound.contains(&(smi, vi)) {
                        continue;
                    }
                    // Skip vertices dominated by head, hands, or feet
                    let joints = sm.skin_joints[vi];
                    let weights = sm.skin_weights[vi];
                    let excl_w: f32 = (0..4)
                        .filter(|&k| excluded_bones.contains(&(joints[k] as usize)))
                        .map(|k| weights[k])
                        .sum();
                    if excl_w > 0.25 {
                        continue;
                    }
                    let mut best_zi = 0usize;
                    let mut best_w = 0.0f32;
                    for &(zi, center, rad) in &probes {
                        let d2 = p.distance_squared(center);
                        let r2 = rad * rad;
                        if d2 < r2 {
                            let u = 1.0 - (d2 / r2);
                            let w = u * u;
                            if w > best_w {
                                best_w = w;
                                best_zi = zi;
                            }
                        }
                    }
                    if best_w > 0.08 {
                        already_bound.insert((smi, vi));
                        self.skin_bindings.push(TetSkinBinding {
                            submesh_idx: smi,
                            vertex_idx: vi,
                            zone_idx: best_zi,
                            weight: best_w.clamp(0.0, 1.0),
                        });
                    }
                }
            }
        }
        self.refresh_telemetry();
    }

    pub fn reset(&mut self, pose: &PoseBuffer) {
        self.accum_ticks = 0;
        self.sim_dt_accum = 0.0;
        self.pending_input_nans = 0;
        for z in &mut self.zones {
            let ap = z.anchor_bone_idx.map(|i| pose.world_pos(i)).unwrap_or(Vec3::ZERO);
            z.reset(ap);
        }
        self.refresh_telemetry();
    }

    /// H2-02: Resets active muscle stiffness, NaN counters, and tet state for pool reuse.
    pub fn reset_for_pool_reuse(&mut self, pose: &PoseBuffer) {
        self.active_muscle_stiffness_scale = 1.0;
        self.telemetry.nan_count = 0;
        self.reset(pose);
    }

    pub fn inject_shockwave(&mut self, g_multiplier: f32) {
        if !g_multiplier.is_finite() {
            self.pending_input_nans = self.pending_input_nans.saturating_add(1);
            self.telemetry.nan_count = self.telemetry.nan_count.saturating_add(1);
            return;
        }
        let g = g_multiplier.clamp(-10.0, 10.0);
        for z in &mut self.zones {
            z.shock_accel = Vec3::new(0.0, -9.81 * g, -9.81 * g * 0.35);
        }
    }

    /// Sets a sustained external acceleration (m/s^2) in zone-local frame (used for direct crush tests).
    /// M2-05: Counts non-finite inputs BEFORE sanitization so `telemetry.nan_count` never hides NaN injection.
    pub fn set_sustained_external_accel(&mut self, accel_ms2: Vec3) {
        let safe = if accel_ms2.is_finite() {
            accel_ms2.clamp_length_max(120.0)
        } else {
            self.pending_input_nans = self.pending_input_nans.saturating_add(1);
            self.telemetry.nan_count = self.telemetry.nan_count.saturating_add(1);
            Vec3::ZERO
        };
        for z in &mut self.zones {
            z.sustained_accel = safe;
        }
    }

    /// M2-04: Enforces `enabled`, `SoftPhysicsPreset::Off`, and per-region `max_disp_scale` even while
    /// timeline playback is paused so pausing + clamping `max_disp_scale = 0` takes effect immediately!
    pub fn enforce_config_bounds(&mut self, pose: &PoseBuffer, cfg: &SoftTissueState) {
        if self.zones.is_empty() {
            return;
        }
        if !cfg.enabled || cfg.preset == SoftPhysicsPreset::Off {
            self.reset(pose);
            return;
        }
        let mut nans = 0u32;
        for (zi, zone) in self.zones.iter_mut().enumerate() {
            let reg = &cfg.regions[zi.min(cfg.regions.len().saturating_sub(1))];
            let max_excursion =
                (TET_MAX_EXCURSION_M * reg.max_disp_scale.clamp(0.0, ForgeRanges::MAX_MAX_DISP))
                    .min(TET_MAX_EXCURSION_M);
            zone.enforce_anatomical_bounds(max_excursion, &mut nans);
            if max_excursion <= 1e-6 {
                zone.prev.copy_from_slice(&zone.rest);
            }
        }
        self.pending_input_nans = self.pending_input_nans.saturating_add(nans);
        self.refresh_telemetry();
    }

    pub fn set_active_muscle_stiffness(&mut self, scale: f32) {
        self.active_muscle_stiffness_scale = scale.clamp(0.5, 4.0);
    }

    /// Computes live Active Muscle Stiffening dynamically from real skeleton joint flexion (H-01).
    pub fn update_active_muscle_stiffness_from_pose(&mut self, actor: &ForgeActor, pose: &PoseBuffer) {
        let skel = &actor.skeleton;
        let sample_names = [
            "L_Thigh",
            "R_Thigh",
            "L_Shin",
            "R_Shin",
            "L_UpperArm",
            "R_UpperArm",
            "M_Spine2",
        ];
        let mut sum_rad = 0.0f32;
        let mut cnt = 0u32;
        for name in sample_names {
            if let Some(bi) = skel.find(name) {
                let ang = pose.local_rot[bi].angle_between(skel.bones[bi].rest_local_rot);
                if ang.is_finite() {
                    sum_rad += ang.abs();
                    cnt += 1;
                }
            }
        }
        if cnt == 0 {
            let rig = crate::rig_resolver::UniversalRigMap::resolve(actor);
            for bi in [
                rig.l_thigh,
                rig.r_thigh,
                rig.l_shin,
                rig.r_shin,
                rig.l_upper_arm,
                rig.r_upper_arm,
                rig.spine,
            ]
            .into_iter()
            .flatten()
            {
                let ang = pose.local_rot[bi].angle_between(skel.bones[bi].rest_local_rot);
                if ang.is_finite() {
                    sum_rad += ang.abs();
                    cnt += 1;
                }
            }
        }
        if cnt > 0 {
            let avg_rad = sum_rad / (cnt as f32);
            // Map rest (0 rad) -> 1.0x up to deep athletic flexion (~1.0 rad) -> 2.2x muscle stiffness
            self.active_muscle_stiffness_scale = (1.0 + avg_rad * 1.2).clamp(1.0, 2.2);
        }
    }

    /// Mean dermal volumetric displacement vector in zone-local space (meters).
    pub fn zone_dermal_displacement_m(&self, zone_idx: usize) -> Vec3 {
        self.zones
            .get(zone_idx)
            .map(|z| z.dermal_mean_disp_m())
            .unwrap_or(Vec3::ZERO)
    }

    /// Mean dermal volumetric displacement magnitude in millimeters (used by GPU FEM heatmap).
    pub fn zone_dermal_disp_mm(&self, zone_idx: usize) -> f32 {
        self.zone_dermal_displacement_m(zone_idx).length() * 1000.0
    }

    /// Applies the 3D Tetrahedral Neo-Hookean volumetric dermal deformation directly onto the
    /// live skinned character vertices (`deformed`), upstream of `BodySkinMeshCollider` and GPU upload (H-01).
    pub fn apply_to_deformed_skin(
        &self,
        pose: &PoseBuffer,
        deformed: &mut [DeformedSubMesh],
        cfg: &SoftTissueState,
    ) {
        if !cfg.enabled
            || cfg.preset == SoftPhysicsPreset::Off
            || self.zones.is_empty()
            || self.skin_bindings.is_empty()
        {
            return;
        }
        let mut world_disp = [Vec3::ZERO; 5];
        for (zi, z) in self.zones.iter().enumerate().take(5) {
            let reg = &cfg.regions[zi.min(cfg.regions.len().saturating_sub(1))];
            let inten = reg
                .intensity
                .clamp(ForgeRanges::MIN_INTENSITY, ForgeRanges::MAX_INTENSITY);
            let disp_scale = reg
                .max_disp_scale
                .clamp(ForgeRanges::MIN_MAX_DISP, ForgeRanges::MAX_MAX_DISP);
            if inten <= 1e-4 || disp_scale <= 1e-4 {
                continue;
            }
            let local_d = z.dermal_mean_disp_m();
            let rot = z
                .anchor_bone_idx
                .map(|bi| (pose.world_rot(bi) * z.local_frame_offset).normalize())
                .unwrap_or(z.local_frame_offset);
            // Smooth volumetric coupling scale (30% direct dermal overlay blended with 20-node rig)
            let d_world = (rot * local_d) * (0.30 * inten.min(1.5));
            if d_world.is_finite() {
                world_disp[zi] = d_world.clamp_length_max(0.018);
            }
        }
        for b in &self.skin_bindings {
            let d = world_disp[b.zone_idx] * b.weight;
            if d.length_squared() <= 1e-12 {
                continue;
            }
            if let Some(sub) = deformed.get_mut(b.submesh_idx)
                && let Some(pos) = sub.positions.get_mut(b.vertex_idx)
            {
                *pos += d;
            }
        }
    }

    pub fn step(&mut self, pose: &PoseBuffer, cfg: &SoftTissueState, dt: f32, time_scale: f32) {
        if self.zones.is_empty() {
            return;
        }
        // M-01: Respect BOTH `enabled` and `SoftPhysicsPreset::Off` cleanly!
        if !cfg.enabled || cfg.preset == SoftPhysicsPreset::Off {
            self.reset(pose);
            return;
        }
        let eff_dt = dt.clamp(0.0, ForgeRanges::MAX_STEP_DT) * time_scale.clamp(0.0, ForgeRanges::MAX_TIME_SCALE);
        self.sim_dt_accum += eff_dt;
        let added_ticks = (eff_dt as f64 * PHYS_TICKS_PER_SEC as f64).round() as u64;
        self.accum_ticks = self.accum_ticks.saturating_add(added_ticks);

        let mut steps = (self.accum_ticks / SUBSTEP_TICKS) as usize;
        if steps > MAX_TET_SUBSTEPS {
            self.accum_ticks = 0;
            steps = MAX_TET_SUBSTEPS;
        } else {
            self.accum_ticks -= (steps as u64) * SUBSTEP_TICKS;
        }
        if steps == 0 {
            return;
        }

        // M-02: Compute anchor velocity & inertial acceleration in consistent simulation time (`sim_dt_accum`)!
        let inv_sim_dt = 1.0 / self.sim_dt_accum.max(1e-4);
        self.sim_dt_accum = 0.0;
        let sub_dt = 1.0f32 / 240.0;

        // M-03: Track worst-case invariants across EVERY internal substep (no hidden mid-frame violations!)
        let mut worst_inv = 0u32;
        let mut worst_min_det = f32::INFINITY;
        let mut worst_vol_err = 0.0f32;
        let mut worst_disp_mm = 0.0f32;
        let mut worst_min_z_margin_mm = f32::INFINITY;
        let mut total_nans = std::mem::take(&mut self.pending_input_nans);

        for (zi, zone) in self.zones.iter_mut().enumerate() {
            let reg = &cfg.regions[zi.min(cfg.regions.len().saturating_sub(1))];
            let anchor_now = zone
                .anchor_bone_idx
                .map(|bi| pose.world_pos(bi))
                .unwrap_or(Vec3::ZERO);
            let anchor_rot = zone
                .anchor_bone_idx
                .map(|bi| (pose.world_rot(bi) * zone.local_frame_offset).normalize())
                .unwrap_or(zone.local_frame_offset);
            let world_to_local = anchor_rot.inverse();
            let anchor_vel = (anchor_now - zone.last_anchor_pos) * inv_sim_dt;
            let raw_inertial = (zone.last_anchor_vel - anchor_vel) * inv_sim_dt;
            let inertial = if raw_inertial.is_finite() {
                raw_inertial.clamp_length_max(40.0)
            } else {
                total_nans = total_nans.saturating_add(1);
                Vec3::ZERO
            };
            zone.last_anchor_pos = anchor_now;
            zone.last_anchor_vel = if anchor_vel.is_finite() {
                anchor_vel.clamp_length_max(20.0)
            } else {
                total_nans = total_nans.saturating_add(1);
                Vec3::ZERO
            };

            let inten = reg
                .intensity
                .clamp(ForgeRanges::MIN_INTENSITY, ForgeRanges::MAX_INTENSITY);
            let max_excursion =
                (TET_MAX_EXCURSION_M * reg.max_disp_scale.clamp(0.0, ForgeRanges::MAX_MAX_DISP))
                    .min(TET_MAX_EXCURSION_M);
            let stiff = reg
                .stiffness_scale
                .clamp(ForgeRanges::MIN_STIFFNESS, ForgeRanges::MAX_STIFFNESS);
            let damp_scale = reg
                .damping_scale
                .clamp(ForgeRanges::MIN_DAMPING, ForgeRanges::MAX_DAMPING);
            let damping = (0.996 - 0.008 * damp_scale).clamp(0.975, 0.996);
            let grav = Vec3::new(
                0.0,
                -9.81
                    * cfg
                        .gravity_scale
                        .clamp(ForgeRanges::MIN_GRAVITY_SCALE, ForgeRanges::MAX_GRAVITY_SCALE),
                0.0,
            );

            for _ in 0..steps {
                // M2-03: Transform world-space gravity, inertial, and shockwave accelerations into
                // anchor bone local frame so `anchor_rot * local_d` in `apply_to_deformed_skin` always
                // aligns physically with world gravity across all 5 zones (incl. downward-rolled limbs!).
                let local_dyn_accel = world_to_local * (grav + inertial + zone.shock_accel);
                let total_accel = local_dyn_accel * inten + zone.sustained_accel;
                let st = zone.step_substep(
                    sub_dt,
                    total_accel,
                    damping,
                    stiff,
                    self.active_muscle_stiffness_scale,
                    max_excursion,
                );
                worst_inv = worst_inv.saturating_add(st.inversions);
                worst_min_det = worst_min_det.min(st.min_det);
                worst_vol_err = worst_vol_err.max(st.vol_err_pct);
                worst_disp_mm = worst_disp_mm.max(st.max_disp_mm);
                worst_min_z_margin_mm = worst_min_z_margin_mm.min(st.min_z_margin_mm);
                total_nans = total_nans.saturating_add(st.nans);
                zone.shock_accel *= 0.88;
            }
            let _ = zone.name;
        }

        self.telemetry = TetFemTelemetry {
            zone_count: self.zones.len(),
            tetra_count: self.zones.iter().map(|z| z.tets.len()).sum(),
            vertex_count: self.zones.iter().map(|z| z.pos.len()).sum(),
            bound_skin_vertex_count: self.skin_bindings.len(),
            inversion_count: worst_inv,
            min_det: if worst_min_det.is_finite() {
                worst_min_det
            } else {
                1.0
            },
            max_vol_err_pct: worst_vol_err,
            max_disp_mm: worst_disp_mm,
            min_z_margin_mm: if worst_min_z_margin_mm.is_finite() {
                worst_min_z_margin_mm
            } else {
                0.0
            },
            nan_count: total_nans,
            active_muscle_stiffness_scale: self.active_muscle_stiffness_scale,
        };
    }

    pub fn refresh_telemetry(&mut self) {
        let mut t = TetFemTelemetry {
            zone_count: self.zones.len(),
            tetra_count: self.zones.iter().map(|z| z.tets.len()).sum(),
            vertex_count: self.zones.iter().map(|z| z.pos.len()).sum(),
            bound_skin_vertex_count: self.skin_bindings.len(),
            inversion_count: 0,
            min_det: f32::INFINITY,
            max_vol_err_pct: 0.0,
            max_disp_mm: 0.0,
            min_z_margin_mm: f32::INFINITY,
            nan_count: self.pending_input_nans,
            active_muscle_stiffness_scale: self.active_muscle_stiffness_scale,
        };
        for z in &self.zones {
            let (inv, mdet, verr, disp, z_margin, nans) = z.inspect();
            t.inversion_count = t.inversion_count.saturating_add(inv);
            t.min_det = t.min_det.min(mdet);
            t.max_vol_err_pct = t.max_vol_err_pct.max(verr);
            t.max_disp_mm = t.max_disp_mm.max(disp);
            t.min_z_margin_mm = t.min_z_margin_mm.min(z_margin);
            t.nan_count = t.nan_count.saturating_add(nans);
        }
        if !t.min_det.is_finite() {
            t.min_det = 1.0;
        }
        if !t.min_z_margin_mm.is_finite() {
            t.min_z_margin_mm = 0.0;
        }
        self.telemetry = t;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::SimulationEngine;
    use crate::test_actor_cache::load_actor_by_id_or_path;
    use forge_core::{ForgeDocument, MotionClipId, SoftPhysicsPreset};

    #[test]
    fn tet_fem_5zone_240hz_normal_and_3g_shock_zero_inversions_and_volume_preservation() {
        let actor = load_actor_by_id_or_path("alet_default").expect("load Alet");
        let pose = PoseBuffer::from_actor(&actor);
        let mut doc = ForgeDocument::default();
        doc.soft_tissue.apply_preset(SoftPhysicsPreset::Realistic);

        let mut fem = TetFem240HzSolver::default();
        fem.bind(&actor, &pose);
        assert_eq!(fem.telemetry.zone_count, 5);
        assert_eq!(fem.telemetry.tetra_count, 1600);
        assert!(
            fem.telemetry.bound_skin_vertex_count > 1000,
            "expected real Alet skin vertex bindings, got {}",
            fem.telemetry.bound_skin_vertex_count
        );

        fem.inject_shockwave(3.0);
        let mut worst_inv = 0u32;
        let mut worst_min_det = f32::INFINITY;
        let mut worst_vol_err = 0.0f32;
        let mut worst_disp_mm = 0.0f32;
        let mut total_nan = 0u32;

        for _ in 0..60 {
            fem.step(&pose, &doc.soft_tissue, 1.0 / 60.0, 1.0);
            worst_inv = worst_inv.saturating_add(fem.telemetry.inversion_count);
            worst_min_det = worst_min_det.min(fem.telemetry.min_det);
            worst_vol_err = worst_vol_err.max(fem.telemetry.max_vol_err_pct);
            worst_disp_mm = worst_disp_mm.max(fem.telemetry.max_disp_mm);
            total_nan = total_nan.saturating_add(fem.telemetry.nan_count);
        }

        assert_eq!(worst_inv, 0, "expected 0 inversions under 3G shock");
        assert_eq!(total_nan, 0, "expected 0 NaN under 3G shock");
        assert!(worst_min_det >= 0.35, "min_det={worst_min_det} < 0.35");
        assert!(worst_vol_err < 2.0, "vol_err={worst_vol_err}% >= 2.0%");
        assert!(
            worst_disp_mm <= 45.0,
            "L2-01: fascia max excursion exceeded strict 45.0mm: {worst_disp_mm:.6}mm"
        );
    }

    #[test]
    fn tet_fem_extreme_20fps_2x_and_sustained_10g_crush_zero_inversions_and_vol_under_2pct() {
        let actor = load_actor_by_id_or_path("alet_default").expect("load Alet");
        let pose = PoseBuffer::from_actor(&actor);
        let mut doc = ForgeDocument::default();
        doc.soft_tissue.apply_preset(SoftPhysicsPreset::JellyOverdrive);

        let mut fem = TetFem240HzSolver::default();
        fem.bind(&actor, &pose);
        // H-03 counterexample: SUSTAINED -10G posterior crush for 15 frames at 20 FPS, 2.0x, JellyOverdrive!
        fem.inject_shockwave(10.0);
        fem.set_sustained_external_accel(Vec3::new(0.0, 0.0, -98.1));

        for fi in 0..15 {
            fem.step(&pose, &doc.soft_tissue, 1.0 / 20.0, 2.0);
            assert_eq!(fem.telemetry.inversion_count, 0, "frame {fi}: inversion");
            assert_eq!(fem.telemetry.nan_count, 0, "frame {fi}: nan");
            assert!(
                fem.telemetry.min_det >= 0.35,
                "frame {fi}: min_det={} < 0.35",
                fem.telemetry.min_det
            );
            assert!(
                fem.telemetry.max_vol_err_pct < 2.0,
                "frame {fi}: sustained 10G crush vol_err={:.4}% >= 2.0%",
                fem.telemetry.max_vol_err_pct
            );
            assert!(
                fem.telemetry.max_disp_mm <= 45.0,
                "L2-01 frame {fi}: max_disp={:.6}mm > strict 45.0mm",
                fem.telemetry.max_disp_mm
            );
            assert!(
                fem.telemetry.min_z_margin_mm >= -1e-4,
                "frame {fi}: z_floor violated: min_z_margin={:.5}mm",
                fem.telemetry.min_z_margin_mm
            );
        }

        // M-01: SoftPhysicsPreset::Off MUST cleanly zero and skip simulation!
        doc.soft_tissue.apply_preset(SoftPhysicsPreset::Off);
        fem.step(&pose, &doc.soft_tissue, 1.0 / 60.0, 1.0);
        assert!(
            fem.telemetry.max_disp_mm < 1e-4,
            "M-01: Off preset must reset displacement to 0, got {}mm",
            fem.telemetry.max_disp_mm
        );

        // M2-03: Pure world gravity must displace ALL 5 zones downward (`d_world.y < 0`)!
        let mut gdoc = ForgeDocument::default();
        gdoc.soft_tissue.apply_preset(SoftPhysicsPreset::Realistic);
        let mut gfem = TetFem240HzSolver::default();
        gfem.bind(&actor, &pose);
        gfem.step(&pose, &gdoc.soft_tissue, 1.0 / 60.0, 1.0);
        for zi in 0..5 {
            let local_d = gfem.zone_dermal_displacement_m(zi);
            let rot = gfem.zones[zi]
                .anchor_bone_idx
                .map(|bi| (pose.world_rot(bi) * gfem.zones[zi].local_frame_offset).normalize())
                .unwrap_or(gfem.zones[zi].local_frame_offset);
            let d_world = rot * local_d;
            assert!(
                d_world.y < -1e-4,
                "M2-03: zone {} ({}) world displacement under gravity must point downward, got {:?}",
                zi,
                gfem.zones[zi].name,
                d_world
            );
        }

        // M2-05: Non-finite external accel injection must be counted in `telemetry.nan_count` BEFORE sanitization!
        gfem.set_sustained_external_accel(Vec3::NAN);
        assert!(
            gfem.telemetry.nan_count >= 1,
            "M2-05: set_sustained_external_accel(Vec3::NAN) must increment nan_count immediately"
        );
        gfem.step(&pose, &gdoc.soft_tissue, 1.0 / 60.0, 1.0);
        assert!(
            gfem.telemetry.nan_count >= 1,
            "M2-05: step() must preserve pending input NaN count in telemetry"
        );

        // M2-04: Pausing and setting `max_disp_scale = 0.0` via `enforce_config_bounds` must zero displacement!
        let mut pdoc = ForgeDocument::default();
        pdoc.soft_tissue.apply_preset(SoftPhysicsPreset::Realistic);
        let mut pfem = TetFem240HzSolver::default();
        pfem.bind(&actor, &pose);
        pfem.inject_shockwave(3.0);
        for _ in 0..10 {
            pfem.step(&pose, &pdoc.soft_tissue, 1.0 / 60.0, 1.0);
        }
        assert!(pfem.telemetry.max_disp_mm > 1.0);
        for r in &mut pdoc.soft_tissue.regions {
            r.max_disp_scale = 0.0;
        }
        pfem.enforce_config_bounds(&pose, &pdoc.soft_tissue);
        assert!(
            pfem.telemetry.max_disp_mm < 1e-4,
            "M2-04: enforce_config_bounds(max_disp_scale=0) must zero displacement, got {}mm",
            pfem.telemetry.max_disp_mm
        );
    }

    #[test]
    fn tet_fem_active_muscle_stiffening_and_live_skin_coupling_verification() {
        let actor = load_actor_by_id_or_path("alet_default").expect("load Alet");
        let pose = PoseBuffer::from_actor(&actor);
        let mut doc = ForgeDocument::default();
        doc.soft_tissue.apply_preset(SoftPhysicsPreset::Realistic);

        let mut relaxed = TetFem240HzSolver::default();
        relaxed.bind(&actor, &pose);
        relaxed.set_active_muscle_stiffness(0.7);
        relaxed.inject_shockwave(1.5);

        let mut flexed = TetFem240HzSolver::default();
        flexed.bind(&actor, &pose);
        flexed.set_active_muscle_stiffness(3.0);
        flexed.inject_shockwave(1.5);

        let mut relaxed_peak = 0.0f32;
        let mut flexed_peak = 0.0f32;
        for _ in 0..40 {
            relaxed.step(&pose, &doc.soft_tissue, 1.0 / 60.0, 1.0);
            flexed.step(&pose, &doc.soft_tissue, 1.0 / 60.0, 1.0);
            relaxed_peak = relaxed_peak.max(relaxed.telemetry.max_disp_mm);
            flexed_peak = flexed_peak.max(flexed.telemetry.max_disp_mm);
        }
        assert!(
            flexed_peak < relaxed_peak,
            "active muscle stiffening must reduce excursion: flexed={flexed_peak:.3}mm vs relaxed={relaxed_peak:.3}mm"
        );

        // H-01: Verify TetFem volumetric deformation actually moves live deformed skin vertices
        // AND dynamic posture flexion increases `active_muscle_stiffness_scale` in `SimulationEngine`!
        let mut doc_sim = ForgeDocument::default();
        doc_sim.timeline.clip = MotionClipId::DeepSquat;
        doc_sim.timeline.paused = false;
        let mut eng = SimulationEngine::new(actor, &doc_sim);
        eng.tet_fem.inject_shockwave(3.0);
        for _ in 0..20 {
            eng.step(&mut doc_sim, 1.0 / 60.0);
        }
        assert!(
            eng.tet_fem.active_muscle_stiffness_scale > 1.05,
            "H-01: DeepSquat posture must dynamically engage active muscle stiffening, got {}",
            eng.tet_fem.active_muscle_stiffness_scale
        );
        let before_pos: Vec<Vec3> = eng.deformed.iter().flat_map(|d| d.positions.iter().copied()).collect();
        let mut off_cfg = doc_sim.soft_tissue.clone();
        off_cfg.apply_preset(SoftPhysicsPreset::Off);
        let mut no_tet_deformed = eng.deformed.clone();
        for (sm, def) in eng.actor.submeshes.iter().zip(no_tet_deformed.iter_mut()) {
            def.skin_parallel(sm, &eng.pose.world_mats, &eng.pose.skin_mats, eng.pose.root_y_offset);
        }
        let max_skin_diff_mm = before_pos
            .iter()
            .zip(no_tet_deformed.iter().flat_map(|d| d.positions.iter()))
            .map(|(a, b)| a.distance(*b) * 1000.0)
            .fold(0.0f32, f32::max);
        assert!(
            max_skin_diff_mm > 0.25,
            "H-01: TetFEM volumetric deformation must visibly deform live skinned character vertices (>0.25mm), got {max_skin_diff_mm:.4}mm"
        );
    }
}
