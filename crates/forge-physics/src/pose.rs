use forge_assets::{ForgeActor, SubMesh};
use forge_core::BODY_CHANNEL_NAMES;
use glam::{Mat4, Quat, Vec3, Vec4};
use rayon::prelude::*;

/// Live per-bone local & world transforms for the active actor.
#[derive(Debug, Clone)]
pub struct PoseBuffer {
    pub local_pos: Vec<Vec3>,
    pub local_rot: Vec<Quat>,
    pub local_scale: Vec<Vec3>,
    pub world_mats: Vec<Mat4>,
    pub skin_mats: Vec<Mat4>,
    pub root_y_offset: f32,
}

impl PoseBuffer {
    pub fn from_actor(actor: &ForgeActor) -> Self {
        let n = actor.skeleton.bones.len();
        let mut buf = Self {
            local_pos: actor.skeleton.bones.iter().map(|b| b.rest_local_pos).collect(),
            local_rot: actor.skeleton.bones.iter().map(|b| b.rest_local_rot).collect(),
            local_scale: actor.skeleton.bones.iter().map(|b| b.rest_local_scale).collect(),
            world_mats: vec![Mat4::IDENTITY; n],
            skin_mats: vec![Mat4::IDENTITY; n],
            root_y_offset: 0.0,
        };
        buf.recompute_world(actor);
        buf
    }

    pub fn reset_to_rest(&mut self, actor: &ForgeActor) {
        for (i, b) in actor.skeleton.bones.iter().enumerate() {
            self.local_pos[i] = b.rest_local_pos;
            self.local_rot[i] = b.rest_local_rot;
            self.local_scale[i] = b.rest_local_scale;
        }
    }

    /// Recomputes all world matrices and skinning palette (`world * inv_bind`).
    pub fn recompute_world(&mut self, actor: &ForgeActor) {
        let root_shift = Mat4::from_translation(Vec3::new(0.0, self.root_y_offset, 0.0));
        for (i, b) in actor.skeleton.bones.iter().enumerate() {
            let local = Mat4::from_scale_rotation_translation(
                self.local_scale[i],
                self.local_rot[i],
                self.local_pos[i],
            );
            let wm = match b.parent {
                Some(p) => self.world_mats[p] * local,
                None => root_shift * local,
            };
            self.world_mats[i] = wm;
            self.skin_mats[i] = wm * b.inv_bind_mat;
        }
    }

    /// Recomputes world and skinning matrices for `start_bone` and all its descendants
    /// (exploiting guaranteed topological ordering where parent index < child index).
    pub fn recompute_subtree(&mut self, actor: &ForgeActor, start_bone: usize) {
        let n = actor.skeleton.bones.len();
        if start_bone >= n {
            return;
        }
        let root_shift = Mat4::from_translation(Vec3::new(0.0, self.root_y_offset, 0.0));
        let mut dirty = vec![false; n];
        dirty[start_bone] = true;
        for i in start_bone..n {
            let b = &actor.skeleton.bones[i];
            let is_dirty = dirty[i] || b.parent.is_some_and(|p| dirty[p]);
            if !is_dirty {
                continue;
            }
            dirty[i] = true;
            let local = Mat4::from_scale_rotation_translation(
                self.local_scale[i],
                self.local_rot[i],
                self.local_pos[i],
            );
            let wm = match b.parent {
                Some(p) => self.world_mats[p] * local,
                None => root_shift * local,
            };
            self.world_mats[i] = wm;
            self.skin_mats[i] = wm * b.inv_bind_mat;
        }
    }

    pub fn world_pos(&self, bone_idx: usize) -> Vec3 {
        self.world_mats[bone_idx].col(3).truncate()
    }

    pub fn world_rot(&self, bone_idx: usize) -> Quat {
        // CE-04 fix: guard against zero-scale matrices where glam::Mat4::to_scale_rotation_translation returns NaN!
        let m = self.world_mats[bone_idx];
        let x_len = m.x_axis.truncate().length();
        let y_len = m.y_axis.truncate().length();
        let z_len = m.z_axis.truncate().length();
        if x_len > 1e-6 && y_len > 1e-6 && z_len > 1e-6 {
            let (_, r, _) = m.to_scale_rotation_translation();
            if r.is_finite() && r.length_squared() > 1e-8 {
                return r.normalize();
            }
        }
        let lr = self.local_rot[bone_idx];
        if lr.is_finite() && lr.length_squared() > 1e-8 {
            lr.normalize()
        } else {
            Quat::IDENTITY
        }
    }
}

/// Deformed vertex positions, normals & orthogonalized tangents for one submesh (output of morph + LBS skinning).
#[derive(Debug, Clone)]
pub struct DeformedSubMesh {
    pub positions: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    pub tangents: Vec<Vec4>,
    pub morphed_positions: Vec<Vec3>,
    pub morphed_normals: Vec<Vec3>,
}

impl DeformedSubMesh {
    pub fn from_submesh(sm: &SubMesh) -> Self {
        Self {
            positions: sm.base_positions.clone(),
            normals: sm.base_normals.clone(),
            tangents: sm.base_tangents.clone(),
            morphed_positions: sm.base_positions.clone(),
            morphed_normals: sm.base_normals.clone(),
        }
    }

    /// Applies 14 ergonomic paired blendshapes (`Cust_<Channel>_Min/Max`) + optional named weights.
    pub fn update_morphs(
        &mut self,
        sm: &SubMesh,
        body_enabled: bool,
        body_channels: &[f32; 14],
        extra_morph_weights: &[(usize, f32)],
    ) -> u32 {
        self.morphed_positions.copy_from_slice(&sm.base_positions);
        self.morphed_normals.copy_from_slice(&sm.base_normals);

        let mut non_finite_count = 0u32;
        if body_enabled && !sm.morph_targets.is_empty() {
            for (ci, ch_name) in BODY_CHANNEL_NAMES.iter().enumerate() {
                let val = body_channels[ci];
                if !val.is_finite() {
                    non_finite_count = non_finite_count.saturating_add(1);
                    continue;
                }
                if val.abs() < 1e-4 {
                    continue;
                }
                let target_suffix = if val > 0.0 {
                    format!("Cust_{ch_name}_Max")
                } else {
                    format!("Cust_{ch_name}_Min")
                };
                let w = val.abs();
                if let Some(mt) = sm.morph_targets.iter().find(|m| m.name == target_suffix) {
                    for d in &mt.deltas {
                        let vi = d.vertex_index as usize;
                        if vi >= self.morphed_positions.len() {
                            continue;
                        }
                        if d.delta_pos.is_finite() && d.delta_normal.is_finite() {
                            self.morphed_positions[vi] += d.delta_pos * w;
                            self.morphed_normals[vi] += d.delta_normal * w;
                        } else {
                            non_finite_count = non_finite_count.saturating_add(1);
                        }
                    }
                }
            }
        }

        for &(morph_idx, weight) in extra_morph_weights {
            if !weight.is_finite() {
                non_finite_count = non_finite_count.saturating_add(1);
                continue;
            }
            if weight.abs() < 1e-4 {
                continue;
            }
            if let Some(mt) = sm.morph_targets.get(morph_idx) {
                for d in &mt.deltas {
                    let vi = d.vertex_index as usize;
                    if vi >= self.morphed_positions.len() {
                        continue;
                    }
                    if d.delta_pos.is_finite() && d.delta_normal.is_finite() {
                        self.morphed_positions[vi] += d.delta_pos * weight;
                        self.morphed_normals[vi] += d.delta_normal * weight;
                    } else {
                        non_finite_count = non_finite_count.saturating_add(1);
                    }
                }
            }
        }
        non_finite_count
    }

    /// Fast parallel CPU linear blend skinning (LBS) using `rayon` for positions, normals, AND tangents.
    /// Uses per-submesh `skin_inv_binds` when present so multi-skin glTF/VRM actors never overwrite shared joints.
    pub fn skin_parallel(
        &mut self,
        sm: &SubMesh,
        world_mats: &[Mat4],
        skin_mats: &[Mat4],
        root_y_offset: f32,
    ) {
        if !sm.is_skinned {
            let shift = Vec3::new(0.0, root_y_offset, 0.0);
            self.positions
                .par_iter_mut()
                .zip(self.morphed_positions.par_iter())
                .for_each(|(out_p, &p)| *out_p = p + shift);
            self.normals.copy_from_slice(&self.morphed_normals);
            self.tangents.copy_from_slice(&sm.base_tangents);
            return;
        }

        // M-10: Build per-submesh effective skinning palette if submesh specifies its own inverse bind matrices
        let local_palette: Option<Vec<Mat4>> = if sm.skin_inv_binds.is_empty() {
            None
        } else {
            let mut pal = skin_mats.to_vec();
            for (&joint_idx, &ibm) in &sm.skin_inv_binds {
                let ji = joint_idx as usize;
                if ji < world_mats.len() && ji < pal.len() {
                    pal[ji] = world_mats[ji] * ibm;
                }
            }
            Some(pal)
        };
        let eff_mats: &[Mat4] = local_palette.as_deref().unwrap_or(skin_mats);

        self.positions
            .par_iter_mut()
            .zip(self.normals.par_iter_mut())
            .zip(self.tangents.par_iter_mut())
            .enumerate()
            .for_each(|(vi, ((out_p, out_n), out_t))| {
                let mp = self.morphed_positions[vi];
                let mn = self.morphed_normals[vi];
                let mt = sm.base_tangents[vi];
                let mt_xyz = mt.truncate();
                let j = sm.skin_joints[vi];
                let w = sm.skin_weights[vi];

                // Fast-path single-bone vertices (~50% of typical humanoid submeshes): skip 3 loop iterations!
                let (p, n, t) = if w[0] > 1e-6 && w[1] <= 1e-6 && w[2] <= 1e-6 && w[3] <= 1e-6 {
                    let m = eff_mats[j[0] as usize];
                    let wk = w[0];
                    (
                        m.transform_point3(mp) * wk,
                        m.transform_vector3(mn) * wk,
                        m.transform_vector3(mt_xyz) * wk,
                    )
                } else {
                    let mut p = Vec3::ZERO;
                    let mut n = Vec3::ZERO;
                    let mut t = Vec3::ZERO;
                    let mut w_sum = 0.0f32;
                    for k in 0..4 {
                        let wk = w[k];
                        if wk > 1e-6 {
                            let m = eff_mats[j[k] as usize];
                            p += m.transform_point3(mp) * wk;
                            n += m.transform_vector3(mn) * wk;
                            t += m.transform_vector3(mt_xyz) * wk;
                            w_sum += wk;
                        }
                    }
                    // M5-02: Zero-weight vertices preserve rest position + root_y_offset instead of collapsing to origin!
                    if w_sum <= 1e-6 {
                        *out_p = mp + Vec3::new(0.0, root_y_offset, 0.0);
                        *out_n = mn.normalize_or_zero();
                        *out_t = mt;
                        return;
                    }
                    (p, n, t)
                };
                *out_p = p;
                let nl = n.length_squared();
                let n_unit = if nl > 1e-8 { n / nl.sqrt() } else { Vec3::Y };
                *out_n = n_unit;

                // Gram-Schmidt re-orthogonalize tangent against skinned normal, preserving handedness w
                let t_ortho = t - n_unit * n_unit.dot(t);
                let tl = t_ortho.length_squared();
                let t_unit = if tl > 1e-8 {
                    t_ortho / tl.sqrt()
                } else {
                    let seed = if n_unit.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
                    n_unit.cross(seed).normalize_or_zero()
                };
                *out_t = Vec4::new(t_unit.x, t_unit.y, t_unit.z, mt.w);
            });
    }
}

/// Computes the 5 soft-tissue region mass scales (`breast, butt, belly, thigh, arm`) from the 14 body sliders.
pub fn compute_region_mass_scales(body_enabled: bool, channels: &[f32; 14]) -> [f32; 5] {
    if !body_enabled {
        return [1.0; 5];
    }
    [
        (1.0 + 0.35 * channels[0]).clamp(0.6, 1.6),
        (1.0 + 0.30 * channels[7]).clamp(0.6, 1.6),
        (1.0 + 0.25 * channels[5]).clamp(0.6, 1.6),
        (1.0 + 0.22 * channels[10]).clamp(0.6, 1.6),
        1.0,
    ]
}
