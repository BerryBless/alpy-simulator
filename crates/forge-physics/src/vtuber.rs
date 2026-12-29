//! Real-Time VTuber Expression, 5-Vowel Lip-Sync, Natural Blink & Gaze Solver
//! (`vtuber-studio-unity/Avatar.cs` + `Choreography.cs` faithful Rust port).

use crate::pose::PoseBuffer;
use forge_assets::ForgeActor;
use forge_core::VtuberState;
use glam::Quat;
use std::collections::HashMap;

/// 9 standard VTuber facial expressions matching `vtuber-studio-unity` (`Avatar.cs`).
pub const VTUBER_EXPRESSION_NAMES: [&str; 9] = [
    "neutral",
    "happy",
    "angry",
    "sad",
    "relaxed",
    "surprised",
    "Wink_L",
    "Wink_R",
    "Smug",
];

pub const VTUBER_EXPRESSION_LABELS_KO: [&str; 9] = [
    "기본",
    "행복",
    "화남",
    "슬픔",
    "편안함",
    "놀람",
    "왼쪽 윙크",
    "오른쪽 윙크",
    "자신만만",
];

/// 5 standard VRM 1.0 lip-sync vowel presets.
pub const VTUBER_VOWEL_NAMES: [&str; 5] = ["aa", "ih", "ou", "ee", "oh"];

/// Evaluates natural auto-talk vowel weight (`Choreography.cs` multi-harmonic speech envelope).
pub fn lip_vowel_weight(time_s: f32, vowel_idx: usize) -> f32 {
    let phase = time_s * 5.2 + vowel_idx as f32 * 1.37;
    let syll = (time_s * 3.1 + vowel_idx as f32 * 0.91).sin() * 0.5 + 0.5;
    let env = (phase.sin() * 0.5 + 0.5).powf(2.4);
    (env * syll * 0.95).clamp(0.0, 1.0)
}

/// Evaluates realistic periodic blink pulse (~every 3.4s, duration ~0.16s).
pub fn natural_blink_weight(time_s: f32) -> f32 {
    let period = 3.4_f32;
    let phase = (time_s + 2.3).rem_euclid(period);
    if phase < 0.16 {
        let u = phase / 0.16;
        (std::f32::consts::PI * u).sin().clamp(0.0, 1.0)
    } else {
        0.0
    }
}

#[derive(Debug, Clone, Default)]
pub struct VtuberOutput {
    /// Per-submesh list of `(morph_target_index, weight)` to blend onto the actor.
    pub per_submesh_morphs: Vec<Vec<(usize, f32)>>,
    /// Count of active morph target bindings whose morph target contains actual vertex deltas (`L-01`).
    pub active_morph_count: usize,
    /// Maximum vertex displacement caused by VTuber morphs (in mm).
    pub max_face_vertex_disp_mm: f32,
    /// Effective `"blink"` weight applied on this evaluation (0.0 when suppressed by `Wink_L`/`Wink_R`!).
    pub blink_weight_applied: f32,
    /// Non-finite check counter (`M-12`).
    pub nan_count: u32,
}

#[derive(Debug, Clone, Default)]
pub struct VtuberSolver {
    /// Lookup from lowercased expression name -> `(submesh_idx, morph_idx, scale)`.
    expr_map: HashMap<String, Vec<(usize, usize, f32)>>,
    left_eye_bone: Option<usize>,
    right_eye_bone: Option<usize>,
    has_gaze_morphs: bool,
    pub last_active_morphs: usize,
    pub last_face_vertex_disp_mm: f32,
    pub last_blink_weight: f32,
    pub last_nan_count: u32,
}

impl VtuberSolver {
    /// Returns true if ANY expression/vowel/blink morph bindings were found (VRM OR fallback non-VRM, `M-06`).
    pub fn has_any_morphs(&self) -> bool {
        !self.expr_map.is_empty()
    }

    pub fn bind(&mut self, actor: &ForgeActor) {
        *self = Self::default();
        if let Some(vrm) = actor.vrm_meta.as_ref() {
            for binding in &vrm.expressions {
                let key = binding.name.to_ascii_lowercase();
                self.expr_map.insert(key, binding.submesh_morphs.clone());
            }
            self.left_eye_bone = vrm.humanoid_bones.get("leftEye").copied();
            self.right_eye_bone = vrm.humanoid_bones.get("rightEye").copied();
            self.has_gaze_morphs = self.expr_map.contains_key("lookleft")
                || self.expr_map.contains_key("lookright")
                || self.expr_map.contains_key("lookup")
                || self.expr_map.contains_key("lookdown");
        }
        // Fallback: direct morph target name scan on non-VRM actors (e.g. Alet / custom GLB)
        if self.expr_map.is_empty() {
            for (si, sm) in actor.submeshes.iter().enumerate() {
                for (mi, mt) in sm.morph_targets.iter().enumerate() {
                    if mt.deltas.is_empty() {
                        continue;
                    }
                    let key = mt.name.to_ascii_lowercase();
                    self.expr_map
                        .entry(key)
                        .or_default()
                        .push((si, mi, 1.0));
                }
            }
        }
        // Synthesize `Wink_L`, `Wink_R`, and `Smug` from standard VRM expressions if not natively defined!
        if !self.expr_map.contains_key("wink_l") {
            let mut v = Vec::new();
            if let Some(bl) = self.expr_map.get("blinkleft") {
                v.extend(bl.iter().copied());
            }
            if let Some(hp) = self.expr_map.get("happy") {
                v.extend(hp.iter().map(|&(s, m, k)| (s, m, k * 0.45)));
            }
            if !v.is_empty() {
                self.expr_map.insert("wink_l".into(), v);
            }
        }
        if !self.expr_map.contains_key("wink_r") {
            let mut v = Vec::new();
            if let Some(br) = self.expr_map.get("blinkright") {
                v.extend(br.iter().copied());
            }
            if let Some(hp) = self.expr_map.get("happy") {
                v.extend(hp.iter().map(|&(s, m, k)| (s, m, k * 0.45)));
            }
            if !v.is_empty() {
                self.expr_map.insert("wink_r".into(), v);
            }
        }
        if !self.expr_map.contains_key("smug") {
            let mut v = Vec::new();
            if let Some(hp) = self.expr_map.get("happy") {
                v.extend(hp.iter().map(|&(s, m, k)| (s, m, k * 0.55)));
            }
            if let Some(rl) = self.expr_map.get("relaxed") {
                v.extend(rl.iter().map(|&(s, m, k)| (s, m, k * 0.35)));
            }
            if !v.is_empty() {
                self.expr_map.insert("smug".into(), v);
            }
        }
    }

    /// Evaluates active per-submesh morph weights from `VtuberState` and `time_s`, counting ONLY
    /// morph targets with real non-empty vertex deltas (`L-01`).
    pub fn evaluate_morphs(
        &mut self,
        actor: &ForgeActor,
        state: &VtuberState,
        time_s: f32,
    ) -> VtuberOutput {
        let n_sub = actor.submeshes.len();
        let mut accum: Vec<HashMap<usize, f32>> = vec![HashMap::new(); n_sub];
        let mut nan_count = 0u32;

        let mut add_expr = |name_lower: &str, w: f32| {
            if !w.is_finite() {
                nan_count = nan_count.saturating_add(1);
                return;
            }
            if w <= 1e-4 {
                return;
            }
            if let Some(list) = self.expr_map.get(name_lower) {
                for &(si, mi, scale) in list {
                    if si < n_sub {
                        // L-01: Ignore zero-delta stub morph targets so active count is exact!
                        if let Some(mt) = actor.submeshes[si].morph_targets.get(mi)
                            && !mt.deltas.is_empty()
                        {
                            let cur = accum[si].entry(mi).or_insert(0.0);
                            *cur = (*cur + w * scale).clamp(0.0, 1.0);
                        }
                    }
                }
            }
        };

        let expr_low = state.expression.trim().to_ascii_lowercase();
        let expr_w = state.expr_strength.clamp(0.0, 1.0);
        let is_wink = expr_low == "wink_l" || expr_low == "wink_r";
        if !expr_low.is_empty() && expr_low != "neutral" {
            add_expr(&expr_low, expr_w);
        }

        // 5-Vowel Lip-Sync: manual vowel overrides auto-talk waveform
        let lip_vol = state.lip_volume.clamp(0.0, 1.5);
        if let Some(vi) = state.vowel_index
            && (vi as usize) < VTUBER_VOWEL_NAMES.len()
        {
            add_expr(
                VTUBER_VOWEL_NAMES[vi as usize],
                (0.92 * lip_vol).clamp(0.0, 1.0),
            );
        } else if state.vowel_auto {
            for (i, &vname) in VTUBER_VOWEL_NAMES.iter().enumerate() {
                add_expr(vname, (lip_vowel_weight(time_s, i) * lip_vol).clamp(0.0, 1.0));
            }
        }

        // Natural blink suppressed during Wink_L / Wink_R (exact Avatar.cs rule!)
        let blink_w = if state.auto_blink && !is_wink {
            natural_blink_weight(time_s)
        } else {
            0.0
        };
        if blink_w > 1e-4 {
            add_expr("blink", blink_w);
        }

        // Morph-based gaze (`lookLeft`/`lookRight`/`lookUp`/`lookDown`)
        let gx = state.gaze_xy[0].clamp(-1.0, 1.0);
        let gy = state.gaze_xy[1].clamp(-1.0, 1.0);
        if gx > 0.0 {
            add_expr("lookright", gx);
        } else if gx < 0.0 {
            add_expr("lookleft", -gx);
        }
        if gy > 0.0 {
            add_expr("lookup", gy);
        } else if gy < 0.0 {
            add_expr("lookdown", -gy);
        }

        // Measure exact maximum vertex displacement produced by these VTuber morphs (in mm)!
        let mut active_morph_count = 0usize;
        let mut max_disp_m = 0.0f32;
        let mut per_submesh_morphs = Vec::with_capacity(n_sub);

        for (si, map) in accum.into_iter().enumerate() {
            let mut pairs: Vec<(usize, f32)> = map.into_iter().filter(|&(_, w)| w > 1e-4).collect();
            pairs.sort_by_key(|&(mi, _)| mi);
            active_morph_count += pairs.len();

            if !pairs.is_empty() && si < actor.submeshes.len() {
                let sm = &actor.submeshes[si];
                let mut vert_deltas: HashMap<u32, glam::Vec3> = HashMap::new();
                for &(mi, w) in &pairs {
                    if let Some(mt) = sm.morph_targets.get(mi) {
                        for d in &mt.deltas {
                            if !d.delta_pos.is_finite() {
                                nan_count = nan_count.saturating_add(1);
                                continue;
                            }
                            *vert_deltas.entry(d.vertex_index).or_insert(glam::Vec3::ZERO) +=
                                d.delta_pos * w;
                        }
                    }
                }
                for delta in vert_deltas.values() {
                    let len = delta.length();
                    if len.is_finite() && len > max_disp_m {
                        max_disp_m = len;
                    } else if !len.is_finite() {
                        nan_count = nan_count.saturating_add(1);
                    }
                }
            }
            per_submesh_morphs.push(pairs);
        }

        self.last_active_morphs = active_morph_count;
        self.last_face_vertex_disp_mm = max_disp_m * 1000.0;
        self.last_blink_weight = blink_w;
        self.last_nan_count = nan_count;

        VtuberOutput {
            per_submesh_morphs,
            active_morph_count,
            max_face_vertex_disp_mm: self.last_face_vertex_disp_mm,
            blink_weight_applied: blink_w,
            nan_count,
        }
    }

    /// Applies eye-bone gaze rotation (when gaze morph targets are absent) AND — ONLY when
    /// `allow_portrait_arm_relax == true` (`H-04`: no external motion, no weapon prop, no user
    /// bone overrides!) — relaxes stiff VRM T-pose arms into a natural portrait A-pose.
    pub fn apply_eye_bone_gaze(
        &self,
        actor: &ForgeActor,
        pose: &mut PoseBuffer,
        state: &VtuberState,
        allow_portrait_arm_relax: bool,
    ) {
        let vtuber_active = (!state.expression.eq_ignore_ascii_case("neutral")
            && !state.expression.trim().is_empty())
            || state.vowel_auto
            || state.vowel_index.is_some()
            || state.gaze_xy[0].abs() > 1e-4
            || state.gaze_xy[1].abs() > 1e-4;
        if allow_portrait_arm_relax
            && vtuber_active
            && let Some(vrm) = actor.vrm_meta.as_ref()
        {
            // Axis-independent world-space arm relaxation from stiff T-pose into natural VTuber A-pose!
            pose.recompute_world(actor);
            for (u_name, l_name, want_world_dir) in [
                (
                    "leftUpperArm",
                    "leftLowerArm",
                    glam::Vec3::new(0.46, -0.88, 0.10).normalize(),
                ),
                (
                    "rightUpperArm",
                    "rightLowerArm",
                    glam::Vec3::new(-0.46, -0.88, 0.10).normalize(),
                ),
            ] {
                if let (Some(&u_bi), Some(&l_bi)) = (
                    vrm.humanoid_bones.get(u_name),
                    vrm.humanoid_bones.get(l_name),
                ) && u_bi < pose.local_rot.len()
                    && l_bi < pose.local_rot.len()
                {
                    let cur_dir =
                        (pose.world_pos(l_bi) - pose.world_pos(u_bi)).normalize_or_zero();
                    if cur_dir.length_squared() > 1e-6 {
                        let delta_w = Quat::from_rotation_arc(cur_dir, want_world_dir);
                        let parent_w_rot = actor.skeleton.bones[u_bi]
                            .parent
                            .map(|p| pose.world_rot(p))
                            .unwrap_or(Quat::IDENTITY);
                        let cur_w_rot = pose.world_rot(u_bi);
                        let new_local = (parent_w_rot.inverse() * delta_w * cur_w_rot).normalize();
                        if new_local.is_finite() {
                            pose.local_rot[u_bi] = new_local;
                        }
                    }
                }
            }
            pose.recompute_world(actor);
        }
        if self.has_gaze_morphs {
            return;
        }
        let gx = state.gaze_xy[0].clamp(-1.0, 1.0);
        let gy = state.gaze_xy[1].clamp(-1.0, 1.0);
        if gx.abs() < 1e-4 && gy.abs() < 1e-4 {
            return;
        }
        let q_gaze = Quat::from_euler(
            glam::EulerRot::YXZ,
            (gx * 12.0).to_radians(),
            (-gy * 8.0).to_radians(),
            0.0,
        );
        for eye_b in [self.left_eye_bone, self.right_eye_bone].into_iter().flatten() {
            if eye_b < pose.local_rot.len() {
                pose.local_rot[eye_b] = (pose.local_rot[eye_b] * q_gaze).normalize();
            }
        }
    }
}
