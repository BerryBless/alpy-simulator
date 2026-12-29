use crate::cosmetic_lod::CosmeticLodTier;
use crate::hair_sim::HairChainSolver;
use crate::ik_motion::MotionAndIKSolver;
use crate::nylon_snag::NylonSnagSolver;
use crate::pose::{DeformedSubMesh, PoseBuffer, compute_region_mass_scales};
use crate::retarget::{RetargetMetrics, evaluate_external_retarget};
use crate::silk_cloth::{DynamicRenderSurface, SilkClothSolver};
use crate::soft_tissue::SoftTissue240HzSolver;
use crate::vrm_spring::VrmSpringBoneSolver;
use crate::vtuber::VtuberSolver;
use forge_assets::{ExternalMotionClip, ForgeActor};
use forge_core::{
    ApplyEffects, FootContactMetrics, ForgeDocument, ForgeRanges, JumpTransitionMetrics,
    MotionClipId, TransientImpulse, VtuberState,
};
use glam::{Quat, Vec3};

/// Exact tick frequency divisible by 270 (TOTAL_FRAMES), 240 (physics Hz), 120 (cloth/hair Hz), 60 (FPS), and 100 (0.01s)!
const EXT_TICKS_PER_SEC: f64 = 2_160_000.0;

/// Master Simulation Pipeline unifying BodyMorph14 (Stage 10), MotionAndIK (Stage 20),
/// External Motion playback (`.bvh`/`.anim`), SoftTissue240Hz (Stage 30),
/// Hair120Hz + VRM1 SpringBone (Stage 32/34), Silk/Garter XPBD (Stage 36),
/// Nylon PBD Snag & 180Hz SkinDent (Stage 38), and parallel LBS skinning!
pub struct SimulationEngine {
    pub actor: ForgeActor,
    pub pose: PoseBuffer,
    pub deformed: Vec<DeformedSubMesh>,
    pub motion_ik: MotionAndIKSolver,
    pub soft_tissue: SoftTissue240HzSolver,
    pub hair_sim: HairChainSolver,
    pub vrm_spring: VrmSpringBoneSolver,
    pub silk_cloth: SilkClothSolver,
    pub nylon_snag: NylonSnagSolver,
    pub vtuber: VtuberSolver,
    pub retarget_metrics: RetargetMetrics,
    pub external_motion: Option<ExternalMotionClip>,
    /// Independent exact integer-tick external clip clock (`2_160_000` ticks/sec — exact multiple of 270, 240, 120, 60, 100; M5-01 + M7-04)!
    pub external_ticks: u64,
    pub external_time_s: f64,
    last_body_enabled: bool,
    last_body_channels: [f32; 14],
    last_vtuber: VtuberState,
    pub cached_squat_metrics: FootContactMetrics,
    pub cached_jump_metrics: JumpTransitionMetrics,
    pub sim_clock_s: f32,
    /// H01: Tracks whether the most recent persistent cloth-pin synchronization succeeded!
    pub last_pin_sync_ok: bool,
}

impl SimulationEngine {
    pub fn new(actor: ForgeActor, doc: &ForgeDocument) -> Self {
        let mut pose = PoseBuffer::from_actor(&actor);
        let mut deformed: Vec<DeformedSubMesh> = actor
            .submeshes
            .iter()
            .map(DeformedSubMesh::from_submesh)
            .collect();
        for (sm, def) in actor.submeshes.iter().zip(deformed.iter_mut()) {
            def.update_morphs(sm, doc.body.enabled, &doc.body.channels, &[]);
        }

        let mut motion_ik = MotionAndIKSolver::default();
        motion_ik.bind(&actor);
        if motion_ik.has_rig {
            motion_ik.calibrate_flat_sole(&actor, &mut pose, &deformed);
            pose.root_y_offset = motion_ik.calibrated_floor_shift_y;
            motion_ik.set_frame(doc.timeline.frame);
        } else {
            pose.root_y_offset = -actor.bounds_min.y;
            pose.recompute_world(&actor);
        }

        let mut soft_tissue = SoftTissue240HzSolver::default();
        soft_tissue.bind(&actor, &pose);

        let mut vrm_spring = VrmSpringBoneSolver::default();
        vrm_spring.bind(&actor, &pose);

        let mut hair_sim = HairChainSolver::default();
        hair_sim.bind(&actor, &pose, vrm_spring.owned_bones());

        // Skin once at rest pose so SilkClothSolver & NylonSnagSolver measure exact anatomical radii!
        for (sm, def) in actor.submeshes.iter().zip(deformed.iter_mut()) {
            def.skin_parallel(sm, &pose.world_mats, &pose.skin_mats, pose.root_y_offset);
        }
        let mut silk_cloth = SilkClothSolver::default();
        silk_cloth.bind(&actor, &pose, &deformed);

        let mut nylon_snag = NylonSnagSolver::default();
        nylon_snag.bind(&actor, &pose, &deformed);

        let mut vtuber = VtuberSolver::default();
        vtuber.bind(&actor);

        let mut engine = Self {
            actor,
            pose,
            deformed,
            motion_ik,
            soft_tissue,
            hair_sim,
            vrm_spring,
            silk_cloth,
            nylon_snag,
            vtuber,
            retarget_metrics: RetargetMetrics::default(),
            external_motion: None,
            external_ticks: 0,
            external_time_s: 0.0,
            last_body_enabled: doc.body.enabled,
            last_body_channels: doc.body.channels,
            last_vtuber: doc.vtuber.clone(),
            cached_squat_metrics: FootContactMetrics::default(),
            cached_jump_metrics: JumpTransitionMetrics::default(),
            sim_clock_s: 0.0,
            last_pin_sync_ok: true,
        };
        engine.refresh_morphs(doc);
        engine.evaluate_active_motion(doc);
        engine.soft_tissue.resync_to_pose(&engine.actor, &mut engine.pose);
        engine.hair_sim.resync_to_pose(&engine.pose);
        engine.vrm_spring.resync_to_pose(&engine.pose);
        engine.silk_cloth.resync_to_pose(&engine.pose, doc.cloth.garter_tension);
        engine.nylon_snag.resync_to_pose(&engine.pose);
        engine.last_pin_sync_ok = engine.sync_interactive_state_from_doc(doc);
        engine.skin_and_update_biomech();
        engine
    }

    /// H01: Synchronizes persistent document-backed Phase 2 authoring state (skin dent, nylon snags,
    /// cloth pin) deterministically into physics solvers so Undo/Redo & session loads match 1:1!
    /// Returns `true` if all persistent authoring constraints (including cloth pin) bound cleanly.
    pub fn sync_interactive_state_from_doc(&mut self, doc: &ForgeDocument) -> bool {
        self.nylon_snag.sync_from_doc(&doc.cloth);
        let ok = self.silk_cloth.sync_pin_from_doc(&self.pose, &doc.cloth);
        self.last_pin_sync_ok = ok;
        ok
    }

    /// M11: Computes the exact post-command `PoseBuffer` for a candidate `ForgeDocument` (and optional
    /// newly loaded external motion) WITHOUT mutating `self.pose`, preserving `root_y_offset` so
    /// `PinClothVertex` pre-commit validation inside `Batch([pose change, PinClothVertex])` matches
    /// the exact committed pose!
    pub fn preview_pose_for_doc(
        &mut self,
        doc: &ForgeDocument,
        pending_ext: Option<&Option<ExternalMotionClip>>,
    ) -> PoseBuffer {
        let mut pose = PoseBuffer::from_actor(&self.actor);
        pose.root_y_offset = self.pose.root_y_offset;
        let ext_clone: Option<ExternalMotionClip> = match pending_ext {
            Some(opt) => opt.clone(),
            None => self.external_motion.clone(),
        };
        let ext_time_s = if let Some(ext) = ext_clone.as_ref() {
            let dur_ticks = ((ext.duration_sec().max(1e-3) as f64) * EXT_TICKS_PER_SEC)
                .round()
                .max(1.0) as u64;
            let total_f = ForgeRanges::TOTAL_FRAMES.max(1) as u128;
            let ticks = ((doc.timeline.frame as u128 * dur_ticks as u128 + (total_f - 1)) / total_f)
                as u64
                % dur_ticks;
            ticks as f64 / EXT_TICKS_PER_SEC
        } else {
            0.0
        };
        let clip_time = MotionAndIKSolver::frame_to_clip_time(doc.timeline.frame);
        let saved_biomech = self.motion_ik.biomech.clone();
        let saved_retarget = self.retarget_metrics;
        self.evaluate_pose_into(doc, ext_clone.as_ref(), ext_time_s, clip_time, &mut pose);
        self.motion_ik.biomech = saved_biomech;
        self.retarget_metrics = saved_retarget;
        pose
    }

    pub fn phase2_nan_count(&self) -> u32 {
        self.hair_sim
            .nan_count
            .saturating_add(self.vrm_spring.nan_count)
            .saturating_add(self.silk_cloth.nan_count)
            .saturating_add(self.nylon_snag.nan_count)
    }

    pub fn collect_dynamic_surfaces(&self, doc: &ForgeDocument) -> Vec<DynamicRenderSurface> {
        let mut out = self.silk_cloth.build_render_surfaces(&doc.cloth);
        out.extend(self.nylon_snag.build_render_surfaces(&doc.cloth));
        out
    }

    pub fn set_external_motion(&mut self, clip: Option<ExternalMotionClip>) {
        self.external_motion = clip;
        self.external_ticks = 0;
        self.external_time_s = 0.0;
    }

    pub fn apply_effects(&mut self, doc: &ForgeDocument, fx: ApplyEffects) -> bool {
        let mut need_skin = false;
        let mut all_synced = true;
        if fx.body_changed || fx.vtuber_changed {
            self.refresh_morphs(doc);
            if fx.vtuber_changed {
                self.evaluate_active_motion(doc);
            }
            need_skin = true;
        }
        if fx.weapon_reload_requested && !fx.pose_discontinuity {
            self.evaluate_active_motion(doc);
            need_skin = true;
        }
        // IMPORTANT (M04): ALWAYS handle pose_discontinuity BEFORE injecting shockwaves,
        // so batching `SetClip + TriggerShockwave` preserves the shockwave impulse!
        if fx.pose_discontinuity {
            self.motion_ik.set_frame(doc.timeline.frame);
            if let Some(ext) = self.external_motion.as_ref() {
                let dur_ticks = ((ext.duration_sec().max(1e-3) as f64) * EXT_TICKS_PER_SEC)
                    .round()
                    .max(1.0) as u64;
                let total_f = ForgeRanges::TOTAL_FRAMES.max(1) as u128;
                // M7-04: Ceiling integer division guarantees `frame -> ticks -> frame` has zero under-truncation
                // so seeking to frame K and stepping +dt ALWAYS reaches the exact expected frame!
                self.external_ticks = ((doc.timeline.frame as u128 * dur_ticks as u128
                    + (total_f - 1))
                    / total_f) as u64
                    % dur_ticks;
                self.external_time_s = self.external_ticks as f64 / EXT_TICKS_PER_SEC;
            }
            self.evaluate_active_motion(doc);
            self.soft_tissue.resync_to_pose(&self.actor, &mut self.pose);
            self.hair_sim.resync_to_pose(&self.pose);
            self.vrm_spring.resync_to_pose(&self.pose);
            self.silk_cloth.resync_to_pose(&self.pose, doc.cloth.garter_tension);
            self.nylon_snag.resync_to_pose(&self.pose);
            need_skin = true;
        }
        if fx.cloth_interaction_changed || fx.pose_discontinuity {
            all_synced = self.sync_interactive_state_from_doc(doc);
        }
        // M01 + M04: Replay transient impulses in exact command order AND deliver HairWind to BOTH
        // `HairChainSolver` AND `VrmSpringBoneSolver` (so Cinder/Beacon VRM hair reacts to [T]!)
        for imp in &fx.impulses {
            match *imp {
                TransientImpulse::Shockwave { strength } => {
                    self.soft_tissue.inject_global_shockwave(strength);
                }
                TransientImpulse::HairWind { impulse } => {
                    let v = Vec3::from(impulse);
                    self.hair_sim.push_wind_impulse(v);
                    self.vrm_spring.push_wind_impulse(v);
                }
            }
        }
        // M05: Immediately re-skin vertices and refresh post-morph biomech whenever morphs OR pose changed!
        if need_skin {
            self.skin_and_update_biomech();
        }
        if need_skin || fx.cloth_interaction_changed {
            self.silk_cloth
                .project_against_skin(&self.pose, &self.actor, &self.deformed, doc.cloth.enabled);
            self.nylon_snag.conform_and_project_against_skin(
                &self.pose,
                &self.actor,
                &self.deformed,
                &doc.cloth,
            );
        }
        all_synced
    }

    /// Resolves Unity/FalseLedger/Mixamo/BVH/VRM humanoid bone names to the active actor's skeleton (M-03).
    pub fn resolve_motion_bone(&self, raw_name: &str) -> Option<usize> {
        let leaf = raw_name.rsplit('/').next().unwrap_or(raw_name).trim();
        if let Some(bi) = self.actor.skeleton.find(leaf) {
            return Some(bi);
        }
        // Case-insensitive exact match on skeleton bones
        let low = leaf.to_ascii_lowercase();
        let stripped = low
            .strip_prefix("mixamorig:")
            .or_else(|| low.strip_prefix("bip001 "))
            .or_else(|| low.strip_prefix("bip01 "))
            .unwrap_or(&low);

        // Canonical humanoid key -> (Alet rig name, VRM1 humanoid key)
        // M4-02: Consistent anatomical spine/chest/upperChest hierarchy across exact & alias lookups!
        let canonical: Option<(&str, &str)> = match stripped {
            "hips" | "pelvis" | "root" | "m_hips" => Some(("M_Hips", "hips")),
            "spine" | "m_spine1" | "m_spine2" => Some(("M_Spine2", "spine")),
            "spine1" | "chest" | "m_spine3" => Some(("M_Spine3", "chest")),
            "spine2" | "upperchest" | "m_spine4" => Some(("M_Spine4", "upperChest")),
            "neck" | "neck_01" | "m_neck" => Some(("M_Neck", "neck")),
            "head" | "m_head" => Some(("M_Head", "head")),
            "leftshoulder" | "l_clavicle" | "clavicle_l" => Some(("L_Clavicle", "leftShoulder")),
            "rightshoulder" | "r_clavicle" | "clavicle_r" => Some(("R_Clavicle", "rightShoulder")),
            "leftupperarm" | "leftarm" | "upperarm_l" | "l_upperarm" => {
                Some(("L_UpperArm", "leftUpperArm"))
            }
            "rightupperarm" | "rightarm" | "upperarm_r" | "r_upperarm" => {
                Some(("R_UpperArm", "rightUpperArm"))
            }
            "leftlowerarm" | "leftforearm" | "lowerarm_l" | "l_forearm" => {
                Some(("L_Forearm", "leftLowerArm"))
            }
            "rightlowerarm" | "rightforearm" | "lowerarm_r" | "r_forearm" => {
                Some(("R_Forearm", "rightLowerArm"))
            }
            "lefthand" | "hand_l" | "l_hand" => Some(("L_Hand", "leftHand")),
            "righthand" | "hand_r" | "r_hand" | "gun" => Some(("R_Hand", "rightHand")),
            "leftupperleg" | "leftupleg" | "thigh_l" | "l_thigh" => {
                Some(("L_Thigh", "leftUpperLeg"))
            }
            "rightupperleg" | "rightupleg" | "thigh_r" | "r_thigh" => {
                Some(("R_Thigh", "rightUpperLeg"))
            }
            "leftlowerleg" | "leftleg" | "calf_l" | "l_shin" => Some(("L_Shin", "leftLowerLeg")),
            "rightlowerleg" | "rightleg" | "calf_r" | "r_shin" => {
                Some(("R_Shin", "rightLowerLeg"))
            }
            "leftfoot" | "foot_l" | "l_foot" => Some(("L_Foot", "leftFoot")),
            "rightfoot" | "foot_r" | "r_foot" => Some(("R_Foot", "rightFoot")),
            "lefttoes" | "lefttoebase" | "l_toe" => Some(("L_Toe", "leftToes")),
            "righttoes" | "righttoebase" | "r_toe" => Some(("R_Toe", "rightToes")),
            _ => None,
        };

        if let Some((alet_name, vrm_name)) = canonical {
            if let Some(&bi) = self.motion_ik.bone_map.get(alet_name) {
                return Some(bi);
            }
            if let Some(bi) = self.actor.skeleton.find(alet_name) {
                return Some(bi);
            }
            if let Some(vrm) = self.actor.vrm_meta.as_ref() {
                if let Some(&bi) = vrm.humanoid_bones.get(vrm_name) {
                    return Some(bi);
                }
            }
        }

        self.actor
            .skeleton
            .bones
            .iter()
            .position(|b| b.name.eq_ignore_ascii_case(leaf))
    }

    fn apply_bone_overrides_into(&self, doc: &ForgeDocument, pose: &mut PoseBuffer) {
        // M-05: Apply user/AI bone overrides on ALL avatars and even when motion_enabled == false!
        for (bname, &euler_deg) in &doc.bone_overrides {
            if let Some(bi) = self.resolve_motion_bone(bname) {
                let q_ov = Quat::from_euler(
                    glam::EulerRot::YXZ,
                    euler_deg[1].to_radians(),
                    euler_deg[0].to_radians(),
                    euler_deg[2].to_radians(),
                );
                pose.local_rot[bi] = (pose.local_rot[bi] * q_ov).normalize();
            }
        }
    }

    fn evaluate_pose_into(
        &mut self,
        doc: &ForgeDocument,
        ext_opt: Option<&ExternalMotionClip>,
        ext_time_s: f64,
        clip_time: f32,
        pose: &mut PoseBuffer,
    ) {
        let allow_portrait_arm_relax = ext_opt.is_none()
            && !self.motion_ik.has_rig
            && doc.timeline.weapon_prop.is_none()
            && doc.bone_overrides.is_empty();

        if !doc.timeline.motion_enabled {
            pose.reset_to_rest(&self.actor);
            self.apply_bone_overrides_into(doc, pose);
            self.vtuber
                .apply_eye_bone_gaze(&self.actor, pose, &doc.vtuber, allow_portrait_arm_relax);
            pose.recompute_world(&self.actor);
            self.retarget_metrics =
                self.compute_builtin_weapon_socket(pose, doc.timeline.weapon_prop.as_deref());
            return;
        }
        if let Some(ext) = ext_opt {
            let dur = ext.duration_sec().max(1e-3) as f64;
            let t = ext_time_s.rem_euclid(dur) as f32;
            let use_flatfoot_base = self.motion_ik.has_rig;
            if use_flatfoot_base {
                let empty_ov = std::collections::BTreeMap::new();
                self.motion_ik.evaluate_pose_at(
                    &self.actor,
                    pose,
                    MotionClipId::IdleBreath,
                    0.0,
                    &empty_ov,
                );
            }
            let metrics = evaluate_external_retarget(
                &self.actor,
                pose,
                ext,
                t,
                doc.timeline.weapon_prop.as_deref(),
                use_flatfoot_base,
                |name| self.resolve_motion_bone(name),
            );
            self.retarget_metrics = metrics;
            self.apply_bone_overrides_into(doc, pose);
            // H-04: External motion active -> NEVER overwrite arms with portrait A-pose relaxation!
            self.vtuber
                .apply_eye_bone_gaze(&self.actor, pose, &doc.vtuber, false);
            pose.recompute_world(&self.actor);
            if let Some(w_kind) = doc.timeline.weapon_prop.as_deref() {
                let spec = crate::retarget::weapon_grip_spec(Some(w_kind));
                if !metrics.is_false_ledger_action
                    && let Some(rh) = self.resolve_motion_bone("rightHand")
                {
                    let rh_rot = pose.world_rot(rh);
                    let rh_pos = pose.world_pos(rh);
                    self.retarget_metrics.weapon_world_rot = rh_rot;
                    self.retarget_metrics.weapon_world_pos =
                        rh_pos - rh_rot * spec.right_grip_local;
                    self.retarget_metrics.weapon_active = true;
                }
                // H-01: Re-measure BOTH right & left hand grip errors against the ACTUAL weapon
                // grip points AFTER bone overrides are applied so overrides never leave stale errors!
                if self.retarget_metrics.weapon_active {
                    let wp = self.retarget_metrics.weapon_world_pos;
                    let wr = self.retarget_metrics.weapon_world_rot;
                    let actual_r = wp + wr * spec.right_grip_local;
                    let actual_l = wp + wr * spec.left_grip_local;
                    let r_err = self
                        .resolve_motion_bone("rightHand")
                        .map(|rh| pose.world_pos(rh).distance(actual_r) * 1000.0)
                        .unwrap_or(0.0);
                    let l_err = if self.retarget_metrics.left_hand_attached_to_grip {
                        self.resolve_motion_bone("leftHand")
                            .map(|lh| pose.world_pos(lh).distance(actual_l) * 1000.0)
                            .unwrap_or(0.0)
                    } else {
                        0.0
                    };
                    self.retarget_metrics.right_hand_grip_err_mm = r_err;
                    self.retarget_metrics.left_hand_grip_err_mm = l_err;
                    self.retarget_metrics.hand_grip_err_mm = r_err.max(l_err);
                }
            }
        } else if self.motion_ik.has_rig {
            let empty_ov = std::collections::BTreeMap::new();
            self.motion_ik.evaluate_pose_at(
                &self.actor,
                pose,
                doc.timeline.clip,
                clip_time,
                &empty_ov,
            );
            if !doc.bone_overrides.is_empty() {
                self.apply_bone_overrides_into(doc, pose);
            }
            self.vtuber
                .apply_eye_bone_gaze(&self.actor, pose, &doc.vtuber, false);
            pose.recompute_world(&self.actor);
            self.retarget_metrics =
                self.compute_builtin_weapon_socket(pose, doc.timeline.weapon_prop.as_deref());
        } else {
            pose.reset_to_rest(&self.actor);
            self.apply_bone_overrides_into(doc, pose);
            self.vtuber
                .apply_eye_bone_gaze(&self.actor, pose, &doc.vtuber, allow_portrait_arm_relax);
            pose.recompute_world(&self.actor);
            self.retarget_metrics =
                self.compute_builtin_weapon_socket(pose, doc.timeline.weapon_prop.as_deref());
        }
    }

    fn compute_builtin_weapon_socket(
        &self,
        pose: &PoseBuffer,
        weapon_name: Option<&str>,
    ) -> RetargetMetrics {
        let mut m = RetargetMetrics::default();
        if let Some(w_kind) = weapon_name
            && let Some(rh) = self.resolve_motion_bone("rightHand")
        {
            let r_grip = if w_kind.eq_ignore_ascii_case("Pistol") {
                Vec3::new(0.0, -0.055, -0.025)
            } else {
                Vec3::new(0.0, -0.04, -0.08)
            };
            let rh_rot = pose.world_rot(rh);
            let rh_pos = pose.world_pos(rh);
            m.weapon_world_rot = rh_rot;
            m.weapon_world_pos = rh_pos - rh_rot * r_grip;
            m.weapon_active = true;
            m.hand_grip_err_mm = 0.0;
        }
        m
    }

    fn evaluate_active_motion(&mut self, doc: &ForgeDocument) {
        let ext_clone = self.external_motion.clone();
        let ext_time = self.external_time_s;
        let clip_time = self.motion_ik.clip_time;
        let mut pose = std::mem::replace(&mut self.pose, PoseBuffer::from_actor(&self.actor));
        self.evaluate_pose_into(doc, ext_clone.as_ref(), ext_time, clip_time, &mut pose);
        self.pose = pose;
    }

    fn refresh_morphs(&mut self, doc: &ForgeDocument) {
        self.last_body_enabled = doc.body.enabled;
        self.last_body_channels = doc.body.channels;
        self.last_vtuber = doc.vtuber.clone();
        let vt_out = self
            .vtuber
            .evaluate_morphs(&self.actor, &doc.vtuber, self.sim_clock_s);
        let mut morph_nans = 0u32;
        for (si, (sm, def)) in self
            .actor
            .submeshes
            .iter()
            .zip(self.deformed.iter_mut())
            .enumerate()
        {
            let extra = vt_out
                .per_submesh_morphs
                .get(si)
                .map(|v| v.as_slice())
                .unwrap_or(&[]);
            morph_nans = morph_nans
                .saturating_add(def.update_morphs(sm, doc.body.enabled, &doc.body.channels, extra));
        }
        if morph_nans > 0 {
            self.vtuber.last_nan_count = self.vtuber.last_nan_count.saturating_add(morph_nans);
        }
    }

    /// Cleanly resyncs all cosmetic secondary-motion solvers (soft tissue, hair, VRM spring,
    /// silk cloth, nylon stocking) to the current evaluated skeletal pose with zero residual velocity.
    /// Used on teleport / network reconciliation snaps and when waking from `CosmeticLodTier::Culled`.
    pub fn resync_cosmetic_solvers(&mut self, doc: &ForgeDocument) {
        self.evaluate_active_motion(doc);
        self.soft_tissue.resync_to_pose(&self.actor, &mut self.pose);
        self.hair_sim.resync_to_pose(&self.pose);
        self.vrm_spring.resync_to_pose(&self.pose);
        self.silk_cloth
            .resync_to_pose(&self.pose, doc.cloth.garter_tension);
        self.nylon_snag.resync_to_pose(&self.pose);
        self.sync_interactive_state_from_doc(doc);
    }

    fn step_motion_stage(&mut self, doc: &mut ForgeDocument, dt: f32) {
        // Stage 20: Motion & 2-Bone Barefoot IK (or loaded external .bvh/.anim clip)
        if doc.timeline.motion_enabled {
            if let Some(ext) = self.external_motion.as_ref() {
                // M-04 + M4-14 + M5-01 + M7-04: Exact 2,160,000 ticks/sec integer clock (exact multiple of 270, 240, 120, 60, 100!)
                let dur_ticks = ((ext.duration_sec().max(1e-3) as f64) * EXT_TICKS_PER_SEC)
                    .round()
                    .max(1.0) as u64;
                if !doc.timeline.paused {
                    let step_dt = dt.clamp(0.0, ForgeRanges::MAX_STEP_DT) as f64
                        * doc
                            .timeline
                            .time_scale
                            .clamp(ForgeRanges::MIN_TIME_SCALE, ForgeRanges::MAX_TIME_SCALE)
                            as f64;
                    let dt_ticks = (step_dt * EXT_TICKS_PER_SEC).round().max(0.0) as u64;
                    self.external_ticks = self.external_ticks.saturating_add(dt_ticks) % dur_ticks;
                    self.external_time_s = self.external_ticks as f64 / EXT_TICKS_PER_SEC;
                    doc.timeline.frame = ((self.external_ticks as u128
                        * ForgeRanges::TOTAL_FRAMES as u128)
                        / dur_ticks as u128) as u32
                        % ForgeRanges::TOTAL_FRAMES;
                }
                self.evaluate_active_motion(doc);
            } else if self.motion_ik.has_rig {
                if !doc.timeline.paused {
                    if let Some(strength) = self.motion_ik.step_time(
                        dt,
                        doc.timeline.clip,
                        doc.timeline.time_scale,
                        doc.timeline.paused,
                    ) {
                        self.soft_tissue.inject_global_shockwave(strength);
                    }
                    doc.timeline.frame = self.motion_ik.current_frame();
                }
                self.evaluate_active_motion(doc);
            } else {
                self.evaluate_active_motion(doc);
            }
        } else {
            self.evaluate_active_motion(doc);
        }
    }

    /// Runs one deterministic simulation frame (Stage 10 -> Stage 20 -> Stage 30 -> Parallel Skinning -> Biomech).
    pub fn step(&mut self, doc: &mut ForgeDocument, dt: f32) {
        // M-06: Trigger live VTuber blink & auto-vowel refresh whenever ANY morph targets are bound
        // (both VRM1 avatars AND fallback non-VRM actors with facial morph targets)!
        let vtuber_animated = !doc.timeline.paused
            && (doc.vtuber.vowel_auto || doc.vtuber.auto_blink)
            && self.vtuber.has_any_morphs();
        if doc.body.enabled != self.last_body_enabled
            || doc.body.channels != self.last_body_channels
            || doc.vtuber != self.last_vtuber
            || vtuber_animated
        {
            self.refresh_morphs(doc);
        }

        self.step_motion_stage(doc, dt);

        // Stage 30: 240 Hz Coupled Hyperelastic Soft Tissue
        let mass_scales = compute_region_mass_scales(doc.body.enabled, &doc.body.channels);
        self.soft_tissue.step_and_writeback(
            &self.actor,
            &mut self.pose,
            &doc.soft_tissue,
            &mass_scales,
            dt,
            doc.timeline.time_scale,
            doc.timeline.paused,
        );

        // Stage 32: 120 Hz Hair Strand Chains (`HairCore.cs` + `HairRig.cs`)
        self.hair_sim.step_and_writeback(
            &self.actor,
            &mut self.pose,
            &doc.hair,
            dt,
            doc.timeline.time_scale,
            doc.timeline.paused,
        );

        // Stage 34: 120 Hz Official `VRMC_springBone` Verlet Solver (`SpringClock.cs`)
        self.vrm_spring.step_and_writeback(
            &self.actor,
            &mut self.pose,
            &doc.hair,
            Vec3::ZERO,
            dt,
            doc.timeline.time_scale,
            doc.timeline.paused,
        );

        // Parallel LBS Vertex Skinning + Exact Post-Morph/Post-Skinning CoM & Ground Contact Telemetry
        // BEFORE Stage 36/38 so SilkClothSolver & NylonSnagSolver project against the EXACT live deformed skin!
        self.skin_and_update_biomech();

        // Stage 36: 120 Hz Serial Gauss-Seidel XPBD Silk & Garter (`Relax.cpp` + `Dynamics.cs`)
        self.silk_cloth.step(
            &self.pose,
            &doc.cloth,
            &doc.hair,
            dt,
            doc.timeline.time_scale,
            doc.timeline.paused,
        );
        self.silk_cloth
            .project_against_skin(&self.pose, &self.actor, &self.deformed, doc.cloth.enabled);

        // Stage 38: 180 Hz PBD Nylon Stocking + Mexican-Hat Skin Indentation (`BeaconCloth.cpp` + `Nylon.cs`)
        self.nylon_snag.step(
            &self.pose,
            &doc.cloth,
            dt,
            doc.timeline.time_scale,
            doc.timeline.paused,
        );
        self.nylon_snag.conform_and_project_against_skin(
            &self.pose,
            &self.actor,
            &self.deformed,
            &doc.cloth,
        );

        if !doc.timeline.paused {
            self.sim_clock_s += dt.clamp(0.0, ForgeRanges::MAX_STEP_DT) * doc.timeline.time_scale;
        }
    }

    /// Multi-character LOD-aware cosmetic physics step used by `CosmeticCrowdWorld` for
    /// Hero + 10-20 nearby characters (and MO -> MMO scaling).
    /// - `Hero`: 1:1 identical to `step()` (full 240Hz SoftTissue + 120Hz Hair/VRM/Silk + Skin Projection + 180Hz Nylon/SkinDent).
    /// - `Near`: Full SoftTissue + Hair/VRM + 120Hz Silk XPBD (capsule collisions every frame, staggered triangle skin projection every `near_skin_project_interval` frames); skips 180Hz Nylon/SkinDent and biomech sole scans.
    /// - `Mid`: Staggered half-rate (30Hz) Motion + SoftTissue + Hair/VRM SpringBone; skips Silk XPBD, NylonSnag, and CPU vertex skinning (GPU skinning palette remains updated).
    /// - `Culled`: Zero cosmetic physics work; advances clock only.
    pub fn step_with_lod(
        &mut self,
        doc: &mut ForgeDocument,
        dt: f32,
        tier: CosmeticLodTier,
        frame_index: u64,
        slot_index: usize,
        near_skin_project_interval: u64,
    ) {
        match tier {
            CosmeticLodTier::Hero => {
                self.step(doc, dt);
            }
            CosmeticLodTier::Near => {
                if doc.body.enabled != self.last_body_enabled
                    || doc.body.channels != self.last_body_channels
                    || doc.vtuber != self.last_vtuber
                {
                    self.refresh_morphs(doc);
                }

                self.step_motion_stage(doc, dt);

                let mass_scales = compute_region_mass_scales(doc.body.enabled, &doc.body.channels);
                self.soft_tissue.step_and_writeback(
                    &self.actor,
                    &mut self.pose,
                    &doc.soft_tissue,
                    &mass_scales,
                    dt,
                    doc.timeline.time_scale,
                    doc.timeline.paused,
                );
                self.hair_sim.step_and_writeback(
                    &self.actor,
                    &mut self.pose,
                    &doc.hair,
                    dt,
                    doc.timeline.time_scale,
                    doc.timeline.paused,
                );
                self.vrm_spring.step_and_writeback(
                    &self.actor,
                    &mut self.pose,
                    &doc.hair,
                    Vec3::ZERO,
                    dt,
                    doc.timeline.time_scale,
                    doc.timeline.paused,
                );

                self.silk_cloth.step(
                    &self.pose,
                    &doc.cloth,
                    &doc.hair,
                    dt,
                    doc.timeline.time_scale,
                    doc.timeline.paused,
                );

                if doc.cloth.enabled
                    && near_skin_project_interval > 0
                    && (frame_index + slot_index as u64) % near_skin_project_interval == 0
                {
                    self.skin_all();
                    self.silk_cloth
                        .project_against_skin(&self.pose, &self.actor, &self.deformed, true);
                }

                if !doc.timeline.paused {
                    self.sim_clock_s +=
                        dt.clamp(0.0, ForgeRanges::MAX_STEP_DT) * doc.timeline.time_scale;
                }
            }
            CosmeticLodTier::Mid => {
                if (frame_index + slot_index as u64) % 2 == 0 {
                    let eff_dt = (dt * 2.0).clamp(0.0, ForgeRanges::MAX_STEP_DT);
                    self.step_motion_stage(doc, eff_dt);

                    let mass_scales =
                        compute_region_mass_scales(doc.body.enabled, &doc.body.channels);
                    self.soft_tissue.step_and_writeback(
                        &self.actor,
                        &mut self.pose,
                        &doc.soft_tissue,
                        &mass_scales,
                        eff_dt,
                        doc.timeline.time_scale,
                        doc.timeline.paused,
                    );
                    self.hair_sim.step_and_writeback(
                        &self.actor,
                        &mut self.pose,
                        &doc.hair,
                        eff_dt,
                        doc.timeline.time_scale,
                        doc.timeline.paused,
                    );
                    self.vrm_spring.step_and_writeback(
                        &self.actor,
                        &mut self.pose,
                        &doc.hair,
                        Vec3::ZERO,
                        eff_dt,
                        doc.timeline.time_scale,
                        doc.timeline.paused,
                    );
                }
                if !doc.timeline.paused {
                    self.sim_clock_s +=
                        dt.clamp(0.0, ForgeRanges::MAX_STEP_DT) * doc.timeline.time_scale;
                }
            }
            CosmeticLodTier::Culled => {
                if !doc.timeline.paused {
                    self.sim_clock_s +=
                        dt.clamp(0.0, ForgeRanges::MAX_STEP_DT) * doc.timeline.time_scale;
                }
            }
        }
    }

    pub fn skin_all(&mut self) {
        let world_mats = &self.pose.world_mats;
        let skin_mats = &self.pose.skin_mats;
        let root_y = self.pose.root_y_offset;
        for (sm, def) in self.actor.submeshes.iter().zip(self.deformed.iter_mut()) {
            def.skin_parallel(sm, world_mats, skin_mats, root_y);
        }
    }

    pub fn skin_and_update_biomech(&mut self) {
        self.skin_all();
        // M-06 & M-07: ALWAYS refresh CoM, grounding, airborne flag & support polygon from actual deformed vertices!
        self.motion_ik
            .update_biomech_telemetry(&self.actor, &self.pose, Some(&self.deformed));

        // M-04: Measure REAL skinned heel/metatarsal/toe sole clearance, penetration & horizontal slip
        // for external retargeting on calibrated actors (respecting airborne kicking feet)!
        if self.external_motion.is_some() && self.motion_ik.has_rig {
            let s = self
                .motion_ik
                .sample_foot_soles(&self.actor, &self.pose, &self.deformed);
            if s.valid {
                let mut clr_mm = 0.0f32;
                let mut pen_mm = 0.0f32;
                let mut slip_mm = 0.0f32;
                let mut any_support = false;
                if !self.retarget_metrics.left_foot_airborne {
                    any_support = true;
                    clr_mm = clr_mm
                        .max(s.left_heel_y.max(0.0) * 1000.0)
                        .max(s.left_meta_y.max(0.0) * 1000.0)
                        .max(s.left_toe_y.max(0.0) * 1000.0);
                    pen_mm = pen_mm
                        .max((-s.left_heel_y).max(0.0) * 1000.0)
                        .max((-s.left_meta_y).max(0.0) * 1000.0)
                        .max((-s.left_toe_y).max(0.0) * 1000.0);
                    slip_mm = slip_mm
                        .max(
                            s.left_heel_xz
                                .distance(self.motion_ik.planted_left_heel_xz)
                                * 1000.0,
                        )
                        .max(
                            s.left_meta_xz
                                .distance(self.motion_ik.planted_left_meta_xz)
                                * 1000.0,
                        );
                }
                if !self.retarget_metrics.right_foot_airborne {
                    any_support = true;
                    clr_mm = clr_mm
                        .max(s.right_heel_y.max(0.0) * 1000.0)
                        .max(s.right_meta_y.max(0.0) * 1000.0)
                        .max(s.right_toe_y.max(0.0) * 1000.0);
                    pen_mm = pen_mm
                        .max((-s.right_heel_y).max(0.0) * 1000.0)
                        .max((-s.right_meta_y).max(0.0) * 1000.0)
                        .max((-s.right_toe_y).max(0.0) * 1000.0);
                    slip_mm = slip_mm
                        .max(
                            s.right_heel_xz
                                .distance(self.motion_ik.planted_right_heel_xz)
                                * 1000.0,
                        )
                        .max(
                            s.right_meta_xz
                                .distance(self.motion_ik.planted_right_meta_xz)
                                * 1000.0,
                        );
                }
                if any_support {
                    self.retarget_metrics.foot_measured = true;
                    self.retarget_metrics.foot_floor_err_mm = clr_mm;
                    self.retarget_metrics.foot_penetration_mm = pen_mm;
                    self.retarget_metrics.foot_slip_mm = slip_mm;
                }
            }
        }
    }

    /// M-12: Aggregates non-finite counts across ALL Phase 3 subsystems (ALL retarget scalar/transform
    /// metrics, VTuber morphs/displacement, ALL pose world matrices, ALL deformed mesh vertices/normals,
    /// and coupled soft-tissue/hair/cloth solvers).
    pub fn phase3_nan_count(&self) -> u32 {
        let rm = &self.retarget_metrics;
        let mut n = rm
            .nan_count
            .saturating_add(self.vtuber.last_nan_count)
            .saturating_add(self.soft_tissue.telemetry.nan_count)
            .saturating_add(self.phase2_nan_count());
        let scalars = [
            rm.right_hand_grip_err_mm,
            rm.left_hand_grip_err_mm,
            rm.hand_grip_err_mm,
            rm.foot_floor_err_mm,
            rm.foot_penetration_mm,
            rm.foot_slip_mm,
            self.vtuber.last_face_vertex_disp_mm,
        ];
        for v in scalars {
            if !v.is_finite() {
                n = n.saturating_add(1);
            }
        }
        if !rm.weapon_world_pos.is_finite() {
            n = n.saturating_add(1);
        }
        if !rm.weapon_world_rot.is_finite() {
            n = n.saturating_add(1);
        }
        // M-12: Count EVERY non-finite world matrix, skinning matrix, and deformed vertex/normal without early break!
        for m in &self.pose.world_mats {
            if !m.is_finite() {
                n = n.saturating_add(1);
            }
        }
        for m in &self.pose.skin_mats {
            if !m.is_finite() {
                n = n.saturating_add(1);
            }
        }
        for def in &self.deformed {
            for p in &def.positions {
                if !p.is_finite() {
                    n = n.saturating_add(1);
                }
            }
            for nr in &def.normals {
                if !nr.is_finite() {
                    n = n.saturating_add(1);
                }
            }
        }
        n
    }

    pub fn run_full_biomech_verification(&mut self) -> (FootContactMetrics, JumpTransitionMetrics) {
        let squat = self.motion_ik.measure_planted_clip_full_cycle(
            &self.actor,
            &mut self.pose,
            &self.deformed,
            MotionClipId::DeepSquat,
        );
        let jump = self.motion_ik.measure_jump_clip_full_cycle(
            &self.actor,
            &mut self.pose,
            &self.deformed,
        );
        self.cached_squat_metrics = squat.clone();
        self.cached_jump_metrics = jump.clone();
        (squat, jump)
    }

    pub fn compute_world_bounds(&self) -> (Vec3, Vec3) {
        let mut bmin = Vec3::splat(f32::INFINITY);
        let mut bmax = Vec3::splat(f32::NEG_INFINITY);
        for def in &self.deformed {
            for &p in &def.positions {
                bmin = bmin.min(p);
                bmax = bmax.max(p);
            }
        }
        if !bmin.is_finite() {
            (Vec3::new(-0.5, 0.0, -0.5), Vec3::new(0.5, 1.65, 0.5))
        } else {
            (bmin, bmax)
        }
    }
}
