use crate::cosmetic_lod::CosmeticLodTier;
use crate::hair_sim::HairChainSolver;
use crate::ik_motion::MotionAndIKSolver;
use crate::nylon_snag::NylonSnagSolver;
use crate::pose::{DeformedSubMesh, PoseBuffer, compute_region_mass_scales};
use crate::retarget::{RetargetMetrics, evaluate_external_retarget};
use crate::silk_cloth::{DynamicRenderSurface, SilkClothSolver};
use crate::soft_tissue::SoftTissue240HzSolver;
use crate::tet_fem::TetFem240HzSolver;
use crate::vrm_spring::VrmSpringBoneSolver;
use crate::vtuber::VtuberSolver;
use forge_assets::{ExternalMotionClip, ForgeActor};
use forge_core::{
    ApplyEffects, FootContactMetrics, ForgeDocument, ForgeRanges, JumpTransitionMetrics,
    MotionClipId, SoftTissueState, TransientImpulse, VtuberState,
};
use glam::{Quat, Vec3};

/// Exact tick frequency divisible by 270 (TOTAL_FRAMES), 240 (physics Hz), 120 (cloth/hair Hz), 60 (FPS), and 100 (0.01s)!
const EXT_TICKS_PER_SEC: f64 = 2_160_000.0;

/// Back-to-back temporal continuity & jitter report across consecutive 60 FPS playback frames.
#[derive(Debug, Clone, Default)]
pub struct TemporalJitterMetrics {
    pub frames_evaluated: u32,
    pub max_bone_step_mm: f32,
    pub max_bone_jitter_mm: f32,
    pub max_cloth_step_mm: f32,
    pub max_hair_step_deg: f32,
    pub nan_count: u32,
    pub ok: bool,
}

/// Master Simulation Pipeline unifying BodyMorph14 (Stage 10), MotionAndIK (Stage 20),
/// External Motion playback (`.bvh`/`.anim`), SoftTissue240Hz + TetFem240Hz (Stage 30/31),
/// Hair120Hz + VRM1 SpringBone (Stage 32/34), Silk/Garter XPBD (Stage 36),
/// Nylon PBD Snag & 180Hz SkinDent (Stage 38), and parallel LBS skinning!
pub struct SimulationEngine {
    pub actor: ForgeActor,
    pub pose: PoseBuffer,
    pub deformed: Vec<DeformedSubMesh>,
    pub universal_rig: crate::rig_resolver::UniversalRigMap,
    pub motion_ik: MotionAndIKSolver,
    pub soft_tissue: SoftTissue240HzSolver,
    pub tet_fem: TetFem240HzSolver,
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
    bound_body_enabled: bool,
    bound_body_channels: [f32; 14],
    last_vtuber: VtuberState,
    last_soft_tissue: SoftTissueState,
    pub cached_squat_metrics: FootContactMetrics,
    pub cached_jump_metrics: JumpTransitionMetrics,
    pub sim_clock_s: f32,
    /// Monotonic generation bumped whenever `self.deformed` is mutated so `ForgeRenderer` skips
    /// redundant GPU vertex uploads when static/paused (zero bytes uploaded on camera-orbit frames!).
    pub deformed_generation: u64,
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

        let universal_rig = crate::rig_resolver::UniversalRigMap::resolve(&actor);
        let mut motion_ik = MotionAndIKSolver::default();
        motion_ik.bind(&actor);
        if motion_ik.has_rig {
            motion_ik.calibrate_flat_sole(&actor, &mut pose, &deformed);
            pose.root_y_offset = motion_ik.calibrated_floor_shift_y;
        } else {
            pose.root_y_offset = -actor.bounds_min.y;
            pose.recompute_world(&actor);
        }
        motion_ik.set_frame(doc.timeline.frame);

        let mut soft_tissue = SoftTissue240HzSolver::default();
        soft_tissue.bind(&actor, &pose);

        let mut tet_fem = TetFem240HzSolver::default();
        tet_fem.bind(&actor, &pose);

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
            universal_rig,
            motion_ik,
            soft_tissue,
            tet_fem,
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
            bound_body_enabled: doc.body.enabled,
            bound_body_channels: doc.body.channels,
            last_vtuber: doc.vtuber.clone(),
            last_soft_tissue: doc.soft_tissue.clone(),
            cached_squat_metrics: FootContactMetrics::default(),
            cached_jump_metrics: JumpTransitionMetrics::default(),
            sim_clock_s: 0.0,
            deformed_generation: 1,
            last_pin_sync_ok: true,
        };
        engine.refresh_morphs(doc);
        engine.evaluate_active_motion(doc);
        engine.soft_tissue.resync_to_pose(&engine.actor, &mut engine.pose);
        engine.tet_fem.reset(&engine.pose);
        engine.hair_sim.resync_to_pose(&engine.pose);
        engine.vrm_spring.resync_to_pose(&engine.pose);
        engine.silk_cloth.resync_to_pose(&engine.pose, doc.cloth.garter_tension);
        engine.nylon_snag.resync_to_pose(&engine.pose);
        engine.last_pin_sync_ok = engine.sync_interactive_state_from_doc(doc);
        engine.skin_and_update_biomech();
        if doc.cloth.enabled || doc.cloth.nylon_enabled {
            engine.project_active_garments(doc);
        }
        engine
    }

    /// H2-02: Completely wipes all per-actor state (external motion clip, solver clocks, telemetry,
    /// morph-dependent rest bindings, and secondary solvers) so an engine recycled from
    /// `CosmeticCrowdWorld`'s archetype pool starts identically to a fresh `SimulationEngine::new(actor, doc)`.
    pub fn reset_for_pool_reuse(&mut self, doc: &ForgeDocument) {
        self.set_external_motion(None);
        self.sim_clock_s = 0.0;
        self.retarget_metrics = RetargetMetrics::default();
        self.cached_squat_metrics = FootContactMetrics::default();
        self.cached_jump_metrics = JumpTransitionMetrics::default();
        self.last_soft_tissue = doc.soft_tissue.clone();
        self.vtuber.last_active_morphs = 0;
        self.vtuber.last_face_vertex_disp_mm = 0.0;
        self.vtuber.last_blink_weight = 0.0;
        self.vtuber.last_nan_count = 0;

        self.pose.reset_to_rest(&self.actor);
        self.motion_ik.loop_wrap_count = 0;
        self.motion_ik.biomech = Default::default();

        // High 1: If the incoming actor has different body morph channels than the rest-pose
        // geometry bound into silk/garter/nylon/sole calibration, rebind all rest-pose solvers
        // against the exact new morphed rest skin so reused engines match `SimulationEngine::new` 1:1!
        let body_binding_changed = doc.body.enabled != self.bound_body_enabled
            || doc.body.channels != self.bound_body_channels;
        if body_binding_changed {
            for (sm, def) in self.actor.submeshes.iter().zip(self.deformed.iter_mut()) {
                def.update_morphs(sm, doc.body.enabled, &doc.body.channels, &[]);
            }
            if self.motion_ik.has_rig {
                self.motion_ik
                    .calibrate_flat_sole(&self.actor, &mut self.pose, &self.deformed);
                self.pose.root_y_offset = self.motion_ik.calibrated_floor_shift_y;
            } else {
                self.pose.root_y_offset = -self.actor.bounds_min.y;
                self.pose.recompute_world(&self.actor);
            }
            self.motion_ik.set_frame(doc.timeline.frame);

            self.soft_tissue.bind(&self.actor, &self.pose);
            self.tet_fem.bind(&self.actor, &self.pose);
            self.vrm_spring.bind(&self.actor, &self.pose);
            self.hair_sim
                .bind(&self.actor, &self.pose, self.vrm_spring.owned_bones());
            for (sm, def) in self.actor.submeshes.iter().zip(self.deformed.iter_mut()) {
                def.skin_parallel(
                    sm,
                    &self.pose.world_mats,
                    &self.pose.skin_mats,
                    self.pose.root_y_offset,
                );
            }
            self.silk_cloth
                .bind(&self.actor, &self.pose, &self.deformed);
            self.nylon_snag
                .bind(&self.actor, &self.pose, &self.deformed);
            self.bound_body_enabled = doc.body.enabled;
            self.bound_body_channels = doc.body.channels;
        } else {
            if self.motion_ik.has_rig {
                self.pose.root_y_offset = self.motion_ik.calibrated_floor_shift_y;
            } else {
                self.pose.root_y_offset = -self.actor.bounds_min.y;
                self.pose.recompute_world(&self.actor);
            }
            // Low 1: Always reset `motion_ik` clock even when `has_rig == false` (e.g. Cinder/Beacon)!
            self.motion_ik.set_frame(doc.timeline.frame);
        }

        self.refresh_morphs(doc);
        self.evaluate_active_motion(doc);
        self.soft_tissue
            .reset_for_pool_reuse(&self.actor, &mut self.pose);
        self.tet_fem.reset_for_pool_reuse(&self.pose);
        self.hair_sim.reset_for_pool_reuse(&self.pose);
        self.vrm_spring.reset_for_pool_reuse(&self.pose);
        self.silk_cloth
            .reset_for_pool_reuse(&self.pose, doc.cloth.garter_tension);
        self.nylon_snag.reset_for_pool_reuse(&self.pose);
        self.last_pin_sync_ok = self.sync_interactive_state_from_doc(doc);
        self.skin_and_update_biomech();
        if doc.cloth.enabled || doc.cloth.nylon_enabled {
            self.project_active_garments(doc);
        }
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

    /// H2-01: Projects ALL active garments (`SilkClothSolver` and `NylonSnagSolver`) against the
    /// exact unified GPU-matched deformed skin surface (TetFEM dermal displacement + active garter
    /// groove + active Mexican-hat skin dent) over all 131k+ body/hand/finger/nail triangles.
    fn project_active_garments(&mut self, doc: &ForgeDocument) {
        if self.nylon_snag.skin_dent.current_depth_m > 1e-5 {
            self.nylon_snag
                .snap_skin_dent_to_skin(&self.actor, &self.deformed);
        }
        let (dent_params, dent_bones_owned) = if doc.cloth.nylon_enabled {
            let (dp, bones) = self.nylon_snag.active_skin_dent_for_collider();
            (dp, bones.cloned())
        } else {
            (crate::skin_collider::GpuSkinDeformParams::default(), None)
        };
        self.silk_cloth.project_against_skin_with_dent(
            &self.pose,
            &self.actor,
            &self.deformed,
            doc.cloth.enabled,
            dent_params,
            dent_bones_owned.as_ref(),
        );
        let garter_groove = self
            .silk_cloth
            .gpu_garter_groove_uniforms(doc.cloth.enabled);
        self.nylon_snag.conform_and_project_against_skin(
            &self.pose,
            &self.actor,
            &self.deformed,
            &doc.cloth,
            garter_groove,
        );
    }

    pub fn apply_effects(&mut self, doc: &ForgeDocument, fx: ApplyEffects) -> bool {
        let mut need_skin = false;
        let mut all_synced = true;
        self.last_soft_tissue = doc.soft_tissue.clone();
        if fx.body_changed || fx.vtuber_changed {
            self.refresh_morphs(doc);
            if fx.vtuber_changed {
                self.evaluate_active_motion(doc);
            }
            need_skin = true;
        }
        if fx.soft_tissue_changed {
            self.tet_fem
                .enforce_config_bounds(&self.pose, &doc.soft_tissue);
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
            self.tet_fem.reset(&self.pose);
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
                    self.tet_fem.inject_shockwave(strength);
                }
                TransientImpulse::HairWind { impulse } => {
                    let v = Vec3::from(impulse);
                    self.hair_sim.push_wind_impulse(v);
                    self.vrm_spring.push_wind_impulse(v);
                    self.silk_cloth.push_wind_impulse(v);
                }
            }
        }
        // M05 + M2-01: Immediately re-skin vertices (including TetFEM coupling) and refresh post-morph biomech!
        if need_skin {
            self.skin_and_update_biomech();
        }
        if need_skin || fx.cloth_interaction_changed {
            self.project_active_garments(doc);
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
            .or_else(|| low.strip_prefix("mixamorig_"))
            .or_else(|| low.strip_prefix("bip001_"))
            .or_else(|| low.strip_prefix("bip001 "))
            .or_else(|| low.strip_prefix("bip01_"))
            .or_else(|| low.strip_prefix("bip01 "))
            .unwrap_or(&low);

        // Canonical humanoid key -> (Alet, VRM1, Endfield Bip001, Silver Palace UE5)
        // M4-02: Consistent anatomical spine/chest/upperChest hierarchy across exact & alias lookups!
        let canonical: Option<(&str, &str, &str, &str)> = match stripped {
            "hips" | "pelvis" | "root" | "m_hips" => {
                Some(("M_Hips", "hips", "Bip001_Pelvis", "pelvis"))
            }
            "spine" | "spine_01" | "m_spine1" | "m_spine2" => {
                Some(("M_Spine2", "spine", "Bip001_Spine", "spine_01"))
            }
            "spine1" | "spine_02" | "chest" | "m_spine3" => {
                Some(("M_Spine3", "chest", "Bip001_Spine1", "spine_02"))
            }
            "spine2" | "spine_03" | "upperchest" | "m_spine4" => {
                Some(("M_Spine4", "upperChest", "Bip001_Spine2", "spine_03"))
            }
            "neck" | "neck_01" | "m_neck" => Some(("M_Neck", "neck", "Bip001_Neck", "neck_01")),
            "head" | "m_head" => Some(("M_Head", "head", "Bip001_Head", "head")),
            "leftshoulder" | "l_clavicle" | "clavicle_l" => {
                Some(("L_Clavicle", "leftShoulder", "Bip001_L_Clavicle", "clavicle_l"))
            }
            "rightshoulder" | "r_clavicle" | "clavicle_r" => {
                Some(("R_Clavicle", "rightShoulder", "Bip001_R_Clavicle", "clavicle_r"))
            }
            "leftupperarm" | "leftarm" | "upperarm_l" | "l_upperarm" => {
                Some(("L_UpperArm", "leftUpperArm", "Bip001_L_UpperArm", "upperarm_l"))
            }
            "rightupperarm" | "rightarm" | "upperarm_r" | "r_upperarm" => {
                Some(("R_UpperArm", "rightUpperArm", "Bip001_R_UpperArm", "upperarm_r"))
            }
            "leftlowerarm" | "leftforearm" | "lowerarm_l" | "l_forearm" => {
                Some(("L_Forearm", "leftLowerArm", "Bip001_L_Forearm", "lowerarm_l"))
            }
            "rightlowerarm" | "rightforearm" | "lowerarm_r" | "r_forearm" => {
                Some(("R_Forearm", "rightLowerArm", "Bip001_R_Forearm", "lowerarm_r"))
            }
            "lefthand" | "hand_l" | "l_hand" => {
                Some(("L_Hand", "leftHand", "Bip001_L_Hand", "hand_l"))
            }
            "righthand" | "hand_r" | "r_hand" | "gun" => {
                Some(("R_Hand", "rightHand", "Bip001_R_Hand", "hand_r"))
            }
            "leftupperleg" | "leftupleg" | "thigh_l" | "l_thigh" => {
                Some(("L_Thigh", "leftUpperLeg", "Bip001_L_Thigh", "thigh_l"))
            }
            "rightupperleg" | "rightupleg" | "thigh_r" | "r_thigh" => {
                Some(("R_Thigh", "rightUpperLeg", "Bip001_R_Thigh", "thigh_r"))
            }
            "leftlowerleg" | "leftleg" | "calf_l" | "l_calf" | "l_shin" => {
                Some(("L_Shin", "leftLowerLeg", "Bip001_L_Calf", "calf_l"))
            }
            "rightlowerleg" | "rightleg" | "calf_r" | "r_calf" | "r_shin" => {
                Some(("R_Shin", "rightLowerLeg", "Bip001_R_Calf", "calf_r"))
            }
            "leftfoot" | "foot_l" | "l_foot" => {
                Some(("L_Foot", "leftFoot", "Bip001_L_Foot", "foot_l"))
            }
            "rightfoot" | "foot_r" | "r_foot" => {
                Some(("R_Foot", "rightFoot", "Bip001_R_Foot", "foot_r"))
            }
            "lefttoes" | "lefttoebase" | "l_toe" | "l_toe0" | "ball_l" => {
                Some(("L_Toe", "leftToes", "Bip001_L_Toe0", "ball_l"))
            }
            "righttoes" | "righttoebase" | "r_toe" | "r_toe0" | "ball_r" => {
                Some(("R_Toe", "rightToes", "Bip001_R_Toe0", "ball_r"))
            }
            _ => None,
        };

        if let Some((alet_name, vrm_name, ef_name, sp_name)) = canonical {
            if let Some(&bi) = self.motion_ik.bone_map.get(alet_name) {
                return Some(bi);
            }
            for cand in [alet_name, ef_name, sp_name] {
                if let Some(bi) = self.actor.skeleton.find(cand) {
                    return Some(bi);
                }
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
        } else if self.universal_rig.is_humanoid() {
            let allow_arm_relax = doc.timeline.weapon_prop.is_none() && doc.bone_overrides.is_empty();
            self.motion_ik.evaluate_universal_procedural_pose(
                &self.actor,
                &self.universal_rig,
                pose,
                doc.timeline.clip,
                clip_time,
                allow_arm_relax,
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
    /// silk cloth, nylon stocking), motion clock, morphs, deformed skin, and active garments
    /// to the exact `doc` state with zero residual velocity or stale recycled-pool state.
    /// Used on teleport / network reconciliation snaps and when waking from `CosmeticLodTier::Culled`.
    pub fn resync_cosmetic_solvers(&mut self, doc: &ForgeDocument) {
        // H2-02: Synchronize timeline clock, morphs, and soft-tissue config so recycled pooled engines
        // NEVER carry stale frames/morphs from a previous actor or overwrite `doc.timeline.frame`!
        self.last_soft_tissue = doc.soft_tissue.clone();
        self.motion_ik.set_frame(doc.timeline.frame);
        if let Some(ext) = self.external_motion.as_ref() {
            let dur_ticks = ((ext.duration_sec().max(1e-3) as f64) * EXT_TICKS_PER_SEC)
                .round()
                .max(1.0) as u64;
            let total_f = ForgeRanges::TOTAL_FRAMES.max(1) as u128;
            self.external_ticks = ((doc.timeline.frame as u128 * dur_ticks as u128
                + (total_f - 1))
                / total_f) as u64
                % dur_ticks;
            self.external_time_s = self.external_ticks as f64 / EXT_TICKS_PER_SEC;
        }
        if doc.body.enabled != self.last_body_enabled
            || doc.body.channels != self.last_body_channels
            || doc.vtuber != self.last_vtuber
        {
            self.refresh_morphs(doc);
        }
        self.evaluate_active_motion(doc);
        self.soft_tissue.resync_to_pose(&self.actor, &mut self.pose);
        self.tet_fem.reset(&self.pose);
        self.hair_sim.resync_to_pose(&self.pose);
        self.vrm_spring.resync_to_pose(&self.pose);
        self.silk_cloth
            .resync_to_pose(&self.pose, doc.cloth.garter_tension);
        self.nylon_snag.resync_to_pose(&self.pose);
        self.sync_interactive_state_from_doc(doc);
        // H2-02: Immediately skin + project active garments so even if a woken `Mid` actor falls on
        // an odd-parity frame before its first staggered tick, its rendered skin and garments match
        // the exact current pose with 0 intersections!
        self.skin_all();
        if doc.cloth.enabled || doc.cloth.nylon_enabled {
            self.project_active_garments(doc);
        }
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
            } else if self.motion_ik.has_rig || self.universal_rig.is_humanoid() {
                if !doc.timeline.paused {
                    if let Some(strength) = self.motion_ik.step_time(
                        dt,
                        doc.timeline.clip,
                        doc.timeline.time_scale,
                        doc.timeline.paused,
                    ) {
                        self.soft_tissue.inject_global_shockwave(strength);
                        self.tet_fem.inject_shockwave(strength);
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

        // Stage 31 (P5-1 + H-01 + M2-04): 240 Hz 3D Tetrahedral Neo-Hookean Volume FEM (5 zones, 1,600 tets)
        // with live posture-driven Active Muscle Stiffening and paused config bound enforcement
        self.last_soft_tissue = doc.soft_tissue.clone();
        self.tet_fem
            .update_active_muscle_stiffness_from_pose(&self.actor, &self.pose);
        if !doc.timeline.paused {
            self.tet_fem
                .step(&self.pose, &doc.soft_tissue, dt, doc.timeline.time_scale);
        } else {
            self.tet_fem
                .enforce_config_bounds(&self.pose, &doc.soft_tissue);
        }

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

        // Parallel LBS Vertex Skinning + TetFEM Volumetric Dermal Coupling + CoM & Ground Contact Telemetry
        // BEFORE Stage 36/38 so SilkClothSolver & NylonSnagSolver project against the EXACT live TetFEM-deformed skin!
        self.skin_all();
        self.update_biomech_after_skin();

        // Stage 36: 120 Hz Serial Gauss-Seidel XPBD Silk & Garter (`Relax.cpp` + `Dynamics.cs`)
        self.silk_cloth.step(
            &self.pose,
            &doc.cloth,
            &doc.hair,
            dt,
            doc.timeline.time_scale,
            doc.timeline.paused,
        );

        // Stage 38: 180 Hz PBD Nylon Stocking + Mexican-Hat Skin Indentation (`BeaconCloth.cpp` + `Nylon.cs`)
        self.nylon_snag.step(
            &self.pose,
            &doc.cloth,
            dt,
            doc.timeline.time_scale,
            doc.timeline.paused,
        );
        self.project_active_garments(doc);

        if !doc.timeline.paused {
            self.sim_clock_s += dt.clamp(0.0, ForgeRanges::MAX_STEP_DT) * doc.timeline.time_scale;
        }
    }

    /// Multi-character LOD-aware cosmetic physics step used by `CosmeticCrowdWorld` for
    /// Hero + 10-20 nearby characters (and MO -> MMO scaling).
    /// - `Hero`: 1:1 identical to `step()` (full 240Hz SoftTissue/TetFEM + 120Hz Hair/VRM + LBS Skinning + 120Hz Silk XPBD + 180Hz Nylon/SkinDent + unified 131k-tri Skin Projection + biomech sole scans).
    /// - `Near`: Full 240Hz SoftTissue/TetFEM + 120Hz Hair/VRM + live LBS+TetFEM vertex skinning every frame + active Silk XPBD & Nylon/SkinDent stepping with unified 131k-tri skin projection every `near_skin_project_interval` frames (default `1` for 0-intersection accuracy); skips biomech sole scans.
    /// - `Mid`: Staggered half-rate (30Hz) Motion + SoftTissue/TetFEM + Hair/VRM SpringBone + live LBS+TetFEM vertex skinning + active Silk XPBD & Nylon/SkinDent stepping and unified 131k-tri skin projection on active frames; skips biomech sole scans.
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
                self.last_soft_tissue = doc.soft_tissue.clone();
                self.tet_fem
                    .update_active_muscle_stiffness_from_pose(&self.actor, &self.pose);
                if !doc.timeline.paused {
                    self.tet_fem
                        .step(&self.pose, &doc.soft_tissue, dt, doc.timeline.time_scale);
                } else {
                    self.tet_fem
                        .enforce_config_bounds(&self.pose, &doc.soft_tissue);
                }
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

                // H2-02: Always update deformed skin (LBS + TetFEM) on every Near frame regardless of cloth toggles!
                self.skin_all();

                self.silk_cloth.step(
                    &self.pose,
                    &doc.cloth,
                    &doc.hair,
                    dt,
                    doc.timeline.time_scale,
                    doc.timeline.paused,
                );
                self.nylon_snag.step(
                    &self.pose,
                    &doc.cloth,
                    dt,
                    doc.timeline.time_scale,
                    doc.timeline.paused,
                );

                // H-08 + H2-01 + H2-02 + Principle 3: Default `near_skin_project_interval == 1`
                // enforces live unified 131k-tri projection for ALL active garments (silk + nylon)!
                if (doc.cloth.enabled || doc.cloth.nylon_enabled)
                    && near_skin_project_interval > 0
                    && (frame_index + slot_index as u64) % near_skin_project_interval == 0
                {
                    self.project_active_garments(doc);
                }

                if !doc.timeline.paused {
                    self.sim_clock_s +=
                        dt.clamp(0.0, ForgeRanges::MAX_STEP_DT) * doc.timeline.time_scale;
                }
            }
            CosmeticLodTier::Mid => {
                if (frame_index + slot_index as u64) % 2 == 0 {
                    if doc.body.enabled != self.last_body_enabled
                        || doc.body.channels != self.last_body_channels
                        || doc.vtuber != self.last_vtuber
                    {
                        self.refresh_morphs(doc);
                    }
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
                    self.last_soft_tissue = doc.soft_tissue.clone();
                    self.tet_fem
                        .update_active_muscle_stiffness_from_pose(&self.actor, &self.pose);
                    if !doc.timeline.paused {
                        self.tet_fem.step(
                            &self.pose,
                            &doc.soft_tissue,
                            eff_dt,
                            doc.timeline.time_scale,
                        );
                    } else {
                        self.tet_fem
                            .enforce_config_bounds(&self.pose, &doc.soft_tissue);
                    }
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
                    // H2-02 + Principle 3: Always skin + project ALL active garments on Mid active frames!
                    self.skin_all();
                    if doc.cloth.enabled {
                        self.silk_cloth.step(
                            &self.pose,
                            &doc.cloth,
                            &doc.hair,
                            eff_dt,
                            doc.timeline.time_scale,
                            doc.timeline.paused,
                        );
                    }
                    if doc.cloth.nylon_enabled {
                        self.nylon_snag.step(
                            &self.pose,
                            &doc.cloth,
                            eff_dt,
                            doc.timeline.time_scale,
                            doc.timeline.paused,
                        );
                    }
                    if doc.cloth.enabled || doc.cloth.nylon_enabled {
                        self.project_active_garments(doc);
                    }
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
        // M2-01: Always apply TetFEM volumetric dermal deformation on every skinning path
        // (including body-morph edits, paused soft-tissue edits, and Near/Mid LOD frames)!
        self.tet_fem
            .apply_to_deformed_skin(&self.pose, &mut self.deformed, &self.last_soft_tissue);
        // Apply surface-anchored virtual soft-tissue displacement for rigs without dedicated jiggle bones
        // (0 ns no-op on Alet where all 20 soft nodes are real bones).
        self.soft_tissue
            .apply_virtual_deform_to_submeshes(&self.actor, &mut self.deformed);
        // Post-skinning non-penetration safety guard ensuring loose cloth vertices (skirts, dresses,
        // feathers, ribbons) glide cleanly OUTSIDE measured thigh/shin skin surfaces (< 0.1 ms)!
        self.hair_sim
            .project_native_cloth_over_legs(&self.pose, &mut self.deformed);
        self.deformed_generation = self.deformed_generation.wrapping_add(1).max(1);
    }

    pub fn skin_and_update_biomech(&mut self) {
        self.skin_all();
        self.update_biomech_after_skin();
    }

    fn update_biomech_after_skin(&mut self) {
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

    /// Evaluates back-to-back 60 FPS temporal continuity and second-difference jitter across
    /// skeleton bones, silk/garter cloth, hair chains, soft tissue, and 3D tetrahedral FEM.
    pub fn verify_consecutive_frame_temporal_jitter(
        &self,
        base_doc: &ForgeDocument,
        frames: u32,
    ) -> TemporalJitterMetrics {
        let mut doc = base_doc.clone();
        doc.timeline.paused = false;
        let mut sim = SimulationEngine::new(self.actor.clone(), &doc);
        // Settle 6 warmup frames so initial cloth/hair rest-to-motion transition does not skew steady playback
        for _ in 0..6 {
            sim.step(&mut doc, 1.0 / 60.0);
        }

        let mut prev_bones: Vec<Vec3> = (0..sim.pose.world_mats.len())
            .map(|i| sim.pose.world_pos(i))
            .collect();
        let mut prev2_bones = prev_bones.clone();
        let mut prev_cloth: Vec<Vec3> = sim
            .silk_cloth
            .build_render_surfaces(&doc.cloth)
            .iter()
            .flat_map(|s| s.positions.iter().copied())
            .collect();
        // M2-06: Query exact hair bones owned & simulated by `HairChainSolver` (strictly excluding `VrmSpringBoneSolver` bones!)
        let hair_bone_indices: Vec<usize> = sim.hair_sim.active_bone_indices();
        let mut prev_hair_rots: Vec<Quat> = hair_bone_indices
            .iter()
            .map(|&bi| sim.pose.local_rot[bi])
            .collect();

        let mut max_bone_step_mm = 0.0f32;
        let mut max_bone_jitter_mm = 0.0f32;
        let mut max_cloth_step_mm = 0.0f32;
        let mut max_hair_step_deg = 0.0f32;
        let mut nan_count = 0u32;
        let mut tet_inversions = 0u32;

        for fi in 0..frames {
            sim.step(&mut doc, 1.0 / 60.0);
            nan_count = nan_count
                .saturating_add(sim.phase3_nan_count())
                .saturating_add(sim.tet_fem.telemetry.nan_count);
            tet_inversions = tet_inversions.saturating_add(sim.tet_fem.telemetry.inversion_count);

            let cur_bones: Vec<Vec3> = (0..sim.pose.world_mats.len())
                .map(|i| sim.pose.world_pos(i))
                .collect();
            for i in 0..cur_bones.len().min(prev_bones.len()) {
                let step_mm = (cur_bones[i] - prev_bones[i]).length() * 1000.0;
                if step_mm.is_finite() {
                    max_bone_step_mm = max_bone_step_mm.max(step_mm);
                }
                if fi >= 1 {
                    let jitter_mm =
                        (cur_bones[i] - prev_bones[i] * 2.0 + prev2_bones[i]).length() * 1000.0;
                    if jitter_mm.is_finite() {
                        max_bone_jitter_mm = max_bone_jitter_mm.max(jitter_mm);
                    }
                }
            }
            prev2_bones = prev_bones;
            prev_bones = cur_bones;

            let cur_cloth: Vec<Vec3> = sim
                .silk_cloth
                .build_render_surfaces(&doc.cloth)
                .iter()
                .flat_map(|s| s.positions.iter().copied())
                .collect();
            for (c, p) in cur_cloth.iter().zip(prev_cloth.iter()) {
                let step_mm = (*c - *p).length() * 1000.0;
                if step_mm.is_finite() {
                    max_cloth_step_mm = max_cloth_step_mm.max(step_mm);
                }
            }
            prev_cloth = cur_cloth;

            for (idx, &bi) in hair_bone_indices.iter().enumerate() {
                let cur_r = sim.pose.local_rot[bi];
                let step_deg = prev_hair_rots[idx].angle_between(cur_r).to_degrees();
                if step_deg.is_finite() {
                    max_hair_step_deg = max_hair_step_deg.max(step_deg);
                }
                prev_hair_rots[idx] = cur_r;
            }
        }

        // M-07 + M2-06: Require non-trivial real motion AND reject empty hair rigs when `doc.hair.enabled` is true!
        let has_real_bone_motion = max_bone_step_mm > 0.5;
        let has_real_cloth_motion = !doc.cloth.enabled || (!prev_cloth.is_empty() && max_cloth_step_mm > 0.1);
        let has_real_hair_motion =
            !doc.hair.enabled || (!hair_bone_indices.is_empty() && max_hair_step_deg > 0.05);
        let ok = frames >= 30
            && nan_count == 0
            && tet_inversions == 0
            && has_real_bone_motion
            && has_real_cloth_motion
            && has_real_hair_motion
            && max_bone_step_mm < 25.0
            && max_bone_jitter_mm < 22.0
            && max_cloth_step_mm < 25.0
            && max_hair_step_deg < 20.0;

        TemporalJitterMetrics {
            frames_evaluated: frames,
            max_bone_step_mm,
            max_bone_jitter_mm,
            max_cloth_step_mm,
            max_hair_step_deg,
            nan_count,
            ok,
        }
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
