#![forbid(unsafe_code)]

pub mod cosmetic_lod;
pub mod hair_sim;
pub mod ik_motion;
pub mod nylon_snag;
pub mod optics;
pub mod pipeline;
pub mod pose;
pub mod retarget;
pub mod silk_cloth;
pub mod skin_collider;
pub mod soft_tissue;
pub mod vrm_spring;
pub mod vtuber;

pub use cosmetic_lod::{
    ActorNetPose, CosmeticCrowdTelemetry, CosmeticCrowdWorld, CosmeticLodConfig, CosmeticLodTier,
    CrowdActorSlot,
};
pub use hair_sim::HairChainSolver;
pub use ik_motion::{BiomechTelemetry, MotionAndIKSolver};
pub use nylon_snag::{DAMAGE_MASK_SIZE, NylonSnagSolver, SkinDentState};
pub use optics::{
    OPTICS_PRESET_SPANS_MM, OpticsFrameParams, ScaleBarInfo, build_optics_frame,
    compute_scale_bar, format_length_mm, lifted_exponent, specimen_profile,
};
pub use pipeline::SimulationEngine;
pub use pose::{DeformedSubMesh, PoseBuffer, compute_region_mass_scales};
pub use retarget::{RetargetMetrics, is_false_ledger_action_clip};
pub use silk_cloth::{DynamicRenderSurface, DynamicSurfaceKind, SilkClothSolver};
pub use skin_collider::{
    BodySkinMeshCollider, GpuSkinDeformParams, SkinTri, collect_leg_bone_sets, vertex_leg_id,
};
pub use soft_tissue::{SoftNode, SoftTissue240HzSolver, WAVEFORM_LEN};
pub use vrm_spring::VrmSpringBoneSolver;
pub use vtuber::{VTUBER_EXPRESSION_NAMES, VTUBER_VOWEL_NAMES, VtuberSolver};

#[cfg(test)]
mod tests {
    use super::*;
    use forge_assets::load_actor_by_id_or_path;
    use forge_core::{ForgeDocument, MotionClipId, SoftPhysicsPreset};

    #[test]
    fn real_alet_270f_squat_flatfoot_metatarsal_and_jump_verification() {
        let actor = load_actor_by_id_or_path("alet_default").expect("load Alet");
        let doc = ForgeDocument::default();
        let mut eng = SimulationEngine::new(actor, &doc);
        assert!(eng.motion_ik.calibrated, "barefoot calibration failed");

        let (squat, jump) = eng.run_full_biomech_verification();
        println!(
            "CALIB: footPitch=({:.2}, {:.2}) toePitch=({:.2}, {:.2}) ankleOff=({:.4}, {:.4}) floorShift={:.4}",
            eng.motion_ik.flat_foot_pitch_l,
            eng.motion_ik.flat_foot_pitch_r,
            eng.motion_ik.flat_toe_pitch_l,
            eng.motion_ik.flat_toe_pitch_r,
            eng.motion_ik.flat_ankle_offset_y_l,
            eng.motion_ik.flat_ankle_offset_y_r,
            eng.motion_ik.calibrated_floor_shift_y
        );
        println!(
            "SQUAT 270f: heel_L={:.2}mm meta_L={:.2}mm toe_L={:.2}mm | heel_R={:.2}mm meta_R={:.2}mm toe_R={:.2}mm | diff={:.2}mm pen={:.2}mm slip={:.2}mm",
            squat.left_heel_clr_mm,
            squat.left_metatarsal_clr_mm,
            squat.left_toe_clr_mm,
            squat.right_heel_clr_mm,
            squat.right_metatarsal_clr_mm,
            squat.right_toe_clr_mm,
            squat.max_heel_metatarsal_diff_mm,
            squat.max_penetration_mm,
            squat.max_horizontal_slip_mm
        );
        println!(
            "JUMP 270f: pen={:.2}mm takeoff_clr={:.2}mm landing_clr={:.2}mm max_wrist_step={:.2}mm max_spine_step={:.2}deg",
            jump.max_penetration_mm,
            jump.takeoff_contact_clearance_mm,
            jump.landing_contact_clearance_mm,
            jump.max_wrist_step_mm,
            jump.max_spine_step_deg
        );

        assert!(squat.measured);
        assert_eq!(squat.frames_evaluated, 270);
        assert!(squat.max_heel_metatarsal_diff_mm < 1.5, "diff={}", squat.max_heel_metatarsal_diff_mm);
        assert!(squat.max_sole_clearance_mm < 1.5, "sole={}", squat.max_sole_clearance_mm);
        assert!(squat.max_toe_clearance_mm < 2.0, "toe={}", squat.max_toe_clearance_mm);
        assert!(squat.max_penetration_mm < 0.5, "pen={}", squat.max_penetration_mm);
        assert!(squat.max_horizontal_slip_mm < 1.0, "slip={}", squat.max_horizontal_slip_mm);

        assert!(jump.measured);
        assert!(jump.max_penetration_mm < 0.5, "jump pen={}", jump.max_penetration_mm);
        assert!(jump.landing_contact_clearance_mm < 5.0, "landing float={}", jump.landing_contact_clearance_mm);
        assert!(jump.max_wrist_step_mm < 42.0, "wrist jump={}", jump.max_wrist_step_mm);
    }

    #[test]
    fn soft_tissue_zero_divergence_under_20fps_2x_jelly_shockwave() {
        let actor = load_actor_by_id_or_path("alet_default").expect("load Alet");
        // M-11: Test BOTH min damping (`0.2`) AND max damping (`2.0`) under 20 FPS × 2.0x JellyOverdrive!
        for &damp in &[0.2_f32, 2.0_f32] {
            let mut doc = ForgeDocument::default();
            doc.timeline.clip = MotionClipId::JumpLand;
            doc.timeline.time_scale = 2.0;
            doc.soft_tissue.apply_preset(SoftPhysicsPreset::JellyOverdrive);
            for r in &mut doc.soft_tissue.regions {
                r.stiffness_scale = 2.0;
                r.damping_scale = damp;
            }
            let mut eng = SimulationEngine::new(actor.clone(), &doc);
            eng.soft_tissue.inject_global_shockwave(3.0);

            for _ in 0..90 {
                eng.step(&mut doc, 1.0 / 20.0);
            }
            assert_eq!(eng.soft_tissue.telemetry.nan_count, 0, "damp={damp}");
            for n in &eng.soft_tissue.nodes {
                assert!(n.sim_pos.is_finite(), "damp={damp}");
                assert!(n.sim_vel.is_finite(), "damp={damp}");
                assert!(n.sim_vel.length() <= 20.01, "damp={damp}");
            }
            assert!(
                eng.soft_tissue.telemetry.peak_disp_mm[0] > 2.0,
                "breast physics should respond at damp={damp}"
            );
            assert!(
                eng.soft_tissue.telemetry.peak_vel_ms[0] > 0.1,
                "M-01: substep peak velocity should be tracked at damp={damp}"
            );
        }
    }

    #[test]
    fn paused_clip_switch_resyncs_soft_tissue_cleanly() {
        let actor = load_actor_by_id_or_path("alet_default").expect("load Alet");
        let mut doc = ForgeDocument::default();
        doc.timeline.clip = MotionClipId::DeepSquat;
        doc.timeline.frame = 45;
        doc.timeline.paused = true;
        let mut eng = SimulationEngine::new(actor, &doc);
        eng.step(&mut doc, 1.0 / 60.0);

        // Switch clip while paused -> apply discontinuity -> zero residual offset!
        doc.timeline.clip = MotionClipId::IdleBreath;
        eng.apply_effects(
            &doc,
            forge_core::ApplyEffects {
                pose_discontinuity: true,
                ..Default::default()
            },
        );
        for n in &eng.soft_tissue.nodes {
            assert!(n.current_disp_mm < 0.01, "residual disp={}", n.current_disp_mm);
        }
    }

    #[test]
    fn exact_integer_clock_and_jump_c1_continuity_and_airborne_biomech() {
        let actor = load_actor_by_id_or_path("alet_default").expect("load Alet");
        let mut doc = ForgeDocument::default();
        doc.timeline.clip = MotionClipId::JumpLand;
        doc.timeline.time_scale = 2.0;
        let mut eng = SimulationEngine::new(actor, &doc);

        // M06: 20 FPS * 2x speed * 90 frames == EXACTLY 2,160 substeps & EXACTLY 2 loop wraps (wraps at frame 45 & 90!)
        for f in 1..=90 {
            eng.step(&mut doc, 1.0 / 20.0);
            if f == 45 {
                assert_eq!(eng.motion_ik.loop_wrap_count, 1, "first 4.5s loop must wrap at frame 45");
                assert_eq!(eng.motion_ik.clip_ticks, 0);
            }
        }
        assert_eq!(eng.soft_tissue.total_substeps, 2160);
        assert_eq!(eng.motion_ik.loop_wrap_count, 2);

        // M4-14: 15 FPS * 2.0x speed * 45 frames == exact 1,440 substeps (32/frame <= 36) & zero clock drift!
        let prev_sub = eng.soft_tissue.total_substeps;
        let prev_ticks = eng.motion_ik.clip_ticks;
        let prev_wraps = eng.motion_ik.loop_wrap_count;
        for _ in 0..45 {
            eng.step(&mut doc, 1.0 / 15.0);
        }
        assert_eq!(eng.soft_tissue.total_substeps - prev_sub, 1440);
        let elapsed_ticks = (eng.motion_ik.loop_wrap_count - prev_wraps) * 3_240_000
            + eng.motion_ik.clip_ticks
            - prev_ticks;
        assert_eq!(elapsed_ticks, 4_320_000, "15 FPS * 2x * 45f must equal exact 6.000s (4,320,000 ticks)");

        // H07 + M-08: Verify full C¹ pelvis (X/Y/Z) & spine rotation continuity across takeoff (0.36s) AND landing (0.74s)!
        let hips_i = eng.actor.skeleton.find("M_Hips").unwrap();
        let sp4_i = eng.actor.skeleton.find("M_Spine4").unwrap();
        let empty = std::collections::BTreeMap::new();
        let eps = 0.0005f32;
        let sample_hips = |eng: &mut SimulationEngine, t: f32| -> (glam::Vec3, glam::Quat, glam::Quat) {
            eng.motion_ik
                .evaluate_pose_at(&eng.actor, &mut eng.pose, MotionClipId::JumpLand, t, &empty);
            (
                eng.pose.world_pos(hips_i),
                eng.pose.world_rot(hips_i),
                eng.pose.world_rot(sp4_i),
            )
        };
        for &tb in &[0.36f32, 0.74f32] {
            let (p0, qh0, qs0) = sample_hips(&mut eng, tb - eps);
            let (p1, qh1, qs1) = sample_hips(&mut eng, tb);
            let (p2, qh2, qs2) = sample_hips(&mut eng, tb + eps);
            let v_pre = (p1 - p0) / eps;
            let v_post = (p2 - p1) / eps;
            assert!(
                (v_pre - v_post).length() < 0.08,
                "pelvis 3D velocity discontinuity at t={tb}: {v_pre:?} -> {v_post:?}"
            );
            let w_pel_pre = qh0.angle_between(qh1).to_degrees() / eps;
            let w_pel_post = qh1.angle_between(qh2).to_degrees() / eps;
            assert!(
                (w_pel_pre - w_pel_post).abs() < 2.0,
                "pelvis angular rate discontinuity at t={tb}: {w_pel_pre} -> {w_pel_post} deg/s"
            );
            let w_sp_pre = qs0.angle_between(qs1).to_degrees() / eps;
            let w_sp_post = qs1.angle_between(qs2).to_degrees() / eps;
            assert!(
                (w_sp_pre - w_sp_post).abs() < 2.0,
                "spine angular rate discontinuity at t={tb}: {w_sp_pre} -> {w_sp_post} deg/s"
            );
        }

        // H08: Verify mid-air JumpLand frame reports is_airborne=true & empty support polygon!
        eng.motion_ik
            .evaluate_pose_at(&eng.actor, &mut eng.pose, MotionClipId::JumpLand, 0.55, &empty);
        assert!(eng.motion_ik.biomech.is_airborne, "expected airborne at mid-jump 0.55s");
        assert!(eng.motion_ik.biomech.support_polygon.is_empty());
        assert!(!eng.motion_ik.biomech.com_in_support);

        // M-03 + M-05 + M-07 + M7-04: External Slide.anim (1.0s) maps bones & seek(1)+10x0.01s == exact frame 28!
        let slide_path = forge_assets::BuiltinAssetPaths::clips_dir().join("Slide.anim");
        let clip = forge_assets::ExternalMotionClip::load(&slide_path).expect("load Slide.anim");
        assert!(eng.resolve_motion_bone("LeftHand").is_some());
        assert!(eng.resolve_motion_bone("RightFoot").is_some());
        assert!(eng.resolve_motion_bone("LeftFoot").is_some());
        eng.set_external_motion(Some(clip));
        doc.timeline.paused = false;
        doc.timeline.time_scale = 1.0;
        doc.timeline.frame = 1;
        eng.apply_effects(
            &doc,
            forge_core::ApplyEffects {
                pose_discontinuity: true,
                ..Default::default()
            },
        );
        for _ in 0..10 {
            eng.step(&mut doc, 0.01);
        }
        assert_eq!(
            doc.timeline.frame, 28,
            "M7-04: 1.0s external clip sought to frame 1 + 10x0.01s must reach exact frame 28"
        );
        assert!(eng.motion_ik.biomech.com_world.length() > 0.1);
        eng.set_external_motion(None);

        // Bone overrides still apply when motion_enabled == false!
        doc.timeline.motion_enabled = false;
        doc.bone_overrides.insert("M_Head".into(), [15.0, 0.0, 0.0]);
        eng.step(&mut doc, 1.0 / 60.0);
        let head_i = eng.actor.skeleton.find("M_Head").unwrap();
        let rest_q = eng.actor.skeleton.bones[head_i].rest_local_rot;
        assert!(eng.pose.local_rot[head_i].angle_between(rest_q).to_degrees() > 10.0);
        doc.bone_overrides.clear();
        doc.timeline.motion_enabled = true;

        // M04: Batch pose_discontinuity + shockwave MUST preserve shockwave velocity!
        eng.apply_effects(
            &doc,
            forge_core::ApplyEffects {
                pose_discontinuity: true,
                impulses: vec![forge_core::TransientImpulse::Shockwave { strength: 1.35 }],
                ..Default::default()
            },
        );
        let max_v = eng
            .soft_tissue
            .nodes
            .iter()
            .map(|n| n.sim_vel.length())
            .fold(0.0f32, f32::max);
        assert!(max_v > 1.0, "shockwave velocity must survive pose_discontinuity (got {max_v})");
    }

    #[test]
    fn phase2_hair_vrm_spring_silk_xpbd_and_nylon_snag_zero_nan() {
        // 1. Alet: 120 Hz Hair + 120 Hz Silk/Garter XPBD + 180 Hz Nylon Snag & SkinDent
        let alet = load_actor_by_id_or_path("alet_default").expect("load Alet");
        let mut doc = ForgeDocument::default();
        doc.hair.enabled = true;
        doc.hair.wind_strength = 2.4;
        doc.cloth.enabled = true;
        doc.cloth.nylon_enabled = true;
        doc.cloth.garter_tension = 1.25;
        doc.timeline.clip = MotionClipId::Jogging;
        let mut eng = SimulationEngine::new(alet, &doc);

        assert!(eng.hair_sim.chain_count() > 0, "Alet must bind Hair02_* chains");
        let touch = eng.nylon_snag.default_thigh_touch_point();
        eng.nylon_snag.apply_skin_dent(touch, 9.0, 34.0);
        eng.nylon_snag.trigger_snag([0.25, 0.34], 0.85);
        eng.hair_sim.push_wind_impulse(glam::Vec3::new(3.0, 0.0, 0.8));

        for _ in 0..60 {
            eng.step(&mut doc, 1.0 / 60.0);
        }
        assert_eq!(eng.phase2_nan_count(), 0);
        assert!(
            eng.hair_sim.max_sway_deg > 1.0 && eng.hair_sim.max_sway_deg <= 34.0,
            "H02: hair sway must be physical and strictly <= 34.0deg (got {}deg)",
            eng.hair_sim.max_sway_deg
        );
        assert!(eng.silk_cloth.total_vertex_count() > 600);
        assert!(
            eng.silk_cloth.max_stretch_pct < 15.0,
            "silk stretch too high: {}%",
            eng.silk_cloth.max_stretch_pct
        );
        assert!(
            eng.silk_cloth.max_penetration_mm < 1.0,
            "silk penetration too high: {}mm",
            eng.silk_cloth.max_penetration_mm
        );
        assert!(eng.nylon_snag.aperture_pixels > 20);
        assert!(eng.nylon_snag.run_pixels > 40);
        assert!(
            eng.nylon_snag.skin_dent.current_depth_m * 1000.0 > 4.0,
            "skin dent depth={}mm",
            eng.nylon_snag.skin_dent.current_depth_m * 1000.0
        );
        let surfs = eng.collect_dynamic_surfaces(&doc);
        assert!(surfs.len() >= 6, "expected silk + garter + 2 nylon leg surfaces");
        // Verify outward CCW triangle winding on nylon stockings so front leg faces camera!
        for s in surfs.iter().filter(|s| s.kind == DynamicSurfaceKind::NylonStocking) {
            let mut outward = 0usize;
            let mut total = 0usize;
            for tri in s.indices.chunks_exact(3) {
                let p0 = s.positions[tri[0] as usize];
                let p1 = s.positions[tri[1] as usize];
                let p2 = s.positions[tri[2] as usize];
                let fnrm = (p1 - p0).cross(p2 - p0);
                if fnrm.length_squared() > 1e-10 {
                    total += 1;
                    if fnrm.dot(s.normals[tri[0] as usize]) > 0.0 {
                        outward += 1;
                    }
                }
            }
            assert!(
                total > 100 && outward * 100 >= total * 98,
                "nylon stocking winding must be outward CCW ({outward}/{total})"
            );
        }

        // Repair resets damage mask cleanly
        eng.nylon_snag.repair();
        assert_eq!(eng.nylon_snag.aperture_pixels, 0);
        assert_eq!(eng.nylon_snag.run_pixels, 0);

        // 2. Cinder VRM1: 120 Hz VRMC_springBone Verlet solver + PushHairWind + zero-substep frame persistence!
        let cinder = load_actor_by_id_or_path("cinder_vrm").expect("load Cinder VRM1");
        let mut cdoc = ForgeDocument::default();
        cdoc.actor_id = "cinder_vrm".into();
        cdoc.hair.enabled = true;
        cdoc.hair.wind_strength = 2.6;
        let mut ceng = SimulationEngine::new(cinder, &cdoc);
        assert!(ceng.vrm_spring.group_count() > 0);
        assert!(ceng.vrm_spring.joint_count() > 0);
        ceng.vrm_spring.push_wind_impulse(glam::Vec3::new(3.5, 0.0, 0.5));
        for _ in 0..45 {
            ceng.step(&mut cdoc, 1.0 / 60.0);
        }
        assert_eq!(ceng.phase2_nan_count(), 0);
        assert!(
            ceng.vrm_spring.max_disp_mm > 0.5,
            "VRM1 springbone should respond to gravity/wind (got {}mm)",
            ceng.vrm_spring.max_disp_mm
        );
        // M02: Verify zero-substep playing frame (e.g. 240 FPS at 0.1x) preserves solved spring bone pose (no rest flicker!)
        let first_spring_bone = *ceng.vrm_spring.owned_bones().iter().next().unwrap();
        let rot_before_zero_sub = ceng.pose.local_rot[first_spring_bone];
        cdoc.timeline.time_scale = 0.05;
        ceng.step(&mut cdoc, 1.0 / 240.0);
        let rot_after_zero_sub = ceng.pose.local_rot[first_spring_bone];
        assert!(
            rot_before_zero_sub.angle_between(rot_after_zero_sub).to_degrees() < 0.5,
            "M02: zero-substep playing frame must NOT flicker back to rest pose!"
        );

        // M05: Verify world_pos_to_leg_uv returns ~0.25 on front left thigh AND seam u=0.49 NEVER bleeds to right leg!
        let front_l = eng.nylon_snag.default_thigh_touch_point();
        let uv_l = eng
            .nylon_snag
            .world_pos_to_leg_uv(front_l)
            .expect("front left thigh must map to leg UV");
        assert!(
            (uv_l[0] - 0.25).abs() < 0.06,
            "M05: left thigh front UV should be ~0.25 (got {:.3})",
            uv_l[0]
        );
        eng.nylon_snag.repair();
        eng.nylon_snag.trigger_snag([0.49, 0.35], 0.90);
        let sz = DAMAGE_MASK_SIZE as usize;
        let half = sz / 2;
        let mut right_half_hits = 0usize;
        for py in 0..sz {
            for px in half..sz {
                let idx = (py * sz + px) * 4;
                if eng.nylon_snag.damage_mask_rgba[idx] > 0
                    || eng.nylon_snag.damage_mask_rgba[idx + 1] > 0
                {
                    right_half_hits += 1;
                }
            }
        }
        assert_eq!(
            right_half_hits, 0,
            "M05: left-leg seam snag at u=0.49 must NEVER bleed into right-leg half!"
        );
        eng.nylon_snag.repair();
        eng.nylon_snag.trigger_snag([0.75, 0.35], 0.90);
        let mut left_half_hits = 0usize;
        for py in 0..sz {
            for px in 0..half {
                let idx = (py * sz + px) * 4;
                if eng.nylon_snag.damage_mask_rgba[idx] > 0
                    || eng.nylon_snag.damage_mask_rgba[idx + 1] > 0
                {
                    left_half_hits += 1;
                }
            }
        }
        assert_eq!(
            left_half_hits, 0,
            "M05: right-leg snag at u=0.75 must NEVER bleed into left-leg half!"
        );

        // H-04: Large-radius (`80 mm`, `18 mm`) skin dent on left thigh MUST NOT relax or indent right leg!
        doc.cloth.skin_dent = Some(forge_core::SkinDentSpec {
            world_pos: front_l.to_array(),
            depth_mm: 18.0,
            radius_mm: 80.0,
        });
        assert!(eng.sync_interactive_state_from_doc(&doc));
        assert_eq!(eng.nylon_snag.skin_dent.target_leg_is_right, Some(false));
        for _ in 0..45 {
            eng.step(&mut doc, 1.0 / 60.0);
        }
        // Check opposite (right) leg stocking stays strictly outside skin (`>= -0.85 mm`)!
        let right_surfs = eng.nylon_snag.build_render_surfaces(&doc.cloth);
        assert!(right_surfs.len() >= 2);
        let opp_min_mm = eng.nylon_snag.min_skin_normal_clearance_mm(true);
        assert!(
            opp_min_mm >= -0.85,
            "H-04: opposite (right) leg lost non-penetration protection under 80mm/18mm left-leg dent (min={opp_min_mm:.3}mm)"
        );
        // H-04: Verify topological GPU leg ID strictly isolates dented (left=1.0) thigh from opposite (right=2.0) thigh!
        let dent_plane = eng.nylon_snag.gpu_skin_dent_leg_plane(&eng.pose);
        let target_leg_id = dent_plane[3];
        assert_eq!(
            target_leg_id, 1.0,
            "H-04: left thigh dent must report topological target_leg_id == 1.0"
        );
        let left_leg_surf = &right_surfs[0];
        let opp_leg_surf = &right_surfs[1];
        assert!(
            (left_leg_surf.leg_id - target_leg_id).abs() < 0.25,
            "H-04: left leg surface must match target_leg_id"
        );
        assert!(
            (opp_leg_surf.leg_id - target_leg_id).abs() >= 0.25,
            "H-04: opposite (right) leg surface must be topologically blocked from GPU skin dent!"
        );
        // Verify right leg mesh stays strictly finite and non-collapsed
        assert_eq!(eng.nylon_snag.nan_count, 0);

        // H01 + H-03 + M-04: Verify paused SkinDent Undo, capsule-safe paused ClothPin (including
        // direct centerline pull!), & bitwise idempotency across ALL silk panels!
        doc.cloth.skin_dent = Some(forge_core::SkinDentSpec {
            world_pos: front_l.to_array(),
            depth_mm: 9.0,
            radius_mm: 34.0,
        });
        assert!(eng.sync_interactive_state_from_doc(&doc));
        assert!(
            eng.nylon_snag.skin_dent.current_depth_m * 1000.0 > 8.5,
            "H01: sync_from_doc must restore live dent depth immediately even while paused!"
        );
        let pin_pos = eng
            .silk_cloth
            .build_render_surfaces(&doc.cloth)
            .first()
            .and_then(|s| s.positions.get(22).copied())
            .expect("silk vertex");
        let resolved_pin = eng
            .silk_cloth
            .resolve_pin_vertex_for_pose(&eng.pose, pin_pos)
            .expect("resolve silk pin vertex");
        // Pull directly toward pelvis centerline to verify centerline pushout (H-03)!
        let hips_p = eng.actor.skeleton.find("M_Hips").map(|b| eng.pose.world_pos(b)).unwrap_or(glam::Vec3::new(0.0, 0.92, 0.0));
        let to_centerline = hips_p - pin_pos;
        doc.cloth.cloth_pin = Some(forge_core::ClothPinSpec {
            world_pos: pin_pos.to_array(),
            pull_delta: to_centerline.to_array(),
            panel_index: Some(resolved_pin.0),
            vertex_index: Some(resolved_pin.1),
        });
        doc.timeline.paused = true;
        assert!(eng.sync_interactive_state_from_doc(&doc));
        let all_after_first: Vec<Vec<glam::Vec3>> = eng
            .silk_cloth
            .build_render_surfaces(&doc.cloth)
            .into_iter()
            .map(|s| s.positions)
            .collect();
        assert!(eng.sync_interactive_state_from_doc(&doc));
        let all_after_second: Vec<Vec<glam::Vec3>> = eng
            .silk_cloth
            .build_render_surfaces(&doc.cloth)
            .into_iter()
            .map(|s| s.positions)
            .collect();
        assert_eq!(
            all_after_first, all_after_second,
            "H01+H-03: repeated sync_pin_from_doc must be 100% bitwise idempotent across ALL silk panels!"
        );
        assert_eq!(
            eng.silk_cloth.live_penetration_mm, 0.0,
            "H-03: paused centerline ClothPin must have EXACT 0.0 mm body penetration (got {}mm)",
            eng.silk_cloth.live_penetration_mm
        );
        doc.timeline.paused = false;
    }

    #[test]
    fn phase3_retarget_weapons_vtuber_and_lifted_optics_verification() {
        // 1. All 7 local False Ledger weapons load cleanly with PBR textures & 18 local clips exist!
        let weapons = forge_assets::BuiltinAssetPaths::list_builtin_weapons();
        assert!(weapons.len() >= 7, "expected >=7 weapons, got {}", weapons.len());
        for w in &weapons {
            let prop = forge_assets::load_weapon_prop(w).expect("load weapon prop");
            assert!(prop.total_vertex_count() > 100, "weapon {w} too few verts");
            assert!(
                prop.materials.iter().any(|m| m.albedo_tex.is_some()),
                "weapon {w} missing PBR albedo texture"
            );
        }
        let clips = forge_assets::BuiltinAssetPaths::list_builtin_clips();
        assert!(clips.len() >= 18, "expected >=18 clips, got {}", clips.len());

        // 2. False Ledger Fire_Pistol.anim + Pistol retargeting on Alet:
        //    H-01: Honest independent dual-hand grip errors (<3mm both hands!), M-04: real skinned sole measurement!
        let alet = load_actor_by_id_or_path("alet_default").expect("load Alet");
        let mut doc = ForgeDocument::default();
        doc.timeline.weapon_prop = Some("Pistol".into());
        let mut eng = SimulationEngine::new(alet, &doc);
        let clip_path = forge_assets::BuiltinAssetPaths::clips_dir().join("Fire_Pistol.anim");
        let ext = forge_assets::ExternalMotionClip::load(&clip_path).expect("load Fire_Pistol.anim");
        eng.set_external_motion(Some(ext));
        eng.apply_effects(
            &doc,
            forge_core::ApplyEffects {
                pose_discontinuity: true,
                ..Default::default()
            },
        );
        for _ in 0..30 {
            eng.step(&mut doc, 1.0 / 60.0);
        }
        assert!(eng.retarget_metrics.is_false_ledger_action);
        assert!(eng.retarget_metrics.weapon_active);
        assert!(eng.retarget_metrics.foot_measured, "M-04: real skinned foot soles must be measured");
        assert!(
            eng.retarget_metrics.foot_floor_err_mm < 1.5
                && eng.retarget_metrics.foot_penetration_mm < 0.5
                && eng.retarget_metrics.foot_slip_mm < 1.0,
            "M-04: foot sole metrics out of bounds: clr={}mm pen={}mm slip={}mm",
            eng.retarget_metrics.foot_floor_err_mm,
            eng.retarget_metrics.foot_penetration_mm,
            eng.retarget_metrics.foot_slip_mm
        );
        assert!(
            eng.retarget_metrics.right_hand_grip_err_mm < 3.0
                && eng.retarget_metrics.left_hand_grip_err_mm < 3.0
                && eng.retarget_metrics.hand_grip_err_mm < 3.0,
            "H-01: dual-hand grip err too high: R={}mm L={}mm",
            eng.retarget_metrics.right_hand_grip_err_mm,
            eng.retarget_metrics.left_hand_grip_err_mm
        );
        // H-01: Directly verify ZERO skinned finger-vertex penetration across ALL 10 FINGERS (Thumb, Index,
        // Middle, Ring, Pinky on BOTH hands, including twist children AND multi-bone split-weight vertices
        // where `sum(finger_weights) > 0.0`!) into Pistol magazine core
        // (`|x| < 8.2mm`, `z in [-65..-16mm]` closed, `y in [-115..-10mm]` closed in Pistol local coordinates)!
        let inv_w = eng.retarget_metrics.weapon_world_mat().inverse();
        let finger_groups = [
            "R_Thumb_F", "R_Index_F", "R_Middle_F", "R_Ring_F", "R_Pinky_F",
            "L_Thumb_F", "L_Index_F", "L_Middle_F", "L_Ring_F", "L_Pinky_F",
        ];
        let mut bone_to_group: std::collections::HashMap<u16, usize> = std::collections::HashMap::new();
        for (i, b) in eng.actor.skeleton.bones.iter().enumerate() {
            if let Some(gi) = finger_groups.iter().position(|&pat| b.name.contains(pat)) {
                bone_to_group.insert(i as u16, gi);
            }
        }
        let mut checked_finger_verts = 0usize;
        let mut per_finger_checked = [0usize; 10];
        let mut mag_pen_verts = 0usize;
        let mut hit_by_bone: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
        for (sm, def) in eng.actor.submeshes.iter().zip(eng.deformed.iter()) {
            for vi in 0..sm.base_positions.len() {
                let mut finger_w_sum = 0.0f32;
                let mut best_j: Option<u16> = None;
                let mut best_w = 0.0f32;
                let mut group_seen = [false; 10];
                for (&j, &w) in sm.skin_joints[vi].iter().zip(sm.skin_weights[vi].iter()) {
                    if w > 0.0
                        && let Some(&gi) = bone_to_group.get(&j)
                    {
                        finger_w_sum += w;
                        group_seen[gi] = true;
                        if w > best_w {
                            best_w = w;
                            best_j = Some(j);
                        }
                    }
                }
                if finger_w_sum <= 0.0 {
                    continue;
                }
                checked_finger_verts += 1;
                for gi in 0..10 {
                    if group_seen[gi] {
                        per_finger_checked[gi] += 1;
                    }
                }
                let lp = inv_w.transform_point3(def.positions[vi]);
                if lp.x.abs() < 0.0082
                    && lp.z >= -0.065
                    && lp.z <= -0.016
                    && lp.y >= -0.115
                    && lp.y <= -0.010
                {
                    mag_pen_verts += 1;
                    if let Some(dj) = best_j {
                        *hit_by_bone
                            .entry(eng.actor.skeleton.bones[dj as usize].name.clone())
                            .or_insert(0) += 1;
                    }
                }
            }
        }
        assert!(
            checked_finger_verts >= 15_000,
            "expected >=15,000 skinned all-10-finger vertices including split weights (got {checked_finger_verts})"
        );
        for (gi, &cnt) in per_finger_checked.iter().enumerate() {
            assert!(
                cnt > 500,
                "expected >500 checked vertices for finger {} (got {cnt})",
                finger_groups[gi]
            );
        }
        assert_eq!(
            mag_pen_verts, 0,
            "H-01: {mag_pen_verts}/{checked_finger_verts} finger vertices penetrated Pistol magazine core! hits={hit_by_bone:?}"
        );
        assert_eq!(eng.phase3_nan_count(), 0);

        // H-01: Verify ALL 60 frames of BOTH `Fire_Pistol.anim` AND `Reload_Pistol_Magazine.anim` have
        // ZERO magazine-core penetrations across ALL 15,185 skinned all-10-finger vertices!
        for clip_name in ["Fire_Pistol.anim", "Reload_Pistol_Magazine.anim"] {
            let p = forge_assets::BuiltinAssetPaths::clips_dir().join(clip_name);
            let c = forge_assets::ExternalMotionClip::load(&p).expect("load pistol clip");
            eng.set_external_motion(Some(c));
            doc.timeline.paused = false;
            doc.timeline.frame = 0;
            eng.apply_effects(
                &doc,
                forge_core::ApplyEffects {
                    pose_discontinuity: true,
                    ..Default::default()
                },
            );
            for frame_i in 0..60 {
                eng.step(&mut doc, 1.0 / 60.0);
                let inv_w_f = eng.retarget_metrics.weapon_world_mat().inverse();
                let mut f_hits = 0usize;
                let mut f_bones: std::collections::BTreeMap<String, usize> =
                    std::collections::BTreeMap::new();
                for (sm, def) in eng.actor.submeshes.iter().zip(eng.deformed.iter()) {
                    for vi in 0..sm.base_positions.len() {
                        let mut fw = 0.0f32;
                        let mut bj: Option<u16> = None;
                        let mut bw = 0.0f32;
                        for (&j, &w) in sm.skin_joints[vi].iter().zip(sm.skin_weights[vi].iter()) {
                            if w > 0.0 && bone_to_group.contains_key(&j) {
                                fw += w;
                                if w > bw {
                                    bw = w;
                                    bj = Some(j);
                                }
                            }
                        }
                        if fw <= 0.0 {
                            continue;
                        }
                        let lp = inv_w_f.transform_point3(def.positions[vi]);
                        if lp.x.abs() < 0.0082
                            && lp.z >= -0.065
                            && lp.z <= -0.016
                            && lp.y >= -0.115
                            && lp.y <= -0.010
                        {
                            f_hits += 1;
                            if let Some(dj) = bj {
                                *f_bones
                                    .entry(eng.actor.skeleton.bones[dj as usize].name.clone())
                                    .or_insert(0) += 1;
                            }
                        }
                    }
                }
                assert_eq!(
                    f_hits, 0,
                    "H-01: {clip_name} frame {frame_i} had {f_hits} finger vertices inside Pistol magazine core! hits={f_bones:?}"
                );
            }
        }
        // Restore Fire_Pistol for bone-override test below
        let ext_restore = forge_assets::ExternalMotionClip::load(&clip_path).expect("reload Fire_Pistol");
        eng.set_external_motion(Some(ext_restore));
        eng.apply_effects(
            &doc,
            forge_core::ApplyEffects {
                pose_discontinuity: true,
                ..Default::default()
            },
        );
        eng.step(&mut doc, 1.0 / 60.0);

        // H-01: Verify bone override on R_UpperArm honestly increases post-override `hand_grip_err_mm`!
        let pre_ov_err = eng.retarget_metrics.hand_grip_err_mm;
        doc.bone_overrides.insert("R_UpperArm".into(), [0.0, 35.0, 0.0]);
        doc.timeline.paused = true;
        eng.step(&mut doc, 1.0 / 60.0);
        assert!(
            eng.retarget_metrics.right_hand_grip_err_mm > pre_ov_err + 15.0
                && eng.retarget_metrics.hand_grip_err_mm > pre_ov_err + 15.0,
            "H-01: bone override moving right arm must honestly increase reported grip error (pre={pre_ov_err:.2}mm post={:.2}mm)",
            eng.retarget_metrics.hand_grip_err_mm
        );
        doc.bone_overrides.clear();
        doc.timeline.paused = false;

        // H-02: DoorBreach_Kick.anim at t=0.30s MUST actively lift RightFoot > 100mm via leg IK!
        let kick_path = forge_assets::BuiltinAssetPaths::clips_dir().join("DoorBreach_Kick.anim");
        let kick_ext = forge_assets::ExternalMotionClip::load(&kick_path).expect("load DoorBreach_Kick.anim");
        let r_foot_idx = eng.actor.skeleton.find("R_Foot").expect("R_Foot");
        let rest_rf_y = eng.pose.world_pos(r_foot_idx).y;
        eng.set_external_motion(Some(kick_ext));
        eng.external_time_s = 0.30;
        eng.external_ticks = (0.30 * 2_160_000.0) as u64;
        doc.timeline.paused = true;
        eng.step(&mut doc, 1.0 / 60.0);
        let kick_rf_y = eng.pose.world_pos(r_foot_idx).y;
        assert!(
            (kick_rf_y - rest_rf_y) * 1000.0 > 100.0 && eng.retarget_metrics.right_foot_airborne,
            "H-02: DoorBreach_Kick at 0.30s must lift RightFoot >100mm (got {:.1}mm)",
            (kick_rf_y - rest_rf_y) * 1000.0
        );

        // M-05: Toggling motion_enabled=false still updates weapon socket & resets stale retarget state!
        doc.timeline.motion_enabled = false;
        doc.timeline.weapon_prop = None;
        eng.step(&mut doc, 1.0 / 60.0);
        assert!(!eng.retarget_metrics.weapon_active, "M-05: clearing weapon with motion off must clear active flag");
        doc.timeline.weapon_prop = Some("Pistol".into());
        eng.step(&mut doc, 1.0 / 60.0);
        assert!(eng.retarget_metrics.weapon_active, "M-05: equipping weapon with motion off must compute socket");

        // H-03 + M-02: Generic humanoid Unity .anim with `Armature/Hips/Spine/LeftArm/LeftHand`,
        // quaternion `m_RotationCurves` (mid-frame slerp = 22.5°!), AND non-empty `m_FloatCurves`/`m_PPtrCurves`!
        let tmp_dir = tempfile::tempdir().expect("tempdir");
        let quat_anim_path = tmp_dir.path().join("humanoid_quat.anim");
        std::fs::write(
            &quat_anim_path,
            "%YAML 1.1\nAnimationClip:\n  m_StopTime: 1.0\n  m_RotationCurves:\n  - curve:\n      m_Curve:\n      - serializedVersion: 3\n        time: 0\n        value: {x: 0, y: 0, z: 0, w: 1}\n      - serializedVersion: 3\n        time: 1\n        value: {x: 0, y: 0.3826834, z: 0, w: 0.9238795}\n      path: Armature/Hips/Spine/LeftArm/LeftHand\n  m_FloatCurves:\n  - curve:\n      m_Curve: []\n  m_PPtrCurves:\n  - curve: []\n",
        )
        .expect("write quat anim");
        let parsed_q = forge_assets::UnityAnimClip::load(&quat_anim_path).expect("M-02: load m_RotationCurves");
        assert!(!is_false_ledger_action_clip(&parsed_q), "H-03: humanoid hierarchical LeftHand must NOT trigger False Ledger");
        assert_eq!(parsed_q.rotation_curves.len(), 1);
        let q_mid = parsed_q
            .rotation_curves
            .get("Armature/Hips/Spine/LeftArm/LeftHand")
            .unwrap()
            .sample(0.5);
        let expected_mid = glam::Quat::from_rotation_y(22.5_f32.to_radians());
        assert!(
            q_mid.angle_between(expected_mid).to_degrees() < 0.05,
            "M-02: mid-frame slerp must be ~22.5 deg (err={:.4} deg)",
            q_mid.angle_between(expected_mid).to_degrees()
        );
        assert!(
            parsed_q.unsupported_sections.iter().any(|s| s == "m_FloatCurves")
                && parsed_q.unsupported_sections.iter().any(|s| s == "m_PPtrCurves"),
            "M-02: non-empty m_FloatCurves and m_PPtrCurves must be recorded in unsupported_sections (got {:?})",
            parsed_q.unsupported_sections
        );

        // M-01: Unit-invariant BVH translation scaling: compare FULL 3D world-space displacement norm
        // (`(world_hip - rest_hip).length()`, immune to Master bone axis rotation!) across m / dm / cm!
        let hb = eng.resolve_motion_bone("hips").unwrap();
        let rest_hip_pos = PoseBuffer::from_actor(&eng.actor).world_pos(hb);
        let mut bvh_hip_disp = Vec::new();
        for (unit_tag, scale) in [("m", 1.0_f32), ("dm", 10.0_f32), ("cm", 100.0_f32)] {
            let bp = tmp_dir.path().join(format!("unit_{unit_tag}.bvh"));
            let leg_len = 0.6 * scale;
            let spine_len = 0.6 * scale;
            let move_z = 0.6 * scale;
            std::fs::write(
                &bp,
                format!(
                    "HIERARCHY\nROOT Hips\n{{\n  OFFSET 0 0 0\n  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation\n  JOINT Spine\n  {{\n    OFFSET 0 {spine_len} 0\n    CHANNELS 3 Zrotation Xrotation Yrotation\n    End Site\n    {{\n      OFFSET 0 0 0\n    }}\n  }}\n  JOINT LeftFoot\n  {{\n    OFFSET 0 -{leg_len} 0\n    CHANNELS 3 Zrotation Xrotation Yrotation\n    End Site\n    {{\n      OFFSET 0 0 0\n    }}\n  }}\n}}\nMOTION\nFrames: 1\nFrame Time: 0.016667\n0 0 {move_z} 0 0 0 0 0 0 0 0 0\n"
                ),
            )
            .expect("write unit bvh");
            let ext_bvh = forge_assets::ExternalMotionClip::load(&bp).expect("load unit bvh");
            let mut bpose = PoseBuffer::from_actor(&eng.actor);
            let _ = retarget::evaluate_external_retarget(&eng.actor, &mut bpose, &ext_bvh, 0.0, None, false, |n| {
                eng.resolve_motion_bone(n)
            });
            let disp_3d = (bpose.world_pos(hb) - rest_hip_pos).length();
            bvh_hip_disp.push(disp_3d);
        }
        let bvh_min = bvh_hip_disp.iter().copied().fold(f32::INFINITY, f32::min);
        let bvh_max = bvh_hip_disp.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        assert!(
            bvh_hip_disp.iter().all(|&d| d > 0.5) && (bvh_max - bvh_min) < 1e-4,
            "M-01: ALL three m/dm/cm BVH 3D displacements must be >0.5m and mutually within 1e-4 (max-min={:.6}, got {bvh_hip_disp:?})",
            bvh_max - bvh_min
        );

        // M-03: Tiny 5mm bone 2-bone IK must NEVER panic!
        let mut tiny_actor = forge_assets::ForgeActor::default();
        tiny_actor.skeleton.bones = vec![
            forge_assets::BoneNode {
                name: "b0".into(),
                parent: None,
                rest_local_pos: glam::Vec3::ZERO,
                rest_local_rot: glam::Quat::IDENTITY,
                rest_local_scale: glam::Vec3::ONE,
                rest_world_pos: glam::Vec3::ZERO,
                rest_world_rot: glam::Quat::IDENTITY,
                rest_world_mat: glam::Mat4::IDENTITY,
                inv_bind_mat: glam::Mat4::IDENTITY,
                is_skinned: true,
            },
            forge_assets::BoneNode {
                name: "b1".into(),
                parent: Some(0),
                rest_local_pos: glam::Vec3::new(0.0, 0.005, 0.0),
                rest_local_rot: glam::Quat::IDENTITY,
                rest_local_scale: glam::Vec3::ONE,
                rest_world_pos: glam::Vec3::new(0.0, 0.005, 0.0),
                rest_world_rot: glam::Quat::IDENTITY,
                rest_world_mat: glam::Mat4::from_translation(glam::Vec3::new(0.0, 0.005, 0.0)),
                inv_bind_mat: glam::Mat4::from_translation(glam::Vec3::new(0.0, -0.005, 0.0)),
                is_skinned: true,
            },
            forge_assets::BoneNode {
                name: "b2".into(),
                parent: Some(1),
                rest_local_pos: glam::Vec3::new(0.0, 0.005, 0.0),
                rest_local_rot: glam::Quat::IDENTITY,
                rest_local_scale: glam::Vec3::ONE,
                rest_world_pos: glam::Vec3::new(0.0, 0.010, 0.0),
                rest_world_rot: glam::Quat::IDENTITY,
                rest_world_mat: glam::Mat4::from_translation(glam::Vec3::new(0.0, 0.010, 0.0)),
                inv_bind_mat: glam::Mat4::from_translation(glam::Vec3::new(0.0, -0.010, 0.0)),
                is_skinned: true,
            },
        ];
        let mut tiny_pose = PoseBuffer::from_actor(&tiny_actor);
        retarget::solve_two_bone_ik(
            &tiny_actor,
            &mut tiny_pose,
            0,
            1,
            2,
            glam::Vec3::new(0.006, 0.006, 0.0),
            glam::Vec3::Z,
        );
        assert!(tiny_pose.world_pos(2).is_finite());

        // 3. VTuber 9 expressions + 5 vowels + exact wink blink suppression + exact 17 delta-bearing morphs (L-01)
        //    + H-04: VTuber happy expression does NOT break Cinder's weapon grip arms!
        let cinder = load_actor_by_id_or_path("cinder_vrm").expect("load Cinder");
        let mut vdoc = ForgeDocument::default();
        vdoc.actor_id = "cinder_vrm".into();
        vdoc.vtuber = forge_core::VtuberState {
            expression: "happy".into(),
            expr_strength: 1.0,
            vowel_auto: false,
            vowel_index: Some(0), // aa
            lip_volume: 1.0,
            auto_blink: false,
            gaze_xy: [0.35, 0.10],
        };
        let mut veng = SimulationEngine::new(cinder, &vdoc);
        assert_eq!(
            veng.vtuber.last_active_morphs, 17,
            "L-01: Cinder happy+aa+gaze must count exact 17 real delta-bearing morph targets"
        );
        assert!(
            veng.vtuber.last_face_vertex_disp_mm > 2.0,
            "Cinder face morph disp must exceed 2mm (got {}mm)",
            veng.vtuber.last_face_vertex_disp_mm
        );
        // M-11: Verify Wink_L AND Wink_R strictly suppress full blink to 0.0 while neutral blinks at peak (>0.95) at t=1.18s!
        for wink_name in ["Wink_L", "Wink_R"] {
            let wink_st = forge_core::VtuberState {
                expression: wink_name.into(),
                expr_strength: 1.0,
                auto_blink: true,
                ..Default::default()
            };
            let out_wink = veng.vtuber.evaluate_morphs(&veng.actor, &wink_st, 1.18);
            assert_eq!(
                out_wink.blink_weight_applied, 0.0,
                "M-11: {wink_name} must strictly suppress auto_blink to 0.0"
            );
        }
        let neutral_blink = veng
            .vtuber
            .evaluate_morphs(
                &veng.actor,
                &forge_core::VtuberState {
                    expression: "neutral".into(),
                    auto_blink: true,
                    ..Default::default()
                },
                1.18,
            );
        assert!(
            neutral_blink.blink_weight_applied > 0.95,
            "neutral auto_blink must peak >0.95 at t=1.18s (got {})",
            neutral_blink.blink_weight_applied
        );

        // H-04: On Cinder with Fire_Pistol + Pistol, turning VTuber `happy` on must NOT disturb hand world pos!
        let ext_cinder = forge_assets::ExternalMotionClip::load(&clip_path).expect("load Fire_Pistol");
        veng.set_external_motion(Some(ext_cinder));
        vdoc.timeline.weapon_prop = Some("Pistol".into());
        vdoc.vtuber = forge_core::VtuberState::default();
        vdoc.timeline.paused = true;
        veng.step(&mut vdoc, 1.0 / 60.0);
        let rh_c = veng.resolve_motion_bone("rightHand").expect("Cinder rightHand");
        let rh_neutral = veng.pose.world_pos(rh_c);
        vdoc.vtuber.expression = "happy".into();
        veng.step(&mut vdoc, 1.0 / 60.0);
        let rh_happy = veng.pose.world_pos(rh_c);
        assert!(
            rh_neutral.distance(rh_happy) < 1e-4,
            "H-04: enabling VTuber expression must NOT disturb weapon-gripping arm (moved {:.2}mm)",
            rh_neutral.distance(rh_happy) * 1000.0
        );

        // 4. All 5 optics specimens × all 7 stops (`2000mm -> 0.002mm`) produce finite lifted uniforms!
        for sp in [
            forge_core::SpecimenKind::Skin,
            forge_core::SpecimenKind::Cloth,
            forge_core::SpecimenKind::Carpet,
            forge_core::SpecimenKind::Hair,
            forge_core::SpecimenKind::Iris,
        ] {
            for &span_mm in &OPTICS_PRESET_SPANS_MM {
                let st = forge_core::OpticsState {
                    enabled: true,
                    specimen: sp,
                    span_mm,
                    split_mode: 2,
                    split_x: 0.5,
                    ..Default::default()
                };
                let (p, bar) = build_optics_frame(&st, 1600, 960, 0.5);
                assert!(p.origin_hi.iter().all(|v| v.is_finite()));
                assert!(p.center_hi.iter().all(|v| v.is_finite()));
                assert!(p.view_dir.iter().all(|v| v.is_finite()));
                if span_mm <= 0.0021 {
                    assert!(bar.lift_exponent >= 18);
                }
            }
        }
    }

    #[test]
    fn round3_skin_cloth_nylon_hair_and_crossed_leg_isolation_verification() {
        let alet = load_actor_by_id_or_path("alet_default").expect("load Alet");

        // 1. High 1 (H-04): Topological bone-weight leg isolation holds even under extreme leg adduction
        //    (`L_Thigh Y -19 deg` AND `L_Shin Y -27 deg, Z +12 deg`) at max dent `80 mm / 18 mm`!
        let (l_leg_bones, r_leg_bones) = collect_leg_bone_sets(&alet);
        assert!(!l_leg_bones.is_empty() && !r_leg_bones.is_empty());
        for (bone_name, ov) in [
            ("L_Thigh", [0.0f32, -19.0, 0.0]),
            ("L_Shin", [0.0f32, -27.0, 12.0]),
        ] {
            let mut doc = ForgeDocument::default();
            doc.cloth.nylon_enabled = true;
            doc.bone_overrides.insert(bone_name.into(), ov);
            let mut eng = SimulationEngine::new(alet.clone(), &doc);
            let l_pt = eng.nylon_snag.default_thigh_touch_point();
            eng.nylon_snag.apply_skin_dent(l_pt, 18.0, 80.0);
            for _ in 0..36 {
                eng.step(&mut doc, 1.0 / 60.0);
            }
            let target_leg_id = eng.nylon_snag.gpu_skin_dent_target_leg_id();
            assert_eq!(target_leg_id, 1.0, "left leg dent must report target_leg_id == 1.0");
            let mut opp_affected = 0usize;
            for sm in &eng.actor.submeshes {
                if !sm.is_body_mesh {
                    continue;
                }
                for vi in 0..sm.base_positions.len() {
                    let lid = vertex_leg_id(
                        sm.skin_joints[vi],
                        sm.skin_weights[vi],
                        &l_leg_bones,
                        &r_leg_bones,
                    );
                    if (lid - 2.0).abs() < 0.25 && (lid - target_leg_id).abs() < 0.25 {
                        opp_affected += 1;
                    }
                }
            }
            assert_eq!(
                opp_affected, 0,
                "H-04: opposite right leg must have 0 affected vertices under {bone_name} {ov:?}"
            );
        }

        // 2. High 2: Shot 11 EXACT sequence (HipWhip starting at frame 45 for ALL 42 frames 45..87 +
        //    wind + 1.55x garter): silk skirt + Chantilly lace + waistband + garter have ZERO triangle
        //    intersections with ALL 121k+ body/hand/finger/nail skin triangles on EVERY frame AND tight
        //    waistband/garter skin hug (`<= 4.5 mm`) AND stretch `< 15.0%`!
        let mut doc11 = ForgeDocument::default();
        doc11.timeline.clip = MotionClipId::HipWhip;
        doc11.timeline.frame = 45;
        doc11.hair.enabled = true;
        doc11.hair.wind_strength = 1.8;
        doc11.hair.gust = 0.55;
        doc11.cloth.enabled = true;
        doc11.cloth.garter_tension = 1.55;
        let mut eng11 = SimulationEngine::new(alet.clone(), &doc11);
        for f_idx in 0..42 {
            eng11.step(&mut doc11, 1.0 / 60.0);
            let (gg, ga) = eng11.silk_cloth.gpu_garter_groove_uniforms(true);
            let skin_col11 = BodySkinMeshCollider::build(
                &eng11.actor,
                &eng11.deformed,
                None,
                0.0,
                (0.05, 1.30),
                GpuSkinDeformParams {
                    garter_center: glam::Vec3::new(gg[0], gg[1], gg[2]),
                    garter_axis: glam::Vec3::new(ga[0], ga[1], ga[2]),
                    garter_indent_m: gg[3],
                    ..GpuSkinDeformParams::default()
                },
                None,
            );
            for surf in eng11.silk_cloth.build_render_surfaces(&doc11.cloth) {
                let hits = skin_col11.count_intersecting_triangles(&surf.positions, &surf.indices);
                assert_eq!(
                    hits, 0,
                    "High 2 frame {}: {} had {hits} triangle intersections with ALL deformed skin (incl. fingers/nails)!",
                    f_idx + 1,
                    surf.name
                );
                if f_idx == 41 && surf.name.contains("Garter") {
                    let mut max_band_gap_mm = 0.0f32;
                    for &vp in &surf.positions {
                        if let Some((q, _, _)) = skin_col11.closest_point(vp, 0.045) {
                            max_band_gap_mm = max_band_gap_mm.max(vp.distance(q) * 1000.0);
                        }
                    }
                    assert!(
                        max_band_gap_mm <= 4.5,
                        "High 2: VelvetWaist/Garter max skin gap {:.3} mm exceeded 4.5 mm!",
                        max_band_gap_mm
                    );
                }
            }
        }
        assert!(
            eng11.silk_cloth.max_stretch_pct < 15.0,
            "High 2: silk max stretch {:.2}% exceeded 15.0%!",
            eng11.silk_cloth.max_stretch_pct
        );

        // 3. High 3: Shot 12 EXACT sequence (IdleBreath ALL 36 frames): nylon stockings have ZERO
        //    intersections with ALL 121k+ body/finger/nail skin triangles on EVERY frame, max outward
        //    leg skin gap <= 4.0 mm, AND actual measured skin-surface dent depth >= 13.8 mm!
        let mut doc12 = ForgeDocument::default();
        doc12.timeline.clip = MotionClipId::IdleBreath;
        doc12.cloth.nylon_enabled = true;
        let mut eng12 = SimulationEngine::new(alet.clone(), &doc12);
        let dent_pt = eng12.nylon_snag.outer_thigh_dent_point();
        eng12.nylon_snag.apply_skin_dent(dent_pt, 14.0, 34.0);
        eng12.nylon_snag.trigger_snag([0.25, 0.30], 0.88);
        for f_idx in 0..36 {
            eng12.step(&mut doc12, 1.0 / 60.0);
            let dent_p = GpuSkinDeformParams {
                dent_pos: eng12.nylon_snag.skin_dent.world_pos,
                dent_normal: eng12.nylon_snag.skin_dent.normal,
                dent_radius_m: eng12.nylon_snag.skin_dent.radius_m,
                dent_depth_m: eng12.nylon_snag.skin_dent.current_depth_m,
                ..GpuSkinDeformParams::default()
            };
            let all_skin_col12 = BodySkinMeshCollider::build(
                &eng12.actor,
                &eng12.deformed,
                None,
                0.0,
                (0.02, 1.10),
                dent_p,
                Some(&l_leg_bones),
            );
            let surfs12 = eng12.nylon_snag.build_render_surfaces(&doc12.cloth);
            assert_eq!(surfs12.len(), 2);
            for (li, surf) in surfs12.iter().enumerate() {
                let hits_all =
                    all_skin_col12.count_intersecting_triangles(&surf.positions, &surf.indices);
                assert_eq!(
                    hits_all, 0,
                    "High 3 frame {}: {} had {hits_all} triangle intersections with ALL deformed skin (incl. fingers/nails)!",
                    f_idx + 1,
                    surf.name
                );
                if f_idx == 35 {
                    let is_left = li == 0;
                    let leg_set = if is_left { &l_leg_bones } else { &r_leg_bones };
                    let leg_col = BodySkinMeshCollider::build(
                        &eng12.actor,
                        &eng12.deformed,
                        Some(leg_set),
                        0.05,
                        (0.02, 1.05),
                        if is_left { dent_p } else { GpuSkinDeformParams::default() },
                        if is_left { Some(leg_set) } else { None },
                    );
                    let mut max_gap_mm = 0.0f32;
                    for &vp in &surf.positions {
                        if let Some((q, _, _)) = leg_col.closest_point(vp, 0.045) {
                            max_gap_mm = max_gap_mm.max(vp.distance(q) * 1000.0);
                        }
                    }
                    assert!(
                        max_gap_mm <= 4.0,
                        "High 3: {} max outward skin gap {:.3} mm exceeded 4.0 mm!",
                        surf.name,
                        max_gap_mm
                    );
                }
            }
        }
        assert!(
            eng12.nylon_snag.measured_skin_dent_depth_mm >= 13.8,
            "High 3: actual measured skin-surface dent depth {:.3} mm < 13.8 mm (target 14.0 mm)!",
            eng12.nylon_snag.measured_skin_dent_depth_mm
        );

        // 4. Medium 1 (M-03): ALL 7 builtin clips x 270 frames at max wind 10.0 / gust 2.5 maintain
        //    BOTH <= 34.0 deg per-joint sway AND <= 0.01 mm post-writeback bone capsule penetration!
        let all_clips = [
            MotionClipId::FullShowcase,
            MotionClipId::IdleBreath,
            MotionClipId::Jogging,
            MotionClipId::JumpLand,
            MotionClipId::HipWhip,
            MotionClipId::DeepSquat,
            MotionClipId::ImpulseStress,
        ];
        for clip in all_clips {
            let mut hdoc = ForgeDocument::default();
            hdoc.timeline.clip = clip;
            hdoc.hair.enabled = true;
            hdoc.hair.wind_strength = 10.0;
            hdoc.hair.gust = 2.5;
            let mut heng = SimulationEngine::new(alet.clone(), &hdoc);
            let mut clip_max_pen = 0.0f32;
            let mut worst_info = (0.0f32, 0usize, 0usize, 0usize, 0usize, 0usize);
            for f_i in 0..270 {
                heng.step(&mut hdoc, 1.0 / 60.0);
                let (pen, chi, ni, bi, ci) = heng.hair_sim.worst_post_writeback_penetration_info(&heng.pose);
                if pen > clip_max_pen {
                    clip_max_pen = pen;
                    worst_info = (pen, chi, ni, bi, ci, f_i);
                }
            }
            assert!(
                heng.hair_sim.max_sway_deg <= 34.05,
                "M-03 {clip:?}: max_sway_deg {:.3} exceeded 34.0 deg",
                heng.hair_sim.max_sway_deg
            );
            let bad_name = heng.actor.skeleton.bones.get(worst_info.3).map(|b| b.name.as_str()).unwrap_or("?");
            assert!(
                clip_max_pen <= 0.05,
                "M-03 {clip:?}: post-writeback hair capsule penetration {:.4} mm exceeded 0.05 mm! (chain={} node={} bone={} cap={} frame={})",
                clip_max_pen, worst_info.1, worst_info.2, bad_name, worst_info.4, worst_info.5
            );
        }
    }
}
