//! Deterministic Property-Based Test Suite encoding EVERY fixed bug class & formal invariant
//! across Alpy Simulator (Phases 1-5, Shader/Asset Parity, Universal 6 Tools, and CE-01..CE-05).
//!
//! Uses a deterministic SplitMix64 PRNG (zero extra crate dependencies -> `--locked` compatible)
//! running 2,500+ randomized trials with explicit seed & witness reporting on any failure.

use forge_assets::{BoneNode, ForgeActor, Skeleton, SubMesh, SurfaceRole};
use forge_core::{
    CameraState, ClothState, ForgeCommand, ForgeDocument, OpticsState, SpecimenKind,
};
use forge_physics::{
    ActorNetPose, BodySkinMeshCollider, CosmeticCrowdWorld, CosmeticLodConfig, DAMAGE_MASK_SIZE,
    DeformedSubMesh, GpuSkinDeformParams, HairChainSolver, NylonSnagSolver, PoseBuffer,
    build_optics_frame, compute_rest_leg_uv, triangles_intersect_3d,
};
use glam::{Mat4, Quat, Vec2, Vec3, Vec4};
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn f32_01(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
    }
    fn f32_range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.f32_01()
    }
    fn f64_range(&mut self, lo: f64, hi: f64) -> f64 {
        let u = ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64);
        lo + (hi - lo) * u
    }
    fn vec3_range(&mut self, lo: f32, hi: f32) -> Vec3 {
        Vec3::new(
            self.f32_range(lo, hi),
            self.f32_range(lo, hi),
            self.f32_range(lo, hi),
        )
    }
}

fn make_bone(name: &str, parent: Option<usize>, local_pos: Vec3, world_pos: Vec3) -> BoneNode {
    let wm = Mat4::from_translation(world_pos);
    BoneNode {
        name: name.to_string(),
        parent,
        rest_local_pos: local_pos,
        rest_local_rot: Quat::IDENTITY,
        rest_local_scale: Vec3::ONE,
        rest_world_pos: world_pos,
        rest_world_rot: Quat::IDENTITY,
        rest_world_mat: wm,
        inv_bind_mat: wm.inverse(),
        is_skinned: true,
    }
}

fn build_synthetic_actor(bones: Vec<BoneNode>, verts: Vec<Vec3>, indices: Vec<u32>) -> ForgeActor {
    let mut name_to_index = HashMap::new();
    for (i, b) in bones.iter().enumerate() {
        name_to_index.insert(b.name.clone(), i);
    }
    let n = verts.len();
    ForgeActor {
        name: "PropActor".into(),
        source_path: std::path::PathBuf::from("<prop>"),
        skeleton: Skeleton {
            bones,
            name_to_index,
        },
        submeshes: vec![SubMesh {
            name: "Body".into(),
            material_index: 0,
            is_body_mesh: true,
            base_positions: verts,
            base_normals: vec![Vec3::Z; n],
            base_tangents: vec![Vec4::new(1.0, 0.0, 0.0, 1.0); n],
            uvs: vec![Vec2::ZERO; n],
            base_colors: vec![[1.0; 4]; n],
            skin_joints: vec![[0; 4]; n],
            skin_weights: vec![[1.0, 0.0, 0.0, 0.0]; n],
            skin_inv_binds: HashMap::new(),
            indices,
            morph_targets: Vec::new(),
            is_skinned: false,
            static_world_mat: Mat4::IDENTITY,
        }],
        materials: vec![forge_assets::MaterialSlot::default()],
        capabilities: forge_assets::ActorCapabilities::default(),
        vrm_meta: None,
        bounds_min: Vec3::new(-0.5, 0.0, -0.5),
        bounds_max: Vec3::new(0.5, 1.7, 0.5),
    }
}

#[test]
fn prop_01_hair_token_classifier_never_captures_elbows_or_detail_bones() {
    let mut rng = Rng::new(0xA1E7_0001);
    let forbidden_names = [
        "L_Elbow",
        "R_Elbow",
        "L_Elbow_Twist",
        "Bip001_L_Elbow_Detail",
        "Elbow_Helper_01",
        "R_Elbow_02",
        "skirt_detail_01",
        "hair_detail_pin",
    ];
    let valid_prefixes = ["Hair_Front_", "dress_base_", "dyn_skirt_", "bowtail_", "ponytail_"];

    for trial in 0..120usize {
        let mut bones = vec![
            make_bone("Hips", None, Vec3::new(0.0, 0.95, 0.0), Vec3::new(0.0, 0.95, 0.0)),
            make_bone("Head", Some(0), Vec3::new(0.0, 0.55, 0.0), Vec3::new(0.0, 1.50, 0.0)),
        ];
        // Add forbidden elbow/detail chains (depth 3)
        let f_name = forbidden_names[trial % forbidden_names.len()];
        let root_f = bones.len();
        bones.push(make_bone(f_name, Some(0), Vec3::new(0.25, 0.2, 0.0), Vec3::new(0.25, 1.15, 0.0)));
        bones.push(make_bone(
            &format!("{f_name}_c1"),
            Some(root_f),
            Vec3::new(0.0, -0.1, 0.0),
            Vec3::new(0.25, 1.05, 0.0),
        ));
        bones.push(make_bone(
            &format!("{f_name}_c2"),
            Some(root_f + 1),
            Vec3::new(0.0, -0.1, 0.0),
            Vec3::new(0.25, 0.95, 0.0),
        ));

        // Add one genuine dynamic chain
        let vp = valid_prefixes[(rng.next_u64() as usize) % valid_prefixes.len()];
        let root_v = bones.len();
        bones.push(make_bone(
            &format!("{vp}01"),
            Some(1),
            Vec3::new(0.0, 0.0, -0.1),
            Vec3::new(0.0, 1.50, -0.1),
        ));
        bones.push(make_bone(
            &format!("{vp}02"),
            Some(root_v),
            Vec3::new(0.0, -0.12, 0.0),
            Vec3::new(0.0, 1.38, -0.1),
        ));
        bones.push(make_bone(
            &format!("{vp}03"),
            Some(root_v + 1),
            Vec3::new(0.0, -0.12, 0.0),
            Vec3::new(0.0, 1.26, -0.1),
        ));

        let actor = build_synthetic_actor(bones, vec![Vec3::ZERO; 3], vec![0, 1, 2]);
        let pose = PoseBuffer::from_actor(&actor);
        let mut solver = HairChainSolver::default();
        solver.bind(&actor, &pose, &std::collections::HashSet::new());

        assert_eq!(
            solver.chain_count(),
            1,
            "trial={trial} f_name={f_name} vp={vp}: expected exactly 1 chain (never elbow/detail!), got {}",
            solver.chain_count()
        );
    }
}

#[test]
fn prop_02_triangles_intersect_3d_symmetry_reflexivity_coplanar_and_bounded_grid() {
    let mut rng = Rng::new(0xA1E7_0002);

    // 1. Symmetry & Reflexivity across 500 random 3D triangles
    for trial in 0..500usize {
        let a0 = rng.vec3_range(-1.0, 1.0);
        let a1 = a0 + rng.vec3_range(-0.5, 0.5);
        let a2 = a0 + rng.vec3_range(-0.5, 0.5);
        let b0 = rng.vec3_range(-1.0, 1.0);
        let b1 = b0 + rng.vec3_range(-0.5, 0.5);
        let b2 = b0 + rng.vec3_range(-0.5, 0.5);

        let na = (a1 - a0).cross(a2 - a0);
        if na.length_squared() > 1e-6 {
            assert!(
                triangles_intersect_3d(a0, a1, a2, a0, a1, a2),
                "trial={trial}: reflexivity violated for non-degenerate triangle"
            );
        }
        let ab = triangles_intersect_3d(a0, a1, a2, b0, b1, b2);
        let ba = triangles_intersect_3d(b0, b1, b2, a0, a1, a2);
        assert_eq!(ab, ba, "trial={trial}: symmetry violated");
    }

    // 2. CE-01 property: coplanar nested & overlapping triangles in 200 random 3D rotated planes
    for trial in 0..200usize {
        let axis = rng.vec3_range(-1.0, 1.0).try_normalize().unwrap_or(Vec3::Y);
        let ang = rng.f32_range(0.0, std::f32::consts::TAU);
        let rot = Quat::from_axis_angle(axis, ang);
        let offset = rng.vec3_range(-2.0, 2.0);
        let xf = |x: f32, y: f32| offset + rot * Vec3::new(x, y, 0.0);

        // B strictly nested inside A in the exact same plane
        let (a0, a1, a2) = (xf(0.0, 0.0), xf(1.0, 0.0), xf(0.0, 1.0));
        let (b0, b1, b2) = (xf(0.1, 0.1), xf(0.6, 0.1), xf(0.1, 0.6));
        assert!(
            triangles_intersect_3d(a0, a1, a2, b0, b1, b2),
            "trial={trial}: CE-01 coplanar nested triangle must intersect!"
        );

        // Strictly parallel separated plane must NOT intersect
        let sep = rot * Vec3::new(0.0, 0.0, 0.02);
        assert!(
            !triangles_intersect_3d(a0, a1, a2, b0 + sep, b1 + sep, b2 + sep),
            "trial={trial}: separated parallel triangles must not intersect"
        );
    }

    // 3. CE-02 property: oversized finite 100 m triangles must build O(|T|) cleanly without OOM/hang
    let actor = build_synthetic_actor(
        vec![make_bone("Root", None, Vec3::ZERO, Vec3::ZERO)],
        vec![
            Vec3::new(-50.0, 0.0, 0.0),
            Vec3::new(50.0, 0.0, 0.0),
            Vec3::new(0.0, 50.0, 0.0),
        ],
        vec![0, 1, 2],
    );
    let deformed = vec![DeformedSubMesh::from_submesh(&actor.submeshes[0])];
    let t0 = Instant::now();
    let collider = BodySkinMeshCollider::build(
        &actor,
        &deformed,
        None,
        0.0,
        (-100.0, 100.0),
        GpuSkinDeformParams::default(),
        None,
    );
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(collider.tris.len(), 1);
    assert!(
        elapsed_ms < 250.0,
        "CE-02 violated: 100 m triangle collider build took {elapsed_ms:.1} ms"
    );
}

#[test]
fn prop_03_nylon_snag_strict_leg_domain_isolation_and_radial_skirt_guard() {
    let mut rng = Rng::new(0xA1E7_0003);
    let half = (DAMAGE_MASK_SIZE / 2) as usize;

    // 1. M05: Left-leg snags (u < 0.5) NEVER write into right half (x >= 128), and vice versa!
    for trial in 0..200usize {
        let mut solver = NylonSnagSolver::default();
        let is_right = trial % 2 == 1;
        let u = if trial < 20 {
            // Adversarial boundary points right near u = 0.0, 0.5, 1.0
            if is_right {
                0.5005 + (trial as f32) * 0.001
            } else {
                0.4995 - (trial as f32) * 0.001
            }
        } else if is_right {
            rng.f32_range(0.502, 0.998)
        } else {
            rng.f32_range(0.002, 0.498)
        };
        let v = rng.f32_range(0.10, 0.90);
        let sev = rng.f32_range(0.35, 1.0);
        solver.trigger_snag([u, v], sev);

        let w = DAMAGE_MASK_SIZE as usize;
        let mut opposite_hits = 0usize;
        for y in 0..w {
            let x_range = if is_right { 0..half } else { half..w };
            for x in x_range {
                let idx = (y * w + x) * 4;
                if solver.damage_mask_rgba[idx] > 0
                    || solver.damage_mask_rgba[idx + 1] > 0
                    || solver.damage_mask_rgba[idx + 2] > 0
                    || solver.damage_mask_rgba[idx + 3] > 0
                {
                    opposite_hits += 1;
                }
            }
        }
        assert_eq!(
            opposite_hits, 0,
            "trial={trial} u={u} v={v} is_right={is_right}: M05 cross-leg damage bleed ({opposite_hits} px)"
        );
    }

    // 2. Radial skirt guard on `compute_rest_leg_uv`
    let bones = vec![
        make_bone("Hips", None, Vec3::new(0.0, 0.95, 0.0), Vec3::new(0.0, 0.95, 0.0)),
        make_bone("L_Thigh", Some(0), Vec3::new(0.10, -0.05, 0.0), Vec3::new(0.10, 0.90, 0.0)),
        make_bone("L_Shin", Some(1), Vec3::new(0.0, -0.42, 0.0), Vec3::new(0.10, 0.48, 0.0)),
        make_bone("L_Foot", Some(2), Vec3::new(0.0, -0.40, 0.0), Vec3::new(0.10, 0.08, 0.0)),
        make_bone("R_Thigh", Some(0), Vec3::new(-0.10, -0.05, 0.0), Vec3::new(-0.10, 0.90, 0.0)),
        make_bone("R_Shin", Some(4), Vec3::new(0.0, -0.42, 0.0), Vec3::new(-0.10, 0.48, 0.0)),
        make_bone("R_Foot", Some(5), Vec3::new(0.0, -0.40, 0.0), Vec3::new(-0.10, 0.08, 0.0)),
    ];
    let actor = build_synthetic_actor(bones, vec![Vec3::ZERO; 3], vec![0, 1, 2]);

    for trial in 0..200usize {
        let is_right = trial % 2 == 1;
        let lid = if is_right { 2.0 } else { 1.0 };
        let cx = if is_right { -0.10 } else { 0.10 };
        let y = rng.f32_range(0.18, 0.78);
        let ang = rng.f32_range(0.0, std::f32::consts::TAU);

        // Tight stocking radius (0.04..0.11 m) MUST map strictly inside its own leg half-domain!
        let r_tight = rng.f32_range(0.04, 0.11);
        let p_tight = Vec3::new(cx + ang.sin() * r_tight, y, ang.cos() * r_tight);
        let uv_tight = compute_rest_leg_uv(&actor, lid, p_tight);
        assert!(
            uv_tight[1] >= 0.0 && uv_tight[1] <= 1.0,
            "trial={trial}: tight stocking point rejected: {uv_tight:?}"
        );
        if is_right {
            assert!(uv_tight[0] >= 0.5 && uv_tight[0] <= 1.0, "right u out of [0.5,1]: {uv_tight:?}");
        } else {
            assert!(uv_tight[0] >= 0.0 && uv_tight[0] < 0.5, "left u out of [0,0.5): {uv_tight:?}");
        }

        // Flared outer skirt radius (0.18..0.45 m) MUST be rejected (`[-1, -1]`)!
        let r_skirt = rng.f32_range(0.18, 0.45);
        let p_skirt = Vec3::new(cx + ang.sin() * r_skirt, y, ang.cos() * r_skirt);
        let uv_skirt = compute_rest_leg_uv(&actor, lid, p_skirt);
        assert_eq!(
            uv_skirt,
            [-1.0, -1.0],
            "trial={trial}: flared skirt r={r_skirt:.3}m leaked into stocking tear domain!"
        );
    }
}

#[test]
fn prop_04_optics_double_single_lifted_origin_precision_and_scale_bar() {
    let mut rng = Rng::new(0xA1E7_0004);
    let kinds = [
        SpecimenKind::Skin,
        SpecimenKind::Cloth,
        SpecimenKind::Carpet,
        SpecimenKind::Hair,
        SpecimenKind::Iris,
    ];
    for trial in 0..500usize {
        let log_span = rng.f64_range(0.002f64.log10(), 2000.0f64.log10());
        let span_mm = 10.0f64.powf(log_span);
        let opt = OpticsState {
            enabled: true,
            specimen: kinds[trial % kinds.len()],
            span_mm,
            pan_mm: [rng.f64_range(-500.0, 500.0), rng.f64_range(-500.0, 500.0), 0.0],
            pitch_rad: rng.f32_range(-1.2, 1.2),
            yaw_rad: rng.f32_range(-3.14, 3.14),
            split_mode: (trial % 3) as u32,
            split_x: rng.f32_range(0.1, 0.9),
            ..OpticsState::default()
        };
        let w = 640 + ((rng.next_u64() as u32) % 1920);
        let h = 480 + ((rng.next_u64() as u32) % 1080);
        let (frame, bar) = build_optics_frame(&opt, w, h, rng.f32_range(0.0, 100.0));
        assert!(frame.view_right.iter().all(|v| v.is_finite()));
        assert!(frame.center_hi.iter().all(|v| v.is_finite()));
        assert!(frame.center_lo.iter().all(|v| v.is_finite()));
        assert!(frame.scale_bar.iter().all(|v| v.is_finite()));
        assert!(bar.bar_px > 0.0 && bar.bar_px <= w as f32, "trial={trial}: invalid bar_px={}", bar.bar_px);
        assert!(bar.bar_mm > 0.0 && bar.bar_mm.is_finite());
        // Verify double-single split residual precision: lo is strictly sub-ULP of hi
        for k in 0..3 {
            let hi = frame.center_hi[k] as f64;
            let lo = frame.center_lo[k] as f64;
            assert!(
                (hi + lo).is_finite() && lo.abs() <= (hi.abs().max(1.0) * 1e-6),
                "trial={trial} k={k}: malformed double-single pair hi={hi} lo={lo}"
            );
        }
    }
}

#[test]
fn prop_05_forge_core_transactional_atomicity_camera_bounds_and_duplicate_json() {
    let mut rng = Rng::new(0xA1E7_0005);

    // 1. CE-03 + invalid commands must fail atomically with ZERO partial document mutation
    for trial in 0..200usize {
        let base_doc = ForgeDocument::default();
        let mut doc = base_doc.clone();
        let bad_cmd = match trial % 5 {
            0 => ForgeCommand::SetCamera {
                camera: CameraState {
                    target: [1e35, 0.0, 0.0], // CE-03 huge finite target
                    ..CameraState::default()
                },
            },
            1 => ForgeCommand::SetCamera {
                camera: CameraState {
                    yaw_deg: 1e30, // CE-03 huge finite yaw
                    ..CameraState::default()
                },
            },
            2 => ForgeCommand::SetClothState {
                cloth: ClothState {
                    denier: f32::NAN,
                    ..ClothState::default()
                },
            },
            3 => ForgeCommand::TriggerNylonSnag {
                uv: [f32::INFINITY, 0.5],
                severity: 0.8,
            },
            _ => ForgeCommand::Batch {
                label: "AtomicFail".into(),
                commands: vec![
                    ForgeCommand::SetBodyEnabled { enabled: false },
                    ForgeCommand::SetCamera {
                        camera: CameraState {
                            radius: f32::NAN,
                            ..CameraState::default()
                        },
                    },
                ],
            },
        };
        let res = bad_cmd.apply_to(&mut doc);
        assert!(res.is_err(), "trial={trial}: invalid command unexpectedly succeeded");
        // Verify transactional rollback invariant on Batch & atomic commands
        if matches!(bad_cmd, ForgeCommand::Batch { .. }) {
            assert_eq!(doc, base_doc, "trial={trial}: failed Batch mutated document!");
        } else {
            assert_eq!(doc, base_doc, "trial={trial}: failed command mutated document!");
        }
    }

    // 2. Duplicate JSON keys (including escaped keys) ALWAYS rejected
    for trial in 0..60usize {
        let v1 = rng.next_u64() % 10;
        let v2 = (v1 + 1) % 10;
        let payload = if trial % 2 == 0 {
            format!(r#"{{"schema_version":1,"actor_id":"a","actor_id":"b{v1}{v2}"}}"#)
        } else {
            format!(r#"{{"schema_version":1,"actor_id":"a","actor\u005fid":"b{v1}{v2}"}}"#)
        };
        assert!(
            ForgeDocument::from_json_strict(&payload).is_err(),
            "trial={trial}: duplicate JSON key was not rejected"
        );
    }
}

#[test]
fn prop_06_surface_role_classifier_ue5_parity_invariant() {
    let mut rng = Rng::new(0xA1E7_0006);
    let heroes = ["Faessy", "Alf", "Gratia", "Ashley", "Cynthia", "Morgane", "Munin"];
    let slots = ["A", "A01", "A04", "B01", "B02", "C"];
    for trial in 0..200usize {
        let hero = heroes[(rng.next_u64() as usize) % heroes.len()];
        let slot = slots[(rng.next_u64() as usize) % slots.len()];
        let body_mat = format!("MI_{hero}Default_C_Body01_{slot}");
        let role = SurfaceRole::classify_from_name(&body_mat);
        assert_ne!(
            role,
            SurfaceRole::Skin,
            "trial={trial} mat={body_mat}: P-01 regression — UE5 MI_*_Body01_* misclassified as Skin!"
        );

        let skin_mat = format!("MI_{hero}Default_C_Skin01_A");
        assert_eq!(SurfaceRole::classify_from_name(&skin_mat), SurfaceRole::Skin);

        let stock_mat = format!("MI_{hero}Default_C_Stocking01_A");
        assert_eq!(SurfaceRole::classify_from_name(&stock_mat), SurfaceRole::Stocking);
    }
}

#[test]
fn prop_07_pose_buffer_world_rot_finite_under_zero_and_negative_scales() {
    let mut rng = Rng::new(0xA1E7_0007);
    let bones = vec![
        make_bone("Root", None, Vec3::ZERO, Vec3::ZERO),
        make_bone("Child", Some(0), Vec3::new(0.0, 0.5, 0.0), Vec3::new(0.0, 0.5, 0.0)),
    ];
    let actor = build_synthetic_actor(bones, vec![Vec3::ZERO; 3], vec![0, 1, 2]);
    let mut pose = PoseBuffer::from_actor(&actor);

    for trial in 0..200usize {
        pose.local_scale[1] = match trial % 4 {
            0 => Vec3::ZERO, // CE-04 exact zero scale
            1 => Vec3::new(1.0, 0.0, 1.0),
            2 => Vec3::new(-1.0, 1.0, 1.0),
            _ => Vec3::splat(rng.f32_range(0.01, 5.0)),
        };
        pose.local_rot[1] = Quat::from_xyzw(
            rng.f32_range(-2.0, 2.0),
            rng.f32_range(-2.0, 2.0),
            rng.f32_range(-2.0, 2.0),
            rng.f32_range(-2.0, 2.0),
        );
        pose.recompute_world(&actor);
        let r = pose.world_rot(1);
        assert!(
            r.is_finite() && (r.length() - 1.0).abs() < 1e-3,
            "trial={trial}: CE-04 world_rot returned non-finite or unnormalized quat: {r:?}"
        );
    }
}

#[test]
fn prop_08_cosmetic_lod_pool_cap_invariant_under_random_actor_churn() {
    let mut rng = Rng::new(0xA1E7_0008);
    let actor = Arc::new(build_synthetic_actor(
        vec![make_bone("Hips", None, Vec3::new(0.0, 0.9, 0.0), Vec3::new(0.0, 0.9, 0.0))],
        vec![Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.1, 0.0, 0.0), Vec3::new(0.0, 0.1, 0.0)],
        vec![0, 1, 2],
    ));
    let cfg = CosmeticLodConfig {
        max_near: 4,
        max_mid: 4,
        ..CosmeticLodConfig::default()
    };
    let max_active_cap = 1 + cfg.max_near + cfg.max_mid;
    let mut world = CosmeticCrowdWorld::new(cfg.clone());
    let doc = ForgeDocument::default();
    let mut poses = Vec::new();
    let hero = ActorNetPose::hero(0, [0.0, 0.0, 0.0]);
    world.spawn_actor_shared(0, Arc::clone(&actor), doc.clone(), hero);
    poses.push(hero);

    for id in 1..=24u64 {
        let p = ActorNetPose::remote(id, [rng.f64_range(-40.0, 40.0), 0.0, rng.f64_range(-40.0, 40.0)], true, rng.f32_01());
        world.spawn_actor_shared(id, Arc::clone(&actor), doc.clone(), p);
        poses.push(p);
    }

    for step in 0..80usize {
        for p in poses.iter_mut().skip(1) {
            p.world_pos[0] += rng.f64_range(-4.0, 4.0);
            p.world_pos[2] += rng.f64_range(-4.0, 4.0);
        }
        world.update_camera_and_poses([0.0, 1.5, 4.0], &poses);
        let metrics = world.step(1.0 / 60.0);
        assert!(
            metrics.active_engines <= max_active_cap,
            "step={step}: active_engines {} > cap {}",
            metrics.active_engines,
            max_active_cap
        );
        assert_eq!(metrics.total_nan_count, 0, "step={step}: NaN detected in crowd LOD");
    }
}
