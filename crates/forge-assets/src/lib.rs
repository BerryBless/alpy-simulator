#![forbid(unsafe_code)]

pub mod fbx_loader;
pub mod gltf_loader;
pub mod meshopt_decode;
pub mod model;
pub mod motion_loader;
pub mod pmx_loader;

pub use fbx_loader::{AssetError, load_fbx_actor};
pub use gltf_loader::load_gltf_or_vrm_actor;
pub use model::*;
pub use motion_loader::{
    BvhClip, ExternalMotionClip, KeyframedBoneTrack, KeyframedClip, MotionError, UnityAnimClip,
    load_endfield_bin_clip, load_fbx_anim_clip, load_gltf_anim_clip, load_psa_clip, unity_crc32,
};
pub use pmx_loader::load_pmx_actor;

use std::path::{Path, PathBuf};

/// Resolves self-contained workspace `Assets/` directory (zero dependency on sibling Unity projects!).
pub struct BuiltinAssetPaths;

impl BuiltinAssetPaths {
    pub fn assets_root() -> PathBuf {
        // 1. Next to running executable (`./Assets` or `../../Assets` from `target/release`)
        if let Ok(exe) = std::env::current_exe() {
            for anc in exe.ancestors().skip(1).take(4) {
                let cand = anc.join("Assets");
                if cand.is_dir() {
                    return cand;
                }
            }
        }
        // 2. Current working directory `./Assets`
        if let Ok(cwd) = std::env::current_dir() {
            for anc in cwd.ancestors().take(4) {
                let cand = anc.join("Assets");
                if cand.is_dir() {
                    return cand;
                }
            }
        }
        // 3. Compile-time workspace root fallback (`crates/forge-assets/../../Assets`)
        let manifest_assets = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("Assets");
        if manifest_assets.is_dir() {
            return manifest_assets;
        }
        PathBuf::from("Assets")
    }

    pub fn alet_fbx() -> PathBuf {
        Self::assets_root().join("Alet").join("alet_soft_physics.fbx")
    }
    pub fn alet_textures() -> PathBuf {
        Self::assets_root().join("Alet").join("textures")
    }
    pub fn alet_slots_json() -> PathBuf {
        Self::assets_root().join("Alet").join("slots.json")
    }
    pub fn avatars_dir() -> PathBuf {
        Self::assets_root().join("Avatars")
    }
    pub fn endfield_xaihi_glb() -> PathBuf {
        Self::avatars_dir().join("endfield_xaihi.glb")
    }
    pub fn endfield_laevat_glb() -> PathBuf {
        Self::avatars_dir().join("endfield_laevat.glb")
    }
    pub fn silver_palace_faessy_glb() -> PathBuf {
        Self::avatars_dir().join("silver_palace_faessy.glb")
    }
    pub fn silver_palace_alf_glb() -> PathBuf {
        Self::avatars_dir().join("silver_palace_alf.glb")
    }
    pub fn cinder_vrm() -> PathBuf {
        Self::avatars_dir().join("laevat_cinder_v1.vrm")
    }
    pub fn beacon_vrm() -> PathBuf {
        Self::avatars_dir().join("BEACON_VRM1.vrm")
    }
    pub fn byeolha_vrm() -> PathBuf {
        Self::avatars_dir().join("Byeolha_v1_VRM1.vrm")
    }
    pub fn clips_dir() -> PathBuf {
        Self::assets_root().join("Clips")
    }
    pub fn weapons_dir() -> PathBuf {
        Self::assets_root().join("Weapons")
    }

    /// Lists all local 3D avatar files under `Assets/Avatars/` (`.vrm`, `.glb`, `.gltf`, `.fbx`, `.obj`)
    /// so users can 1-click load additional characters simply by dropping files into `Assets/Avatars`.
    pub fn list_local_avatars() -> Vec<(String, PathBuf)> {
        let mut out = Vec::new();
        if let Ok(rd) = std::fs::read_dir(Self::avatars_dir()) {
            for ent in rd.flatten() {
                let p = ent.path();
                if !p.is_file() {
                    continue;
                }
                let ok_ext = p.extension().and_then(|e| e.to_str()).is_some_and(|e| {
                    e.eq_ignore_ascii_case("vrm")
                        || e.eq_ignore_ascii_case("glb")
                        || e.eq_ignore_ascii_case("gltf")
                        || e.eq_ignore_ascii_case("fbx")
                        || e.eq_ignore_ascii_case("obj")
                        || e.eq_ignore_ascii_case("pmx")
                });
                if ok_ext
                    && let Some(name) = p.file_name().and_then(|s| s.to_str())
                {
                    out.push((name.to_string(), p));
                }
            }
        }
        out.sort_by(|a, b| a.0.to_ascii_lowercase().cmp(&b.0.to_ascii_lowercase()));
        out
    }

    pub fn list_builtin_clips() -> Vec<PathBuf> {
        let mut out = Vec::new();
        if let Ok(rd) = std::fs::read_dir(Self::clips_dir()) {
            for ent in rd.flatten() {
                let p = ent.path();
                if p.extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("anim") || e.eq_ignore_ascii_case("bvh"))
                {
                    out.push(p);
                }
            }
        }
        out.sort();
        out
    }

    pub fn list_builtin_weapons() -> Vec<String> {
        let mut out = Vec::new();
        if let Ok(rd) = std::fs::read_dir(Self::weapons_dir()) {
            for ent in rd.flatten() {
                let p = ent.path();
                if p.extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("fbx"))
                    && let Some(stem) = p.file_stem().and_then(|s| s.to_str())
                {
                    out.push(stem.to_string());
                }
            }
        }
        out.sort();
        out
    }
}

/// Loads one of the self-contained local False Ledger weapon FBX props (`Assets/Weapons/<name>.fbx`)
/// together with its PBR Base/Normal/Mask textures (`FL_<base>_{Base,Normal,Mask}.png`).
pub fn load_weapon_prop(name: &str) -> Result<ForgeActor, AssetError> {
    let trimmed = name.trim();
    if trimmed.is_empty()
        || trimmed.len() > 64
        || !trimmed
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
    {
        return Err(AssetError::UnsupportedFormat(format!(
            "invalid weapon prop identifier: {name}"
        )));
    }
    let dir = BuiltinAssetPaths::weapons_dir();
    let fbx_path = dir.join(format!("{trimmed}.fbx"));
    if !fbx_path.is_file() {
        return Err(AssetError::Fbx {
            path: fbx_path.display().to_string(),
            message: "weapon FBX not found in local Assets/Weapons".into(),
        });
    }
    let mut actor = load_fbx_actor(&fbx_path, None, None)?;
    let tex_stem = if trimmed.eq_ignore_ascii_case("GrenadePin") {
        "Grenade"
    } else {
        trimmed
    };
    let decode_tex = |suffix: &str, is_srgb: bool| -> Option<DecodedTexture> {
        let p = dir.join(format!("FL_{tex_stem}_{suffix}.png"));
        let img = image::open(&p).ok()?.to_rgba8();
        let (w, h) = img.dimensions();
        Some(DecodedTexture {
            width: w,
            height: h,
            rgba8: img.into_raw(),
            is_srgb,
        })
    };
    let albedo = decode_tex("Base", true);
    let normal = decode_tex("Normal", false);
    let mask = decode_tex("Mask", false);
    let has_mask = mask.is_some();

    if actor.materials.is_empty() {
        actor.materials.push(MaterialSlot::default());
    }
    for m in &mut actor.materials {
        m.surface_role = SurfaceRole::Lacquer;
        m.base_color = [1.0, 1.0, 1.0, 1.0];
        m.metallic = 0.58;
        m.roughness = 0.36;
        m.has_urp_mask = has_mask;
        if let Some(ref t) = albedo {
            m.albedo_tex = Some(t.clone());
        }
        if let Some(ref t) = normal {
            m.normal_tex = Some(t.clone());
        }
        if let Some(ref t) = mask {
            m.mask_tex = Some(t.clone());
        }
    }
    Ok(actor)
}

/// Builds an in-memory procedural humanoid fallback mannequin so the studio starts gracefully
/// even when external asset files are absent.
pub fn build_procedural_fallback_actor() -> ForgeActor {
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut uvs = Vec::new();
    let mut indices = Vec::new();

    let mut push_box = |center: glam::Vec3, half: glam::Vec3| {
        let faces: [(glam::Vec3, [glam::Vec3; 4]); 6] = [
            (glam::Vec3::Z, [glam::Vec3::new(-1.0, -1.0, 1.0), glam::Vec3::new(1.0, -1.0, 1.0), glam::Vec3::new(1.0, 1.0, 1.0), glam::Vec3::new(-1.0, 1.0, 1.0)]),
            (glam::Vec3::NEG_Z, [glam::Vec3::new(1.0, -1.0, -1.0), glam::Vec3::new(-1.0, -1.0, -1.0), glam::Vec3::new(-1.0, 1.0, -1.0), glam::Vec3::new(1.0, 1.0, -1.0)]),
            (glam::Vec3::X, [glam::Vec3::new(1.0, -1.0, 1.0), glam::Vec3::new(1.0, -1.0, -1.0), glam::Vec3::new(1.0, 1.0, -1.0), glam::Vec3::new(1.0, 1.0, 1.0)]),
            (glam::Vec3::NEG_X, [glam::Vec3::new(-1.0, -1.0, -1.0), glam::Vec3::new(-1.0, -1.0, 1.0), glam::Vec3::new(-1.0, 1.0, 1.0), glam::Vec3::new(-1.0, 1.0, -1.0)]),
            (glam::Vec3::Y, [glam::Vec3::new(-1.0, 1.0, 1.0), glam::Vec3::new(1.0, 1.0, 1.0), glam::Vec3::new(1.0, 1.0, -1.0), glam::Vec3::new(-1.0, 1.0, -1.0)]),
            (glam::Vec3::NEG_Y, [glam::Vec3::new(-1.0, -1.0, -1.0), glam::Vec3::new(1.0, -1.0, -1.0), glam::Vec3::new(1.0, -1.0, 1.0), glam::Vec3::new(-1.0, -1.0, 1.0)]),
        ];
        for (n, corners) in faces {
            let base = positions.len() as u32;
            for (k, c) in corners.iter().enumerate() {
                positions.push(center + *c * half);
                normals.push(n);
                uvs.push(glam::Vec2::new((k == 1 || k == 2) as u8 as f32, (k >= 2) as u8 as f32));
            }
            indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }
    };

    push_box(glam::Vec3::new(0.0, 1.02, 0.0), glam::Vec3::new(0.16, 0.28, 0.10));
    push_box(glam::Vec3::new(0.0, 1.44, 0.0), glam::Vec3::new(0.10, 0.11, 0.10));
    push_box(glam::Vec3::new(-0.09, 0.37, 0.0), glam::Vec3::new(0.06, 0.37, 0.06));
    push_box(glam::Vec3::new(0.09, 0.37, 0.0), glam::Vec3::new(0.06, 0.37, 0.06));

    let vcount = positions.len();
    let tangents = normals
        .iter()
        .map(|&n| fbx_loader::fallback_tangent(n))
        .collect();
    ForgeActor {
        name: "ProceduralFallbackMannequin".to_string(),
        source_path: PathBuf::from("<builtin-fallback>"),
        skeleton: Skeleton::default(),
        submeshes: vec![SubMesh {
            name: "FallbackBody".to_string(),
            material_index: 0,
            is_body_mesh: true,
            base_positions: positions,
            base_normals: normals,
            base_tangents: tangents,
            uvs,
            base_colors: vec![[1.0, 1.0, 1.0, 1.0]; vcount],
            skin_joints: vec![[0; 4]; vcount],
            skin_weights: vec![[1.0, 0.0, 0.0, 0.0]; vcount],
            skin_inv_binds: std::collections::HashMap::new(),
            indices,
            morph_targets: Vec::new(),
            is_skinned: false,
            static_world_mat: glam::Mat4::IDENTITY,
        }],
        materials: vec![MaterialSlot::default()],
        capabilities: ActorCapabilities::default(),
        vrm_meta: None,
        bounds_min: glam::Vec3::new(-0.20, 0.0, -0.12),
        bounds_max: glam::Vec3::new(0.20, 1.56, 0.12),
    }
}

pub fn load_actor_by_id_or_path(actor_id: &str) -> Result<ForgeActor, AssetError> {
    match actor_id {
        "alet_default" | "alet" => {
            let fbx = BuiltinAssetPaths::alet_fbx();
            let tex = BuiltinAssetPaths::alet_textures();
            let slots = BuiltinAssetPaths::alet_slots_json();
            load_fbx_actor(&fbx, Some(&tex), Some(&slots))
        }
        "endfield_xaihi" | "xaihi" => {
            load_gltf_or_vrm_actor(&BuiltinAssetPaths::endfield_xaihi_glb())
        }
        "endfield_laevat" | "laevat" => {
            load_gltf_or_vrm_actor(&BuiltinAssetPaths::endfield_laevat_glb())
        }
        "silver_palace_faessy" | "faessy" => {
            load_gltf_or_vrm_actor(&BuiltinAssetPaths::silver_palace_faessy_glb())
        }
        "silver_palace_alf" | "alf" => {
            load_gltf_or_vrm_actor(&BuiltinAssetPaths::silver_palace_alf_glb())
        }
        "cinder_vrm" | "cinder" => load_gltf_or_vrm_actor(&BuiltinAssetPaths::cinder_vrm()),
        "beacon_vrm" | "beacon" => load_gltf_or_vrm_actor(&BuiltinAssetPaths::beacon_vrm()),
        "byeolha_vrm" | "byeolha" => load_gltf_or_vrm_actor(&BuiltinAssetPaths::byeolha_vrm()),
        "fallback_mannequin" => Ok(build_procedural_fallback_actor()),
        other => {
            let p = PathBuf::from(other);
            let ext = p
                .extension()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            match ext.as_str() {
                "fbx" => {
                    let parent = p.parent();
                    let tex_dir = parent.and_then(|d| {
                        let sub = d.join("textures");
                        if sub.is_dir() {
                            Some(sub)
                        } else if d.is_dir() {
                            Some(d.to_path_buf())
                        } else {
                            None
                        }
                    });
                    let slots_json = parent
                        .map(|d| d.join("slots.json"))
                        .filter(|s| s.is_file());
                    load_fbx_actor(&p, tex_dir.as_deref(), slots_json.as_deref())
                }
                "glb" | "gltf" | "vrm" => load_gltf_or_vrm_actor(&p),
                "obj" => load_obj_actor(&p),
                "pmx" => load_pmx_actor(&p),
                _ => Err(AssetError::UnsupportedFormat(other.to_string())),
            }
        }
    }
}

pub fn load_obj_actor(path: &Path) -> Result<ForgeActor, AssetError> {
    let path_str = path.to_string_lossy().to_string();
    let (models, _mats) = tobj::load_obj(
        path,
        &tobj::LoadOptions {
            triangulate: true,
            single_index: true,
            ..Default::default()
        },
    )
    .map_err(|e| AssetError::Obj {
        path: path_str.clone(),
        message: e.to_string(),
    })?;

    let mut submeshes = Vec::new();
    let mut bounds_min = glam::Vec3::splat(f32::INFINITY);
    let mut bounds_max = glam::Vec3::splat(f32::NEG_INFINITY);

    for m in models {
        let mesh = m.mesh;
        let vcount = mesh.positions.len() / 3;
        let mut positions = Vec::with_capacity(vcount);
        let mut normals = Vec::with_capacity(vcount);
        let mut uvs = Vec::with_capacity(vcount);
        for i in 0..vcount {
            let p = glam::Vec3::new(
                mesh.positions[i * 3],
                mesh.positions[i * 3 + 1],
                mesh.positions[i * 3 + 2],
            );
            bounds_min = bounds_min.min(p);
            bounds_max = bounds_max.max(p);
            positions.push(p);
            let n = if mesh.normals.len() >= (i + 1) * 3 {
                glam::Vec3::new(
                    mesh.normals[i * 3],
                    mesh.normals[i * 3 + 1],
                    mesh.normals[i * 3 + 2],
                )
                .normalize_or_zero()
            } else {
                glam::Vec3::Y
            };
            normals.push(n);
            let uv = if mesh.texcoords.len() >= (i + 1) * 2 {
                glam::Vec2::new(mesh.texcoords[i * 2], 1.0 - mesh.texcoords[i * 2 + 1])
            } else {
                glam::Vec2::ZERO
            };
            uvs.push(uv);
        }
        let mut tangents: Vec<glam::Vec4> = normals
            .iter()
            .map(|&n| fbx_loader::fallback_tangent(n))
            .collect();
        fbx_loader::compute_uv_tangents(&positions, &normals, &uvs, &mesh.indices, &mut tangents);
        submeshes.push(SubMesh {
            name: m.name,
            material_index: 0,
            is_body_mesh: true,
            base_positions: positions,
            base_normals: normals,
            base_tangents: tangents,
            uvs,
            base_colors: vec![[1.0, 1.0, 1.0, 1.0]; vcount],
            skin_joints: vec![[0; 4]; vcount],
            skin_weights: vec![[1.0, 0.0, 0.0, 0.0]; vcount],
            skin_inv_binds: std::collections::HashMap::new(),
            indices: mesh.indices,
            morph_targets: Vec::new(),
            is_skinned: false,
            static_world_mat: glam::Mat4::IDENTITY,
        });
    }

    Ok(ForgeActor {
        name: path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("ObjActor")
            .to_string(),
        source_path: path.to_path_buf(),
        skeleton: Skeleton::default(),
        submeshes,
        materials: vec![MaterialSlot::default()],
        capabilities: ActorCapabilities::default(),
        vrm_meta: None,
        bounds_min,
        bounds_max,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_real_alet_fbx_with_455_bones_and_28_morphs() {
        let actor = load_actor_by_id_or_path("alet_default").expect("load real Alet FBX");
        assert!(actor.capabilities.has_soft_tissue_20);
        assert!(actor.capabilities.has_foot_arm_ik);
        assert!(actor.capabilities.has_body_morph_14);
        assert_eq!(actor.skeleton.unique_skinned_count(), 455);
        assert!(actor.total_vertex_count() > 80_000);
        assert!(actor.height() > 1.4 && actor.height() < 2.0, "height={}", actor.height());
        let body_morph_count: usize = actor
            .submeshes
            .iter()
            .filter(|m| m.is_body_mesh)
            .map(|m| m.morph_targets.len())
            .max()
            .unwrap_or(0);
        assert_eq!(body_morph_count, 28);
    }

    #[test]
    fn parses_real_false_ledger_unity_anim_clip() {
        let clip_path = BuiltinAssetPaths::clips_dir().join("Fire_Pistol.anim");
        let clip = UnityAnimClip::load(&clip_path).expect("parse Fire_Pistol.anim");
        assert!(!clip.euler_curves.is_empty() || !clip.position_curves.is_empty());
        assert!(clip.stop_time > 0.0);

        // M7-03: Unclosed empty curve missing `path:` at EOF AND missing `m_Curve:` must be rejected!
        let td = tempfile::tempdir().expect("tempdir");
        let bad_eof = td.path().join("bad_eof.anim");
        std::fs::write(
            &bad_eof,
            "m_EulerCurves:\n  - curve:\n      m_Curve:\n      - serializedVersion: 3\n        time: 0\n        value: {x: 0, y: 0, z: 0}\n    path: Hips\n  - curve:\n      m_Curve: []\n",
        )
        .unwrap();
        assert!(
            UnityAnimClip::load(&bad_eof).is_err(),
            "trailing unclosed curve without path: must be rejected"
        );
        let bad_no_mcurve = td.path().join("bad_no_mcurve.anim");
        std::fs::write(
            &bad_no_mcurve,
            "m_EulerCurves:\n  - curve:\n      - serializedVersion: 3\n        time: 0\n        value: {x: 0, y: 0, z: 0}\n    path: Hips\n",
        )
        .unwrap();
        assert!(
            UnityAnimClip::load(&bad_no_mcurve).is_err(),
            "keyframes without m_Curve: header must be rejected"
        );
        // M8-03: Inline empty `m_Curve: []` must NOT leave curve block open for stray keyframes!
        let bad_inline_empty = td.path().join("bad_inline_empty.anim");
        std::fs::write(
            &bad_inline_empty,
            "m_EulerCurves:\n  - curve:\n      m_Curve: []\n      - serializedVersion: 3\n        time: 0\n        value: {x: 0, y: 0, z: 0}\n    path: Hips\n",
        )
        .unwrap();
        assert!(
            UnityAnimClip::load(&bad_inline_empty).is_err(),
            "keyframes after inline empty m_Curve: [] must be rejected"
        );
        // M9-06: Spaced / commented inline empty `m_Curve: [ ] # empty` must also close block!
        let bad_spaced_empty = td.path().join("bad_spaced_empty.anim");
        std::fs::write(
            &bad_spaced_empty,
            "m_EulerCurves:\n  - curve:\n      m_Curve: [ ] # empty\n      - serializedVersion: 3\n        time: 0\n        value: {x: 0, y: 0, z: 0}\n    path: Hips\n",
        )
        .unwrap();
        assert!(
            UnityAnimClip::load(&bad_spaced_empty).is_err(),
            "keyframes after m_Curve: [ ] # empty must be rejected"
        );
    }

    #[test]
    fn gltf_hardening_rejects_malformed_glb_cycles_images_and_oom_bombs() {
        let td = tempfile::tempdir().expect("tempdir");

        // M9-01: GLB with declared length < 12 must return Err without underflow panic!
        let bad_glb = td.path().join("short.glb");
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"glTF");
        bytes.extend_from_slice(&2u32.to_le_bytes());
        bytes.extend_from_slice(&8u32.to_le_bytes()); // < 12!
        std::fs::write(&bad_glb, &bytes).unwrap();
        assert!(load_gltf_or_vrm_actor(&bad_glb).is_err());

        // M9-02: 64-bit AND >u64::MAX integer indices must be rejected before silent u32 truncation!
        let bad_u64 = td.path().join("u64_idx.gltf");
        std::fs::write(
            &bad_u64,
            r#"{"asset":{"version":"2.0"},"scenes":[{"nodes":[4294967296]}],"nodes":[{}]}"#,
        )
        .unwrap();
        assert!(load_gltf_or_vrm_actor(&bad_u64).is_err());
        let bad_huge_int = td.path().join("huge_int_idx.gltf");
        std::fs::write(
            &bad_huge_int,
            r#"{"asset":{"version":"2.0"},"scenes":[{"nodes":[18446744073709551616]}],"nodes":[{}]}"#,
        )
        .unwrap();
        assert!(load_gltf_or_vrm_actor(&bad_huge_int).is_err());

        // H9-01: Node hierarchy cycle must be rejected cleanly without stack overflow!
        let bad_cycle = td.path().join("cycle.gltf");
        std::fs::write(
            &bad_cycle,
            r#"{"asset":{"version":"2.0"},"nodes":[{"children":[1]},{"children":[0]}]}"#,
        )
        .unwrap();
        assert!(load_gltf_or_vrm_actor(&bad_cycle).is_err());

        // H9-02: Image with bufferView missing mimeType must be rejected cleanly!
        let bad_img = td.path().join("bad_img.gltf");
        std::fs::write(
            &bad_img,
            r#"{"asset":{"version":"2.0"},"buffers":[{"byteLength":16,"uri":"data:application/octet-stream;base64,AAAAAAAAAAAAAAAAAAAAAA=="}],"bufferViews":[{"buffer":0,"byteLength":16}],"images":[{"bufferView":0}]}"#,
        )
        .unwrap();
        assert!(load_gltf_or_vrm_actor(&bad_img).is_err());

        // L9-01 + L01: Sparse vertex attribute values with 3-byte stride (VEC3 U8, count=2)
        // using strictly ascending u16 sparse indices [0, 1] (`00 00 01 00` = "AAABAA==") so
        // rejection is strictly due to 4-byte vertex-attribute stride alignment!
        let bad_sparse_vattr = td.path().join("bad_sparse_vattr.gltf");
        std::fs::write(
            &bad_sparse_vattr,
            r#"{"asset":{"version":"2.0"},"buffers":[{"byteLength":64,"uri":"data:application/octet-stream;base64,AAABAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=="}],"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":4},{"buffer":0,"byteOffset":4,"byteLength":16},{"buffer":0,"byteOffset":20,"byteLength":36}],"accessors":[{"bufferView":2,"componentType":5126,"count":3,"type":"VEC3"},{"componentType":5121,"count":3,"type":"VEC3","normalized":true,"sparse":{"count":2,"indices":{"bufferView":0,"componentType":5123},"values":{"bufferView":1}}}],"meshes":[{"primitives":[{"attributes":{"POSITION":0,"COLOR_0":1}}]}],"nodes":[{"mesh":0}],"scenes":[{"nodes":[0]}]}"#,
        )
        .unwrap();
        assert!(
            load_gltf_or_vrm_actor(&bad_sparse_vattr).is_err(),
            "L9-01: unaligned 3-byte sparse vertex attribute values must be rejected"
        );
    }

    #[test]
    fn loads_real_vrm1_extensions_with_expressions_and_spring_bones() {
        let actor = load_actor_by_id_or_path("cinder_vrm").expect("load Cinder VRM1");
        let vrm = actor.vrm_meta.as_ref().expect("VRMC_vrm extension parsed");
        assert!(vrm.humanoid_bones.contains_key("hips"));
        assert!(!vrm.expressions.is_empty(), "expected VRM1 expressions");
        assert!(!vrm.spring_groups.is_empty(), "expected VRM1 springBone chains");

        // M-09 + M4-09: Verify BEACON_VRM1 translucent alpha_blend materials AND exact 1:1 morph indices!
        let beacon = load_actor_by_id_or_path("beacon_vrm").expect("load Beacon VRM1");
        let blend_count = beacon.materials.iter().filter(|m| m.alpha_blend).count();
        assert_eq!(blend_count, 3, "BEACON_VRM1 must preserve all 3 AlphaMode::Blend materials");
        let bvrm = beacon.vrm_meta.as_ref().expect("Beacon VRM meta");
        let mut total_beacon_binds = 0usize;
        for expr in &bvrm.expressions {
            for &(sm_i, morph_i, _w) in &expr.submesh_morphs {
                total_beacon_binds += 1;
                assert!(
                    morph_i < beacon.submeshes[sm_i].morph_targets.len(),
                    "Beacon expression '{}' morph_i={morph_i} out of bounds (len={})",
                    expr.name,
                    beacon.submeshes[sm_i].morph_targets.len()
                );
            }
        }
        // L5-02: Strictly verify ALL 360 morph target bindings (72 expressions x 5 submeshes) are present!
        assert_eq!(total_beacon_binds, 360, "expected all 360 Beacon morph bindings");
        let byeolha = load_actor_by_id_or_path("byeolha_vrm").expect("load Byeolha VRM1");
        assert!(byeolha.vrm_meta.is_some());
    }

    #[test]
    fn loads_endfield_laevat_and_silver_palace_alf_presets() {
        for (id, min_verts, min_bones, min_tex) in [
            ("endfield_xaihi", 40_000usize, 100usize, 5usize),
            ("silver_palace_faessy", 50_000usize, 100usize, 5usize),
            ("endfield_laevat", 50_000usize, 100usize, 5usize),
            ("silver_palace_alf", 50_000usize, 100usize, 5usize),
        ] {
            let actor = load_actor_by_id_or_path(id).unwrap_or_else(|e| panic!("load {id}: {e}"));
            let v = actor.total_vertex_count();
            let b = actor.skeleton.unique_skinned_count();
            let t = actor
                .materials
                .iter()
                .filter(|m| m.albedo_tex.is_some())
                .count();
            let h = actor.bounds_max.y - actor.bounds_min.y;
            assert!(v >= min_verts, "{id} verts {v} < {min_verts}");
            assert!(b >= min_bones, "{id} bones {b} < {min_bones}");
            assert!(t >= min_tex, "{id} albedo textures {t} < {min_tex}");
            assert!(
                (1.2..=2.2).contains(&h),
                "{id} upright height {h:.3}m out of expected humanoid range"
            );
            if id == "silver_palace_alf" {
                assert!(
                    actor
                        .materials
                        .iter()
                        .any(|m| m.surface_role == SurfaceRole::Stocking),
                    "silver_palace_alf must classify its stocking slot as SurfaceRole::Stocking"
                );
            }
        }
    }

    #[test]
    fn bvh_rejects_extra_frames_and_invalid_tokens() {
        let td = tempfile::tempdir().expect("tempdir");
        let bvh_path = td.path().join("strict_test.bvh");
        let bad_extra = "HIERARCHY\nROOT Hips\n{\n  OFFSET 0 0 0\n  CHANNELS 3 Xrotation Yrotation Zrotation\n  End Site\n  {\n    OFFSET 0 1 0\n  }\n}\nMOTION\nFrames: 1\nFrame Time: 0.0166667\n0 0 0\n1 2 3\n";
        std::fs::write(&bvh_path, bad_extra).unwrap();
        assert!(BvhClip::load(&bvh_path).is_err(), "extra frames beyond declared count must fail");
        let bad_tok = "HIERARCHY\nROOT Hips\n{\n  OFFSET 0 0 0\n  CHANNELS 3 Xrotation Yrotation Zrotation\n  End Site\n  {\n    OFFSET 0 1 0\n  }\n}\nMOTION\nFrames: 1\nFrame Time: 0.0166667\n0 NaN 0\n";
        std::fs::write(&bvh_path, bad_tok).unwrap();
        assert!(BvhClip::load(&bvh_path).is_err(), "NaN token in BVH must fail");
    }

    #[test]
    fn psa_and_endfield_bin_parsers_handle_valid_and_malformed_inputs() {
        let td = tempfile::tempdir().expect("tempdir");

        // 1. Synthetic ActorX .psa roundtrip (2 bones: root + pelvis, 2 frames @ 30 FPS)
        let mut psa = Vec::new();
        let push_chunk = |buf: &mut Vec<u8>, id: &str, flag: u32, dsize: u32, dcnt: u32| {
            let mut hdr = [0u8; 20];
            hdr[..id.len()].copy_from_slice(id.as_bytes());
            buf.extend_from_slice(&hdr);
            buf.extend_from_slice(&flag.to_le_bytes());
            buf.extend_from_slice(&dsize.to_le_bytes());
            buf.extend_from_slice(&dcnt.to_le_bytes());
        };
        push_chunk(&mut psa, "ANIMHEAD", 20100422, 0, 0);
        push_chunk(&mut psa, "BONENAMES", 0, 120, 2);
        for (name, parent, q, p) in [
            ("root", -1i32, [0.0f32, 0.0, 0.0, 1.0], [0.0f32, 0.0, 0.0]),
            ("pelvis", 0i32, [0.0f32, 0.70710677, 0.0, -0.70710677], [0.0f32, 3.21, 102.82]),
        ] {
            let mut rec = [0u8; 120];
            rec[..name.len()].copy_from_slice(name.as_bytes());
            rec[72..76].copy_from_slice(&parent.to_le_bytes());
            for (k, &v) in q.iter().enumerate() {
                rec[76 + k * 4..80 + k * 4].copy_from_slice(&v.to_le_bytes());
            }
            for (k, &v) in p.iter().enumerate() {
                rec[92 + k * 4..96 + k * 4].copy_from_slice(&v.to_le_bytes());
            }
            psa.extend_from_slice(&rec);
        }
        push_chunk(&mut psa, "ANIMINFO", 0, 168, 1);
        let mut ainfo = [0u8; 168];
        ainfo[..8].copy_from_slice(b"TestIdle");
        ainfo[128..132].copy_from_slice(&2i32.to_le_bytes());
        ainfo[148..152].copy_from_slice(&2.0f32.to_le_bytes());
        ainfo[152..156].copy_from_slice(&30.0f32.to_le_bytes());
        ainfo[160..164].copy_from_slice(&0i32.to_le_bytes());
        ainfo[164..168].copy_from_slice(&2i32.to_le_bytes());
        psa.extend_from_slice(&ainfo);
        push_chunk(&mut psa, "ANIMKEYS", 0, 32, 4);
        for _fi in 0..2 {
            // root key
            for &v in &[0.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0] {
                psa.extend_from_slice(&v.to_le_bytes());
            }
            // pelvis key (matches exact proven (-qx, -qz, qy, qw) -> (0, 0, 0.707, 0.707))
            for &v in &[0.0f32, -3.21, 102.82, 0.0, 0.70710677, 0.0, 0.70710677, 1.0] {
                psa.extend_from_slice(&v.to_le_bytes());
            }
        }
        let psa_path = td.path().join("test_idle.psa");
        std::fs::write(&psa_path, &psa).unwrap();
        let clip = load_psa_clip(&psa_path).expect("load synthetic PSA");
        assert_eq!(clip.tracks.len(), 2);
        assert_eq!(clip.num_frames, 2);
        let pelv_pos = clip.tracks[1].sample_pos(0.0, clip.fps).unwrap();
        assert!((pelv_pos.y - 1.0282).abs() < 1e-4 && (pelv_pos.z - 0.0321).abs() < 1e-4);
        let pelv_rot = clip.tracks[1].sample_rot(0.0, clip.fps).unwrap();
        assert!(pelv_rot.dot(glam::Quat::from_xyzw(0.0, 0.0, 0.70710677, 0.70710677)).abs() > 0.9999);

        // Malformed PSA must be rejected cleanly
        let bad_psa = td.path().join("bad.psa");
        std::fs::write(&bad_psa, b"NOT_A_PSA_HEADER_AT_ALL_0000000000").unwrap();
        assert!(load_psa_clip(&bad_psa).is_err());

        // 2. Synthetic Endfield decoded .bin + companion .json CRC32 hash mapping
        let ef_path = td.path().join("test_endfield.bin");
        let ef_json = td.path().join("test_endfield.json");
        let pelv_hash = unity_crc32("Root/Bip001/Bip001_Pelvis");
        std::fs::write(
            &ef_json,
            format!(r#"{{"bindings":[{{"hash":{pelv_hash},"attribute":2}}]}}"#),
        )
        .unwrap();
        let mut bin = Vec::new();
        bin.extend_from_slice(&1u32.to_le_bytes()); // n_tracks
        bin.extend_from_slice(&2u32.to_le_bytes()); // n_frames
        bin.extend_from_slice(&60.0f32.to_le_bytes()); // fps
        bin.extend_from_slice(&2u32.to_le_bytes());
        for fi in 0..2u32 {
            bin.extend_from_slice(&(fi as f32 / 60.0).to_le_bytes());
            // quat (0.1, 0.2, 0.3, 0.92736) + pos (-0.16, 0.02, 0.07) + scale (1,1,1)
            for &v in &[0.1f32, 0.2, 0.3, 0.92736185, -0.16, 0.02, 0.07, 1.0, 1.0, 1.0] {
                bin.extend_from_slice(&v.to_le_bytes());
            }
        }
        std::fs::write(&ef_path, &bin).unwrap();
        let ef_clip = load_endfield_bin_clip(&ef_path).expect("load synthetic Endfield BIN");
        assert_eq!(ef_clip.tracks.len(), 1);
        assert_eq!(ef_clip.tracks[0].path_hash, Some(pelv_hash));
        assert_eq!(ef_clip.tracks[0].bone_name, "Bip001_Pelvis");
        let p0 = ef_clip.tracks[0].sample_pos(0.0, ef_clip.fps).unwrap();
        assert!((p0.x - 0.16).abs() < 1e-5 && (p0.y - 0.02).abs() < 1e-5);
    }

    #[test]
    fn optional_env_actor_load_probe() {
        if let Ok(p) = std::env::var("FORGE_ASSET_PROBE") {
            let t0 = std::time::Instant::now();
            let actor = load_actor_by_id_or_path(&p).expect("load probed actor");
            println!(
                "ASSET_PROBE_OK dt={:.3}s name={} verts={} tris={} bones={} submeshes={} bounds=({:.3}..{:.3})",
                t0.elapsed().as_secs_f64(),
                actor.name,
                actor.total_vertex_count(),
                actor.total_triangle_count(),
                actor.skeleton.bones.len(),
                actor.submeshes.len(),
                actor.bounds_min.y,
                actor.bounds_max.y
            );
        }
    }
}
