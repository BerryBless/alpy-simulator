use glam::{Mat4, Quat, Vec2, Vec3, Vec4};
use std::collections::HashMap;
use std::path::PathBuf;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum SurfaceRole {
    Fabric = 0,
    Skin = 1,
    Hair = 2,
    Iris = 3,
    Lacquer = 4,
    Silk = 5,
    Detail = 6,
    EyeCorneaCatchlight = 7,
    Face = 11,
    Stocking = 12,
}

impl SurfaceRole {
    pub fn classify_from_name(name: &str) -> Self {
        let lower = name.to_ascii_lowercase();
        if lower.contains("eyeretina")
            || lower.contains("cornea")
            || lower.contains("eye_ref")
            || lower == "eyes+"
            || lower.contains("eyeblend")
            || name.contains("ハイライト")
            || name.contains("瞳ハイライト")
        {
            Self::EyeCorneaCatchlight
        } else if lower.contains("occlusion")
            || lower.contains("tearline")
            || lower.contains("eyelash")
            || lower.contains("lash")
            || lower.contains("brow")
            || lower.contains("mouth")
            || name.contains("まつげ")
            || name.contains("睫毛")
            || name.contains("まゆ")
            || name.contains("眉")
            || name.contains("口")
            || name.contains("歯")
            || name.contains("舌")
        {
            Self::Detail
        } else if lower.contains("eye")
            || lower.contains("iris")
            || lower.contains("pupil")
            || name.contains("瞳")
            || name.contains("白目")
            || name.contains("黒目")
            || name.contains("虹彩")
            || name.contains("目")
        {
            Self::Iris
        } else if lower.contains("hair")
            || name.contains("髪")
            || name.contains("ツインテ")
            || name.contains("ポニテ")
            || name.contains("もみあげ")
        {
            Self::Hair
        } else if lower.contains("face")
            || lower.contains("head")
            || name.contains("顔")
            || name.contains("かお")
        {
            Self::Face
        } else if lower.contains("stocking")
            || lower.contains("tights")
            || lower.contains("pantyhose")
            || lower.contains("sock")
            || lower.contains("body01_b02")
            || lower.contains("cynthiadefault_c_body01_a02")
            || lower.contains("gratiadefault_c_body01_a02")
            || lower.contains("gratiadefault_c_body01_a04")
            || lower.contains("gratiadefault_c_equip01_b02")
            || name.contains("タイツ")
            || name.contains("ストッキング")
            || name.contains("ニーソ")
            || name.contains("靴下")
        {
            Self::Stocking
        } else if (lower.contains("body") && !lower.starts_with("mi_"))
            || lower.contains("skin")
            || lower.contains("toe")
            || name.contains("肌")
            || name.contains("皮膚")
            || name.contains("素体")
            || name.contains("体")
        {
            Self::Skin
        } else if lower.contains("silk")
            || lower.contains("satin")
            || lower.contains("lace")
            || name.contains("シルク")
            || name.contains("レース")
            || name.contains("サテン")
        {
            Self::Silk
        } else if lower.contains("lacquer")
            || lower.contains("metal")
            || lower.contains("armor")
            || name.contains("金属")
            || name.contains("鎧")
            || name.contains("アーマー")
        {
            Self::Lacquer
        } else {
            Self::Fabric
        }
    }
}

#[derive(Debug, Clone)]
pub struct DecodedTexture {
    pub width: u32,
    pub height: u32,
    pub rgba8: Vec<u8>,
    pub is_srgb: bool,
}

#[derive(Debug, Clone)]
pub struct MaterialSlot {
    pub name: String,
    pub surface_role: SurfaceRole,
    pub base_color: [f32; 4],
    pub shade_color: [f32; 3],
    pub metallic: f32,
    pub roughness: f32,
    pub alpha_cutoff: f32,
    pub alpha_blend: bool,
    pub double_sided: bool,
    pub flip_normal_green: bool,
    pub is_cornea_catchlight: bool,
    pub is_transparent_occluder: bool,
    pub has_urp_mask: bool,
    pub has_gltf_orm: bool,
    pub albedo_tex: Option<DecodedTexture>,
    pub normal_tex: Option<DecodedTexture>,
    pub mask_tex: Option<DecodedTexture>,
}

impl Default for MaterialSlot {
    fn default() -> Self {
        Self {
            name: "Default".to_string(),
            surface_role: SurfaceRole::Fabric,
            base_color: [0.85, 0.85, 0.88, 1.0],
            shade_color: [0.65, 0.58, 0.68],
            metallic: 0.0,
            roughness: 0.65,
            alpha_cutoff: -1.0,
            alpha_blend: false,
            double_sided: false,
            flip_normal_green: false,
            is_cornea_catchlight: false,
            is_transparent_occluder: false,
            has_urp_mask: false,
            has_gltf_orm: false,
            albedo_tex: None,
            normal_tex: None,
            mask_tex: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct BoneNode {
    pub name: String,
    pub parent: Option<usize>,
    pub rest_local_pos: Vec3,
    pub rest_local_rot: Quat,
    pub rest_local_scale: Vec3,
    pub rest_world_pos: Vec3,
    pub rest_world_rot: Quat,
    pub rest_world_mat: Mat4,
    pub inv_bind_mat: Mat4,
    pub is_skinned: bool,
}

#[derive(Debug, Clone, Default)]
pub struct Skeleton {
    /// Guaranteed topological order: every bone's parent has a smaller index.
    pub bones: Vec<BoneNode>,
    pub name_to_index: HashMap<String, usize>,
}

impl Skeleton {
    pub fn find(&self, name: &str) -> Option<usize> {
        self.name_to_index.get(name).copied()
    }

    pub fn unique_skinned_count(&self) -> usize {
        self.bones.iter().filter(|b| b.is_skinned).count()
    }

    /// Evaluates world matrices given per-bone local TRS arrays.
    pub fn compute_world_matrices(
        &self,
        local_pos: &[Vec3],
        local_rot: &[Quat],
        local_scale: &[Vec3],
        out_world: &mut [Mat4],
    ) {
        for i in 0..self.bones.len() {
            let local = Mat4::from_scale_rotation_translation(
                local_scale[i],
                local_rot[i],
                local_pos[i],
            );
            out_world[i] = match self.bones[i].parent {
                Some(p) => out_world[p] * local,
                None => local,
            };
        }
    }
}

#[derive(Debug, Clone)]
pub struct SparseMorphDelta {
    pub vertex_index: u32,
    pub delta_pos: Vec3,
    pub delta_normal: Vec3,
}

#[derive(Debug, Clone)]
pub struct MorphTarget {
    pub name: String,
    pub deltas: Vec<SparseMorphDelta>,
}

#[derive(Debug, Clone)]
pub struct SubMesh {
    pub name: String,
    pub material_index: usize,
    pub is_body_mesh: bool,
    pub base_positions: Vec<Vec3>,
    pub base_normals: Vec<Vec3>,
    pub base_tangents: Vec<Vec4>,
    pub uvs: Vec<Vec2>,
    /// M8-04: Per-vertex `COLOR_0` RGBA (defaults to `[1, 1, 1, 1]`), multiplied into baseColor & alpha in WGSL!
    pub base_colors: Vec<[f32; 4]>,
    pub skin_joints: Vec<[u16; 4]>,
    pub skin_weights: Vec<[f32; 4]>,
    /// Per-submesh inverse bind matrices (prevents cross-skin overwrites when multiple skins share joints).
    pub skin_inv_binds: HashMap<u16, Mat4>,
    pub indices: Vec<u32>,
    pub morph_targets: Vec<MorphTarget>,
    /// True if mesh vertices are influenced by skeleton bones.
    pub is_skinned: bool,
    /// Node transform for unskinned meshes.
    pub static_world_mat: Mat4,
}

#[derive(Debug, Clone, Default)]
pub struct ActorCapabilities {
    pub has_soft_tissue_20: bool,
    pub has_foot_arm_ik: bool,
    pub has_body_morph_14: bool,
    pub has_vrm_expressions: bool,
    pub has_hair_bones: bool,
}

#[derive(Debug, Clone, Default)]
pub struct VrmExpressionBinding {
    pub name: String,
    pub submesh_morphs: Vec<(usize, usize, f32)>,
}

#[derive(Debug, Clone, Default)]
pub struct VrmSpringJoint {
    pub bone_index: usize,
    pub hit_radius: f32,
    pub stiffness: f32,
    pub gravity_power: f32,
    pub gravity_dir: Vec3,
    pub drag_force: f32,
}

#[derive(Debug, Clone, Default)]
pub struct VrmSpringGroup {
    pub name: String,
    pub joints: Vec<VrmSpringJoint>,
    pub collider_indices: Vec<usize>,
}

#[derive(Debug, Clone)]
pub enum VrmColliderShape {
    Sphere { offset: Vec3, radius: f32 },
    Capsule { offset: Vec3, tail: Vec3, radius: f32 },
}

#[derive(Debug, Clone)]
pub struct VrmCollider {
    pub bone_index: usize,
    pub shape: VrmColliderShape,
}

#[derive(Debug, Clone, Default)]
pub struct VrmMeta {
    pub humanoid_bones: HashMap<String, usize>,
    pub expressions: Vec<VrmExpressionBinding>,
    pub colliders: Vec<VrmCollider>,
    pub spring_groups: Vec<VrmSpringGroup>,
}

#[derive(Debug, Clone, Default)]
pub struct ForgeActor {
    pub name: String,
    pub source_path: PathBuf,
    pub skeleton: Skeleton,
    pub submeshes: Vec<SubMesh>,
    pub materials: Vec<MaterialSlot>,
    pub capabilities: ActorCapabilities,
    pub vrm_meta: Option<VrmMeta>,
    pub bounds_min: Vec3,
    pub bounds_max: Vec3,
}

impl ForgeActor {
    pub fn total_vertex_count(&self) -> usize {
        self.submeshes.iter().map(|m| m.base_positions.len()).sum()
    }

    pub fn body_vertex_count(&self) -> usize {
        self.submeshes
            .iter()
            .filter(|m| m.is_body_mesh)
            .map(|m| m.base_positions.len())
            .sum()
    }

    pub fn total_triangle_count(&self) -> usize {
        self.submeshes.iter().map(|m| m.indices.len() / 3).sum()
    }

    pub fn height(&self) -> f32 {
        (self.bounds_max.y - self.bounds_min.y).max(0.1)
    }

    pub fn detect_capabilities(&mut self) {
        let skel = &self.skeleton;
        let has_ik = skel.find("M_Hips").is_some()
            && skel.find("L_Thigh").is_some()
            && skel.find("L_Shin").is_some()
            && skel.find("L_Foot").is_some()
            && skel.find("R_Thigh").is_some()
            && skel.find("R_Shin").is_some()
            && skel.find("R_Foot").is_some();

        let has_soft = skel.find("L_Breast2_sub02").is_some()
            && skel.find("JIG_Butt_Dome_L").is_some()
            && skel.find("JIG_Belly_Lower").is_some();

        let has_hair = skel
            .bones
            .iter()
            .any(|b| b.name.starts_with("Hair02_") || b.name.to_ascii_lowercase().contains("hair"));

        let has_morph_14 = self.submeshes.iter().any(|sm| {
            sm.morph_targets
                .iter()
                .any(|mt| mt.name.starts_with("Cust_"))
        });

        let has_vrm_expr = self
            .vrm_meta
            .as_ref()
            .is_some_and(|v| !v.expressions.is_empty());

        self.capabilities = ActorCapabilities {
            has_soft_tissue_20: has_soft,
            has_foot_arm_ik: has_ik,
            has_body_morph_14: has_morph_14,
            has_vrm_expressions: has_vrm_expr,
            has_hair_bones: has_hair,
        };
    }
}
