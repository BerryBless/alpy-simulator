use crate::model::*;
use glam::{Mat4, Quat, Vec2, Vec3, Vec4};
use rayon::prelude::*;
use serde::Deserialize;
use std::collections::{HashMap, HashSet};
use std::path::Path;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum AssetError {
    #[error("Failed to load FBX '{path}': {message}")]
    Fbx { path: String, message: String },
    #[error("Failed to load glTF/VRM '{path}': {message}")]
    Gltf { path: String, message: String },
    #[error("Failed to load OBJ '{path}': {message}")]
    Obj { path: String, message: String },
    #[error("Failed to load PMX '{path}': {message}")]
    Pmx { path: String, message: String },
    #[error("Unsupported asset format: {0}")]
    UnsupportedFormat(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

#[derive(Debug, Deserialize)]
struct SlotOverrideFile {
    slots: Vec<SlotOverrideEntry>,
}

#[derive(Debug, Deserialize)]
struct SlotOverrideEntry {
    slot: String,
    #[serde(rename = "baseColor")]
    base_color: String,
    #[serde(rename = "flipGreen", default)]
    flip_green: bool,
    #[serde(default)]
    mask: String,
    #[serde(default = "default_cutoff")]
    cutoff: f32,
    #[serde(default)]
    normal: String,
}

fn default_cutoff() -> f32 {
    -1.0
}

fn ufbx_vec3(v: ufbx::Vec3) -> Vec3 {
    Vec3::new(v.x as f32, v.y as f32, v.z as f32)
}

fn ufbx_vec2(v: ufbx::Vec2) -> Vec2 {
    // Flip V from OpenGL bottom-left UV to wgpu top-left texture UV!
    Vec2::new(v.x as f32, 1.0 - v.y as f32)
}

fn ufbx_quat(q: ufbx::Quat) -> Quat {
    let qt = Quat::from_xyzw(q.x as f32, q.y as f32, q.z as f32, q.w as f32);
    if qt.length_squared() > 1e-10 {
        qt.normalize()
    } else {
        Quat::IDENTITY
    }
}

fn ufbx_mat4(m: ufbx::Matrix) -> Mat4 {
    Mat4::from_cols(
        Vec4::new(m.m00 as f32, m.m10 as f32, m.m20 as f32, 0.0),
        Vec4::new(m.m01 as f32, m.m11 as f32, m.m21 as f32, 0.0),
        Vec4::new(m.m02 as f32, m.m12 as f32, m.m22 as f32, 0.0),
        Vec4::new(m.m03 as f32, m.m13 as f32, m.m23 as f32, 1.0),
    )
}

pub fn load_decoded_texture(path: &Path, is_srgb: bool) -> Option<DecodedTexture> {
    let img = image::open(path).ok()?;
    let rgba = img.to_rgba8();
    let (width, height) = rgba.dimensions();
    Some(DecodedTexture {
        width,
        height,
        rgba8: rgba.into_raw(),
        is_srgb,
    })
}

pub fn load_fbx_actor(
    fbx_path: &Path,
    textures_dir: Option<&Path>,
    slots_json_path: Option<&Path>,
) -> Result<ForgeActor, AssetError> {
    let path_str = fbx_path.to_string_lossy().to_string();
    let opts = ufbx::LoadOpts {
        target_axes: ufbx::CoordinateAxes::right_handed_y_up(),
        target_unit_meters: 1.0,
        space_conversion: ufbx::SpaceConversion::ModifyGeometry,
        generate_missing_normals: true,
        normalize_normals: true,
        normalize_tangents: true,
        clean_skin_weights: true,
        ignore_animation: true,
        ..Default::default()
    };

    let scene = ufbx::load_file(&path_str, opts).map_err(|e| AssetError::Fbx {
        path: path_str.clone(),
        message: format!("{e:?}"),
    })?;

    // 1. Collect all scene nodes in strict topological (parent-before-child) order.
    let mut visited_ids = HashSet::new();
    let mut ordered_node_indices = Vec::with_capacity(scene.nodes.len());
    let mut node_id_to_bone_idx: HashMap<u32, usize> = HashMap::new();

    fn dfs_collect(
        scene: &ufbx::Scene,
        node: &ufbx::Node,
        visited: &mut HashSet<u32>,
        out: &mut Vec<usize>,
    ) {
        let eid = node.element.element_id;
        if !visited.insert(eid) {
            return;
        }
        if let Some(scene_idx) = scene
            .nodes
            .iter()
            .position(|n| n.element.element_id == eid)
        {
            out.push(scene_idx);
        }
        for child in &node.children {
            dfs_collect(scene, child, visited, out);
        }
    }

    dfs_collect(&scene, &scene.root_node, &mut visited_ids, &mut ordered_node_indices);
    // CE-05 fix: Collect detached FBX subtrees topologically (roots first, then DFS) so parent < child
    // holds universally across all detached nodes too!
    for n in &scene.nodes {
        if n.parent.is_none() && !visited_ids.contains(&n.element.element_id) {
            dfs_collect(&scene, n, &mut visited_ids, &mut ordered_node_indices);
        }
    }
    for n in &scene.nodes {
        if !visited_ids.contains(&n.element.element_id) {
            dfs_collect(&scene, n, &mut visited_ids, &mut ordered_node_indices);
        }
    }

    let mut bones = Vec::with_capacity(ordered_node_indices.len());
    let mut name_to_index = HashMap::new();

    for scene_idx in ordered_node_indices {
        let node = &scene.nodes[scene_idx];
        let bone_idx = bones.len();
        node_id_to_bone_idx.insert(node.element.element_id, bone_idx);

        let parent = node
            .parent
            .as_ref()
            .and_then(|p| node_id_to_bone_idx.get(&p.element.element_id).copied());

        let name = node.element.name.to_string();
        if !name.is_empty() {
            name_to_index.entry(name.clone()).or_insert(bone_idx);
        }

        let rest_world_mat = ufbx_mat4(node.node_to_world);
        let (_, rest_world_rot, rest_world_pos) = rest_world_mat.to_scale_rotation_translation();

        bones.push(BoneNode {
            name,
            parent,
            rest_local_pos: ufbx_vec3(node.local_transform.translation),
            rest_local_rot: ufbx_quat(node.local_transform.rotation),
            rest_local_scale: ufbx_vec3(node.local_transform.scale),
            rest_world_pos,
            rest_world_rot: rest_world_rot.normalize(),
            rest_world_mat,
            inv_bind_mat: rest_world_mat.inverse(),
            is_skinned: false,
        });
    }

    // 2. Parse optional slots.json overrides & decode unique textures in parallel with rayon!
    let slot_overrides: HashMap<String, SlotOverrideEntry> = slots_json_path
        .and_then(|p| std::fs::read_to_string(p).ok())
        .and_then(|raw| serde_json::from_str::<SlotOverrideFile>(&raw).ok())
        .map(|f| {
            f.slots
                .into_iter()
                .map(|e| (e.slot.clone(), e))
                .collect()
        })
        .unwrap_or_default();

    // Collect unique texture paths to decode in parallel
    let mut tex_requests: Vec<(String, bool)> = Vec::new();
    let mut tex_req_set: HashSet<(String, bool)> = HashSet::new();
    if textures_dir.is_some() {
        for entry in slot_overrides.values() {
            for (fname, srgb) in [
                (&entry.base_color, true),
                (&entry.normal, false),
                (&entry.mask, false),
            ] {
                if !fname.is_empty() && tex_req_set.insert((fname.clone(), srgb)) {
                    tex_requests.push((fname.clone(), srgb));
                }
            }
        }
    }

    let decoded_tex_cache: HashMap<(String, bool), DecodedTexture> =
        if let Some(tdir) = textures_dir {
            tex_requests
                .par_iter()
                .filter_map(|(fname, srgb)| {
                    let full = tdir.join(fname);
                    load_decoded_texture(&full, *srgb).map(|t| ((fname.clone(), *srgb), t))
                })
                .collect()
        } else {
            HashMap::new()
        };

    // 3. Build materials list
    let mut materials: Vec<MaterialSlot> = Vec::with_capacity(scene.materials.len().max(1));
    let mut mat_id_to_idx: HashMap<u32, usize> = HashMap::new();

    for mat in &scene.materials {
        let name = mat.element.name.to_string();
        let role = SurfaceRole::classify_from_name(&name);
        let mut slot = MaterialSlot {
            name: name.clone(),
            surface_role: role,
            base_color: [
                mat.pbr.base_color.value_vec4.x as f32,
                mat.pbr.base_color.value_vec4.y as f32,
                mat.pbr.base_color.value_vec4.z as f32,
                1.0,
            ],
            metallic: mat.pbr.metalness.value_vec4.x as f32,
            roughness: (mat.pbr.roughness.value_vec4.x as f32).clamp(0.18, 0.95),
            is_cornea_catchlight: role == SurfaceRole::EyeCorneaCatchlight,
            is_transparent_occluder: name.to_ascii_lowercase().contains("occlusion")
                || name.to_ascii_lowercase().contains("tearline"),
            double_sided: role == SurfaceRole::Hair || role == SurfaceRole::Detail,
            ..Default::default()
        };
        if slot.base_color[0] < 0.01 && slot.base_color[1] < 0.01 && slot.base_color[2] < 0.01 {
            slot.base_color = [1.0, 1.0, 1.0, 1.0];
        }

        if let Some(ov) = slot_overrides.get(&name) {
            slot.flip_normal_green = ov.flip_green;
            slot.alpha_cutoff = ov.cutoff;
            if ov.cutoff > 0.0 {
                slot.double_sided = true;
            }
            if !ov.base_color.is_empty() {
                slot.base_color = [1.0, 1.0, 1.0, 1.0];
                slot.albedo_tex = decoded_tex_cache.get(&(ov.base_color.clone(), true)).cloned();
            }
            if !ov.normal.is_empty() {
                slot.normal_tex = decoded_tex_cache.get(&(ov.normal.clone(), false)).cloned();
            }
            if !ov.mask.is_empty() {
                slot.mask_tex = decoded_tex_cache.get(&(ov.mask.clone(), false)).cloned();
                slot.has_urp_mask = slot.mask_tex.is_some();
            }
            if ov.base_color.eq_ignore_ascii_case("T_Transparent.png") {
                slot.is_transparent_occluder = true;
            }
            if ov.base_color.eq_ignore_ascii_case("T_Eye_REF.png") {
                slot.is_cornea_catchlight = true;
                slot.surface_role = SurfaceRole::EyeCorneaCatchlight;
            }
        }

        let idx = materials.len();
        mat_id_to_idx.insert(mat.element.element_id, idx);
        materials.push(slot);
    }
    if materials.is_empty() {
        materials.push(MaterialSlot::default());
    }

    // 4. Extract skinned & static submeshes partitioned by material slot
    let mut submeshes = Vec::new();
    let mut bounds_min = Vec3::splat(f32::INFINITY);
    let mut bounds_max = Vec3::splat(f32::NEG_INFINITY);

    for node in &scene.nodes {
        let Some(mesh_ref) = &node.mesh else {
            continue;
        };
        let mesh: &ufbx::Mesh = mesh_ref;
        let mesh_name = if !node.element.name.is_empty() {
            node.element.name.to_string()
        } else {
            mesh.element.name.to_string()
        };
        let lower_mesh = mesh_name.to_ascii_lowercase();
        let is_body_mesh = !lower_mesh.contains("hair") && !lower_mesh.contains("underwear");

        let geom_to_world = ufbx_mat4(node.geometry_to_world);
        let normal_mat = geom_to_world.inverse().transpose();

        // Precompute per-control-vertex skinning (top 4 weights) & per-submesh inv_bind_mats (M4-13!)
        let skin_deformer = mesh.skin_deformers.first();
        let mut cluster_to_bone: Vec<Option<usize>> = Vec::new();
        let mut mesh_skin_inv_binds: HashMap<u16, Mat4> = HashMap::new();
        let mut per_ctrl_joints: Vec<[u16; 4]> = Vec::new();
        let mut per_ctrl_weights: Vec<[f32; 4]> = Vec::new();

        if let Some(skin) = skin_deformer {
            cluster_to_bone.reserve(skin.clusters.len());
            for cluster in &skin.clusters {
                let b_idx = cluster
                    .bone_node
                    .as_ref()
                    .and_then(|bn| node_id_to_bone_idx.get(&bn.element.element_id).copied());
                if let Some(bi) = b_idx {
                    // L9-04: Validate skeleton bone index fits in u16 before casting!
                    let bi_u16 = u16::try_from(bi).map_err(|_| AssetError::Fbx {
                        path: path_str.clone(),
                        message: format!("FBX skin bone index {bi} exceeds u16::MAX"),
                    })?;
                    let g2b = ufbx_mat4(cluster.geometry_to_bone);
                    let ibm = g2b * geom_to_world.inverse();
                    // M4-13: Preserve shared bone inv_bind_mat once initialized; store exact per-submesh IBM!
                    if !bones[bi].is_skinned {
                        bones[bi].is_skinned = true;
                        bones[bi].inv_bind_mat = ibm;
                    }
                    mesh_skin_inv_binds.insert(bi_u16, ibm);
                }
                cluster_to_bone.push(b_idx);
            }

            per_ctrl_joints.resize(mesh.num_vertices, [0; 4]);
            per_ctrl_weights.resize(mesh.num_vertices, [0.0; 4]);
            for v_idx in 0..mesh.num_vertices.min(skin.vertices.len()) {
                let sv = skin.vertices[v_idx];
                let begin = sv.weight_begin as usize;
                let count = sv.num_weights as usize;
                let mut pairs: Vec<(u16, f32)> = Vec::with_capacity(count);
                for k in 0..count {
                    let sw = skin.weights[begin + k];
                    if let Some(Some(bi)) = cluster_to_bone.get(sw.cluster_index as usize) {
                        let w = sw.weight as f32;
                        if w > 1e-6 {
                            let bi_u16 = u16::try_from(*bi).map_err(|_| AssetError::Fbx {
                                path: path_str.clone(),
                                message: format!("FBX vertex skin bone index {bi} exceeds u16::MAX"),
                            })?;
                            pairs.push((bi_u16, w));
                        }
                    }
                }
                pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
                pairs.truncate(4);
                let sum: f32 = pairs.iter().map(|p| p.1).sum();
                if sum > 1e-6 {
                    let mut j = [0u16; 4];
                    let mut w = [0.0f32; 4];
                    for (slot_i, (bi, wt)) in pairs.into_iter().enumerate() {
                        j[slot_i] = bi;
                        w[slot_i] = wt / sum;
                    }
                    per_ctrl_joints[v_idx] = j;
                    per_ctrl_weights[v_idx] = w;
                }
            }
        }

        // Pre-index blendshapes by control vertex for fast mapping into split submesh vertices!
        let mut raw_morphs: Vec<(String, HashMap<u32, (Vec3, Vec3)>)> = Vec::new();
        for bd in &mesh.blend_deformers {
            for ch in &bd.channels {
                let Some(shape) = ch.target_shape.as_ref() else {
                    continue;
                };
                let mname = if !ch.element.name.is_empty() {
                    ch.element.name.to_string()
                } else {
                    shape.element.name.to_string()
                };
                let mut map = HashMap::with_capacity(shape.num_offsets);
                let has_norm = shape.normal_offsets.len() == shape.num_offsets;
                for oi in 0..shape.num_offsets {
                    let cv = shape.offset_vertices[oi];
                    let dp = geom_to_world.transform_vector3(ufbx_vec3(shape.position_offsets[oi]));
                    let dn = if has_norm {
                        normal_mat.transform_vector3(ufbx_vec3(shape.normal_offsets[oi]))
                    } else {
                        Vec3::ZERO
                    };
                    if dp.length_squared() > 1e-12 || dn.length_squared() > 1e-12 {
                        map.insert(cv, (dp, dn));
                    }
                }
                if !map.is_empty() {
                    raw_morphs.push((mname, map));
                }
            }
        }

        // Triangulate each material part into a clean indexed SubMesh
        let parts_len = mesh.material_parts.len();
        let mut tri_scratch = Vec::with_capacity(mesh.max_face_triangles * 3 + 6);

        let part_iter_count = if parts_len > 0 { parts_len } else { 1 };
        for part_i in 0..part_iter_count {
            let (mat_idx, face_indices_slice): (usize, Vec<u32>) = if parts_len > 0 {
                let part = &mesh.material_parts[part_i];
                if part.num_triangles == 0 {
                    continue;
                }
                let mi = mesh
                    .materials
                    .get(part.index as usize)
                    .and_then(|m| mat_id_to_idx.get(&m.element.element_id).copied())
                    .unwrap_or(0);
                (mi, part.face_indices.iter().copied().collect())
            } else {
                (0, (0..mesh.num_faces as u32).collect())
            };

            let mut positions = Vec::new();
            let mut normals = Vec::new();
            let mut tangents = Vec::new();
            let mut uvs = Vec::new();
            let mut skin_joints = Vec::new();
            let mut skin_weights = Vec::new();
            let mut ctrl_verts = Vec::new();
            let mut indices = Vec::new();

            // Deduplicate identical (ctrl_vert, normal_bits, uv_bits, tangent_bits) within this material part
            let mut dedup: HashMap<(u32, [u32; 3], [u32; 2], [u32; 4]), u32> = HashMap::new();

            for &fi in &face_indices_slice {
                let face = mesh.faces[fi as usize];
                tri_scratch.clear();
                let num_tris = ufbx::triangulate_face_vec(&mut tri_scratch, mesh, face);
                let idx_count = (num_tris as usize) * 3;
                for tri_corners in tri_scratch[..idx_count].chunks_exact(3) {
                    // L4-02: Compute per-triangle UV handedness sign BEFORE dedup so mirrored UV seams
                    // never merge even when FBX omits vertex_tangent or vertex_bitangent!
                    let mut tri_uv_sign = 1.0f32;
                    let mut tri_uv_tan = Vec3::ZERO;
                    if (!mesh.vertex_tangent.exists || !mesh.vertex_bitangent.exists)
                        && mesh.vertex_uv.exists
                    {
                        let p0 = geom_to_world
                            .transform_point3(ufbx_vec3(mesh.vertex_position[tri_corners[0] as usize]));
                        let p1 = geom_to_world
                            .transform_point3(ufbx_vec3(mesh.vertex_position[tri_corners[1] as usize]));
                        let p2 = geom_to_world
                            .transform_point3(ufbx_vec3(mesh.vertex_position[tri_corners[2] as usize]));
                        let u0 = ufbx_vec2(mesh.vertex_uv[tri_corners[0] as usize]);
                        let u1 = ufbx_vec2(mesh.vertex_uv[tri_corners[1] as usize]);
                        let u2 = ufbx_vec2(mesh.vertex_uv[tri_corners[2] as usize]);
                        let e1 = p1 - p0;
                        let e2 = p2 - p0;
                        let d1 = u1 - u0;
                        let d2 = u2 - u0;
                        let det = d1.x * d2.y - d2.x * d1.y;
                        if det.abs() > 1e-8 {
                            let inv = 1.0 / det;
                            let sdir = (e1 * d2.y - e2 * d1.y) * inv;
                            let tdir = (e2 * d1.x - e1 * d2.x) * inv;
                            tri_uv_tan = sdir.normalize_or_zero();
                            let fnrm = e1.cross(e2).normalize_or_zero();
                            tri_uv_sign = if fnrm.cross(sdir).dot(tdir) < 0.0 {
                                -1.0
                            } else {
                                1.0
                            };
                        }
                    }

                    for &mesh_corner in tri_corners {
                        let ci = mesh_corner as usize;
                        let cv = mesh.vertex_indices[ci];
                        let p_local = ufbx_vec3(mesh.vertex_position[ci]);
                        let p_world = geom_to_world.transform_point3(p_local);
                        let n_local = if mesh.vertex_normal.exists {
                            ufbx_vec3(mesh.vertex_normal[ci])
                        } else {
                            Vec3::Y
                        };
                        let n_world = normal_mat.transform_vector3(n_local).normalize_or_zero();
                        let n_world = if n_world.length_squared() < 1e-6 {
                            Vec3::Y
                        } else {
                            n_world
                        };
                        let uv = if mesh.vertex_uv.exists {
                            ufbx_vec2(mesh.vertex_uv[ci])
                        } else {
                            Vec2::ZERO
                        };
                        let t_world = if mesh.vertex_tangent.exists {
                            let tw = geom_to_world
                                .transform_vector3(ufbx_vec3(mesh.vertex_tangent[ci]))
                                .normalize_or_zero();
                            if tw.length_squared() > 1e-5 {
                                let sign = if mesh.vertex_bitangent.exists {
                                    let bw = geom_to_world
                                        .transform_vector3(ufbx_vec3(mesh.vertex_bitangent[ci]))
                                        .normalize_or_zero();
                                    if n_world.cross(tw).dot(bw) < 0.0 {
                                        -1.0
                                    } else {
                                        1.0
                                    }
                                } else {
                                    tri_uv_sign
                                };
                                Vec4::new(tw.x, tw.y, tw.z, sign)
                            } else {
                                fallback_tangent(n_world)
                            }
                        } else if tri_uv_tan.length_squared() > 1e-5 {
                            let ortho = (tri_uv_tan - n_world * n_world.dot(tri_uv_tan))
                                .normalize_or_zero();
                            if ortho.length_squared() > 1e-5 {
                                Vec4::new(ortho.x, ortho.y, ortho.z, tri_uv_sign)
                            } else {
                                fallback_tangent(n_world)
                            }
                        } else {
                            fallback_tangent(n_world)
                        };

                        // L-05 + L4-02: Include quantized explicit tangent when FBX provides one, or ONLY
                        // UV handedness sign (`+1`/`-1`) when tangents are computed via MikkTSpace averaging,
                        // so smooth shared vertices deduplicate cleanly (~107k verts) while mirrored UV seams still split!
                        let tan_key = if mesh.vertex_tangent.exists {
                            [
                                (t_world.x * 1000.0).round() as i32 as u32,
                                (t_world.y * 1000.0).round() as i32 as u32,
                                (t_world.z * 1000.0).round() as i32 as u32,
                                if t_world.w < 0.0 { 0u32 } else { 1u32 },
                            ]
                        } else {
                            [0u32, 0u32, 0u32, if t_world.w < 0.0 { 0u32 } else { 1u32 }]
                        };
                        let key = (
                            cv,
                            [
                                (n_world.x * 1000.0).round() as i32 as u32,
                                (n_world.y * 1000.0).round() as i32 as u32,
                                (n_world.z * 1000.0).round() as i32 as u32,
                            ],
                            [
                                (uv.x * 10000.0).round() as i32 as u32,
                                (uv.y * 10000.0).round() as i32 as u32,
                            ],
                            tan_key,
                        );

                        let out_v = if let Some(&existing) = dedup.get(&key) {
                            existing
                        } else {
                            let new_idx = positions.len() as u32;
                            dedup.insert(key, new_idx);
                            bounds_min = bounds_min.min(p_world);
                            bounds_max = bounds_max.max(p_world);
                            positions.push(p_world);
                            normals.push(n_world);
                            tangents.push(t_world);
                            uvs.push(uv);
                            if !per_ctrl_joints.is_empty() {
                                skin_joints.push(per_ctrl_joints[cv as usize]);
                                skin_weights.push(per_ctrl_weights[cv as usize]);
                            } else {
                                skin_joints.push([0; 4]);
                                skin_weights.push([1.0, 0.0, 0.0, 0.0]);
                            }
                            ctrl_verts.push(cv);
                            new_idx
                        };
                        indices.push(out_v);
                    }
                }
            }

            if indices.is_empty() {
                continue;
            }

            // Compute MikkTSpace-style UV tangents (or handedness sign if FBX lacked bitangent)
            if !mesh.vertex_tangent.exists || !mesh.vertex_bitangent.exists {
                compute_uv_tangents(&positions, &normals, &uvs, &indices, &mut tangents);
            }

            // Remap morph targets to this submesh's vertex indices
            let mut morph_targets = Vec::new();
            for (mname, map) in &raw_morphs {
                let mut deltas = Vec::new();
                for (vi, &cv) in ctrl_verts.iter().enumerate() {
                    if let Some(&(dp, dn)) = map.get(&cv) {
                        deltas.push(SparseMorphDelta {
                            vertex_index: vi as u32,
                            delta_pos: dp,
                            delta_normal: dn,
                        });
                    }
                }
                if !deltas.is_empty() {
                    morph_targets.push(MorphTarget {
                        name: mname.clone(),
                        deltas,
                    });
                }
            }

            let part_name = format!(
                "{}::{}",
                mesh_name,
                materials.get(mat_idx).map(|m| m.name.as_str()).unwrap_or("default")
            );
            let vcount_sm = positions.len();
            submeshes.push(SubMesh {
                name: part_name,
                material_index: mat_idx,
                is_body_mesh,
                base_positions: positions,
                base_normals: normals,
                base_tangents: tangents,
                uvs,
                base_colors: vec![[1.0, 1.0, 1.0, 1.0]; vcount_sm],
                skin_joints,
                skin_weights,
                skin_inv_binds: mesh_skin_inv_binds.clone(),
                indices,
                morph_targets,
                is_skinned: skin_deformer.is_some(),
                // M-07: `base_positions`/`base_normals`/`base_tangents` already have `geom_to_world` baked above,
                // so `static_world_mat` MUST stay identity to avoid double-transforming static props/meshes!
                static_world_mat: Mat4::IDENTITY,
            });
        }
    }

    if !bounds_min.is_finite() {
        bounds_min = Vec3::new(-0.5, 0.0, -0.5);
        bounds_max = Vec3::new(0.5, 1.7, 0.5);
    }

    let actor_name = fbx_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("FBXActor")
        .to_string();

    let mut actor = ForgeActor {
        name: actor_name,
        source_path: fbx_path.to_path_buf(),
        skeleton: Skeleton {
            bones,
            name_to_index,
        },
        submeshes,
        materials,
        capabilities: ActorCapabilities::default(),
        vrm_meta: None,
        bounds_min,
        bounds_max,
    };
    actor.detect_capabilities();
    Ok(actor)
}

pub fn fallback_tangent(n: Vec3) -> Vec4 {
    let ref_v = if n.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
    let t = ref_v.cross(n).normalize_or_zero();
    Vec4::new(t.x, t.y, t.z, 1.0)
}

pub fn compute_uv_tangents(
    positions: &[Vec3],
    normals: &[Vec3],
    uvs: &[Vec2],
    indices: &[u32],
    out_tangents: &mut [Vec4],
) {
    let n = positions.len();
    // H4-01: Guard against mismatched attribute arrays or out-of-bounds indices (zero panics!)
    if normals.len() != n || uvs.len() != n || out_tangents.len() != n {
        return;
    }
    let mut tan1 = vec![Vec3::ZERO; n];
    let mut tan2 = vec![Vec3::ZERO; n];

    for tri in indices.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if i0 >= n || i1 >= n || i2 >= n {
            continue;
        }
        let p0 = positions[i0];
        let p1 = positions[i1];
        let p2 = positions[i2];
        let w0 = uvs[i0];
        let w1 = uvs[i1];
        let w2 = uvs[i2];

        let e1 = p1 - p0;
        let e2 = p2 - p0;
        let d1 = w1 - w0;
        let d2 = w2 - w0;
        let det = d1.x * d2.y - d2.x * d1.y;
        if det.abs() < 1e-8 {
            continue;
        }
        let inv = 1.0 / det;
        let sdir = (e1 * d2.y - e2 * d1.y) * inv;
        let tdir = (e2 * d1.x - e1 * d2.x) * inv;
        tan1[i0] += sdir;
        tan1[i1] += sdir;
        tan1[i2] += sdir;
        tan2[i0] += tdir;
        tan2[i1] += tdir;
        tan2[i2] += tdir;
    }

    for i in 0..n {
        let nrm = normals[i];
        let t = tan1[i];
        let ortho = (t - nrm * nrm.dot(t)).normalize_or_zero();
        if ortho.length_squared() > 1e-5 {
            let w = if nrm.cross(t).dot(tan2[i]) < 0.0 {
                -1.0
            } else {
                1.0
            };
            out_tangents[i] = Vec4::new(ortho.x, ortho.y, ortho.z, w);
        } else {
            out_tangents[i] = fallback_tangent(nrm);
        }
    }
}
