use crate::fbx_loader::{AssetError, compute_uv_tangents, fallback_tangent};
use crate::model::*;
use glam::{Mat4, Quat, Vec2, Vec3, Vec4};
use gltf::accessor::{DataType, Dimensions};
use std::collections::HashMap;
use std::path::Path;

/// H7-01 + L8-01: Strictly validates glTF accessor dimensions, component type, and integer normalization
/// BEFORE invoking `gltf::mesh::Reader` so malformed files NEVER trigger `gltf 1.4.1`'s internal `unreachable!()`!
fn validate_accessor(
    path_str: &str,
    label: &str,
    acc: &gltf::Accessor<'_>,
    allowed_dims: &[Dimensions],
    allowed_types: &[DataType],
    require_int_normalized: bool,
) -> Result<(), AssetError> {
    if !allowed_dims.contains(&acc.dimensions()) || !allowed_types.contains(&acc.data_type()) {
        return Err(AssetError::Gltf {
            path: path_str.to_string(),
            message: format!(
                "{label} accessor[{}] has invalid type {:?}/{:?} (expected {:?}/{:?})",
                acc.index(),
                acc.dimensions(),
                acc.data_type(),
                allowed_dims,
                allowed_types
            ),
        });
    }
    if require_int_normalized
        && matches!(acc.data_type(), DataType::U8 | DataType::U16)
        && !acc.normalized()
    {
        return Err(AssetError::Gltf {
            path: path_str.to_string(),
            message: format!(
                "{label} accessor[{}] with integer type {:?} must have normalized=true per glTF 2.0",
                acc.index(),
                acc.data_type()
            ),
        });
    }
    Ok(())
}

/// H9-03: Upper bound on single-accessor element count so zero-base sparse/virtual accessors
/// in tiny malicious files CANNOT trigger giant `Vec` OOM allocations!
const MAX_ACCESSOR_ELEMENTS: u64 = 10_000_000;

/// M9-05: Khronos glTF 2.0 Section 5.22 spec-compliant default material (`baseColorFactor = [1, 1, 1, 1]`).
fn gltf_default_material() -> MaterialSlot {
    MaterialSlot {
        name: "glTF_Default".to_string(),
        surface_role: MaterialSlot::default().surface_role,
        base_color: [1.0, 1.0, 1.0, 1.0],
        shade_color: [0.65, 0.58, 0.68],
        metallic: 1.0,
        roughness: 1.0,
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

/// M9-01 + M9-02: Validates raw GLB header/chunks (exact 4-byte alignment, `declared_len == raw.len()`,
/// preventing `gltf-1.4.1/src/binary.rs` underflow & trailing-data mismatch!) AND rejects ALL out-of-range
/// integers (including >u64::MAX literals promoted to f64 by `serde_json`!) BEFORE `gltf-json` deserialization!
fn prevalidate_raw_gltf_bytes<'a>(path_str: &str, raw: &'a [u8]) -> Result<&'a [u8], AssetError> {
    let err = |msg: String| AssetError::Gltf {
        path: path_str.to_string(),
        message: msg,
    };
    let (validated_slice, json_slice): (&'a [u8], &'a [u8]) = if raw.len() >= 4 && &raw[0..4] == b"glTF" {
        if raw.len() < 12 {
            return Err(err("GLB file shorter than 12-byte header".into()));
        }
        let version = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]);
        if version != 2 {
            return Err(err(format!("Unsupported GLB version {version} (expected 2)")));
        }
        let declared_len = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]) as usize;
        if declared_len < 12 || declared_len % 4 != 0 || declared_len != raw.len() {
            return Err(err(format!(
                "Invalid GLB declared length {declared_len} (must be >= 12, 4-byte aligned, and equal file len {})",
                raw.len()
            )));
        }
        let mut off = 12usize;
        let mut first_json: Option<&'a [u8]> = None;
        while off < declared_len {
            if off + 8 > declared_len {
                return Err(err("Truncated GLB chunk header".into()));
            }
            let chunk_len =
                u32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]) as usize;
            let chunk_ty =
                u32::from_le_bytes([raw[off + 4], raw[off + 5], raw[off + 6], raw[off + 7]]);
            if chunk_len % 4 != 0 {
                return Err(err(format!(
                    "GLB chunk length {chunk_len} is not 4-byte aligned per glTF 2.0 Section 4.4"
                )));
            }
            let end = off
                .checked_add(8)
                .and_then(|v| v.checked_add(chunk_len))
                .ok_or_else(|| err("GLB chunk length overflow".into()))?;
            if end > declared_len {
                return Err(err(format!(
                    "GLB chunk end {end} exceeds declared length {declared_len}"
                )));
            }
            if first_json.is_none() {
                if chunk_ty != 0x4E4F_534A {
                    return Err(err("First GLB chunk must be JSON (0x4E4F534A)".into()));
                }
                first_json = Some(&raw[off + 8..end]);
            }
            off = end;
        }
        let js = first_json.ok_or_else(|| err("GLB missing JSON chunk".into()))?;
        (&raw[..declared_len], js)
    } else {
        (raw, raw)
    };

    // M9-02: Walk raw JSON before `gltf-json` deserialization and reject ANY integer > u32::MAX
    // (including integers > u64::MAX promoted to integral f64 by `serde_json`!) outside `extras`
    let val: serde_json::Value = serde_json::from_slice(json_slice)
        .map_err(|e| err(format!("Invalid glTF JSON: {e}")))?;
    fn check_u32_ints(v: &serde_json::Value, key: Option<&str>) -> Result<(), String> {
        if key == Some("extras") {
            return Ok(());
        }
        match v {
            serde_json::Value::Number(n) => {
                if let Some(u) = n.as_u64() {
                    if u > u32::MAX as u64 {
                        return Err(format!(
                            "glTF integer value {u} exceeds u32::MAX (possible silent truncation)"
                        ));
                    }
                } else if let Some(i) = n.as_i64() {
                    if i < i32::MIN as i64 || i > u32::MAX as i64 {
                        return Err(format!("glTF integer value {i} outside 32-bit range"));
                    }
                } else if let Some(f) = n.as_f64() {
                    if !f.is_finite()
                        || (f.fract() == 0.0 && (f < i32::MIN as f64 || f > u32::MAX as f64))
                    {
                        return Err(format!(
                            "glTF oversized integral/non-finite numeric value {f} outside 32-bit range"
                        ));
                    }
                }
            }
            serde_json::Value::Array(arr) => {
                for item in arr {
                    check_u32_ints(item, None)?;
                }
            }
            serde_json::Value::Object(map) => {
                for (k, child) in map {
                    check_u32_ints(child, Some(k.as_str()))?;
                }
            }
            _ => {}
        }
        Ok(())
    }
    check_u32_ints(&val, None).map_err(err)?;
    Ok(validated_slice)
}

/// H8-01 + H8-02 + H9-01..03 + L9-01..02: Safe pre-validation of ALL glTF JSON indices, node DAG/cycle freedom,
/// image `uri`/`bufferView`+`mimeType`, `byteStride`, full buffer alignment, matrix last-column padding, and bounds
/// BEFORE invoking `gltf-json`'s `Root::validate()`, `gltf::import_images`, or `gltf::accessor::Iter`!
fn prevalidate_gltf_root(path_str: &str, root: &gltf::json::Root) -> Result<(), AssetError> {
    let err = |msg: String| AssetError::Gltf {
        path: path_str.to_string(),
        message: msg,
    };

    // 1. Validate bufferViews -> buffers bounds
    for (bvi, bv) in root.buffer_views.iter().enumerate() {
        let bi = bv.buffer.value();
        let Some(buf) = root.buffers.get(bi) else {
            return Err(err(format!(
                "bufferView[{bvi}] references out-of-bounds buffer[{bi}]"
            )));
        };
        let off = bv.byte_offset.map(|v| v.0).unwrap_or(0);
        let len = bv.byte_length.0;
        let end = off
            .checked_add(len)
            .ok_or_else(|| err(format!("bufferView[{bvi}] byte_offset + byte_length overflow")))?;
        if end > buf.byte_length.0 {
            return Err(err(format!(
                "bufferView[{bvi}] range {off}..{end} exceeds buffer[{bi}] length {}",
                buf.byte_length.0
            )));
        }
    }

    // Collect vertex-attribute accessor indices for L9-01 4-byte alignment checks per glTF 2.0 Section 3.6.2.4
    let mut vertex_attr_accessors = std::collections::HashSet::new();
    for mesh in &root.meshes {
        for prim in &mesh.primitives {
            for acc_idx in prim.attributes.values() {
                vertex_attr_accessors.insert(acc_idx.value());
            }
            if let Some(targets) = prim.targets.as_ref() {
                for mt in targets {
                    for idx in [mt.positions, mt.normals, mt.tangents].into_iter().flatten() {
                        vertex_attr_accessors.insert(idx.value());
                    }
                }
            }
        }
    }

    // 2. Validate ALL accessors: count >= 1 & <= MAX, component_type, type, byteStride, full alignment,
    // exact matrix last-column span (L9-02), and sparse bounds
    for (ai, acc) in root.accessors.iter().enumerate() {
        let comp_ty = match acc.component_type {
            gltf::json::validation::Checked::Valid(c) => c.0,
            gltf::json::validation::Checked::Invalid => {
                return Err(err(format!("accessor[{ai}] has invalid componentType")));
            }
        };
        let dims = match acc.type_ {
            gltf::json::validation::Checked::Valid(t) => t,
            gltf::json::validation::Checked::Invalid => {
                return Err(err(format!("accessor[{ai}] has invalid type")));
            }
        };
        let comp_size: u64 = match comp_ty {
            gltf::json::accessor::ComponentType::I8 | gltf::json::accessor::ComponentType::U8 => 1,
            gltf::json::accessor::ComponentType::I16 | gltf::json::accessor::ComponentType::U16 => 2,
            gltf::json::accessor::ComponentType::U32 | gltf::json::accessor::ComponentType::F32 => 4,
        };
        // L9-02: Per Khronos glTF 2.0 Section 3.6.2.4, tightly packed MAT2/MAT3 pad each column to 4 bytes,
        // while the final element's last column does NOT require trailing padding bytes!
        let (tight_stride, last_elem_bytes): (u64, u64) = match dims {
            gltf::json::accessor::Type::Scalar => (comp_size, comp_size),
            gltf::json::accessor::Type::Vec2 => (2 * comp_size, 2 * comp_size),
            gltf::json::accessor::Type::Vec3 => (3 * comp_size, 3 * comp_size),
            gltf::json::accessor::Type::Vec4 => (4 * comp_size, 4 * comp_size),
            gltf::json::accessor::Type::Mat2 => {
                let col_pad = (2 * comp_size).div_ceil(4) * 4;
                (2 * col_pad, col_pad + 2 * comp_size)
            }
            gltf::json::accessor::Type::Mat3 => {
                let col_pad = (3 * comp_size).div_ceil(4) * 4;
                (3 * col_pad, 2 * col_pad + 3 * comp_size)
            }
            gltf::json::accessor::Type::Mat4 => (16 * comp_size, 16 * comp_size),
        };
        let count = acc.count.0;
        if count == 0 || count > MAX_ACCESSOR_ELEMENTS {
            return Err(err(format!(
                "accessor[{ai}] count {count} out of allowed range 1..={MAX_ACCESSOR_ELEMENTS}"
            )));
        }
        let is_vattr = vertex_attr_accessors.contains(&ai);
        if let Some(bv_idx) = acc.buffer_view {
            let bvi = bv_idx.value();
            let Some(bv) = root.buffer_views.get(bvi) else {
                return Err(err(format!(
                    "accessor[{ai}] references out-of-bounds bufferView[{bvi}]"
                )));
            };
            let bv_off = bv.byte_offset.map(|v| v.0).unwrap_or(0);
            let stride = match bv.byte_stride {
                Some(s) => {
                    let sv = s.0 as u64;
                    if sv < tight_stride || sv % comp_size != 0 || (is_vattr && sv % 4 != 0) {
                        return Err(err(format!(
                            "accessor[{ai}] bufferView[{bvi}] byteStride {sv} invalid for tight_stride={tight_stride}, comp_size={comp_size}"
                        )));
                    }
                    sv
                }
                None => {
                    // L9-01: Per glTF 2.0 Section 3.6.2.4, even tightly packed vertex attributes (count > 1)
                    // MUST align every vertex element to a 4-byte boundary!
                    if is_vattr && count > 1 && tight_stride % 4 != 0 {
                        return Err(err(format!(
                            "vertex attribute accessor[{ai}] omits byteStride with non-4-byte tight stride {tight_stride}"
                        )));
                    }
                    tight_stride
                }
            };
            let off = acc.byte_offset.map(|v| v.0).unwrap_or(0);
            let abs_off = bv_off
                .checked_add(off)
                .ok_or_else(|| err(format!("accessor[{ai}] absolute offset overflow")))?;
            // L9-01: Per glTF 2.0 Section 3.6.2.4, check BOTH relative AND absolute buffer alignment (+ 4-byte for vertex attrs)!
            if off % comp_size != 0 || abs_off % comp_size != 0 {
                return Err(err(format!(
                    "accessor[{ai}] offset {off} (abs {abs_off}) not aligned to comp_size {comp_size}"
                )));
            }
            if is_vattr && (off % 4 != 0 || abs_off % 4 != 0) {
                return Err(err(format!(
                    "vertex attribute accessor[{ai}] offset {off} (abs {abs_off}) not 4-byte aligned per glTF 2.0"
                )));
            }
            let span = (count - 1)
                .checked_mul(stride)
                .and_then(|s| s.checked_add(last_elem_bytes))
                .and_then(|s| s.checked_add(off))
                .ok_or_else(|| err(format!("accessor[{ai}] byte span overflow")))?;
            if span > bv.byte_length.0 {
                return Err(err(format!(
                    "accessor[{ai}] requires {span} bytes > bufferView[{bvi}] length {}",
                    bv.byte_length.0
                )));
            }
        }
        if let Some(sp) = acc.sparse.as_ref() {
            if sp.count.0 == 0 || sp.count.0 > count {
                return Err(err(format!(
                    "accessor[{ai}] sparse.count {} must be in 1..={count}",
                    sp.count.0
                )));
            }
            let idx_ty = match sp.indices.component_type {
                gltf::json::validation::Checked::Valid(c) => c.0,
                gltf::json::validation::Checked::Invalid => {
                    return Err(err(format!(
                        "accessor[{ai}] sparse.indices invalid componentType"
                    )));
                }
            };
            let idx_size: u64 = match idx_ty {
                gltf::json::accessor::ComponentType::U8 => 1,
                gltf::json::accessor::ComponentType::U16 => 2,
                gltf::json::accessor::ComponentType::U32 => 4,
                _ => {
                    return Err(err(format!(
                        "accessor[{ai}] sparse.indices componentType must be U8/U16/U32"
                    )));
                }
            };
            let ibvi = sp.indices.buffer_view.value();
            let Some(ibv) = root.buffer_views.get(ibvi) else {
                return Err(err(format!(
                    "accessor[{ai}] sparse.indices references out-of-bounds bufferView[{ibvi}]"
                )));
            };
            if ibv.byte_stride.is_some() {
                return Err(err(format!(
                    "accessor[{ai}] sparse.indices bufferView[{ibvi}] must not define byteStride"
                )));
            }
            let ibv_off = ibv.byte_offset.map(|v| v.0).unwrap_or(0);
            let ioff = sp.indices.byte_offset.0;
            let abs_ioff = ibv_off
                .checked_add(ioff)
                .ok_or_else(|| err(format!("accessor[{ai}] sparse.indices offset overflow")))?;
            let ispan = sp
                .count
                .0
                .checked_mul(idx_size)
                .and_then(|s| s.checked_add(ioff))
                .ok_or_else(|| err(format!("accessor[{ai}] sparse.indices span overflow")))?;
            if ioff % idx_size != 0 || abs_ioff % idx_size != 0 || ispan > ibv.byte_length.0 {
                return Err(err(format!(
                    "accessor[{ai}] sparse.indices out of bounds or misaligned in bufferView[{ibvi}]"
                )));
            }

            let vbvi = sp.values.buffer_view.value();
            let Some(vbv) = root.buffer_views.get(vbvi) else {
                return Err(err(format!(
                    "accessor[{ai}] sparse.values references out-of-bounds bufferView[{vbvi}]"
                )));
            };
            if vbv.byte_stride.is_some() {
                return Err(err(format!(
                    "accessor[{ai}] sparse.values bufferView[{vbvi}] must not define byteStride"
                )));
            }
            let vbv_off = vbv.byte_offset.map(|v| v.0).unwrap_or(0);
            let voff = sp.values.byte_offset.0;
            let abs_voff = vbv_off
                .checked_add(voff)
                .ok_or_else(|| err(format!("accessor[{ai}] sparse.values offset overflow")))?;
            let vspan = (sp.count.0 - 1)
                .checked_mul(tight_stride)
                .and_then(|s| s.checked_add(last_elem_bytes))
                .and_then(|s| s.checked_add(voff))
                .ok_or_else(|| err(format!("accessor[{ai}] sparse.values span overflow")))?;
            // L9-01: Khronos glTF 2.0 Sections 3.6.2.4 & 5.4 require vertex attribute alignment (4-byte)
            // on sparse.values offsets AND tightly-packed strides when count > 1!
            let val_align = if is_vattr { comp_size.max(4) } else { comp_size };
            if voff % val_align != 0
                || abs_voff % val_align != 0
                || vspan > vbv.byte_length.0
                || (is_vattr && sp.count.0 > 1 && tight_stride % 4 != 0)
            {
                return Err(err(format!(
                    "accessor[{ai}] sparse.values out of bounds or misaligned in bufferView[{vbvi}]"
                )));
            }
        }
    }

    // 3. Validate mesh primitive, morph target, skin, node, animation, image, texture, scene index bounds
    let n_acc = root.accessors.len();
    let n_mat = root.materials.len();
    let n_nodes = root.nodes.len();
    let n_meshes = root.meshes.len();
    let n_skins = root.skins.len();
    let n_bvs = root.buffer_views.len();
    let n_imgs = root.images.len();
    let n_samps = root.samplers.len();
    let n_scenes = root.scenes.len();

    // H9-02: Validate images (`uri` XOR `bufferView`, and `mimeType` REQUIRED whenever `bufferView` is set!)
    for (ii, img) in root.images.iter().enumerate() {
        let has_uri = img.uri.is_some();
        let has_bv = img.buffer_view.is_some();
        if has_uri == has_bv {
            return Err(err(format!(
                "image[{ii}] must specify exactly one of 'uri' or 'bufferView'"
            )));
        }
        if let Some(bv) = img.buffer_view {
            if bv.value() >= n_bvs {
                return Err(err(format!(
                    "image[{ii}] bufferView[{}] out of bounds (len={n_bvs})",
                    bv.value()
                )));
            }
            if img.mime_type.is_none() {
                return Err(err(format!(
                    "image[{ii}] with bufferView is missing required 'mimeType' per glTF 2.0"
                )));
            }
        }
    }
    for (ti, tex) in root.textures.iter().enumerate() {
        if tex.source.value() >= n_imgs {
            return Err(err(format!("texture[{ti}] image source out of bounds")));
        }
        if let Some(si) = tex.sampler
            && si.value() >= n_samps
        {
            return Err(err(format!("texture[{ti}] sampler out of bounds")));
        }
    }
    if let Some(sc) = root.scene
        && sc.value() >= n_scenes
    {
        return Err(err("default scene index out of bounds".into()));
    }
    for (si, scene) in root.scenes.iter().enumerate() {
        for n in &scene.nodes {
            if n.value() >= n_nodes {
                return Err(err(format!("scene[{si}] node out of bounds")));
            }
        }
    }

    for (mi, mesh) in root.meshes.iter().enumerate() {
        for (pi, prim) in mesh.primitives.iter().enumerate() {
            for (sem, acc_idx) in &prim.attributes {
                if acc_idx.value() >= n_acc {
                    return Err(err(format!(
                        "mesh[{mi}].primitive[{pi}] attribute {sem:?} accessor[{}] out of bounds (len={n_acc})",
                        acc_idx.value()
                    )));
                }
            }
            if let Some(ia) = prim.indices
                && ia.value() >= n_acc
            {
                return Err(err(format!(
                    "mesh[{mi}].primitive[{pi}] indices accessor[{}] out of bounds (len={n_acc})",
                    ia.value()
                )));
            }
            if let Some(mat_i) = prim.material
                && mat_i.value() >= n_mat
            {
                return Err(err(format!(
                    "mesh[{mi}].primitive[{pi}] material[{}] out of bounds (len={n_mat})",
                    mat_i.value()
                )));
            }
            if let Some(targets) = prim.targets.as_ref() {
                for (ti, mt) in targets.iter().enumerate() {
                    for idx in [mt.positions, mt.normals, mt.tangents].into_iter().flatten() {
                        if idx.value() >= n_acc {
                            return Err(err(format!(
                                "mesh[{mi}].primitive[{pi}].target[{ti}] accessor[{}] out of bounds (len={n_acc})",
                                idx.value()
                            )));
                        }
                    }
                }
            }
        }
    }
    for (si, skin) in root.skins.iter().enumerate() {
        if let Some(ibm) = skin.inverse_bind_matrices
            && ibm.value() >= n_acc
        {
            return Err(err(format!(
                "skin[{si}] inverseBindMatrices accessor[{}] out of bounds (len={n_acc})",
                ibm.value()
            )));
        }
        if let Some(sk) = skin.skeleton
            && sk.value() >= n_nodes
        {
            return Err(err(format!("skin[{si}] skeleton node out of bounds")));
        }
        for j in &skin.joints {
            if j.value() >= n_nodes {
                return Err(err(format!("skin[{si}] joint node out of bounds")));
            }
        }
    }

    // H9-01: Validate node index bounds, strict single-parent tree invariant, AND iterative acyclicity!
    let mut parent_count = vec![0usize; n_nodes];
    for (ni, node) in root.nodes.iter().enumerate() {
        if let Some(m) = node.mesh
            && m.value() >= n_meshes
        {
            return Err(err(format!("node[{ni}] mesh out of bounds")));
        }
        if let Some(s) = node.skin
            && s.value() >= n_skins
        {
            return Err(err(format!("node[{ni}] skin out of bounds")));
        }
        if let Some(children) = node.children.as_ref() {
            for c in children {
                let ci = c.value();
                if ci >= n_nodes {
                    return Err(err(format!("node[{ni}] child out of bounds")));
                }
                if ci == ni {
                    return Err(err(format!("node[{ni}] self-cycle forbidden")));
                }
                parent_count[ci] += 1;
                if parent_count[ci] > 1 {
                    return Err(err(format!(
                        "node[{ci}] has multiple parents (violates glTF 2.0 node tree)"
                    )));
                }
            }
        }
    }
    // Kahn topological count guarantees ZERO cycles (including disconnected cycles!) in O(V+E) non-recursively!
    let mut queue: std::collections::VecDeque<usize> = parent_count
        .iter()
        .enumerate()
        .filter_map(|(i, &deg)| (deg == 0).then_some(i))
        .collect();
    let mut visited_nodes = 0usize;
    while let Some(u) = queue.pop_front() {
        visited_nodes += 1;
        if let Some(children) = root.nodes[u].children.as_ref() {
            for c in children {
                let ci = c.value();
                parent_count[ci] -= 1;
                if parent_count[ci] == 0 {
                    queue.push_back(ci);
                }
            }
        }
    }
    if visited_nodes != n_nodes {
        return Err(err(format!(
            "glTF node hierarchy contains cycle(s) ({visited_nodes}/{n_nodes} acyclic)"
        )));
    }

    for (ai, anim) in root.animations.iter().enumerate() {
        for s in &anim.samplers {
            if s.input.value() >= n_acc || s.output.value() >= n_acc {
                return Err(err(format!("animation[{ai}] sampler accessor out of bounds")));
            }
        }
        for ch in &anim.channels {
            if ch.sampler.value() >= anim.samplers.len() {
                return Err(err(format!("animation[{ai}] channel sampler out of bounds")));
            }
            if ch.target.node.value() >= n_nodes {
                return Err(err(format!("animation[{ai}] channel target node out of bounds")));
            }
        }
    }
    Ok(())
}

/// M9-03: Strictly verifies every sparse accessor's index buffer is strictly ascending (`prev < idx`)
/// and within `0..accessor.count`, preventing silent entry drops in `gltf-1.4.1`'s `SparseIter`!
fn validate_sparse_accessor_indices(
    path_str: &str,
    doc: &gltf::Document,
    buffers: &[gltf::buffer::Data],
) -> Result<(), AssetError> {
    let err = |msg: String| AssetError::Gltf {
        path: path_str.to_string(),
        message: msg,
    };
    for acc in doc.accessors() {
        let Some(sp) = acc.sparse() else {
            continue;
        };
        let count = acc.count();
        let sp_count = sp.count();
        let idx_info = sp.indices();
        let view = idx_info.view();
        let Some(buf) = buffers.get(view.buffer().index()) else {
            return Err(err(format!(
                "accessor[{}] sparse.indices missing buffer",
                acc.index()
            )));
        };
        let start = view
            .offset()
            .checked_add(idx_info.offset())
            .ok_or_else(|| err("sparse index offset overflow".into()))?;
        let elem_sz = idx_info.index_type().size();
        let total = sp_count
            .checked_mul(elem_sz)
            .and_then(|n| start.checked_add(n))
            .ok_or_else(|| err("sparse index span overflow".into()))?;
        let Some(slice) = buf.0.get(start..total) else {
            return Err(err(format!(
                "accessor[{}] sparse.indices range {start}..{total} exceeds buffer len {}",
                acc.index(),
                buf.0.len()
            )));
        };
        let mut prev: Option<usize> = None;
        for i in 0..sp_count {
            let b = &slice[i * elem_sz..(i + 1) * elem_sz];
            let idx = match idx_info.index_type() {
                gltf::accessor::sparse::IndexType::U8 => b[0] as usize,
                gltf::accessor::sparse::IndexType::U16 => u16::from_le_bytes([b[0], b[1]]) as usize,
                gltf::accessor::sparse::IndexType::U32 => {
                    u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize
                }
            };
            if idx >= count {
                return Err(err(format!(
                    "accessor[{}] sparse index {idx} >= accessor.count {count}",
                    acc.index()
                )));
            }
            if let Some(p) = prev
                && idx <= p
            {
                return Err(err(format!(
                    "accessor[{}] sparse indices not strictly ascending ({idx} <= {p})",
                    acc.index()
                )));
            }
            prev = Some(idx);
        }
    }
    Ok(())
}

pub fn load_gltf_or_vrm_actor(path: &Path) -> Result<ForgeActor, AssetError> {
    let path_str = path.to_string_lossy().to_string();
    // M9-01 + M9-02 + H8-01 + H8-02: Validate raw GLB header/chunks & 64-bit JSON ints BEFORE `gltf` parsing,
    // then pre-validate ALL indices, node DAG, image fields, strides, and bounds BEFORE `Root::validate`!
    let raw = std::fs::read(path).map_err(|e| AssetError::Gltf {
        path: path_str.clone(),
        message: e.to_string(),
    })?;
    let validated_raw_in = prevalidate_raw_gltf_bytes(&path_str, &raw)?;
    let decoded_owned = crate::meshopt_decode::maybe_preprocess_meshopt_and_quantization(
        validated_raw_in,
        path.parent(),
        &path_str,
    )?;
    let validated_raw: &[u8] = match decoded_owned.as_deref() {
        Some(decoded) => prevalidate_raw_gltf_bytes(&path_str, decoded)?,
        None => validated_raw_in,
    };
    let gltf_file = gltf::Gltf::from_slice_without_validation(validated_raw).map_err(|e| AssetError::Gltf {
        path: path_str.clone(),
        message: e.to_string(),
    })?;
    prevalidate_gltf_root(&path_str, gltf_file.document.as_json())?;

    let doc = match gltf::Document::from_json(gltf_file.document.as_json().clone()) {
        Ok(valid_doc) => valid_doc,
        Err(err) => {
            // 추가-03: ONLY allow the validation-bypass fallback for the specific UniVRM zero-init
            // sparse morph accessor quirk (`accessors[...].bufferView: Missing data`); all other
            // malformed glTF validation errors MUST fail cleanly!
            let err_msg = err.to_string();
            let is_univrm_zero_accessor_only = err_msg.contains("bufferView: Missing data")
                && err_msg
                    .trim_start_matches("invalid glTF:")
                    .split(';')
                    .filter(|s| !s.trim().is_empty())
                    .all(|part| part.contains("accessors[") && part.contains("bufferView: Missing data"));
            if !is_univrm_zero_accessor_only {
                return Err(AssetError::Gltf {
                    path: path_str.clone(),
                    message: err_msg,
                });
            }
            // M4-10: Verify EVERY missing-bufferView accessor is referenced ONLY by morph targets
            // (NEVER by primary POSITION/NORMAL/INDICES/JOINTS/WEIGHTS or skin IBMs or animation samplers!).
            let mut morph_only_accessors = std::collections::HashSet::new();
            let mut primary_accessors = std::collections::HashSet::new();
            for mesh in gltf_file.document.meshes() {
                for prim in mesh.primitives() {
                    if let Some(ia) = prim.indices() {
                        primary_accessors.insert(ia.index());
                    }
                    for (_, acc) in prim.attributes() {
                        primary_accessors.insert(acc.index());
                    }
                    for mt in prim.morph_targets() {
                        if let Some(a) = mt.positions() {
                            morph_only_accessors.insert(a.index());
                        }
                        if let Some(a) = mt.normals() {
                            morph_only_accessors.insert(a.index());
                        }
                        if let Some(a) = mt.tangents() {
                            morph_only_accessors.insert(a.index());
                        }
                    }
                }
            }
            for skin in gltf_file.document.skins() {
                if let Some(a) = skin.inverse_bind_matrices() {
                    primary_accessors.insert(a.index());
                }
            }
            for anim in gltf_file.document.animations() {
                for s in anim.samplers() {
                    primary_accessors.insert(s.input().index());
                    primary_accessors.insert(s.output().index());
                }
                for ch in anim.channels() {
                    let s = ch.sampler();
                    primary_accessors.insert(s.input().index());
                    primary_accessors.insert(s.output().index());
                }
            }
            for acc in gltf_file.document.accessors() {
                // L7-01: Per glTF 2.0 spec, sparse accessors are valid with omitted base `bufferView` (zero-filled base)
                if acc.view().is_none()
                    && acc.sparse().is_none()
                    && (primary_accessors.contains(&acc.index())
                        || !morph_only_accessors.contains(&acc.index()))
                {
                    return Err(AssetError::Gltf {
                        path: path_str.clone(),
                        message: format!(
                            "accessor[{}] missing bufferView is not a morph-target-only accessor",
                            acc.index()
                        ),
                    });
                }
            }
            gltf_file.document
        }
    };
    let base = path.parent();
    let buffers = gltf::import_buffers(&doc, base, gltf_file.blob).map_err(|e| AssetError::Gltf {
        path: path_str.clone(),
        message: e.to_string(),
    })?;
    // M9-03: Validate strict monotonicity & bounds of every sparse accessor's index buffer!
    validate_sparse_accessor_indices(&path_str, &doc, &buffers)?;
    let images = gltf::import_images(&doc, base, &buffers).map_err(|e| AssetError::Gltf {
        path: path_str.clone(),
        message: e.to_string(),
    })?;

    // 1. Collect scene nodes in parent-before-child order (H9-01: iterative stack traversal, cycle-safe!)
    let mut children_map: HashMap<usize, Vec<usize>> = HashMap::new();
    let mut has_parent = vec![false; doc.nodes().len()];
    for node in doc.nodes() {
        let children: Vec<usize> = node.children().map(|c| c.index()).collect();
        for &c in &children {
            has_parent[c] = true;
        }
        children_map.insert(node.index(), children);
    }

    let mut ordered_nodes = Vec::with_capacity(doc.nodes().len());
    let mut visited = vec![false; doc.nodes().len()];
    let mut stack = Vec::new();
    for i in (0..doc.nodes().len()).rev() {
        if !has_parent[i] {
            stack.push(i);
        }
    }
    while let Some(idx) = stack.pop() {
        if visited[idx] {
            continue;
        }
        visited[idx] = true;
        ordered_nodes.push(idx);
        if let Some(ch) = children_map.get(&idx) {
            for &c in ch.iter().rev() {
                if !visited[c] {
                    stack.push(c);
                }
            }
        }
    }

    let nodes_vec: Vec<gltf::Node> = doc.nodes().collect();
    let mut gltf_to_bone: HashMap<usize, usize> = HashMap::new();
    let mut bones: Vec<BoneNode> = Vec::with_capacity(ordered_nodes.len());
    let mut name_to_index = HashMap::new();

    // Parent index map in gltf space
    let mut gltf_parent: HashMap<usize, usize> = HashMap::new();
    for (p, ch) in &children_map {
        for &c in ch {
            gltf_parent.insert(c, *p);
        }
    }

    for g_idx in ordered_nodes {
        let node = &nodes_vec[g_idx];
        let bone_idx = bones.len();
        gltf_to_bone.insert(g_idx, bone_idx);
        let parent = gltf_parent
            .get(&g_idx)
            .and_then(|p| gltf_to_bone.get(p).copied());
        let (t, r, s) = node.transform().decomposed();
        let local_pos = Vec3::from_array(t);
        let local_rot = Quat::from_xyzw(r[0], r[1], r[2], r[3]).normalize();
        let local_scale = Vec3::from_array(s);
        let local_mat = Mat4::from_scale_rotation_translation(local_scale, local_rot, local_pos);
        let world_mat = match parent {
            Some(p) => bones[p].rest_world_mat * local_mat,
            None => local_mat,
        };
        let (_, world_rot, world_pos) = world_mat.to_scale_rotation_translation();
        let name = node
            .name()
            .map(ToString::to_string)
            .unwrap_or_else(|| format!("Node_{g_idx}"));
        name_to_index.entry(name.clone()).or_insert(bone_idx);
        bones.push(BoneNode {
            name,
            parent,
            rest_local_pos: local_pos,
            rest_local_rot: local_rot,
            rest_local_scale: local_scale,
            rest_world_pos: world_pos,
            rest_world_rot: world_rot.normalize(),
            rest_world_mat: world_mat,
            // Per glTF 2.0 spec section 3.7.3.1: omitted inverseBindMatrices defaults to identity!
            inv_bind_mat: Mat4::IDENTITY,
            is_skinned: false,
        });
    }

    // 2. Decode glTF images to RGBA8
    let decode_img = |img_idx: usize, is_srgb: bool| -> Option<DecodedTexture> {
        let data = images.get(img_idx)?;
        let rgba8 = match data.format {
            gltf::image::Format::R8G8B8A8 => data.pixels.clone(),
            gltf::image::Format::R8G8B8 => {
                let mut out = Vec::with_capacity((data.width * data.height * 4) as usize);
                for px in data.pixels.chunks_exact(3) {
                    out.extend_from_slice(&[px[0], px[1], px[2], 255]);
                }
                out
            }
            gltf::image::Format::R8G8 => {
                // gltf 1.4.1 decodes PNG LumaA8 into Format::R8G8 ([luma, alpha]) -> expand preserving alpha!
                let mut out = Vec::with_capacity((data.width * data.height * 4) as usize);
                for px in data.pixels.chunks_exact(2) {
                    out.extend_from_slice(&[px[0], px[0], px[0], px[1]]);
                }
                out
            }
            gltf::image::Format::R8 => {
                let mut out = Vec::with_capacity((data.width * data.height * 4) as usize);
                for &p in &data.pixels {
                    out.extend_from_slice(&[p, p, p, 255]);
                }
                out
            }
            _ => return None,
        };
        Some(DecodedTexture {
            width: data.width,
            height: data.height,
            rgba8,
            is_srgb,
        })
    };

    // 3. Build materials (including VRMC_materials_mtoon shadeColorFactor if present)
    let raw_json: serde_json::Value = serde_json::to_value(doc.as_json()).unwrap_or_default();
    let mut materials = Vec::new();
    for (mi, mat) in doc.materials().enumerate() {
        let name = mat
            .name()
            .map(ToString::to_string)
            .unwrap_or_else(|| format!("Mat_{mi}"));
        let pbr = mat.pbr_metallic_roughness();
        let role = SurfaceRole::classify_from_name(&name);
        let alpha_blend = matches!(mat.alpha_mode(), gltf::material::AlphaMode::Blend);
        let cutoff = match mat.alpha_mode() {
            gltf::material::AlphaMode::Mask => mat.alpha_cutoff().unwrap_or(0.5),
            _ => -1.0,
        };
        let mut shade_color = [0.65f32, 0.58, 0.68];
        if let Some(arr) = raw_json
            .pointer(&format!(
                "/materials/{mi}/extensions/VRMC_materials_mtoon/shadeColorFactor"
            ))
            .and_then(|v| v.as_array())
            && arr.len() >= 3
        {
            shade_color = [
                arr[0].as_f64().unwrap_or(0.65) as f32,
                arr[1].as_f64().unwrap_or(0.58) as f32,
                arr[2].as_f64().unwrap_or(0.68) as f32,
            ];
        }
        let orm_tex = pbr
            .metallic_roughness_texture()
            .and_then(|t| decode_img(t.texture().source().index(), false));
        let has_gltf_orm = orm_tex.is_some();
        let albedo_tex = pbr
            .base_color_texture()
            .and_then(|t| decode_img(t.texture().source().index(), true));
        // Guard against packed hair shading/anisotropy alpha channels (e.g. Endfield/Silver Palace
        // hair `_D` textures with min alpha 19–43 and ZERO truly transparent pixels): if a MASK
        // material's albedo texture has no pixels with alpha < 16, treat it as opaque so bangs
        // never get jagged cutout holes punched through them!
        let cutoff = if cutoff > 0.0
            && albedo_tex
                .as_ref()
                .is_some_and(|t| !t.rgba8.chunks_exact(4).any(|px| px[3] < 16))
        {
            -1.0
        } else {
            cutoff
        };
        materials.push(MaterialSlot {
            name: name.clone(),
            surface_role: role,
            base_color: pbr.base_color_factor(),
            shade_color,
            metallic: pbr.metallic_factor(),
            roughness: pbr.roughness_factor().clamp(0.14, 0.96),
            alpha_cutoff: cutoff,
            alpha_blend,
            // M4-11: Respect authored glTF `doubleSided` directly (do NOT force double-sided on Hair!)
            double_sided: mat.double_sided(),
            flip_normal_green: false,
            // M5-05: glTF/VRM1 materials follow standard glTF alpha & culling rules (FBX luma-catchlight is FBX-only!)
            is_cornea_catchlight: false,
            is_transparent_occluder: false,
            has_urp_mask: false,
            has_gltf_orm,
            albedo_tex,
            normal_tex: mat
                .normal_texture()
                .and_then(|t| decode_img(t.texture().source().index(), false)),
            mask_tex: orm_tex,
        });
    }
    if materials.is_empty() {
        materials.push(gltf_default_material());
    }
    // M4-12: Dedicated default material index allocated lazily if any primitive omits a material
    let mut default_mat_idx: Option<usize> = None;

    // 4. Extract meshes & skinning
    let mut submeshes = Vec::new();
    let mut mesh_node_to_submeshes: HashMap<usize, Vec<usize>> = HashMap::new();
    let mut bounds_min = Vec3::splat(f32::INFINITY);
    let mut bounds_max = Vec3::splat(f32::NEG_INFINITY);

    for node in doc.nodes() {
        let Some(mesh) = node.mesh() else {
            continue;
        };
        let node_world = gltf_to_bone
            .get(&node.index())
            .map(|&bi| bones[bi].rest_world_mat)
            .unwrap_or(Mat4::IDENTITY);

        let mut joint_remap: Vec<u16> = Vec::new();
        let mut skin_inv_binds: HashMap<u16, Mat4> = HashMap::new();
        if let Some(skin) = node.skin() {
            let reader = skin.reader(|b| Some(&buffers[b.index()]));
            let joint_count = skin.joints().len();
            let ibms: Vec<Mat4> = if let Some(ibm_acc) = skin.inverse_bind_matrices() {
                validate_accessor(
                    &path_str,
                    "skin.inverseBindMatrices",
                    &ibm_acc,
                    &[Dimensions::Mat4],
                    &[DataType::F32],
                    false,
                )?;
                let it = reader.read_inverse_bind_matrices().ok_or_else(|| AssetError::Gltf {
                    path: path_str.clone(),
                    message: "skin declares inverseBindMatrices but accessor is unreadable".into(),
                })?;
                let parsed: Vec<Mat4> = it.map(|m| Mat4::from_cols_array_2d(&m)).collect();
                // M8-01: Per glTF 2.0 Section 5.28.1, inverseBindMatrices.count MUST be >= joints.len()!
                if parsed.len() < joint_count {
                    return Err(AssetError::Gltf {
                        path: path_str.clone(),
                        message: format!(
                            "skin inverseBindMatrices count {} < joints count {joint_count}",
                            parsed.len()
                        ),
                    });
                }
                parsed
            } else {
                Vec::new()
            };
            for (ji, jnode) in skin.joints().enumerate() {
                if let Some(&bi) = gltf_to_bone.get(&jnode.index()) {
                    // L7-02: Validate skeleton bone index fits in u16 before casting!
                    let bi_u16 = u16::try_from(bi).map_err(|_| AssetError::Gltf {
                        path: path_str.clone(),
                        message: format!("skeleton bone index {bi} exceeds u16::MAX"),
                    })?;
                    let ibm = ibms.get(ji).copied().unwrap_or(Mat4::IDENTITY);
                    // M-10: Do NOT overwrite shared bone inv_bind_mat once initialized; each submesh keeps its own exact `skin_inv_binds`!
                    if !bones[bi].is_skinned {
                        bones[bi].is_skinned = true;
                        bones[bi].inv_bind_mat = ibm;
                    }
                    skin_inv_binds.insert(bi_u16, ibm);
                    joint_remap.push(bi_u16);
                } else {
                    joint_remap.push(0);
                }
            }
        }

        let target_names: Vec<String> = mesh
            .extras()
            .as_ref()
            .and_then(|raw| serde_json::from_str::<serde_json::Value>(raw.get()).ok())
            .and_then(|v| {
                v.get("targetNames")
                    .and_then(|a| a.as_array())
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|s| s.as_str().map(ToString::to_string))
                            .collect()
                    })
            })
            .unwrap_or_default();

        for (pi, prim) in mesh.primitives().enumerate() {
            // H7-01 + L8-01: Validate ALL primitive & morph accessor types + integer normalization BEFORE `prim.reader()`!
            let Some(pos_acc) = prim.get(&gltf::Semantic::Positions) else {
                continue;
            };
            validate_accessor(&path_str, "POSITION", &pos_acc, &[Dimensions::Vec3], &[DataType::F32], false)?;
            if let Some(nrm_acc) = prim.get(&gltf::Semantic::Normals) {
                validate_accessor(&path_str, "NORMAL", &nrm_acc, &[Dimensions::Vec3], &[DataType::F32], false)?;
            }
            if let Some(uv_acc) = prim.get(&gltf::Semantic::TexCoords(0)) {
                validate_accessor(
                    &path_str,
                    "TEXCOORD_0",
                    &uv_acc,
                    &[Dimensions::Vec2],
                    &[DataType::F32, DataType::U8, DataType::U16],
                    true,
                )?;
            }
            if let Some(col_acc) = prim.get(&gltf::Semantic::Colors(0)) {
                validate_accessor(
                    &path_str,
                    "COLOR_0",
                    &col_acc,
                    &[Dimensions::Vec3, Dimensions::Vec4],
                    &[DataType::F32, DataType::U8, DataType::U16],
                    true,
                )?;
            }
            if let Some(tan_acc) = prim.get(&gltf::Semantic::Tangents) {
                validate_accessor(&path_str, "TANGENT", &tan_acc, &[Dimensions::Vec4], &[DataType::F32], false)?;
            }
            if let Some(idx_acc) = prim.indices() {
                validate_accessor(
                    &path_str,
                    "INDICES",
                    &idx_acc,
                    &[Dimensions::Scalar],
                    &[DataType::U8, DataType::U16, DataType::U32],
                    false,
                )?;
            }
            if let Some(w_acc) = prim.get(&gltf::Semantic::Weights(0)) {
                validate_accessor(
                    &path_str,
                    "WEIGHTS_0",
                    &w_acc,
                    &[Dimensions::Vec4],
                    &[DataType::F32, DataType::U8, DataType::U16],
                    true,
                )?;
            }
            if let Some(j_acc) = prim.get(&gltf::Semantic::Joints(0)) {
                validate_accessor(
                    &path_str,
                    "JOINTS_0",
                    &j_acc,
                    &[Dimensions::Vec4],
                    &[DataType::U8, DataType::U16],
                    false,
                )?;
            }
            for mt in prim.morph_targets() {
                if let Some(a) = mt.positions() {
                    validate_accessor(&path_str, "MORPH_POSITION", &a, &[Dimensions::Vec3], &[DataType::F32], false)?;
                }
                if let Some(a) = mt.normals() {
                    validate_accessor(&path_str, "MORPH_NORMAL", &a, &[Dimensions::Vec3], &[DataType::F32], false)?;
                }
                if let Some(a) = mt.tangents() {
                    validate_accessor(&path_str, "MORPH_TANGENT", &a, &[Dimensions::Vec3], &[DataType::F32], false)?;
                }
            }

            let reader = prim.reader(|b| Some(&buffers[b.index()]));
            let pos_iter = reader.read_positions().ok_or_else(|| AssetError::Gltf {
                path: path_str.clone(),
                message: format!(
                    "mesh '{}' primitive {pi} has unreadable POSITION accessor",
                    mesh.name().unwrap_or("Mesh")
                ),
            })?;
            let is_skinned = !joint_remap.is_empty();
            let positions: Vec<Vec3> = pos_iter
                .map(|p| {
                    let v = Vec3::from_array(p);
                    let wp = if is_skinned {
                        v
                    } else {
                        node_world.transform_point3(v)
                    };
                    bounds_min = bounds_min.min(wp);
                    bounds_max = bounds_max.max(wp);
                    wp
                })
                .collect();
            let vcount = positions.len();
            if vcount == 0 {
                continue;
            }
            // M-14 + M5-04 + M7-05: Scale-normalize `lin3` before determinant/inverse so small
            // non-uniform scales (e.g. 0.001, 0.001, 0.002) NEVER underflow `det` and preserve exact normal ratios!
            let lin3 = glam::Mat3::from_mat4(node_world);
            let max_col_scale = lin3
                .x_axis
                .length()
                .max(lin3.y_axis.length())
                .max(lin3.z_axis.length());
            let (unit_det, normal_mat3) = if max_col_scale > 1e-20 {
                let unit_lin3 = lin3 / max_col_scale;
                let ud = unit_lin3.determinant();
                if ud.abs() > 1e-12 {
                    (ud, unit_lin3.inverse().transpose())
                } else {
                    (ud, unit_lin3)
                }
            } else {
                (0.0, glam::Mat3::IDENTITY)
            };
            let det = unit_det;
            let hand_flip = if det < 0.0 { -1.0f32 } else { 1.0f32 };
            let mut static_normal_scales: Vec<f32> = Vec::new();
            let normals: Vec<Vec3> = if prim.get(&gltf::Semantic::Normals).is_some() {
                let n_iter = reader.read_normals().ok_or_else(|| AssetError::Gltf {
                    path: path_str.clone(),
                    message: format!("primitive {pi} declares NORMAL attribute but accessor is unreadable"),
                })?;
                let mut out_n = Vec::with_capacity(vcount);
                if !is_skinned {
                    static_normal_scales.reserve(vcount);
                }
                for n in n_iter {
                    let nv = Vec3::from_array(n);
                    let transformed = if is_skinned { nv } else { normal_mat3 * nv };
                    let len = transformed.length();
                    if !is_skinned {
                        static_normal_scales.push(len.max(1e-6));
                    }
                    out_n.push(if len > 1e-6 { transformed / len } else { Vec3::Y });
                }
                out_n
            } else {
                if !is_skinned {
                    static_normal_scales = vec![1.0; vcount];
                }
                vec![Vec3::Y; vcount]
            };
            let uvs: Vec<Vec2> = if prim.get(&gltf::Semantic::TexCoords(0)).is_some() {
                let tc = reader.read_tex_coords(0).ok_or_else(|| AssetError::Gltf {
                    path: path_str.clone(),
                    message: format!("primitive {pi} declares TEXCOORD_0 attribute but accessor is unreadable"),
                })?;
                tc.into_f32().map(Vec2::from_array).collect()
            } else {
                vec![Vec2::ZERO; vcount]
            };
            // H4-01 + M7-01: Validate raw_indices bounds BEFORE TriangleStrip/TriangleFan expansion
            // so out-of-range indices in degenerate strip triangles are strictly rejected!
            let raw_indices: Vec<u32> = if prim.indices().is_some() {
                let ind = reader.read_indices().ok_or_else(|| AssetError::Gltf {
                    path: path_str.clone(),
                    message: format!("primitive {pi} declares indices accessor but it is unreadable"),
                })?;
                ind.into_u32().collect()
            } else {
                (0..vcount as u32).collect()
            };
            if let Some(&bad_raw) = raw_indices.iter().find(|&&idx| (idx as usize) >= vcount) {
                return Err(AssetError::Gltf {
                    path: path_str.clone(),
                    message: format!(
                        "primitive {pi} raw index {bad_raw} out of bounds for {vcount} vertices"
                    ),
                });
            }
            let mut indices: Vec<u32> = match prim.mode() {
                gltf::mesh::Mode::Triangles => raw_indices,
                gltf::mesh::Mode::TriangleStrip => {
                    let mut tris = Vec::with_capacity(raw_indices.len().saturating_sub(2) * 3);
                    for i in 0..raw_indices.len().saturating_sub(2) {
                        let (a, b, c) = (raw_indices[i], raw_indices[i + 1], raw_indices[i + 2]);
                        if a == b || b == c || a == c {
                            continue;
                        }
                        if i % 2 == 0 {
                            tris.extend_from_slice(&[a, b, c]);
                        } else {
                            tris.extend_from_slice(&[b, a, c]);
                        }
                    }
                    tris
                }
                gltf::mesh::Mode::TriangleFan => {
                    let mut tris = Vec::with_capacity(raw_indices.len().saturating_sub(2) * 3);
                    for i in 1..raw_indices.len().saturating_sub(1) {
                        tris.extend_from_slice(&[raw_indices[0], raw_indices[i], raw_indices[i + 1]]);
                    }
                    tris
                }
                _ => {
                    // Explicitly skip non-triangle primitives (Points / Lines) instead of misinterpreting as triangles
                    continue;
                }
            };
            // H4-01: Reject empty or incomplete (<3 or non-multiple-of-3) triangle index arrays!
            if indices.is_empty() || indices.len() % 3 != 0 {
                return Err(AssetError::Gltf {
                    path: path_str.clone(),
                    message: format!(
                        "primitive {pi} triangle index count {} is invalid (must be non-empty multiple of 3)",
                        indices.len()
                    ),
                });
            }
            if let Some(&bad_i) = indices.iter().find(|&&idx| (idx as usize) >= vcount) {
                return Err(AssetError::Gltf {
                    path: path_str.clone(),
                    message: format!(
                        "primitive {pi} index {bad_i} out of bounds for {vcount} vertices"
                    ),
                });
            }
            if normals.len() != vcount || uvs.len() != vcount {
                return Err(AssetError::Gltf {
                    path: path_str.clone(),
                    message: format!(
                        "primitive {pi} attribute length mismatch (pos={vcount}, nrm={}, uv={})",
                        normals.len(),
                        uvs.len()
                    ),
                });
            }
            // M-14: Per glTF 2.0 Section 3.7.4 Instantiation, negative-determinant static transforms
            // flip triangle winding order so single-sided backface-culled meshes stay front-facing!
            if !is_skinned && det < 0.0 {
                for tri in indices.chunks_exact_mut(3) {
                    tri.swap(1, 2);
                }
            }
            let mut tangents: Vec<Vec4> = if prim.get(&gltf::Semantic::Tangents).is_some() {
                let t_iter = reader.read_tangents().ok_or_else(|| AssetError::Gltf {
                    path: path_str.clone(),
                    message: format!("primitive {pi} declares TANGENT attribute but accessor is unreadable"),
                })?;
                t_iter
                    .map(|t| {
                        let tv = Vec4::from_array(t);
                        if is_skinned {
                            tv
                        } else {
                            let tw = (lin3 * tv.truncate()).normalize_or_zero();
                            if tw.length_squared() > 1e-6 {
                                Vec4::new(tw.x, tw.y, tw.z, tv.w * hand_flip)
                            } else {
                                fallback_tangent(Vec3::Y)
                            }
                        }
                    })
                    .collect()
            } else {
                normals.iter().map(|&n| fallback_tangent(n)).collect()
            };
            if tangents.len() != vcount {
                return Err(AssetError::Gltf {
                    path: path_str.clone(),
                    message: format!(
                        "primitive {pi} tangent length {} != vertex count {vcount}",
                        tangents.len()
                    ),
                });
            }
            if prim.get(&gltf::Semantic::Tangents).is_none() {
                compute_uv_tangents(&positions, &normals, &uvs, &indices, &mut tangents);
            }

            let skin_weights: Vec<[f32; 4]> = if prim.get(&gltf::Semantic::Weights(0)).is_some() {
                let w_iter = reader.read_weights(0).ok_or_else(|| AssetError::Gltf {
                    path: path_str.clone(),
                    message: format!("primitive {pi} declares WEIGHTS_0 attribute but accessor is unreadable"),
                })?;
                w_iter.into_f32().collect()
            } else if is_skinned {
                return Err(AssetError::Gltf {
                    path: path_str.clone(),
                    message: format!("skinned primitive {pi} is missing required WEIGHTS_0 attribute"),
                });
            } else {
                vec![[1.0, 0.0, 0.0, 0.0]; vcount]
            };
            // H4-01: Strictly reject unreadable JOINTS_0 or out-of-range raw joint indices BEFORE remapping!
            let skin_joints: Vec<[u16; 4]> = if prim.get(&gltf::Semantic::Joints(0)).is_some() {
                let j_iter = reader.read_joints(0).ok_or_else(|| AssetError::Gltf {
                    path: path_str.clone(),
                    message: format!("primitive {pi} declares JOINTS_0 attribute but accessor is unreadable"),
                })?;
                let raw_j: Vec<[u16; 4]> = j_iter.into_u16().collect();
                if raw_j.len() != vcount {
                    return Err(AssetError::Gltf {
                        path: path_str.clone(),
                        message: format!(
                            "primitive {pi} JOINTS_0 length {} != vertex count {vcount}",
                            raw_j.len()
                        ),
                    });
                }
                let mut out = Vec::with_capacity(vcount);
                for (vi, j) in raw_j.into_iter().enumerate() {
                    let w = skin_weights.get(vi).copied().unwrap_or([0.0; 4]);
                    let mut remapped = [0u16; 4];
                    for k in 0..4 {
                        if is_skinned {
                            if let Some(&bi) = joint_remap.get(j[k] as usize) {
                                remapped[k] = bi;
                            } else if w[k] > 1e-6 || j[k] != 0 {
                                return Err(AssetError::Gltf {
                                    path: path_str.clone(),
                                    message: format!(
                                        "primitive {pi} vertex {vi} joint index {} out of skin range {}",
                                        j[k],
                                        joint_remap.len()
                                    ),
                                });
                            }
                        }
                    }
                    out.push(remapped);
                }
                out
            } else if is_skinned {
                return Err(AssetError::Gltf {
                    path: path_str.clone(),
                    message: format!("skinned primitive {pi} is missing required JOINTS_0 attribute"),
                });
            } else {
                vec![[0; 4]; vcount]
            };
            if skin_joints.len() != vcount || skin_weights.len() != vcount {
                return Err(AssetError::Gltf {
                    path: path_str.clone(),
                    message: format!(
                        "primitive {pi} skinning attribute length mismatch (pos={vcount}, joints={}, weights={})",
                        skin_joints.len(),
                        skin_weights.len()
                    ),
                });
            }
            if is_skinned
                && skin_joints
                    .iter()
                    .any(|js| js.iter().any(|&bi| (bi as usize) >= bones.len()))
            {
                return Err(AssetError::Gltf {
                    path: path_str.clone(),
                    message: format!("primitive {pi} references out-of-bounds skeleton joint index"),
                });
            }

            // M8-04 + L9-03: Read `COLOR_0` RGBA vertex colors, rejecting non-finite floats and clamping to [0, 1] per glTF 2.0!
            let base_colors: Vec<[f32; 4]> = if prim.get(&gltf::Semantic::Colors(0)).is_some() {
                let c_it = reader.read_colors(0).ok_or_else(|| AssetError::Gltf {
                    path: path_str.clone(),
                    message: format!(
                        "primitive {pi} declares COLOR_0 attribute but accessor is unreadable"
                    ),
                })?;
                let mut cols: Vec<[f32; 4]> = Vec::with_capacity(vcount);
                for c in c_it.into_rgba_f32() {
                    if !c.iter().all(|x| x.is_finite()) {
                        return Err(AssetError::Gltf {
                            path: path_str.clone(),
                            message: format!("primitive {pi} COLOR_0 contains non-finite component"),
                        });
                    }
                    cols.push([
                        c[0].clamp(0.0, 1.0),
                        c[1].clamp(0.0, 1.0),
                        c[2].clamp(0.0, 1.0),
                        c[3].clamp(0.0, 1.0),
                    ]);
                }
                if cols.len() != vcount {
                    return Err(AssetError::Gltf {
                        path: path_str.clone(),
                        message: format!(
                            "primitive {pi} COLOR_0 length {} != vertex count {vcount}",
                            cols.len()
                        ),
                    });
                }
                cols
            } else {
                vec![[1.0, 1.0, 1.0, 1.0]; vcount]
            };

            // M4-09 + M5-04 + M8-02 + M9-04: Preserve exact 1:1 glTF morph indexing, strictly validate
            // POSITION, NORMAL, AND TANGENT morph target readability and vertex-count match!
            let mut morph_targets = Vec::new();
            for (ti, (mt_desc, (dp_it, dn_it, dt_it))) in prim
                .morph_targets()
                .zip(reader.read_morph_targets())
                .enumerate()
            {
                let dp_vec: Vec<Vec3> = if let Some(p_acc) = mt_desc.positions() {
                    if p_acc.count() != vcount {
                        return Err(AssetError::Gltf {
                            path: path_str.clone(),
                            message: format!(
                                "primitive {pi} morph[{ti}] POSITION count {} != vertex count {vcount}",
                                p_acc.count()
                            ),
                        });
                    }
                    if p_acc.view().is_some() || p_acc.sparse().is_some() {
                        let it = dp_it.ok_or_else(|| AssetError::Gltf {
                            path: path_str.clone(),
                            message: format!(
                                "primitive {pi} morph[{ti}] POSITION accessor is unreadable"
                            ),
                        })?;
                        let v: Vec<Vec3> = it.map(Vec3::from_array).collect();
                        if v.len() != vcount {
                            return Err(AssetError::Gltf {
                                path: path_str.clone(),
                                message: format!(
                                    "primitive {pi} morph[{ti}] POSITION read {} != {vcount}",
                                    v.len()
                                ),
                            });
                        }
                        v
                    } else {
                        Vec::new()
                    }
                } else {
                    Vec::new()
                };
                let dn_vec: Vec<Vec3> = if let Some(n_acc) = mt_desc.normals() {
                    if n_acc.count() != vcount {
                        return Err(AssetError::Gltf {
                            path: path_str.clone(),
                            message: format!(
                                "primitive {pi} morph[{ti}] NORMAL count {} != vertex count {vcount}",
                                n_acc.count()
                            ),
                        });
                    }
                    if n_acc.view().is_some() || n_acc.sparse().is_some() {
                        let it = dn_it.ok_or_else(|| AssetError::Gltf {
                            path: path_str.clone(),
                            message: format!(
                                "primitive {pi} morph[{ti}] NORMAL accessor is unreadable"
                            ),
                        })?;
                        let v: Vec<Vec3> = it.map(Vec3::from_array).collect();
                        if v.len() != vcount {
                            return Err(AssetError::Gltf {
                                path: path_str.clone(),
                                message: format!(
                                    "primitive {pi} morph[{ti}] NORMAL read {} != {vcount}",
                                    v.len()
                                ),
                            });
                        }
                        v
                    } else {
                        Vec::new()
                    }
                } else {
                    Vec::new()
                };
                // M9-04: Also validate declared morph TANGENT accessor count and readability!
                if let Some(t_acc) = mt_desc.tangents() {
                    if t_acc.count() != vcount {
                        return Err(AssetError::Gltf {
                            path: path_str.clone(),
                            message: format!(
                                "primitive {pi} morph[{ti}] TANGENT count {} != vertex count {vcount}",
                                t_acc.count()
                            ),
                        });
                    }
                    if t_acc.view().is_some() || t_acc.sparse().is_some() {
                        let it = dt_it.ok_or_else(|| AssetError::Gltf {
                            path: path_str.clone(),
                            message: format!(
                                "primitive {pi} morph[{ti}] TANGENT accessor is unreadable"
                            ),
                        })?;
                        let cnt = it.count();
                        if cnt != vcount {
                            return Err(AssetError::Gltf {
                                path: path_str.clone(),
                                message: format!(
                                    "primitive {pi} morph[{ti}] TANGENT read {cnt} != {vcount}"
                                ),
                            });
                        }
                    }
                }
                let max_vi = dp_vec.len().max(dn_vec.len()).min(vcount);
                let mut deltas = Vec::new();
                for vi in 0..max_vi {
                    let dp_raw = dp_vec.get(vi).copied().unwrap_or(Vec3::ZERO);
                    let dn_raw = dn_vec.get(vi).copied().unwrap_or(Vec3::ZERO);
                    let dp = if is_skinned { dp_raw } else { lin3 * dp_raw };
                    // M5-04: Divide transformed static normal delta by the exact same per-vertex normal scale
                    // applied when normalizing `base_normals[vi]` so relative morph normal strength is invariant to scale!
                    let dn = if is_skinned {
                        dn_raw
                    } else {
                        let n_scale = static_normal_scales.get(vi).copied().unwrap_or(1.0);
                        (normal_mat3 * dn_raw) / n_scale
                    };
                    if dp.length_squared() > 1e-12 || dn.length_squared() > 1e-12 {
                        deltas.push(SparseMorphDelta {
                            vertex_index: vi as u32,
                            delta_pos: dp,
                            delta_normal: dn,
                        });
                    }
                }
                let tname = target_names
                    .get(ti)
                    .cloned()
                    .unwrap_or_else(|| format!("Morph_{ti}"));
                morph_targets.push(MorphTarget {
                    name: tname,
                    deltas,
                });
            }

            // M4-12 + M9-05: Unassigned primitives use Khronos glTF 2.0 default material (`[1, 1, 1, 1]`)!
            let mat_idx = match prim.material().index() {
                Some(idx) => idx,
                None => *default_mat_idx.get_or_insert_with(|| {
                    let idx = materials.len();
                    materials.push(gltf_default_material());
                    idx
                }),
            };
            let sm_idx = submeshes.len();
            mesh_node_to_submeshes
                .entry(node.index())
                .or_default()
                .push(sm_idx);
            let mname = mesh.name().unwrap_or("Mesh");
            submeshes.push(SubMesh {
                name: format!("{mname}_p{pi}"),
                material_index: mat_idx,
                is_body_mesh: !mname.to_ascii_lowercase().contains("hair"),
                base_positions: positions,
                base_normals: normals,
                base_tangents: tangents,
                uvs,
                base_colors,
                skin_joints,
                skin_weights,
                skin_inv_binds: skin_inv_binds.clone(),
                indices,
                morph_targets,
                is_skinned,
                static_world_mat: node_world,
            });
        }
    }

    // 5. Parse VRM 1.0 extensions (`VRMC_vrm` + `VRMC_springBone`) if present
    let vrm_meta = parse_vrm1_extensions(&raw_json, &gltf_to_bone, &mesh_node_to_submeshes);

    if !bounds_min.is_finite() {
        bounds_min = Vec3::new(-0.5, 0.0, -0.5);
        bounds_max = Vec3::new(0.5, 1.7, 0.5);
    }

    let actor_name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("GltfActor")
        .to_string();

    let mut actor = ForgeActor {
        name: actor_name,
        source_path: path.to_path_buf(),
        skeleton: Skeleton {
            bones,
            name_to_index,
        },
        submeshes,
        materials,
        capabilities: ActorCapabilities::default(),
        vrm_meta,
        bounds_min,
        bounds_max,
    };
    actor.detect_capabilities();
    Ok(actor)
}

fn parse_vrm1_extensions(
    root: &serde_json::Value,
    gltf_to_bone: &HashMap<usize, usize>,
    node_to_submeshes: &HashMap<usize, Vec<usize>>,
) -> Option<VrmMeta> {
    let vrm = root.pointer("/extensions/VRMC_vrm")?;
    let mut meta = VrmMeta::default();

    if let Some(hb) = vrm
        .pointer("/humanoid/humanBones")
        .and_then(|v| v.as_object())
    {
        for (hname, val) in hb {
            if let Some(ni) = val.get("node").and_then(|n| n.as_u64())
                && let Some(&bi) = gltf_to_bone.get(&(ni as usize))
            {
                meta.humanoid_bones.insert(hname.clone(), bi);
            }
        }
    }

    let parse_expr_map = |obj: &serde_json::Map<String, serde_json::Value>,
                          out: &mut Vec<VrmExpressionBinding>| {
        for (ename, eval) in obj {
            let mut bindings = Vec::new();
            if let Some(arr) = eval.get("morphTargetBinds").and_then(|b| b.as_array()) {
                for b in arr {
                    let node_i = b.get("node").and_then(|x| x.as_u64()).unwrap_or(u64::MAX) as usize;
                    let morph_i = b.get("index").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
                    let weight = b.get("weight").and_then(|x| x.as_f64()).unwrap_or(1.0) as f32;
                    if let Some(sms) = node_to_submeshes.get(&node_i) {
                        for &sm in sms {
                            bindings.push((sm, morph_i, weight));
                        }
                    }
                }
            }
            if !bindings.is_empty() {
                out.push(VrmExpressionBinding {
                    name: ename.clone(),
                    submesh_morphs: bindings,
                });
            }
        }
    };

    if let Some(preset) = vrm
        .pointer("/expressions/preset")
        .and_then(|v| v.as_object())
    {
        parse_expr_map(preset, &mut meta.expressions);
    }
    if let Some(custom) = vrm
        .pointer("/expressions/custom")
        .and_then(|v| v.as_object())
    {
        parse_expr_map(custom, &mut meta.expressions);
    }

    if let Some(sb) = root.pointer("/extensions/VRMC_springBone") {
        if let Some(cols) = sb.get("colliders").and_then(|c| c.as_array()) {
            for c in cols {
                let Some(ni) = c.get("node").and_then(|n| n.as_u64()) else {
                    continue;
                };
                let Some(&bi) = gltf_to_bone.get(&(ni as usize)) else {
                    continue;
                };
                if let Some(sp) = c.pointer("/shape/sphere") {
                    meta.colliders.push(VrmCollider {
                        bone_index: bi,
                        shape: VrmColliderShape::Sphere {
                            offset: json_vec3(sp.get("offset"), Vec3::ZERO),
                            radius: sp.get("radius").and_then(|v| v.as_f64()).unwrap_or(0.05) as f32,
                        },
                    });
                } else if let Some(cap) = c.pointer("/shape/capsule") {
                    meta.colliders.push(VrmCollider {
                        bone_index: bi,
                        shape: VrmColliderShape::Capsule {
                            offset: json_vec3(cap.get("offset"), Vec3::ZERO),
                            tail: json_vec3(cap.get("tail"), Vec3::Y * 0.1),
                            radius: cap.get("radius").and_then(|v| v.as_f64()).unwrap_or(0.05) as f32,
                        },
                    });
                }
            }
        }

        let mut col_groups: Vec<Vec<usize>> = Vec::new();
        if let Some(cgs) = sb.get("colliderGroups").and_then(|v| v.as_array()) {
            for cg in cgs {
                let indices = cg
                    .get("colliders")
                    .and_then(|a| a.as_array())
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|v| v.as_u64().map(|x| x as usize))
                            .collect()
                    })
                    .unwrap_or_default();
                col_groups.push(indices);
            }
        }

        if let Some(springs) = sb.get("springs").and_then(|v| v.as_array()) {
            for (si, sp) in springs.iter().enumerate() {
                let mut joints = Vec::new();
                if let Some(js) = sp.get("joints").and_then(|v| v.as_array()) {
                    for j in js {
                        if let Some(ni) = j.get("node").and_then(|v| v.as_u64())
                            && let Some(&bi) = gltf_to_bone.get(&(ni as usize))
                        {
                            joints.push(VrmSpringJoint {
                                bone_index: bi,
                                hit_radius: j.get("hitRadius").and_then(|v| v.as_f64()).unwrap_or(0.02) as f32,
                                stiffness: j.get("stiffness").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32,
                                gravity_power: j.get("gravityPower").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32,
                                gravity_dir: json_vec3(j.get("gravityDir"), Vec3::NEG_Y),
                                drag_force: j.get("dragForce").and_then(|v| v.as_f64()).unwrap_or(0.4) as f32,
                            });
                        }
                    }
                }
                let mut collider_indices = Vec::new();
                if let Some(cgs) = sp.get("colliderGroups").and_then(|v| v.as_array()) {
                    for g in cgs {
                        if let Some(gi) = g.as_u64()
                            && let Some(list) = col_groups.get(gi as usize)
                        {
                            collider_indices.extend_from_slice(list);
                        }
                    }
                }
                if joints.len() >= 2 {
                    meta.spring_groups.push(VrmSpringGroup {
                        name: sp
                            .get("name")
                            .and_then(|s| s.as_str())
                            .map(ToString::to_string)
                            .unwrap_or_else(|| format!("Spring_{si}")),
                        joints,
                        collider_indices,
                    });
                }
            }
        }
    }

    Some(meta)
}

fn json_vec3(v: Option<&serde_json::Value>, default: Vec3) -> Vec3 {
    let Some(arr) = v.and_then(|x| x.as_array()) else {
        return default;
    };
    if arr.len() < 3 {
        return default;
    }
    Vec3::new(
        arr[0].as_f64().unwrap_or(default.x as f64) as f32,
        arr[1].as_f64().unwrap_or(default.y as f64) as f32,
        arr[2].as_f64().unwrap_or(default.z as f64) as f32,
    )
}
