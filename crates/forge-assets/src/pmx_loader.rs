//! Pure-Rust `#![forbid(unsafe_code)]` MikuMikuDance PMX 2.0 / 2.1 binary loader.
//!
//! Converts Left-Handed MMD coordinates (`0.08 m/unit`, facing `-Z`) into Physics Forge Studio's
//! Right-Handed Y-up meter coordinate space (facing `+Z`, flipped triangle winding `(i0, i2, i1)`),
//! extracts per-material submeshes, BDEF1/BDEF2/BDEF4/SDEF/QDEF skinning weights, topologically
//! sorted skeletons with Japanese/English bone aliases, relative textures with path-traversal
//! protection, and Vertex/Group morphs mapped into studio VTuber expressions.

use crate::fbx_loader::{
    AssetError, compute_uv_tangents, fallback_tangent, load_decoded_texture,
};
use crate::model::*;
use glam::{Mat4, Quat, Vec2, Vec3, Vec4};
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::path::{Component, Path, PathBuf};

/// Standard MMD scale: 1 MMD unit = 0.08 meters (12.5 units = 1.0 m).
const MMD_UNIT_TO_METERS: f32 = 0.08;

/// Strict parser bounds so corrupted or adversarial PMX files cannot trigger OOM allocations.
const MAX_PMX_FILE_BYTES: usize = 512 * 1024 * 1024;
const MAX_PMX_STRING_BYTES: usize = 4 * 1024 * 1024;
const MAX_PMX_VERTICES: usize = 2_000_000;
const MAX_PMX_INDICES: usize = 12_000_000;
const MAX_PMX_TEXTURES: usize = 4_096;
const MAX_PMX_MATERIALS: usize = 4_096;
const MAX_PMX_BONES: usize = 16_384;
const MAX_PMX_MORPHS: usize = 4_096;
const MAX_PMX_MORPH_OFFSETS: usize = 2_000_000;
const MAX_GROUP_MORPH_DEPTH: usize = 8;

#[derive(Debug, Clone, Copy)]
struct PmxGlobals {
    utf8_text: bool,
    additional_uv: usize,
    vertex_index_size: u8,
    texture_index_size: u8,
    material_index_size: u8,
    bone_index_size: u8,
    morph_index_size: u8,
    rigidbody_index_size: u8,
}

struct PmxReader<'a> {
    data: &'a [u8],
    pos: usize,
    path: &'a str,
}

impl<'a> PmxReader<'a> {
    fn new(data: &'a [u8], path: &'a str) -> Self {
        Self { data, pos: 0, path }
    }

    fn err(&self, msg: impl Into<String>) -> AssetError {
        AssetError::Pmx {
            path: self.path.to_string(),
            message: format!("{} (at byte offset {})", msg.into(), self.pos),
        }
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], AssetError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| self.err("byte offset overflow"))?;
        if end > self.data.len() {
            return Err(self.err(format!(
                "unexpected EOF: needed {n} bytes, only {} remaining",
                self.data.len().saturating_sub(self.pos)
            )));
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn skip(&mut self, n: usize) -> Result<(), AssetError> {
        let _ = self.read_bytes(n)?;
        Ok(())
    }

    fn read_u8(&mut self) -> Result<u8, AssetError> {
        Ok(self.read_bytes(1)?[0])
    }

    fn read_i8(&mut self) -> Result<i8, AssetError> {
        Ok(self.read_bytes(1)?[0] as i8)
    }

    fn read_u16(&mut self) -> Result<u16, AssetError> {
        let b = self.read_bytes(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn read_i16(&mut self) -> Result<i16, AssetError> {
        let b = self.read_bytes(2)?;
        Ok(i16::from_le_bytes([b[0], b[1]]))
    }

    fn read_i32(&mut self) -> Result<i32, AssetError> {
        let b = self.read_bytes(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_f32(&mut self) -> Result<f32, AssetError> {
        let b = self.read_bytes(4)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_vec2(&mut self) -> Result<[f32; 2], AssetError> {
        Ok([self.read_f32()?, self.read_f32()?])
    }

    fn read_vec3(&mut self) -> Result<[f32; 3], AssetError> {
        Ok([self.read_f32()?, self.read_f32()?, self.read_f32()?])
    }

    fn read_vec4(&mut self) -> Result<[f32; 4], AssetError> {
        Ok([
            self.read_f32()?,
            self.read_f32()?,
            self.read_f32()?,
            self.read_f32()?,
        ])
    }

    fn read_count(&mut self, label: &str, max: usize) -> Result<usize, AssetError> {
        let raw = self.read_i32()?;
        if raw < 0 {
            return Err(self.err(format!("negative {label} count: {raw}")));
        }
        let n = raw as usize;
        if n > max {
            return Err(self.err(format!("{label} count {n} exceeds safety limit {max}")));
        }
        Ok(n)
    }

    fn read_text(&mut self, utf8: bool) -> Result<String, AssetError> {
        let len = self.read_count("string byte", MAX_PMX_STRING_BYTES)?;
        let bytes = self.read_bytes(len)?;
        if utf8 {
            Ok(String::from_utf8_lossy(bytes).into_owned())
        } else {
            if len % 2 != 0 {
                return Err(self.err(format!("odd UTF-16LE string byte length {len}")));
            }
            let units: Vec<u16> = bytes
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect();
            Ok(String::from_utf16_lossy(&units))
        }
    }

    fn read_vertex_index(&mut self, size: u8) -> Result<u32, AssetError> {
        match size {
            1 => Ok(self.read_u8()? as u32),
            2 => Ok(self.read_u16()? as u32),
            4 => {
                let v = self.read_i32()?;
                if v < 0 {
                    return Err(self.err(format!("negative vertex index {v}")));
                }
                Ok(v as u32)
            }
            other => Err(self.err(format!("invalid vertex index size {other}"))),
        }
    }

    fn read_signed_index(&mut self, size: u8) -> Result<i32, AssetError> {
        match size {
            1 => Ok(self.read_i8()? as i32),
            2 => Ok(self.read_i16()? as i32),
            4 => self.read_i32(),
            other => Err(self.err(format!("invalid signed index size {other}"))),
        }
    }
}

fn validate_index_size(sz: u8, label: &str, path: &str) -> Result<u8, AssetError> {
    match sz {
        1 | 2 | 4 => Ok(sz),
        other => Err(AssetError::Pmx {
            path: path.to_string(),
            message: format!("invalid {label} index byte size {other} (expected 1, 2, or 4)"),
        }),
    }
}

fn sanitize_vec3(v: [f32; 3]) -> Vec3 {
    Vec3::new(
        if v[0].is_finite() { v[0] } else { 0.0 },
        if v[1].is_finite() { v[1] } else { 0.0 },
        if v[2].is_finite() { v[2] } else { 0.0 },
    )
}

fn sanitize_vec2(v: [f32; 2]) -> Vec2 {
    Vec2::new(
        if v[0].is_finite() { v[0] } else { 0.0 },
        if v[1].is_finite() { v[1] } else { 0.0 },
    )
}

struct RawPmxVertex {
    pos: Vec3,
    normal: Vec3,
    uv: Vec2,
    raw_bones: [i32; 4],
    raw_weights: [f32; 4],
}

struct RawPmxMaterial {
    name_local: String,
    name_universal: String,
    diffuse: [f32; 4],
    specular_power: f32,
    ambient: [f32; 3],
    draw_flags: u8,
    diffuse_tex_idx: i32,
    face_vert_count: usize,
}

struct RawPmxBone {
    name_local: String,
    name_universal: String,
    pos: Vec3,
    parent: i32,
}

enum RawPmxMorphPayload {
    Group(Vec<(i32, f32)>),
    Vertex(Vec<(u32, Vec3)>),
    Other,
}

struct RawPmxMorph {
    name_local: String,
    name_universal: String,
    payload: RawPmxMorphPayload,
}

/// Safely resolves a PMX-relative texture path inside `pmx_dir`, preventing path traversal (`..`)
/// and falling back to case-insensitive matching for Windows/Unix archives.
fn resolve_pmx_texture_path(pmx_dir: &Path, raw_rel: &str) -> Option<PathBuf> {
    let trimmed = raw_rel.trim();
    if trimmed.is_empty() {
        return None;
    }
    let normalized = trimmed.replace('\\', "/");
    let rel = Path::new(&normalized);
    let mut clean_parts: Vec<&std::ffi::OsStr> = Vec::new();
    for comp in rel.components() {
        match comp {
            Component::Normal(part) => clean_parts.push(part),
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => return None,
        }
    }
    if clean_parts.is_empty() {
        return None;
    }
    let mut direct = pmx_dir.to_path_buf();
    for p in &clean_parts {
        direct.push(p);
    }
    if direct.is_file() {
        return Some(direct);
    }

    // Case-insensitive component-by-component walk confined strictly under `pmx_dir`.
    let mut cur = pmx_dir.to_path_buf();
    for part in &clean_parts {
        let target = part.to_string_lossy().to_ascii_lowercase();
        let exact = cur.join(part);
        if exact.exists() {
            cur = exact;
            continue;
        }
        let Ok(rd) = std::fs::read_dir(&cur) else {
            return None;
        };
        let mut found = None;
        for ent in rd.flatten() {
            if ent.file_name().to_string_lossy().to_ascii_lowercase() == target {
                found = Some(ent.path());
                break;
            }
        }
        cur = found?;
    }
    if cur.is_file() { Some(cur) } else { None }
}

/// Maps standard MMD Japanese or English bone names to VRM 1.0 humanoid keys so all 18 built-in
/// motions, BVH/`.anim`/PSA retargeting, soft-tissue, hair, and cloth physics work immediately.
fn map_mmd_humanoid_key(jp: &str, en: &str) -> Option<&'static str> {
    let jp_t = jp.trim();
    match jp_t {
        "センター" | "下半身" | "腰" => return Some("hips"),
        "上半身" => return Some("spine"),
        "上半身2" => return Some("upperChest"),
        "首" => return Some("neck"),
        "頭" => return Some("head"),
        "左肩" => return Some("leftShoulder"),
        "右肩" => return Some("rightShoulder"),
        "左腕" => return Some("leftUpperArm"),
        "右腕" => return Some("rightUpperArm"),
        "左ひじ" | "左肘" => return Some("leftLowerArm"),
        "右ひじ" | "右肘" => return Some("rightLowerArm"),
        "左手首" => return Some("leftHand"),
        "右手首" => return Some("rightHand"),
        "左足" => return Some("leftUpperLeg"),
        "右足" => return Some("rightUpperLeg"),
        "左ひざ" | "左膝" => return Some("leftLowerLeg"),
        "右ひざ" | "右膝" => return Some("rightLowerLeg"),
        "左足首" => return Some("leftFoot"),
        "右足首" => return Some("rightFoot"),
        "左つま先" | "左足先EX" | "左足首先" => return Some("leftToes"),
        "右つま先" | "右足先EX" | "右足首先" => return Some("rightToes"),
        _ => {}
    }
    let en_l = en.trim().to_ascii_lowercase();
    match en_l.as_str() {
        "center" | "lower body" | "hips" | "pelvis" | "waist" => Some("hips"),
        "upper body" | "spine" => Some("spine"),
        "upper body 2" | "upperbody2" | "chest" | "upperchest" => Some("upperChest"),
        "neck" => Some("neck"),
        "head" => Some("head"),
        "shoulder_l" | "left shoulder" | "l_shoulder" => Some("leftShoulder"),
        "shoulder_r" | "right shoulder" | "r_shoulder" => Some("rightShoulder"),
        "arm_l" | "left arm" | "upperarm_l" | "left upper arm" => Some("leftUpperArm"),
        "arm_r" | "right arm" | "upperarm_r" | "right upper arm" => Some("rightUpperArm"),
        "elbow_l" | "left elbow" | "lowerarm_l" | "forearm_l" => Some("leftLowerArm"),
        "elbow_r" | "right elbow" | "lowerarm_r" | "forearm_r" => Some("rightLowerArm"),
        "wrist_l" | "left wrist" | "hand_l" | "left hand" => Some("leftHand"),
        "wrist_r" | "right wrist" | "hand_r" | "right hand" => Some("rightHand"),
        "leg_l" | "left leg" | "thigh_l" | "left upper leg" => Some("leftUpperLeg"),
        "leg_r" | "right leg" | "thigh_r" | "right upper leg" => Some("rightUpperLeg"),
        "knee_l" | "left knee" | "shin_l" | "calf_l" | "left lower leg" => Some("leftLowerLeg"),
        "knee_r" | "right knee" | "shin_r" | "calf_r" | "right lower leg" => Some("rightLowerLeg"),
        "ankle_l" | "left ankle" | "foot_l" | "left foot" => Some("leftFoot"),
        "ankle_r" | "right ankle" | "foot_r" | "right foot" => Some("rightFoot"),
        "toe_l" | "left toe" | "left toes" => Some("leftToes"),
        "toe_r" | "right toe" | "right toes" => Some("rightToes"),
        _ => None,
    }
}

/// Maps common MMD facial morph names to studio VTuber expression presets.
fn map_mmd_expression_alias(jp: &str, en: &str) -> Option<&'static str> {
    match jp.trim() {
        "あ" | "あ2" => return Some("aa"),
        "い" => return Some("ih"),
        "う" => return Some("ou"),
        "え" => return Some("ee"),
        "お" => return Some("oh"),
        "まばたき" => return Some("blink"),
        "ウィンク" | "ウィンク２" | "左ウィンク" => return Some("blinkLeft"),
        "ウィンク右" | "ｳｨﾝｸ２右" | "右ウィンク" => return Some("blinkRight"),
        "笑い" | "にこり" | "笑顔" => return Some("happy"),
        "怒り" => return Some("angry"),
        "悲しみ" | "困る" => return Some("sad"),
        "びっくり" | "驚き" => return Some("surprised"),
        _ => {}
    }
    match en.trim().to_ascii_lowercase().as_str() {
        "a" | "aa" => Some("aa"),
        "i" | "ih" => Some("ih"),
        "u" | "ou" => Some("ou"),
        "e" | "ee" => Some("ee"),
        "o" | "oh" => Some("oh"),
        "blink" => Some("blink"),
        "wink" | "blink_l" | "wink_l" => Some("blinkLeft"),
        "wink_r" | "blink_r" => Some("blinkRight"),
        "smile" | "happy" | "joy" => Some("happy"),
        "angry" => Some("angry"),
        "sad" | "sorrow" => Some("sad"),
        "surprise" | "surprised" => Some("surprised"),
        _ => None,
    }
}

fn expand_morph_vertex_deltas(
    morph_idx: usize,
    weight: f32,
    morphs: &[RawPmxMorph],
    depth: usize,
    visiting: &mut HashSet<usize>,
    out: &mut HashMap<u32, Vec3>,
) {
    if depth > MAX_GROUP_MORPH_DEPTH || !weight.is_finite() || weight.abs() < 1e-6 {
        return;
    }
    let Some(m) = morphs.get(morph_idx) else {
        return;
    };
    if !visiting.insert(morph_idx) {
        return;
    }
    match &m.payload {
        RawPmxMorphPayload::Vertex(entries) => {
            for &(vi, delta) in entries {
                let d = delta * weight;
                if d.length_squared() > 1e-14 {
                    out.entry(vi)
                        .and_modify(|acc| *acc += d)
                        .or_insert(d);
                }
            }
        }
        RawPmxMorphPayload::Group(children) => {
            for &(child_idx, child_w) in children {
                if child_idx >= 0 && (child_idx as usize) < morphs.len() {
                    expand_morph_vertex_deltas(
                        child_idx as usize,
                        weight * child_w,
                        morphs,
                        depth + 1,
                        visiting,
                        out,
                    );
                }
            }
        }
        RawPmxMorphPayload::Other => {}
    }
    visiting.remove(&morph_idx);
}

fn has_meaningful_alpha(tex: &DecodedTexture) -> (bool, bool) {
    let mut has_cutout = false;
    let mut has_semi = false;
    for px in tex.rgba8.chunks_exact(4) {
        let a = px[3];
        if a < 16 {
            has_cutout = true;
        } else if a < 240 {
            has_semi = true;
        }
        if has_cutout && has_semi {
            break;
        }
    }
    (has_cutout, has_semi)
}

/// Loads a MikuMikuDance `.pmx` (v2.0 / v2.1) character model into a `ForgeActor`.
pub fn load_pmx_actor(path: &Path) -> Result<ForgeActor, AssetError> {
    let path_str = path.to_string_lossy().to_string();
    let meta = std::fs::metadata(path)?;
    if meta.len() as usize > MAX_PMX_FILE_BYTES {
        return Err(AssetError::Pmx {
            path: path_str,
            message: format!(
                "file size {} exceeds safety limit {MAX_PMX_FILE_BYTES}",
                meta.len()
            ),
        });
    }
    let raw = std::fs::read(path)?;
    let pmx_dir = path.parent().unwrap_or_else(|| Path::new("."));
    parse_pmx_bytes(&raw, path, pmx_dir)
}

/// Parses raw PMX 2.0 / 2.1 bytes (also used directly by unit tests).
pub fn parse_pmx_bytes(
    raw: &[u8],
    source_path: &Path,
    pmx_dir: &Path,
) -> Result<ForgeActor, AssetError> {
    let path_str = source_path.to_string_lossy().to_string();
    let mut r = PmxReader::new(raw, &path_str);

    // 1. Header & globals
    let magic = r.read_bytes(4)?;
    if magic != b"PMX " {
        return Err(r.err("invalid PMX magic header (expected 'PMX ')"));
    }
    let version = r.read_f32()?;
    if !version.is_finite() || !(1.99..=2.11).contains(&version) {
        return Err(r.err(format!(
            "unsupported PMX version {version} (expected 2.0 or 2.1)"
        )));
    }
    let globals_len = r.read_u8()? as usize;
    if globals_len < 8 {
        return Err(r.err(format!(
            "PMX globals array too short ({globals_len} < 8)"
        )));
    }
    let g_bytes = r.read_bytes(globals_len)?;
    let utf8_text = match g_bytes[0] {
        0 => false,
        1 => true,
        other => {
            return Err(r.err(format!(
                "invalid PMX text encoding flag {other} (expected 0=UTF-16LE or 1=UTF-8)"
            )));
        }
    };
    let additional_uv = g_bytes[1] as usize;
    if additional_uv > 4 {
        return Err(r.err(format!(
            "invalid PMX additional UV count {additional_uv} (max 4)"
        )));
    }
    let globals = PmxGlobals {
        utf8_text,
        additional_uv,
        vertex_index_size: validate_index_size(g_bytes[2], "vertex", &path_str)?,
        texture_index_size: validate_index_size(g_bytes[3], "texture", &path_str)?,
        material_index_size: validate_index_size(g_bytes[4], "material", &path_str)?,
        bone_index_size: validate_index_size(g_bytes[5], "bone", &path_str)?,
        morph_index_size: validate_index_size(g_bytes[6], "morph", &path_str)?,
        rigidbody_index_size: validate_index_size(g_bytes[7], "rigidbody", &path_str)?,
    };

    let model_name_local = r.read_text(globals.utf8_text)?;
    let model_name_universal = r.read_text(globals.utf8_text)?;
    let _comment_local = r.read_text(globals.utf8_text)?;
    let _comment_universal = r.read_text(globals.utf8_text)?;

    // 2. Vertices
    let vert_count = r.read_count("vertex", MAX_PMX_VERTICES)?;
    let mut raw_verts = Vec::with_capacity(vert_count);
    let mut raw_ymin = f32::INFINITY;
    let mut raw_ymax = f32::NEG_INFINITY;

    for _ in 0..vert_count {
        let pos = sanitize_vec3(r.read_vec3()?);
        let normal = sanitize_vec3(r.read_vec3()?);
        let uv = sanitize_vec2(r.read_vec2()?);
        if globals.additional_uv > 0 {
            r.skip(globals.additional_uv * 16)?;
        }
        raw_ymin = raw_ymin.min(pos.y);
        raw_ymax = raw_ymax.max(pos.y);

        let weight_type = r.read_u8()?;
        let (raw_bones, raw_weights) = match weight_type {
            0 => {
                // BDEF1
                let b0 = r.read_signed_index(globals.bone_index_size)?;
                ([b0, -1, -1, -1], [1.0, 0.0, 0.0, 0.0])
            }
            1 => {
                // BDEF2
                let b0 = r.read_signed_index(globals.bone_index_size)?;
                let b1 = r.read_signed_index(globals.bone_index_size)?;
                let w0 = r.read_f32()?;
                let w0 = if w0.is_finite() {
                    w0.clamp(0.0, 1.0)
                } else {
                    1.0
                };
                ([b0, b1, -1, -1], [w0, 1.0 - w0, 0.0, 0.0])
            }
            2 | 4 => {
                // BDEF4 (2) or QDEF (4, PMX 2.1)
                let b0 = r.read_signed_index(globals.bone_index_size)?;
                let b1 = r.read_signed_index(globals.bone_index_size)?;
                let b2 = r.read_signed_index(globals.bone_index_size)?;
                let b3 = r.read_signed_index(globals.bone_index_size)?;
                let w = r.read_vec4()?;
                let wf = [
                    if w[0].is_finite() { w[0].max(0.0) } else { 0.0 },
                    if w[1].is_finite() { w[1].max(0.0) } else { 0.0 },
                    if w[2].is_finite() { w[2].max(0.0) } else { 0.0 },
                    if w[3].is_finite() { w[3].max(0.0) } else { 0.0 },
                ];
                ([b0, b1, b2, b3], wf)
            }
            3 => {
                // SDEF (fallback to BDEF2 weights + skip C, R0, R1 vec3s = 36 bytes)
                let b0 = r.read_signed_index(globals.bone_index_size)?;
                let b1 = r.read_signed_index(globals.bone_index_size)?;
                let w0 = r.read_f32()?;
                let w0 = if w0.is_finite() {
                    w0.clamp(0.0, 1.0)
                } else {
                    1.0
                };
                r.skip(36)?;
                ([b0, b1, -1, -1], [w0, 1.0 - w0, 0.0, 0.0])
            }
            other => {
                return Err(r.err(format!("unsupported PMX vertex weight type {other}")));
            }
        };
        let _edge_scale = r.read_f32()?;
        raw_verts.push(RawPmxVertex {
            pos,
            normal,
            uv,
            raw_bones,
            raw_weights,
        });
    }

    // 3. Surface triangle indices
    let index_count = r.read_count("surface index", MAX_PMX_INDICES)?;
    if index_count % 3 != 0 {
        return Err(r.err(format!(
            "PMX surface index count {index_count} is not a multiple of 3"
        )));
    }
    let mut raw_indices = Vec::with_capacity(index_count);
    for _ in 0..index_count {
        let vi = r.read_vertex_index(globals.vertex_index_size)?;
        if (vi as usize) >= vert_count {
            return Err(r.err(format!(
                "PMX face vertex index {vi} out of range (vertex_count={vert_count})"
            )));
        }
        raw_indices.push(vi);
    }

    // 4. Textures
    let tex_count = r.read_count("texture", MAX_PMX_TEXTURES)?;
    let mut raw_tex_paths = Vec::with_capacity(tex_count);
    for _ in 0..tex_count {
        raw_tex_paths.push(r.read_text(globals.utf8_text)?);
    }

    // 5. Materials
    let mat_count = r.read_count("material", MAX_PMX_MATERIALS)?;
    let mut raw_mats = Vec::with_capacity(mat_count);
    let mut total_mat_indices = 0usize;
    for _ in 0..mat_count {
        let name_local = r.read_text(globals.utf8_text)?;
        let name_universal = r.read_text(globals.utf8_text)?;
        let diffuse = r.read_vec4()?;
        let _specular = r.read_vec3()?;
        let specular_power = r.read_f32()?;
        let ambient = r.read_vec3()?;
        let draw_flags = r.read_u8()?;
        let _edge_color = r.read_vec4()?;
        let _edge_size = r.read_f32()?;
        let diffuse_tex_idx = r.read_signed_index(globals.texture_index_size)?;
        let _sphere_tex_idx = r.read_signed_index(globals.texture_index_size)?;
        let _sphere_mode = r.read_u8()?;
        let toon_flag = r.read_u8()?;
        match toon_flag {
            0 => {
                let _ = r.read_signed_index(globals.texture_index_size)?;
            }
            1 => {
                let _ = r.read_u8()?;
            }
            other => {
                return Err(r.err(format!("invalid PMX material toon flag {other}")));
            }
        }
        let _memo = r.read_text(globals.utf8_text)?;
        let face_vert_count = r.read_count("material face vertex", MAX_PMX_INDICES)?;
        if face_vert_count % 3 != 0 {
            return Err(r.err(format!(
                "PMX material '{name_local}' face_vert_count {face_vert_count} is not a multiple of 3"
            )));
        }
        total_mat_indices = total_mat_indices
            .checked_add(face_vert_count)
            .ok_or_else(|| r.err("material face index sum overflow"))?;
        if total_mat_indices > index_count {
            return Err(r.err(format!(
                "PMX material face index sum {total_mat_indices} exceeds surface index count {index_count}"
            )));
        }
        raw_mats.push(RawPmxMaterial {
            name_local,
            name_universal,
            diffuse,
            specular_power,
            ambient,
            draw_flags,
            diffuse_tex_idx,
            face_vert_count,
        });
    }

    // 6. Bones
    let bone_count = r.read_count("bone", MAX_PMX_BONES)?;
    let mut raw_bones = Vec::with_capacity(bone_count);
    for _ in 0..bone_count {
        let name_local = r.read_text(globals.utf8_text)?;
        let name_universal = r.read_text(globals.utf8_text)?;
        let pos = sanitize_vec3(r.read_vec3()?);
        let parent = r.read_signed_index(globals.bone_index_size)?;
        let _layer = r.read_i32()?;
        let flags = r.read_u16()?;

        // Tail position: indexed bone vs vec3 offset
        if (flags & 0x0001) != 0 {
            let _ = r.read_signed_index(globals.bone_index_size)?;
        } else {
            r.skip(12)?;
        }
        // Inherit rotation (0x0100) or translation (0x0200)
        if (flags & (0x0100 | 0x0200)) != 0 {
            let _ = r.read_signed_index(globals.bone_index_size)?;
            r.skip(4)?;
        }
        // Fixed axis
        if (flags & 0x0400) != 0 {
            r.skip(12)?;
        }
        // Local coordinate axes
        if (flags & 0x0800) != 0 {
            r.skip(24)?;
        }
        // External parent deform
        if (flags & 0x2000) != 0 {
            r.skip(4)?;
        }
        // IK block
        if (flags & 0x0020) != 0 {
            let _ = r.read_signed_index(globals.bone_index_size)?;
            r.skip(8)?; // loop_count (i32) + limit_radian (f32)
            let link_count = r.read_count("IK link", 1_024)?;
            for _ in 0..link_count {
                let _ = r.read_signed_index(globals.bone_index_size)?;
                let has_limits = r.read_u8()?;
                if has_limits != 0 {
                    r.skip(24)?; // lower vec3 + upper vec3
                }
            }
        }
        raw_bones.push(RawPmxBone {
            name_local,
            name_universal,
            pos,
            parent,
        });
    }

    // 7. Morphs (optional if truncated cleanly right after bones? No — PMX spec requires morph section!)
    let mut raw_morphs = Vec::new();
    if r.pos < raw.len() {
        let morph_count = r.read_count("morph", MAX_PMX_MORPHS)?;
        raw_morphs.reserve(morph_count);
        for _ in 0..morph_count {
            let name_local = r.read_text(globals.utf8_text)?;
            let name_universal = r.read_text(globals.utf8_text)?;
            let _panel = r.read_u8()?;
            let morph_type = r.read_u8()?;
            let offset_count = r.read_count("morph offset", MAX_PMX_MORPH_OFFSETS)?;

            let payload = match morph_type {
                0 => {
                    // Group morph
                    let mut list = Vec::with_capacity(offset_count.min(4_096));
                    for _ in 0..offset_count {
                        let m_idx = r.read_signed_index(globals.morph_index_size)?;
                        let ratio = r.read_f32()?;
                        if ratio.is_finite() {
                            list.push((m_idx, ratio));
                        }
                    }
                    RawPmxMorphPayload::Group(list)
                }
                1 => {
                    // Vertex morph
                    let mut list = Vec::with_capacity(offset_count.min(65_536));
                    for _ in 0..offset_count {
                        let vi = r.read_vertex_index(globals.vertex_index_size)?;
                        let delta = sanitize_vec3(r.read_vec3()?);
                        if (vi as usize) < vert_count && delta.length_squared() > 1e-12 {
                            list.push((vi, delta));
                        }
                    }
                    RawPmxMorphPayload::Vertex(list)
                }
                2 => {
                    // Bone morph: bone_idx + vec3 trans + quat rot (28 bytes)
                    let stride = globals.bone_index_size as usize + 28;
                    r.skip(
                        offset_count
                            .checked_mul(stride)
                            .ok_or_else(|| r.err("bone morph size overflow"))?,
                    )?;
                    RawPmxMorphPayload::Other
                }
                3..=7 => {
                    // UV / Additional UV1..4 morph: vert_idx + vec4 (16 bytes)
                    let stride = globals.vertex_index_size as usize + 16;
                    r.skip(
                        offset_count
                            .checked_mul(stride)
                            .ok_or_else(|| r.err("UV morph size overflow"))?,
                    )?;
                    RawPmxMorphPayload::Other
                }
                8 => {
                    // Material morph: mat_idx + u8 calc_mode + 112 bytes of floats
                    let stride = globals.material_index_size as usize + 1 + 112;
                    r.skip(
                        offset_count
                            .checked_mul(stride)
                            .ok_or_else(|| r.err("material morph size overflow"))?,
                    )?;
                    RawPmxMorphPayload::Other
                }
                9 => {
                    // Flip morph (PMX 2.1): morph_idx + f32
                    let stride = globals.morph_index_size as usize + 4;
                    r.skip(
                        offset_count
                            .checked_mul(stride)
                            .ok_or_else(|| r.err("flip morph size overflow"))?,
                    )?;
                    RawPmxMorphPayload::Other
                }
                10 => {
                    // Impulse morph (PMX 2.1): rigidbody_idx + u8 local + vec3 vel + vec3 torque
                    let stride = globals.rigidbody_index_size as usize + 1 + 24;
                    r.skip(
                        offset_count
                            .checked_mul(stride)
                            .ok_or_else(|| r.err("impulse morph size overflow"))?,
                    )?;
                    RawPmxMorphPayload::Other
                }
                other => {
                    return Err(r.err(format!("unsupported PMX morph type {other}")));
                }
            };
            raw_morphs.push(RawPmxMorph {
                name_local,
                name_universal,
                payload,
            });
        }
    }

    // 8. Determine unit scale (standard MMD ~15-24 units -> 0.08 m/unit; meter-scaled PMX stays 1.0)
    let raw_height = if raw_ymax.is_finite() && raw_ymin.is_finite() {
        (raw_ymax - raw_ymin).max(0.0)
    } else {
        0.0
    };
    let unit_scale = if raw_height > 4.0 {
        MMD_UNIT_TO_METERS
    } else {
        1.0
    };
    let floor_y_offset = if raw_ymin.is_finite() {
        let scaled_min_y = raw_ymin * unit_scale;
        if scaled_min_y.abs() > 0.03 {
            -scaled_min_y
        } else {
            0.0
        }
    } else {
        0.0
    };
    let to_rh_pos = |p: Vec3| -> Vec3 {
        Vec3::new(
            p.x * unit_scale,
            p.y * unit_scale + floor_y_offset,
            -p.z * unit_scale,
        )
    };
    let to_rh_delta = |d: Vec3| -> Vec3 {
        Vec3::new(d.x * unit_scale, d.y * unit_scale, -d.z * unit_scale)
    };
    let to_rh_norm = |n: Vec3| -> Vec3 {
        Vec3::new(n.x, n.y, -n.z)
            .try_normalize()
            .unwrap_or(Vec3::Y)
    };

    // 9. Topological sort of PMX bones with strict cycle detection (guarantees parent < child)
    let mut state = vec![0u8; raw_bones.len()]; // 0=unvisited, 1=visiting, 2=done
    let mut topo_old_order = Vec::with_capacity(raw_bones.len());

    fn visit_bone(
        idx: usize,
        raw_bones: &[RawPmxBone],
        state: &mut [u8],
        out: &mut Vec<usize>,
        path: &str,
    ) -> Result<(), AssetError> {
        match state[idx] {
            2 => return Ok(()),
            1 => {
                return Err(AssetError::Pmx {
                    path: path.to_string(),
                    message: format!("cyclic bone parent hierarchy detected at bone index {idx}"),
                });
            }
            _ => {}
        }
        state[idx] = 1;
        let p = raw_bones[idx].parent;
        if p >= 0 && (p as usize) < raw_bones.len() {
            if (p as usize) == idx {
                return Err(AssetError::Pmx {
                    path: path.to_string(),
                    message: format!("self-parenting bone detected at index {idx}"),
                });
            }
            visit_bone(p as usize, raw_bones, state, out, path)?;
        }
        state[idx] = 2;
        out.push(idx);
        Ok(())
    }

    for i in 0..raw_bones.len() {
        visit_bone(i, &raw_bones, &mut state, &mut topo_old_order, &path_str)?;
    }

    let mut old_to_new_bone = vec![0usize; raw_bones.len()];
    for (new_idx, &old_idx) in topo_old_order.iter().enumerate() {
        old_to_new_bone[old_idx] = new_idx;
    }

    let mut bones: Vec<BoneNode> = Vec::with_capacity(raw_bones.len());
    let mut name_to_index = HashMap::new();
    let mut humanoid_bones: HashMap<String, usize> = HashMap::new();

    for (new_idx, &old_idx) in topo_old_order.iter().enumerate() {
        let rb = &raw_bones[old_idx];
        let parent = if rb.parent >= 0 && (rb.parent as usize) < raw_bones.len() {
            Some(old_to_new_bone[rb.parent as usize])
        } else {
            None
        };
        let rest_world_pos = to_rh_pos(rb.pos);
        let rest_local_pos = match parent {
            Some(p) => rest_world_pos - bones[p].rest_world_pos,
            None => rest_world_pos,
        };
        let rest_world_mat = Mat4::from_translation(rest_world_pos);
        let inv_bind_mat = Mat4::from_translation(-rest_world_pos);

        let display_name = if !rb.name_local.trim().is_empty() {
            rb.name_local.trim().to_string()
        } else if !rb.name_universal.trim().is_empty() {
            rb.name_universal.trim().to_string()
        } else {
            format!("Bone_{old_idx}")
        };
        name_to_index.entry(display_name.clone()).or_insert(new_idx);
        let en_trim = rb.name_universal.trim();
        if !en_trim.is_empty() {
            name_to_index.entry(en_trim.to_string()).or_insert(new_idx);
        }

        if let Some(hkey) = map_mmd_humanoid_key(&rb.name_local, &rb.name_universal) {
            // In modern MMD/GF2 PMX rigs, `腰` (waist/pelvis) is the common parent of BOTH
            // `上半身` and `下半身`, so prefer `腰` over `下半身`/`センター` for humanoid `hips`!
            let jp = rb.name_local.trim();
            if hkey == "hips" {
                let prev_is_waist = humanoid_bones
                    .get("hips")
                    .and_then(|&bi| bones.get(bi))
                    .is_some_and(|b| b.name == "腰");
                if jp == "腰" || (!prev_is_waist && jp == "下半身") {
                    humanoid_bones.insert(hkey.to_string(), new_idx);
                } else {
                    humanoid_bones.entry(hkey.to_string()).or_insert(new_idx);
                }
            } else {
                humanoid_bones.entry(hkey.to_string()).or_insert(new_idx);
            }
        }

        bones.push(BoneNode {
            name: display_name,
            parent,
            rest_local_pos,
            rest_local_rot: Quat::IDENTITY,
            rest_local_scale: Vec3::ONE,
            rest_world_pos,
            rest_world_rot: Quat::IDENTITY,
            rest_world_mat,
            inv_bind_mat,
            is_skinned: false,
        });
    }

    // 10. Decode referenced diffuse textures in parallel
    let needed_tex_indices: Vec<usize> = {
        let mut set = HashSet::new();
        for m in &raw_mats {
            if m.diffuse_tex_idx >= 0 && (m.diffuse_tex_idx as usize) < raw_tex_paths.len() {
                set.insert(m.diffuse_tex_idx as usize);
            }
        }
        let mut v: Vec<usize> = set.into_iter().collect();
        v.sort_unstable();
        v
    };
    let decoded_tex_map: HashMap<usize, DecodedTexture> = needed_tex_indices
        .par_iter()
        .filter_map(|&ti| {
            let resolved = resolve_pmx_texture_path(pmx_dir, &raw_tex_paths[ti])?;
            let decoded = load_decoded_texture(&resolved, true)?;
            Some((ti, decoded))
        })
        .collect();

    // 11. Build MaterialSlots and per-material compacted SubMeshes
    let mut materials = Vec::with_capacity(raw_mats.len().max(1));
    let mut submeshes = Vec::with_capacity(raw_mats.len());
    let mut global_to_submesh_verts: Vec<Vec<(usize, u32)>> = vec![Vec::new(); vert_count];
    let mut bounds_min = Vec3::splat(f32::INFINITY);
    let mut bounds_max = Vec3::splat(f32::NEG_INFINITY);

    let mut idx_cursor = 0usize;
    let has_bones = !bones.is_empty();

    for (mat_i, rm) in raw_mats.iter().enumerate() {
        let mat_name = if !rm.name_local.trim().is_empty() {
            rm.name_local.trim().to_string()
        } else if !rm.name_universal.trim().is_empty() {
            rm.name_universal.trim().to_string()
        } else {
            format!("Material_{mat_i}")
        };
        let combined_name = format!("{} {}", rm.name_local, rm.name_universal);
        let surface_role = SurfaceRole::classify_from_name(&combined_name);
        let albedo_tex = if rm.diffuse_tex_idx >= 0 {
            decoded_tex_map.get(&(rm.diffuse_tex_idx as usize)).cloned()
        } else {
            None
        };
        let base_color = [
            if rm.diffuse[0].is_finite() {
                rm.diffuse[0].clamp(0.0, 1.0)
            } else {
                1.0
            },
            if rm.diffuse[1].is_finite() {
                rm.diffuse[1].clamp(0.0, 1.0)
            } else {
                1.0
            },
            if rm.diffuse[2].is_finite() {
                rm.diffuse[2].clamp(0.0, 1.0)
            } else {
                1.0
            },
            if rm.diffuse[3].is_finite() {
                rm.diffuse[3].clamp(0.0, 1.0)
            } else {
                1.0
            },
        ];
        let shade_color = [
            if rm.ambient[0].is_finite() {
                rm.ambient[0].clamp(0.35, 0.95)
            } else {
                0.65
            },
            if rm.ambient[1].is_finite() {
                rm.ambient[1].clamp(0.35, 0.95)
            } else {
                0.60
            },
            if rm.ambient[2].is_finite() {
                rm.ambient[2].clamp(0.35, 0.95)
            } else {
                0.68
            },
        ];
        let spec_pow = if rm.specular_power.is_finite() {
            rm.specular_power.clamp(0.0, 128.0)
        } else {
            5.0
        };
        let roughness = (1.0 - (spec_pow / 128.0).sqrt() * 0.65).clamp(0.22, 0.92);
        let double_sided = (rm.draw_flags & 0x01) != 0;

        let (tex_cutout, tex_semi) = albedo_tex
            .as_ref()
            .map(has_meaningful_alpha)
            .unwrap_or((false, false));
        let alpha_blend = base_color[3] < 0.995
            || surface_role == SurfaceRole::EyeCorneaCatchlight
            || (tex_semi && matches!(surface_role, SurfaceRole::Detail));
        let alpha_cutoff = if !alpha_blend && (tex_cutout || tex_semi) {
            0.35
        } else {
            -1.0
        };

        let mat_slot_idx = materials.len();
        materials.push(MaterialSlot {
            name: mat_name.clone(),
            surface_role,
            base_color,
            shade_color,
            metallic: if surface_role == SurfaceRole::Lacquer {
                0.45
            } else {
                0.0
            },
            roughness,
            alpha_cutoff,
            alpha_blend,
            double_sided,
            flip_normal_green: false,
            is_cornea_catchlight: surface_role == SurfaceRole::EyeCorneaCatchlight,
            is_transparent_occluder: false,
            has_urp_mask: false,
            has_gltf_orm: false,
            albedo_tex,
            normal_tex: None,
            mask_tex: None,
        });

        let slice_end = idx_cursor + rm.face_vert_count;
        let face_slice = &raw_indices[idx_cursor..slice_end];
        idx_cursor = slice_end;
        if face_slice.is_empty() {
            continue;
        }

        let sm_idx = submeshes.len();
        let mut local_map: HashMap<u32, u32> = HashMap::new();
        let mut positions = Vec::new();
        let mut normals = Vec::new();
        let mut uvs = Vec::new();
        let mut skin_joints = Vec::new();
        let mut skin_weights = Vec::new();
        let mut skin_inv_binds: HashMap<u16, Mat4> = HashMap::new();
        let mut indices = Vec::with_capacity(face_slice.len());
        let mut sm_is_skinned = false;

        for tri in face_slice.chunks_exact(3) {
            let (g0, g1, g2) = (tri[0], tri[1], tri[2]);
            if g0 == g1 || g1 == g2 || g2 == g0 {
                continue;
            }
            // Flip winding (i0, i2, i1) to match the Z-reflection LH -> RH coordinate conversion!
            for g in [g0, g2, g1] {
                let l_idx = *local_map.entry(g).or_insert_with(|| {
                    let li = positions.len() as u32;
                    let rv = &raw_verts[g as usize];
                    let p = to_rh_pos(rv.pos);
                    let n = to_rh_norm(rv.normal);
                    bounds_min = bounds_min.min(p);
                    bounds_max = bounds_max.max(p);
                    positions.push(p);
                    normals.push(n);
                    uvs.push(rv.uv);

                    let mut joints = [0u16; 4];
                    let mut weights = [0.0f32; 4];
                    let mut wsum = 0.0f32;
                    if has_bones {
                        for k in 0..4 {
                            let old_b = rv.raw_bones[k];
                            let wk = rv.raw_weights[k];
                            if old_b >= 0 && (old_b as usize) < old_to_new_bone.len() && wk > 0.0 {
                                let new_b = old_to_new_bone[old_b as usize];
                                if new_b <= u16::MAX as usize {
                                    joints[k] = new_b as u16;
                                    weights[k] = wk;
                                    wsum += wk;
                                    bones[new_b].is_skinned = true;
                                    skin_inv_binds
                                        .entry(new_b as u16)
                                        .or_insert(bones[new_b].inv_bind_mat);
                                    sm_is_skinned = true;
                                }
                            }
                        }
                    }
                    if wsum > 1e-6 {
                        let inv = 1.0 / wsum;
                        for w in &mut weights {
                            *w *= inv;
                        }
                    } else {
                        joints = [0; 4];
                        weights = [1.0, 0.0, 0.0, 0.0];
                    }
                    skin_joints.push(joints);
                    skin_weights.push(weights);
                    global_to_submesh_verts[g as usize].push((sm_idx, li));
                    li
                });
                indices.push(l_idx);
            }
        }

        if indices.is_empty() {
            continue;
        }
        let vcnt = positions.len();
        let mut tangents: Vec<Vec4> = normals.iter().map(|&n| fallback_tangent(n)).collect();
        compute_uv_tangents(&positions, &normals, &uvs, &indices, &mut tangents);

        let is_body_mesh = matches!(
            surface_role,
            SurfaceRole::Skin | SurfaceRole::Face | SurfaceRole::Stocking
        );
        submeshes.push(SubMesh {
            name: mat_name,
            material_index: mat_slot_idx,
            is_body_mesh,
            base_positions: positions,
            base_normals: normals,
            base_tangents: tangents,
            uvs,
            base_colors: vec![[1.0, 1.0, 1.0, 1.0]; vcnt],
            skin_joints,
            skin_weights,
            skin_inv_binds,
            indices,
            morph_targets: Vec::new(),
            is_skinned: sm_is_skinned,
            static_world_mat: Mat4::IDENTITY,
        });
    }

    if materials.is_empty() {
        materials.push(MaterialSlot::default());
    }
    if !bounds_min.x.is_finite() {
        bounds_min = Vec3::new(-0.25, 0.0, -0.25);
        bounds_max = Vec3::new(0.25, 1.60, 0.25);
    }

    // 12. Expand Vertex & Group morphs into SubMesh morph targets + VrmMeta expressions
    let mut expressions: Vec<VrmExpressionBinding> = Vec::new();
    let mut expr_names_seen: HashSet<String> = HashSet::new();

    for (mi, rm) in raw_morphs.iter().enumerate() {
        if matches!(rm.payload, RawPmxMorphPayload::Other) {
            continue;
        }
        let mut combined: HashMap<u32, Vec3> = HashMap::new();
        let mut visiting = HashSet::new();
        expand_morph_vertex_deltas(mi, 1.0, &raw_morphs, 0, &mut visiting, &mut combined);
        if combined.is_empty() {
            continue;
        }

        let morph_name = if !rm.name_local.trim().is_empty() {
            rm.name_local.trim().to_string()
        } else if !rm.name_universal.trim().is_empty() {
            rm.name_universal.trim().to_string()
        } else {
            format!("Morph_{mi}")
        };

        let mut per_sm: HashMap<usize, Vec<SparseMorphDelta>> = HashMap::new();
        for (g_vi, raw_d) in combined {
            let d_rh = to_rh_delta(raw_d);
            if d_rh.length_squared() <= 1e-14 {
                continue;
            }
            if let Some(targets) = global_to_submesh_verts.get(g_vi as usize) {
                for &(sm_idx, local_vi) in targets {
                    per_sm.entry(sm_idx).or_default().push(SparseMorphDelta {
                        vertex_index: local_vi,
                        delta_pos: d_rh,
                        delta_normal: Vec3::ZERO,
                    });
                }
            }
        }
        if per_sm.is_empty() {
            continue;
        }

        let mut sm_indices: Vec<usize> = per_sm.keys().copied().collect();
        sm_indices.sort_unstable();
        let mut binding_refs = Vec::with_capacity(sm_indices.len());
        for sm_idx in sm_indices {
            if let Some(mut deltas) = per_sm.remove(&sm_idx) {
                deltas.sort_by_key(|d| d.vertex_index);
                let target_idx = submeshes[sm_idx].morph_targets.len();
                submeshes[sm_idx].morph_targets.push(MorphTarget {
                    name: morph_name.clone(),
                    deltas,
                });
                binding_refs.push((sm_idx, target_idx, 1.0));
            }
        }

        if let Some(alias) = map_mmd_expression_alias(&rm.name_local, &rm.name_universal)
            && expr_names_seen.insert(alias.to_string())
        {
            expressions.push(VrmExpressionBinding {
                name: alias.to_string(),
                submesh_morphs: binding_refs.clone(),
            });
        }
        if expr_names_seen.insert(morph_name.clone()) {
            expressions.push(VrmExpressionBinding {
                name: morph_name,
                submesh_morphs: binding_refs,
            });
        }
    }

    let has_vrm_expressions = !expressions.is_empty();
    let has_hair_bones = bones.iter().any(|b| {
        let low = b.name.to_ascii_lowercase();
        low.contains("hair")
            || b.name.contains("髪")
            || b.name.contains("ツインテ")
            || b.name.contains("ポニテ")
    });
    let has_humanoid = humanoid_bones.contains_key("hips")
        && humanoid_bones.contains_key("leftUpperLeg")
        && humanoid_bones.contains_key("rightUpperLeg");

    let actor_name = if !model_name_universal.trim().is_empty() {
        model_name_universal.trim().to_string()
    } else if !model_name_local.trim().is_empty() {
        model_name_local.trim().to_string()
    } else {
        source_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("PmxActor")
            .to_string()
    };

    let vrm_meta = if !humanoid_bones.is_empty() || !expressions.is_empty() {
        Some(VrmMeta {
            humanoid_bones,
            expressions,
            colliders: Vec::new(),
            spring_groups: Vec::new(),
        })
    } else {
        None
    };

    Ok(ForgeActor {
        name: actor_name,
        source_path: source_path.to_path_buf(),
        skeleton: Skeleton {
            bones,
            name_to_index,
        },
        submeshes,
        materials,
        capabilities: ActorCapabilities {
            has_soft_tissue_20: has_humanoid,
            has_foot_arm_ik: has_humanoid,
            has_body_morph_14: has_humanoid,
            has_vrm_expressions,
            has_hair_bones,
        },
        vrm_meta,
        bounds_min,
        bounds_max,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push_str(buf: &mut Vec<u8>, s: &str, utf8: bool) {
        if utf8 {
            let b = s.as_bytes();
            buf.extend_from_slice(&(b.len() as i32).to_le_bytes());
            buf.extend_from_slice(b);
        } else {
            let units: Vec<u16> = s.encode_utf16().collect();
            buf.extend_from_slice(&((units.len() * 2) as i32).to_le_bytes());
            for u in units {
                buf.extend_from_slice(&u.to_le_bytes());
            }
        }
    }

    fn push_vec2(buf: &mut Vec<u8>, v: [f32; 2]) {
        for x in v {
            buf.extend_from_slice(&x.to_le_bytes());
        }
    }

    fn push_vec3(buf: &mut Vec<u8>, v: [f32; 3]) {
        for x in v {
            buf.extend_from_slice(&x.to_le_bytes());
        }
    }

    fn push_vec4(buf: &mut Vec<u8>, v: [f32; 4]) {
        for x in v {
            buf.extend_from_slice(&x.to_le_bytes());
        }
    }

    /// Builds a complete synthetic PMX binary covering BDEF1/BDEF2/BDEF4/SDEF/QDEF, out-of-order
    /// bone hierarchy (child listed before parent), texture references, and Vertex + Group morphs.
    fn build_synthetic_pmx(version: f32, utf8: bool, tex_rel: &str, cyclic_bones: bool) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(b"PMX ");
        b.extend_from_slice(&version.to_le_bytes());
        b.push(8u8); // globals count
        b.extend_from_slice(&[
            if utf8 { 1 } else { 0 }, // text encoding
            0,                        // additional UV
            2,                        // vertex index size (u16)
            1,                        // texture index size (i8)
            1,                        // material index size (i8)
            1,                        // bone index size (i8)
            1,                        // morph index size (i8)
            1,                        // rigidbody index size (i8)
        ]);
        push_str(&mut b, "テストモデル", utf8);
        push_str(&mut b, "TestPmxHero", utf8);
        push_str(&mut b, "JP comment", utf8);
        push_str(&mut b, "EN comment", utf8);

        // 5 vertices in standard MMD coordinates (height = 20 units -> scaled by 0.08 to 1.60m),
        // exercising BDEF1, BDEF2, BDEF4, SDEF, and QDEF!
        b.extend_from_slice(&5i32.to_le_bytes());
        // v0: top (0, 20, -1), BDEF1 -> bone 0 (頭, child before parent!)
        push_vec3(&mut b, [0.0, 20.0, -1.0]);
        push_vec3(&mut b, [0.0, 0.0, -1.0]);
        push_vec2(&mut b, [0.5, 0.0]);
        b.push(0u8); // BDEF1
        b.push(0i8 as u8);
        b.extend_from_slice(&1.0f32.to_le_bytes());

        // v1: right (+2, 0, -1), BDEF2 -> bone 1, 2
        push_vec3(&mut b, [2.0, 0.0, -1.0]);
        push_vec3(&mut b, [0.0, 0.0, -1.0]);
        push_vec2(&mut b, [1.0, 1.0]);
        b.push(1u8); // BDEF2
        b.push(1i8 as u8);
        b.push(2i8 as u8);
        b.extend_from_slice(&0.6f32.to_le_bytes());
        b.extend_from_slice(&1.0f32.to_le_bytes());

        // v2: left (-2, 0, -1), BDEF4
        push_vec3(&mut b, [-2.0, 0.0, -1.0]);
        push_vec3(&mut b, [0.0, 0.0, -1.0]);
        push_vec2(&mut b, [0.0, 1.0]);
        b.push(2u8); // BDEF4
        b.extend_from_slice(&[1i8 as u8, 2i8 as u8, 3i8 as u8, (-1i8) as u8]);
        push_vec4(&mut b, [0.5, 0.3, 0.2, 0.0]);
        b.extend_from_slice(&1.0f32.to_le_bytes());

        // v3: SDEF
        push_vec3(&mut b, [0.0, 10.0, -2.0]);
        push_vec3(&mut b, [0.0, 0.0, -1.0]);
        push_vec2(&mut b, [0.5, 0.5]);
        b.push(3u8); // SDEF
        b.push(1i8 as u8);
        b.push(2i8 as u8);
        b.extend_from_slice(&0.75f32.to_le_bytes());
        push_vec3(&mut b, [0.0, 10.0, -2.0]); // C
        push_vec3(&mut b, [0.0, 9.0, -2.0]); // R0
        push_vec3(&mut b, [0.0, 11.0, -2.0]); // R1
        b.extend_from_slice(&1.0f32.to_le_bytes());

        // v4: QDEF (PMX 2.1)
        push_vec3(&mut b, [1.0, 12.0, -1.5]);
        push_vec3(&mut b, [0.0, 0.0, -1.0]);
        push_vec2(&mut b, [0.75, 0.4]);
        b.push(4u8); // QDEF
        b.extend_from_slice(&[0i8 as u8, 1i8 as u8, 2i8 as u8, 3i8 as u8]);
        push_vec4(&mut b, [0.4, 0.3, 0.2, 0.1]);
        b.extend_from_slice(&1.0f32.to_le_bytes());

        // 2 triangles (6 indices): front-facing CW in LH (-Z normal): (0, 1, 2) and (0, 4, 3)
        b.extend_from_slice(&6i32.to_le_bytes());
        for idx in [0u16, 1, 2, 0, 4, 3] {
            b.extend_from_slice(&idx.to_le_bytes());
        }

        // 1 texture
        b.extend_from_slice(&1i32.to_le_bytes());
        push_str(&mut b, tex_rel, utf8);

        // 2 materials: 顔 (face, 3 indices) + スカート (fabric, 3 indices)
        b.extend_from_slice(&2i32.to_le_bytes());
        for (m_jp, m_en, tex_i) in [("顔", "Face", 0i8), ("スカート", "Skirt", -1i8)] {
            push_str(&mut b, m_jp, utf8);
            push_str(&mut b, m_en, utf8);
            push_vec4(&mut b, [1.0, 0.95, 0.92, 1.0]); // diffuse
            push_vec3(&mut b, [0.2, 0.2, 0.2]); // specular
            b.extend_from_slice(&16.0f32.to_le_bytes()); // spec power
            push_vec3(&mut b, [0.6, 0.55, 0.6]); // ambient
            b.push(0x01u8); // double-sided
            push_vec4(&mut b, [0.0, 0.0, 0.0, 1.0]); // edge color
            b.extend_from_slice(&1.0f32.to_le_bytes()); // edge size
            b.push(tex_i as u8); // diffuse tex
            b.push((-1i8) as u8); // sphere tex
            b.push(0u8); // sphere mode
            b.push(1u8); // shared toon flag
            b.push(0u8); // shared toon idx
            push_str(&mut b, "", utf8); // memo
            b.extend_from_slice(&3i32.to_le_bytes()); // face_vert_count
        }

        // 6 bones with intentional out-of-order parent (bone 0 '頭' has parent 2 '上半身'!)
        let bone_defs: [(&str, &str, [f32; 3], i8); 6] = [
            ("頭", "Head", [0.0, 18.0, 0.0], if cyclic_bones { 2 } else { 2 }),
            ("下半身", "Lower Body", [0.0, 10.0, 0.0], if cyclic_bones { 0 } else { -1 }),
            ("上半身", "Upper Body", [0.0, 13.0, 0.0], 1),
            ("左足", "Left Leg", [1.5, 9.5, 0.0], 1),
            ("右足", "Right Leg", [-1.5, 9.5, 0.0], 1),
            ("左ひざ", "Left Knee", [1.5, 5.0, 0.0], 3),
        ];
        b.extend_from_slice(&(bone_defs.len() as i32).to_le_bytes());
        for (bj, be, pos, par) in bone_defs {
            push_str(&mut b, bj, utf8);
            push_str(&mut b, be, utf8);
            push_vec3(&mut b, pos);
            b.push(par as u8);
            b.extend_from_slice(&0i32.to_le_bytes()); // layer
            b.extend_from_slice(&0x0000u16.to_le_bytes()); // flags (vec3 tail offset)
            push_vec3(&mut b, [0.0, 1.0, 0.0]);
        }

        // 2 morphs: 0 = Vertex morph "あ", 1 = Group morph "笑い" referencing morph 0 at 0.5x
        b.extend_from_slice(&2i32.to_le_bytes());
        push_str(&mut b, "あ", utf8);
        push_str(&mut b, "a", utf8);
        b.push(3u8); // panel mouth
        b.push(1u8); // vertex morph
        b.extend_from_slice(&1i32.to_le_bytes());
        b.extend_from_slice(&0u16.to_le_bytes());
        push_vec3(&mut b, [0.0, -0.5, -0.25]);

        push_str(&mut b, "笑い", utf8);
        push_str(&mut b, "smile", utf8);
        b.push(2u8);
        b.push(0u8); // group morph
        b.extend_from_slice(&1i32.to_le_bytes());
        b.push(0i8 as u8);
        b.extend_from_slice(&0.5f32.to_le_bytes());

        b
    }

    #[test]
    fn parses_pmx20_utf16le_and_pmx21_utf8_with_topological_bones_winding_and_morphs() {
        let dir = tempfile::tempdir().expect("tempdir");
        // Write a real 2x2 TGA diffuse texture to verify TGA decoding & relative resolution!
        let tex_dir = dir.path().join("tex");
        std::fs::create_dir_all(&tex_dir).expect("create tex dir");
        let img = image::RgbaImage::from_pixel(2, 2, image::Rgba([255, 200, 180, 255]));
        img.save(tex_dir.join("face.tga")).expect("save TGA");

        for (ver, utf8) in [(2.0f32, false), (2.1f32, true)] {
            let bytes = build_synthetic_pmx(ver, utf8, r"tex\FACE.TGA", false);
            let pmx_path = dir.path().join(if utf8 { "hero21.pmx" } else { "hero20.pmx" });
            std::fs::write(&pmx_path, &bytes).expect("write pmx");

            let actor = load_pmx_actor(&pmx_path).expect("load synthetic PMX");
            assert_eq!(actor.name, "TestPmxHero");
            assert_eq!(actor.submeshes.len(), 2);
            assert_eq!(actor.materials[0].surface_role, SurfaceRole::Face);
            assert!(
                actor.materials[0].albedo_tex.is_some(),
                "case-insensitive TGA texture must decode cleanly"
            );

            // Height 20 MMD units * 0.08 = 1.60 m
            let h = actor.bounds_max.y - actor.bounds_min.y;
            assert!((h - 1.60).abs() < 1e-4, "expected 1.60m height, got {h}");

            // Check flipped triangle winding yields +Z outward geometric normal matching RH front!
            let sm0 = &actor.submeshes[0];
            let p0 = sm0.base_positions[sm0.indices[0] as usize];
            let p1 = sm0.base_positions[sm0.indices[1] as usize];
            let p2 = sm0.base_positions[sm0.indices[2] as usize];
            let geo_n = (p1 - p0).cross(p2 - p0).normalize();
            assert!(
                geo_n.z > 0.99,
                "converted PMX front triangle must face +Z with CCW winding, got {geo_n:?}"
            );

            // Strict topological order: every parent index < child index!
            for (bi, bn) in actor.skeleton.bones.iter().enumerate() {
                if let Some(p) = bn.parent {
                    assert!(p < bi, "bone {bi} ({}) parent {p} must precede child", bn.name);
                }
            }

            // VRM humanoid mapping + VTuber expression aliases ("aa", "happy")
            let meta = actor.vrm_meta.as_ref().expect("VrmMeta populated");
            assert!(meta.humanoid_bones.contains_key("hips"));
            assert!(meta.humanoid_bones.contains_key("head"));
            assert!(meta.humanoid_bones.contains_key("leftUpperLeg"));
            assert!(meta.humanoid_bones.contains_key("rightUpperLeg"));
            assert!(meta.expressions.iter().any(|e| e.name == "aa"));
            assert!(meta.expressions.iter().any(|e| e.name == "happy"));

            // Verify morph delta Z-flip & scale: raw (0, -0.5, -0.25) -> RH (0, -0.04, +0.02)
            let m0 = &sm0.morph_targets[0];
            let d = m0.deltas[0].delta_pos;
            assert!((d.y + 0.04).abs() < 1e-5 && (d.z - 0.02).abs() < 1e-5);
        }
    }

    #[test]
    fn rejects_cyclic_bones_traversal_textures_and_truncated_or_oom_pmx() {
        let dir = tempfile::tempdir().expect("tempdir");

        // 1. Cyclic bone hierarchy must fail cleanly (no stack overflow / panic!)
        let cyclic = build_synthetic_pmx(2.0, true, "a.png", true);
        assert!(parse_pmx_bytes(&cyclic, Path::new("cyclic.pmx"), dir.path()).is_err());

        // 2. Path-traversal texture (`../secret.png`) must be silently ignored (never escape pmx_dir)
        assert!(resolve_pmx_texture_path(dir.path(), "../outside.png").is_none());
        assert!(resolve_pmx_texture_path(dir.path(), r"C:\Windows\win.ini").is_none());

        // 3. Truncated / bad magic / OOM vertex count must return Err cleanly
        assert!(parse_pmx_bytes(b"NOPE", Path::new("bad.pmx"), dir.path()).is_err());
        let mut oom = Vec::new();
        oom.extend_from_slice(b"PMX ");
        oom.extend_from_slice(&2.0f32.to_le_bytes());
        oom.push(8);
        oom.extend_from_slice(&[1, 0, 2, 1, 1, 1, 1, 1]);
        for _ in 0..4 {
            oom.extend_from_slice(&0i32.to_le_bytes());
        }
        oom.extend_from_slice(&(i32::MAX).to_le_bytes()); // OOM vertex bomb
        assert!(parse_pmx_bytes(&oom, Path::new("oom.pmx"), dir.path()).is_err());
    }
}

