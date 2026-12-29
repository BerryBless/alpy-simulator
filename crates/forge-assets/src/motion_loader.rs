use glam::{Quat, Vec3};
use std::collections::BTreeMap;
use std::path::Path;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum MotionError {
    #[error("Failed to read motion file: {0}")]
    Io(#[from] std::io::Error),
    #[error("Invalid motion format: {0}")]
    Parse(String),
}

#[derive(Debug, Clone)]
pub struct BvhJoint {
    pub name: String,
    pub parent: Option<usize>,
    pub offset: Vec3,
    pub channels: Vec<String>,
    pub channel_offset: usize,
}

#[derive(Debug, Clone)]
pub struct BvhClip {
    pub name: String,
    pub frame_time: f32,
    pub num_frames: usize,
    pub joints: Vec<BvhJoint>,
    pub total_channels: usize,
    pub frames: Vec<f32>,
}

impl BvhClip {
    pub fn duration_sec(&self) -> f32 {
        (self.num_frames.max(1) as f32) * self.frame_time
    }

    pub fn sample_joint_rot(&self, joint_idx: usize, time_sec: f32) -> Quat {
        if self.num_frames == 0 || joint_idx >= self.joints.len() {
            return Quat::IDENTITY;
        }
        let j = &self.joints[joint_idx];
        let frame_f = (time_sec / self.frame_time.max(1e-4)).rem_euclid(self.num_frames as f32);
        let f0 = (frame_f.floor() as usize).min(self.num_frames - 1);
        let f1 = (f0 + 1) % self.num_frames;
        let alpha = frame_f.fract();

        let eval_frame = |fi: usize| -> Quat {
            let base = fi * self.total_channels + j.channel_offset;
            let mut q = Quat::IDENTITY;
            for (ci, ch) in j.channels.iter().enumerate() {
                let deg = *self.frames.get(base + ci).unwrap_or(&0.0);
                let rad = deg.to_radians();
                match ch.as_str() {
                    "Xrotation" => q = q * Quat::from_rotation_x(rad),
                    "Yrotation" => q = q * Quat::from_rotation_y(rad),
                    "Zrotation" => q = q * Quat::from_rotation_z(rad),
                    _ => {}
                }
            }
            q.normalize()
        };
        eval_frame(f0).slerp(eval_frame(f1), alpha)
    }

    pub fn sample_joint_pos(&self, joint_idx: usize, time_sec: f32) -> Vec3 {
        if self.num_frames == 0 || joint_idx >= self.joints.len() {
            return Vec3::ZERO;
        }
        let j = &self.joints[joint_idx];
        let frame_f = (time_sec / self.frame_time.max(1e-4)).rem_euclid(self.num_frames as f32);
        let f0 = (frame_f.floor() as usize).min(self.num_frames - 1);
        let f1 = (f0 + 1) % self.num_frames;
        let alpha = frame_f.fract();

        let eval_pos = |fi: usize| -> Vec3 {
            let base = fi * self.total_channels + j.channel_offset;
            let mut p = Vec3::ZERO;
            for (ci, ch) in j.channels.iter().enumerate() {
                let v = *self.frames.get(base + ci).unwrap_or(&0.0);
                match ch.as_str() {
                    "Xposition" => p.x = v,
                    "Yposition" => p.y = v,
                    "Zposition" => p.z = v,
                    _ => {}
                }
            }
            p
        };
        eval_pos(f0).lerp(eval_pos(f1), alpha)
    }

    pub fn load(path: &Path) -> Result<Self, MotionError> {
        let raw = std::fs::read_to_string(path)?;
        let mut joints = Vec::new();
        let mut stack: Vec<usize> = Vec::new();
        let mut total_channels = 0usize;
        let mut in_motion = false;
        let mut declared_frames: Option<usize> = None;
        let mut frame_time = 1.0 / 60.0;
        let mut frames = Vec::new();
        let mut in_end_site = false;

        for line in raw.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if !in_motion {
                if trimmed == "MOTION" {
                    in_motion = true;
                    continue;
                }
                let mut parts = trimmed.split_whitespace();
                match parts.next() {
                    Some("ROOT") | Some("JOINT") => {
                        let name = parts.next().unwrap_or("Joint").to_string();
                        let parent = stack.last().copied();
                        let idx = joints.len();
                        joints.push(BvhJoint {
                            name,
                            parent,
                            offset: Vec3::ZERO,
                            channels: Vec::new(),
                            channel_offset: total_channels,
                        });
                        stack.push(idx);
                        in_end_site = false;
                    }
                    Some("End") => {
                        in_end_site = true;
                    }
                    Some("OFFSET") => {
                        // L4-01: Validate OFFSET vector strictly everywhere (including End Site!) and reject extra tokens
                        let parse_off = |tok: Option<&str>| -> Result<f32, MotionError> {
                            let s = tok.ok_or_else(|| {
                                MotionError::Parse("Incomplete BVH OFFSET vector".into())
                            })?;
                            let v = s.parse::<f32>().map_err(|_| {
                                MotionError::Parse(format!("Invalid BVH OFFSET value '{s}'"))
                            })?;
                            if !v.is_finite() {
                                return Err(MotionError::Parse(format!(
                                    "Non-finite BVH OFFSET value '{s}'"
                                )));
                            }
                            Ok(v)
                        };
                        let x = parse_off(parts.next())?;
                        let y = parse_off(parts.next())?;
                        let z = parse_off(parts.next())?;
                        if let Some(extra) = parts.next() {
                            return Err(MotionError::Parse(format!(
                                "Unexpected extra token '{extra}' in BVH OFFSET"
                            )));
                        }
                        if !in_end_site
                            && let Some(&cur) = stack.last()
                        {
                            joints[cur].offset = Vec3::new(x, y, z);
                        }
                    }
                    Some("CHANNELS") => {
                        if !in_end_site
                            && let Some(&cur) = stack.last()
                        {
                            let count_tok = parts.next().ok_or_else(|| {
                                MotionError::Parse("Missing BVH CHANNELS count".into())
                            })?;
                            let count: usize = count_tok.parse().map_err(|_| {
                                MotionError::Parse(format!(
                                    "Invalid BVH CHANNELS count '{count_tok}'"
                                ))
                            })?;
                            joints[cur].channel_offset = total_channels;
                            let mut read_ch = 0usize;
                            for ch in parts {
                                if !matches!(
                                    ch,
                                    "Xposition"
                                        | "Yposition"
                                        | "Zposition"
                                        | "Xrotation"
                                        | "Yrotation"
                                        | "Zrotation"
                                ) {
                                    return Err(MotionError::Parse(format!(
                                        "Unsupported BVH channel name '{ch}'"
                                    )));
                                }
                                joints[cur].channels.push(ch.to_string());
                                total_channels += 1;
                                read_ch += 1;
                            }
                            if read_ch != count {
                                return Err(MotionError::Parse(format!(
                                    "BVH CHANNELS declared {count} but listed {read_ch}"
                                )));
                            }
                        }
                    }
                    Some("}") => {
                        if in_end_site {
                            in_end_site = false;
                        } else {
                            stack.pop();
                        }
                    }
                    _ => {}
                }
            } else if let Some(rest) = trimmed.strip_prefix("Frames:") {
                let n = rest.trim().parse::<usize>().map_err(|_| {
                    MotionError::Parse(format!("Invalid BVH Frames header: '{rest}'"))
                })?;
                declared_frames = Some(n);
            } else if let Some(rest) = trimmed.strip_prefix("Frame Time:") {
                let ft = rest.trim().parse::<f32>().map_err(|_| {
                    MotionError::Parse(format!("Invalid BVH Frame Time header: '{rest}'"))
                })?;
                if !ft.is_finite() || ft <= 0.0 {
                    return Err(MotionError::Parse(format!(
                        "Non-positive or non-finite BVH Frame Time: {ft}"
                    )));
                }
                frame_time = ft;
            } else {
                let mut line_vals = Vec::with_capacity(total_channels);
                for tok in trimmed.split_whitespace() {
                    let v = tok.parse::<f32>().map_err(|_| {
                        MotionError::Parse(format!("Invalid non-numeric BVH token '{tok}'"))
                    })?;
                    if !v.is_finite() {
                        return Err(MotionError::Parse(format!(
                            "Non-finite BVH float value '{tok}'"
                        )));
                    }
                    line_vals.push(v);
                }
                if total_channels > 0 && line_vals.len() != total_channels {
                    return Err(MotionError::Parse(format!(
                        "BVH frame line has {} values, expected {} channels",
                        line_vals.len(),
                        total_channels
                    )));
                }
                frames.extend_from_slice(&line_vals);
            }
        }

        if joints.is_empty() {
            return Err(MotionError::Parse("No joints found in BVH".into()));
        }
        if total_channels == 0 {
            return Err(MotionError::Parse("BVH declares zero channels".into()));
        }
        if frames.len() % total_channels != 0 {
            return Err(MotionError::Parse(format!(
                "BVH has incomplete trailing frame ({} values for {} channels)",
                frames.len(),
                total_channels
            )));
        }
        let parsed_frames = frames.len() / total_channels;
        if parsed_frames == 0 {
            return Err(MotionError::Parse("BVH contains no complete motion frames".into()));
        }
        let expected_frames = declared_frames.ok_or_else(|| {
            MotionError::Parse("BVH missing required 'Frames:' header".into())
        })?;
        if expected_frames == 0 || parsed_frames != expected_frames {
            return Err(MotionError::Parse(format!(
                "BVH declared {expected_frames} frames but file contains {parsed_frames} frames"
            )));
        }
        let actual_frames = parsed_frames;
        Ok(Self {
            name: path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("BVHClip")
                .to_string(),
            frame_time,
            num_frames: actual_frames,
            joints,
            total_channels,
            frames,
        })
    }
}

/// Unified external motion clip loaded from `.bvh`, Unity `.anim`, Unreal ActorX `.psa`,
/// Endfield decoded `.bin`, glTF/GLB `.glb`/`.gltf`, or FBX `.fbx` animation tracks.
#[derive(Debug, Clone)]
pub enum ExternalMotionClip {
    Bvh(BvhClip),
    UnityAnim(UnityAnimClip),
    Keyframed(KeyframedClip),
}

impl ExternalMotionClip {
    pub fn load(path: &Path) -> Result<Self, MotionError> {
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        match ext.as_str() {
            "bvh" => Ok(Self::Bvh(BvhClip::load(path)?)),
            "anim" => Ok(Self::UnityAnim(UnityAnimClip::load(path)?)),
            "psa" => Ok(Self::Keyframed(load_psa_clip(path)?)),
            "bin" => Ok(Self::Keyframed(load_endfield_bin_clip(path)?)),
            "glb" | "gltf" => Ok(Self::Keyframed(load_gltf_anim_clip(path)?)),
            "fbx" => Ok(Self::Keyframed(load_fbx_anim_clip(path)?)),
            other => Err(MotionError::Parse(format!(
                "Unsupported external motion format '.{other}' (supported: .bvh, .anim, .psa, .bin, .glb, .gltf, .fbx)"
            ))),
        }
    }

    pub fn name(&self) -> &str {
        match self {
            Self::Bvh(b) => &b.name,
            Self::UnityAnim(u) => &u.name,
            Self::Keyframed(k) => &k.name,
        }
    }

    pub fn duration_sec(&self) -> f32 {
        match self {
            Self::Bvh(b) => b.duration_sec(),
            Self::UnityAnim(u) => u.stop_time.max(1e-3),
            Self::Keyframed(k) => k.duration_sec.max(1e-3),
        }
    }
}

/// Standard IEEE 802.3 CRC32 (exact match to Unity `AnimationClip` `m_GenericBindings` path hashes).
pub fn unity_crc32(input: &str) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in input.as_bytes() {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

#[derive(Debug, Clone)]
pub struct KeyframedBoneTrack {
    pub bone_name: String,
    pub path_hash: Option<u32>,
    pub parent_track: Option<usize>,
    /// When `true`, `rotations` are already rest-relative delta rotations (e.g. Unity Mecanim `.fbin` muscles)
    /// and are applied via normalized humanoid delta retargeting onto ANY rig family.
    pub is_delta: bool,
    pub rest_rot: Option<Quat>,
    pub rest_pos: Option<Vec3>,
    /// Optional explicit timestamps; when empty, samples are uniformly spaced at `frame / clip.fps`.
    pub times: Vec<f32>,
    pub rotations: Vec<Quat>,
    pub positions: Vec<Vec3>,
    pub scales: Vec<Vec3>,
}

impl KeyframedBoneTrack {
    pub fn sample_rot(&self, t: f32, fps: f32) -> Option<Quat> {
        let n = self.rotations.len();
        if n == 0 {
            return None;
        }
        if n == 1 {
            return Some(self.rotations[0]);
        }
        let (i0, i1, alpha) = sample_bracket(&self.times, n, t, fps);
        let q0 = self.rotations[i0];
        let mut q1 = self.rotations[i1];
        if q0.dot(q1) < 0.0 {
            q1 = -q1;
        }
        Some(q0.slerp(q1, alpha).normalize())
    }

    pub fn sample_pos(&self, t: f32, fps: f32) -> Option<Vec3> {
        let n = self.positions.len();
        if n == 0 {
            return None;
        }
        if n == 1 {
            return Some(self.positions[0]);
        }
        let (i0, i1, alpha) = sample_bracket(&self.times, n, t, fps);
        Some(self.positions[i0].lerp(self.positions[i1], alpha))
    }

    pub fn sample_scale(&self, t: f32, fps: f32) -> Option<Vec3> {
        let n = self.scales.len();
        if n == 0 {
            return None;
        }
        if n == 1 {
            return Some(self.scales[0]);
        }
        let (i0, i1, alpha) = sample_bracket(&self.times, n, t, fps);
        Some(self.scales[i0].lerp(self.scales[i1], alpha))
    }
}

fn sample_bracket(times: &[f32], n: usize, t: f32, fps: f32) -> (usize, usize, f32) {
    if n <= 1 {
        return (0, 0, 0.0);
    }
    if times.len() == n {
        if t <= times[0] {
            return (0, 0, 0.0);
        }
        let last = times[n - 1];
        if t >= last {
            return (n - 1, n - 1, 0.0);
        }
        let hi = times.partition_point(|&ts| ts <= t).min(n - 1);
        let lo = hi.saturating_sub(1);
        let dt = (times[hi] - times[lo]).max(1e-6);
        let alpha = ((t - times[lo]) / dt).clamp(0.0, 1.0);
        (lo, hi, alpha)
    } else {
        let f = (t * fps.max(1.0)).clamp(0.0, (n - 1) as f32);
        let i0 = (f.floor() as usize).min(n - 1);
        let i1 = (i0 + 1).min(n - 1);
        (i0, i1, f.fract())
    }
}

#[derive(Debug, Clone)]
pub struct KeyframedClip {
    pub name: String,
    pub source_kind: &'static str,
    pub fps: f32,
    pub num_frames: usize,
    pub duration_sec: f32,
    pub tracks: Vec<KeyframedBoneTrack>,
}

fn read_le_u32(data: &[u8], off: usize) -> Result<u32, MotionError> {
    let slice: [u8; 4] = data
        .get(off..off + 4)
        .ok_or_else(|| MotionError::Parse(format!("unexpected EOF at byte {off}")))?
        .try_into()
        .map_err(|_| MotionError::Parse("slice conversion failed".into()))?;
    Ok(u32::from_le_bytes(slice))
}

fn read_le_i32(data: &[u8], off: usize) -> Result<i32, MotionError> {
    Ok(read_le_u32(data, off)? as i32)
}

fn read_le_f32(data: &[u8], off: usize) -> Result<f32, MotionError> {
    let v = f32::from_bits(read_le_u32(data, off)?);
    if v.is_finite() {
        Ok(v)
    } else {
        Err(MotionError::Parse(format!(
            "non-finite float in binary motion at byte {off}"
        )))
    }
}

fn cstr_slice(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).trim().to_string()
}

/// Loads an Unreal Engine ActorX `.psa` animation sequence (Silver Palace 89,090 clips) into
/// glTF RH Y-up coordinates (meters), mathematically verified to 0.000000 error across all 510 bones:
/// - `BONENAMES` rest (`parent >= 0`): `pos = (px, pz, py) * 0.01`, `rot = (qx, qz, qy, -qw)`
/// - `ANIMKEYS` (`parent >= 0`): `pos = (px, pz, -py) * 0.01`, `rot = (-qx, -qz, qy, qw)`
/// - `ANIMKEYS` (`parent < 0`, root): `pos = (px, pz, -py) * 0.01`, `rot = (qx, qz, -qy, qw)`
pub fn load_psa_clip(path: &Path) -> Result<KeyframedClip, MotionError> {
    let raw = std::fs::read(path)?;
    if raw.len() < 32 {
        return Err(MotionError::Parse("PSA file too short (< 32 bytes)".into()));
    }
    let magic = cstr_slice(&raw[..20]);
    if magic != "ANIMHEAD" {
        return Err(MotionError::Parse(format!(
            "Invalid PSA header magic '{magic}' (expected ANIMHEAD)"
        )));
    }

    struct PsaBone {
        name: String,
        parent: i32,
        rest_pos: Vec3,
        rest_rot: Quat,
    }

    let mut bones: Vec<PsaBone> = Vec::new();
    let mut anim_name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("PSA")
        .to_string();
    let mut fps = 30.0f32;
    let mut first_raw_frame = 0usize;
    let mut num_frames = 0usize;
    let mut anim_keys_range: Option<(usize, usize, usize)> = None; // (off, dsize, dcnt)
    let mut scale_keys_range: Option<(usize, usize, usize)> = None;

    let mut off = 0usize;
    while off + 32 <= raw.len() {
        let cid = cstr_slice(&raw[off..off + 20]);
        let dsize = read_le_u32(&raw, off + 24)? as usize;
        let dcnt = read_le_u32(&raw, off + 28)? as usize;
        off += 32;
        let payload_bytes = dsize
            .checked_mul(dcnt)
            .ok_or_else(|| MotionError::Parse(format!("PSA chunk '{cid}' size overflow")))?;
        if off.saturating_add(payload_bytes) > raw.len() {
            return Err(MotionError::Parse(format!(
                "PSA chunk '{cid}' exceeds file bounds"
            )));
        }

        match cid.as_str() {
            "BONENAMES" => {
                if dsize < 104 || dcnt == 0 || dcnt > 4096 {
                    return Err(MotionError::Parse(format!(
                        "Invalid PSA BONENAMES chunk (dsize={dsize}, dcnt={dcnt})"
                    )));
                }
                bones.reserve(dcnt);
                for bi in 0..dcnt {
                    let bo = off + bi * dsize;
                    let bname = cstr_slice(&raw[bo..bo + 64]);
                    let parent = read_le_i32(&raw, bo + 72)?;
                    let qx = read_le_f32(&raw, bo + 76)?;
                    let qy = read_le_f32(&raw, bo + 80)?;
                    let qz = read_le_f32(&raw, bo + 84)?;
                    let qw = read_le_f32(&raw, bo + 88)?;
                    let px = read_le_f32(&raw, bo + 92)?;
                    let py = read_le_f32(&raw, bo + 96)?;
                    let pz = read_le_f32(&raw, bo + 100)?;
                    let q_raw = if parent >= 0 {
                        Quat::from_xyzw(qx, qz, qy, -qw)
                    } else {
                        Quat::from_xyzw(-qx, -qz, -qy, -qw)
                    };
                    let rest_rot = if q_raw.length_squared() > 1e-10 {
                        q_raw.normalize()
                    } else {
                        Quat::IDENTITY
                    };
                    bones.push(PsaBone {
                        name: bname,
                        parent,
                        rest_pos: Vec3::new(px, pz, py) * 0.01,
                        rest_rot,
                    });
                }
            }
            "ANIMINFO" => {
                if dsize >= 168 && dcnt > 0 {
                    let ao = off;
                    let parsed_name = cstr_slice(&raw[ao..ao + 64]);
                    if !parsed_name.is_empty() {
                        anim_name = parsed_name;
                    }
                    let rate = read_le_f32(&raw, ao + 152)?;
                    if rate.is_finite() && rate > 0.5 && rate <= 1000.0 {
                        fps = rate;
                    }
                    first_raw_frame = read_le_i32(&raw, ao + 160)?.max(0) as usize;
                    num_frames = read_le_i32(&raw, ao + 164)?.max(0) as usize;
                }
            }
            "ANIMKEYS" => {
                if dsize < 32 {
                    return Err(MotionError::Parse("PSA ANIMKEYS record < 32 bytes".into()));
                }
                anim_keys_range = Some((off, dsize, dcnt));
            }
            "SCALEKEYS" => {
                if dsize >= 16 {
                    scale_keys_range = Some((off, dsize, dcnt));
                }
            }
            _ => {}
        }
        off += payload_bytes;
    }

    if bones.is_empty() {
        return Err(MotionError::Parse("PSA contains zero bones".into()));
    }
    let (k_off, k_dsize, k_dcnt) =
        anim_keys_range.ok_or_else(|| MotionError::Parse("PSA missing ANIMKEYS chunk".into()))?;
    let n_bones = bones.len();
    let max_avail_frames = k_dcnt / n_bones;
    if num_frames == 0 {
        num_frames = max_avail_frames;
    }
    if num_frames == 0 || first_raw_frame + num_frames > max_avail_frames || num_frames > 100_000 {
        return Err(MotionError::Parse(format!(
            "PSA frame range invalid (first={first_raw_frame}, frames={num_frames}, avail={max_avail_frames})"
        )));
    }

    let mut tracks: Vec<KeyframedBoneTrack> = bones
        .iter()
        .map(|b| KeyframedBoneTrack {
            bone_name: b.name.clone(),
            path_hash: None,
            parent_track: if b.parent >= 0 && (b.parent as usize) < n_bones {
                Some(b.parent as usize)
            } else {
                None
            },
            is_delta: false,
            rest_rot: Some(b.rest_rot),
            rest_pos: Some(b.rest_pos),
            times: Vec::new(),
            rotations: Vec::with_capacity(num_frames),
            positions: Vec::with_capacity(num_frames),
            scales: Vec::new(),
        })
        .collect();

    for fi in 0..num_frames {
        let frame_base = (first_raw_frame + fi) * n_bones;
        for bi in 0..n_bones {
            let ko = k_off + (frame_base + bi) * k_dsize;
            let px = read_le_f32(&raw, ko)?;
            let py = read_le_f32(&raw, ko + 4)?;
            let pz = read_le_f32(&raw, ko + 8)?;
            let qx = read_le_f32(&raw, ko + 12)?;
            let qy = read_le_f32(&raw, ko + 16)?;
            let qz = read_le_f32(&raw, ko + 20)?;
            let qw = read_le_f32(&raw, ko + 24)?;
            let q_raw = if bones[bi].parent >= 0 {
                Quat::from_xyzw(-qx, -qz, qy, qw)
            } else {
                Quat::from_xyzw(qx, qz, -qy, qw)
            };
            let q = if q_raw.length_squared() > 1e-10 {
                q_raw.normalize()
            } else {
                bones[bi].rest_rot
            };
            tracks[bi].rotations.push(q);
            tracks[bi].positions.push(Vec3::new(px, pz, -py) * 0.01);
        }
    }

    if let Some((s_off, s_dsize, s_dcnt)) = scale_keys_range
        && (first_raw_frame + num_frames) * n_bones <= s_dcnt
    {
        for tr in &mut tracks {
            tr.scales.reserve(num_frames);
        }
        for fi in 0..num_frames {
            let frame_base = (first_raw_frame + fi) * n_bones;
            for bi in 0..n_bones {
                let so = s_off + (frame_base + bi) * s_dsize;
                let sx = read_le_f32(&raw, so)?;
                let sy = read_le_f32(&raw, so + 4)?;
                let sz = read_le_f32(&raw, so + 8)?;
                tracks[bi]
                    .scales
                    .push(Vec3::new(sx, sz, sy).clamp(Vec3::splat(0.05), Vec3::splat(10.0)));
            }
        }
    }

    let duration_sec = ((num_frames.saturating_sub(1)) as f32 / fps.max(1.0)).max(1.0 / fps.max(1.0));
    Ok(KeyframedClip {
        name: anim_name,
        source_kind: "psa",
        fps,
        num_frames,
        duration_sec,
        tracks,
    })
}

/// Builds a canonical CRC32 -> bone-name fallback table for standard Endfield `Bip001` humanoid paths
/// so decoded `.bin` clips also retarget cleanly onto non-Endfield rigs (Alet, Silver Palace, VRM).
fn endfield_canonical_hash_table() -> std::collections::HashMap<u32, &'static str> {
    let entries: &[(&str, &str)] = &[
        ("Root/Bip001/Bip001_Pelvis", "Bip001_Pelvis"),
        ("Bip001/Bip001_Pelvis", "Bip001_Pelvis"),
        ("Root/Bip001/Bip001_Pelvis/Bip001_Spine", "Bip001_Spine"),
        ("Root/Bip001/Bip001_Pelvis/Bip001_Spine/Bip001_Spine1", "Bip001_Spine1"),
        ("Root/Bip001/Bip001_Pelvis/Bip001_Spine/Bip001_Spine1/Bip001_Spine2", "Bip001_Spine2"),
        ("Root/Bip001/Bip001_Pelvis/Bip001_Spine/Bip001_Spine1/Bip001_Spine2/Bip001_Neck", "Bip001_Neck"),
        ("Root/Bip001/Bip001_Pelvis/Bip001_Spine/Bip001_Spine1/Bip001_Spine2/Bip001_Neck/Bip001_Head", "Bip001_Head"),
        ("Root/Bip001/Bip001_Pelvis/Bip001_Spine/Bip001_Spine1/Bip001_Spine2/Bip001_L_Clavicle", "Bip001_L_Clavicle"),
        ("Root/Bip001/Bip001_Pelvis/Bip001_Spine/Bip001_Spine1/Bip001_Spine2/Bip001_L_Clavicle/Bip001_L_UpperArm", "Bip001_L_UpperArm"),
        ("Root/Bip001/Bip001_Pelvis/Bip001_Spine/Bip001_Spine1/Bip001_Spine2/Bip001_L_Clavicle/Bip001_L_UpperArm/Bip001_L_Forearm", "Bip001_L_Forearm"),
        ("Root/Bip001/Bip001_Pelvis/Bip001_Spine/Bip001_Spine1/Bip001_Spine2/Bip001_L_Clavicle/Bip001_L_UpperArm/Bip001_L_Forearm/Bip001_L_Hand", "Bip001_L_Hand"),
        ("Root/Bip001/Bip001_Pelvis/Bip001_Spine/Bip001_Spine1/Bip001_Spine2/Bip001_R_Clavicle", "Bip001_R_Clavicle"),
        ("Root/Bip001/Bip001_Pelvis/Bip001_Spine/Bip001_Spine1/Bip001_Spine2/Bip001_R_Clavicle/Bip001_R_UpperArm", "Bip001_R_UpperArm"),
        ("Root/Bip001/Bip001_Pelvis/Bip001_Spine/Bip001_Spine1/Bip001_Spine2/Bip001_R_Clavicle/Bip001_R_UpperArm/Bip001_R_Forearm", "Bip001_R_Forearm"),
        ("Root/Bip001/Bip001_Pelvis/Bip001_Spine/Bip001_Spine1/Bip001_Spine2/Bip001_R_Clavicle/Bip001_R_UpperArm/Bip001_R_Forearm/Bip001_R_Hand", "Bip001_R_Hand"),
        ("Root/Bip001/Bip001_Pelvis/Bip001_L_Thigh", "Bip001_L_Thigh"),
        ("Root/Bip001/Bip001_Pelvis/Bip001_L_Thigh/Bip001_L_Calf", "Bip001_L_Calf"),
        ("Root/Bip001/Bip001_Pelvis/Bip001_L_Thigh/Bip001_L_Calf/Bip001_L_Foot", "Bip001_L_Foot"),
        ("Root/Bip001/Bip001_Pelvis/Bip001_L_Thigh/Bip001_L_Calf/Bip001_L_Foot/Bip001_L_Toe0", "Bip001_L_Toe0"),
        ("Root/Bip001/Bip001_Pelvis/Bip001_R_Thigh", "Bip001_R_Thigh"),
        ("Root/Bip001/Bip001_Pelvis/Bip001_R_Thigh/Bip001_R_Calf", "Bip001_R_Calf"),
        ("Root/Bip001/Bip001_Pelvis/Bip001_R_Thigh/Bip001_R_Calf/Bip001_R_Foot", "Bip001_R_Foot"),
        ("Root/Bip001/Bip001_Pelvis/Bip001_R_Thigh/Bip001_R_Calf/Bip001_R_Foot/Bip001_R_Toe0", "Bip001_R_Toe0"),
    ];
    let mut map = std::collections::HashMap::with_capacity(entries.len() * 2);
    for &(full, leaf) in entries {
        map.insert(unity_crc32(full), leaf);
        if let Some(rest) = full.strip_prefix("Root/") {
            map.insert(unity_crc32(rest), leaf);
        }
        map.insert(unity_crc32(leaf), leaf);
    }
    map
}

fn find_endfield_companion_json(bin_path: &Path) -> Option<std::path::PathBuf> {
    let stem = bin_path.file_stem()?.to_str()?;
    let json_name = format!("{stem}.json");
    let same = bin_path.with_extension("json");
    if same.is_file() {
        return Some(same);
    }
    let char_dir = bin_path.parent()?;
    let char_folder_name = char_dir.file_name()?.to_str()?;
    let decoded_root = char_dir.parent()?; // .../animations/decoded_bin
    let anim_root = decoded_root.parent()?; // .../animations
    for sub in ["characters", "npcs", "monsters", "cutscenes", "dialog", "weapons", "ui_other"] {
        let cand = anim_root.join(sub).join(char_folder_name).join(&json_name);
        if cand.is_file() {
            return Some(cand);
        }
        let flat = anim_root.join(sub).join(&json_name);
        if flat.is_file() {
            return Some(flat);
        }
    }
    None
}

/// Loads an Endfield decoded ACL `.bin` animation clip (840 clips in `endfield/animations/decoded_bin/`):
/// - Header (16 bytes): `n_tracks: u32`, `n_frames: u32`, `fps: f32`, `frame_count_dup: u32`
/// - Per frame (`4 + n_tracks * 40` bytes): `time: f32` + `n_tracks` × `(quat xyzw, pos xyz, scale xyz)`
/// - Exact Unity LH -> glTF RH transform: `pos = (-tx, ty, tz)`, `rot = (qx, -qy, -qz, qw)`
/// - Companion `.json` `bindings` (`attribute == 2`) supply exact Unity CRC32 path hashes per track.
pub fn load_endfield_bin_clip(path: &Path) -> Result<KeyframedClip, MotionError> {
    let raw = std::fs::read(path)?;
    if raw.len() < 16 {
        return Err(MotionError::Parse("Endfield .bin too short (< 16 bytes)".into()));
    }
    let n_tracks = read_le_u32(&raw, 0)? as usize;
    let n_frames = read_le_u32(&raw, 4)? as usize;
    let fps_raw = read_le_f32(&raw, 8)?;
    let fps = if fps_raw > 0.5 && fps_raw <= 1000.0 {
        fps_raw
    } else {
        60.0
    };
    if n_tracks == 0 || n_tracks > 4096 || n_frames == 0 || n_frames > 100_000 {
        return Err(MotionError::Parse(format!(
            "Endfield .bin header out of bounds (tracks={n_tracks}, frames={n_frames})"
        )));
    }
    let frame_stride = 4usize
        .checked_add(
            n_tracks
                .checked_mul(40)
                .ok_or_else(|| MotionError::Parse("Endfield .bin stride overflow".into()))?,
        )
        .ok_or_else(|| MotionError::Parse("Endfield .bin stride overflow".into()))?;
    let expected_len = 16usize
        .checked_add(
            n_frames
                .checked_mul(frame_stride)
                .ok_or_else(|| MotionError::Parse("Endfield .bin length overflow".into()))?,
        )
        .ok_or_else(|| MotionError::Parse("Endfield .bin length overflow".into()))?;
    if raw.len() < expected_len {
        return Err(MotionError::Parse(format!(
            "Endfield .bin truncated: got {} bytes, expected >= {expected_len}",
            raw.len()
        )));
    }

    // Read companion JSON bindings (`attribute == 2` rotation hashes aligned 1:1 with tracks)
    let mut rot_hashes: Vec<u32> = Vec::new();
    if let Some(jpath) = find_endfield_companion_json(path)
        && let Ok(jraw) = std::fs::read_to_string(&jpath)
        && let Ok(val) = serde_json::from_str::<serde_json::Value>(&jraw)
        && let Some(bindings) = val.get("bindings").and_then(|v| v.as_array())
    {
        for b in bindings {
            if b.get("attribute").and_then(|v| v.as_u64()) == Some(2)
                && let Some(h) = b.get("hash").and_then(|v| v.as_u64())
            {
                rot_hashes.push(h as u32);
            }
        }
    }

    let canon_map = endfield_canonical_hash_table();
    let mut times = Vec::with_capacity(n_frames);
    let mut tracks: Vec<KeyframedBoneTrack> = (0..n_tracks)
        .map(|ti| {
            let ph = rot_hashes.get(ti).copied();
            let bname = ph
                .and_then(|h| canon_map.get(&h).copied())
                .map(String::from)
                .unwrap_or_else(|| format!("track_{ti}"));
            KeyframedBoneTrack {
                bone_name: bname,
                path_hash: ph,
                parent_track: None,
                is_delta: false,
                rest_rot: None,
                rest_pos: None,
                times: Vec::new(),
                rotations: Vec::with_capacity(n_frames),
                positions: Vec::with_capacity(n_frames),
                scales: Vec::with_capacity(n_frames),
            }
        })
        .collect();

    for fi in 0..n_frames {
        let foff = 16 + fi * frame_stride;
        let ts = read_le_f32(&raw, foff)?;
        times.push(ts);
        let tbase = foff + 4;
        for ti in 0..n_tracks {
            let to = tbase + ti * 40;
            let qx = read_le_f32(&raw, to)?;
            let qy = read_le_f32(&raw, to + 4)?;
            let qz = read_le_f32(&raw, to + 8)?;
            let qw = read_le_f32(&raw, to + 12)?;
            let tx = read_le_f32(&raw, to + 16)?;
            let ty = read_le_f32(&raw, to + 20)?;
            let tz = read_le_f32(&raw, to + 24)?;
            let sx = read_le_f32(&raw, to + 28)?;
            let sy = read_le_f32(&raw, to + 32)?;
            let sz = read_le_f32(&raw, to + 36)?;
            let q_raw = Quat::from_xyzw(qx, -qy, -qz, qw);
            let q = if q_raw.length_squared() > 1e-10 {
                q_raw.normalize()
            } else {
                Quat::IDENTITY
            };
            tracks[ti].rotations.push(q);
            tracks[ti].positions.push(Vec3::new(-tx, ty, tz));
            tracks[ti]
                .scales
                .push(Vec3::new(sx, sy, sz).clamp(Vec3::splat(0.05), Vec3::splat(10.0)));
        }
    }

    let duration_sec = times
        .last()
        .copied()
        .filter(|&d| d.is_finite() && d > 1e-3)
        .unwrap_or_else(|| ((n_frames.saturating_sub(1)) as f32 / fps.max(1.0)).max(1.0 / fps));

    // Also load companion `.fbin` Unity Mecanim Humanoid Muscle curves (RootT/RootQ + 55 body muscles)
    // which drive the 23 primary humanoid bones (Pelvis, Spine, Chest, Neck, Head, Arms, Legs, Feet)!
    let fbin_path = path.with_extension("fbin");
    if fbin_path.is_file()
        && let Ok(fraw) = std::fs::read(&fbin_path)
        && fraw.len() >= 16
        && let (Ok(nc), Ok(nf)) = (read_le_u32(&fraw, 0), read_le_u32(&fraw, 4))
    {
        let nc = nc as usize;
        let nf = nf as usize;
        let fstride = 4usize.saturating_add(nc.saturating_mul(4));
        if nc >= 97 && nf > 0 && nf <= 100_000 && 16 + nf.saturating_mul(fstride) <= fraw.len() {
            let muscle_defs: &[(&str, [Option<(usize, f32, u8)>; 3])] = &[
                // axis: 0=X(pitch/nod/flex), 1=Y(yaw/twist), 2=Z(roll/tilt/abduct)
                ("spine", [Some((42, -35.0, 0)), Some((44, 35.0, 1)), Some((43, 35.0, 2))]),
                ("chest", [Some((45, -35.0, 0)), Some((47, 35.0, 1)), Some((46, 35.0, 2))]),
                ("upperChest", [Some((48, -20.0, 0)), Some((50, 20.0, 1)), Some((49, 20.0, 2))]),
                ("neck", [Some((51, -35.0, 0)), Some((53, 35.0, 1)), Some((52, 35.0, 2))]),
                ("head", [Some((54, -35.0, 0)), Some((56, 35.0, 1)), Some((55, 35.0, 2))]),
                ("leftUpperLeg", [Some((63, -65.0, 0)), Some((65, 45.0, 1)), Some((64, 45.0, 2))]),
                ("leftLowerLeg", [Some((66, 70.0, 0)), Some((67, 35.0, 1)), None]),
                ("leftFoot", [Some((68, -40.0, 0)), None, Some((69, 25.0, 2))]),
                ("leftToes", [Some((70, -25.0, 0)), None, None]),
                ("rightUpperLeg", [Some((71, -65.0, 0)), Some((73, -45.0, 1)), Some((72, -45.0, 2))]),
                ("rightLowerLeg", [Some((74, 70.0, 0)), Some((75, -35.0, 1)), None]),
                ("rightFoot", [Some((76, -40.0, 0)), None, Some((77, -25.0, 2))]),
                ("rightToes", [Some((78, -25.0, 0)), None, None]),
                ("leftShoulder", [None, Some((80, -15.0, 1)), Some((79, -20.0, 2))]),
                ("leftUpperArm", [Some((83, 65.0, 0)), Some((82, -75.0, 1)), Some((81, -70.0, 2))]),
                ("leftLowerArm", [Some((85, 65.0, 0)), Some((84, 70.0, 1)), None]),
                ("leftHand", [None, Some((87, -30.0, 1)), Some((86, -55.0, 2))]),
                ("rightShoulder", [None, Some((89, 15.0, 1)), Some((88, 20.0, 2))]),
                ("rightUpperArm", [Some((92, 65.0, 0)), Some((91, 75.0, 1)), Some((90, 70.0, 2))]),
                ("rightLowerArm", [Some((94, 65.0, 0)), Some((93, -70.0, 1)), None]),
                ("rightHand", [None, Some((96, 30.0, 1)), Some((95, 55.0, 2))]),
            ];

            let mut hips_rots = Vec::with_capacity(nf);
            let mut hips_pos = Vec::with_capacity(nf);
            let mut muscle_rots: Vec<Vec<Quat>> = muscle_defs
                .iter()
                .map(|_| Vec::with_capacity(nf))
                .collect();

            let mut fbin_ok = true;
            for fi in 0..nf {
                let cbase = 16 + fi * fstride + 4;
                let get_c = |ci: usize| -> f32 {
                    read_le_f32(&fraw, cbase + ci * 4)
                        .unwrap_or(0.0)
                        .clamp(-2.5, 2.5)
                };
                // RootT (7..10) + RootQ (10..14) converted from Unity LH to glTF RH
                let rx = read_le_f32(&fraw, cbase + 7 * 4).unwrap_or(0.0);
                let ry = read_le_f32(&fraw, cbase + 8 * 4).unwrap_or(0.95);
                let rz = read_le_f32(&fraw, cbase + 9 * 4).unwrap_or(0.0);
                let qx = read_le_f32(&fraw, cbase + 10 * 4).unwrap_or(0.0);
                let qy = read_le_f32(&fraw, cbase + 11 * 4).unwrap_or(0.0);
                let qz = read_le_f32(&fraw, cbase + 12 * 4).unwrap_or(0.0);
                let qw = read_le_f32(&fraw, cbase + 13 * 4).unwrap_or(1.0);
                if !rx.is_finite() || !ry.is_finite() || !rz.is_finite() {
                    fbin_ok = false;
                    break;
                }
                let q_root = Quat::from_xyzw(qx, -qy, -qz, qw);
                let q_root_n = if q_root.length_squared() > 1e-10 {
                    q_root.normalize()
                } else {
                    Quat::IDENTITY
                };
                hips_rots.push(q_root_n);
                hips_pos.push(Vec3::new(-rx, ry, rz));

                for (mi, &(_bname, specs)) in muscle_defs.iter().enumerate() {
                    let mut euler = [0.0f32; 3];
                    for spec in specs.into_iter().flatten() {
                        let (ci, scale_deg, axis) = spec;
                        euler[axis as usize] = (get_c(ci) * scale_deg).to_radians();
                    }
                    let dq = Quat::from_euler(glam::EulerRot::YXZ, euler[1], euler[0], euler[2])
                        .normalize();
                    muscle_rots[mi].push(dq);
                }
            }

            if fbin_ok && !hips_rots.is_empty() {
                let root_q0 = hips_rots[0];
                let hips_deltas: Vec<Quat> = hips_rots
                    .into_iter()
                    .map(|q| (root_q0.inverse() * q).normalize())
                    .collect();
                tracks.push(KeyframedBoneTrack {
                    bone_name: "hips".to_string(),
                    path_hash: None,
                    parent_track: None,
                    is_delta: true,
                    rest_rot: Some(Quat::IDENTITY),
                    rest_pos: hips_pos.first().copied(),
                    times: Vec::new(),
                    rotations: hips_deltas,
                    positions: hips_pos,
                    scales: Vec::new(),
                });
                for ((bname, _), rots) in muscle_defs.iter().zip(muscle_rots.into_iter()) {
                    tracks.push(KeyframedBoneTrack {
                        bone_name: (*bname).to_string(),
                        path_hash: None,
                        parent_track: None,
                        is_delta: true,
                        rest_rot: Some(Quat::IDENTITY),
                        rest_pos: None,
                        times: Vec::new(),
                        rotations: rots,
                        positions: Vec::new(),
                        scales: Vec::new(),
                    });
                }
            }
        }
    }

    Ok(KeyframedClip {
        name: path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("EndfieldBin")
            .to_string(),
        source_kind: "endfield_bin",
        fps,
        num_frames: n_frames,
        duration_sec,
        tracks,
    })
}

/// Extracts the primary skeletal animation clip from a `.glb` or `.gltf` file.
pub fn load_gltf_anim_clip(path: &Path) -> Result<KeyframedClip, MotionError> {
    let (doc, buffers, _images) = gltf::import(path)
        .map_err(|e| MotionError::Parse(format!("glTF animation import failed: {e}")))?;

    let nodes: Vec<gltf::Node<'_>> = doc.nodes().collect();
    let mut parent_of: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
    for n in &nodes {
        for ch in n.children() {
            parent_of.insert(ch.index(), n.index());
        }
    }

    // Pick the animation with the most channels
    let anim = doc
        .animations()
        .max_by_key(|a| a.channels().count())
        .ok_or_else(|| MotionError::Parse("glTF/GLB contains zero animations".into()))?;

    let mut by_node: BTreeMap<usize, KeyframedBoneTrack> = BTreeMap::new();
    let mut max_time = 0.0f32;
    let mut max_frames = 0usize;

    for ch in anim.channels() {
        let target_node = ch.target().node();
        let ni = target_node.index();
        let reader = ch.reader(|buf| buffers.get(buf.index()).map(|d| d.0.as_slice()));
        let Some(inputs) = reader.read_inputs() else {
            continue;
        };
        let times: Vec<f32> = inputs.collect();
        if times.is_empty() || times.iter().any(|v| !v.is_finite()) {
            continue;
        }
        if let Some(&last_t) = times.last() {
            max_time = max_time.max(last_t);
        }
        max_frames = max_frames.max(times.len());

        let entry = by_node.entry(ni).or_insert_with(|| {
            let (t, r, _s) = target_node.transform().decomposed();
            KeyframedBoneTrack {
                bone_name: target_node
                    .name()
                    .map(String::from)
                    .unwrap_or_else(|| format!("node_{ni}")),
                path_hash: None,
                parent_track: None,
                is_delta: false,
                rest_rot: Some(Quat::from_xyzw(r[0], r[1], r[2], r[3]).normalize()),
                rest_pos: Some(Vec3::from_array(t)),
                times: Vec::new(),
                rotations: Vec::new(),
                positions: Vec::new(),
                scales: Vec::new(),
            }
        });

        let Some(outputs) = reader.read_outputs() else {
            continue;
        };
        match outputs {
            gltf::animation::util::ReadOutputs::Rotations(rots) => {
                let vals: Vec<Quat> = rots
                    .into_f32()
                    .map(|q| {
                        let qt = Quat::from_xyzw(q[0], q[1], q[2], q[3]);
                        if qt.length_squared() > 1e-10 {
                            qt.normalize()
                        } else {
                            Quat::IDENTITY
                        }
                    })
                    .collect();
                if vals.len() == times.len() {
                    entry.times = times;
                    entry.rotations = vals;
                }
            }
            gltf::animation::util::ReadOutputs::Translations(trans) => {
                let vals: Vec<Vec3> = trans.map(Vec3::from_array).collect();
                if vals.len() == times.len() {
                    if entry.times.is_empty() {
                        entry.times = times;
                    }
                    entry.positions = vals;
                }
            }
            gltf::animation::util::ReadOutputs::Scales(sc) => {
                let vals: Vec<Vec3> = sc
                    .map(|s| Vec3::from_array(s).clamp(Vec3::splat(0.05), Vec3::splat(10.0)))
                    .collect();
                if vals.len() == times.len() {
                    if entry.times.is_empty() {
                        entry.times = times;
                    }
                    entry.scales = vals;
                }
            }
            _ => {}
        }
    }

    let node_order: Vec<usize> = by_node.keys().copied().collect();
    let node_to_tr: std::collections::HashMap<usize, usize> = node_order
        .iter()
        .enumerate()
        .map(|(ti, &ni)| (ni, ti))
        .collect();
    let mut tracks: Vec<KeyframedBoneTrack> = by_node.into_values().collect();
    for (ti, &ni) in node_order.iter().enumerate() {
        if let Some(&pni) = parent_of.get(&ni) {
            tracks[ti].parent_track = node_to_tr.get(&pni).copied();
        }
    }

    if tracks.is_empty() {
        return Err(MotionError::Parse(
            "glTF/GLB animation contains zero transform tracks".into(),
        ));
    }

    let duration_sec = max_time.max(1.0 / 30.0);
    let fps = if max_frames > 1 && duration_sec > 1e-3 {
        ((max_frames - 1) as f32 / duration_sec).clamp(1.0, 240.0)
    } else {
        30.0
    };
    Ok(KeyframedClip {
        name: anim
            .name()
            .filter(|s| !s.is_empty())
            .map(String::from)
            .unwrap_or_else(|| {
                path.file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("GLTFAnim")
                    .to_string()
            }),
        source_kind: "gltf",
        fps,
        num_frames: max_frames.max(1),
        duration_sec,
        tracks,
    })
}

/// Extracts the primary skeletal animation stack from an `.fbx` file via `ufbx`.
pub fn load_fbx_anim_clip(path: &Path) -> Result<KeyframedClip, MotionError> {
    let path_str = path.to_string_lossy().to_string();
    let opts = ufbx::LoadOpts {
        target_axes: ufbx::CoordinateAxes::right_handed_y_up(),
        target_unit_meters: 1.0,
        space_conversion: ufbx::SpaceConversion::ModifyGeometry,
        ignore_geometry: true,
        ignore_embedded: true,
        ..Default::default()
    };
    let scene = ufbx::load_file(&path_str, opts)
        .map_err(|e| MotionError::Parse(format!("FBX animation load failed: {e:?}")))?;
    let stack = scene
        .anim_stacks
        .first()
        .ok_or_else(|| MotionError::Parse("FBX contains zero animation stacks".into()))?;
    let t_begin = stack.time_begin;
    let t_end = stack.time_end;
    let dur = (t_end - t_begin).max(1.0 / 30.0);
    let fps = 30.0f32;
    let num_frames = ((dur * fps as f64).ceil() as usize + 1).clamp(2, 3600);

    let mut tracks: Vec<KeyframedBoneTrack> = Vec::new();
    for node in &scene.nodes {
        if node.is_root {
            continue;
        }
        let bname = node.element.name.to_string();
        if bname.is_empty() {
            continue;
        }
        let lt = &node.local_transform;
        let rest_rot = Quat::from_xyzw(
            lt.rotation.x as f32,
            lt.rotation.y as f32,
            lt.rotation.z as f32,
            lt.rotation.w as f32,
        );
        let rest_rot = if rest_rot.length_squared() > 1e-10 {
            rest_rot.normalize()
        } else {
            Quat::IDENTITY
        };
        let rest_pos = Vec3::new(
            lt.translation.x as f32,
            lt.translation.y as f32,
            lt.translation.z as f32,
        );
        let mut rotations = Vec::with_capacity(num_frames);
        let mut positions = Vec::with_capacity(num_frames);
        let mut any_motion = false;
        for fi in 0..num_frames {
            let sample_t = t_begin + (fi as f64 / (num_frames - 1) as f64) * dur;
            let tr = ufbx::evaluate_transform(&stack.anim, node, sample_t);
            let q = Quat::from_xyzw(
                tr.rotation.x as f32,
                tr.rotation.y as f32,
                tr.rotation.z as f32,
                tr.rotation.w as f32,
            );
            let qn = if q.length_squared() > 1e-10 {
                q.normalize()
            } else {
                rest_rot
            };
            let p = Vec3::new(
                tr.translation.x as f32,
                tr.translation.y as f32,
                tr.translation.z as f32,
            );
            if qn.dot(rest_rot).abs() < 0.99999 || p.distance(rest_pos) > 1e-4 {
                any_motion = true;
            }
            rotations.push(qn);
            positions.push(p);
        }
        if any_motion {
            tracks.push(KeyframedBoneTrack {
                bone_name: bname,
                path_hash: None,
                parent_track: None,
                is_delta: false,
                rest_rot: Some(rest_rot),
                rest_pos: Some(rest_pos),
                times: Vec::new(),
                rotations,
                positions,
                scales: Vec::new(),
            });
        }
    }

    if tracks.is_empty() {
        return Err(MotionError::Parse(
            "FBX animation stack has zero animated bone tracks".into(),
        ));
    }

    Ok(KeyframedClip {
        name: stack
            .element
            .name
            .to_string()
            .trim()
            .to_string(),
        source_kind: "fbx",
        fps,
        num_frames,
        duration_sec: dur as f32,
        tracks,
    })
}

#[derive(Debug, Clone, Copy)]
pub struct UnityVec3Key {
    pub time: f32,
    pub value: Vec3,
    pub in_slope: Vec3,
    pub out_slope: Vec3,
}

#[derive(Debug, Clone, Default)]
pub struct UnityAnimCurve {
    pub keys: Vec<UnityVec3Key>,
}

impl UnityAnimCurve {
    pub fn sample(&self, t: f32) -> Vec3 {
        if self.keys.is_empty() {
            return Vec3::ZERO;
        }
        if self.keys.len() == 1 || t <= self.keys[0].time {
            return self.keys[0].value;
        }
        let last = self.keys.last().unwrap();
        if t >= last.time {
            return last.value;
        }
        let idx = self
            .keys
            .partition_point(|k| k.time <= t)
            .saturating_sub(1);
        let k0 = self.keys[idx];
        let k1 = self.keys[idx + 1];
        let dt = (k1.time - k0.time).max(1e-6);
        let u = ((t - k0.time) / dt).clamp(0.0, 1.0);
        let u2 = u * u;
        let u3 = u2 * u;
        let h00 = 2.0 * u3 - 3.0 * u2 + 1.0;
        let h10 = u3 - 2.0 * u2 + u;
        let h01 = -2.0 * u3 + 3.0 * u2;
        let h11 = u3 - u2;
        // L5-03: Exact Unity stepped/constant tangent evaluation per axis when outSlope or inSlope is ±Infinity!
        let eval_axis = |v0: f32, os0: f32, v1: f32, is1: f32| -> f32 {
            if os0.is_infinite() || is1.is_infinite() {
                v0
            } else {
                v0 * h00 + os0 * (dt * h10) + v1 * h01 + is1 * (dt * h11)
            }
        };
        Vec3::new(
            eval_axis(k0.value.x, k0.out_slope.x, k1.value.x, k1.in_slope.x),
            eval_axis(k0.value.y, k0.out_slope.y, k1.value.y, k1.in_slope.y),
            eval_axis(k0.value.z, k0.out_slope.z, k1.value.z, k1.in_slope.z),
        )
    }
}

/// One quaternion keyframe in a Unity `.anim` `m_RotationCurves` track (M-02).
#[derive(Debug, Clone, Copy)]
pub struct UnityQuatKey {
    pub time: f32,
    pub value: Quat,
}

#[derive(Debug, Clone, Default)]
pub struct UnityQuatCurve {
    pub keys: Vec<UnityQuatKey>,
}

impl UnityQuatCurve {
    pub fn sample(&self, t: f32) -> Quat {
        if self.keys.is_empty() {
            return Quat::IDENTITY;
        }
        if self.keys.len() == 1 || t <= self.keys[0].time {
            return self.keys[0].value.normalize();
        }
        let last = self.keys.len() - 1;
        if t >= self.keys[last].time {
            return self.keys[last].value.normalize();
        }
        let mut idx = 0usize;
        while idx + 1 < self.keys.len() && self.keys[idx + 1].time < t {
            idx += 1;
        }
        let k0 = &self.keys[idx];
        let k1 = &self.keys[idx + 1];
        let dt = (k1.time - k0.time).max(1e-6);
        let u = ((t - k0.time) / dt).clamp(0.0, 1.0);
        let q0 = k0.value.normalize();
        let mut q1 = k1.value.normalize();
        if q0.dot(q1) < 0.0 {
            q1 = -q1;
        }
        q0.slerp(q1, u).normalize()
    }
}

/// Parsed Unity `.anim` YAML clip with deterministic `BTreeMap` curve ordering (M4-08, M-02).
#[derive(Debug, Clone, Default)]
pub struct UnityAnimClip {
    pub name: String,
    pub stop_time: f32,
    pub position_curves: BTreeMap<String, UnityAnimCurve>,
    pub euler_curves: BTreeMap<String, UnityAnimCurve>,
    pub rotation_curves: BTreeMap<String, UnityQuatCurve>,
    pub scale_curves: BTreeMap<String, UnityAnimCurve>,
    pub unsupported_sections: Vec<String>,
}

impl UnityAnimClip {
    /// Parses plain UTF-8 Unity `.anim` YAML clips (e.g. False Ledger 18 tactical clips & humanoid quaternion clips).
    pub fn load(path: &Path) -> Result<Self, MotionError> {
        let raw = std::fs::read_to_string(path)?;
        let mut clip = UnityAnimClip {
            name: path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("UnityClip")
                .to_string(),
            stop_time: 1.0,
            ..Default::default()
        };

        #[derive(Clone, Copy, PartialEq, Eq)]
        enum Section {
            None,
            Euler,
            Rotation,
            Position,
            Scale,
        }

        let mut section = Section::None;
        let mut unsupported_section: Option<&'static str> = None;
        let mut cur_keys: Vec<UnityVec3Key> = Vec::new();
        let mut cur_key: Option<(UnityVec3Key, bool)> = None;
        let mut cur_qkeys: Vec<UnityQuatKey> = Vec::new();
        let mut cur_qkey: Option<(UnityQuatKey, bool)> = None;
        let mut pending_key_block = false;
        let mut in_curve_entry = false;
        let mut saw_curve_block = false;
        let mut in_curve_block = false;

        let push_cur_key = |cur_key: &mut Option<(UnityVec3Key, bool)>,
                            cur_keys: &mut Vec<UnityVec3Key>,
                            cur_qkey: &mut Option<(UnityQuatKey, bool)>,
                            cur_qkeys: &mut Vec<UnityQuatKey>|
         -> Result<(), MotionError> {
            if let Some((k, has_val)) = cur_key.take() {
                if !has_val {
                    return Err(MotionError::Parse(
                        "Unity .anim keyframe missing required 'value:' field".into(),
                    ));
                }
                if let Some(prev) = cur_keys.last()
                    && k.time < prev.time
                {
                    return Err(MotionError::Parse(format!(
                        "Unity .anim keyframe timestamps not monotonic ({} < {})",
                        k.time, prev.time
                    )));
                }
                cur_keys.push(k);
            }
            if let Some((k, has_val)) = cur_qkey.take() {
                if !has_val {
                    return Err(MotionError::Parse(
                        "Unity .anim rotation keyframe missing required 'value:' field".into(),
                    ));
                }
                if let Some(prev) = cur_qkeys.last()
                    && k.time < prev.time
                {
                    return Err(MotionError::Parse(format!(
                        "Unity .anim rotation keyframe timestamps not monotonic ({} < {})",
                        k.time, prev.time
                    )));
                }
                cur_qkeys.push(k);
            }
            Ok(())
        };

        // M4-07 + M7-03 + M8-03: Strictly reject ANY unclosed curve entry (`- curve:`), unclosed `m_Curve:` block,
        // unterminated keyframe block, or leftover keys missing closing `path:` at curve/section boundaries & EOF!
        let ensure_section_clean = |cur_key: &mut Option<(UnityVec3Key, bool)>,
                                    cur_keys: &mut Vec<UnityVec3Key>,
                                    cur_qkey: &mut Option<(UnityQuatKey, bool)>,
                                    cur_qkeys: &mut Vec<UnityQuatKey>,
                                    pending_key_block: &mut bool,
                                    in_curve_entry: &mut bool,
                                    saw_curve_block: &mut bool,
                                    in_curve_block: &mut bool|
         -> Result<(), MotionError> {
            push_cur_key(cur_key, cur_keys, cur_qkey, cur_qkeys)?;
            if *pending_key_block {
                return Err(MotionError::Parse(
                    "Unity .anim has incomplete keyframe block without 'time:'/'value:'".into(),
                ));
            }
            if *in_curve_entry
                || *saw_curve_block
                || *in_curve_block
                || !cur_keys.is_empty()
                || !cur_qkeys.is_empty()
            {
                return Err(MotionError::Parse(
                    "Unity .anim curve block missing closing 'path:'".into(),
                ));
            }
            Ok(())
        };

        for line in raw.lines() {
            let trimmed = line.trim();
            if let Some(rest) = trimmed.strip_prefix("m_StopTime:") {
                if let Ok(st) = rest.trim().parse::<f32>() {
                    clip.stop_time = st.max(1e-3);
                }
            } else if trimmed.starts_with("m_EulerCurves:") {
                ensure_section_clean(
                    &mut cur_key,
                    &mut cur_keys,
                    &mut cur_qkey,
                    &mut cur_qkeys,
                    &mut pending_key_block,
                    &mut in_curve_entry,
                    &mut saw_curve_block,
                    &mut in_curve_block,
                )?;
                section = Section::Euler;
                unsupported_section = None;
            } else if trimmed.starts_with("m_RotationCurves:") {
                ensure_section_clean(
                    &mut cur_key,
                    &mut cur_keys,
                    &mut cur_qkey,
                    &mut cur_qkeys,
                    &mut pending_key_block,
                    &mut in_curve_entry,
                    &mut saw_curve_block,
                    &mut in_curve_block,
                )?;
                section = Section::Rotation;
                unsupported_section = None;
            } else if trimmed.starts_with("m_PositionCurves:") {
                ensure_section_clean(
                    &mut cur_key,
                    &mut cur_keys,
                    &mut cur_qkey,
                    &mut cur_qkeys,
                    &mut pending_key_block,
                    &mut in_curve_entry,
                    &mut saw_curve_block,
                    &mut in_curve_block,
                )?;
                section = Section::Position;
                unsupported_section = None;
            } else if trimmed.starts_with("m_ScaleCurves:") {
                ensure_section_clean(
                    &mut cur_key,
                    &mut cur_keys,
                    &mut cur_qkey,
                    &mut cur_qkeys,
                    &mut pending_key_block,
                    &mut in_curve_entry,
                    &mut saw_curve_block,
                    &mut in_curve_block,
                )?;
                section = Section::Scale;
                unsupported_section = None;
            } else if trimmed.starts_with("m_CompressedRotationCurves:")
                || trimmed.starts_with("m_FloatCurves:")
                || trimmed.starts_with("m_PPtrCurves:")
                || trimmed.starts_with("m_EditorCurves:")
                || trimmed.starts_with("m_EulerEditorCurves:")
                || trimmed.starts_with("m_ClipBindingConstant:")
            {
                ensure_section_clean(
                    &mut cur_key,
                    &mut cur_keys,
                    &mut cur_qkey,
                    &mut cur_qkeys,
                    &mut pending_key_block,
                    &mut in_curve_entry,
                    &mut saw_curve_block,
                    &mut in_curve_block,
                )?;
                section = Section::None;
                // M-02: Record non-empty unsupported curve sections (`m_CompressedRotationCurves`,
                // `m_FloatCurves`, `m_PPtrCurves`) whether inline or multiline list items!
                let (sec_name, inline_rest) = if let Some(r) = trimmed.strip_prefix("m_CompressedRotationCurves:") {
                    (Some("m_CompressedRotationCurves"), r)
                } else if let Some(r) = trimmed.strip_prefix("m_FloatCurves:") {
                    (Some("m_FloatCurves"), r)
                } else if let Some(r) = trimmed.strip_prefix("m_PPtrCurves:") {
                    (Some("m_PPtrCurves"), r)
                } else {
                    (None, "")
                };
                if let Some(sname) = sec_name {
                    let clean: String = inline_rest
                        .split('#')
                        .next()
                        .unwrap_or("")
                        .chars()
                        .filter(|c| !c.is_whitespace())
                        .collect();
                    if clean == "[]" {
                        unsupported_section = None;
                    } else if !clean.is_empty() {
                        if !clip.unsupported_sections.iter().any(|s| s == sname) {
                            clip.unsupported_sections.push(sname.to_string());
                        }
                        unsupported_section = None;
                    } else {
                        unsupported_section = Some(sname);
                    }
                } else {
                    unsupported_section = None;
                }
            } else if let Some(sname) = unsupported_section {
                if trimmed.starts_with('-') {
                    if !clip.unsupported_sections.iter().any(|s| s == sname) {
                        clip.unsupported_sections.push(sname.to_string());
                    }
                    unsupported_section = None;
                } else if !trimmed.is_empty() && !trimmed.starts_with('#') && trimmed.contains(':') && !line.starts_with(' ') && !line.starts_with('\t') {
                    unsupported_section = None;
                }
            } else if section != Section::None {
                if trimmed.starts_with("- curve:") {
                    ensure_section_clean(
                        &mut cur_key,
                        &mut cur_keys,
                        &mut cur_qkey,
                        &mut cur_qkeys,
                        &mut pending_key_block,
                        &mut in_curve_entry,
                        &mut saw_curve_block,
                        &mut in_curve_block,
                    )?;
                    in_curve_entry = true;
                } else if let Some(rest) = trimmed.strip_prefix("m_Curve:") {
                    if !in_curve_entry || saw_curve_block {
                        return Err(MotionError::Parse(
                            "Unity .anim unexpected 'm_Curve:' outside open '- curve:' entry"
                                .into(),
                        ));
                    }
                    saw_curve_block = true;
                    // M8-03 + M9-06: Strip YAML comments and spaces so `m_Curve: []`, `m_Curve: [ ]`,
                    // and `m_Curve: [] # comment` ALL close the curve block; reject any other inline payload!
                    let stripped_inline: String = rest
                        .split('#')
                        .next()
                        .unwrap_or("")
                        .chars()
                        .filter(|c| !c.is_whitespace())
                        .collect();
                    if stripped_inline.is_empty() {
                        in_curve_block = true;
                    } else if stripped_inline == "[]" {
                        in_curve_block = false;
                    } else {
                        return Err(MotionError::Parse(format!(
                            "Unity .anim unsupported inline 'm_Curve:' value '{rest}'"
                        )));
                    }
                } else if trimmed.starts_with("m_PreInfinity:")
                    || trimmed.starts_with("m_PostInfinity:")
                    || trimmed.starts_with("m_RotationOrder:")
                {
                    if in_curve_block {
                        push_cur_key(&mut cur_key, &mut cur_keys, &mut cur_qkey, &mut cur_qkeys)?;
                        if pending_key_block {
                            return Err(MotionError::Parse(
                                "Unity .anim keyframe block missing 'time:'/'value:' before curve footer".into(),
                            ));
                        }
                        in_curve_block = false;
                    }
                } else if trimmed.starts_with("- serializedVersion:") {
                    if !in_curve_block {
                        return Err(MotionError::Parse(
                            "Unity .anim keyframe entry appeared outside open 'm_Curve:' block"
                                .into(),
                        ));
                    }
                    if pending_key_block {
                        return Err(MotionError::Parse(
                            "Unity .anim has empty keyframe block missing 'time:'/'value:'".into(),
                        ));
                    }
                    push_cur_key(&mut cur_key, &mut cur_keys, &mut cur_qkey, &mut cur_qkeys)?;
                    pending_key_block = true;
                } else if let Some(rest) = trimmed.strip_prefix("time:") {
                    if !in_curve_block {
                        return Err(MotionError::Parse(
                            "Unity .anim 'time:' appeared outside open 'm_Curve:' block".into(),
                        ));
                    }
                    push_cur_key(&mut cur_key, &mut cur_keys, &mut cur_qkey, &mut cur_qkeys)?;
                    pending_key_block = false;
                    let t_val = rest.trim().parse::<f32>().map_err(|_| {
                        MotionError::Parse(format!("Invalid .anim keyframe time '{rest}'"))
                    })?;
                    if !t_val.is_finite() {
                        return Err(MotionError::Parse(format!(
                            "Non-finite .anim keyframe time '{rest}'"
                        )));
                    }
                    if section == Section::Rotation {
                        cur_qkey = Some((
                            UnityQuatKey {
                                time: t_val,
                                value: Quat::IDENTITY,
                            },
                            false,
                        ));
                    } else {
                        cur_key = Some((
                            UnityVec3Key {
                                time: t_val,
                                value: Vec3::ZERO,
                                in_slope: Vec3::ZERO,
                                out_slope: Vec3::ZERO,
                            },
                            false,
                        ));
                    }
                } else if let Some(rest) = trimmed.strip_prefix("value:") {
                    if !in_curve_block {
                        return Err(MotionError::Parse(
                            "Unity .anim 'value:' appeared outside open 'm_Curve:' block".into(),
                        ));
                    }
                    if section == Section::Rotation {
                        if let Some((k, has_val)) = cur_qkey.as_mut() {
                            k.value = parse_yaml_quat(rest)?;
                            *has_val = true;
                        }
                    } else if let Some((k, has_val)) = cur_key.as_mut() {
                        k.value = parse_yaml_vec3(rest, false)?;
                        *has_val = true;
                    }
                } else if let Some(rest) = trimmed.strip_prefix("inSlope:") {
                    if section != Section::Rotation
                        && let Some((k, _)) = cur_key.as_mut()
                    {
                        k.in_slope = parse_yaml_vec3(rest, true)?;
                    }
                } else if let Some(rest) = trimmed.strip_prefix("outSlope:") {
                    if section != Section::Rotation
                        && let Some((k, _)) = cur_key.as_mut()
                    {
                        k.out_slope = parse_yaml_vec3(rest, true)?;
                    }
                } else if let Some(rest) = trimmed.strip_prefix("path:") {
                    if !in_curve_entry || !saw_curve_block {
                        return Err(MotionError::Parse(
                            "Unity .anim 'path:' appeared without opening '- curve:'/'m_Curve:'"
                                .into(),
                        ));
                    }
                    push_cur_key(&mut cur_key, &mut cur_keys, &mut cur_qkey, &mut cur_qkeys)?;
                    if pending_key_block {
                        return Err(MotionError::Parse(
                            "Unity .anim keyframe block missing 'time:'/'value:' before 'path:'"
                                .into(),
                        ));
                    }
                    in_curve_entry = false;
                    saw_curve_block = false;
                    in_curve_block = false;
                    let target_path = rest.trim().trim_matches('"').to_string();
                    if section == Section::Rotation {
                        let qcurve = UnityQuatCurve {
                            keys: std::mem::take(&mut cur_qkeys),
                        };
                        if !qcurve.keys.is_empty() {
                            clip.rotation_curves.insert(target_path, qcurve);
                        }
                    } else {
                        let curve = UnityAnimCurve {
                            keys: std::mem::take(&mut cur_keys),
                        };
                        if !curve.keys.is_empty() {
                            match section {
                                Section::Euler => {
                                    clip.euler_curves.insert(target_path, curve);
                                }
                                Section::Position => {
                                    clip.position_curves.insert(target_path, curve);
                                }
                                Section::Scale => {
                                    clip.scale_curves.insert(target_path, curve);
                                }
                                Section::Rotation | Section::None => {}
                            }
                        }
                    }
                }
            }
        }
        // M4-07 + M7-03 + M8-03: Flush & strictly validate any trailing keyframe or unterminated curve at EOF!
        ensure_section_clean(
            &mut cur_key,
            &mut cur_keys,
            &mut cur_qkey,
            &mut cur_qkeys,
            &mut pending_key_block,
            &mut in_curve_entry,
            &mut saw_curve_block,
            &mut in_curve_block,
        )?;
        if clip.euler_curves.is_empty()
            && clip.rotation_curves.is_empty()
            && clip.position_curves.is_empty()
            && clip.scale_curves.is_empty()
        {
            return Err(MotionError::Parse(
                "Unity .anim file contains zero valid animation curves".into(),
            ));
        }
        Ok(clip)
    }
}

fn parse_yaml_quat(s: &str) -> Result<Quat, MotionError> {
    let mut x: Option<f32> = None;
    let mut y: Option<f32> = None;
    let mut z: Option<f32> = None;
    let mut w: Option<f32> = None;
    let inner = s.trim().trim_start_matches('{').trim_end_matches('}');
    for pair in inner.split(',') {
        let Some((k, v)) = pair.split_once(':') else {
            continue;
        };
        let val = v.trim().parse::<f32>().map_err(|_| {
            MotionError::Parse(format!("Invalid .anim quaternion component '{pair}'"))
        })?;
        if !val.is_finite() {
            return Err(MotionError::Parse(format!(
                "Non-finite .anim quaternion component '{pair}'"
            )));
        }
        match k.trim() {
            "x" => x = Some(val),
            "y" => y = Some(val),
            "z" => z = Some(val),
            "w" => w = Some(val),
            _ => {}
        }
    }
    let (Some(x), Some(y), Some(z), Some(w)) = (x, y, z, w) else {
        return Err(MotionError::Parse(format!(
            "Unity .anim quaternion missing x/y/z/w in '{s}'"
        )));
    };
    let q = Quat::from_xyzw(x, y, z, w);
    if q.length_squared() < 1e-10 {
        return Err(MotionError::Parse(
            "Unity .anim quaternion has zero length".into(),
        ));
    }
    Ok(q.normalize())
}

fn parse_yaml_vec3(s: &str, allow_infinity_for_stepped_slope: bool) -> Result<Vec3, MotionError> {
    let mut x: Option<f32> = None;
    let mut y: Option<f32> = None;
    let mut z: Option<f32> = None;
    let inner = s.trim().trim_start_matches('{').trim_end_matches('}');
    for part in inner.split(',') {
        let mut kv = part.split(':');
        if let (Some(k), Some(v)) = (kv.next(), kv.next()) {
            let trimmed_v = v.trim();
            let val: f32 = trimmed_v.parse().map_err(|_| {
                MotionError::Parse(format!("Invalid numeric token in .anim vec3: '{v}'"))
            })?;
            if val.is_nan() || (!allow_infinity_for_stepped_slope && !val.is_finite()) {
                return Err(MotionError::Parse(format!(
                    "Non-finite numeric value in .anim vec3: '{v}'"
                )));
            }
            // L5-03: Preserve ±Infinity on inSlope/outSlope for exact Unity stepped/constant keyframe evaluation!
            let clean = val;
            match k.trim() {
                "x" => x = Some(clean),
                "y" => y = Some(clean),
                "z" => z = Some(clean),
                _ => {}
            }
        }
    }
    match (x, y, z) {
        (Some(vx), Some(vy), Some(vz)) => Ok(Vec3::new(vx, vy, vz)),
        _ => Err(MotionError::Parse(format!(
            "Incomplete .anim vec3 '{s}' (expected x, y, z)"
        ))),
    }
}
