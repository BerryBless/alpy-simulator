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

/// Unified external motion clip loaded from `.bvh` or Unity `.anim` YAML.
#[derive(Debug, Clone)]
pub enum ExternalMotionClip {
    Bvh(BvhClip),
    UnityAnim(UnityAnimClip),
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
            other => Err(MotionError::Parse(format!(
                "Unsupported external motion format '.{other}' (supported: .bvh, .anim)"
            ))),
        }
    }

    pub fn name(&self) -> &str {
        match self {
            Self::Bvh(b) => &b.name,
            Self::UnityAnim(u) => &u.name,
        }
    }

    pub fn duration_sec(&self) -> f32 {
        match self {
            Self::Bvh(b) => b.duration_sec(),
            Self::UnityAnim(u) => u.stop_time.max(1e-3),
        }
    }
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
