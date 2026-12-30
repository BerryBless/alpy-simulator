//! Pure-Rust `#![forbid(unsafe_code)]` decoder for Khronos glTF 2.0 extensions:
//! - `EXT_meshopt_compression` (meshoptimizer vertex v0/v1, triangle index v0/v1, index sequence v0/v1,
//!   and post-filters `OCTAHEDRAL`, `QUATERNION`, `EXPONENTIAL`)
//! - `KHR_mesh_quantization` (dequantizes integer `POSITION`/`NORMAL`/`TANGENT`/`TEXCOORD_0` and morph
//!   attributes into standard `F32` buffers so `gltf 1.4.1` & strict validation accept them cleanly)

use crate::fbx_loader::AssetError;
use serde_json::{Value, json};
use std::collections::HashSet;
use std::path::Path;

const VERTEX_HEADER: u8 = 0xa0;
const INDEX_HEADER: u8 = 0xe0;
const INDEX_SEQ_HEADER: u8 = 0xd0;
const VERTEX_BLOCK_SIZE_BYTES: usize = 8192;
const VERTEX_BLOCK_MAX_SIZE: usize = 256;
const BYTE_GROUP_SIZE: usize = 16;
const TAIL_MAX_SIZE: usize = 32;
const MAX_DECODED_BUFFER_BYTES: usize = 512 * 1024 * 1024;

#[inline]
fn unzigzag8(v: u8) -> u8 {
    ((v & 1).wrapping_neg()) ^ (v >> 1)
}

#[inline]
fn unzigzag32(v: u32) -> u32 {
    ((v & 1).wrapping_neg()) ^ (v >> 1)
}

fn read_varint(data: &[u8], pos: &mut usize) -> Result<u32, String> {
    let mut v = 0u32;
    let mut shift = 0u32;
    loop {
        let &b = data.get(*pos).ok_or_else(|| "meshopt varint EOF".to_string())?;
        *pos += 1;
        v |= ((b & 0x7f) as u32) << shift;
        if (b & 0x80) == 0 {
            return Ok(v);
        }
        shift += 7;
        if shift >= 35 {
            return Err("meshopt varint overflow".to_string());
        }
    }
}

fn get_vertex_block_size(vertex_size: usize) -> usize {
    let mut result = VERTEX_BLOCK_SIZE_BYTES / vertex_size;
    result &= !(BYTE_GROUP_SIZE - 1);
    result.min(VERTEX_BLOCK_MAX_SIZE)
}

fn decode_bytes_group(
    data: &[u8],
    pos: &mut usize,
    dst: &mut [u8],
    bits: u8,
) -> Result<(), String> {
    match bits {
        0 => {
            dst[..16].fill(0);
            Ok(())
        }
        1 => {
            if *pos + 2 > data.len() {
                return Err("meshopt 1-bit byte group EOF".to_string());
            }
            let b0 = data[*pos];
            let b1 = data[*pos + 1];
            let mut data_var = *pos + 2;
            let mut out_i = 0usize;
            for raw_b in [b0, b1] {
                let mut byte = raw_b.reverse_bits();
                for _ in 0..8 {
                    let enc = byte >> 7;
                    byte <<= 1;
                    if enc == 1 {
                        let &v = data
                            .get(data_var)
                            .ok_or_else(|| "meshopt 1-bit escape EOF".to_string())?;
                        data_var += 1;
                        dst[out_i] = v;
                    } else {
                        dst[out_i] = 0;
                    }
                    out_i += 1;
                }
            }
            *pos = data_var;
            Ok(())
        }
        2 => {
            if *pos + 4 > data.len() {
                return Err("meshopt 2-bit byte group EOF".to_string());
            }
            let hdr_bytes = [data[*pos], data[*pos + 1], data[*pos + 2], data[*pos + 3]];
            let mut data_var = *pos + 4;
            let mut out_i = 0usize;
            for mut byte in hdr_bytes {
                for _ in 0..4 {
                    let enc = byte >> 6;
                    byte <<= 2;
                    if enc == 3 {
                        let &v = data
                            .get(data_var)
                            .ok_or_else(|| "meshopt 2-bit escape EOF".to_string())?;
                        data_var += 1;
                        dst[out_i] = v;
                    } else {
                        dst[out_i] = enc;
                    }
                    out_i += 1;
                }
            }
            *pos = data_var;
            Ok(())
        }
        4 => {
            if *pos + 8 > data.len() {
                return Err("meshopt 4-bit byte group EOF".to_string());
            }
            let mut hdr_bytes = [0u8; 8];
            hdr_bytes.copy_from_slice(&data[*pos..*pos + 8]);
            let mut data_var = *pos + 8;
            let mut out_i = 0usize;
            for mut byte in hdr_bytes {
                for _ in 0..2 {
                    let enc = byte >> 4;
                    byte <<= 4;
                    if enc == 15 {
                        let &v = data
                            .get(data_var)
                            .ok_or_else(|| "meshopt 4-bit escape EOF".to_string())?;
                        data_var += 1;
                        dst[out_i] = v;
                    } else {
                        dst[out_i] = enc;
                    }
                    out_i += 1;
                }
            }
            *pos = data_var;
            Ok(())
        }
        8 => {
            if *pos + 16 > data.len() {
                return Err("meshopt 8-bit byte group EOF".to_string());
            }
            dst[..16].copy_from_slice(&data[*pos..*pos + 16]);
            *pos += 16;
            Ok(())
        }
        other => Err(format!("invalid meshopt bit width {other}")),
    }
}

fn decode_bytes(
    data: &[u8],
    pos: &mut usize,
    buffer: &mut [u8],
    version: u8,
) -> Result<(), String> {
    let n = buffer.len();
    let header_size = ((n / BYTE_GROUP_SIZE) + 3) / 4;
    if *pos + header_size > data.len() {
        return Err("meshopt byte stream header EOF".to_string());
    }
    let header_start = *pos;
    *pos += header_size;

    let bit_table: [u8; 4] = if version == 0 {
        [0, 2, 4, 8]
    } else {
        [0, 1, 2, 4]
    };
    let mut i = 0usize;
    while i < n {
        let group = i / BYTE_GROUP_SIZE;
        let hbyte = data[header_start + (group / 4)];
        let bitsk = ((hbyte >> ((group % 4) * 2)) & 3) as usize;
        let bits = bit_table[bitsk];
        decode_bytes_group(data, pos, &mut buffer[i..i + 16], bits)?;
        i += BYTE_GROUP_SIZE;
    }
    Ok(())
}

fn decode_vertex_block(
    data: &[u8],
    pos: &mut usize,
    out_block: &mut [u8],
    vertex_count: usize,
    vertex_size: usize,
    last_vertex: &mut [u8],
    version: u8,
) -> Result<(), String> {
    let vertex_count_aligned = (vertex_count + BYTE_GROUP_SIZE - 1) & !(BYTE_GROUP_SIZE - 1);
    let mut buffer = [0u8; VERTEX_BLOCK_MAX_SIZE];
    let mut transposed = vec![0u8; VERTEX_BLOCK_MAX_SIZE * vertex_size];

    if version == 0 {
        for k in 0..vertex_size {
            decode_bytes(data, pos, &mut buffer[..vertex_count_aligned], 0)?;
            let mut v = last_vertex[k];
            for i in 0..vertex_count {
                v = v.wrapping_add(unzigzag8(buffer[i]));
                transposed[i * vertex_size + k] = v;
            }
        }
    } else {
        // v1 supports per-4-byte channel headers (0=delta1/xor1, 1=delta4, 2=constant/rotate)
        let mut channels = vec![0u8; vertex_size / 4];
        let header_bytes = (channels.len() + 3) / 4;
        if *pos + header_bytes > data.len() {
            return Err("meshopt v1 channel header EOF".to_string());
        }
        for ci in 0..channels.len() {
            channels[ci] = (data[*pos + ci / 4] >> ((ci % 4) * 2)) & 3;
        }
        *pos += header_bytes;

        for (ci, &ch_mode) in channels.iter().enumerate() {
            let k0 = ci * 4;
            match ch_mode {
                0 => {
                    // 1-byte delta per lane
                    for j in 0..4 {
                        let k = k0 + j;
                        decode_bytes(data, pos, &mut buffer[..vertex_count_aligned], 1)?;
                        let mut v = last_vertex[k];
                        for i in 0..vertex_count {
                            v = v.wrapping_add(unzigzag8(buffer[i]));
                            transposed[i * vertex_size + k] = v;
                        }
                    }
                }
                1 => {
                    // 4-byte XOR + rotate
                    let mut rot = 0u8;
                    if *pos < data.len() {
                        rot = data[*pos];
                        *pos += 1;
                    }
                    let mut lanes = [[0u8; VERTEX_BLOCK_MAX_SIZE]; 4];
                    for j in 0..4 {
                        decode_bytes(data, pos, &mut lanes[j][..vertex_count_aligned], 1)?;
                    }
                    let mut prev = u32::from_le_bytes([
                        last_vertex[k0],
                        last_vertex[k0 + 1],
                        last_vertex[k0 + 2],
                        last_vertex[k0 + 3],
                    ]);
                    for i in 0..vertex_count {
                        let raw = u32::from_le_bytes([
                            lanes[0][i],
                            lanes[1][i],
                            lanes[2][i],
                            lanes[3][i],
                        ]);
                        let unrot = raw.rotate_right((rot & 31) as u32);
                        prev ^= unrot;
                        let bytes = prev.to_le_bytes();
                        transposed[i * vertex_size + k0..i * vertex_size + k0 + 4]
                            .copy_from_slice(&bytes);
                    }
                }
                2 => {
                    // Constant 4-byte value = last_vertex
                    for i in 0..vertex_count {
                        transposed[i * vertex_size + k0..i * vertex_size + k0 + 4]
                            .copy_from_slice(&last_vertex[k0..k0 + 4]);
                    }
                }
                other => return Err(format!("unsupported meshopt v1 channel mode {other}")),
            }
        }
    }

    let used = vertex_count * vertex_size;
    out_block[..used].copy_from_slice(&transposed[..used]);
    if vertex_count > 0 {
        last_vertex.copy_from_slice(&transposed[(vertex_count - 1) * vertex_size..used]);
    }
    Ok(())
}

pub fn decode_vertex_buffer(
    vertex_count: usize,
    vertex_size: usize,
    src: &[u8],
) -> Result<Vec<u8>, String> {
    if vertex_size == 0 || vertex_size > 256 || vertex_size % 4 != 0 {
        return Err(format!("invalid meshopt vertex_size {vertex_size}"));
    }
    let out_bytes = vertex_count
        .checked_mul(vertex_size)
        .ok_or_else(|| "meshopt vertex buffer size overflow".to_string())?;
    if out_bytes > MAX_DECODED_BUFFER_BYTES {
        return Err(format!("meshopt vertex buffer {out_bytes} exceeds limit"));
    }
    // Meshoptimizer vertex codec ALWAYS reserves a tail of `max(vertex_size, 32)` bytes
    // (kTailMaxSize = 32 in vertexcodec.cpp) with the initial `last_vertex` in the final `vertex_size` bytes!
    let tail_size = vertex_size.max(TAIL_MAX_SIZE);
    if src.len() < 1 + tail_size {
        return Err("meshopt vertex buffer shorter than header+tail".to_string());
    }
    let header = src[0];
    if (header & 0xf0) != VERTEX_HEADER {
        return Err(format!("invalid meshopt vertex header 0x{header:02x}"));
    }
    let version = header & 0x0f;
    if version > 1 {
        return Err(format!("unsupported meshopt vertex version {version}"));
    }

    let data_end = src.len() - tail_size;
    let body = &src[1..data_end];
    let mut last_vertex = vec![0u8; vertex_size];
    last_vertex.copy_from_slice(&src[src.len() - vertex_size..]);

    let block_size = get_vertex_block_size(vertex_size);
    let mut out = vec![0u8; out_bytes];
    let mut pos = 0usize;
    let mut offset = 0usize;

    while offset < vertex_count {
        let count = (vertex_count - offset).min(block_size);
        let dst_slice = &mut out[offset * vertex_size..(offset + count) * vertex_size];
        decode_vertex_block(
            body,
            &mut pos,
            dst_slice,
            count,
            vertex_size,
            &mut last_vertex,
            version,
        )?;
        offset += count;
    }
    if pos != body.len() {
        return Err(format!(
            "meshopt vertex stream trailing bytes: consumed {pos} of {}",
            body.len()
        ));
    }
    Ok(out)
}

pub fn decode_index_buffer(
    index_count: usize,
    index_size: usize,
    src: &[u8],
) -> Result<Vec<u8>, String> {
    if index_count % 3 != 0 || (index_size != 2 && index_size != 4) {
        return Err(format!(
            "invalid meshopt TRIANGLES params count={index_count} size={index_size}"
        ));
    }
    let out_bytes = index_count
        .checked_mul(index_size)
        .ok_or_else(|| "meshopt index buffer overflow".to_string())?;
    if out_bytes > MAX_DECODED_BUFFER_BYTES {
        return Err(format!("meshopt index buffer {out_bytes} exceeds limit"));
    }
    let tri_count = index_count / 3;
    if src.len() < 1 + tri_count + 16 {
        return Err("meshopt TRIANGLES buffer too short".to_string());
    }
    let header = src[0];
    if (header & 0xf0) != INDEX_HEADER {
        return Err(format!("invalid meshopt index header 0x{header:02x}"));
    }
    let version = header & 0x0f;
    if version > 1 {
        return Err(format!("unsupported meshopt index version {version}"));
    }

    let code = &src[1..1 + tri_count];
    let data = &src[1 + tri_count..src.len() - 16];
    let codeaux_table = &src[src.len() - 16..];

    let mut pos = 0usize;
    let mut edgefifo = [[u32::MAX; 2]; 16];
    let mut edgefifo_off = 0usize;
    let mut vertexfifo = [u32::MAX; 16];
    let mut vertexfifo_off = 0usize;
    let mut next = 0u32;
    let mut last = 0u32;
    let fecmax: u32 = if version >= 1 { 13 } else { 15 };

    let push_edge = |ef: &mut [[u32; 2]; 16], eo: &mut usize, a: u32, b: u32| {
        ef[*eo] = [a, b];
        *eo = (*eo + 1) & 15;
    };
    let push_vertex = |vf: &mut [u32; 16], vo: &mut usize, v: u32, cond: bool| {
        if cond {
            vf[*vo] = v;
            *vo = (*vo + 1) & 15;
        }
    };

    let mut out = Vec::with_capacity(out_bytes);
    let mut emit_tri = |a: u32, b: u32, c: u32| {
        if index_size == 2 {
            out.extend_from_slice(&(a as u16).to_le_bytes());
            out.extend_from_slice(&(b as u16).to_le_bytes());
            out.extend_from_slice(&(c as u16).to_le_bytes());
        } else {
            out.extend_from_slice(&a.to_le_bytes());
            out.extend_from_slice(&b.to_le_bytes());
            out.extend_from_slice(&c.to_le_bytes());
        }
    };

    for &ci in code {
        if ci < 0xf0 {
            let fe = (ci >> 4) as usize;
            let [a, b] = edgefifo[(edgefifo_off.wrapping_sub(1 + fe)) & 15];
            let fec = (ci & 15) as u32;
            let c = if fec < fecmax {
                let cf = vertexfifo[(vertexfifo_off.wrapping_sub(1 + fec as usize)) & 15];
                let fec0 = fec == 0;
                let c_val = if fec0 {
                    let v = next;
                    next = next.wrapping_add(1);
                    v
                } else {
                    cf
                };
                push_vertex(&mut vertexfifo, &mut vertexfifo_off, c_val, fec0);
                c_val
            } else {
                let c_val = if fec != 15 {
                    last.wrapping_add((fec as i32 * 2 - 27) as u32)
                } else {
                    let v = read_varint(data, &mut pos)?;
                    last.wrapping_add(unzigzag32(v))
                };
                last = c_val;
                push_vertex(&mut vertexfifo, &mut vertexfifo_off, c_val, true);
                c_val
            };
            push_edge(&mut edgefifo, &mut edgefifo_off, c, b);
            push_edge(&mut edgefifo, &mut edgefifo_off, a, c);
            emit_tri(a, b, c);
        } else if ci < 0xfe {
            let codeaux = codeaux_table[(ci & 15) as usize];
            let feb = (codeaux >> 4) as usize;
            let fec = (codeaux & 15) as usize;
            let a = next;
            next = next.wrapping_add(1);
            let bf = vertexfifo[(vertexfifo_off.wrapping_sub(feb)) & 15];
            let feb0 = feb == 0;
            let b = if feb0 {
                let v = next;
                next = next.wrapping_add(1);
                v
            } else {
                bf
            };
            let cf = vertexfifo[(vertexfifo_off.wrapping_sub(fec)) & 15];
            let fec0 = fec == 0;
            let c = if fec0 {
                let v = next;
                next = next.wrapping_add(1);
                v
            } else {
                cf
            };
            emit_tri(a, b, c);
            push_vertex(&mut vertexfifo, &mut vertexfifo_off, a, true);
            push_vertex(&mut vertexfifo, &mut vertexfifo_off, b, feb0);
            push_vertex(&mut vertexfifo, &mut vertexfifo_off, c, fec0);
            push_edge(&mut edgefifo, &mut edgefifo_off, b, a);
            push_edge(&mut edgefifo, &mut edgefifo_off, c, b);
            push_edge(&mut edgefifo, &mut edgefifo_off, a, c);
        } else {
            let codeaux = *data
                .get(pos)
                .ok_or_else(|| "meshopt index codeaux EOF".to_string())?;
            pos += 1;
            let fea = if ci == 0xfe { 0 } else { 15 };
            let feb = (codeaux >> 4) as usize;
            let fec = (codeaux & 15) as usize;
            if codeaux == 0 {
                next = 0;
            }
            let mut a = if fea == 0 {
                let v = next;
                next = next.wrapping_add(1);
                v
            } else {
                0
            };
            let mut b = if feb == 0 {
                let v = next;
                next = next.wrapping_add(1);
                v
            } else {
                vertexfifo[(vertexfifo_off.wrapping_sub(feb)) & 15]
            };
            let mut c = if fec == 0 {
                let v = next;
                next = next.wrapping_add(1);
                v
            } else {
                vertexfifo[(vertexfifo_off.wrapping_sub(fec)) & 15]
            };
            if fea == 15 {
                let v = read_varint(data, &mut pos)?;
                a = last.wrapping_add(unzigzag32(v));
                last = a;
            }
            if feb == 15 {
                let v = read_varint(data, &mut pos)?;
                b = last.wrapping_add(unzigzag32(v));
                last = b;
            }
            if fec == 15 {
                let v = read_varint(data, &mut pos)?;
                c = last.wrapping_add(unzigzag32(v));
                last = c;
            }
            emit_tri(a, b, c);
            push_vertex(&mut vertexfifo, &mut vertexfifo_off, a, true);
            push_vertex(&mut vertexfifo, &mut vertexfifo_off, b, feb == 0 || feb == 15);
            push_vertex(&mut vertexfifo, &mut vertexfifo_off, c, fec == 0 || fec == 15);
            push_edge(&mut edgefifo, &mut edgefifo_off, b, a);
            push_edge(&mut edgefifo, &mut edgefifo_off, c, b);
            push_edge(&mut edgefifo, &mut edgefifo_off, a, c);
        }
    }

    if pos != data.len() {
        return Err(format!(
            "meshopt TRIANGLES trailing data: consumed {pos} of {}",
            data.len()
        ));
    }
    Ok(out)
}

pub fn decode_index_sequence(
    index_count: usize,
    index_size: usize,
    src: &[u8],
) -> Result<Vec<u8>, String> {
    if index_size != 2 && index_size != 4 {
        return Err(format!("invalid meshopt INDICES size {index_size}"));
    }
    let out_bytes = index_count
        .checked_mul(index_size)
        .ok_or_else(|| "meshopt index sequence overflow".to_string())?;
    if out_bytes > MAX_DECODED_BUFFER_BYTES {
        return Err(format!("meshopt index sequence {out_bytes} exceeds limit"));
    }
    if src.len() < 5 {
        return Err("meshopt INDICES buffer too short".to_string());
    }
    let header = src[0];
    if (header & 0xf0) != INDEX_SEQ_HEADER {
        return Err(format!("invalid meshopt INDICES header 0x{header:02x}"));
    }
    let version = header & 0x0f;
    if version > 1 {
        return Err(format!("unsupported meshopt INDICES version {version}"));
    }
    let body = &src[1..src.len() - 4];
    let tail = u32::from_le_bytes([
        src[src.len() - 4],
        src[src.len() - 3],
        src[src.len() - 2],
        src[src.len() - 1],
    ]);
    let baseline_bits = (tail & 0x0f) as u32;
    let mut last = [0u32, 0u32];
    let mut current = 0usize;
    let mut pos = 0usize;
    let mut out = Vec::with_capacity(out_bytes);

    for _ in 0..index_count {
        let v = read_varint(body, &mut pos)?;
        let op = v & 1;
        let d = v >> 1;
        if op == 1 {
            current ^= 1;
        }
        let delta = unzigzag32(d);
        let idx = last[current].wrapping_add(delta.wrapping_add(baseline_bits));
        last[current] = idx;
        if index_size == 2 {
            out.extend_from_slice(&(idx as u16).to_le_bytes());
        } else {
            out.extend_from_slice(&idx.to_le_bytes());
        }
    }
    Ok(out)
}

pub fn apply_meshopt_filter(
    data: &mut [u8],
    count: usize,
    stride: usize,
    filter: &str,
) -> Result<(), String> {
    match filter {
        "NONE" | "" => Ok(()),
        "EXPONENTIAL" => {
            if stride % 4 != 0 {
                return Err(format!("EXPONENTIAL filter requires stride%4==0, got {stride}"));
            }
            for chunk in data.chunks_exact_mut(4) {
                let v = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                let e = (v as i32) >> 24;
                let m = ((v << 8) as i32) >> 8;
                let f = (m as f32) * (2.0f32).powi(e);
                chunk.copy_from_slice(&f.to_le_bytes());
            }
            Ok(())
        }
        "OCTAHEDRAL" => {
            if stride != 4 && stride != 8 {
                return Err(format!("OCTAHEDRAL filter requires stride 4 or 8, got {stride}"));
            }
            for i in 0..count {
                let base = i * stride;
                if stride == 4 {
                    let x = data[base] as i8 as f32;
                    let y = data[base + 1] as i8 as f32;
                    let one = data[base + 2] as i8 as f32;
                    let z = one - x.abs() - y.abs();
                    let t = (-z).max(0.0);
                    let fx = x + if x >= 0.0 { -t } else { t };
                    let fy = y + if y >= 0.0 { -t } else { t };
                    let len = (fx * fx + fy * fy + z * z).sqrt().max(1e-12);
                    let scale = 127.0 / len;
                    data[base] = (fx * scale).round().clamp(-127.0, 127.0) as i8 as u8;
                    data[base + 1] = (fy * scale).round().clamp(-127.0, 127.0) as i8 as u8;
                    data[base + 2] = (z * scale).round().clamp(-127.0, 127.0) as i8 as u8;
                } else {
                    let x = i16::from_le_bytes([data[base], data[base + 1]]) as f32;
                    let y = i16::from_le_bytes([data[base + 2], data[base + 3]]) as f32;
                    let one = i16::from_le_bytes([data[base + 4], data[base + 5]]) as f32;
                    let z = one - x.abs() - y.abs();
                    let t = (-z).max(0.0);
                    let fx = x + if x >= 0.0 { -t } else { t };
                    let fy = y + if y >= 0.0 { -t } else { t };
                    let len = (fx * fx + fy * fy + z * z).sqrt().max(1e-12);
                    let scale = 32767.0 / len;
                    let rx = (fx * scale).round().clamp(-32767.0, 32767.0) as i16;
                    let ry = (fy * scale).round().clamp(-32767.0, 32767.0) as i16;
                    let rz = (z * scale).round().clamp(-32767.0, 32767.0) as i16;
                    data[base..base + 2].copy_from_slice(&rx.to_le_bytes());
                    data[base + 2..base + 4].copy_from_slice(&ry.to_le_bytes());
                    data[base + 4..base + 6].copy_from_slice(&rz.to_le_bytes());
                }
            }
            Ok(())
        }
        "QUATERNION" => {
            if stride != 8 {
                return Err(format!("QUATERNION filter requires stride 8, got {stride}"));
            }
            let inv_sqrt2 = std::f32::consts::FRAC_1_SQRT_2;
            for i in 0..count {
                let base = i * 8;
                let ix = i16::from_le_bytes([data[base], data[base + 1]]);
                let iy = i16::from_le_bytes([data[base + 2], data[base + 3]]);
                let iz = i16::from_le_bytes([data[base + 4], data[base + 5]]);
                let iw = i16::from_le_bytes([data[base + 6], data[base + 7]]);
                let sf = (iw | 3) as f32;
                let scale = inv_sqrt2 / sf.max(1.0);
                let x = ix as f32 * scale;
                let y = iy as f32 * scale;
                let z = iz as f32 * scale;
                let w = (1.0 - x * x - y * y - z * z).max(0.0).sqrt();
                let max_comp = (iw & 3) as usize;
                let mut q = [0.0f32; 4];
                q[(max_comp + 1) & 3] = x;
                q[(max_comp + 2) & 3] = y;
                q[(max_comp + 3) & 3] = z;
                q[max_comp] = w;
                for k in 0..4 {
                    let s = (q[k] * 32767.0).round().clamp(-32767.0, 32767.0) as i16;
                    data[base + k * 2..base + k * 2 + 2].copy_from_slice(&s.to_le_bytes());
                }
            }
            Ok(())
        }
        other => Err(format!("unsupported meshopt filter '{other}'")),
    }
}

fn component_size(comp_type: u64) -> Option<usize> {
    match comp_type {
        5120 | 5121 => Some(1),
        5122 | 5123 => Some(2),
        5125 | 5126 => Some(4),
        _ => None,
    }
}

fn type_components(acc_type: &str) -> Option<usize> {
    match acc_type {
        "SCALAR" => Some(1),
        "VEC2" => Some(2),
        "VEC3" => Some(3),
        "VEC4" => Some(4),
        "MAT2" => Some(4),
        "MAT3" => Some(9),
        "MAT4" => Some(16),
        _ => None,
    }
}

fn read_component_as_f32(bytes: &[u8], comp_type: u64, normalized: bool) -> f32 {
    match comp_type {
        5120 => {
            let v = bytes[0] as i8 as f32;
            if normalized {
                (v / 127.0).max(-1.0)
            } else {
                v
            }
        }
        5121 => {
            let v = bytes[0] as f32;
            if normalized { v / 255.0 } else { v }
        }
        5122 => {
            let v = i16::from_le_bytes([bytes[0], bytes[1]]) as f32;
            if normalized {
                (v / 32767.0).max(-1.0)
            } else {
                v
            }
        }
        5123 => {
            let v = u16::from_le_bytes([bytes[0], bytes[1]]) as f32;
            if normalized { v / 65535.0 } else { v }
        }
        5126 => f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
        _ => 0.0,
    }
}

/// If a GLB/glTF uses `EXT_meshopt_compression` or `KHR_mesh_quantization`, decodes all compressed
/// bufferViews and dequantizes integer vertex attributes in pure Safe Rust, returning a freshly
/// packed standard GLB 2.0 byte buffer ready for strict `gltf 1.4.1` validation!
/// Returns `Ok(None)` if neither extension is present (zero overhead for standard GLB/VRM files).
pub fn maybe_preprocess_meshopt_and_quantization(
    raw: &[u8],
    base_dir: Option<&Path>,
    path_str: &str,
) -> Result<Option<Vec<u8>>, AssetError> {
    let err = |msg: String| AssetError::Gltf {
        path: path_str.to_string(),
        message: msg,
    };

    let (mut json_val, mut orig_bin): (Value, Option<Vec<u8>>) =
        if raw.len() >= 12 && &raw[0..4] == b"glTF" {
            let declared_len = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]) as usize;
            if declared_len > raw.len() || declared_len < 20 {
                return Ok(None);
            }
            let json_len = u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]) as usize;
            let json_ty = u32::from_le_bytes([raw[16], raw[17], raw[18], raw[19]]);
            if json_ty != 0x4E4F_534A || 20 + json_len > declared_len {
                return Ok(None);
            }
            let jv: Value = serde_json::from_slice(&raw[20..20 + json_len])
                .map_err(|e| err(format!("meshopt JSON parse: {e}")))?;
            let bin_off = 20 + json_len;
            let bin_data = if bin_off + 8 <= declared_len {
                let blen = u32::from_le_bytes([
                    raw[bin_off],
                    raw[bin_off + 1],
                    raw[bin_off + 2],
                    raw[bin_off + 3],
                ]) as usize;
                let bty = u32::from_le_bytes([
                    raw[bin_off + 4],
                    raw[bin_off + 5],
                    raw[bin_off + 6],
                    raw[bin_off + 7],
                ]);
                if bty == 0x004E_4942 && bin_off + 8 + blen <= declared_len {
                    Some(raw[bin_off + 8..bin_off + 8 + blen].to_vec())
                } else {
                    None
                }
            } else {
                None
            };
            (jv, bin_data)
        } else {
            let Ok(jv) = serde_json::from_slice::<Value>(raw) else {
                return Ok(None);
            };
            (jv, None)
        };

    let has_ext = |name: &str| -> bool {
        let in_arr = |key: &str| {
            json_val
                .get(key)
                .and_then(|v| v.as_array())
                .is_some_and(|arr| arr.iter().any(|x| x.as_str() == Some(name)))
        };
        in_arr("extensionsRequired") || in_arr("extensionsUsed")
    };
    let uses_meshopt = has_ext("EXT_meshopt_compression")
        || json_val
            .get("bufferViews")
            .and_then(|v| v.as_array())
            .is_some_and(|bvs| {
                bvs.iter().any(|bv| {
                    bv.get("extensions")
                        .and_then(|e| e.get("EXT_meshopt_compression"))
                        .is_some()
                })
            });
    let uses_quant = has_ext("KHR_mesh_quantization");
    if !uses_meshopt && !uses_quant {
        return Ok(None);
    }

    // Load all referenced source buffers into memory (GLB BIN chunk, data URI, or relative file).
    let buf_defs = json_val
        .get("buffers")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    let mut loaded_buffers: Vec<Vec<u8>> = Vec::with_capacity(buf_defs.len());
    for (bi, bdef) in buf_defs.iter().enumerate() {
        let is_fallback = bdef
            .get("extensions")
            .and_then(|e| e.get("EXT_meshopt_compression"))
            .and_then(|m| m.get("fallback"))
            .and_then(|f| f.as_bool())
            .unwrap_or(false);
        if let Some(uri) = bdef.get("uri").and_then(|v| v.as_str()) {
            if uri.starts_with("data:") {
                let Some((_, b64)) = uri.split_once(";base64,") else {
                    return Err(err(format!("unsupported non-base64 data URI in buffer[{bi}]")));
                };
                loaded_buffers.push(decode_base64_simple(b64).map_err(err)?);
            } else if let Some(dir) = base_dir {
                let p = dir.join(uri);
                let data = std::fs::read(&p)
                    .map_err(|e| err(format!("failed reading external buffer '{uri}': {e}")))?;
                loaded_buffers.push(data);
            } else {
                loaded_buffers.push(Vec::new());
            }
        } else if bi == 0 && orig_bin.is_some() {
            loaded_buffers.push(orig_bin.take().unwrap_or_default());
        } else if is_fallback {
            loaded_buffers.push(Vec::new());
        } else {
            loaded_buffers.push(Vec::new());
        }
    }

    // Pack all surviving uncompressed bufferViews + newly decoded bufferViews into a single unified BIN!
    let mut unified_bin: Vec<u8> = Vec::new();
    let append_aligned = |bin: &mut Vec<u8>, bytes: &[u8]| -> usize {
        while bin.len() % 4 != 0 {
            bin.push(0);
        }
        let off = bin.len();
        bin.extend_from_slice(bytes);
        while bin.len() % 4 != 0 {
            bin.push(0);
        }
        off
    };

    let bvs = json_val
        .get_mut("bufferViews")
        .and_then(|v| v.as_array_mut())
        .ok_or_else(|| err("glTF missing bufferViews".into()))?;

    for (bvi, bv) in bvs.iter_mut().enumerate() {
        let Some(bv_obj) = bv.as_object_mut() else {
            continue;
        };
        let meshopt_ext = bv_obj
            .get("extensions")
            .and_then(|e| e.get("EXT_meshopt_compression"))
            .cloned();

        if let Some(mo) = meshopt_ext {
            let src_buf_idx = mo
                .get("buffer")
                .and_then(|v| v.as_u64())
                .ok_or_else(|| err(format!("bufferView[{bvi}] meshopt missing buffer")))?
                as usize;
            let src_off = mo.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            let src_len = mo
                .get("byteLength")
                .and_then(|v| v.as_u64())
                .ok_or_else(|| err(format!("bufferView[{bvi}] meshopt missing byteLength")))?
                as usize;
            let stride = mo
                .get("byteStride")
                .and_then(|v| v.as_u64())
                .ok_or_else(|| err(format!("bufferView[{bvi}] meshopt missing byteStride")))?
                as usize;
            let count = mo
                .get("count")
                .and_then(|v| v.as_u64())
                .ok_or_else(|| err(format!("bufferView[{bvi}] meshopt missing count")))?
                as usize;
            let mode = mo
                .get("mode")
                .and_then(|v| v.as_str())
                .ok_or_else(|| err(format!("bufferView[{bvi}] meshopt missing mode")))?;
            let filter = mo.get("filter").and_then(|v| v.as_str()).unwrap_or("NONE");

            let src_buf = loaded_buffers
                .get(src_buf_idx)
                .ok_or_else(|| err(format!("bufferView[{bvi}] meshopt buffer[{src_buf_idx}] OOB")))?;
            let src_end = src_off
                .checked_add(src_len)
                .ok_or_else(|| err("meshopt source range overflow".into()))?;
            let src_slice = src_buf.get(src_off..src_end).ok_or_else(|| {
                err(format!(
                    "bufferView[{bvi}] meshopt slice {src_off}..{src_end} exceeds buffer len {}",
                    src_buf.len()
                ))
            })?;

            let mut decoded = match mode {
                "ATTRIBUTES" => decode_vertex_buffer(count, stride, src_slice),
                "TRIANGLES" => decode_index_buffer(count, stride, src_slice),
                "INDICES" => decode_index_sequence(count, stride, src_slice),
                other => Err(format!("unsupported EXT_meshopt_compression mode '{other}'")),
            }
            .map_err(|m| err(format!("bufferView[{bvi}] {m}")))?;

            apply_meshopt_filter(&mut decoded, count, stride, filter)
                .map_err(|m| err(format!("bufferView[{bvi}] {m}")))?;

            let new_off = append_aligned(&mut unified_bin, &decoded);
            bv_obj.insert("buffer".into(), json!(0));
            bv_obj.insert("byteOffset".into(), json!(new_off));
            bv_obj.insert("byteLength".into(), json!(decoded.len()));
            if mode == "ATTRIBUTES" {
                bv_obj.insert("byteStride".into(), json!(stride));
            } else {
                bv_obj.remove("byteStride");
            }
            if let Some(exts) = bv_obj.get_mut("extensions").and_then(|v| v.as_object_mut()) {
                exts.remove("EXT_meshopt_compression");
                if exts.is_empty() {
                    bv_obj.remove("extensions");
                }
            }
        } else {
            // Copy uncompressed bufferView slice (e.g. PNG/JPEG images or raw attributes) into unified BIN
            let src_buf_idx = bv_obj.get("buffer").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            let src_off = bv_obj.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            let src_len = bv_obj.get("byteLength").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            let src_buf = loaded_buffers.get(src_buf_idx).ok_or_else(|| {
                err(format!("bufferView[{bvi}] buffer[{src_buf_idx}] out of bounds"))
            })?;
            let src_end = src_off
                .checked_add(src_len)
                .ok_or_else(|| err("bufferView range overflow".into()))?;
            let slice = src_buf.get(src_off..src_end).ok_or_else(|| {
                err(format!(
                    "bufferView[{bvi}] range {src_off}..{src_end} exceeds buffer len {}",
                    src_buf.len()
                ))
            })?;
            let new_off = append_aligned(&mut unified_bin, slice);
            bv_obj.insert("buffer".into(), json!(0));
            bv_obj.insert("byteOffset".into(), json!(new_off));
        }
    }

    // Dequantize KHR_mesh_quantization accessors (integer POSITION/NORMAL/TANGENT/TEXCOORD_0/morphs -> F32)
    let mut quant_acc_indices: HashSet<usize> = HashSet::new();
    if let Some(meshes) = json_val.get("meshes").and_then(|v| v.as_array()) {
        for mesh in meshes {
            if let Some(prims) = mesh.get("primitives").and_then(|v| v.as_array()) {
                for prim in prims {
                    if let Some(attrs) = prim.get("attributes").and_then(|v| v.as_object()) {
                        for (sem, acc_v) in attrs {
                            if (sem == "POSITION"
                                || sem == "NORMAL"
                                || sem == "TANGENT"
                                || sem.starts_with("TEXCOORD_"))
                                && let Some(ai) = acc_v.as_u64()
                            {
                                quant_acc_indices.insert(ai as usize);
                            }
                        }
                    }
                    if let Some(targets) = prim.get("targets").and_then(|v| v.as_array()) {
                        for tgt in targets {
                            if let Some(tobj) = tgt.as_object() {
                                for acc_v in tobj.values() {
                                    if let Some(ai) = acc_v.as_u64() {
                                        quant_acc_indices.insert(ai as usize);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let bv_snapshot = json_val
        .get("bufferViews")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    let mut new_bvs: Vec<Value> = Vec::new();
    let base_bv_count = bv_snapshot.len();

    if let Some(accessors) = json_val.get_mut("accessors").and_then(|v| v.as_array_mut()) {
        for &ai in &quant_acc_indices {
            let Some(acc_obj) = accessors.get_mut(ai).and_then(|v| v.as_object_mut()) else {
                continue;
            };
            let comp_ty = acc_obj.get("componentType").and_then(|v| v.as_u64()).unwrap_or(5126);
            if comp_ty == 5126 {
                continue;
            }
            let Some(csize) = component_size(comp_ty) else {
                continue;
            };
            let acc_type = acc_obj
                .get("type")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let Some(ncomp) = type_components(&acc_type) else {
                continue;
            };
            let normalized = acc_obj
                .get("normalized")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let count = acc_obj.get("count").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            let acc_off = acc_obj.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            let Some(bvi) = acc_obj.get("bufferView").and_then(|v| v.as_u64()).map(|v| v as usize) else {
                continue;
            };
            let Some(bv_meta) = bv_snapshot.get(bvi) else {
                continue;
            };
            let bv_off = bv_meta.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            let bv_stride = bv_meta
                .get("byteStride")
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
                .unwrap_or(csize * ncomp);

            let mut f32_bytes = Vec::with_capacity(count * ncomp * 4);
            let mut min_vals = vec![f32::INFINITY; ncomp];
            let mut max_vals = vec![f32::NEG_INFINITY; ncomp];
            for ei in 0..count {
                let elem_start = bv_off + acc_off + ei * bv_stride;
                for c in 0..ncomp {
                    let cs = elem_start + c * csize;
                    let slice = unified_bin.get(cs..cs + csize).ok_or_else(|| {
                        err(format!("quantized accessor[{ai}] element {ei} out of bounds"))
                    })?;
                    let fv = read_component_as_f32(slice, comp_ty, normalized);
                    min_vals[c] = min_vals[c].min(fv);
                    max_vals[c] = max_vals[c].max(fv);
                    f32_bytes.extend_from_slice(&fv.to_le_bytes());
                }
            }
            let new_off = append_aligned(&mut unified_bin, &f32_bytes);
            let new_bvi = base_bv_count + new_bvs.len();
            new_bvs.push(json!({
                "buffer": 0,
                "byteOffset": new_off,
                "byteLength": f32_bytes.len(),
                "target": 34962
            }));
            acc_obj.insert("bufferView".into(), json!(new_bvi));
            acc_obj.insert("byteOffset".into(), json!(0));
            acc_obj.insert("componentType".into(), json!(5126));
            acc_obj.remove("normalized");
            if count > 0 && acc_obj.contains_key("min") {
                acc_obj.insert("min".into(), json!(min_vals));
            }
            if count > 0 && acc_obj.contains_key("max") {
                acc_obj.insert("max".into(), json!(max_vals));
            }
        }
    }

    if !new_bvs.is_empty()
        && let Some(bvs_arr) = json_val.get_mut("bufferViews").and_then(|v| v.as_array_mut())
    {
        bvs_arr.extend(new_bvs);
    }

    // Replace buffers array with the single unified BIN buffer and strip handled extension names!
    json_val["buffers"] = json!([{ "byteLength": unified_bin.len() }]);
    for key in ["extensionsRequired", "extensionsUsed"] {
        if let Some(arr) = json_val.get_mut(key).and_then(|v| v.as_array_mut()) {
            arr.retain(|v| {
                !matches!(
                    v.as_str(),
                    Some("EXT_meshopt_compression") | Some("KHR_mesh_quantization")
                )
            });
            if arr.is_empty() {
                if let Some(root_obj) = json_val.as_object_mut() {
                    root_obj.remove(key);
                }
            }
        }
    }

    // Pack as strictly 4-byte-aligned standard GLB 2.0
    let mut json_bytes = serde_json::to_vec(&json_val)
        .map_err(|e| err(format!("serialize decoded glTF JSON: {e}")))?;
    while json_bytes.len() % 4 != 0 {
        json_bytes.push(b' ');
    }
    while unified_bin.len() % 4 != 0 {
        unified_bin.push(0);
    }
    let total_len = 12 + 8 + json_bytes.len() + 8 + unified_bin.len();
    let mut glb = Vec::with_capacity(total_len);
    glb.extend_from_slice(b"glTF");
    glb.extend_from_slice(&2u32.to_le_bytes());
    glb.extend_from_slice(&(total_len as u32).to_le_bytes());
    glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
    glb.extend_from_slice(&json_bytes);
    glb.extend_from_slice(&(unified_bin.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x004E_4942u32.to_le_bytes());
    glb.extend_from_slice(&unified_bin);

    Ok(Some(glb))
}

fn decode_base64_simple(input: &str) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity((input.len() * 3) / 4);
    let mut buf = 0u32;
    let mut bits = 0u32;
    for b in input.bytes() {
        let val = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' | b'\n' | b'\r' | b' ' | b'\t' => continue,
            _ => return Err(format!("invalid base64 byte 0x{b:02x}")),
        };
        buf = (buf << 6) | (val as u32);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xff) as u8);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pack_glb(json_val: &Value, bin: &[u8]) -> Vec<u8> {
        let mut jb = serde_json::to_vec(json_val).unwrap();
        while jb.len() % 4 != 0 {
            jb.push(b' ');
        }
        let mut bb = bin.to_vec();
        while bb.len() % 4 != 0 {
            bb.push(0);
        }
        let total = 12 + 8 + jb.len() + 8 + bb.len();
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(b"glTF");
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&(total as u32).to_le_bytes());
        out.extend_from_slice(&(jb.len() as u32).to_le_bytes());
        out.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
        out.extend_from_slice(&jb);
        out.extend_from_slice(&(bb.len() as u32).to_le_bytes());
        out.extend_from_slice(&0x004E_4942u32.to_le_bytes());
        out.extend_from_slice(&bb);
        out
    }

    #[test]
    fn quantized_glb_dequantizes_and_loads_cleanly() {
        // 3 vertices with SNORM i16 POSITION (6 bytes + 2 pad = stride 8), SNORM i8 NORMAL (4 bytes),
        // UNORM u16 TEXCOORD_0 (4 bytes), u16 indices (6 bytes)
        let mut bin = Vec::new();
        let pos_i16: [[i16; 4]; 3] = [
            [0, 0, 0, 0],
            [32767, 0, 0, 0],
            [0, 32767, 0, 0],
        ];
        for p in pos_i16 {
            for c in p {
                bin.extend_from_slice(&c.to_le_bytes());
            }
        }
        let pos_len = bin.len();
        let nrm_offset = bin.len();
        for _ in 0..3 {
            bin.extend_from_slice(&[0u8, 0u8, 127u8, 0u8]);
        }
        let nrm_len = bin.len() - nrm_offset;
        let uv_offset = bin.len();
        for (u, v) in [(0u16, 0u16), (65535u16, 0u16), (0u16, 65535u16)] {
            bin.extend_from_slice(&u.to_le_bytes());
            bin.extend_from_slice(&v.to_le_bytes());
        }
        let uv_len = bin.len() - uv_offset;
        let idx_offset = bin.len();
        for i in [0u16, 1, 2] {
            bin.extend_from_slice(&i.to_le_bytes());
        }
        let idx_len = bin.len() - idx_offset;

        let gltf_json = json!({
            "asset": { "version": "2.0" },
            "extensionsUsed": ["KHR_mesh_quantization"],
            "extensionsRequired": ["KHR_mesh_quantization"],
            "scene": 0,
            "scenes": [{ "nodes": [0] }],
            "nodes": [{ "mesh": 0 }],
            "buffers": [{ "byteLength": bin.len() }],
            "bufferViews": [
                { "buffer": 0, "byteOffset": 0, "byteLength": pos_len, "byteStride": 8 },
                { "buffer": 0, "byteOffset": nrm_offset, "byteLength": nrm_len, "byteStride": 4 },
                { "buffer": 0, "byteOffset": uv_offset, "byteLength": uv_len, "byteStride": 4 },
                { "buffer": 0, "byteOffset": idx_offset, "byteLength": idx_len }
            ],
            "accessors": [
                { "bufferView": 0, "componentType": 5122, "normalized": true, "count": 3, "type": "VEC3", "min": [0, 0, 0], "max": [32767, 32767, 0] },
                { "bufferView": 1, "componentType": 5120, "normalized": true, "count": 3, "type": "VEC3" },
                { "bufferView": 2, "componentType": 5123, "normalized": true, "count": 3, "type": "VEC2" },
                { "bufferView": 3, "componentType": 5123, "count": 3, "type": "SCALAR" }
            ],
            "meshes": [{
                "name": "QuantTri",
                "primitives": [{
                    "attributes": { "POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2 },
                    "indices": 3
                }]
            }]
        });

        let raw_glb = pack_glb(&gltf_json, &bin);
        let preprocessed = maybe_preprocess_meshopt_and_quantization(&raw_glb, None, "quant.glb")
            .expect("preprocess quantized GLB")
            .expect("should rewrite quantized GLB");
        let td = tempfile::tempdir().unwrap();
        let path = td.path().join("quant_out.glb");
        std::fs::write(&path, &preprocessed).unwrap();
        let actor =
            crate::load_gltf_or_vrm_actor(&path).expect("load preprocessed quantized GLB");
        assert_eq!(actor.submeshes.len(), 1);
        assert_eq!(actor.submeshes[0].base_positions.len(), 3);
        assert_eq!(actor.submeshes[0].indices, vec![0, 1, 2]);
        assert!((actor.submeshes[0].base_positions[1].x - 1.0).abs() < 1e-4);
        assert!((actor.submeshes[0].base_positions[2].y - 1.0).abs() < 1e-4);
        assert!((actor.submeshes[0].base_normals[0].z - 1.0).abs() < 1e-3);
        assert!((actor.submeshes[0].uvs[1].x - 1.0).abs() < 1e-4);
    }

    #[test]
    fn meshopt_decoders_reject_truncated_or_bad_headers() {
        assert!(decode_vertex_buffer(4, 4, &[]).is_err());
        assert!(decode_vertex_buffer(4, 4, &[0x00, 0x01, 0x02]).is_err());
        assert!(decode_index_buffer(3, 2, &[]).is_err());
        assert!(decode_index_buffer(3, 2, &[0x00, 0x01]).is_err());
        assert!(decode_index_sequence(3, 2, &[]).is_err());

        // Minimal valid v0 vertex stream: 1 vertex of 4 bytes, 4 byte lanes * 1 header byte of 0 (0-bit delta) + 32-byte tail
        let mut vstream = vec![VERTEX_HEADER, 0x00, 0x00, 0x00, 0x00];
        // 32-byte tail: last 4 bytes hold initial last_vertex [10, 20, 30, 40]
        let mut tail = vec![0u8; TAIL_MAX_SIZE];
        tail[TAIL_MAX_SIZE - 4..].copy_from_slice(&[10, 20, 30, 40]);
        vstream.extend_from_slice(&tail);
        let decoded = decode_vertex_buffer(1, 4, &vstream).expect("decode minimal v0 vertex stream");
        assert_eq!(decoded, vec![10, 20, 30, 40]);
    }
}
