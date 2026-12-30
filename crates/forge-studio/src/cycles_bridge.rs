//! Phase 4: Blender 5.3 Cycles Path-Tracing Bridge, 4×4 Showcase Contact Sheet Composer,
//! and Self-Contained Local Stdio Mock Tripo3D MCP Server (`--mock-tripo-mcp`).
//!
//! Security & Reliability Guarantees:
//! - `#![forbid(unsafe_code)]` (inherited from `forge-studio/src/main.rs`)
//! - Zero command/script string interpolation: all paths and render parameters are serialized
//!   to a `scene_params.json` file read by a static Python driver inside a RAII `tempfile::tempdir()`.
//! - Bounded process timeout with RAII `ChildGuard` (always kills & reaps on timeout or error).
//! - All output paths are validated through `resolve_sandboxed_path`.

use crate::studio_state::resolve_sandboxed_path;
use forge_assets::ForgeActor;
use forge_core::{ExternalMcpConfig, ExternalMcpTransport};
use forge_mcp::{ExternalMcpHost, JsonRpcResponse, parse_jsonrpc_request};
use forge_physics::SimulationEngine;
use forge_render::OrbitCamera;
use glam::{Mat4, Vec3};
use image::{ImageBuffer, Rgba, RgbaImage, imageops::FilterType};
use serde_json::{Value, json};
use std::fmt::Write as FmtWrite;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

const CYCLES_RENDER_TIMEOUT: Duration = Duration::from_secs(120);
const BLENDER_VERSION_TIMEOUT: Duration = Duration::from_secs(10);

struct ChildGuard(Child);

impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// Right-handed Y-up (Forge Studio) -> right-handed Z-up (Blender Cycles) conversion (`det = +1`).
#[inline]
pub fn forge_to_blender_pos(p: Vec3) -> [f32; 3] {
    [p.x, -p.z, p.y]
}

#[inline]
pub fn forge_to_blender_normal(n: Vec3) -> [f32; 3] {
    let v = Vec3::new(n.x, -n.z, n.y);
    let len = v.length();
    if len.is_finite() && len > 1e-6 {
        (v / len).to_array()
    } else {
        [0.0, 0.0, 1.0]
    }
}

#[derive(Debug, Clone)]
pub struct CyclesExportStats {
    pub vertices: usize,
    pub triangles: usize,
    pub nan_count: u32,
    pub exported_vertex_alphas: std::collections::HashMap<String, Vec<f32>>,
    pub material_has_vertex_alpha: Vec<bool>,
}

#[derive(Debug, Clone)]
pub struct CyclesError {
    pub message: String,
    pub nan_count: u32,
}

impl CyclesError {
    fn msg(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            nan_count: 0,
        }
    }

    fn with_nans(message: impl Into<String>, nan_count: u32) -> Self {
        Self {
            message: message.into(),
            nan_count,
        }
    }
}

impl std::fmt::Display for CyclesError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

#[derive(Debug, Clone)]
pub struct CyclesRenderResult {
    pub output_path: PathBuf,
    pub blender_version: String,
    pub width: u32,
    pub height: u32,
    pub exported_vertices: usize,
    pub exported_triangles: usize,
    pub luma_span: u8,
    pub nan_count: u32,
}

/// Snapshot of posed/deformed geometry decoupled from `SimulationEngine` so Cycles rendering
/// can execute cleanly on a background thread without blocking the egui/wgpu viewport!
#[derive(Debug, Clone)]
pub struct PosedSceneSnapshot {
    pub actor_name: String,
    pub submeshes: Vec<SnapshotSubmesh>,
    pub materials: Vec<SnapshotMaterial>,
    pub camera_eye: Vec3,
    pub camera_target: Vec3,
    pub camera_fov_y_deg: f32,
    pub exposure: f32,
    pub nan_count: u32,
}

#[derive(Debug, Clone)]
pub struct SnapshotSubmesh {
    pub name: String,
    pub material_index: usize,
    pub positions: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    pub uvs: Vec<[f32; 2]>,
    /// P5-5: Per-vertex `COLOR_0.a` alpha propagated to Blender Cycles `ForgeColorAlpha` attribute!
    pub vertex_alphas: Vec<f32>,
    pub indices: Vec<u32>,
}

#[derive(Debug, Clone)]
pub struct SnapshotMaterial {
    pub name: String,
    pub base_color: [f32; 4],
    pub roughness: f32,
    pub metallic: f32,
    pub alpha_blend: bool,
    pub alpha_cutoff: f32,
    pub albedo_rgba: Option<(u32, u32, Vec<u8>)>,
}

impl PosedSceneSnapshot {
    pub fn capture(
        sim: &SimulationEngine,
        loaded_weapon: Option<&ForgeActor>,
        camera: &OrbitCamera,
        exposure: f32,
    ) -> Self {
        let mut nan_count = 0u32;
        let mut materials: Vec<SnapshotMaterial> = sim
            .actor
            .materials
            .iter()
            .enumerate()
            .map(|(i, m)| SnapshotMaterial {
                name: format!("mat_{i}_{}", sanitize_ident(&m.name)),
                base_color: m.base_color,
                roughness: m.roughness.clamp(0.04, 1.0),
                metallic: m.metallic.clamp(0.0, 1.0),
                alpha_blend: m.alpha_blend,
                alpha_cutoff: m.alpha_cutoff,
                albedo_rgba: m
                    .albedo_tex
                    .as_ref()
                    .map(|t| (t.width, t.height, t.rgba8.clone())),
            })
            .collect();
        if materials.is_empty() {
            materials.push(SnapshotMaterial {
                name: "mat_0_default".into(),
                base_color: [0.85, 0.80, 0.78, 1.0],
                roughness: 0.45,
                metallic: 0.0,
                alpha_blend: false,
                alpha_cutoff: -1.0,
                albedo_rgba: None,
            });
        }

        let mut submeshes = Vec::with_capacity(sim.actor.submeshes.len() + 4);
        for (si, (sm, def)) in sim.actor.submeshes.iter().zip(sim.deformed.iter()).enumerate() {
            if let Some(m) = sim.actor.materials.get(sm.material_index)
                && (m.is_transparent_occluder || m.is_cornea_catchlight)
            {
                continue;
            }
            let mut positions = Vec::with_capacity(def.positions.len());
            let mut normals = Vec::with_capacity(def.normals.len());
            for (&p, &n) in def.positions.iter().zip(def.normals.iter()) {
                if p.is_finite() {
                    positions.push(p);
                } else {
                    nan_count = nan_count.saturating_add(1);
                    positions.push(Vec3::ZERO);
                }
                if n.is_finite() && n.length_squared() > 1e-10 {
                    normals.push(n.normalize());
                } else {
                    if !n.is_finite() {
                        nan_count = nan_count.saturating_add(1);
                    }
                    normals.push(Vec3::Y);
                }
            }
            let uvs: Vec<[f32; 2]> = sm
                .uvs
                .iter()
                .map(|&uv| {
                    if uv.is_finite() {
                        [uv.x, uv.y]
                    } else {
                        nan_count = nan_count.saturating_add(1);
                        [0.0, 0.0]
                    }
                })
                .collect();
            let vertex_alphas: Vec<f32> = (0..def.positions.len())
                .map(|vi| {
                    let a = sm.base_colors.get(vi).map(|c| c[3]).unwrap_or(1.0);
                    if a.is_finite() {
                        a.clamp(0.0, 1.0)
                    } else {
                        nan_count = nan_count.saturating_add(1);
                        1.0
                    }
                })
                .collect();
            submeshes.push(SnapshotSubmesh {
                name: format!("submesh_{si}_{}", sanitize_ident(&sm.name)),
                material_index: sm.material_index.min(materials.len() - 1),
                positions,
                normals,
                uvs,
                vertex_alphas,
                indices: sm.indices.clone(),
            });
        }

        // Include equipped weapon prop transformed to world space when active
        if sim.retarget_metrics.weapon_active
            && let Some(w_actor) = loaded_weapon
        {
            let w_mat = sim.retarget_metrics.weapon_world_mat();
            let base_mat_idx = materials.len();
            for (i, m) in w_actor.materials.iter().enumerate() {
                materials.push(SnapshotMaterial {
                    name: format!("wep_mat_{i}_{}", sanitize_ident(&m.name)),
                    base_color: m.base_color,
                    roughness: m.roughness.clamp(0.04, 1.0),
                    metallic: m.metallic.clamp(0.0, 1.0),
                    alpha_blend: m.alpha_blend,
                    alpha_cutoff: m.alpha_cutoff,
                    albedo_rgba: m
                        .albedo_tex
                        .as_ref()
                        .map(|t| (t.width, t.height, t.rgba8.clone())),
                });
            }
            for (si, sm) in w_actor.submeshes.iter().enumerate() {
                let m: Mat4 = w_mat * sm.static_world_mat;
                let mut positions = Vec::with_capacity(sm.base_positions.len());
                let mut normals = Vec::with_capacity(sm.base_normals.len());
                for (&p, &n) in sm.base_positions.iter().zip(sm.base_normals.iter()) {
                    let wp = m.transform_point3(p);
                    if wp.is_finite() {
                        positions.push(wp);
                    } else {
                        nan_count = nan_count.saturating_add(1);
                        positions.push(Vec3::ZERO);
                    }
                    let wn = m.transform_vector3(n);
                    if wn.is_finite() && wn.length_squared() > 1e-10 {
                        normals.push(wn.normalize());
                    } else {
                        if !wn.is_finite() {
                            nan_count = nan_count.saturating_add(1);
                        }
                        normals.push(Vec3::Y);
                    }
                }
                let uvs: Vec<[f32; 2]> = sm
                    .uvs
                    .iter()
                    .map(|&uv| {
                        if uv.is_finite() {
                            [uv.x, uv.y]
                        } else {
                            nan_count = nan_count.saturating_add(1);
                            [0.0, 0.0]
                        }
                    })
                    .collect();
                let vertex_alphas: Vec<f32> = (0..sm.base_positions.len())
                    .map(|vi| {
                        let a = sm.base_colors.get(vi).map(|c| c[3]).unwrap_or(1.0);
                        if a.is_finite() {
                            a.clamp(0.0, 1.0)
                        } else {
                            nan_count = nan_count.saturating_add(1);
                            1.0
                        }
                    })
                    .collect();
                let mat_i = (base_mat_idx + sm.material_index).min(materials.len() - 1);
                submeshes.push(SnapshotSubmesh {
                    name: format!("weapon_{si}_{}", sanitize_ident(&sm.name)),
                    material_index: mat_i,
                    positions,
                    normals,
                    uvs,
                    vertex_alphas,
                    indices: sm.indices.clone(),
                });
            }
        }

        let eye = camera.eye_pos();
        let target = Vec3::from_array(camera.state.target);
        if !eye.is_finite() {
            nan_count = nan_count.saturating_add(1);
        }
        if !target.is_finite() {
            nan_count = nan_count.saturating_add(1);
        }
        if !camera.state.fov_y_deg.is_finite() {
            nan_count = nan_count.saturating_add(1);
        }
        if !exposure.is_finite() {
            nan_count = nan_count.saturating_add(1);
        }
        Self {
            actor_name: sim.actor.name.clone(),
            submeshes,
            materials,
            camera_eye: if eye.is_finite() {
                eye
            } else {
                Vec3::new(0.0, 1.0, 2.5)
            },
            camera_target: if target.is_finite() {
                target
            } else {
                Vec3::new(0.0, 0.9, 0.0)
            },
            camera_fov_y_deg: if camera.state.fov_y_deg.is_finite() {
                camera.state.fov_y_deg.clamp(15.0, 95.0)
            } else {
                36.0
            },
            exposure: if exposure.is_finite() {
                exposure.clamp(0.25, 3.0)
            } else {
                1.0
            },
            nan_count,
        }
    }
}

fn sanitize_ident(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len().min(32));
    for c in raw.chars().take(32) {
        if c.is_ascii_alphanumeric() || c == '_' {
            out.push(c);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() {
        out.push_str("unnamed");
    }
    out
}

/// Discovers a local Blender 5.x (or 4.x+) executable without invoking a shell.
pub fn find_blender_executable() -> Option<PathBuf> {
    if let Ok(env_path) = std::env::var("FORGE_BLENDER_EXE") {
        let p = PathBuf::from(env_path.trim());
        if p.is_file() {
            return Some(p);
        }
    }
    let mut known = vec![
        PathBuf::from(r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe"),
        PathBuf::from(r"C:\Program Files\Blender Foundation\Blender 5.0\blender.exe"),
        PathBuf::from(r"C:\Program Files\Blender Foundation\Blender 4.4\blender.exe"),
    ];
    // Workspace-relative portable Blender discovery (zero hardcoded personal paths)
    for base in [std::env::current_dir().ok(), std::env::current_exe().ok()]
        .into_iter()
        .flatten()
    {
        let mut cur: Option<&Path> = Some(base.as_path());
        for _ in 0..6 {
            if let Some(d) = cur {
                known.insert(
                    0,
                    d.join("Tools")
                        .join("blender_dl")
                        .join("blender-5.3.1-windows-x64")
                        .join("blender.exe"),
                );
                cur = d.parent();
            }
        }
    }
    for p in known {
        if p.is_file() {
            return Some(p);
        }
    }
    if let Ok(path_var) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let cand = dir.join("blender.exe");
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    None
}

/// Queries `<blender> --version` with a strict bounded timeout and RAII cleanup.
pub fn query_blender_version(blender_exe: &Path) -> Result<String, String> {
    query_blender_version_cancellable(blender_exe, None)
}

pub fn query_blender_version_cancellable(
    blender_exe: &Path,
    cancel: Option<&AtomicBool>,
) -> Result<String, String> {
    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
        return Err("blender --version cancelled".into());
    }
    let mut guard = ChildGuard(
        Command::new(blender_exe)
            .arg("--version")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("failed to spawn blender --version: {e}"))?,
    );
    let deadline = Instant::now() + BLENDER_VERSION_TIMEOUT;
    loop {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Err("blender --version cancelled".into());
        }
        match guard.0.try_wait() {
            Ok(Some(status)) => {
                if !status.success() {
                    return Err(format!("blender --version exited with {status}"));
                }
                let mut stdout = guard
                    .0
                    .stdout
                    .take()
                    .ok_or_else(|| "missing blender stdout".to_string())?;
                let mut buf = String::new();
                use std::io::Read;
                let _ = stdout.read_to_string(&mut buf);
                let first_line = buf.lines().next().unwrap_or("Blender").trim().to_string();
                return Ok(first_line);
            }
            Ok(None) => {
                if Instant::now() >= deadline {
                    return Err("blender --version timed out".into());
                }
                std::thread::sleep(Duration::from_millis(25));
            }
            Err(e) => return Err(format!("wait failed on blender --version: {e}")),
        }
    }
}

/// Exports `PosedSceneSnapshot` to `scene.obj`, `scene.mtl`, and material albedo PNGs inside `dir`.
pub fn export_snapshot_obj(
    snap: &PosedSceneSnapshot,
    dir: &Path,
) -> Result<(PathBuf, CyclesExportStats), String> {
    let obj_path = dir.join("scene.obj");
    let mtl_path = dir.join("scene.mtl");

    // 1. Write MTL & albedo PNGs
    let mut mtl = String::with_capacity(4096);
    for (mi, mat) in snap.materials.iter().enumerate() {
        let _ = writeln!(mtl, "newmtl {}", mat.name);
        let _ = writeln!(
            mtl,
            "Kd {:.5} {:.5} {:.5}",
            mat.base_color[0].clamp(0.0, 1.0),
            mat.base_color[1].clamp(0.0, 1.0),
            mat.base_color[2].clamp(0.0, 1.0)
        );
        let _ = writeln!(mtl, "Pr {:.4}", mat.roughness);
        let _ = writeln!(mtl, "Pm {:.4}", mat.metallic);
        let alpha_d = if mat.alpha_blend {
            mat.base_color[3].clamp(0.15, 0.92)
        } else {
            1.0
        };
        let _ = writeln!(mtl, "d {:.4}", alpha_d);
        if let Some((w, h, ref rgba)) = mat.albedo_rgba
            && w > 0
            && h > 0
            && rgba.len() == (w as usize * h as usize * 4)
        {
            let tex_name = format!("tex_{mi}.png");
            let tex_path = dir.join(&tex_name);
            let needs_alpha = mat.alpha_blend || mat.alpha_cutoff >= 0.0;
            let mut out_rgba = rgba.clone();
            if !needs_alpha {
                // Opaque materials (e.g. M_Alet_Head) may pack roughness/detail masks in PNG alpha;
                // force alpha=255 so Blender Cycles never treats opaque skin/eyes as transparent!
                for px in out_rgba.chunks_exact_mut(4) {
                    px[3] = 255;
                }
            }
            if let Some(img) = RgbaImage::from_raw(w, h, out_rgba) {
                img.save(&tex_path)
                    .map_err(|e| format!("failed to write Cycles texture {tex_name}: {e}"))?;
                let _ = writeln!(mtl, "map_Kd {tex_name}");
            }
        }
        let _ = writeln!(mtl);
    }
    std::fs::write(&mtl_path, mtl).map_err(|e| format!("write scene.mtl failed: {e}"))?;

    // 2. Write OBJ with right-handed Y-up -> Z-up conversion (det = +1)
    let file = std::fs::File::create(&obj_path).map_err(|e| format!("create scene.obj: {e}"))?;
    let mut w = BufWriter::with_capacity(1 << 18, file);
    writeln!(
        w,
        "# Physics Forge Studio — Posed Scene Export (Actor: {}, Right-Handed Z-Up for Blender)",
        sanitize_ident(&snap.actor_name)
    )
    .map_err(|e| e.to_string())?;
    writeln!(w, "mtllib scene.mtl").map_err(|e| e.to_string())?;

    let mut v_offset = 1usize;
    let mut total_verts = 0usize;
    let mut total_tris = 0usize;
    // M-02: Count ONLY export-stage additional non-finite values so callers never double-count `snap.nan_count`!
    let mut export_nan_count = 0u32;
    let mut exported_vertex_alphas: std::collections::HashMap<String, Vec<f32>> =
        std::collections::HashMap::new();
    let mut material_has_vertex_alpha = vec![false; snap.materials.len()];

    for sm in &snap.submeshes {
        if sm.positions.is_empty() || sm.indices.len() < 3 {
            continue;
        }
        let n_v = sm.positions.len();
        // H-06: Compact each submesh strictly to referenced vertices in deterministic order so
        // Blender 5.x `wm.obj_import` (which drops unreferenced vertices!) ALWAYS matches
        // `len(mesh.vertices) == len(exported_vertex_alphas[sm.name])` 1:1!
        let mut used = vec![false; n_v];
        let mut valid_tris: Vec<[usize; 3]> = Vec::with_capacity(sm.indices.len() / 3);
        for tri in sm.indices.chunks_exact(3) {
            let a = tri[0] as usize;
            let b = tri[1] as usize;
            let c = tri[2] as usize;
            if a < n_v && b < n_v && c < n_v && a != b && b != c && a != c {
                used[a] = true;
                used[b] = true;
                used[c] = true;
                valid_tris.push([a, b, c]);
            }
        }
        if valid_tris.is_empty() {
            continue;
        }
        let mut old_to_new: Vec<Option<usize>> = vec![None; n_v];
        let mut compact_indices: Vec<usize> = Vec::new();
        for (oi, &u) in used.iter().enumerate() {
            if u {
                old_to_new[oi] = Some(compact_indices.len());
                compact_indices.push(oi);
            }
        }
        let n_compact = compact_indices.len();

        let mat_name = &snap.materials[sm.material_index].name;
        writeln!(w, "o {}", sm.name).map_err(|e| e.to_string())?;
        writeln!(w, "usemtl {mat_name}").map_err(|e| e.to_string())?;
        for &oi in &compact_indices {
            let bp = forge_to_blender_pos(sm.positions[oi]);
            if !bp[0].is_finite() || !bp[1].is_finite() || !bp[2].is_finite() {
                export_nan_count = export_nan_count.saturating_add(1);
                writeln!(w, "v 0 0 0").map_err(|e| e.to_string())?;
            } else {
                writeln!(w, "v {:.6} {:.6} {:.6}", bp[0], bp[1], bp[2])
                    .map_err(|e| e.to_string())?;
            }
        }
        for &oi in &compact_indices {
            let uv = sm.uvs.get(oi).copied().unwrap_or([0.0, 0.0]);
            // Flip V for standard OBJ/Blender bottom-left UV origin
            let u = if uv[0].is_finite() {
                uv[0]
            } else {
                export_nan_count = export_nan_count.saturating_add(1);
                0.0
            };
            let v = if uv[1].is_finite() {
                1.0 - uv[1]
            } else {
                export_nan_count = export_nan_count.saturating_add(1);
                0.0
            };
            writeln!(w, "vt {:.6} {:.6}", u, v).map_err(|e| e.to_string())?;
        }
        for &oi in &compact_indices {
            let raw_n = sm.normals.get(oi).copied().unwrap_or(Vec3::Y);
            if !raw_n.is_finite() {
                export_nan_count = export_nan_count.saturating_add(1);
            }
            let bn = forge_to_blender_normal(raw_n);
            writeln!(w, "vn {:.6} {:.6} {:.6}", bn[0], bn[1], bn[2])
                .map_err(|e| e.to_string())?;
        }
        // M-08 + H-06: Preserve compacted vertex alphas whenever ANY vertex has `alpha < 1.0`
        // (never omitting near-1 values like `0.9995` that cross `alpha_cutoff` with `base_alpha`!)
        let mut compacted_alphas = Vec::with_capacity(n_compact);
        let mut any_non_unit_alpha = false;
        for &oi in &compact_indices {
            let a = sm.vertex_alphas.get(oi).copied().unwrap_or(1.0);
            let safe_a = if a.is_finite() {
                a.clamp(0.0, 1.0)
            } else {
                export_nan_count = export_nan_count.saturating_add(1);
                1.0
            };
            if safe_a < 1.0 {
                any_non_unit_alpha = true;
            }
            compacted_alphas.push(safe_a);
        }
        if any_non_unit_alpha {
            if let Some(slot) = material_has_vertex_alpha.get_mut(sm.material_index) {
                *slot = true;
            }
            exported_vertex_alphas.insert(sm.name.clone(), compacted_alphas);
        }

        for [a, b, c] in valid_tris {
            let ia = v_offset + old_to_new[a].unwrap();
            let ib = v_offset + old_to_new[b].unwrap();
            let ic = v_offset + old_to_new[c].unwrap();
            writeln!(w, "f {ia}/{ia}/{ia} {ib}/{ib}/{ib} {ic}/{ic}/{ic}")
                .map_err(|e| e.to_string())?;
            total_tris += 1;
        }
        v_offset += n_compact;
        total_verts += n_compact;
    }
    w.flush().map_err(|e| e.to_string())?;

    Ok((
        obj_path,
        CyclesExportStats {
            vertices: total_verts,
            triangles: total_tris,
            nan_count: export_nan_count,
            exported_vertex_alphas,
            material_has_vertex_alpha,
        },
    ))
}

/// Static Blender 5.x Cycles headless driver script (ZERO dynamic string interpolation!).
/// Reads all paths, camera vectors, and render settings safely from `scene_params.json`.
const BLENDER_CYCLES_DRIVER_PY: &str = r#"
import bpy
import json
import math
import sys
from mathutils import Vector

argv = sys.argv
if "--" not in argv:
    raise RuntimeError("Missing '-- <params.json>' argument")
params_path = argv[argv.index("--") + 1]
with open(params_path, "r", encoding="utf-8") as fh:
    params = json.load(fh)

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.samples = int(params["samples"])
scene.cycles.use_adaptive_sampling = True
scene.cycles.adaptive_threshold = 0.02
scene.cycles.use_denoising = True
scene.cycles.max_bounces = 8
scene.cycles.diffuse_bounces = 4
scene.cycles.glossy_bounces = 4
scene.cycles.transparent_max_bounces = 32

# Prefer CUDA/OPTIX GPU when available, fallback gracefully to CPU
device_selected = "CPU"
try:
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for backend in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = backend
            prefs.get_devices()
            gpus = [d for d in prefs.devices if d.type == backend]
            if gpus:
                for d in prefs.devices:
                    d.use = (d.type == backend)
                scene.cycles.device = "GPU"
                device_selected = backend
                break
        except Exception:
            continue
except Exception:
    pass
if device_selected == "CPU":
    scene.cycles.device = "CPU"

scene.render.resolution_x = int(params["width"])
scene.render.resolution_y = int(params["height"])
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGBA"
scene.render.filepath = params["output_png"]

# Color management (AgX look-dev)
try:
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
except Exception:
    scene.view_settings.view_transform = "Filmic"
scene.view_settings.exposure = float(params.get("exposure_ev", 0.0))

# Studio neutral dark-slate world backdrop
world = bpy.data.worlds.new("ForgeWorld")
scene.world = world
world.use_nodes = True
wn = world.node_tree.nodes
wl = world.node_tree.links
wn.clear()
bg = wn.new("ShaderNodeBackground")
bg.inputs["Color"].default_value = (0.045, 0.052, 0.068, 1.0)
bg.inputs["Strength"].default_value = 0.65
wout = wn.new("ShaderNodeOutputWorld")
wl.new(bg.outputs["Background"], wout.inputs["Surface"])

# Import posed OBJ without extra axis swap (already right-handed Z-up!)
bpy.ops.wm.obj_import(
    filepath=params["obj_path"],
    forward_axis="Y",
    up_axis="Z",
)

# Smooth shading + clean Principled BSDF alpha/SSS refinement
for obj in bpy.context.scene.objects:
    if obj.type == "MESH":
        mesh = obj.data
        for poly in mesh.polygons:
            poly.use_smooth = True

# P5-5 + H-06: Attach per-vertex `COLOR_0.a` (`ForgeColorAlpha`) strictly verified 1:1 against imported vertices
v_alpha_map = params.get("vertex_alphas", {})
if v_alpha_map:
    matched_objs = 0
    for obj in bpy.data.objects:
        if obj.type == "MESH" and obj.name in v_alpha_map:
            alphas = v_alpha_map[obj.name]
            mesh = obj.data
            if len(alphas) != len(mesh.vertices):
                raise RuntimeError(
                    f"ForgeColorAlpha vertex count mismatch on {obj.name}: exported={len(alphas)} vs blender={len(mesh.vertices)}"
                )
            ca = mesh.color_attributes.new(name="ForgeColorAlpha", type="FLOAT_COLOR", domain="POINT")
            for vi, a in enumerate(alphas):
                av = max(0.0, min(1.0, float(a)))
                ca.data[vi].color = (1.0, 1.0, 1.0, av)
            matched_objs += 1
    if matched_objs != len(v_alpha_map):
        raise RuntimeError(
            f"ForgeColorAlpha object match mismatch: matched={matched_objs} vs expected={len(v_alpha_map)}"
        )

mat_meta = params.get("materials", {})
for mat in bpy.data.materials:
    if not mat.use_nodes or not mat.node_tree:
        continue
    nt = mat.node_tree
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
        continue
    # M-03 + P5-5: Apply exact per-material alpha metadata + optional `ForgeColorAlpha` vertex alpha!
    base_inp = bsdf.inputs.get("Base Color")
    alpha_inp = bsdf.inputs.get("Alpha")
    info = mat_meta.get(mat.name, {})
    alpha_cutoff = float(info.get("alpha_cutoff", -1.0))
    alpha_blend = bool(info.get("alpha_blend", False))
    base_alpha = float(info.get("base_alpha", 1.0))
    has_vert_alpha = bool(info.get("has_vertex_alpha", False))
    if alpha_inp:
        for lnk in list(alpha_inp.links):
            nt.links.remove(lnk)
        alpha_inp.default_value = 1.0
    src_tex = None
    if base_inp and base_inp.is_linked:
        cand = base_inp.links[0].from_node
        if cand.type == "TEX_IMAGE" and cand.image is not None:
            src_tex = cand
    if alpha_inp:
        clamped_base = max(0.0, min(1.0, base_alpha))
        if alpha_cutoff >= 0.0 or alpha_blend:
            cur_sock = None
            if src_tex is not None:
                mul_node = nt.nodes.new("ShaderNodeMath")
                mul_node.operation = "MULTIPLY"
                mul_node.inputs[1].default_value = clamped_base
                nt.links.new(src_tex.outputs["Alpha"], mul_node.inputs[0])
                cur_sock = mul_node.outputs["Value"]
            if has_vert_alpha:
                va_node = nt.nodes.new("ShaderNodeAttribute")
                va_node.attribute_name = "ForgeColorAlpha"
                va_mul = nt.nodes.new("ShaderNodeMath")
                va_mul.operation = "MULTIPLY"
                if cur_sock is not None:
                    nt.links.new(cur_sock, va_mul.inputs[0])
                else:
                    va_mul.inputs[0].default_value = clamped_base
                nt.links.new(va_node.outputs["Alpha"], va_mul.inputs[1])
                cur_sock = va_mul.outputs["Value"]
            if alpha_cutoff >= 0.0:
                if cur_sock is not None:
                    # M-08: Exact match to `character.wgsl` (`if (out_alpha < alpha_cutoff) discard;`)
                    # i.e. keep iff `!(cur_sock < alpha_cutoff)` == `1.0 - LESS_THAN(cur_sock, alpha_cutoff)`!
                    lt_node = nt.nodes.new("ShaderNodeMath")
                    lt_node.operation = "LESS_THAN"
                    lt_node.inputs[1].default_value = alpha_cutoff
                    nt.links.new(cur_sock, lt_node.inputs[0])
                    inv_node = nt.nodes.new("ShaderNodeMath")
                    inv_node.operation = "SUBTRACT"
                    inv_node.inputs[0].default_value = 1.0
                    nt.links.new(lt_node.outputs["Value"], inv_node.inputs[1])
                    nt.links.new(inv_node.outputs["Value"], alpha_inp)
                else:
                    alpha_inp.default_value = 1.0 if clamped_base >= alpha_cutoff else 0.0
            else:
                if cur_sock is not None:
                    nt.links.new(cur_sock, alpha_inp)
                else:
                    alpha_inp.default_value = clamped_base
    lname = mat.name.lower()
    if any(k in lname for k in ("skin", "body", "head", "face")) and "eye" not in lname:
        if "Subsurface Weight" in bsdf.inputs:
            bsdf.inputs["Subsurface Weight"].default_value = 0.14
        if "Subsurface Scale" in bsdf.inputs:
            bsdf.inputs["Subsurface Scale"].default_value = 0.008
        if "Roughness" in bsdf.inputs and not bsdf.inputs["Roughness"].is_linked:
            bsdf.inputs["Roughness"].default_value = 0.44

# Matte studio floor plane at Z = 0.0 matching Alet's exact flat barefoot contact
bpy.ops.mesh.primitive_plane_add(size=14.0, location=(0.0, 0.0, 0.0))
floor_obj = bpy.context.active_object
floor_obj.name = "ForgeStudioFloor"
floor_mat = bpy.data.materials.new("ForgeFloorMat")
floor_mat.use_nodes = True
f_bsdf = next(n for n in floor_mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
f_bsdf.inputs["Base Color"].default_value = (0.09, 0.10, 0.125, 1.0)
f_bsdf.inputs["Roughness"].default_value = 0.62
floor_obj.data.materials.append(floor_mat)

# Three-point studio area lighting (Key, Fill, Rim)
def add_area_light(name, loc, target, energy, size, color):
    ldata = bpy.data.lights.new(name=name, type="AREA")
    ldata.energy = energy
    ldata.size = size
    ldata.color = color
    lobj = bpy.data.objects.new(name=name, object_data=ldata)
    bpy.context.collection.objects.link(lobj)
    lobj.location = Vector(loc)
    direction = Vector(target) - lobj.location
    lobj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    return lobj

cam_target = Vector(params["camera_target"])
add_area_light("ForgeKeyLight", (2.1, -2.3, 2.7), cam_target, 320.0, 1.6, (1.0, 0.96, 0.92))
add_area_light("ForgeFillLight", (-2.4, -1.8, 1.8), cam_target, 125.0, 2.4, (0.86, 0.92, 1.0))
add_area_light("ForgeRimLight", (-1.1, 2.5, 2.4), cam_target, 210.0, 1.4, (0.94, 0.97, 1.0))

# Studio camera aligned to Forge OrbitCamera (matching vertical FOV!)
cam_data = bpy.data.cameras.new("ForgeCamera")
cam_data.sensor_fit = "VERTICAL"
cam_data.sensor_height = 24.0
fov_y_rad = math.radians(float(params["fov_y_deg"]))
cam_data.lens = cam_data.sensor_height / (2.0 * math.tan(fov_y_rad * 0.5))
cam_data.clip_start = 0.02
cam_data.clip_end = 100.0
cam_obj = bpy.data.objects.new("ForgeCamera", cam_data)
bpy.context.collection.objects.link(cam_obj)
cam_obj.location = Vector(params["camera_eye"])
cam_dir = cam_target - cam_obj.location
cam_obj.rotation_euler = cam_dir.to_track_quat("-Z", "Y").to_euler()
scene.camera = cam_obj

bpy.ops.render.render(write_still=True)
print(f"FORGE_CYCLES_OK device={device_selected}")
"#;

fn strip_win_verbatim(p: &Path) -> String {
    let s = p.to_string_lossy();
    s.strip_prefix(r"\\?\").unwrap_or(&s).to_string()
}

/// Renders `PosedSceneSnapshot` through local Blender 5.x Cycles into a sandboxed PNG path.
pub fn render_snapshot_cycles(
    snap: &PosedSceneSnapshot,
    output_png_raw: &str,
    width: u32,
    height: u32,
    samples: u32,
) -> Result<CyclesRenderResult, CyclesError> {
    render_snapshot_cycles_cancellable(snap, output_png_raw, width, height, samples, None)
}

/// Cancellable variant of `render_snapshot_cycles`: validates snapshot AND export finiteness
/// BEFORE ever launching any Blender subprocess (`M-01`), preserves export NaN counts on error
/// (`M-02`), and checks `cancel` across version probe, export, and render wait (`M-05`)!
pub fn render_snapshot_cycles_cancellable(
    snap: &PosedSceneSnapshot,
    output_png_raw: &str,
    width: u32,
    height: u32,
    samples: u32,
    cancel: Option<&AtomicBool>,
) -> Result<CyclesRenderResult, CyclesError> {
    if width < 64 || width > 4096 || height < 64 || height > 4096 {
        return Err(CyclesError::msg(format!(
            "Cycles resolution {width}x{height} out of bounds [64..4096]"
        )));
    }
    // M-01: Strictly reject any scene snapshot containing non-finite geometry, UVs, camera, or exposure!
    if snap.nan_count > 0 {
        return Err(CyclesError::msg(format!(
            "Cycles render aborted: snapshot contains {} non-finite values",
            snap.nan_count
        )));
    }
    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
        return Err(CyclesError::msg("Cycles render cancelled before export"));
    }
    let samples = samples.clamp(8, 256);
    let output_path = resolve_sandboxed_path(output_png_raw, "Captures").map_err(CyclesError::msg)?;
    if let Some(parent) = output_path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| CyclesError::msg(format!("create output dir failed: {e}")))?;
    }

    // M-01: Export and audit geometry finiteness inside RAII tempdir BEFORE spawning any Blender process!
    let td = tempfile::tempdir()
        .map_err(|e| CyclesError::msg(format!("create Cycles tempdir failed: {e}")))?;
    let (obj_path, stats) = export_snapshot_obj(snap, td.path()).map_err(CyclesError::msg)?;
    if stats.nan_count > 0 {
        return Err(CyclesError::with_nans(
            format!(
                "Cycles render aborted: OBJ export encountered {} non-finite values",
                stats.nan_count
            ),
            stats.nan_count,
        ));
    }
    if stats.vertices == 0 || stats.triangles == 0 {
        return Err(CyclesError::msg("exported Cycles scene has zero geometry"));
    }
    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
        return Err(CyclesError::msg("Cycles render cancelled after export"));
    }

    let blender_exe = find_blender_executable().ok_or_else(|| {
        CyclesError::msg("Blender 5.x executable not found (set FORGE_BLENDER_EXE)")
    })?;
    let blender_version =
        query_blender_version_cancellable(&blender_exe, cancel).map_err(CyclesError::msg)?;
    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
        return Err(CyclesError::msg("Cycles render cancelled before Blender launch"));
    }

    let script_path = td.path().join("render_cycles.py");
    std::fs::write(&script_path, BLENDER_CYCLES_DRIVER_PY)
        .map_err(|e| CyclesError::msg(format!("write Cycles driver script failed: {e}")))?;

    let mut v_alpha_map = serde_json::Map::new();
    for (name, alphas) in &stats.exported_vertex_alphas {
        v_alpha_map.insert(name.clone(), json!(alphas));
    }

    let mut mat_map = serde_json::Map::new();
    for (mi, m) in snap.materials.iter().enumerate() {
        mat_map.insert(
            m.name.clone(),
            json!({
                "alpha_blend": m.alpha_blend,
                "alpha_cutoff": m.alpha_cutoff,
                "base_alpha": m.base_color[3].clamp(0.0, 1.0),
                "has_vertex_alpha": stats.material_has_vertex_alpha.get(mi).copied().unwrap_or(false),
            }),
        );
    }

    let params_path = td.path().join("scene_params.json");
    let exposure_ev = snap.exposure.max(0.1).log2().clamp(-2.0, 2.0);
    let params_json = serde_json::to_string_pretty(&json!({
        "obj_path": strip_win_verbatim(&obj_path),
        "output_png": strip_win_verbatim(&output_path),
        "width": width,
        "height": height,
        "samples": samples,
        "fov_y_deg": snap.camera_fov_y_deg,
        "exposure_ev": exposure_ev,
        "camera_eye": forge_to_blender_pos(snap.camera_eye),
        "camera_target": forge_to_blender_pos(snap.camera_target),
        "materials": Value::Object(mat_map),
        "vertex_alphas": Value::Object(v_alpha_map),
    }))
    .map_err(|e| CyclesError::msg(e.to_string()))?;
    std::fs::write(&params_path, params_json)
        .map_err(|e| CyclesError::msg(format!("write scene_params.json failed: {e}")))?;

    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
        return Err(CyclesError::msg("Cycles render cancelled immediately before Blender spawn"));
    }

    let mut guard = ChildGuard(
        Command::new(&blender_exe)
            .arg("--background")
            .arg("--factory-startup")
            .arg("--python-exit-code")
            .arg("1")
            .arg("--python")
            .arg(&script_path)
            .arg("--")
            .arg(&params_path)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| CyclesError::msg(format!("failed to launch Blender Cycles: {e}")))?,
    );

    let deadline = Instant::now() + CYCLES_RENDER_TIMEOUT;
    loop {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Err(CyclesError::msg(
                "Cycles render cancelled by application shutdown",
            ));
        }
        match guard.0.try_wait() {
            Ok(Some(status)) => {
                if !status.success() {
                    return Err(CyclesError::msg(format!(
                        "Blender Cycles exited with status {status}"
                    )));
                }
                break;
            }
            Ok(None) => {
                if Instant::now() >= deadline {
                    return Err(CyclesError::msg(format!(
                        "Blender Cycles timed out after {}s",
                        CYCLES_RENDER_TIMEOUT.as_secs()
                    )));
                }
                std::thread::sleep(Duration::from_millis(50));
            }
            Err(e) => {
                return Err(CyclesError::msg(format!(
                    "failed waiting on Blender Cycles: {e}"
                )));
            }
        }
    }

    let img = image::open(&output_path)
        .map_err(|e| CyclesError::msg(format!("failed to decode rendered Cycles PNG: {e}")))?
        .to_rgba8();
    let (rw, rh) = img.dimensions();
    if rw != width || rh != height {
        return Err(CyclesError::msg(format!(
            "Cycles PNG dimensions {rw}x{rh} mismatch requested {width}x{height}"
        )));
    }
    let mut lmin = 255u8;
    let mut lmax = 0u8;
    for y in (0..rh).step_by(4) {
        for x in (0..rw).step_by(4) {
            let p = img.get_pixel(x, y);
            let l = ((p[0] as u32 * 77 + p[1] as u32 * 150 + p[2] as u32 * 29) >> 8) as u8;
            lmin = lmin.min(l);
            lmax = lmax.max(l);
        }
    }
    let luma_span = lmax.saturating_sub(lmin);
    if luma_span < 16 {
        return Err(CyclesError::msg(format!(
            "Cycles render appears blank/flat (luma span = {luma_span})"
        )));
    }

    Ok(CyclesRenderResult {
        output_path,
        blender_version,
        width: rw,
        height: rh,
        exported_vertices: stats.vertices,
        exported_triangles: stats.triangles,
        luma_span,
        nan_count: stats.nan_count,
    })
}

/// Composes a crisp 4×4 showcase contact sheet (`3200×1920`, 16 tiles of `800×480`) from
/// `proof_01`–`proof_16` in pure memory-safe Rust (`image` crate, zero external tools!).
pub fn build_contact_sheet_4x4(
    captures_dir: &Path,
    tile_files: &[String],
    out_filename: &str,
) -> Result<(PathBuf, u32, u32), String> {
    if tile_files.len() < 16 {
        return Err(format!(
            "contact sheet requires 16 tiles, got {}",
            tile_files.len()
        ));
    }
    let cols = 4u32;
    let rows = 4u32;
    let tile_w = 800u32;
    let tile_h = 480u32;
    let sheet_w = cols * tile_w;
    let sheet_h = rows * tile_h;
    let mut canvas: RgbaImage =
        ImageBuffer::from_pixel(sheet_w, sheet_h, Rgba([18, 20, 26, 255]));

    for (idx, fname) in tile_files.iter().take(16).enumerate() {
        let p = captures_dir.join(fname);
        let src = image::open(&p)
            .map_err(|e| format!("failed to open contact sheet tile '{fname}': {e}"))?
            .to_rgba8();
        let resized = image::imageops::resize(&src, tile_w, tile_h, FilterType::Triangle);
        let cx = (idx as u32 % cols) * tile_w;
        let cy = (idx as u32 / cols) * tile_h;
        image::imageops::overlay(&mut canvas, &resized, cx as i64, cy as i64);

        // Subtle 2px dark frame divider between tiles
        for x in cx..cx + tile_w {
            canvas.put_pixel(x, cy, Rgba([12, 14, 18, 255]));
            canvas.put_pixel(x, cy + tile_h - 1, Rgba([12, 14, 18, 255]));
        }
        for y in cy..cy + tile_h {
            canvas.put_pixel(cx, y, Rgba([12, 14, 18, 255]));
            canvas.put_pixel(cx + tile_w - 1, y, Rgba([12, 14, 18, 255]));
        }
    }

    let out_path = captures_dir.join(out_filename);
    canvas
        .save(&out_path)
        .map_err(|e| format!("failed to save contact sheet: {e}"))?;
    Ok((out_path, sheet_w, sheet_h))
}

/// Builds a 100% Khronos glTF 2.0 compliant binary `.glb` (4-byte aligned JSON + BIN chunks)
/// containing an 8-triangle faceted crystal octahedron with exact `POSITION` `min`/`max`,
/// unit `NORMAL`s, and `u16` indices. Accepted cleanly by `forge_assets::load_gltf_or_vrm_actor`!
pub fn build_minimal_valid_glb() -> Vec<u8> {
    let positions: [[f32; 3]; 6] = [
        [0.0, 0.35, 0.0],
        [0.22, 0.0, 0.0],
        [0.0, 0.0, 0.22],
        [-0.22, 0.0, 0.0],
        [0.0, 0.0, -0.22],
        [0.0, -0.35, 0.0],
    ];
    let normals: [[f32; 3]; 6] = [
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
        [0.0, -1.0, 0.0],
    ];
    let indices: [u16; 24] = [
        0, 2, 1, 0, 3, 2, 0, 4, 3, 0, 1, 4, 5, 1, 2, 5, 2, 3, 5, 3, 4, 5, 4, 1,
    ];

    let mut bin = Vec::new();
    for p in &positions {
        for &c in p {
            bin.extend_from_slice(&c.to_le_bytes());
        }
    }
    let pos_bytes = bin.len(); // 72
    for n in &normals {
        for &c in n {
            bin.extend_from_slice(&c.to_le_bytes());
        }
    }
    let norm_bytes = bin.len() - pos_bytes; // 72
    for &idx in &indices {
        bin.extend_from_slice(&idx.to_le_bytes());
    }
    let idx_bytes = bin.len() - pos_bytes - norm_bytes; // 48
    while bin.len() % 4 != 0 {
        bin.push(0);
    }

    let gltf_json = json!({
        "asset": { "version": "2.0", "generator": "PhysicsForge-MockTripoMCP" },
        "scene": 0,
        "scenes": [{ "nodes": [0] }],
        "nodes": [{ "name": "TripoMockCrystal", "mesh": 0 }],
        "materials": [{
            "name": "CrystalMat",
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.42, 0.78, 0.96, 1.0],
                "metallicFactor": 0.25,
                "roughnessFactor": 0.22
            }
        }],
        "meshes": [{
            "name": "CrystalMesh",
            "primitives": [{
                "attributes": { "POSITION": 0, "NORMAL": 1 },
                "indices": 2,
                "material": 0
            }]
        }],
        "buffers": [{ "byteLength": bin.len() }],
        "bufferViews": [
            { "buffer": 0, "byteOffset": 0, "byteLength": pos_bytes, "target": 34962 },
            { "buffer": 0, "byteOffset": pos_bytes, "byteLength": norm_bytes, "target": 34962 },
            { "buffer": 0, "byteOffset": pos_bytes + norm_bytes, "byteLength": idx_bytes, "target": 34963 }
        ],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": 6,
                "type": "VEC3",
                "min": [-0.22, -0.35, -0.22],
                "max": [0.22, 0.35, 0.22]
            },
            {
                "bufferView": 1,
                "componentType": 5126,
                "count": 6,
                "type": "VEC3"
            },
            {
                "bufferView": 2,
                "componentType": 5123,
                "count": 24,
                "type": "SCALAR"
            }
        ]
    });
    let mut json_bytes = serde_json::to_vec(&gltf_json).expect("serialize gltf json");
    while json_bytes.len() % 4 != 0 {
        json_bytes.push(b' ');
    }

    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut glb = Vec::with_capacity(total_len);
    glb.extend_from_slice(&0x46546C67u32.to_le_bytes()); // "glTF"
    glb.extend_from_slice(&2u32.to_le_bytes()); // version 2
    glb.extend_from_slice(&(total_len as u32).to_le_bytes());
    glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x4E4F534Au32.to_le_bytes()); // "JSON"
    glb.extend_from_slice(&json_bytes);
    glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x004E4942u32.to_le_bytes()); // "BIN\0"
    glb.extend_from_slice(&bin);
    glb
}

/// Self-contained MCP 2024-11-05 stdio server (`physics-forge-studio --mock-tripo-mcp`)
/// emulating a Tripo3D text-to-3D external MCP server for real end-to-end `ExternalMcpHost` verification!
/// Strictly validates `output_path` through `resolve_sandboxed_path` (zero path traversal or symlink escape!).
pub fn serve_mock_tripo_mcp_stdio() -> Result<(), String> {
    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    let mut out = stdout.lock();
    let reader = BufReader::new(stdin.lock());

    for line_res in reader.lines() {
        let line = line_res.map_err(|e| e.to_string())?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let req = match parse_jsonrpc_request(trimmed) {
            Ok(r) => r,
            Err(err_resp) => {
                let txt = serde_json::to_string(&err_resp).map_err(|e| e.to_string())?;
                writeln!(out, "{txt}").map_err(|e| e.to_string())?;
                out.flush().map_err(|e| e.to_string())?;
                continue;
            }
        };
        // JSON-RPC 2.0 notification (`id == None`) MUST NOT emit a response!
        let Some(id) = req.id else {
            continue;
        };
        let resp = match req.method.as_str() {
            "initialize" => JsonRpcResponse::ok(
                Some(id),
                json!({
                    "protocolVersion": "2024-11-05",
                    "capabilities": { "tools": {} },
                    "serverInfo": { "name": "tripo3d-local-mock", "version": "1.0.0" }
                }),
            ),
            "tools/list" => JsonRpcResponse::ok(
                Some(id),
                json!({
                    "tools": [{
                        "name": "text_to_model",
                        "description": "Generates a local valid glTF 2.0 (.glb) 3D asset inside a sandboxed output path.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "prompt": { "type": "string" },
                                "output_path": { "type": "string" }
                            },
                            "required": ["prompt", "output_path"]
                        }
                    }]
                }),
            ),
            "tools/call" => {
                let tool = req.params.get("name").and_then(|v| v.as_str()).unwrap_or("");
                let args = req.params.get("arguments").cloned().unwrap_or(Value::Null);
                if tool != "text_to_model" {
                    JsonRpcResponse::err(Some(id), -32601, format!("unknown mock tool '{tool}'"))
                } else {
                    let prompt = args.get("prompt").and_then(|v| v.as_str()).unwrap_or("");
                    let out_raw = args
                        .get("output_path")
                        .and_then(|v| v.as_str())
                        .unwrap_or("");
                    if prompt.trim().is_empty() {
                        JsonRpcResponse::err(Some(id), -32602, "prompt must be non-empty")
                    } else {
                        match resolve_sandboxed_path(out_raw, "Captures") {
                            Ok(safe_path) => {
                                let glb = build_minimal_valid_glb();
                                if let Some(parent) = safe_path.parent() {
                                    let _ = std::fs::create_dir_all(parent);
                                }
                                match std::fs::write(&safe_path, &glb) {
                                    Ok(()) => JsonRpcResponse::ok(
                                        Some(id),
                                        json!({
                                            "content": [{ "type": "text", "text": format!("Generated GLB at {}", safe_path.display()) }],
                                            "structuredContent": {
                                                "status": "succeeded",
                                                "prompt": prompt,
                                                "model_path": safe_path.to_string_lossy(),
                                                "bytes": glb.len(),
                                                "vertices": 6,
                                                "triangles": 8
                                            },
                                            "isError": false
                                        }),
                                    ),
                                    Err(e) => JsonRpcResponse::err(
                                        Some(id),
                                        -32000,
                                        format!("failed writing mock GLB: {e}"),
                                    ),
                                }
                            }
                            Err(e) => JsonRpcResponse::err(Some(id), -32602, e),
                        }
                    }
                }
            }
            other => JsonRpcResponse::err(Some(id), -32601, format!("method not found: {other}")),
        };
        let txt = serde_json::to_string(&resp).map_err(|e| e.to_string())?;
        writeln!(out, "{txt}").map_err(|e| e.to_string())?;
        out.flush().map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// Real end-to-end `ExternalMcpHost` round-trip verification:
/// 1. Spawns the current executable with `--mock-tripo-mcp` via `ExternalMcpHost::call_tool`
///    (full MCP 2024-11-05 `initialize` -> `notifications/initialized` -> `tools/call`).
/// 2. Generates a real Khronos glTF 2.0 `.glb` inside a RAII `tempfile::tempdir()`.
/// 3. Loads the returned `.glb` through `forge_assets::load_gltf_or_vrm_actor` and verifies
///    vertex count (`6`), triangle count (`8`), and 0 non-finite coordinates!
pub fn verify_external_mcp_host_roundtrip() -> Result<usize, String> {
    verify_external_mcp_host_roundtrip_cancellable(None)
}

pub fn verify_external_mcp_host_roundtrip_cancellable(
    cancel: Option<&AtomicBool>,
) -> Result<usize, String> {
    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
        return Err("external MCP round-trip cancelled".into());
    }
    let exe = std::env::current_exe().map_err(|e| format!("current_exe failed: {e}"))?;
    let td = tempfile::tempdir().map_err(|e| format!("tempdir failed: {e}"))?;
    let glb_path = td.path().join("tripo_mock_prop.glb");

    let cfg = ExternalMcpConfig {
        name: "tripo3d-local-mock".into(),
        transport: ExternalMcpTransport::Stdio,
        command: exe.to_string_lossy().to_string(),
        args: vec!["--mock-tripo-mcp".into()],
        endpoint_url: None,
        enabled: true,
    };

    let res = ExternalMcpHost::call_tool_cancellable(
        &cfg,
        "text_to_model",
        json!({
            "prompt": "faceted crystal charm prop",
            "output_path": glb_path.to_string_lossy(),
        }),
        Duration::from_secs(15),
        cancel,
    )?;

    if res.get("isError").and_then(|v| v.as_bool()) != Some(false) {
        return Err(format!("mock Tripo MCP returned error payload: {res}"));
    }
    let returned_path = res
        .pointer("/structuredContent/model_path")
        .and_then(|v| v.as_str())
        .ok_or_else(|| format!("missing structuredContent.model_path in {res}"))?;
    let actor = forge_assets::load_gltf_or_vrm_actor(Path::new(returned_path))
        .map_err(|e| format!("failed to load GLB returned by external MCP: {e}"))?;
    let verts = actor.total_vertex_count();
    let tris: usize = actor
        .submeshes
        .iter()
        .map(|s| s.indices.len() / 3)
        .sum();
    let all_finite = actor.submeshes.iter().all(|s| {
        s.base_positions.iter().all(|p| p.is_finite())
            && s.base_normals.iter().all(|n| n.is_finite())
    });
    if verts != 6 || tris != 8 || !all_finite {
        return Err(format!(
            "loaded MCP GLB mismatch: verts={verts} tris={tris} all_finite={all_finite}"
        ));
    }
    Ok(verts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_core::ForgeDocument;

    #[test]
    fn cycles_coord_conversion_is_right_handed_and_glb_loads_cleanly() {
        // Right-handed check: (X_b x Y_b) . Z_b == +1
        let ex = Vec3::from_array(forge_to_blender_pos(Vec3::X));
        let ey = Vec3::from_array(forge_to_blender_pos(Vec3::Y));
        let ez = Vec3::from_array(forge_to_blender_pos(Vec3::Z));
        assert!((ex.cross(ey).dot(ez) - 1.0).abs() < 1e-6);

        // Minimal GLB loads cleanly through hardened gltf_loader
        let td = tempfile::tempdir().expect("tempdir");
        let p = td.path().join("crystal.glb");
        std::fs::write(&p, build_minimal_valid_glb()).expect("write glb");
        let actor = forge_assets::load_gltf_or_vrm_actor(&p).expect("load glb");
        assert_eq!(actor.total_vertex_count(), 6);
        assert_eq!(actor.submeshes[0].indices.len(), 24);
    }

    #[test]
    fn export_snapshot_obj_writes_valid_finite_mesh_and_mtl() {
        let actor = forge_assets::build_procedural_fallback_actor();
        let expected_verts = actor.total_vertex_count();
        let expected_tris: usize = actor.submeshes.iter().map(|s| s.indices.len() / 3).sum();
        let doc = ForgeDocument::default();
        let sim = SimulationEngine::new(actor, &doc);
        let cam = OrbitCamera::default();
        let snap = PosedSceneSnapshot::capture(&sim, None, &cam, 1.0);
        let td = tempfile::tempdir().expect("tempdir");
        let (obj_path, stats) = export_snapshot_obj(&snap, td.path()).expect("export obj");
        assert!(obj_path.is_file());
        assert!(td.path().join("scene.mtl").is_file());
        assert_eq!(stats.vertices, expected_verts);
        assert_eq!(stats.triangles, expected_tris);
        assert!(stats.triangles >= 12);
        assert_eq!(stats.nan_count, 0);

        // M-01: Non-finite snapshot MUST be rejected before launching Blender!
        let mut bad_snap = snap.clone();
        bad_snap.nan_count = 1;
        let err = render_snapshot_cycles(&bad_snap, "Captures/should_not_exist.png", 320, 240, 8)
            .expect_err("non-finite snapshot must fail Cycles render");
        assert!(
            err.message.contains("non-finite"),
            "expected non-finite rejection error, got: {err}"
        );

        // M-01 + M-02: Export-stage NaN (even with snap.nan_count == 0!) MUST be rejected BEFORE
        // querying Blender version and preserve `err.nan_count >= 1`!
        let mut export_bad = snap;
        export_bad.nan_count = 0;
        export_bad.submeshes[0].positions[0].x = f32::NAN;
        let exp_err =
            render_snapshot_cycles(&export_bad, "Captures/should_not_exist_2.png", 320, 240, 8)
                .expect_err("export-stage NaN must fail Cycles render before Blender");
        assert!(
            exp_err.message.contains("OBJ export encountered") && exp_err.nan_count >= 1,
            "expected export-stage NaN rejection with nan_count>=1, got: {exp_err} (nans={})",
            exp_err.nan_count
        );
    }

    #[test]
    fn cycles_vertex_alpha_compacts_unused_vertices_and_matches_exact_cutoff_in_blender() {
        // H-06 + M-08: Construct a 4-vertex mesh where vertex 1 is UNUSED (triangle references 0, 2, 3),
        // with `vertex_alpha = 0.9995` and `base_alpha = 0.5`, `alpha_cutoff = 0.5` -> effective alpha
        // `0.49975 < 0.5` MUST be preserved (NOT dropped at `0.999`), compacted to 3 vertices to match
        // Blender 5.3 OBJ import 1:1, and cleanly cut out in a real Blender Cycles render!
        let make_snap = |v_alpha: f32| PosedSceneSnapshot {
            actor_name: "vert_alpha_probe".into(),
            submeshes: vec![SnapshotSubmesh {
                name: "cutout_tri".into(),
                material_index: 0,
                positions: vec![
                    Vec3::new(-0.6, 0.2, 0.0),
                    Vec3::new(9.0, 9.0, 9.0), // UNUSED vertex 1!
                    Vec3::new(0.6, 0.2, 0.0),
                    Vec3::new(0.0, 1.4, 0.0),
                ],
                normals: vec![Vec3::Z; 4],
                uvs: vec![[0.0, 0.0], [0.5, 0.5], [1.0, 0.0], [0.5, 1.0]],
                vertex_alphas: vec![v_alpha, 0.1, v_alpha, v_alpha],
                indices: vec![0, 2, 3],
            }],
            materials: vec![SnapshotMaterial {
                name: "mat_cutout".into(),
                base_color: [1.0, 1.0, 1.0, 0.5002],
                metallic: 0.0,
                roughness: 0.5,
                alpha_blend: false,
                alpha_cutoff: 0.5,
                albedo_rgba: None,
            }],
            camera_eye: Vec3::new(0.0, 0.8, 2.2),
            camera_target: Vec3::new(0.0, 0.8, 0.0),
            camera_fov_y_deg: 40.0,
            exposure: 1.0,
            nan_count: 0,
        };

        // L2-03: BOTH cut (`0.9990 * 0.5002 = 0.49970 < 0.5`) AND keep (`0.9998 * 0.5002 = 0.50010 >= 0.5`)
        // have vertex alpha strictly `< 1.0`, guaranteeing BOTH branches exercise the real `ForgeColorAlpha`
        // Cycles Attribute node graph rather than constant-alpha fast path!
        let snap_cut = make_snap(0.9990);
        let snap_keep = make_snap(0.9998);
        let td = tempfile::tempdir().expect("tempdir");
        let (_obj_cut, stats_cut) = export_snapshot_obj(&snap_cut, td.path()).expect("export cut obj");
        assert_eq!(stats_cut.vertices, 3, "H-06: unused vertex must be compacted out of OBJ");
        assert_eq!(stats_cut.triangles, 1);
        assert!(stats_cut.material_has_vertex_alpha[0], "M-08: 0.9990 < 1.0 must NOT be omitted");
        let alphas = stats_cut
            .exported_vertex_alphas
            .get("cutout_tri")
            .expect("compacted vertex alphas");
        assert_eq!(alphas.len(), 3, "H-06: exported vertex alpha count must match compacted 3 verts");
        assert!((alphas[0] - 0.9990).abs() < 1e-6);

        let td_keep = tempfile::tempdir().expect("tempdir keep");
        let (_obj_keep, stats_keep) =
            export_snapshot_obj(&snap_keep, td_keep.path()).expect("export keep obj");
        assert!(
            stats_keep.material_has_vertex_alpha[0],
            "L2-03: keep branch (0.9998 < 1.0) must ALSO exercise real ForgeColorAlpha attribute path"
        );

        // If Blender 5.x is installed locally, verify REAL Cycles render executes with zero vertex-count
        // mismatch error AND `0.9990 * 0.5002 (<0.5)` is discarded while `0.9998 * 0.5002 (>=0.5)` stays visible!
        if find_blender_executable().is_some() {
            let cut_out = "Captures/_test_cycles_va_cut.png";
            let keep_out = "Captures/_test_cycles_va_keep.png";
            let r_cut = render_snapshot_cycles(&snap_cut, cut_out, 160, 120, 4)
                .expect("Cycles render with unused vertex + 0.9990 vertex alpha must succeed");
            let r_keep = render_snapshot_cycles(&snap_keep, keep_out, 160, 120, 4)
                .expect("Cycles render with 0.9998 vertex alpha must succeed");
            let _ = std::fs::remove_file(cut_out);
            let _ = std::fs::remove_file(keep_out);
            assert!(
                r_keep.luma_span > r_cut.luma_span + 15,
                "L2-03: 0.9990*0.5002 (<0.5) must be cut out (span={}) while 0.9998*0.5002 (>=0.5) stays visible (span={})",
                r_cut.luma_span, r_keep.luma_span
            );
        }
    }
}
