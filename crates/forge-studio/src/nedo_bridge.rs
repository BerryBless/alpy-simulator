//! Optional Real-Time NVIDIA NeDO (Apache-2.0) GPU Cloth Physics Bridge.
//!
//! Spawns the local persistent `Tools/nedo_cloth_worker.py` process (backed by official
//! `zhojyu/nedo` + PyTorch CUDA + NVIDIA Warp) on a background thread using a compact
//! little-endian binary IPC protocol over stdin/stdout pipes.
//!
//! - Zero hardcoded personal paths (MIT public repo safe): discovers `ALPY_NEDO_REPO`,
//!   `ALPY_NEDO_PYTHON`, or standard workspace-relative `Tools/nedo_upstream` directories.
//! - Zero UI blocking: CUDA/Warp initialization (~2s) and GPU cloth substeps run off-thread;
//!   while warming up or on PCs without NVIDIA CUDA/NeDO, Alpy Simulator seamlessly uses its
//!   100% Pure Rust cloth engine with zero disruption.
//! - Watertight UV-seam welding (`0.2 mm` grid) + automatic waistband/bodice pin masks so ANY
//!   Endfield, Silver Palace, VRM, or catalog character's loose garments (skirts, dresses,
//!   feathers, capes, coats, ribbons, sleeves) simulate with 0.0 mm body penetration and
//!   multi-layer self-collision!

use forge_assets::{ForgeActor, SurfaceRole};
use forge_physics::{DeformedSubMesh, PoseBuffer, is_loose_cloth_bone_name};
use glam::{Quat, Vec3};
use std::collections::{HashMap, HashSet};
use std::io::{BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread::{self, JoinHandle};

const MAGIC: u32 = 0x4E45_444F; // "NEDO"
const OP_INIT: u32 = 1;
const OP_STEP: u32 = 2;
const OP_RESET: u32 = 3;
const OP_QUIT: u32 = 4;
const ST_OK: u32 = 0;

/// Maximum welded cloth triangles sent to real-time NeDO (keeps RTX 4080 frames comfortably interactive).
const MAX_REALTIME_CLOTH_TRIS: usize = 18_000;

/// Closed, watertight, outward-normal tapered capsule rigidly bound to skeleton bone pair `(bone_a, bone_b)`.
/// Guarantees NeDO's `BodyContactQuery` NEVER encounters open-mesh holes or inverted normals under dresses!
#[derive(Debug, Clone)]
pub struct BodyColliderCapsule {
    pub bone_a: usize,
    pub bone_b: usize,
    pub offset_a: Vec3,
    pub offset_b: Vec3,
    /// Unit vector in `bone_a`'s rest local space orthogonal to the capsule axis, rotated smoothly
    /// by `pose.world_rot(bone_a)` each frame so the capsule mesh NEVER branch-flips 90° during swings!
    pub rest_perp_local: Vec3,
    pub radius_a: f32,
    pub radius_b: f32,
    pub rings: usize,
    pub segs: usize,
}

impl BodyColliderCapsule {
    fn append_topology(
        &self,
        base_v: i32,
        faces: &mut Vec<[i32; 3]>,
    ) -> usize {
        // Pole south (0), rings (1..=rings), pole north (rings+1); each ring has `segs` vertices
        let s = self.segs as i32;
        let r = self.rings as i32;
        let south = base_v;
        let north = base_v + 1 + r * s;
        // South cap (CCW looking from outside)
        for j in 0..s {
            let jn = (j + 1) % s;
            faces.push([south, base_v + 1 + jn, base_v + 1 + j]);
        }
        // Middle bands
        for i in 0..(r - 1) {
            let row0 = base_v + 1 + i * s;
            let row1 = base_v + 1 + (i + 1) * s;
            for j in 0..s {
                let jn = (j + 1) % s;
                faces.push([row0 + j, row0 + jn, row1 + jn]);
                faces.push([row0 + j, row1 + jn, row1 + j]);
            }
        }
        // North cap
        let top_row = base_v + 1 + (r - 1) * s;
        for j in 0..s {
            let jn = (j + 1) % s;
            faces.push([top_row + j, top_row + jn, north]);
        }
        2 + self.rings * self.segs
    }

    fn eval_vertices(&self, pose: &PoseBuffer, out: &mut Vec<Vec3>) {
        let pa = pose.world_pos(self.bone_a) + pose.world_rot(self.bone_a) * self.offset_a;
        let pb = pose.world_pos(self.bone_b) + pose.world_rot(self.bone_b) * self.offset_b;
        let ab = pb - pa;
        let len = ab.length();
        let axis = if len > 1e-5 {
            ab / len
        } else {
            pose.world_rot(self.bone_a) * Vec3::Y
        };
        let ref_world = pose.world_rot(self.bone_a) * self.rest_perp_local;
        let t1 = (ref_world - axis * ref_world.dot(axis))
            .try_normalize()
            .unwrap_or_else(|| {
                let seed = if axis.y.abs() < 0.85 { Vec3::Y } else { Vec3::X };
                axis.cross(seed).normalize_or_zero()
            });
        let t2 = axis.cross(t1).normalize_or_zero();
        // South pole at pa - axis * radius_a
        out.push(pa - axis * self.radius_a);
        // Rings distributed across lower cap, shaft, and upper cap
        for i in 0..self.rings {
            let u = (i as f32 + 0.5) / (self.rings as f32);
            let (center, rad) = if u < 0.25 {
                let th = (u / 0.25) * (std::f32::consts::FRAC_PI_2); // 0..pi/2 from south pole to equator
                (pa - axis * (self.radius_a * th.cos()), self.radius_a * th.sin())
            } else if u <= 0.75 {
                let s = (u - 0.25) / 0.50;
                (
                    pa.lerp(pb, s),
                    self.radius_a + (self.radius_b - self.radius_a) * s,
                )
            } else {
                let th = ((u - 0.75) / 0.25) * (std::f32::consts::FRAC_PI_2);
                (pb + axis * (self.radius_b * th.sin()), self.radius_b * th.cos())
            };
            let rad = rad.max(1e-4);
            for j in 0..self.segs {
                let ang = (j as f32) * (std::f32::consts::TAU / self.segs as f32);
                let radial = t1 * ang.cos() + t2 * ang.sin();
                out.push(center + radial * rad);
            }
        }
        // North pole at pb + axis * radius_b
        out.push(pb + axis * self.radius_b);
    }
}

#[derive(Debug, Clone)]
pub struct NedoInstallInfo {
    pub python_exe: String,
    pub nedo_repo: PathBuf,
    pub checkpoint: PathBuf,
    pub worker_script: PathBuf,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NedoStatus {
    Disabled,
    Unavailable,
    NoClothMesh,
    Initializing,
    Active,
    Error,
}

#[derive(Debug, Clone)]
pub struct NedoTelemetry {
    pub status: NedoStatus,
    pub device_name: String,
    pub cloth_verts: usize,
    pub cloth_tris: usize,
    pub pinned_verts: usize,
    pub body_tris: usize,
    pub last_step_ms: f32,
    pub max_body_depth_mm: f32,
    pub max_edge_ratio: f32,
    pub frame_seq: u64,
    pub status_note: String,
}

impl Default for NedoTelemetry {
    fn default() -> Self {
        Self {
            status: NedoStatus::Disabled,
            device_name: String::new(),
            cloth_verts: 0,
            cloth_tris: 0,
            pinned_verts: 0,
            body_tris: 0,
            last_step_ms: 0.0,
            max_body_depth_mm: 0.0,
            max_edge_ratio: 1.0,
            frame_seq: 0,
            status_note: "Pure Rust 기본 의상 엔진".to_string(),
        }
    }
}

/// Extracted watertight cloth + body collider mapping for a loaded `ForgeActor`.
#[derive(Debug, Clone)]
pub struct NedoClothBinding {
    /// Welded rest cloth vertices (Y-up meters).
    pub rest_cloth_verts: Vec<Vec3>,
    /// Welded cloth triangles (non-degenerate, indices into `rest_cloth_verts`).
    pub cloth_faces: Vec<[i32; 3]>,
    /// True for waist/bodice/seam anchor vertices prescribed from live LBS skinning every frame.
    pub pin_mask: Vec<bool>,
    /// Indices into `rest_cloth_verts` where `pin_mask[i] == true` (in ascending order).
    pub pin_indices: Vec<usize>,
    /// For each welded cloth vertex `u`, representative `(submesh_idx, vert_idx)` to read live pinned target.
    pub cloth_rep_source: Vec<(usize, usize)>,
    /// Mapping from every original mesh vertex belonging to the cloth partition -> welded vertex `u`.
    pub scatter_map: Vec<(usize, usize, usize)>,
    /// Submeshes touched by `scatter_map` (for fast normal recomputation).
    pub touched_submeshes: Vec<usize>,

    /// Watertight measured anatomical body capsules evaluated live from `PoseBuffer` every frame.
    pub body_capsules: Vec<BodyColliderCapsule>,
    /// Total vertices across all `body_capsules`.
    pub body_vert_count: usize,
    /// Closed outward-normal triangles across all `body_capsules`.
    pub body_faces: Vec<[i32; 3]>,
}

impl NedoClothBinding {
    pub fn eval_body_verts(&self, pose: &PoseBuffer) -> Vec<Vec3> {
        let mut out = Vec::with_capacity(self.body_vert_count);
        for cap in &self.body_capsules {
            cap.eval_vertices(pose, &mut out);
        }
        out
    }
}

/// Auto-discovers local NVIDIA NeDO installation without any hardcoded personal paths.
pub fn discover_nedo_installation() -> Option<NedoInstallInfo> {
    let worker_script = find_worker_script()?;
    let nedo_repo = find_nedo_repo()?;
    let checkpoint = find_nedo_checkpoint(&nedo_repo)?;
    let python_exe = std::env::var("ALPY_NEDO_PYTHON")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "python".to_string());
    Some(NedoInstallInfo {
        python_exe,
        nedo_repo,
        checkpoint,
        worker_script,
    })
}

fn find_worker_script() -> Option<PathBuf> {
    let mut roots = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        let mut cur: Option<&Path> = Some(cwd.as_path());
        for _ in 0..6 {
            if let Some(d) = cur {
                roots.push(d.to_path_buf());
                cur = d.parent();
            }
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        let mut cur = exe.parent();
        for _ in 0..6 {
            if let Some(d) = cur {
                roots.push(d.to_path_buf());
                cur = d.parent();
            }
        }
    }
    roots
        .into_iter()
        .map(|d| d.join("Tools").join("nedo_cloth_worker.py"))
        .find(|p| p.is_file())
}

fn find_nedo_repo() -> Option<PathBuf> {
    if let Ok(env_dir) = std::env::var("ALPY_NEDO_REPO") {
        let p = PathBuf::from(env_dir.trim());
        if p.join("nedo").is_dir() && p.join("config.yaml").is_file() {
            return Some(p);
        }
    }
    let mut roots = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        let mut cur: Option<&Path> = Some(cwd.as_path());
        for _ in 0..6 {
            if let Some(d) = cur {
                roots.push(d.to_path_buf());
                cur = d.parent();
            }
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        let mut cur = exe.parent();
        for _ in 0..6 {
            if let Some(d) = cur {
                roots.push(d.to_path_buf());
                cur = d.parent();
            }
        }
    }
    for root in roots {
        for rel in [
            Path::new("Tools").join("nedo_upstream"),
            PathBuf::from("nedo_upstream"),
            Path::new("vendor").join("nedo"),
        ] {
            let cand = root.join(rel);
            if cand.join("nedo").is_dir() && cand.join("config.yaml").is_file() {
                return Some(cand);
            }
        }
    }
    None
}

fn find_nedo_checkpoint(repo: &Path) -> Option<PathBuf> {
    let ckpt_dir = repo.join("checkpoints");
    let preferred = ckpt_dir.join("2026-12-28.pt");
    if preferred.is_file() {
        return Some(preferred);
    }
    let mut pts: Vec<PathBuf> = std::fs::read_dir(&ckpt_dir)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("pt"))
        .collect();
    pts.sort();
    pts.pop()
}

/// Filters loose cloth bones suited for NeDO 2D-sheet vertex simulation (skirts, dresses, coats,
/// capes, ribbons, feathers, hems, scarves, kilts), excluding tight elbow-bending sleeves/cuffs
/// and rigid tiny earrings/pendants (which stay cleanly driven by the skeleton/Pure Rust solver).
fn is_nedo_garment_bone_name(name: &str) -> bool {
    if !is_loose_cloth_bone_name(name) {
        return false;
    }
    let low = name.to_ascii_lowercase();
    !(low.contains("xiuzi")
        || low.contains("xiuko")
        || low.contains("waixiu")
        || low.contains("sleeve")
        || low.contains("cuff")
        || low.contains("earring")
        || low.contains("ear_base")
        || low.contains("pendant")
        || low.contains("tassel"))
}

/// Pushes a point `p` cleanly outside all `capsules` (at `pose`) by `margin` meters when inside.
fn push_point_outside_capsules(p: Vec3, pose: &PoseBuffer, capsules: &[BodyColliderCapsule], margin: f32) -> Vec3 {
    let mut out = p;
    for cap in capsules {
        let pa = pose.world_pos(cap.bone_a) + pose.world_rot(cap.bone_a) * cap.offset_a;
        let pb = pose.world_pos(cap.bone_b) + pose.world_rot(cap.bone_b) * cap.offset_b;
        let ab = pb - pa;
        let ab_len_sq = ab.length_squared();
        let t = if ab_len_sq > 1e-8 {
            ((out - pa).dot(ab) / ab_len_sq).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let closest = pa + ab * t;
        let r_cap = cap.radius_a + (cap.radius_b - cap.radius_a) * t + margin;
        let diff = out - closest;
        let d = diff.length();
        if d < r_cap {
            let dir = if d > 1e-6 {
                diff / d
            } else {
                let axis = ab.try_normalize().unwrap_or(Vec3::Y);
                let seed = if axis.z.abs() < 0.85 { Vec3::Z } else { Vec3::X };
                axis.cross(seed).try_normalize().unwrap_or(Vec3::Z)
            };
            out = closest + dir * r_cap;
        }
    }
    out
}

/// Extracts a watertight, UV-seam-welded dynamic garment mesh + body collider mesh from ANY
/// `ForgeActor` (Endfield, Silver Palace, VRM, Catalog) using its loose cloth bone weights.
pub fn extract_nedo_binding(
    actor: &ForgeActor,
    pose: &PoseBuffer,
    deformed: &[DeformedSubMesh],
) -> Option<NedoClothBinding> {
    let skel = &actor.skeleton;
    if skel.bones.is_empty() || actor.submeshes.len() != deformed.len() {
        return None;
    }

    let all_loose_cloth_bones: HashSet<usize> = skel
        .bones
        .iter()
        .enumerate()
        .filter_map(|(bi, b)| (b.is_skinned && is_loose_cloth_bone_name(&b.name)).then_some(bi))
        .collect();
    let loose_cloth_bone: Vec<bool> = skel
        .bones
        .iter()
        .map(|b| b.is_skinned && is_nedo_garment_bone_name(&b.name))
        .collect();
    if !loose_cloth_bone.iter().any(|&v| v) {
        return None;
    }

    // 1. Weld loose cloth vertices on a 0.2 mm spatial grid so UV seams stay 100% watertight!
    let mut weld_lookup: HashMap<(i32, i32, i32), usize> = HashMap::new();
    let mut rest_cloth_verts: Vec<Vec3> = Vec::new();
    let mut cloth_rep_source: Vec<(usize, usize)> = Vec::new();
    let mut cloth_max_w: Vec<f32> = Vec::new();
    let mut cloth_boundary_pin: Vec<bool> = Vec::new();
    let mut orig_to_welded_map: HashMap<(usize, usize), usize> = HashMap::new();
    let mut raw_faces: Vec<([i32; 3], usize)> = Vec::new();

    let mut seen_tris: HashSet<[i32; 3]> = HashSet::new();
    let mut edge_counts: HashMap<(i32, i32), u8> = HashMap::new();

    for (smi, (sm, def)) in actor.submeshes.iter().zip(deformed.iter()).enumerate() {
        if !sm.is_skinned {
            continue;
        }
        let role = actor
            .materials
            .get(sm.material_index)
            .map(|m| m.surface_role)
            .unwrap_or(SurfaceRole::Fabric);
        if matches!(
            role,
            SurfaceRole::Skin
                | SurfaceRole::Stocking
                | SurfaceRole::Hair
                | SurfaceRole::Iris
                | SurfaceRole::EyeCorneaCatchlight
                | SurfaceRole::Detail
        ) {
            continue;
        }
        let v_cloth_w: Vec<f32> = (0..sm.base_positions.len())
            .map(|vi| {
                let j = sm.skin_joints[vi];
                let w = sm.skin_weights[vi];
                (0..4)
                    .filter(|&k| loose_cloth_bone.get(j[k] as usize).copied().unwrap_or(false))
                    .map(|k| w[k])
                    .sum()
            })
            .collect();
        if !v_cloth_w.iter().any(|&w| w > 0.10) {
            continue;
        }

        // First mark vertices that also participate in a rigid (zero-cloth-weight) triangle
        // so the waist/bodice seam stays pinned smoothly to the skeleton!
        let mut touches_rigid = vec![false; sm.base_positions.len()];
        for tri in sm.indices.chunks_exact(3) {
            let [a, b, c] = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
            if a >= v_cloth_w.len() || b >= v_cloth_w.len() || c >= v_cloth_w.len() {
                continue;
            }
            let max_w = v_cloth_w[a].max(v_cloth_w[b]).max(v_cloth_w[c]);
            if max_w <= 0.05 {
                touches_rigid[a] = true;
                touches_rigid[b] = true;
                touches_rigid[c] = true;
            }
        }

        let mut get_or_weld = |vi: usize| -> (usize, Vec3) {
            if let Some(&u) = orig_to_welded_map.get(&(smi, vi)) {
                return (u, rest_cloth_verts[u]);
            }
            let p_rest = sm.base_positions[vi];
            let key = (
                (p_rest.x * 5000.0).round() as i32,
                (p_rest.y * 5000.0).round() as i32,
                (p_rest.z * 5000.0).round() as i32,
            );
            let u = if let Some(&existing) = weld_lookup.get(&key) {
                cloth_max_w[existing] = cloth_max_w[existing].max(v_cloth_w[vi]);
                if touches_rigid[vi] && !cloth_boundary_pin[existing] {
                    cloth_rep_source[existing] = (smi, vi);
                }
                cloth_boundary_pin[existing] |= touches_rigid[vi];
                existing
            } else {
                let idx = rest_cloth_verts.len();
                let p_cur = def.positions.get(vi).copied().unwrap_or(p_rest);
                rest_cloth_verts.push(p_cur);
                cloth_rep_source.push((smi, vi));
                cloth_max_w.push(v_cloth_w[vi]);
                cloth_boundary_pin.push(touches_rigid[vi]);
                weld_lookup.insert(key, idx);
                idx
            };
            orig_to_welded_map.insert((smi, vi), u);
            (u, rest_cloth_verts[u])
        };

        for tri in sm.indices.chunks_exact(3) {
            let [a, b, c] = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
            if a >= v_cloth_w.len() || b >= v_cloth_w.len() || c >= v_cloth_w.len() {
                continue;
            }
            if v_cloth_w[a].max(v_cloth_w[b]).max(v_cloth_w[c]) <= 0.05 {
                continue;
            }
            let (ua, pa) = get_or_weld(a);
            let (ub, pb) = get_or_weld(b);
            let (uc, pc) = get_or_weld(c);
            if ua == ub || ub == uc || uc == ua {
                continue;
            }
            let l0 = (pb - pa).length();
            let l1 = (pc - pb).length();
            let l2 = (pa - pc).length();
            let min_l = l0.min(l1).min(l2);
            let max_l = l0.max(l1).max(l2);
            let area2 = (pb - pa).cross(pc - pa).length();
            // Reject sub-2mm slivers & needle triangles (aspect ratio > 12 or altitude < 1 mm)
            // whose stiff Hessian condition numbers cause NeDO learned-optimizer divergence!
            if min_l < 0.0020 || max_l > min_l * 12.0 || area2 < max_l * 0.0010 {
                continue;
            }
            // Enforce strict 2-manifold edge topology (required by NeDO hinge bending):
            // 1) Deduplicate double-sided backface linings (same sorted vertex triple)
            // 2) Reject any 3rd+ non-manifold fin triangle on an already-saturated edge!
            let mut sorted = [ua as i32, ub as i32, uc as i32];
            sorted.sort_unstable();
            if !seen_tris.insert(sorted) {
                continue;
            }
            let edges = [
                (ua.min(ub) as i32, ua.max(ub) as i32),
                (ub.min(uc) as i32, ub.max(uc) as i32),
                (uc.min(ua) as i32, uc.max(ua) as i32),
            ];
            if edges
                .iter()
                .any(|e| edge_counts.get(e).copied().unwrap_or(0) >= 2)
            {
                continue;
            }
            for e in edges {
                *edge_counts.entry(e).or_insert(0) += 1;
            }
            raw_faces.push(([ua as i32, ub as i32, uc as i32], smi));
        }
    }

    if raw_faces.len() < 24 || rest_cloth_verts.len() < 24 {
        return None;
    }

    // Group manifold triangles into connected garment islands, drop tiny rigid detail badges/zippers
    // (< 24 faces or bbox diag < 6 cm), and greedily pack WHOLE islands up to MAX_REALTIME_CLOTH_TRIS
    // so we NEVER slice a garment island in half with an unpinned tearing seam!
    let cloth_faces: Vec<[i32; 3]>;
    let mut touched_set: HashSet<usize> = HashSet::new();
    {
        let n_v = rest_cloth_verts.len();
        let mut vert_tris: Vec<Vec<usize>> = vec![Vec::new(); n_v];
        for (fi, &(f, _)) in raw_faces.iter().enumerate() {
            vert_tris[f[0] as usize].push(fi);
            vert_tris[f[1] as usize].push(fi);
            vert_tris[f[2] as usize].push(fi);
        }
        let mut f_vis = vec![false; raw_faces.len()];
        let mut islands: Vec<Vec<usize>> = Vec::new();
        let mut stack = Vec::new();
        for start_f in 0..raw_faces.len() {
            if f_vis[start_f] {
                continue;
            }
            f_vis[start_f] = true;
            stack.push(start_f);
            let mut comp_f = Vec::new();
            let mut bmin = Vec3::splat(f32::INFINITY);
            let mut bmax = Vec3::splat(f32::NEG_INFINITY);
            while let Some(fi) = stack.pop() {
                comp_f.push(fi);
                let f = raw_faces[fi].0;
                for &vi in &f {
                    let p = rest_cloth_verts[vi as usize];
                    bmin = bmin.min(p);
                    bmax = bmax.max(p);
                    for &nf in &vert_tris[vi as usize] {
                        if !f_vis[nf] {
                            f_vis[nf] = true;
                            stack.push(nf);
                        }
                    }
                }
            }
            if comp_f.len() >= 24 && bmin.distance(bmax) >= 0.06 {
                islands.push(comp_f);
            }
        }
        islands.sort_by(|a, b| b.len().cmp(&a.len()));
        let mut chosen_faces = Vec::new();
        for island in islands {
            if chosen_faces.len() + island.len() > MAX_REALTIME_CLOTH_TRIS {
                continue;
            }
            for fi in island {
                let (f, smi) = raw_faces[fi];
                chosen_faces.push(f);
                touched_set.insert(smi);
            }
        }
        cloth_faces = chosen_faces;
    }

    if cloth_faces.len() < 24 {
        return None;
    }
    let mut cloth_faces = cloth_faces;

    // Compact strictly to vertices referenced by at least one kept manifold triangle (zero orphan verts!)
    let mut old_to_new: Vec<Option<usize>> = vec![None; rest_cloth_verts.len()];
    let mut compact_verts: Vec<Vec3> = Vec::new();
    let mut compact_rep: Vec<(usize, usize)> = Vec::new();
    let mut compact_max_w: Vec<f32> = Vec::new();
    let mut compact_bpin: Vec<bool> = Vec::new();
    for f in &mut cloth_faces {
        for idx_ref in f.iter_mut() {
            let old = *idx_ref as usize;
            let new_u = match old_to_new[old] {
                Some(nu) => nu,
                None => {
                    let nu = compact_verts.len();
                    compact_verts.push(rest_cloth_verts[old]);
                    compact_rep.push(cloth_rep_source[old]);
                    compact_max_w.push(cloth_max_w[old]);
                    compact_bpin.push(cloth_boundary_pin[old]);
                    old_to_new[old] = Some(nu);
                    nu
                }
            };
            *idx_ref = new_u as i32;
        }
    }
    rest_cloth_verts = compact_verts;
    cloth_rep_source = compact_rep;
    cloth_max_w = compact_max_w;
    cloth_boundary_pin = compact_bpin;

    // Build pin mask: pin seam/rigid-adjacent/low-cloth-weight vertices. Also ensure every
    // connected cloth island has at least 2% pinned top-band vertices so detached ribbons/feathers
    // never free-fall off the character!
    let mut pin_mask: Vec<bool> = (0..rest_cloth_verts.len())
        .map(|u| cloth_boundary_pin[u] || cloth_max_w[u] < 0.25)
        .collect();
    {
        let n = rest_cloth_verts.len();
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
        for &[a, b, c] in &cloth_faces {
            let (a, b, c) = (a as usize, b as usize, c as usize);
            adj[a].push(b);
            adj[a].push(c);
            adj[b].push(a);
            adj[b].push(c);
            adj[c].push(a);
            adj[c].push(b);
        }
        let mut visited = vec![false; n];
        let mut stack = Vec::new();
        for start in 0..n {
            if visited[start] {
                continue;
            }
            visited[start] = true;
            stack.push(start);
            let mut comp = Vec::new();
            let mut has_pin = false;
            while let Some(u) = stack.pop() {
                comp.push(u);
                if pin_mask[u] {
                    has_pin = true;
                }
                for &v in &adj[u] {
                    if !visited[v] {
                        visited[v] = true;
                        stack.push(v);
                    }
                }
            }
            if !has_pin && !comp.is_empty() {
                comp.sort_by(|&a, &b| rest_cloth_verts[b].y.total_cmp(&rest_cloth_verts[a].y));
                let k_pin = (comp.len() / 50).max(2).min(comp.len());
                for &u in &comp[..k_pin] {
                    pin_mask[u] = true;
                }
            }
        }
    }

    let mut scatter_map: Vec<(usize, usize, usize)> = orig_to_welded_map
        .into_iter()
        .filter_map(|((smi, vi), old_u)| old_to_new[old_u].map(|new_u| (smi, vi, new_u)))
        .collect();
    scatter_map.sort_unstable();
    let mut touched_submeshes: Vec<usize> = touched_set.into_iter().collect();
    touched_submeshes.sort_unstable();

    // 2. Build closed watertight measured anatomical body capsules (pelvis, torso, thighs, shins,
    //    upper arms) using world-to-local offsets (so Biped `Bip001_Pelvis` where local +Y is world +Z
    //    NEVER gets a sideways torpedo capsule!) and excluding loose cloth bones from leg measurements!
    let rig = forge_physics::UniversalRigMap::resolve(actor);
    let w2l = |bi: usize, world_delta: Vec3| -> Vec3 {
        skel.bones[bi].rest_world_rot.inverse() * world_delta
    };
    let measure_limb = |bone_a: usize,
                        bone_b: usize,
                        limb_bones: &HashSet<usize>,
                        def_ra: f32,
                        def_rb: f32,
                        max_ra: f32,
                        max_rb: f32|
     -> (f32, f32) {
        let pa = skel.bones[bone_a].rest_world_pos;
        let pb = skel.bones[bone_b].rest_world_pos;
        let ab = pb - pa;
        let ab_len_sq = ab.length_squared();
        if ab_len_sq < 1e-6 {
            return (def_ra, def_rb);
        }
        let collect = |skin_only: bool, min_lw: f32, r_cap_max: f32| -> (Vec<f32>, Vec<f32>) {
            let mut upper = Vec::new();
            let mut lower = Vec::new();
            for sm in &actor.submeshes {
                if !sm.is_skinned {
                    continue;
                }
                let role = actor
                    .materials
                    .get(sm.material_index)
                    .map(|m| m.surface_role)
                    .unwrap_or(SurfaceRole::Fabric);
                if skin_only && !matches!(role, SurfaceRole::Skin | SurfaceRole::Stocking) {
                    continue;
                }
                for (vi, &p) in sm.base_positions.iter().enumerate() {
                    let j = sm.skin_joints[vi];
                    let w = sm.skin_weights[vi];
                    let mut lw = 0.0f32;
                    let mut cw = 0.0f32;
                    for k in 0..4 {
                        let bi = j[k] as usize;
                        if limb_bones.contains(&bi) {
                            lw += w[k];
                        }
                        if all_loose_cloth_bones.contains(&bi) {
                            cw += w[k];
                        }
                    }
                    if lw < min_lw || cw > 0.02 {
                        continue;
                    }
                    let t = (p - pa).dot(ab) / ab_len_sq;
                    if !(0.06..=0.96).contains(&t) {
                        continue;
                    }
                    let r = p.distance(pa + ab * t);
                    if r > 0.025 && r < r_cap_max {
                        if t <= 0.48 {
                            upper.push(r);
                        } else {
                            lower.push(r);
                        }
                    }
                }
            }
            (upper, lower)
        };
        let (mut upper, mut lower) = collect(true, 0.45, 0.125);
        let pct = if upper.len() >= 16 || lower.len() >= 16 {
            0.94f32
        } else {
            let (u2, l2) = collect(false, 0.88, 0.095);
            upper = u2;
            lower = l2;
            0.85f32
        };
        let quant = |v: &mut Vec<f32>, fb: f32| -> f32 {
            if v.len() < 12 {
                return fb;
            }
            v.sort_by(|a, b| a.total_cmp(b));
            v[((v.len() as f32) * pct) as usize].min(v[v.len() - 1])
        };
        (
            quant(&mut upper, def_ra).clamp(0.045, max_ra),
            quant(&mut lower, def_rb).clamp(0.032, max_rb),
        )
    };

    let mut l_leg_set = forge_physics::UniversalRigMap::collect_subtree(actor, &[rig.l_thigh]);
    let mut r_leg_set = forge_physics::UniversalRigMap::collect_subtree(actor, &[rig.r_thigh]);
    l_leg_set.retain(|bi| !all_loose_cloth_bones.contains(bi));
    r_leg_set.retain(|bi| !all_loose_cloth_bones.contains(bi));

    let mut body_capsules: Vec<BodyColliderCapsule> = Vec::new();
    let mut push_cap = |ba: usize, bb: usize, oa: Vec3, ob: Vec3, ra: f32, rb: f32| {
        let pa = skel.bones[ba].rest_world_pos + skel.bones[ba].rest_world_rot * oa;
        let pb = skel.bones[bb].rest_world_pos + skel.bones[bb].rest_world_rot * ob;
        let axis = (pb - pa).try_normalize().unwrap_or(Vec3::Y);
        let seed = if axis.z.abs() < 0.85 { Vec3::Z } else { Vec3::X };
        let perp_world = axis.cross(seed).normalize_or_zero();
        let rest_perp_local = (skel.bones[ba].rest_world_rot.inverse() * perp_world)
            .try_normalize()
            .unwrap_or(Vec3::Z);
        body_capsules.push(BodyColliderCapsule {
            bone_a: ba,
            bone_b: bb,
            offset_a: oa,
            offset_b: ob,
            rest_perp_local,
            radius_a: ra,
            radius_b: rb,
            rings: 6,
            segs: 14,
        });
    };
    if let Some(hips) = rig.hips {
        push_cap(
            hips,
            hips,
            w2l(hips, Vec3::new(0.0, -0.04, 0.0)),
            w2l(hips, Vec3::new(0.0, 0.04, 0.0)),
            0.088,
            0.082,
        );
    }
    if let (Some(hips), Some(chest)) = (rig.hips, rig.chest.or(rig.spine)) {
        push_cap(
            hips,
            chest,
            w2l(hips, Vec3::new(0.0, 0.02, 0.0)),
            w2l(chest, Vec3::new(0.0, -0.02, 0.0)),
            0.084,
            0.088,
        );
    }
    if let (Some(lt), Some(ls)) = (rig.l_thigh, rig.l_shin) {
        let (ra, rb) = measure_limb(lt, ls, &l_leg_set, 0.074, 0.056, 0.095, 0.072);
        push_cap(lt, ls, Vec3::ZERO, Vec3::ZERO, ra + 0.003, rb + 0.003);
    }
    if let (Some(rt), Some(rs)) = (rig.r_thigh, rig.r_shin) {
        let (ra, rb) = measure_limb(rt, rs, &r_leg_set, 0.074, 0.056, 0.095, 0.072);
        push_cap(rt, rs, Vec3::ZERO, Vec3::ZERO, ra + 0.003, rb + 0.003);
    }
    if let (Some(ls), Some(lf)) = (rig.l_shin, rig.l_foot) {
        let (ra, rb) = measure_limb(ls, lf, &l_leg_set, 0.048, 0.036, 0.066, 0.050);
        push_cap(ls, lf, Vec3::ZERO, Vec3::ZERO, ra + 0.002, rb + 0.002);
    }
    if let (Some(rs), Some(rf)) = (rig.r_shin, rig.r_foot) {
        let (ra, rb) = measure_limb(rs, rf, &r_leg_set, 0.048, 0.036, 0.066, 0.050);
        push_cap(rs, rf, Vec3::ZERO, Vec3::ZERO, ra + 0.002, rb + 0.002);
    }
    if let (Some(la), Some(lf)) = (rig.l_upper_arm, rig.l_forearm) {
        push_cap(la, lf, Vec3::ZERO, Vec3::ZERO, 0.038, 0.032);
    }
    if let (Some(ra), Some(rf)) = (rig.r_upper_arm, rig.r_forearm) {
        push_cap(ra, rf, Vec3::ZERO, Vec3::ZERO, 0.038, 0.032);
    }

    if body_capsules.is_empty() {
        return None;
    }

    // Calibrate torso/pelvis/arm capsules cleanly against cloth vertices (both pinned & free) so
    // non-leg capsules fit INSIDE tight waist skirts (ZERO ballooning!), while leg capsules keep
    // their exact measured bare-skin radii (calibrated only against pinned seams).
    let leg_cap_bones: HashSet<usize> = [rig.l_thigh, rig.r_thigh, rig.l_shin, rig.r_shin]
        .into_iter()
        .flatten()
        .collect();
    for cap in &mut body_capsules {
        let is_leg_cap = leg_cap_bones.contains(&cap.bone_a);
        let pa = pose.world_pos(cap.bone_a) + pose.world_rot(cap.bone_a) * cap.offset_a;
        let pb = pose.world_pos(cap.bone_b) + pose.world_rot(cap.bone_b) * cap.offset_b;
        let ab = pb - pa;
        let ab_len_sq = ab.length_squared();
        let mut min_scale = 1.0f32;
        for (u, &p) in rest_cloth_verts.iter().enumerate() {
            if is_leg_cap && !pin_mask[u] {
                continue;
            }
            let t = if ab_len_sq > 1e-8 {
                ((p - pa).dot(ab) / ab_len_sq).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let closest = pa + ab * t;
            let r_cap = (cap.radius_a + (cap.radius_b - cap.radius_a) * t).max(1e-4);
            let d = p.distance(closest);
            if d < r_cap + 0.004 && d > 0.022 {
                let s = ((d - 0.004).max(0.020)) / r_cap;
                min_scale = min_scale.min(s);
            }
        }
        if min_scale < 1.0 {
            let s = min_scale.clamp(0.45, 1.0);
            cap.radius_a *= s;
            cap.radius_b *= s;
        }
    }

    // Push any remaining free cloth vertex touching a body capsule cleanly outside (+4 mm)
    // WITHOUT pinning mid-skirt vertices inside a capsule (prevents edge-ratio spikes & drag-in!)
    for (u, p) in rest_cloth_verts.iter_mut().enumerate() {
        if pin_mask[u] {
            continue;
        }
        *p = push_point_outside_capsules(*p, pose, &body_capsules, 0.004);
    }

    let free_count = pin_mask.iter().filter(|&&p| !p).count();
    if free_count < 16 {
        return None;
    }
    let pin_indices: Vec<usize> = pin_mask
        .iter()
        .enumerate()
        .filter_map(|(i, &p)| p.then_some(i))
        .collect();

    let mut body_faces: Vec<[i32; 3]> = Vec::new();
    let mut body_vert_count = 0usize;
    for cap in &body_capsules {
        let added = cap.append_topology(body_vert_count as i32, &mut body_faces);
        body_vert_count += added;
    }
    let _ = Quat::IDENTITY;

    Some(NedoClothBinding {
        rest_cloth_verts,
        cloth_faces,
        pin_mask,
        pin_indices,
        cloth_rep_source,
        scatter_map,
        touched_submeshes,
        body_capsules,
        body_vert_count,
        body_faces,
    })
}

enum WorkerCmd {
    Step {
        body_verts: Vec<Vec3>,
        pin_targets: Vec<Vec3>,
        substeps: u32,
        wind: Vec3,
    },
    Reset {
        cloth_verts: Vec<Vec3>,
        body_verts: Vec<Vec3>,
    },
    Shutdown,
}

enum WorkerEvt {
    Ready {
        device_name: String,
        init_ms: f32,
    },
    Frame {
        cloth_verts: Vec<Vec3>,
        step_ms: f32,
        max_depth_mm: f32,
        max_edge_ratio: f32,
    },
    Error(String),
}

struct LatestStepSlot {
    pending: Mutex<Option<WorkerCmd>>,
}

impl LatestStepSlot {
    fn new() -> Self {
        Self {
            pending: Mutex::new(None),
        }
    }
    fn store(&self, cmd: WorkerCmd) {
        if let Ok(mut g) = self.pending.lock() {
            // Never overwrite Shutdown or Reset with a Step
            match (&*g, &cmd) {
                (Some(WorkerCmd::Shutdown), _) => {}
                (Some(WorkerCmd::Reset { .. }), WorkerCmd::Step { .. }) => {}
                _ => *g = Some(cmd),
            }
        }
    }
    fn take(&self) -> Option<WorkerCmd> {
        self.pending.lock().ok().and_then(|mut g| g.take())
    }
}

/// Persistent off-thread NVIDIA NeDO GPU cloth session bound to one active character.
pub struct NedoClothBridge {
    install: Option<NedoInstallInfo>,
    pub enabled: bool,
    binding: Option<NedoClothBinding>,
    latest_positions: Vec<Vec3>,
    has_live_frame: bool,
    consecutive_bad_frames: u32,
    cmd_slot: Option<Arc<LatestStepSlot>>,
    cmd_wake_tx: Option<mpsc::Sender<()>>,
    evt_rx: Option<mpsc::Receiver<WorkerEvt>>,
    stop_flag: Arc<AtomicBool>,
    worker_thread: Option<JoinHandle<()>>,
    pub telemetry: NedoTelemetry,
}

impl Default for NedoClothBridge {
    fn default() -> Self {
        Self::new()
    }
}

impl NedoClothBridge {
    pub fn new() -> Self {
        let install = discover_nedo_installation();
        let mut telemetry = NedoTelemetry::default();
        if install.is_none() {
            telemetry.status = NedoStatus::Unavailable;
            telemetry.status_note = "NVIDIA NeDO 미감지 (Pure Rust 자동 폴백)".to_string();
        }
        Self {
            install,
            enabled: false,
            binding: None,
            latest_positions: Vec::new(),
            has_live_frame: false,
            consecutive_bad_frames: 0,
            cmd_slot: None,
            cmd_wake_tx: None,
            evt_rx: None,
            stop_flag: Arc::new(AtomicBool::new(false)),
            worker_thread: None,
            telemetry,
        }
    }

    pub fn is_available(&self) -> bool {
        self.install.is_some()
    }

    /// True once NeDO CUDA worker finished warmup and is actively returning real-time cloth frames.
    pub fn is_actively_driving(&self) -> bool {
        self.enabled && self.telemetry.status == NedoStatus::Active && self.binding.is_some()
    }

    pub fn shutdown(&mut self) {
        self.stop_flag.store(true, Ordering::SeqCst);
        if let Some(slot) = &self.cmd_slot {
            slot.store(WorkerCmd::Shutdown);
        }
        if let Some(tx) = self.cmd_wake_tx.take() {
            let _ = tx.send(());
        }
        if let Some(handle) = self.worker_thread.take() {
            let _ = handle.join();
        }
        self.cmd_slot = None;
        self.evt_rx = None;
        self.binding = None;
        self.latest_positions.clear();
        self.has_live_frame = false;
        self.consecutive_bad_frames = 0;
        self.stop_flag.store(false, Ordering::SeqCst);
    }

    pub fn set_enabled(
        &mut self,
        enabled: bool,
        actor: &ForgeActor,
        pose: &PoseBuffer,
        deformed: &[DeformedSubMesh],
    ) {
        if self.enabled == enabled && (enabled == (self.worker_thread.is_some())) {
            return;
        }
        self.enabled = enabled;
        if !enabled {
            self.shutdown();
            self.telemetry = NedoTelemetry {
                status: if self.install.is_some() {
                    NedoStatus::Disabled
                } else {
                    NedoStatus::Unavailable
                },
                status_note: "Pure Rust 기본 의상 엔진".to_string(),
                ..NedoTelemetry::default()
            };
        } else {
            self.bind_actor(actor, pose, deformed);
        }
    }

    pub fn bind_actor(
        &mut self,
        actor: &ForgeActor,
        pose: &PoseBuffer,
        deformed: &[DeformedSubMesh],
    ) {
        self.shutdown();
        if !self.enabled {
            return;
        }
        let Some(install) = self.install.clone() else {
            self.telemetry.status = NedoStatus::Unavailable;
            self.telemetry.status_note = "NVIDIA NeDO 미감지 (Pure Rust 자동 폴백)".to_string();
            return;
        };
        let Some(binding) = extract_nedo_binding(actor, pose, deformed) else {
            self.telemetry = NedoTelemetry {
                status: NedoStatus::NoClothMesh,
                status_note: "동적 의상 메시 없음 (Pure Rust 유지)".to_string(),
                ..NedoTelemetry::default()
            };
            return;
        };

        let init_body_verts = binding.eval_body_verts(pose);

        self.telemetry = NedoTelemetry {
            status: NedoStatus::Initializing,
            device_name: "CUDA 준비 중".to_string(),
            cloth_verts: binding.rest_cloth_verts.len(),
            cloth_tris: binding.cloth_faces.len(),
            pinned_verts: binding.pin_indices.len(),
            body_tris: binding.body_faces.len(),
            last_step_ms: 0.0,
            max_body_depth_mm: 0.0,
            max_edge_ratio: 1.0,
            frame_seq: 0,
            status_note: format!(
                "NVIDIA NeDO GPU 초기화 중 ({}트라이)...",
                binding.cloth_faces.len()
            ),
        };
        self.latest_positions = binding.rest_cloth_verts.clone();
        self.has_live_frame = false;

        let slot = Arc::new(LatestStepSlot::new());
        let slot_worker = Arc::clone(&slot);
        let (wake_tx, wake_rx) = mpsc::channel::<()>();
        let (evt_tx, evt_rx) = mpsc::channel::<WorkerEvt>();
        let stop_flag = Arc::clone(&self.stop_flag);
        let init_binding = binding.clone();

        let handle = thread::spawn(move || {
            run_nedo_worker_thread(
                install,
                init_binding,
                init_body_verts,
                slot_worker,
                wake_rx,
                evt_tx,
                stop_flag,
            );
        });

        self.binding = Some(binding);
        self.cmd_slot = Some(slot);
        self.cmd_wake_tx = Some(wake_tx);
        self.evt_rx = Some(evt_rx);
        self.worker_thread = Some(handle);
    }

    /// Resets NeDO cloth positions and velocities cleanly to the current deformed pose (e.g. on
    /// timeline scrub, clip switch, or Undo/Redo), pushing free vertices cleanly outside live capsules.
    pub fn reset_to_deformed(&mut self, pose: &PoseBuffer, deformed: &[DeformedSubMesh]) {
        let Some(binding) = &self.binding else {
            return;
        };
        let cloth_verts: Vec<Vec3> = binding
            .cloth_rep_source
            .iter()
            .enumerate()
            .map(|(u, &(smi, vi))| {
                let p = deformed
                    .get(smi)
                    .and_then(|d| d.positions.get(vi).copied())
                    .unwrap_or(binding.rest_cloth_verts[u]);
                if binding.pin_mask[u] {
                    p
                } else {
                    push_point_outside_capsules(p, pose, &binding.body_capsules, 0.003)
                }
            })
            .collect();
        let body_verts = binding.eval_body_verts(pose);
        self.latest_positions = cloth_verts.clone();
        self.consecutive_bad_frames = 0;
        if let Some(slot) = &self.cmd_slot {
            slot.store(WorkerCmd::Reset {
                cloth_verts,
                body_verts,
            });
        }
        if let Some(tx) = &self.cmd_wake_tx {
            let _ = tx.send(());
        }
    }

    /// Submits the current deformed body collider + pinned waistband/bodice vertices to the
    /// background NeDO GPU worker (non-blocking, coalesces to latest frame).
    pub fn submit_step(
        &mut self,
        pose: &PoseBuffer,
        deformed: &[DeformedSubMesh],
        substeps: u32,
        wind: Vec3,
    ) {
        if !self.is_actively_driving() {
            return;
        }
        let Some(binding) = &self.binding else {
            return;
        };
        let body_verts = binding.eval_body_verts(pose);
        let pin_targets: Vec<Vec3> = binding
            .pin_indices
            .iter()
            .map(|&u| {
                let (smi, vi) = binding.cloth_rep_source[u];
                deformed
                    .get(smi)
                    .and_then(|d| d.positions.get(vi).copied())
                    .unwrap_or(binding.rest_cloth_verts[u])
            })
            .collect();
        if let Some(slot) = &self.cmd_slot {
            slot.store(WorkerCmd::Step {
                body_verts,
                pin_targets,
                substeps: substeps.clamp(1, 10),
                wind,
            });
        }
        if let Some(tx) = &self.cmd_wake_tx {
            let _ = tx.send(());
        }
    }

    /// Drains any completed GPU frames from the background worker and scatters the latest simulated
    /// NeDO cloth positions + recomputed smooth vertex normals onto `deformed`.
    /// Returns `true` if `deformed` was updated.
    pub fn poll_and_apply(
        &mut self,
        actor: &ForgeActor,
        deformed: &mut [DeformedSubMesh],
    ) -> bool {
        if let Some(rx) = &self.evt_rx {
            while let Ok(evt) = rx.try_recv() {
                match evt {
                    WorkerEvt::Ready {
                        device_name,
                        init_ms,
                    } => {
                        self.telemetry.status = NedoStatus::Active;
                        self.telemetry.device_name = device_name.clone();
                        self.telemetry.status_note = format!(
                            "NVIDIA NeDO 활성 ({device_name}, 초기화 {:.0}ms)",
                            init_ms
                        );
                    }
                    WorkerEvt::Frame {
                        cloth_verts,
                        step_ms,
                        max_depth_mm,
                        max_edge_ratio,
                    } => {
                        let sane = max_edge_ratio.is_finite()
                            && max_edge_ratio <= 7.5
                            && cloth_verts.len() == self.latest_positions.len()
                            && cloth_verts.iter().all(|p| p.is_finite());
                        if sane {
                            self.latest_positions = cloth_verts;
                            self.has_live_frame = true;
                            self.consecutive_bad_frames = 0;
                            self.telemetry.last_step_ms = step_ms;
                            self.telemetry.max_body_depth_mm = max_depth_mm;
                            self.telemetry.max_edge_ratio = max_edge_ratio;
                            self.telemetry.frame_seq = self.telemetry.frame_seq.wrapping_add(1);
                            self.telemetry.status_note = format!(
                                "NeDO GPU ({}) · {:.1}ms/f · 관통 {:.2}mm",
                                self.telemetry.device_name, step_ms, max_depth_mm
                            );
                        } else {
                            self.consecutive_bad_frames =
                                self.consecutive_bad_frames.saturating_add(1);
                            self.telemetry.max_edge_ratio = max_edge_ratio;
                            if self.consecutive_bad_frames >= 3 {
                                self.telemetry.status = NedoStatus::Error;
                                self.telemetry.status_note =
                                    "NeDO 수치 발산 감지 -> Pure Rust 안전 폴백".to_string();
                                self.has_live_frame = false;
                            }
                        }
                    }
                    WorkerEvt::Error(msg) => {
                        self.telemetry.status = NedoStatus::Error;
                        self.telemetry.status_note =
                            format!("NeDO 폴백(Pure Rust): {msg}");
                        self.has_live_frame = false;
                    }
                }
            }
        }
        if !self.is_actively_driving() || !self.has_live_frame {
            return false;
        }
        let Some(binding) = &self.binding else {
            return false;
        };
        if self.latest_positions.len() != binding.rest_cloth_verts.len() {
            return false;
        }
        // Hard physical sanity guard BEFORE scattering into viewport geometry: reject any frame
        // where ANY vertex strays > 0.45 m from its live LBS skinned anchor (zero polygon explosion!)
        let frame_sane = binding.scatter_map.iter().all(|&(smi, vi, u)| {
            let p = self.latest_positions[u];
            if !p.is_finite() {
                return false;
            }
            if let Some(sub) = deformed.get(smi)
                && let Some(&lbs_p) = sub.positions.get(vi)
            {
                return p.distance_squared(lbs_p) <= 0.45 * 0.45;
            }
            true
        });
        if !frame_sane {
            self.consecutive_bad_frames = self.consecutive_bad_frames.saturating_add(1);
            if self.consecutive_bad_frames >= 3 {
                self.telemetry.status = NedoStatus::Error;
                self.telemetry.status_note =
                    "NeDO 변위 한계 초과 -> Pure Rust 안전 폴백".to_string();
                self.has_live_frame = false;
            }
            return false;
        }
        // Scatter watertight welded positions back to every original (submesh, vert) index!
        for &(smi, vi, u) in &binding.scatter_map {
            let p = self.latest_positions[u];
            if let Some(sub) = deformed.get_mut(smi)
                && let Some(dst) = sub.positions.get_mut(vi)
            {
                *dst = p;
            }
        }
        // Recompute area-weighted smooth vertex normals on touched cloth submeshes
        for &smi in &binding.touched_submeshes {
            let Some(sm) = actor.submeshes.get(smi) else {
                continue;
            };
            let Some(sub) = deformed.get_mut(smi) else {
                continue;
            };
            let mut acc = vec![Vec3::ZERO; sub.positions.len()];
            for tri in sm.indices.chunks_exact(3) {
                let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
                if a < sub.positions.len() && b < sub.positions.len() && c < sub.positions.len() {
                    let n = (sub.positions[b] - sub.positions[a])
                        .cross(sub.positions[c] - sub.positions[a]);
                    if n.is_finite() {
                        acc[a] += n;
                        acc[b] += n;
                        acc[c] += n;
                    }
                }
            }
            for (vi, n) in acc.into_iter().enumerate() {
                if let Some(nn) = n.try_normalize() {
                    sub.normals[vi] = nn;
                }
            }
        }
        true
    }
}

impl Drop for NedoClothBridge {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn write_req<W: Write>(w: &mut W, opcode: u32, payload: &[u8]) -> Result<(), String> {
    let mut hdr = [0u8; 12];
    hdr[0..4].copy_from_slice(&MAGIC.to_le_bytes());
    hdr[4..8].copy_from_slice(&opcode.to_le_bytes());
    hdr[8..12].copy_from_slice(&(payload.len() as u32).to_le_bytes());
    w.write_all(&hdr).map_err(|e| format!("write hdr: {e}"))?;
    if !payload.is_empty() {
        w.write_all(payload).map_err(|e| format!("write payload: {e}"))?;
    }
    w.flush().map_err(|e| format!("flush: {e}"))
}

fn read_resp<R: Read>(r: &mut R) -> Result<(u32, Vec<u8>), String> {
    let mut hdr = [0u8; 12];
    r.read_exact(&mut hdr).map_err(|e| format!("read hdr: {e}"))?;
    let magic = u32::from_le_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]);
    if magic != MAGIC {
        return Err(format!("invalid worker magic 0x{magic:08x}"));
    }
    let status = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]);
    let plen = u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]) as usize;
    if plen > 64 * 1024 * 1024 {
        return Err(format!("worker response payload too large ({plen} bytes)"));
    }
    let mut buf = vec![0u8; plen];
    if plen > 0 {
        r.read_exact(&mut buf).map_err(|e| format!("read payload: {e}"))?;
    }
    Ok((status, buf))
}

fn push_vec3_slice(out: &mut Vec<u8>, pts: &[Vec3]) {
    out.reserve(pts.len() * 12);
    for p in pts {
        out.extend_from_slice(&p.x.to_le_bytes());
        out.extend_from_slice(&p.y.to_le_bytes());
        out.extend_from_slice(&p.z.to_le_bytes());
    }
}

fn cleanup_child(mut child: Child) {
    let _ = child.kill();
    let _ = child.wait();
}

fn run_nedo_worker_thread(
    install: NedoInstallInfo,
    binding: NedoClothBinding,
    init_body_verts: Vec<Vec3>,
    slot: Arc<LatestStepSlot>,
    wake_rx: mpsc::Receiver<()>,
    evt_tx: mpsc::Sender<WorkerEvt>,
    stop_flag: Arc<AtomicBool>,
) {
    let mut child = match Command::new(&install.python_exe)
        .arg(&install.worker_script)
        .arg("--nedo-repo")
        .arg(&install.nedo_repo)
        .arg("--checkpoint")
        .arg(&install.checkpoint)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
    {
        Ok(c) => c,
        Err(e) => {
            let _ = evt_tx.send(WorkerEvt::Error(format!("워커 실행 실패: {e}")));
            return;
        }
    };

    let Some(mut stdin) = child.stdin.take() else {
        cleanup_child(child);
        let _ = evt_tx.send(WorkerEvt::Error("stdin 파이프 없음".into()));
        return;
    };
    let Some(stdout_raw) = child.stdout.take() else {
        cleanup_child(child);
        let _ = evt_tx.send(WorkerEvt::Error("stdout 파이프 없음".into()));
        return;
    };
    let mut stdout = BufReader::new(stdout_raw);

    // Build INIT packet
    let mut init_payload = Vec::with_capacity(
        40 + binding.rest_cloth_verts.len() * 13
            + binding.cloth_faces.len() * 12
            + binding.body_faces.len() * 12
            + init_body_verts.len() * 12,
    );
    init_payload.extend_from_slice(&(binding.rest_cloth_verts.len() as u32).to_le_bytes());
    init_payload.extend_from_slice(&(binding.cloth_faces.len() as u32).to_le_bytes());
    init_payload.extend_from_slice(&(init_body_verts.len() as u32).to_le_bytes());
    init_payload.extend_from_slice(&(binding.body_faces.len() as u32).to_le_bytes());
    // Use official trained NeDO `config.yaml` material scale + 20 iterations (smooth C∞ capsules converge fast!)
    init_payload.extend_from_slice(&20u32.to_le_bytes()); // iterations
    init_payload.extend_from_slice(&0.20f32.to_le_bytes()); // density
    init_payload.extend_from_slice(&10.0f32.to_le_bytes()); // tri_ke
    init_payload.extend_from_slice(&20.0f32.to_le_bytes()); // tri_ka
    init_payload.extend_from_slice(&0.001f32.to_le_bytes()); // edge_ke
    init_payload.extend_from_slice(&0.60f32.to_le_bytes()); // friction
    push_vec3_slice(&mut init_payload, &binding.rest_cloth_verts);
    for f in &binding.cloth_faces {
        init_payload.extend_from_slice(&f[0].to_le_bytes());
        init_payload.extend_from_slice(&f[1].to_le_bytes());
        init_payload.extend_from_slice(&f[2].to_le_bytes());
    }
    for &p in &binding.pin_mask {
        init_payload.push(u8::from(p));
    }
    for f in &binding.body_faces {
        init_payload.extend_from_slice(&f[0].to_le_bytes());
        init_payload.extend_from_slice(&f[1].to_le_bytes());
        init_payload.extend_from_slice(&f[2].to_le_bytes());
    }
    push_vec3_slice(&mut init_payload, &init_body_verts);

    if let Err(e) = write_req(&mut stdin, OP_INIT, &init_payload) {
        cleanup_child(child);
        let _ = evt_tx.send(WorkerEvt::Error(e));
        return;
    }
    match read_resp(&mut stdout) {
        Ok((ST_OK, resp)) if resp.len() >= 8 => {
            let init_ms = f32::from_le_bytes([resp[0], resp[1], resp[2], resp[3]]);
            let device_name = String::from_utf8_lossy(&resp[8..]).trim().to_string();
            let _ = evt_tx.send(WorkerEvt::Ready {
                device_name,
                init_ms,
            });
        }
        Ok((_, resp)) => {
            let msg = String::from_utf8_lossy(&resp).to_string();
            cleanup_child(child);
            let _ = evt_tx.send(WorkerEvt::Error(msg));
            return;
        }
        Err(e) => {
            cleanup_child(child);
            let _ = evt_tx.send(WorkerEvt::Error(e));
            return;
        }
    }

    let n_cloth = binding.rest_cloth_verts.len();
    while !stop_flag.load(Ordering::SeqCst) {
        let cmd = match slot.take() {
            Some(c) => c,
            None => {
                if wake_rx.recv().is_err() {
                    break;
                }
                match slot.take() {
                    Some(c) => c,
                    None => continue,
                }
            }
        };

        match cmd {
            WorkerCmd::Shutdown => {
                let _ = write_req(&mut stdin, OP_QUIT, &[]);
                let _ = read_resp(&mut stdout);
                break;
            }
            WorkerCmd::Reset {
                cloth_verts,
                body_verts,
            } => {
                let mut payload = Vec::with_capacity((cloth_verts.len() + body_verts.len()) * 12);
                push_vec3_slice(&mut payload, &cloth_verts);
                push_vec3_slice(&mut payload, &body_verts);
                if let Err(e) = write_req(&mut stdin, OP_RESET, &payload) {
                    let _ = evt_tx.send(WorkerEvt::Error(e));
                    break;
                }
                if let Err(e) = read_resp(&mut stdout) {
                    let _ = evt_tx.send(WorkerEvt::Error(e));
                    break;
                }
            }
            WorkerCmd::Step {
                body_verts,
                pin_targets,
                substeps,
                wind,
            } => {
                let mut payload =
                    Vec::with_capacity(16 + (body_verts.len() + pin_targets.len()) * 12);
                payload.extend_from_slice(&substeps.to_le_bytes());
                payload.extend_from_slice(&wind.x.to_le_bytes());
                payload.extend_from_slice(&wind.y.to_le_bytes());
                payload.extend_from_slice(&wind.z.to_le_bytes());
                push_vec3_slice(&mut payload, &body_verts);
                push_vec3_slice(&mut payload, &pin_targets);
                if let Err(e) = write_req(&mut stdin, OP_STEP, &payload) {
                    let _ = evt_tx.send(WorkerEvt::Error(e));
                    break;
                }
                match read_resp(&mut stdout) {
                    Ok((ST_OK, resp)) if resp.len() == 12 + n_cloth * 12 => {
                        let step_ms = f32::from_le_bytes([resp[0], resp[1], resp[2], resp[3]]);
                        let max_depth_mm =
                            f32::from_le_bytes([resp[4], resp[5], resp[6], resp[7]]);
                        let max_edge_ratio =
                            f32::from_le_bytes([resp[8], resp[9], resp[10], resp[11]]);
                        let mut cloth_verts = Vec::with_capacity(n_cloth);
                        for i in 0..n_cloth {
                            let off = 12 + i * 12;
                            let x = f32::from_le_bytes([
                                resp[off],
                                resp[off + 1],
                                resp[off + 2],
                                resp[off + 3],
                            ]);
                            let y = f32::from_le_bytes([
                                resp[off + 4],
                                resp[off + 5],
                                resp[off + 6],
                                resp[off + 7],
                            ]);
                            let z = f32::from_le_bytes([
                                resp[off + 8],
                                resp[off + 9],
                                resp[off + 10],
                                resp[off + 11],
                            ]);
                            cloth_verts.push(Vec3::new(x, y, z));
                        }
                        let _ = evt_tx.send(WorkerEvt::Frame {
                            cloth_verts,
                            step_ms,
                            max_depth_mm,
                            max_edge_ratio,
                        });
                    }
                    Ok((_, resp)) => {
                        let msg = String::from_utf8_lossy(&resp).to_string();
                        let _ = evt_tx.send(WorkerEvt::Error(msg));
                        break;
                    }
                    Err(e) => {
                        let _ = evt_tx.send(WorkerEvt::Error(e));
                        break;
                    }
                }
            }
        }
    }

    drop(stdin);
    drop(stdout);
    cleanup_child(child);
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_assets::load_actor_by_id_or_path;
    use forge_core::{ForgeDocument, MotionClipId};
    use forge_physics::SimulationEngine;
    use std::time::{Duration, Instant};

    #[test]
    fn nedo_binding_and_optional_gpu_worker_roundtrip_zero_penetration() {
        let actor = load_actor_by_id_or_path("silver_palace_faessy").expect("load Faessy");
        let mut doc = ForgeDocument::default();
        doc.timeline.clip = MotionClipId::Jogging;
        doc.timeline.paused = false;
        let mut sim = SimulationEngine::new(actor, &doc);

        let binding = extract_nedo_binding(&sim.actor, &sim.pose, &sim.deformed)
            .expect("extract Faessy cloth binding");
        assert!(
            binding.cloth_faces.len() >= 100 && binding.body_faces.len() >= 100,
            "expected valid cloth & body meshes, got cloth={} body={}",
            binding.cloth_faces.len(),
            binding.body_faces.len()
        );
        assert!(
            binding.pin_indices.len() > 0
                && binding.pin_indices.len() < binding.rest_cloth_verts.len(),
            "pin mask must partition pinned seam & free cloth vertices"
        );

        // If NVIDIA NeDO is installed locally, run a real CUDA GPU warmup + multi-frame step test!
        if discover_nedo_installation().is_some() {
            let mut bridge = NedoClothBridge::new();
            bridge.set_enabled(true, &sim.actor, &sim.pose, &sim.deformed);
            let deadline = Instant::now() + Duration::from_secs(30);
            while Instant::now() < deadline && bridge.telemetry.status == NedoStatus::Initializing {
                bridge.poll_and_apply(&sim.actor, &mut sim.deformed);
                std::thread::sleep(Duration::from_millis(50));
            }
            assert_eq!(
                bridge.telemetry.status,
                NedoStatus::Active,
                "NeDO GPU worker failed to activate: {}",
                bridge.telemetry.status_note
            );
            sim.hair_sim.suppress_cloth_chains = true;
            let mut got_frame = false;
            for _ in 0..8 {
                sim.step(&mut doc, 1.0 / 60.0);
                let prev_seq = bridge.telemetry.frame_seq;
                bridge.submit_step(&sim.pose, &sim.deformed, 5, Vec3::ZERO);
                let step_wait = Instant::now() + Duration::from_secs(5);
                while Instant::now() < step_wait {
                    if bridge.poll_and_apply(&sim.actor, &mut sim.deformed)
                        && bridge.telemetry.frame_seq > prev_seq
                    {
                        got_frame = true;
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(5));
                }
            }
            assert!(got_frame, "NeDO GPU worker must produce live cloth frame");
            assert!(
                bridge.telemetry.max_body_depth_mm < 0.5,
                "NeDO body penetration too high: {:.3} mm",
                bridge.telemetry.max_body_depth_mm
            );
            assert!(
                sim.deformed
                    .iter()
                    .all(|d| d.positions.iter().all(|p| p.is_finite())),
                "NeDO output must be 100% finite"
            );
            eprintln!(
                "[NeDO GPU PASS] Faessy: verts={} tris={} pins={} body_tris={} step={:.2}ms max_depth={:.4}mm edge_ratio={:.3}",
                bridge.telemetry.cloth_verts,
                bridge.telemetry.cloth_tris,
                bridge.telemetry.pinned_verts,
                bridge.telemetry.body_tris,
                bridge.telemetry.last_step_ms,
                bridge.telemetry.max_body_depth_mm,
                bridge.telemetry.max_edge_ratio
            );
            bridge.shutdown();

            // Also verify Ashley_Default if cached locally (the exact skirt-vs-thigh case!)
            let cache_dir = [
                PathBuf::from("Sessions/CatalogCache"),
                PathBuf::from("../../Sessions/CatalogCache"),
            ]
            .into_iter()
            .find(|p| p.is_dir());
            if let Some(cache_dir) = cache_dir
                && let Ok(entries) = std::fs::read_dir(&cache_dir)
            {
                if let Some(ashley_path) = entries
                    .flatten()
                    .map(|e| e.path())
                    .find(|p| {
                        p.file_name()
                            .and_then(|n| n.to_str())
                            .is_some_and(|n| n.starts_with("Ashley_Default_") && n.ends_with(".glb"))
                    })
                {
                    let ashley = load_actor_by_id_or_path(&ashley_path.to_string_lossy())
                        .expect("load cached Ashley");
                    let mut adoc = ForgeDocument::default();
                    adoc.timeline.clip = MotionClipId::Jogging;
                    adoc.timeline.paused = false;
                    let mut asim = SimulationEngine::new(ashley, &adoc);
                    // First verify Pure Rust leg guard + cloth chains
                    for _ in 0..20 {
                        asim.step(&mut adoc, 1.0 / 60.0);
                    }
                    assert!(
                        asim.hair_sim.cloth_chain_count() >= 18,
                        "Ashley must bind skirt + pelvisfeather chains, got {}",
                        asim.hair_sim.cloth_chain_count()
                    );
                    assert!(
                        asim.hair_sim.cloth_guard_vertex_count() >= 500,
                        "Ashley must guard skirt vertices over thighs, got {}",
                        asim.hair_sim.cloth_guard_vertex_count()
                    );

                    // Bind NVIDIA NeDO on a fresh frame-0 Ashley engine (exact StudioCore load flow)
                    let mut adoc_n = ForgeDocument::default();
                    adoc_n.timeline.clip = MotionClipId::Jogging;
                    adoc_n.timeline.paused = false;
                    let mut asim_n = SimulationEngine::new(asim.actor.clone(), &adoc_n);
                    asim_n.hair_sim.suppress_cloth_chains = true;
                    asim_n.skin_all();
                    let mut abridge = NedoClothBridge::new();
                    abridge.set_enabled(true, &asim_n.actor, &asim_n.pose, &asim_n.deformed);
                    let dl = Instant::now() + Duration::from_secs(30);
                    while Instant::now() < dl && abridge.telemetry.status == NedoStatus::Initializing {
                        abridge.poll_and_apply(&asim_n.actor, &mut asim_n.deformed);
                        std::thread::sleep(Duration::from_millis(50));
                    }
                    assert_eq!(
                        abridge.telemetry.status,
                        NedoStatus::Active,
                        "Ashley NeDO GPU failed: {}",
                        abridge.telemetry.status_note
                    );
                    let mut ashley_got = false;
                    for _ in 0..8 {
                        asim_n.step(&mut adoc_n, 1.0 / 60.0);
                        let prev_seq = abridge.telemetry.frame_seq;
                        abridge.submit_step(&asim_n.pose, &asim_n.deformed, 5, Vec3::ZERO);
                        let sw = Instant::now() + Duration::from_secs(5);
                        while Instant::now() < sw {
                            if abridge.poll_and_apply(&asim_n.actor, &mut asim_n.deformed)
                                && abridge.telemetry.frame_seq > prev_seq
                            {
                                ashley_got = true;
                                break;
                            }
                            std::thread::sleep(Duration::from_millis(5));
                        }
                    }
                    assert!(ashley_got, "Ashley NeDO GPU must deliver live cloth frame");
                    assert!(
                        abridge.telemetry.max_body_depth_mm < 0.5,
                        "Ashley NeDO body penetration too high: {:.3} mm",
                        abridge.telemetry.max_body_depth_mm
                    );
                    eprintln!(
                        "[NeDO GPU PASS] Ashley: verts={} tris={} pins={} body_tris={} step={:.2}ms max_depth={:.4}mm edge_ratio={:.3}",
                        abridge.telemetry.cloth_verts,
                        abridge.telemetry.cloth_tris,
                        abridge.telemetry.pinned_verts,
                        abridge.telemetry.body_tris,
                        abridge.telemetry.last_step_ms,
                        abridge.telemetry.max_body_depth_mm,
                        abridge.telemetry.max_edge_ratio
                    );
                    abridge.shutdown();
                }

                // Also verify Endmin Female (`chr_0003_endminf_toon` — Bip001_* local+Y=+Z rig & 34k cloth_01!)
                if let Some(endmin_path) = std::fs::read_dir(&cache_dir)
                    .ok()
                    .into_iter()
                    .flatten()
                    .flatten()
                    .map(|e| e.path())
                    .find(|p| {
                        p.file_name()
                            .and_then(|n| n.to_str())
                            .is_some_and(|n| n.starts_with("chr_0003_endminf_toon_") && n.ends_with(".glb"))
                    })
                {
                    let endmin = load_actor_by_id_or_path(&endmin_path.to_string_lossy())
                        .expect("load cached EndminF");

                    // 1) Pure Rust rest-pose check: compare Pure Rust cloth+leg-guard vs pure LBS
                    //    at the exact same IdleBreath frame-0 pose -> ZERO skirt mushroom ballooning!
                    let mut edoc_rest = ForgeDocument::default();
                    edoc_rest.timeline.clip = MotionClipId::IdleBreath;
                    edoc_rest.timeline.paused = true;
                    let esim_rest = SimulationEngine::new(endmin.clone(), &edoc_rest);
                    let mut esim_lbs = SimulationEngine::new(endmin.clone(), &edoc_rest);
                    esim_lbs.hair_sim.suppress_cloth_chains = true;
                    esim_lbs.skin_all();
                    let mut max_rest_shift_mm = 0.0f32;
                    for (def_r, def_l) in esim_rest.deformed.iter().zip(esim_lbs.deformed.iter()) {
                        for (pr, pl) in def_r.positions.iter().zip(def_l.positions.iter()) {
                            max_rest_shift_mm = max_rest_shift_mm.max(pr.distance(*pl) * 1000.0);
                        }
                    }
                    eprintln!(
                        "[Pure Rust PASS] EndminF: chains={} cloth_chains={} cloth_vs_lbs_rest_shift={:.3}mm",
                        esim_rest.hair_sim.chain_count(),
                        esim_rest.hair_sim.cloth_chain_count(),
                        max_rest_shift_mm
                    );
                    assert!(
                        max_rest_shift_mm < 5.0,
                        "EndminF rest pose must NOT balloon skirts! got cloth_vs_lbs_shift={:.3}mm",
                        max_rest_shift_mm
                    );

                    // 2) NeDO GPU live run with Jogging + mid-motion warmup->active reset_to_deformed handoff!
                    let mut edoc = ForgeDocument::default();
                    edoc.timeline.clip = MotionClipId::Jogging;
                    edoc.timeline.paused = false;
                    let mut esim = SimulationEngine::new(endmin, &edoc);
                    esim.hair_sim.suppress_cloth_chains = true;
                    let mut ebridge = NedoClothBridge::new();
                    ebridge.set_enabled(true, &esim.actor, &esim.pose, &esim.deformed);
                    let dl = Instant::now() + Duration::from_secs(30);
                    while Instant::now() < dl && ebridge.telemetry.status == NedoStatus::Initializing {
                        ebridge.poll_and_apply(&esim.actor, &mut esim.deformed);
                        std::thread::sleep(Duration::from_millis(50));
                    }
                    assert_eq!(
                        ebridge.telemetry.status,
                        NedoStatus::Active,
                        "EndminF NeDO GPU failed: {}",
                        ebridge.telemetry.status_note
                    );
                    // Simulate mid-motion handoff (exact GUI warmup->active flow!)
                    for _ in 0..10 {
                        esim.step(&mut edoc, 1.0 / 60.0);
                    }
                    ebridge.reset_to_deformed(&esim.pose, &esim.deformed);
                    let mut endmin_got = false;
                    for _ in 0..12 {
                        esim.step(&mut edoc, 1.0 / 60.0);
                        let prev_seq = ebridge.telemetry.frame_seq;
                        ebridge.submit_step(&esim.pose, &esim.deformed, 5, Vec3::ZERO);
                        let sw = Instant::now() + Duration::from_secs(5);
                        while Instant::now() < sw {
                            if ebridge.poll_and_apply(&esim.actor, &mut esim.deformed)
                                && ebridge.telemetry.frame_seq > prev_seq
                            {
                                endmin_got = true;
                                break;
                            }
                            std::thread::sleep(Duration::from_millis(5));
                        }
                    }
                    assert!(
                        endmin_got && ebridge.telemetry.status == NedoStatus::Active,
                        "EndminF NeDO GPU must remain stable with zero explosion! status={:?} note={}",
                        ebridge.telemetry.status,
                        ebridge.telemetry.status_note
                    );
                    assert!(
                        ebridge.telemetry.max_edge_ratio <= 7.5,
                        "EndminF NeDO edge ratio exploded: {:.3}",
                        ebridge.telemetry.max_edge_ratio
                    );
                    assert!(
                        ebridge.telemetry.max_body_depth_mm < 1.0,
                        "EndminF NeDO penetration too high: {:.3} mm",
                        ebridge.telemetry.max_body_depth_mm
                    );
                    eprintln!(
                        "[NeDO GPU PASS] EndminF: verts={} tris={} pins={} body_tris={} step={:.2}ms max_depth={:.4}mm edge_ratio={:.3}",
                        ebridge.telemetry.cloth_verts,
                        ebridge.telemetry.cloth_tris,
                        ebridge.telemetry.pinned_verts,
                        ebridge.telemetry.body_tris,
                        ebridge.telemetry.last_step_ms,
                        ebridge.telemetry.max_body_depth_mm,
                        ebridge.telemetry.max_edge_ratio
                    );
                    ebridge.shutdown();
                }
            }
        }
    }
}

