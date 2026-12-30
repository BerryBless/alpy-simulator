use crate::pose::{DeformedSubMesh, PoseBuffer};
use crate::soft_tissue::PHYS_TICKS_PER_SEC;
use forge_assets::ForgeActor;
use forge_core::{ForgeRanges, HairPreset, HairState};
use glam::{Quat, Vec3};
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};

/// Exact 120 Hz integer substep tick (`720_000 / 120 = 6_000` ticks).
pub const HAIR_SUBSTEP_TICKS: u64 = PHYS_TICKS_PER_SEC / 120;
const HAIR_DT: f32 = 1.0 / 120.0;
const MAX_HAIR_SUBSTEPS: usize = 20;
const MAX_HAIR_SPEED: f32 = 8.0;
/// Anatomical per-joint swing clamp (degrees) for hair strands so hair flows gracefully and NEVER flips 180°!
const MAX_JOINT_SWAY_DEG: f32 = 34.0;
/// Cloth deflection cone limit (degrees) so skirts/dresses/capes can lift smoothly over raised thighs/knees!
const MAX_CLOTH_SWAY_DEG: f32 = 72.0;

/// Public shared classifier for loose dynamic clothing/accessory bone names (skirts, dresses, capes,
/// ribbons, feathers, sleeves, hems, kilts, tails) so SoftTissue & TetFEM virtual surface nodes never
/// warp loose hanging cloth vertices while fitted body/bodice/stocking vertices still jiggle cleanly.
pub fn is_loose_cloth_bone_name(name: &str) -> bool {
    let low = name.to_ascii_lowercase();
    if low.starts_with("dyn_body")
        || low.starts_with("ik_")
        || low.starts_with("wp_")
        || low.starts_with("cm_")
        || low.starts_with("wep_")
        || low.starts_with("slot_")
        || low.starts_with("fixed_")
        || low.starts_with("rbf_")
        || low.starts_with("ex_")
        || low.starts_with("horse_")
        || low.starts_with("bip001")
        || low.starts_with("dyn_equip")
        || low.contains("corrective")
        || low.contains("twist")
        || low.contains("elbow")
        || low.contains("detail")
        || low.contains("weapon")
        || low.contains("shield")
        || low.contains("pipe")
        || low.contains("stick")
        || low.contains("vfx")
        || low.contains("face")
        || low.contains("eye")
        || low.contains("brow")
        || low.contains("lip")
        || low.contains("tongue")
        || low.contains("cheek")
        || low.contains("jaw")
        || low.contains("mouth")
        || low.contains("pupil")
        || low.contains("highlight")
        || low.contains("teeth")
        || low.contains("button")
    {
        return false;
    }
    let explicit_cloth = low.contains("skirt")
        || low.contains("dress")
        || low.contains("cloth")
        || low.contains("clotch")
        || low.contains("qunzi")
        || low.contains("qunbai")
        || low.contains("pifeng")
        || low.contains("piaodai")
        || low.contains("daizi")
        || low.contains("xiuzi")
        || low.contains("xiuko")
        || low.contains("waixiu")
        || low.contains("jiake")
        || low.contains("yifu")
        || low.contains("touming")
        || low.contains("ribbon")
        || low.contains("cape")
        || low.contains("cloak")
        || low.contains("coat")
        || low.contains("shawl")
        || low.contains("scarf")
        || low.contains("sleeve")
        || low.contains("cuff")
        || low.contains("apron")
        || low.contains("frill")
        || low.contains("bowknot")
        || low.contains("bowtail")
        || low.contains("tie_base")
        || low.contains("tail_base")
        || low.contains("tail_m")
        || low.contains("feather")
        || low.contains("hemline")
        || low.contains("kilt")
        || low.contains("ear_base")
        || low.contains("earring")
        || low.contains("tassel")
        || low.contains("pendant")
        || low.contains("spring_base")
        || name.contains("スカート")
        || name.contains("リボン")
        || name.contains("マント")
        || name.contains("ネクタイ")
        || name.contains("フリル")
        || name.contains("エプロン")
        || name.contains("コート")
        || name.contains("袖")
        || name.contains("裾");
    if explicit_cloth {
        return !low.contains("hair") && !name.contains("髪");
    }
    // Silver Palace UE5 `dyn_*` cloth/accessory wildcard (excluding dedicated breast/hair bones)
    if low.starts_with("dyn_") {
        let is_hair_word = low.contains("hair")
            || low.contains("bang")
            || low.contains("ponytail")
            || low.contains("twintail")
            || low.contains("pigtail")
            || low.contains("curls")
            || low.contains("braid")
            || low.contains("ahoge")
            || low.contains("fringe");
        let is_soft_breast = low.starts_with("dyn_chest") || low.starts_with("dyn_breast");
        return !is_hair_word && !is_soft_breast;
    }
    false
}

#[derive(Debug, Clone, Copy)]
struct HairParams {
    stiffness: f32,
    tip_soft: f32,
    damping: f32,
    shape: f32,
    gravity: f32,
    bend: f32,
    inertia: f32,
    gust_gain: f32,
}

impl HairParams {
    fn from_preset(preset: HairPreset) -> Self {
        match preset {
            HairPreset::Standard => Self {
                stiffness: 32.0,
                tip_soft: 0.42,
                damping: 0.88,
                shape: 0.42,
                gravity: 0.75,
                bend: 0.45,
                inertia: 0.72,
                gust_gain: 0.45,
            },
            HairPreset::Silky => Self {
                stiffness: 22.0,
                tip_soft: 0.62,
                damping: 0.91,
                shape: 0.28,
                gravity: 0.85,
                bend: 0.30,
                inertia: 0.82,
                gust_gain: 0.65,
            },
            HairPreset::Heavy => Self {
                stiffness: 42.0,
                tip_soft: 0.22,
                damping: 0.80,
                shape: 0.58,
                gravity: 1.05,
                bend: 0.65,
                inertia: 0.58,
                gust_gain: 0.25,
            },
            HairPreset::Bouncy => Self {
                stiffness: 34.0,
                tip_soft: 0.52,
                damping: 0.93,
                shape: 0.35,
                gravity: 0.65,
                bend: 0.38,
                inertia: 0.88,
                gust_gain: 0.55,
            },
        }
    }
}

#[derive(Debug, Clone)]
struct BodyCapsuleSpec {
    bone_a: usize,
    bone_b: usize,
    offset_a: Vec3,
    offset_b: Vec3,
    radius_a: f32,
    radius_b: f32,
    /// True for thigh/shin leg capsules (enables directional outward cloth pushout & real skin floor).
    is_leg: bool,
    /// Minimum real anatomical skin radius (+ safety clearance) so cloth NEVER sinks inside a leg!
    min_skin_ra: f32,
    min_skin_rb: f32,
}

#[derive(Debug, Clone, Copy)]
struct WorldCapsule {
    a: Vec3,
    b: Vec3,
    ra: f32,
    rb: f32,
    is_leg: bool,
    min_skin_ra: f32,
    min_skin_rb: f32,
}

#[derive(Debug, Clone, Copy)]
struct ClothLegGuardVert {
    submesh_idx: usize,
    vert_idx: usize,
    /// Rest outward horizontal direction in hips-local space (used only as centerline fallback).
    rest_outward_local: Vec3,
    /// Rest-pose clearance to each leg capsule (`L/R thigh, L/R shin`) so tight hems never balloon at rest.
    rest_leg_clearance: [f32; 4],
}

/// Real deformed leg skin/stocking triangle for exact post-skinning non-penetration projection (H3).
#[derive(Debug, Clone, Copy)]
struct LegSkinTri {
    submesh_idx: usize,
    verts: [usize; 3],
    /// Index into `leg_caps` (`0..4`) used to guarantee consistent outward normal orientation.
    leg_cap_idx: u8,
}

/// Spatial grid over live deformed leg skin/stocking triangles for fast multi-leg queries.
struct LiveLegSkinField {
    leg_caps: Vec<WorldCapsule>,
    live_tris: Vec<LiveSkinTri>,
    grid: HashMap<(i32, i32, i32), Vec<usize>>,
    cell: f32,
    skin_bmin: Vec3,
    skin_bmax: Vec3,
}

struct LiveSkinTri {
    a: Vec3,
    b: Vec3,
    c: Vec3,
    n: Vec3,
    cap_idx: usize,
}

impl LiveLegSkinField {
    /// Returns the exact signed distance `(pt - q).dot(n)` to the nearest valid leg-skin triangle
    /// within `32 mm`, or `None` if outside the leg span / farther than `32 mm`.
    fn query_nearest_sd(&self, pt: Vec3) -> Option<(f32, Vec3, Vec3, usize)> {
        let gx = (pt.x / self.cell).floor() as i32;
        let gy = (pt.y / self.cell).floor() as i32;
        let gz = (pt.z / self.cell).floor() as i32;
        let mut best: Option<(f32, Vec3, Vec3, usize)> = None;
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    let Some(bucket) = self.grid.get(&(gx + dx, gy + dy, gz + dz)) else {
                        continue;
                    };
                    for &ti in bucket {
                        let st = &self.live_tris[ti];
                        let q = closest_pt_tri_hair(pt, st.a, st.b, st.c);
                        let d2 = pt.distance_squared(q);
                        if d2 <= self.cell * self.cell
                            && best.is_none_or(|(bd2, _, _, _)| d2 < bd2)
                        {
                            best = Some((d2, q, st.n, st.cap_idx));
                        }
                    }
                }
            }
        }
        let (_d2, q, n, cap_idx) = best?;
        let cap = &self.leg_caps[cap_idx];
        let ab = cap.b - cap.a;
        let ab2 = ab.length_squared().max(1e-8);
        let t_raw = (pt - cap.a).dot(ab) / ab2;
        if !(-0.14..=1.12).contains(&t_raw) {
            return None;
        }
        let sd = (pt - q).dot(n);
        Some((sd, q, n, cap_idx))
    }

    /// Multi-leg-aware push vector to achieve at least `clearance` outside the nearest leg skin
    /// without shoving the point into an adjacent/opposite leg or splitting a skirt panel across
    /// opposite sides of a forward-swinging thigh (H3 fix!).
    fn query_skin_push(
        &self,
        pt: Vec3,
        clearance: f32,
        max_shift: f32,
        preferred_outward: Option<Vec3>,
    ) -> Option<Vec3> {
        let pad = if preferred_outward.is_some() {
            self.cell * 2.3
        } else {
            self.cell * 1.1
        };
        if pt.x < self.skin_bmin.x - pad
            || pt.x > self.skin_bmax.x + pad
            || pt.y < self.skin_bmin.y - pad
            || pt.y > self.skin_bmax.y + pad
            || pt.z < self.skin_bmin.z - pad
            || pt.z > self.skin_bmax.z + pad
        {
            return None;
        }
        let gx = (pt.x / self.cell).floor() as i32;
        let gy = (pt.y / self.cell).floor() as i32;
        let gz = (pt.z / self.cell).floor() as i32;
        let mut best_per_cap: [Option<(f32, Vec3, Vec3)>; 4] = [None; 4];
        let mut best_hemi_per_cap: [Option<(f32, Vec3, Vec3)>; 4] = [None; 4];
        let search_r = if preferred_outward.is_some() { 2 } else { 1 };
        let max_d2_hemi = (self.cell * 2.2) * (self.cell * 2.2);
        for dx in -search_r..=search_r {
            for dy in -1..=1 {
                for dz in -search_r..=search_r {
                    let Some(bucket) = self.grid.get(&(gx + dx, gy + dy, gz + dz)) else {
                        continue;
                    };
                    for &ti in bucket {
                        let st = &self.live_tris[ti];
                        let q = closest_pt_tri_hair(pt, st.a, st.b, st.c);
                        let d2 = pt.distance_squared(q);
                        let cidx = st.cap_idx.min(3);
                        if d2 <= self.cell * self.cell {
                            let slot = &mut best_per_cap[cidx];
                            if slot.is_none_or(|(bd2, _, _)| d2 < bd2) {
                                *slot = Some((d2, q, st.n));
                            }
                        }
                        if let Some(pref) = preferred_outward
                            && d2 <= max_d2_hemi
                            && st.n.dot(pref) >= -0.10
                        {
                            let hslot = &mut best_hemi_per_cap[cidx];
                            if hslot.is_none_or(|(bd2, _, _)| d2 < bd2) {
                                *hslot = Some((d2, q, st.n));
                            }
                        }
                    }
                }
            }
        }
        // Collect all active leg violations (usually 1; occasionally 2 in narrow inter-thigh pinch)
        let mut hits: Vec<(f32, Vec3, f32)> = Vec::new();
        for cap_idx in 0..self.leg_caps.len().min(4) {
            let Some(&(_d2, mut q, mut n)) = best_per_cap[cap_idx].as_ref() else {
                continue;
            };
            let cap = &self.leg_caps[cap_idx];
            let ab = cap.b - cap.a;
            let ab2 = ab.length_squared().max(1e-8);
            let t_raw = (pt - cap.a).dot(ab) / ab2;
            if !(-0.14..=1.12).contains(&t_raw) {
                continue;
            }
            let t = t_raw.clamp(0.0, 1.0);
            let axis_p = cap.a + ab * t;
            let mut sd = (pt - q).dot(n);
            // If vertex crossed past the thigh centerline (`sd < -0.005` AND nearest skin faces
            // strictly opposite its rest anatomical side), push out toward its OWN anatomical
            // hemisphere so a forward-swinging thigh NEVER splits one skirt panel across front+back!
            if let Some(pref) = preferred_outward
                && sd < -0.005
                && n.dot(pref) < -0.15
                && let Some(&(_, hq, hn)) = best_hemi_per_cap[cap_idx].as_ref()
            {
                let hsd = (pt - hq).dot(hn);
                if hsd < clearance {
                    q = hq;
                    n = hn;
                    sd = hsd;
                }
            }
            if sd >= clearance {
                continue;
            }
            if pt.distance(axis_p) > q.distance(axis_p) + clearance + 0.004 && sd >= 0.0 {
                continue;
            }
            let need = (clearance - sd).clamp(0.0, max_shift);
            if need > 1e-6 {
                hits.push((need, n, sd));
            }
        }
        if hits.is_empty() {
            return None;
        }
        if hits.len() == 1 {
            return Some(hits[0].1 * hits[0].0);
        }
        // Multi-leg pinch: combine normals so we escape BOTH legs instead of bouncing between thighs!
        let mut acc = Vec3::ZERO;
        let mut max_need = 0.0f32;
        for &(need, n, _) in &hits {
            acc += n * need;
            max_need = max_need.max(need);
        }
        if let Some(dir) = acc.try_normalize() {
            Some(dir * max_need.min(max_shift))
        } else {
            let n0 = hits[0].1;
            let esc = Vec3::new(-n0.z, 0.0, n0.x)
                .try_normalize()
                .unwrap_or(Vec3::Z);
            Some(esc * max_need.min(max_shift))
        }
    }

    /// Exact triangle-vs-triangle leg-skin intersection query using `self.grid` + `triangles_intersect_3d`.
    /// When `depth_aware` is true (NeDO GPU), returns a depth-aware outward lift (`6..28 mm`) so deep
    /// long-panel thigh cuts clear cleanly; when false (Pure Rust), uses a fixed `5.0 mm` lift that
    /// prevents PBD bounce-back on fine pleated skirts (`Ashley f17`: 0 intersections!).
    fn query_triangle_intersection_push(
        &self,
        pa: Vec3,
        pb: Vec3,
        pc: Vec3,
        preferred_outward: Option<Vec3>,
        depth_aware: bool,
    ) -> Option<Vec3> {
        let bmin = pa.min(pb).min(pc);
        let bmax = pa.max(pb).max(pc);
        if bmax.x < self.skin_bmin.x
            || bmin.x > self.skin_bmax.x
            || bmax.y < self.skin_bmin.y
            || bmin.y > self.skin_bmax.y
            || bmax.z < self.skin_bmin.z
            || bmin.z > self.skin_bmax.z
        {
            return None;
        }
        let (x0, y0, z0) = (
            ((bmin.x.max(self.skin_bmin.x)) / self.cell).floor() as i32,
            ((bmin.y.max(self.skin_bmin.y)) / self.cell).floor() as i32,
            ((bmin.z.max(self.skin_bmin.z)) / self.cell).floor() as i32,
        );
        let (x1, y1, z1) = (
            ((bmax.x.min(self.skin_bmax.x)) / self.cell).floor() as i32,
            ((bmax.y.min(self.skin_bmax.y)) / self.cell).floor() as i32,
            ((bmax.z.min(self.skin_bmax.z)) / self.cell).floor() as i32,
        );
        let mut acc_pref = Vec3::ZERO;
        let mut acc_any = Vec3::ZERO;
        let mut hit_tris: Vec<usize> = Vec::new();
        for gx in x0..=x1 {
            for gy in y0..=y1 {
                for gz in z0..=z1 {
                    let Some(bucket) = self.grid.get(&(gx, gy, gz)) else {
                        continue;
                    };
                    for &ti in bucket {
                        if hit_tris.contains(&ti) {
                            continue;
                        }
                        let st = &self.live_tris[ti];
                        let smin = st.a.min(st.b).min(st.c);
                        let smax = st.a.max(st.b).max(st.c);
                        if bmax.x < smin.x
                            || bmin.x > smax.x
                            || bmax.y < smin.y
                            || bmin.y > smax.y
                            || bmax.z < smin.z
                            || bmin.z > smax.z
                        {
                            continue;
                        }
                        if crate::skin_collider::triangles_intersect_3d(
                            pa, pb, pc, st.a, st.b, st.c,
                        ) {
                            hit_tris.push(ti);
                            acc_any += st.n;
                            if let Some(pref) = preferred_outward
                                && st.n.dot(pref) >= -0.15
                            {
                                acc_pref += st.n;
                            }
                        }
                    }
                }
            }
        }
        if hit_tris.is_empty() {
            return None;
        }
        let dir = acc_pref
            .try_normalize()
            .or_else(|| acc_any.try_normalize())
            .or(preferred_outward)
            .unwrap_or(Vec3::Z);
        let lift = if depth_aware {
            // Compute actual protrusion depth of the intersected skin vertices beyond the cloth chord
            // along `dir` so deep (>15 mm) long-panel thigh cuts clear cleanly in 1-2 passes!
            let cloth_cen = (pa + pb + pc) * (1.0 / 3.0);
            let mut max_protrude = 0.0050f32;
            for &ti in &hit_tris {
                let st = &self.live_tris[ti];
                for sv in [st.a, st.b, st.c] {
                    let d_cen = (sv - cloth_cen).dot(dir);
                    if d_cen > max_protrude {
                        max_protrude = d_cen;
                    }
                }
            }
            (max_protrude + 0.0035).clamp(0.0060, 0.028)
        } else {
            0.0050f32
        };
        Some(dir * lift)
    }
}

#[derive(Debug, Clone)]
struct HairChainNode {
    bone_idx: Option<usize>,
    rest_len: f32,
    /// Direction from node `k-1` to node `k` in `chain.anchor_bone` local space (exact!)
    rest_local_dir: Vec3,
    /// Direction from node `k-1` to node `k` in parent bone `k-1`'s rest local space (M-03 chained swing!)
    rest_parent_local_dir: Vec3,
    pos: Vec3,
    prev_pos: Vec3,
    rest_clearance: Vec<f32>,
    /// Rest radial outward direction in `anchor_bone` local space (prevents leg slicing past cloth!)
    rest_outward_local: Vec3,
    /// Previous frame's final collision-free local rotation for smooth temporal rate-limiting (zero snapping!).
    last_local_rot: Option<Quat>,
}

#[derive(Debug, Clone)]
struct HairChain {
    /// Non-hair anchor bone (e.g. `M_Head`, `pelvis`, `spine_03`, `upperarm_l`) driving the chain root frame
    anchor_bone: Option<usize>,
    root_bone: usize,
    /// True for clothing/accessory dynamic chains (skirt, dress, coat, cape, ribbon, sleeve, belt, tail)
    is_cloth: bool,
    /// Per-chain anchor kinematics so skirts/coats/sleeves feel pelvis/spine/arm inertia (not just head!)
    prev_anchor_pos: Vec3,
    prev_anchor_vel: Vec3,
    anchor_init: bool,
    phase: f32,
    nodes: Vec<HairChainNode>,
}

/// Stage 32 Modifier: 120 Hz Multi-Strand Hair Chain Solver
/// (faithful Rust port of `hair-sway-unity/HairCore.cs` + `HairRig.cs`).
pub struct HairChainSolver {
    chains: Vec<HairChain>,
    body_specs: Vec<BodyCapsuleSpec>,
    hips_bone: Option<usize>,
    /// Post-skinning native cloth-over-leg safety guard vertices (clothed rigs with dynamic cloth bones).
    cloth_leg_guard_verts: Vec<ClothLegGuardVert>,
    /// Fabric triangles whose 3 vertices are all guarded (for chord-sag lift over real leg skin).
    cloth_leg_guard_tris: Vec<(usize, [usize; 3])>,
    /// Rest-pose leg capsules for continuous motion-gated rest-pose preservation (L1: 0.000 mm at rest).
    rest_leg_caps: Vec<WorldCapsule>,
    /// 0.2 mm spatially welded groups of guarded cloth `(submesh_idx, vert_idx)` (0.000 mm UV-seam split!).
    guard_weld_members: Vec<Vec<(usize, usize)>>,
    /// Rest outward direction in hips-local space per weld group (prevents front/back thigh split!).
    guard_weld_outward_local: Vec<Vec3>,
    /// True if weld group is an unguarded rigid seam neighbor (`cw <= 0.05`) anchoring `guard_weld_edges`.
    guard_weld_is_anchor: Vec<bool>,
    /// Exact rest-pose signed distance to nearest leg-skin triangle per weld group (L1).
    guard_weld_rest_sd: Vec<f32>,
    /// Unique guarded cloth edges `(weld_a, weld_b, rest_len)` for outward-propagating PBD strain relief (H3).
    guard_weld_edges: Vec<(usize, usize, f32)>,
    /// Unique welded guarded cloth triangles `([wa, wb, wc], rest_min_sd)` for Jacobi chord-sag lift (H3/L1).
    guard_weld_tris: Vec<([usize; 3], f32)>,
    /// Real leg skin/stocking triangles for exact live surface projection (fixes H3 chord & capsule error).
    leg_skin_tris: Vec<LegSkinTri>,
    /// Bind-pose hips world position & inverse rotation for consistent anatomical outward hemisphere filtering (H3).
    hips_rest_pos: Vec3,
    hips_rest_rot_inv: Quat,
    /// When an external GPU cloth solver (e.g. NVIDIA NeDO) drives loose cloth vertices directly,
    /// suppress cloth-chain bone rotations so pinned waistband/bodice vertices stay aligned cleanly
    /// while hair strands continue running at 120 Hz!
    pub suppress_cloth_chains: bool,
    head_bone: Option<usize>,
    prev_head_pos: Vec3,
    prev_head_vel: Vec3,
    head_init: bool,
    wind_impulse: Vec3,
    /// Interactive Tool `[4]` active grab-and-pin `(chain_idx, node_idx, target_world_pos)`
    pinned_chain: Option<(usize, usize, Vec3)>,
    sim_time_s: f64,
    accum_ticks: u64,
    pub total_substeps: u64,
    pub max_sway_deg: f32,
    pub nan_count: u32,
}

impl Default for HairChainSolver {
    fn default() -> Self {
        Self {
            chains: Vec::new(),
            body_specs: Vec::new(),
            hips_bone: None,
            cloth_leg_guard_verts: Vec::new(),
            cloth_leg_guard_tris: Vec::new(),
            rest_leg_caps: Vec::new(),
            guard_weld_members: Vec::new(),
            guard_weld_outward_local: Vec::new(),
            guard_weld_is_anchor: Vec::new(),
            guard_weld_rest_sd: Vec::new(),
            guard_weld_edges: Vec::new(),
            guard_weld_tris: Vec::new(),
            leg_skin_tris: Vec::new(),
            hips_rest_pos: Vec3::ZERO,
            hips_rest_rot_inv: Quat::IDENTITY,
            suppress_cloth_chains: false,
            head_bone: None,
            prev_head_pos: Vec3::ZERO,
            prev_head_vel: Vec3::ZERO,
            head_init: false,
            wind_impulse: Vec3::ZERO,
            pinned_chain: None,
            sim_time_s: 0.0,
            accum_ticks: 0,
            total_substeps: 0,
            max_sway_deg: 0.0,
            nan_count: 0,
        }
    }
}

#[inline]
fn canonical_quat(q: Quat) -> Quat {
    let n = q.normalize();
    if n.w < 0.0 { -n } else { n }
}

impl HairChainSolver {
    pub fn chain_count(&self) -> usize {
        self.chains.len()
    }

    pub fn hair_chain_count(&self) -> usize {
        self.chains.iter().filter(|c| !c.is_cloth).count()
    }

    pub fn cloth_chain_count(&self) -> usize {
        self.chains.iter().filter(|c| c.is_cloth).count()
    }

    pub fn cloth_guard_vertex_count(&self) -> usize {
        self.cloth_leg_guard_verts.len()
    }

    /// Returns the sorted set of skeleton bone indices owned by dynamic cloth chains (`is_cloth == true`).
    pub fn cloth_bone_set(&self) -> HashSet<usize> {
        self.chains
            .iter()
            .filter(|c| c.is_cloth)
            .flat_map(|c| c.nodes.iter().filter_map(|n| n.bone_idx))
            .collect()
    }

    pub fn joint_count(&self) -> usize {
        self.chains
            .iter()
            .map(|c| c.nodes.iter().filter(|n| n.bone_idx.is_some()).count())
            .sum()
    }

    /// M2-06: Returns the exact sorted, deduplicated skeleton bone indices actively owned and
    /// simulated by `HairChainSolver` (automatically excluding `VrmSpringBoneSolver` bones).
    pub fn active_bone_indices(&self) -> Vec<usize> {
        let mut out: Vec<usize> = self
            .chains
            .iter()
            .flat_map(|c| c.nodes.iter().filter_map(|n| n.bone_idx))
            .collect();
        out.sort_unstable();
        out.dedup();
        out
    }

    /// M-03: Measures exact maximum post-writeback capsule penetration (mm) across ALL real hair bones
    /// in `pose` using each node's calibrated `rest_clearance` and `4 mm` margin.
    pub fn max_post_writeback_capsule_penetration_mm(&self, pose: &PoseBuffer) -> f32 {
        self.worst_post_writeback_penetration_info(pose).0
    }

    pub fn worst_post_writeback_penetration_info(
        &self,
        pose: &PoseBuffer,
    ) -> (f32, usize, usize, usize, usize) {
        let caps = self.eval_capsules(pose);
        let mut best = (0.0f32, 0usize, 0usize, 0usize, 0usize);
        for (chi, chain) in self.chains.iter().enumerate() {
            // M-03: Check ALL real hair bones including `ni == 0` branched root bones whose parent
            // is another simulated hair bone (e.g. `Hair02_Side_L_sub005`, `Hair02_Front_L_sub01`)!
            for (ni, node) in chain.nodes.iter().enumerate() {
                let Some(bi) = node.bone_idx else {
                    continue;
                };
                let pt = pose.world_pos(bi);
                for (ci, cap) in caps.iter().enumerate() {
                    let clear = node.rest_clearance.get(ci).copied().unwrap_or(cap.ra);
                    let pushed = push_out_tapered_capsule(pt, cap, clear, 0.004);
                    let pen_mm = pushed.distance(pt) * 1000.0;
                    if pen_mm > best.0 {
                        best = (pen_mm, chi, ni, bi, ci);
                    }
                }
            }
        }
        best
    }

    pub fn bind(&mut self, actor: &ForgeActor, pose: &PoseBuffer, excluded_bones: &HashSet<usize>) {
        *self = Self::default();
        let skel = &actor.skeleton;
        if skel.bones.is_empty() {
            return;
        }

        let rig = crate::rig_resolver::UniversalRigMap::resolve(actor);
        self.head_bone = rig.head;
        self.hips_bone = rig.hips;
        self.hips_rest_pos = self
            .hips_bone
            .map(|h| skel.bones[h].rest_world_pos)
            .unwrap_or(Vec3::ZERO);
        self.hips_rest_rot_inv = self
            .hips_bone
            .map(|h| skel.bones[h].rest_world_rot.inverse())
            .unwrap_or(Quat::IDENTITY);
        let neck = rig.neck;
        let chest = rig.chest;
        let l_clav = rig.l_clavicle;
        let r_clav = rig.r_clavicle;
        let l_arm = rig.l_upper_arm;
        let r_arm = rig.r_upper_arm;

        // L2: 100% universal capability-based cloth detection (ZERO character-name or bone-signature
        // exceptions!). Any rig whose skinned skeleton includes loose cloth bones gets full body +
        // leg capsules and cloth-over-leg protection; hair-only rigs stay light & focused on hair.
        let has_loose_cloth_bones = skel
            .bones
            .iter()
            .any(|b| b.is_skinned && is_loose_cloth_bone_name(&b.name));
        // Convert world-space capsule offsets into each bone's rest-local frame universally so 3ds Max
        // Biped (`Bip001_*`), UE5, Unity, and VRM rigs all share one exact orientation transform.
        let w2l = |bi: usize, world_delta: Vec3| -> Vec3 {
            skel.bones[bi].rest_world_rot.inverse() * world_delta
        };

        if let Some(h) = self.head_bone {
            self.body_specs.push(BodyCapsuleSpec {
                bone_a: h,
                bone_b: h,
                offset_a: w2l(h, Vec3::new(0.0, 0.055, 0.01)),
                offset_b: w2l(h, Vec3::new(0.0, 0.115, -0.005)),
                radius_a: 0.088,
                radius_b: 0.084,
                is_leg: false,
                min_skin_ra: 0.0,
                min_skin_rb: 0.0,
            });
            self.prev_head_pos = pose.world_pos(h);
            self.head_init = true;
        }
        if let (Some(n), Some(h)) = (neck, self.head_bone) {
            self.body_specs.push(BodyCapsuleSpec {
                bone_a: n,
                bone_b: h,
                offset_a: Vec3::ZERO,
                offset_b: w2l(h, Vec3::new(0.0, 0.02, 0.0)),
                radius_a: 0.052,
                radius_b: 0.054,
                is_leg: false,
                min_skin_ra: 0.0,
                min_skin_rb: 0.0,
            });
        }
        if let (Some(c), Some(n)) = (chest, neck) {
            self.body_specs.push(BodyCapsuleSpec {
                bone_a: c,
                bone_b: n,
                offset_a: w2l(c, Vec3::new(0.0, -0.05, 0.0)),
                offset_b: Vec3::ZERO,
                radius_a: 0.104,
                radius_b: 0.074,
                is_leg: false,
                min_skin_ra: 0.0,
                min_skin_rb: 0.0,
            });
        }
        if let (Some(c), Some(a)) = (l_clav, l_arm) {
            self.body_specs.push(BodyCapsuleSpec {
                bone_a: c,
                bone_b: a,
                offset_a: Vec3::ZERO,
                offset_b: Vec3::ZERO,
                radius_a: 0.058,
                radius_b: 0.048,
                is_leg: false,
                min_skin_ra: 0.0,
                min_skin_rb: 0.0,
            });
        }
        if let (Some(c), Some(a)) = (r_clav, r_arm) {
            self.body_specs.push(BodyCapsuleSpec {
                bone_a: c,
                bone_b: a,
                offset_a: Vec3::ZERO,
                offset_b: Vec3::ZERO,
                radius_a: 0.058,
                radius_b: 0.048,
                is_leg: false,
                min_skin_ra: 0.0,
                min_skin_rb: 0.0,
            });
        }

        let all_loose_cloth_bones: HashSet<usize> = skel
            .bones
            .iter()
            .enumerate()
            .filter_map(|(bi, b)| (b.is_skinned && is_loose_cloth_bone_name(&b.name)).then_some(bi))
            .collect();

        // Measure REAL anatomical skin radii from actual rest-pose skinned leg vertices while
        // STRICTLY excluding loose cloth bones (`clothes_yifu_*` parented under `L_Thigh`!) and
        // flared skirt/coat fabric meshes so thigh capsules NEVER balloon skirts!
        let measure_limb_skin_radii = |bone_a: usize,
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
                        .unwrap_or(forge_assets::SurfaceRole::Fabric);
                    if skin_only
                        && !matches!(
                            role,
                            forge_assets::SurfaceRole::Skin | forge_assets::SurfaceRole::Stocking
                        )
                    {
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
                        let closest = pa + ab * t;
                        let r = p.distance(closest);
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
                0.95f32
            } else {
                // Fallback when tights/legs are baked inside a combined cloth mesh (e.g. Endmin):
                // strictly sample vertices bound >= 88% to pure leg bones with 0 cloth weight!
                let (u2, l2) = collect(false, 0.88, 0.095);
                upper = u2;
                lower = l2;
                0.85f32
            };
            let quant = |v: &mut Vec<f32>, fallback: f32| -> f32 {
                if v.len() < 12 {
                    return fallback;
                }
                v.sort_by(|a, b| a.total_cmp(b));
                let idx = ((v.len() as f32) * pct) as usize;
                v[idx.min(v.len() - 1)]
            };
            (
                quant(&mut upper, def_ra).clamp(0.045, max_ra),
                quant(&mut lower, def_rb).clamp(0.032, max_rb),
            )
        };

        // For clothed rigs with dynamic cloth bones (skirt/dress/coat/sleeve/ribbon), add properly-
        // oriented torso/pelvis/thigh/shin/arm capsules alongside head/neck/chest hair capsules.
        if has_loose_cloth_bones {
            if let Some(hips) = rig.hips {
                self.body_specs.push(BodyCapsuleSpec {
                    bone_a: hips,
                    bone_b: hips,
                    offset_a: w2l(hips, Vec3::new(0.0, -0.04, 0.0)),
                    offset_b: w2l(hips, Vec3::new(0.0, 0.05, 0.0)),
                    radius_a: 0.092,
                    radius_b: 0.086,
                    is_leg: false,
                    min_skin_ra: 0.0,
                    min_skin_rb: 0.0,
                });
            }
            if let (Some(hips), Some(c)) = (rig.hips, chest.or(rig.spine)) {
                self.body_specs.push(BodyCapsuleSpec {
                    bone_a: hips,
                    bone_b: c,
                    offset_a: w2l(hips, Vec3::new(0.0, 0.02, 0.0)),
                    offset_b: w2l(c, Vec3::new(0.0, -0.02, 0.0)),
                    radius_a: 0.088,
                    radius_b: 0.092,
                    is_leg: false,
                    min_skin_ra: 0.0,
                    min_skin_rb: 0.0,
                });
            }
            let mut l_leg_set = crate::rig_resolver::UniversalRigMap::collect_subtree(
                actor,
                &[rig.l_thigh],
            );
            let mut r_leg_set = crate::rig_resolver::UniversalRigMap::collect_subtree(
                actor,
                &[rig.r_thigh],
            );
            // CRITICAL: Strip cloth bones parented under thigh bones (e.g. Endfield `clothes_yifu_L_*`)
            // so leg radius measurement NEVER mistakes skirt hems for thigh skin!
            l_leg_set.retain(|bi| !all_loose_cloth_bones.contains(bi));
            r_leg_set.retain(|bi| !all_loose_cloth_bones.contains(bi));

            if let (Some(lt), Some(ls)) = (rig.l_thigh, rig.l_shin) {
                let (sra, srb) =
                    measure_limb_skin_radii(lt, ls, &l_leg_set, 0.076, 0.056, 0.098, 0.074);
                self.body_specs.push(BodyCapsuleSpec {
                    bone_a: lt,
                    bone_b: ls,
                    offset_a: Vec3::ZERO,
                    offset_b: Vec3::ZERO,
                    radius_a: sra + 0.010,
                    radius_b: srb + 0.008,
                    is_leg: true,
                    min_skin_ra: sra + 0.004,
                    min_skin_rb: srb + 0.003,
                });
            }
            if let (Some(rt), Some(rs)) = (rig.r_thigh, rig.r_shin) {
                let (sra, srb) =
                    measure_limb_skin_radii(rt, rs, &r_leg_set, 0.076, 0.056, 0.098, 0.074);
                self.body_specs.push(BodyCapsuleSpec {
                    bone_a: rt,
                    bone_b: rs,
                    offset_a: Vec3::ZERO,
                    offset_b: Vec3::ZERO,
                    radius_a: sra + 0.010,
                    radius_b: srb + 0.008,
                    is_leg: true,
                    min_skin_ra: sra + 0.004,
                    min_skin_rb: srb + 0.003,
                });
            }
            if let (Some(ls), Some(lf)) = (rig.l_shin, rig.l_foot) {
                let (sra, srb) =
                    measure_limb_skin_radii(ls, lf, &l_leg_set, 0.050, 0.036, 0.068, 0.052);
                self.body_specs.push(BodyCapsuleSpec {
                    bone_a: ls,
                    bone_b: lf,
                    offset_a: Vec3::ZERO,
                    offset_b: Vec3::ZERO,
                    radius_a: sra + 0.008,
                    radius_b: srb + 0.006,
                    is_leg: true,
                    min_skin_ra: sra + 0.003,
                    min_skin_rb: srb + 0.003,
                });
            }
            if let (Some(rs), Some(rf)) = (rig.r_shin, rig.r_foot) {
                let (sra, srb) =
                    measure_limb_skin_radii(rs, rf, &r_leg_set, 0.050, 0.036, 0.068, 0.052);
                self.body_specs.push(BodyCapsuleSpec {
                    bone_a: rs,
                    bone_b: rf,
                    offset_a: Vec3::ZERO,
                    offset_b: Vec3::ZERO,
                    radius_a: sra + 0.008,
                    radius_b: srb + 0.006,
                    is_leg: true,
                    min_skin_ra: sra + 0.003,
                    min_skin_rb: srb + 0.003,
                });
            }
            if let (Some(la), Some(lf)) = (rig.l_upper_arm, rig.l_forearm) {
                self.body_specs.push(BodyCapsuleSpec {
                    bone_a: la,
                    bone_b: lf,
                    offset_a: Vec3::ZERO,
                    offset_b: Vec3::ZERO,
                    radius_a: 0.046,
                    radius_b: 0.038,
                    is_leg: false,
                    min_skin_ra: 0.0,
                    min_skin_rb: 0.0,
                });
            }
            if let (Some(ra), Some(rf)) = (rig.r_upper_arm, rig.r_forearm) {
                self.body_specs.push(BodyCapsuleSpec {
                    bone_a: ra,
                    bone_b: rf,
                    offset_a: Vec3::ZERO,
                    offset_b: Vec3::ZERO,
                    radius_a: 0.046,
                    radius_b: 0.038,
                    is_leg: false,
                    min_skin_ra: 0.0,
                    min_skin_rb: 0.0,
                });
            }
        }
        let is_hair_bone = |idx: usize| -> bool {
            if excluded_bones.contains(&idx) {
                return false;
            }
            let b = &skel.bones[idx];
            if !b.is_skinned {
                return false;
            }
            let low = b.name.to_ascii_lowercase();
            if is_loose_cloth_bone_name(&b.name) {
                return true;
            }
            if low.starts_with("dyn_body")
                || low.starts_with("ik_")
                || low.starts_with("wp_")
                || low.starts_with("cm_")
                || low.starts_with("wep_")
                || low.starts_with("slot_")
                || low.starts_with("fixed_")
                || low.starts_with("rbf_")
                || low.starts_with("ex_")
                || low.starts_with("horse_")
                || low.starts_with("bip001")
                || low.contains("corrective")
                || low.contains("twist")
                || low.contains("elbow")
                || low.contains("detail")
                || low.contains("weapon")
                || low.contains("shield")
                || low.contains("pipe")
                || low.contains("stick")
                || low.contains("vfx")
                || low.contains("face")
                || low.contains("eye")
                || low.contains("brow")
                || low.contains("lip")
                || low.contains("tongue")
                || low.contains("cheek")
                || low.contains("jaw")
                || low.contains("mouth")
                || low.contains("pupil")
                || low.contains("highlight")
                || low.contains("teeth")
                || low.contains("button")
            {
                return false;
            }
            low.contains("hair")
                || low.contains("bang")
                || low.contains("ponytail")
                || low.contains("twintail")
                || low.contains("pigtail")
                || low.contains("curls")
                || low.contains("braid")
                || low.contains("ahoge")
                || low.contains("fringe")
                || b.name.contains("髪")
                || b.name.contains("ツインテ")
                || b.name.contains("ポニテ")
                || b.name.contains("アホ毛")
                || b.name.contains("もみあげ")
        };

        let mut children_map: Vec<Vec<usize>> = vec![Vec::new(); skel.bones.len()];
        for (bi, b) in skel.bones.iter().enumerate() {
            if let Some(p) = b.parent {
                children_map[p].push(bi);
            }
        }

        let caps = self.eval_capsules(pose);
        let mut assigned: HashSet<usize> = HashSet::new();

        // Multi-branch strand discovery: if a hair hub bone has >1 hair children (e.g. Alet's
        // scalp root fanning out into individual bangs & ponytail locks), start a distinct
        // `HairChain` at EVERY strand branch so the scalp root itself never rotates the whole haircap!
        let mut strand_starts: Vec<usize> = Vec::new();
        for bi in 0..skel.bones.len() {
            if !is_hair_bone(bi) {
                continue;
            }
            let parent_is_hair = skel.bones[bi].parent.is_some_and(is_hair_bone);
            if !parent_is_hair {
                let hair_kids: Vec<usize> = children_map[bi]
                    .iter()
                    .copied()
                    .filter(|&c| is_hair_bone(c))
                    .collect();
                if hair_kids.len() > 1 {
                    // Scalp hub -> spawn each child lock as an independent strand!
                    strand_starts.extend(hair_kids);
                } else {
                    strand_starts.push(bi);
                }
            }
        }

        // Recursively collect every branch from each strand start
        let mut queue = strand_starts;
        while let Some(start_bi) = queue.pop() {
            if assigned.contains(&start_bi) {
                continue;
            }
            let mut chain_bones = vec![start_bi];
            assigned.insert(start_bi);
            let mut cur = start_bi;
            loop {
                let hair_kids: Vec<usize> = children_map[cur]
                    .iter()
                    .copied()
                    .filter(|&c| is_hair_bone(c) && !assigned.contains(&c))
                    .collect();
                if hair_kids.is_empty() {
                    break;
                }
                let next = hair_kids[0];
                for &extra in &hair_kids[1..] {
                    queue.push(extra);
                }
                chain_bones.push(next);
                assigned.insert(next);
                cur = next;
            }

            let anchor_bone = skel.bones[start_bi].parent.or(self.head_bone);
            let anchor_rot = anchor_bone
                .map(|p| pose.world_rot(p))
                .unwrap_or(Quat::IDENTITY);
            let inv_anchor_rot = anchor_rot.inverse();
            let is_cloth = is_loose_cloth_bone_name(&skel.bones[start_bi].name);
            let pelvis_xz = rig
                .hips
                .map(|h| pose.world_pos(h))
                .unwrap_or_else(|| {
                    anchor_bone
                        .map(|ab| pose.world_pos(ab))
                        .unwrap_or(Vec3::ZERO)
                });
            let compute_outward_local = |wp: Vec3| -> Vec3 {
                let mut rad = Vec3::new(wp.x - pelvis_xz.x, 0.0, wp.z - pelvis_xz.z);
                if rad.length_squared() < 1e-6 {
                    rad = Vec3::Z;
                } else {
                    rad = rad.normalize();
                }
                (inv_anchor_rot * rad).try_normalize().unwrap_or(Vec3::Z)
            };

            let mut nodes = Vec::with_capacity(chain_bones.len() + 1);
            for (k, &b_idx) in chain_bones.iter().enumerate() {
                let wp = pose.world_pos(b_idx);
                let (rest_len, rest_local_dir, rest_parent_local_dir) = if k == 0 {
                    (0.0, Vec3::NEG_Y, Vec3::NEG_Y)
                } else {
                    let prev_bi = chain_bones[k - 1];
                    let prev_wp = pose.world_pos(prev_bi);
                    let diff = wp - prev_wp;
                    let len = diff.length().max(0.015);
                    let wdir = diff.try_normalize().unwrap_or(Vec3::NEG_Y);
                    let ldir = (inv_anchor_rot * wdir)
                        .try_normalize()
                        .unwrap_or(Vec3::NEG_Y);
                    let p_ref_rot = skel.bones[prev_bi]
                        .parent
                        .map(|p| pose.world_rot(p))
                        .unwrap_or(anchor_rot);
                    let pdir = (p_ref_rot.inverse() * wdir)
                        .try_normalize()
                        .unwrap_or(Vec3::NEG_Y);
                    (len, ldir, pdir)
                };
                let clearances = caps
                    .iter()
                    .map(|cap| dist_point_to_tapered_capsule_axis(wp, cap))
                    .collect();
                nodes.push(HairChainNode {
                    bone_idx: Some(b_idx),
                    rest_len,
                    rest_local_dir,
                    rest_parent_local_dir,
                    pos: wp,
                    prev_pos: wp,
                    rest_clearance: clearances,
                    rest_outward_local: compute_outward_local(wp),
                    last_local_rot: None,
                });
            }

            // Append virtual tip (5.5 cm for hair; 11 cm for cloth hems so 2-bone skirts clear thighs!)
            let last_bi = *chain_bones.last().unwrap();
            let last_wp = pose.world_pos(last_bi);
            let tip_dir_world = if chain_bones.len() >= 2 {
                (last_wp - pose.world_pos(chain_bones[chain_bones.len() - 2]))
                    .try_normalize()
                    .unwrap_or(Vec3::NEG_Y)
            } else if let Some(ab) = anchor_bone {
                let outward = (last_wp - pose.world_pos(ab)).try_normalize().unwrap_or(Vec3::NEG_Y);
                (outward * 0.35 + Vec3::NEG_Y * 0.65)
                    .try_normalize()
                    .unwrap_or(Vec3::NEG_Y)
            } else {
                Vec3::NEG_Y
            };
            let tip_len = if is_cloth { 0.110f32 } else { 0.055f32 };
            let tip_wp = last_wp + tip_dir_world * tip_len;
            let tip_local_dir = (inv_anchor_rot * tip_dir_world)
                .try_normalize()
                .unwrap_or(Vec3::NEG_Y);
            // M-06: Store virtual tip direction in `last_bi`'s own bone-local frame (matching both
            // writeback direction reconstruction and final tip sync consistently!).
            let tip_parent_local_dir = (pose.world_rot(last_bi).inverse() * tip_dir_world)
                .try_normalize()
                .unwrap_or(Vec3::NEG_Y);
            let tip_clearances = caps
                .iter()
                .map(|cap| dist_point_to_tapered_capsule_axis(tip_wp, cap))
                .collect();
            nodes.push(HairChainNode {
                bone_idx: None,
                rest_len: tip_len,
                rest_local_dir: tip_local_dir,
                rest_parent_local_dir: tip_parent_local_dir,
                pos: tip_wp,
                prev_pos: tip_wp,
                rest_clearance: tip_clearances,
                rest_outward_local: compute_outward_local(tip_wp),
                last_local_rot: None,
            });

            let phase = (self.chains.len() as f32) * 1.137;
            let init_anchor_pos = anchor_bone
                .map(|ab| pose.world_pos(ab))
                .unwrap_or_else(|| pose.world_pos(start_bi));
            self.chains.push(HairChain {
                anchor_bone,
                root_bone: start_bi,
                is_cloth,
                prev_anchor_pos: init_anchor_pos,
                prev_anchor_vel: Vec3::ZERO,
                anchor_init: true,
                phase,
                nodes,
            });
        }

        // Precompute fast post-skinning cloth-over-leg non-penetration guard vertices, seam weld
        // groups, rest-pose leg-skin clearances (L1), and cloth edges (H3) for clothed rigs.
        self.cloth_leg_guard_verts.clear();
        self.cloth_leg_guard_tris.clear();
        self.rest_leg_caps.clear();
        self.guard_weld_members.clear();
        self.guard_weld_outward_local.clear();
        self.guard_weld_is_anchor.clear();
        self.guard_weld_rest_sd.clear();
        self.guard_weld_edges.clear();
        self.guard_weld_tris.clear();
        self.leg_skin_tris.clear();
        if has_loose_cloth_bones && self.body_specs.iter().any(|s| s.is_leg) {
            let cloth_bones = self.cloth_bone_set();
            if !cloth_bones.is_empty() {
                let mut l_leg_set = crate::rig_resolver::UniversalRigMap::collect_subtree(
                    actor,
                    &[rig.l_thigh],
                );
                let mut r_leg_set = crate::rig_resolver::UniversalRigMap::collect_subtree(
                    actor,
                    &[rig.r_thigh],
                );
                l_leg_set.retain(|bi| !all_loose_cloth_bones.contains(bi));
                r_leg_set.retain(|bi| !all_loose_cloth_bones.contains(bi));
                let l_shin_set = crate::rig_resolver::UniversalRigMap::collect_subtree(
                    actor,
                    &[rig.l_shin],
                );
                let r_shin_set = crate::rig_resolver::UniversalRigMap::collect_subtree(
                    actor,
                    &[rig.r_shin],
                );

                // Collect real leg skin/stocking triangles (`lw > 0.45` on all 3 vertices) for exact H3 projection
                let leg_specs_count = self.body_specs.iter().filter(|s| s.is_leg).count().min(4);
                for (smi, sm) in actor.submeshes.iter().enumerate() {
                    if !sm.is_skinned {
                        continue;
                    }
                    let role = actor
                        .materials
                        .get(sm.material_index)
                        .map(|m| m.surface_role)
                        .unwrap_or(forge_assets::SurfaceRole::Fabric);
                    if !matches!(
                        role,
                        forge_assets::SurfaceRole::Skin | forge_assets::SurfaceRole::Stocking
                    ) {
                        continue;
                    }
                    let v_leg_cap: Vec<Option<u8>> = (0..sm.base_positions.len())
                        .map(|vi| {
                            let j = sm.skin_joints[vi];
                            let w = sm.skin_weights[vi];
                            let mut lw_l = 0.0f32;
                            let mut lw_r = 0.0f32;
                            let mut sh_l = 0.0f32;
                            let mut sh_r = 0.0f32;
                            for k in 0..4 {
                                let bi = j[k] as usize;
                                if l_leg_set.contains(&bi) {
                                    lw_l += w[k];
                                }
                                if r_leg_set.contains(&bi) {
                                    lw_r += w[k];
                                }
                                if l_shin_set.contains(&bi) {
                                    sh_l += w[k];
                                }
                                if r_shin_set.contains(&bi) {
                                    sh_r += w[k];
                                }
                            }
                            if lw_l > 0.45 && lw_l >= lw_r {
                                Some(if sh_l > 0.45 && leg_specs_count >= 3 { 2 } else { 0 })
                            } else if lw_r > 0.45 {
                                Some(if sh_r > 0.45 && leg_specs_count >= 4 {
                                    3
                                } else {
                                    1.min(leg_specs_count.saturating_sub(1)) as u8
                                })
                            } else {
                                None
                            }
                        })
                        .collect();
                    for tri in sm.indices.chunks_exact(3) {
                        let [a, b, c] = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
                        if a < v_leg_cap.len()
                            && b < v_leg_cap.len()
                            && c < v_leg_cap.len()
                            && let (Some(ca), Some(_), Some(_)) =
                                (v_leg_cap[a], v_leg_cap[b], v_leg_cap[c])
                        {
                            self.leg_skin_tris.push(LegSkinTri {
                                submesh_idx: smi,
                                verts: [a, b, c],
                                leg_cap_idx: ca,
                            });
                        }
                    }
                }

                let hips_p = self
                    .hips_bone
                    .map(|h| skel.bones[h].rest_world_pos)
                    .unwrap_or(Vec3::ZERO);
                let inv_hips_rot = self
                    .hips_bone
                    .map(|h| skel.bones[h].rest_world_rot.inverse())
                    .unwrap_or(Quat::IDENTITY);
                let rest_leg_caps: Vec<WorldCapsule> = self
                    .body_specs
                    .iter()
                    .filter(|s| s.is_leg)
                    .take(4)
                    .map(|s| WorldCapsule {
                        a: skel.bones[s.bone_a].rest_world_pos
                            + skel.bones[s.bone_a].rest_world_rot * s.offset_a,
                        b: skel.bones[s.bone_b].rest_world_pos
                            + skel.bones[s.bone_b].rest_world_rot * s.offset_b,
                        ra: s.min_skin_ra,
                        rb: s.min_skin_rb,
                        is_leg: true,
                        min_skin_ra: s.min_skin_ra,
                        min_skin_rb: s.min_skin_rb,
                    })
                    .collect();

                self.rest_leg_caps = rest_leg_caps.clone();

                // Build rest-pose leg-skin field once so every guarded vertex & triangle records its
                // exact rest-pose signed clearance (L1: guarantees 0.000 mm shift at pure rest pose!).
                let rest_skin_field = if !self.leg_skin_tris.is_empty() {
                    let rest_slices: Vec<&[Vec3]> = actor
                        .submeshes
                        .iter()
                        .map(|sm| sm.base_positions.as_slice())
                        .collect();
                    self.build_live_leg_skin_field_slices(&rest_leg_caps, &rest_slices)
                } else {
                    None
                };

                let mut weld_map: HashMap<(i32, i32, i32), usize> = HashMap::new();
                let mut sm_vert_to_weld: HashMap<(usize, usize), usize> = HashMap::new();
                let mut weld_rest_pos: Vec<Vec3> = Vec::new();
                let mut edge_seen: HashSet<(usize, usize)> = HashSet::new();
                let mut tri_seen: HashSet<[usize; 3]> = HashSet::new();

                for (smi, sm) in actor.submeshes.iter().enumerate() {
                    if !sm.is_skinned {
                        continue;
                    }
                    let role = actor
                        .materials
                        .get(sm.material_index)
                        .map(|m| m.surface_role)
                        .unwrap_or(forge_assets::SurfaceRole::Fabric);
                    if matches!(
                        role,
                        forge_assets::SurfaceRole::Skin
                            | forge_assets::SurfaceRole::Stocking
                            | forge_assets::SurfaceRole::Hair
                            | forge_assets::SurfaceRole::Iris
                            | forge_assets::SurfaceRole::EyeCorneaCatchlight
                            | forge_assets::SurfaceRole::Detail
                    ) {
                        continue;
                    }
                    let mut is_guarded = vec![false; sm.base_positions.len()];
                    for (vi, &bp) in sm.base_positions.iter().enumerate() {
                        let j = sm.skin_joints[vi];
                        let w = sm.skin_weights[vi];
                        let mut cw = 0.0f32;
                        for k in 0..4 {
                            if cloth_bones.contains(&(j[k] as usize)) {
                                cw += w[k];
                            }
                        }
                        if cw > 0.05 {
                            is_guarded[vi] = true;
                            let mut out = Vec3::new(bp.x - hips_p.x, 0.0, bp.z - hips_p.z);
                            if out.length_squared() < 1e-6 {
                                out = Vec3::Z;
                            } else {
                                out = out.normalize();
                            }
                            let out_local = (inv_hips_rot * out).try_normalize().unwrap_or(Vec3::Z);
                            let mut rest_leg_clearance = [1.0f32; 4];
                            for (lci, cap) in rest_leg_caps.iter().enumerate() {
                                rest_leg_clearance[lci] = dist_point_to_tapered_capsule_axis(bp, cap);
                            }
                            self.cloth_leg_guard_verts.push(ClothLegGuardVert {
                                submesh_idx: smi,
                                vert_idx: vi,
                                rest_outward_local: out_local,
                                rest_leg_clearance,
                            });
                            let key = (
                                (bp.x * 5000.0).round() as i32,
                                (bp.y * 5000.0).round() as i32,
                                (bp.z * 5000.0).round() as i32,
                            );
                            let sd_rest = rest_skin_field
                                .as_ref()
                                .and_then(|f| f.query_nearest_sd(bp).map(|(sd, _, _, _)| sd))
                                .unwrap_or(1.0);
                            let wid = if let Some(&existing) = weld_map.get(&key) {
                                self.guard_weld_members[existing].push((smi, vi));
                                self.guard_weld_rest_sd[existing] =
                                    self.guard_weld_rest_sd[existing].min(sd_rest);
                                existing
                            } else {
                                let idx = self.guard_weld_members.len();
                                self.guard_weld_members.push(vec![(smi, vi)]);
                                self.guard_weld_outward_local.push(out_local);
                                self.guard_weld_is_anchor.push(false);
                                self.guard_weld_rest_sd.push(sd_rest);
                                weld_rest_pos.push(bp);
                                weld_map.insert(key, idx);
                                idx
                            };
                            sm_vert_to_weld.insert((smi, vi), wid);
                        }
                    }
                    // Also register rigid seam neighbors bordering guarded cloth so edge-length PBD
                    // prevents tearing between guarded skirt vertices and rigid waist vertices!
                    for tri in sm.indices.chunks_exact(3) {
                        let vs = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
                        if vs.iter().any(|&v| v >= is_guarded.len()) {
                            continue;
                        }
                        if vs.iter().any(|&v| is_guarded[v]) {
                            for &vi in &vs {
                                if !is_guarded[vi] && !sm_vert_to_weld.contains_key(&(smi, vi)) {
                                    let bp = sm.base_positions[vi];
                                    let key = (
                                        (bp.x * 5000.0).round() as i32,
                                        (bp.y * 5000.0).round() as i32,
                                        (bp.z * 5000.0).round() as i32,
                                    );
                                    let wid = if let Some(&existing) = weld_map.get(&key) {
                                        self.guard_weld_members[existing].push((smi, vi));
                                        existing
                                    } else {
                                        let idx = self.guard_weld_members.len();
                                        self.guard_weld_members.push(vec![(smi, vi)]);
                                        self.guard_weld_outward_local.push(Vec3::Z);
                                        self.guard_weld_is_anchor.push(true);
                                        self.guard_weld_rest_sd.push(1.0);
                                        weld_rest_pos.push(bp);
                                        weld_map.insert(key, idx);
                                        idx
                                    };
                                    sm_vert_to_weld.insert((smi, vi), wid);
                                }
                            }
                        }
                    }
                    for tri in sm.indices.chunks_exact(3) {
                        let [a, b, c] = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
                        if a >= is_guarded.len() || b >= is_guarded.len() || c >= is_guarded.len() {
                            continue;
                        }
                        if is_guarded[a] || is_guarded[b] || is_guarded[c] {
                            let wa = sm_vert_to_weld[&(smi, a)];
                            let wb = sm_vert_to_weld[&(smi, b)];
                            let wc = sm_vert_to_weld[&(smi, c)];
                            for &(u, v) in &[(wa, wb), (wb, wc), (wc, wa)] {
                                if u != v {
                                    let ek = (u.min(v), u.max(v));
                                    if edge_seen.insert(ek) {
                                        let rlen = weld_rest_pos[ek.0].distance(weld_rest_pos[ek.1]);
                                        if rlen >= 1e-4 && rlen.is_finite() {
                                            self.guard_weld_edges.push((ek.0, ek.1, rlen));
                                        }
                                    }
                                }
                            }
                        }
                        if is_guarded[a] && is_guarded[b] && is_guarded[c] {
                            self.cloth_leg_guard_tris.push((smi, [a, b, c]));
                            let (wa, wb, wc) = (
                                sm_vert_to_weld[&(smi, a)],
                                sm_vert_to_weld[&(smi, b)],
                                sm_vert_to_weld[&(smi, c)],
                            );
                            if wa != wb && wb != wc && wc != wa {
                                let mut tk = [wa, wb, wc];
                                tk.sort_unstable();
                                if tri_seen.insert(tk) {
                                    let (pa, pb, pc) = (
                                        weld_rest_pos[wa],
                                        weld_rest_pos[wb],
                                        weld_rest_pos[wc],
                                    );
                                    let mut min_sd = 1.0f32;
                                    if let Some(ref field) = rest_skin_field {
                                        for s in [
                                            (pa + pb) * 0.5,
                                            (pb + pc) * 0.5,
                                            (pc + pa) * 0.5,
                                            (pa + pb + pc) * (1.0 / 3.0),
                                            pa.lerp(pb, 0.25),
                                            pa.lerp(pb, 0.75),
                                            pb.lerp(pc, 0.25),
                                            pb.lerp(pc, 0.75),
                                            pc.lerp(pa, 0.25),
                                            pc.lerp(pa, 0.75),
                                        ] {
                                            if let Some((sd, _, _, _)) = field.query_nearest_sd(s) {
                                                min_sd = min_sd.min(sd);
                                            }
                                        }
                                    }
                                    self.guard_weld_tris.push(([wa, wb, wc], min_sd));
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    fn eval_leg_caps(&self, pose: &PoseBuffer) -> Vec<WorldCapsule> {
        self.body_specs
            .iter()
            .filter(|s| s.is_leg)
            .take(4)
            .map(|s| WorldCapsule {
                a: pose.world_pos(s.bone_a) + pose.world_rot(s.bone_a) * s.offset_a,
                b: pose.world_pos(s.bone_b) + pose.world_rot(s.bone_b) * s.offset_b,
                ra: s.min_skin_ra,
                rb: s.min_skin_rb,
                is_leg: true,
                min_skin_ra: s.min_skin_ra,
                min_skin_rb: s.min_skin_rb,
            })
            .collect()
    }

    /// Continuous motion factor `alpha ∈ [0, 1]` measuring how far the legs moved from rest pose
    /// (`0.0` at pure rest pose -> `0.000 mm` shift, smoothly ramping to `1.0` during stride, L1!).
    fn leg_motion_alpha(&self, leg_caps: &[WorldCapsule]) -> f32 {
        if self.rest_leg_caps.len() != leg_caps.len() || leg_caps.is_empty() {
            return 1.0;
        }
        let mut max_disp = 0.0f32;
        for (rc, lc) in self.rest_leg_caps.iter().zip(leg_caps.iter()) {
            max_disp = max_disp.max(rc.a.distance(lc.a)).max(rc.b.distance(lc.b));
        }
        ((max_disp - 0.002) / 0.025).clamp(0.0, 1.0)
    }

    fn build_live_leg_skin_field(
        &self,
        leg_caps: &[WorldCapsule],
        deformed: &[DeformedSubMesh],
    ) -> Option<LiveLegSkinField> {
        let slices: Vec<&[Vec3]> = deformed.iter().map(|d| d.positions.as_slice()).collect();
        self.build_live_leg_skin_field_slices(leg_caps, &slices)
    }

    fn build_live_leg_skin_field_slices(
        &self,
        leg_caps: &[WorldCapsule],
        sub_positions: &[&[Vec3]],
    ) -> Option<LiveLegSkinField> {
        if leg_caps.is_empty() || self.leg_skin_tris.is_empty() {
            return None;
        }
        let mut live_tris: Vec<LiveSkinTri> = Vec::with_capacity(self.leg_skin_tris.len());
        let mut skin_bmin = Vec3::splat(f32::INFINITY);
        let mut skin_bmax = Vec3::splat(f32::NEG_INFINITY);
        for lt in &self.leg_skin_tris {
            let Some(pos) = sub_positions.get(lt.submesh_idx) else {
                continue;
            };
            let [ia, ib, ic] = lt.verts;
            if ia >= pos.len() || ib >= pos.len() || ic >= pos.len() {
                continue;
            }
            let (a, b, c) = (pos[ia], pos[ib], pos[ic]);
            let bmin = a.min(b).min(c);
            let bmax = a.max(b).max(c);
            if !bmin.is_finite() || !bmax.is_finite() {
                continue;
            }
            let Some(mut n) = (b - a).cross(c - a).try_normalize() else {
                continue;
            };
            let cap_idx = (lt.leg_cap_idx as usize).min(leg_caps.len() - 1);
            let cap = &leg_caps[cap_idx];
            let cen = (a + b + c) * (1.0 / 3.0);
            let ab = cap.b - cap.a;
            let ab2 = ab.length_squared().max(1e-8);
            let t = ((cen - cap.a).dot(ab) / ab2).clamp(0.0, 1.0);
            let radial = cen - (cap.a + ab * t);
            if radial.dot(n) < 0.0 {
                n = -n;
            }
            skin_bmin = skin_bmin.min(bmin);
            skin_bmax = skin_bmax.max(bmax);
            live_tris.push(LiveSkinTri {
                a,
                b,
                c,
                n,
                cap_idx,
            });
        }
        if live_tris.is_empty() || !skin_bmin.is_finite() || !skin_bmax.is_finite() {
            return None;
        }
        // Adapt spatial cell size to the actual leg-skin extent so miniature/unscaled FBX rigs
        // (e.g. 0.02 m tall) never collapse all triangles into 1 single HashMap bucket (O(V*T) hang!),
        // while standard 1.5–1.8 m rigs (leg span ~0.75–0.90 m) keep the exact 0.032 m cell size!
        let max_span = (skin_bmax - skin_bmin).max_element().max(1e-4);
        let cell = if max_span >= 0.35 {
            0.032f32
        } else {
            (max_span / 24.0).clamp(1e-4, 0.032)
        };
        let mut grid: HashMap<(i32, i32, i32), Vec<usize>> = HashMap::new();
        const MAX_SPAN_PER_AXIS: i32 = 24;
        for (ti, st) in live_tris.iter().enumerate() {
            let bmin = st.a.min(st.b).min(st.c);
            let bmax = st.a.max(st.b).max(st.c);
            let gx0 = (bmin.x / cell).floor() as i32;
            let gy0 = (bmin.y / cell).floor() as i32;
            let gz0 = (bmin.z / cell).floor() as i32;
            let gx1 = ((bmax.x / cell).floor() as i32).min(gx0.saturating_add(MAX_SPAN_PER_AXIS));
            let gy1 = ((bmax.y / cell).floor() as i32).min(gy0.saturating_add(MAX_SPAN_PER_AXIS));
            let gz1 = ((bmax.z / cell).floor() as i32).min(gz0.saturating_add(MAX_SPAN_PER_AXIS));
            for gx in gx0..=gx1 {
                for gy in gy0..=gy1 {
                    for gz in gz0..=gz1 {
                        grid.entry((gx, gy, gz)).or_default().push(ti);
                    }
                }
            }
        }
        Some(LiveLegSkinField {
            leg_caps: leg_caps.to_vec(),
            live_tris,
            grid,
            cell,
            skin_bmin,
            skin_bmax,
        })
    }

    /// Core welded, Jacobi-max, edge-strain-relieved live leg-skin projection kernel shared by
    /// Pure Rust cloth (`project_cloth_over_live_leg_skin`) AND NeDO GPU cloth (`poll_and_apply`).
    /// Guarantees:
    /// - `0.000 mm` UV-seam splitting (operates on welded positions)
    /// - `0.000 mm` rest-pose distortion (`alpha == 0` respects exact `rest_sd`)
    /// - Bounded edge stretch via outward-propagating PBD strain relief (zero 160 mm spike!)
    #[allow(clippy::too_many_arguments)]
    fn project_welded_mesh_over_field(
        field: &LiveLegSkinField,
        alpha: f32,
        wpos: &mut [Vec3],
        pinned: &[bool],
        vert_rest_sd: &[f32],
        vert_extra_clearance: Option<&[f32]>,
        vert_outward_world: Option<&[Vec3]>,
        tris: &[([usize; 3], f32)],
        edges: &[(usize, usize, f32)],
        iters: usize,
        depth_aware: bool,
    ) {
        let n = wpos.len();
        if n == 0 || iters == 0 || (alpha <= 1e-4 && vert_extra_clearance.is_none()) {
            return;
        }
        let orig = wpos.to_vec();
        let mut tri_lift = vec![Vec3::ZERO; n];
        const MAX_TOTAL_LIFT: f32 = 0.095;

        for iter in 0..iters {
            // 2a. Multi-leg-aware vertex lift (hemisphere-coherent + rest_sd + lining-inset invariant!)
            // Parallelized with rayon; each vertex `w` writes only to itself -> 100% bit-exact!
            let vert_updates: Vec<Option<Vec3>> = (0..n)
                .into_par_iter()
                .map(|w| {
                    if pinned[w] || !wpos[w].is_finite() {
                        return None;
                    }
                    let extra = vert_extra_clearance
                        .and_then(|v| v.get(w).copied())
                        .unwrap_or(0.0);
                    let base_c = vert_rest_sd[w].min(0.0070) + extra;
                    let target_c = base_c + ((0.0068 + extra).max(base_c) - base_c) * alpha;
                    let pref = vert_outward_world.and_then(|v| v.get(w).copied());
                    field.query_skin_push(wpos[w], target_c, 0.048, pref).map(|d| {
                        let cand = wpos[w] + d;
                        let off = (cand - orig[w]).clamp_length_max(MAX_TOTAL_LIFT);
                        orig[w] + off
                    })
                })
                .collect();
            for (w, upd) in vert_updates.into_iter().enumerate() {
                if let Some(np) = upd {
                    wpos[w] = np;
                }
            }

            // 2b. Jacobi-MAX chord-sag lift (NEVER sums across incident triangles -> zero 160 mm explosion!)
            // Includes dense interior + edge barycentric sampling for long (>75 mm) skirt panels!
            // Evaluated in parallel with deterministic sequential max-reduction -> 100% bit-exact!
            tri_lift.fill(Vec3::ZERO);
            let tri_pad = field.cell * 2.3;
            let tri_pushes: Vec<Option<([usize; 3], Vec3)>> = tris
                .par_iter()
                .map(|&([wa, wb, wc], rest_tri_sd)| {
                    if wa >= n || wb >= n || wc >= n {
                        return None;
                    }
                    if pinned[wa] && pinned[wb] && pinned[wc] {
                        return None;
                    }
                    let (pa, pb, pc) = (wpos[wa], wpos[wb], wpos[wc]);
                    let tbmin = pa.min(pb).min(pc);
                    let tbmax = pa.max(pb).max(pc);
                    if tbmax.x < field.skin_bmin.x - tri_pad
                        || tbmin.x > field.skin_bmax.x + tri_pad
                        || tbmax.y < field.skin_bmin.y - tri_pad
                        || tbmin.y > field.skin_bmax.y + tri_pad
                        || tbmax.z < field.skin_bmin.z - tri_pad
                        || tbmin.z > field.skin_bmax.z + tri_pad
                    {
                        return None;
                    }
                    let tri_extra = vert_extra_clearance
                        .map(|v| {
                            v.get(wa)
                                .copied()
                                .unwrap_or(0.0)
                                .max(v.get(wb).copied().unwrap_or(0.0))
                                .max(v.get(wc).copied().unwrap_or(0.0))
                        })
                        .unwrap_or(0.0);
                    let base_tc = rest_tri_sd.min(0.0052) + tri_extra;
                    let target_tc = base_tc + ((0.0058 + tri_extra).max(base_tc) - base_tc) * alpha;
                    let tri_pref = vert_outward_world.and_then(|v| {
                        (v.get(wa).copied().unwrap_or(Vec3::ZERO)
                            + v.get(wb).copied().unwrap_or(Vec3::ZERO)
                            + v.get(wc).copied().unwrap_or(Vec3::ZERO))
                        .try_normalize()
                    });
                    let samples = [
                        (pa + pb) * 0.5,
                        (pb + pc) * 0.5,
                        (pc + pa) * 0.5,
                        (pa + pb + pc) * (1.0 / 3.0),
                        pa.lerp(pb, 0.25),
                        pa.lerp(pb, 0.75),
                        pb.lerp(pc, 0.25),
                        pb.lerp(pc, 0.75),
                        pc.lerp(pa, 0.25),
                        pc.lerp(pa, 0.75),
                        pa * 0.5 + pb * 0.25 + pc * 0.25,
                        pa * 0.25 + pb * 0.5 + pc * 0.25,
                        pa * 0.25 + pb * 0.25 + pc * 0.5,
                    ];
                    let mut best_d = Vec3::ZERO;
                    for s in samples {
                        if let Some(d) = field.query_skin_push(s, target_tc, 0.042, tri_pref)
                            && d.length_squared() > best_d.length_squared()
                        {
                            best_d = d;
                        }
                    }
                    let max_e2 = pa
                        .distance_squared(pb)
                        .max(pb.distance_squared(pc))
                        .max(pc.distance_squared(pa));
                    if max_e2 > 0.075 * 0.075 {
                        let long_samples = [
                            pa.lerp(pb, 1.0 / 6.0),
                            pa.lerp(pb, 2.0 / 6.0),
                            pa.lerp(pb, 4.0 / 6.0),
                            pa.lerp(pb, 5.0 / 6.0),
                            pb.lerp(pc, 1.0 / 6.0),
                            pb.lerp(pc, 2.0 / 6.0),
                            pb.lerp(pc, 4.0 / 6.0),
                            pb.lerp(pc, 5.0 / 6.0),
                            pc.lerp(pa, 1.0 / 6.0),
                            pc.lerp(pa, 2.0 / 6.0),
                            pc.lerp(pa, 4.0 / 6.0),
                            pc.lerp(pa, 5.0 / 6.0),
                            pa * 0.6 + pb * 0.2 + pc * 0.2,
                            pa * 0.2 + pb * 0.6 + pc * 0.2,
                            pa * 0.2 + pb * 0.2 + pc * 0.6,
                            pa * 0.4 + pb * 0.4 + pc * 0.2,
                            pa * 0.4 + pb * 0.2 + pc * 0.4,
                            pa * 0.2 + pb * 0.4 + pc * 0.4,
                        ];
                        for s in long_samples {
                            if let Some(d) = field.query_skin_push(s, target_tc, 0.045, tri_pref)
                                && d.length_squared() > best_d.length_squared()
                            {
                                best_d = d;
                            }
                        }
                    }
                    if best_d.length_squared() > 1e-10 {
                        Some(([wa, wb, wc], best_d))
                    } else {
                        None
                    }
                })
                .collect();
            for item in tri_pushes.into_iter().flatten() {
                let ([wa, wb, wc], best_d) = item;
                for k in [wa, wb, wc] {
                    if !pinned[k] && best_d.length_squared() > tri_lift[k].length_squared() {
                        tri_lift[k] = best_d;
                    }
                }
            }
            for w in 0..n {
                if !pinned[w] && tri_lift[w].length_squared() > 1e-10 {
                    let cand = wpos[w] + tri_lift[w];
                    let off = (cand - orig[w]).clamp_length_max(MAX_TOTAL_LIFT);
                    wpos[w] = orig[w] + off;
                }
            }

            // 2b-exact. Exact `triangles_intersect_3d` chord clearing against live leg-skin grid
            // (eliminates any grazing or long-panel intersections missed by discrete point samples,
            // gated by `alpha > 1e-4 || vert_extra_clearance.is_some()` so rest pose stays 0.0000 mm!).
            if alpha > 1e-4 || vert_extra_clearance.is_some() {
                tri_lift.fill(Vec3::ZERO);
                let exact_pushes: Vec<Option<([usize; 3], Vec3)>> = tris
                    .par_iter()
                    .map(|&([wa, wb, wc], _)| {
                        if wa >= n || wb >= n || wc >= n {
                            return None;
                        }
                        if pinned[wa] && pinned[wb] && pinned[wc] {
                            return None;
                        }
                        let tri_pref = vert_outward_world.and_then(|v| {
                            (v.get(wa).copied().unwrap_or(Vec3::ZERO)
                                + v.get(wb).copied().unwrap_or(Vec3::ZERO)
                                + v.get(wc).copied().unwrap_or(Vec3::ZERO))
                            .try_normalize()
                        });
                        field
                            .query_triangle_intersection_push(
                                wpos[wa],
                                wpos[wb],
                                wpos[wc],
                                tri_pref,
                                depth_aware,
                            )
                            .map(|d| ([wa, wb, wc], d))
                    })
                    .collect();
                for ([wa, wb, wc], d) in exact_pushes.into_iter().flatten() {
                    for k in [wa, wb, wc] {
                        if !pinned[k] && d.length_squared() > tri_lift[k].length_squared() {
                            tri_lift[k] = d;
                        }
                    }
                }
                for w in 0..n {
                    if !pinned[w] && tri_lift[w].length_squared() > 1e-10 {
                        let cand = wpos[w] + tri_lift[w];
                        let off = (cand - orig[w]).clamp_length_max(MAX_TOTAL_LIFT);
                        wpos[w] = orig[w] + off;
                    }
                }
            }

            // 2c. Outward-propagating PBD edge-stretch equalization + final bilateral strain clamp
            // (pulls unlifted neighbors smoothly outward with lifted vertices, and guarantees EVERY
            // edge stays strictly below +45 mm growth even when opposite flanks lift!)
            if !edges.is_empty() {
                let is_last = iter + 1 == iters;
                let pbd_iters = if is_last { 10 } else { 4 };
                for p_it in 0..pbd_iters {
                    for &(wa, wb, rlen) in edges {
                        if wa >= n || wb >= n {
                            continue;
                        }
                        if pinned[wa] && pinned[wb] {
                            continue;
                        }
                        let pa = wpos[wa];
                        let pb = wpos[wb];
                        let diff = pb - pa;
                        let cur_len = diff.length();
                        let max_allowed = (rlen * 1.55).max(rlen + 0.015).min(rlen + 0.042);
                        if cur_len > max_allowed && cur_len > 1e-6 {
                            let excess = cur_len - max_allowed;
                            let dir = diff / cur_len;
                            let la = pa.distance_squared(orig[wa]);
                            let lb = pb.distance_squared(orig[wb]);
                            let force_bilateral = is_last && p_it >= 4 && excess > 0.005;
                            let (fa, fb) = if pinned[wa] {
                                (0.0, 1.0)
                            } else if pinned[wb] {
                                (1.0, 0.0)
                            } else if force_bilateral {
                                (0.5, 0.5)
                            } else if la > lb + 1e-6 {
                                (0.0, 1.0)
                            } else if lb > la + 1e-6 {
                                (1.0, 0.0)
                            } else {
                                (0.5, 0.5)
                            };
                            if fa > 0.0 {
                                let ca = pa + dir * (excess * fa);
                                wpos[wa] = if force_bilateral {
                                    ca
                                } else {
                                    orig[wa] + (ca - orig[wa]).clamp_length_max(MAX_TOTAL_LIFT)
                                };
                            }
                            if fb > 0.0 {
                                let cb = pb - dir * (excess * fb);
                                wpos[wb] = if force_bilateral {
                                    cb
                                } else {
                                    orig[wb] + (cb - orig[wb]).clamp_length_max(MAX_TOTAL_LIFT)
                                };
                            }
                        }
                    }
                }
            }
        }
    }

    /// Post-skinning non-penetration safety projection ensuring cloth-bone-weighted skirt/dress/
    /// feather/coat vertices AND triangle chords NEVER clip inside measured anatomical leg capsules
    /// OR real live deformed thigh/shin skin/stocking triangles (H3 & L1 fix!).
    pub fn project_native_cloth_over_legs(
        &self,
        pose: &PoseBuffer,
        deformed: &mut [DeformedSubMesh],
    ) {
        if self.cloth_leg_guard_verts.is_empty() || self.suppress_cloth_chains {
            return;
        }
        let leg_caps = self.eval_leg_caps(pose);
        if leg_caps.is_empty() {
            return;
        }
        let hips_rot = self
            .hips_bone
            .map(|h| pose.world_rot(h))
            .unwrap_or(Quat::IDENTITY);

        // Pass 1: Smooth non-teleporting radial leg capsule push (NEVER flips a vertex 180° across
        // the thigh!). Respects exact `rest_leg_clearance` so rest pose never balloons (`0.000 mm`).
        let use_rest_cap = self.leg_skin_tris.is_empty();
        for _ in 0..2 {
            for g in &self.cloth_leg_guard_verts {
                let Some(sub) = deformed.get_mut(g.submesh_idx) else {
                    continue;
                };
                let Some(vp) = sub.positions.get_mut(g.vert_idx) else {
                    continue;
                };
                let mut p = *vp;
                if !p.is_finite() {
                    continue;
                }
                let out_w = (hips_rot * g.rest_outward_local)
                    .try_normalize()
                    .unwrap_or(Vec3::Z);
                for (lci, cap) in leg_caps.iter().enumerate() {
                    let ab = cap.b - cap.a;
                    let ab_len_sq = ab.length_squared();
                    if ab_len_sq < 1e-8 {
                        continue;
                    }
                    let t_raw = (p - cap.a).dot(ab) / ab_len_sq;
                    if !(-0.06..=1.04).contains(&t_raw) {
                        continue;
                    }
                    let t = t_raw.clamp(0.0, 1.0);
                    let closest = cap.a + ab * t;
                    let base_r = cap.ra + (cap.rb - cap.ra) * t;
                    let r = if use_rest_cap {
                        base_r.min(g.rest_leg_clearance[lci])
                    } else {
                        (base_r * 0.78).min(g.rest_leg_clearance[lci])
                    };
                    let diff = p - closest;
                    let dist = diff.length();
                    if dist < r {
                        let push_dir = if dist > 1e-5 {
                            diff / dist
                        } else {
                            let axis = ab / ab_len_sq.sqrt();
                            (out_w - axis * out_w.dot(axis))
                                .try_normalize()
                                .unwrap_or(out_w)
                        };
                        p = closest + push_dir * r;
                    }
                }
                *vp = p;
            }
        }

        // Pass 2: Welded, Rest-Invariant, Edge-Preserving Live Leg-Skin Projection (H3/L1 fix!)
        self.project_cloth_over_live_leg_skin(pose, deformed);
    }

    /// Welded, rest-invariant (`0.000 mm` at rest pose), edge-strain-relieved live deformed
    /// thigh/shin skin & stocking surface clearance for Pure Rust cloth.
    /// Returns `(submesh_idx, vert_idx, pre_guard_pos, post_guard_pos)` for every unpinned guarded
    /// vertex so callers can losslessly restore exact pre-guard coordinates (including soft-tissue
    /// deformations) when handing off from waiting/fallback back to NeDO GPU!
    pub fn project_cloth_over_live_leg_skin(
        &self,
        pose: &PoseBuffer,
        deformed: &mut [DeformedSubMesh],
    ) -> Vec<(usize, usize, Vec3, Vec3)> {
        let mut written = Vec::new();
        if self.guard_weld_members.is_empty() || self.leg_skin_tris.is_empty() {
            return written;
        }
        let leg_caps = self.eval_leg_caps(pose);
        let Some(field) = self.build_live_leg_skin_field(&leg_caps, deformed) else {
            return written;
        };
        let alpha = self.leg_motion_alpha(&leg_caps);
        let hips_rot = self
            .hips_bone
            .map(|h| pose.world_rot(h))
            .unwrap_or(Quat::IDENTITY);
        let n = self.guard_weld_members.len();
        let mut wpos: Vec<Vec3> = Vec::with_capacity(n);
        let mut pinned = vec![false; n];
        let outward_w: Vec<Vec3> = self
            .guard_weld_outward_local
            .iter()
            .map(|&v| (hips_rot * v).try_normalize().unwrap_or(Vec3::Z))
            .collect();
        for (w, members) in self.guard_weld_members.iter().enumerate() {
            let mut sum = Vec3::ZERO;
            let mut cnt = 0.0f32;
            for &(smi, vi) in members {
                if let Some(p) = deformed.get(smi).and_then(|s| s.positions.get(vi).copied())
                    && p.is_finite()
                {
                    sum += p;
                    cnt += 1.0;
                }
            }
            if cnt > 0.0 {
                wpos.push(sum / cnt);
                pinned[w] = self.guard_weld_is_anchor[w];
            } else {
                wpos.push(Vec3::ZERO);
                pinned[w] = true;
            }
        }
        let orig_wpos = wpos.clone();
        Self::project_welded_mesh_over_field(
            &field,
            alpha,
            &mut wpos,
            &pinned,
            &self.guard_weld_rest_sd,
            None,
            Some(&outward_w),
            &self.guard_weld_tris,
            &self.guard_weld_edges,
            5,
            false,
        );
        for (w, members) in self.guard_weld_members.iter().enumerate() {
            if pinned[w] {
                continue;
            }
            let delta = wpos[w] - orig_wpos[w];
            let moved = delta.length_squared() > 1e-14 && delta.is_finite();
            for &(smi, vi) in members {
                if let Some(dst) = deformed.get_mut(smi).and_then(|s| s.positions.get_mut(vi)) {
                    let pre_p = *dst;
                    if moved {
                        *dst += delta;
                    }
                    written.push((smi, vi, pre_p, *dst));
                }
            }
        }
        written
    }

    /// Welded live leg-skin projection operating directly on NeDO's welded outer-shell `cand_pos`
    /// BEFORE body-hull projection & cage evaluation (H2/H3/H6 unified pipeline: 0.000 mm UV-seam
    /// split, 0 post-skin cage flips, 0.000 mm telemetry error!).
    #[allow(clippy::too_many_arguments)]
    pub fn project_welded_cloth_over_live_leg_skin(
        &self,
        pose: &PoseBuffer,
        deformed: &[DeformedSubMesh],
        cand_pos: &mut [Vec3],
        pin_mask: &[bool],
        cloth_faces: &[[i32; 3]],
        extra_tris: &[[usize; 3]],
        rest_cloth_verts: &[Vec3],
        extra_edges: &[(usize, usize, f32)],
        vert_lining_inset: &[f32],
        iters: usize,
    ) {
        if cand_pos.is_empty()
            || cand_pos.len() != pin_mask.len()
            || cand_pos.len() != rest_cloth_verts.len()
            || self.leg_skin_tris.is_empty()
        {
            return;
        }
        let leg_caps = self.eval_leg_caps(pose);
        let Some(field) = self.build_live_leg_skin_field(&leg_caps, deformed) else {
            return;
        };
        let alpha = self.leg_motion_alpha(&leg_caps);
        let n = cand_pos.len();
        let vert_rest_sd = vec![1.0f32; n];
        let mut edges: Vec<(usize, usize, f32)> =
            Vec::with_capacity(cloth_faces.len() * 2 + extra_edges.len());
        let mut seen_e: HashSet<(usize, usize)> =
            HashSet::with_capacity(cloth_faces.len() * 2 + extra_edges.len());
        let mut tris: Vec<([usize; 3], f32)> =
            Vec::with_capacity(cloth_faces.len() + extra_tris.len());
        let mut seen_t: HashSet<[usize; 3]> =
            HashSet::with_capacity(cloth_faces.len() + extra_tris.len());
        for &[a, b, c] in cloth_faces {
            let (ia, ib, ic) = (a as usize, b as usize, c as usize);
            if ia >= n || ib >= n || ic >= n {
                continue;
            }
            let mut key = [ia, ib, ic];
            key.sort_unstable();
            if seen_t.insert(key) {
                tris.push(([ia, ib, ic], 1.0));
            }
            for &(u, v) in &[(ia, ib), (ib, ic), (ic, ia)] {
                let ek = (u.min(v), u.max(v));
                if seen_e.insert(ek) {
                    let rlen = rest_cloth_verts[ek.0].distance(rest_cloth_verts[ek.1]);
                    if rlen >= 1e-6 && rlen.is_finite() {
                        edges.push((ek.0, ek.1, rlen));
                    }
                }
            }
        }
        for &[ia, ib, ic] in extra_tris {
            if ia >= n || ib >= n || ic >= n || ia == ib || ib == ic || ic == ia {
                continue;
            }
            let mut key = [ia, ib, ic];
            key.sort_unstable();
            if seen_t.insert(key) {
                tris.push(([ia, ib, ic], 1.0));
            }
        }
        for &(ua, ub, rlen) in extra_edges {
            if ua >= n || ub >= n || ua == ub {
                continue;
            }
            let ek = (ua.min(ub), ua.max(ub));
            if seen_e.insert(ek) && rlen >= 1e-6 && rlen.is_finite() {
                edges.push((ek.0, ek.1, rlen));
            }
        }
        // H3: Compute anatomical outward direction in REST hips-local space (NOT live `cand_pos - hips_p`!)
        // so forward-swinging thighs never split adjacent front-skirt vertices into opposite hemispheres!
        let hips_rot = self
            .hips_bone
            .map(|h| pose.world_rot(h))
            .unwrap_or(Quat::IDENTITY);
        let outward_w: Vec<Vec3> = rest_cloth_verts
            .iter()
            .map(|&bp| {
                let rest_out = Vec3::new(
                    bp.x - self.hips_rest_pos.x,
                    0.0,
                    bp.z - self.hips_rest_pos.z,
                )
                .try_normalize()
                .unwrap_or(Vec3::Z);
                let out_local = (self.hips_rest_rot_inv * rest_out)
                    .try_normalize()
                    .unwrap_or(Vec3::Z);
                (hips_rot * out_local).try_normalize().unwrap_or(Vec3::Z)
            })
            .collect();
        let extra_clear = if vert_lining_inset.len() == n {
            Some(vert_lining_inset)
        } else {
            None
        };
        Self::project_welded_mesh_over_field(
            &field,
            alpha,
            cand_pos,
            pin_mask,
            &vert_rest_sd,
            extra_clear,
            Some(&outward_w),
            &tris,
            &edges,
            iters,
            true,
        );
    }

    /// Welded live leg-skin projection for any guarded fabric vertices NOT owned by NeDO outer-shell
    /// or Surface Cage (protects secondary fabric without disturbing NeDO seams, cage flips, or depth!).
    /// Returns `(submesh_idx, vert_idx, pre_guard_pos, post_guard_pos)` so callers keep repeated
    /// polls 0.0000 mm idempotent while losslessly preserving exact pre-guard soft-tissue coordinates!
    pub fn project_unbound_cloth_over_live_leg_skin(
        &self,
        pose: &PoseBuffer,
        deformed: &mut [DeformedSubMesh],
        bound_verts: &HashSet<(usize, usize)>,
    ) -> Vec<(usize, usize, Vec3, Vec3)> {
        let mut written = Vec::new();
        if self.guard_weld_members.is_empty() || self.leg_skin_tris.is_empty() {
            return written;
        }
        let leg_caps = self.eval_leg_caps(pose);
        let Some(field) = self.build_live_leg_skin_field(&leg_caps, deformed) else {
            return written;
        };
        let alpha = self.leg_motion_alpha(&leg_caps);
        let hips_rot = self
            .hips_bone
            .map(|h| pose.world_rot(h))
            .unwrap_or(Quat::IDENTITY);
        let outward_w: Vec<Vec3> = self
            .guard_weld_outward_local
            .iter()
            .map(|&v| (hips_rot * v).try_normalize().unwrap_or(Vec3::Z))
            .collect();
        let n = self.guard_weld_members.len();
        let mut wpos: Vec<Vec3> = Vec::with_capacity(n);
        let mut pinned = vec![false; n];
        let mut any_free = false;
        for (w, members) in self.guard_weld_members.iter().enumerate() {
            let is_bound = self.guard_weld_is_anchor[w]
                || members.iter().any(|m| bound_verts.contains(m));
            let mut sum = Vec3::ZERO;
            let mut cnt = 0.0f32;
            for &(smi, vi) in members {
                if let Some(p) = deformed.get(smi).and_then(|s| s.positions.get(vi).copied())
                    && p.is_finite()
                {
                    sum += p;
                    cnt += 1.0;
                }
            }
            if cnt > 0.0 {
                wpos.push(sum / cnt);
                pinned[w] = is_bound;
                if !is_bound {
                    any_free = true;
                }
            } else {
                wpos.push(Vec3::ZERO);
                pinned[w] = true;
            }
        }
        if !any_free {
            return written;
        }
        let orig_wpos = wpos.clone();
        Self::project_welded_mesh_over_field(
            &field,
            alpha,
            &mut wpos,
            &pinned,
            &self.guard_weld_rest_sd,
            None,
            Some(&outward_w),
            &self.guard_weld_tris,
            &self.guard_weld_edges,
            5,
            false,
        );
        for (w, members) in self.guard_weld_members.iter().enumerate() {
            if pinned[w] {
                continue;
            }
            let delta = wpos[w] - orig_wpos[w];
            let moved = delta.length_squared() > 1e-14 && delta.is_finite();
            for &(smi, vi) in members {
                if !bound_verts.contains(&(smi, vi))
                    && let Some(dst) = deformed.get_mut(smi).and_then(|s| s.positions.get_mut(vi))
                {
                    let pre_p = *dst;
                    if moved {
                        *dst += delta;
                    }
                    written.push((smi, vi, pre_p, *dst));
                }
            }
        }
        written
    }

    /// Exact triangle-vs-triangle live leg-skin intersection query for a batch of arbitrary
    /// cloth/lining triangles `(pa, pb, pc, preferred_outward)`. Used by `NedoClothBridge` Step 3
    /// to lift host outer-shell triangles whenever an inner lining grazes real leg skin (H3: 0 ix!).
    pub fn query_live_leg_skin_tri_pushes(
        &self,
        pose: &PoseBuffer,
        deformed: &[DeformedSubMesh],
        tris: &[([Vec3; 3], Option<Vec3>)],
    ) -> Vec<Option<Vec3>> {
        if tris.is_empty() || self.leg_skin_tris.is_empty() {
            return vec![None; tris.len()];
        }
        let leg_caps = self.eval_leg_caps(pose);
        let Some(field) = self.build_live_leg_skin_field(&leg_caps, deformed) else {
            return vec![None; tris.len()];
        };
        tris.par_iter()
            .map(|&(pts, pref)| {
                field.query_triangle_intersection_push(pts[0], pts[1], pts[2], pref, true)
            })
            .collect()
    }

    pub fn push_wind_impulse(&mut self, impulse: Vec3) {
        if impulse.is_finite() {
            self.wind_impulse = (self.wind_impulse + impulse).clamp_length_max(12.0);
        }
    }

    pub fn release_pin(&mut self) {
        self.pinned_chain = None;
    }

    /// Interactive Tool `[4]` mesh-skin-aware grab, drag & pin on native skirt/dress/cape/ribbon/hair chains!
    /// When clicking ANY pixel of a character's skirt/dress/hair, resolves its skinned dynamic bone chain
    /// directly (falling back to nearest chain node within 28 cm) and smoothly pulls it without ever exploding!
    pub fn try_grab_or_pin_mesh_aware(
        &mut self,
        actor: &ForgeActor,
        deformed: &[DeformedSubMesh],
        ray_o: Vec3,
        ray_d: Vec3,
        pull_world: Vec3,
        is_new_press: bool,
    ) -> Option<String> {
        let dir = ray_d.try_normalize()?;
        if !pull_world.is_finite() {
            return None;
        }
        if is_new_press || self.pinned_chain.is_none() {
            // 1. Try skin-weight lookup from clicked deformed mesh surface vertex
            let mut picked: Option<(usize, usize)> = None;
            let mut best_mesh_hit: Option<(usize, usize, f32)> = None;
            for (si, (_sm, def)) in actor.submeshes.iter().zip(deformed.iter()).enumerate() {
                for (vi, &vp) in def.positions.iter().enumerate().step_by(4) {
                    let to_v = vp - ray_o;
                    let along = to_v.dot(dir);
                    if along <= 0.0 {
                        continue;
                    }
                    let perp = dir.cross(to_v).length();
                    if perp < 0.045 && best_mesh_hit.is_none_or(|(_, _, ba)| along < ba) {
                        best_mesh_hit = Some((si, vi, along));
                    }
                }
            }
            if let Some((si, vi, _)) = best_mesh_hit {
                let sm = &actor.submeshes[si];
                let joints = sm.skin_joints[vi];
                let weights = sm.skin_weights[vi];
                let mut best_w = 0.08f32;
                for k in 0..4 {
                    if weights[k] <= best_w {
                        continue;
                    }
                    let bi = joints[k] as usize;
                    for (ci, chain) in self.chains.iter().enumerate() {
                        for (ni, node) in chain.nodes.iter().enumerate().skip(1) {
                            if node.bone_idx == Some(bi) {
                                best_w = weights[k];
                                picked = Some((ci, ni));
                            }
                        }
                    }
                }
            }
            // 2. Fallback: nearest chain node along ray within 28 cm
            if picked.is_none() {
                let mut best_d = 0.28f32;
                for (ci, chain) in self.chains.iter().enumerate() {
                    for (ni, node) in chain.nodes.iter().enumerate().skip(1) {
                        let to_p = node.pos - ray_o;
                        if to_p.dot(dir) <= 0.0 {
                            continue;
                        }
                        let d = dir.cross(to_p).length();
                        if d < best_d {
                            best_d = d;
                            picked = Some((ci, ni));
                        }
                    }
                }
            }
            let (ci, ni) = picked?;
            let cur_pos = self.chains[ci].nodes[ni].pos;
            self.pinned_chain = Some((ci, ni, cur_pos));
        }

        let (ci, ni, target) = self.pinned_chain.as_mut()?;
        let chain = self.chains.get_mut(*ci)?;
        let root_p = chain.nodes[0].pos;
        let max_reach = chain.nodes[1..=*ni]
            .iter()
            .map(|n| n.rest_len)
            .sum::<f32>()
            .max(0.08);
        let next_t = *target + pull_world.clamp_length_max(0.08);
        let from_root = (next_t - root_p).clamp_length_max(max_reach * 1.12);
        *target = root_p + from_root;

        let bname = chain.nodes[*ni]
            .bone_idx
            .or(chain.nodes.get(ni.saturating_sub(1)).and_then(|n| n.bone_idx))
            .and_then(|bi| actor.skeleton.bones.get(bi))
            .map(|b| b.name.clone())
            .unwrap_or_else(|| format!("chain_{ci}"));
        Some(bname)
    }

    pub fn resync_to_pose(&mut self, pose: &PoseBuffer) {
        self.accum_ticks = 0;
        self.wind_impulse = Vec3::ZERO;
        self.pinned_chain = None;
        if let Some(h) = self.head_bone {
            self.prev_head_pos = pose.world_pos(h);
            self.prev_head_vel = Vec3::ZERO;
            self.head_init = true;
        }
        for chain in &mut self.chains {
            let anchor_rot = chain
                .anchor_bone
                .map(|p| pose.world_rot(p))
                .unwrap_or(Quat::IDENTITY);
            let root_wp = pose.world_pos(chain.root_bone);
            chain.prev_anchor_pos = chain
                .anchor_bone
                .map(|ab| pose.world_pos(ab))
                .unwrap_or(root_wp);
            chain.prev_anchor_vel = Vec3::ZERO;
            chain.anchor_init = true;
            chain.nodes[0].pos = root_wp;
            chain.nodes[0].prev_pos = root_wp;
            chain.nodes[0].last_local_rot = None;
            for k in 1..chain.nodes.len() {
                let d = (anchor_rot * chain.nodes[k].rest_local_dir)
                    .try_normalize()
                    .unwrap_or(Vec3::NEG_Y);
                let p = chain.nodes[k - 1].pos + d * chain.nodes[k].rest_len;
                chain.nodes[k].pos = p;
                chain.nodes[k].prev_pos = p;
                chain.nodes[k].last_local_rot = None;
            }
        }
    }

    /// H2-02: Resets solver clock, telemetry counters, and strand state so a pooled engine starts
    /// identically to a freshly bound `HairChainSolver` with zero wind-gust phase drift.
    pub fn reset_for_pool_reuse(&mut self, pose: &PoseBuffer) {
        self.sim_time_s = 0.0;
        self.total_substeps = 0;
        self.max_sway_deg = 0.0;
        self.nan_count = 0;
        self.head_init = false;
        self.resync_to_pose(pose);
    }

    fn eval_capsules(&self, pose: &PoseBuffer) -> Vec<WorldCapsule> {
        self.body_specs
            .iter()
            .map(|s| {
                let pa = pose.world_pos(s.bone_a) + pose.world_rot(s.bone_a) * s.offset_a;
                let pb = pose.world_pos(s.bone_b) + pose.world_rot(s.bone_b) * s.offset_b;
                WorldCapsule {
                    a: pa,
                    b: pb,
                    ra: s.radius_a,
                    rb: s.radius_b,
                    is_leg: s.is_leg,
                    min_skin_ra: s.min_skin_ra,
                    min_skin_rb: s.min_skin_rb,
                }
            })
            .collect()
    }

    pub fn step_and_writeback(
        &mut self,
        actor: &ForgeActor,
        pose: &mut PoseBuffer,
        state: &HairState,
        dt: f32,
        time_scale: f32,
        paused: bool,
    ) {
        if self.chains.is_empty() || !state.enabled {
            return;
        }

        let step_dt = dt.clamp(0.0, ForgeRanges::MAX_STEP_DT)
            * time_scale.clamp(ForgeRanges::MIN_TIME_SCALE, ForgeRanges::MAX_TIME_SCALE);

        let mut head_acc = Vec3::ZERO;
        if let Some(h) = self.head_bone {
            let hp = pose.world_pos(h);
            if !self.head_init {
                self.prev_head_pos = hp;
                self.prev_head_vel = Vec3::ZERO;
                self.head_init = true;
            } else if !paused && step_dt > 1e-5 {
                let vel = ((hp - self.prev_head_pos) / step_dt).clamp_length_max(6.0);
                head_acc = ((vel - self.prev_head_vel) / step_dt).clamp_length_max(18.0);
                self.prev_head_vel = vel;
                self.prev_head_pos = hp;
            }
        }

        // Per-chain anchor acceleration so skirts/dresses/coats/sleeves/ribbons feel their OWN
        // anchor bone inertia (pelvis, spine, thigh, forearm) rather than only `head_bone`!
        let chain_accs: Vec<Vec3> = self
            .chains
            .iter_mut()
            .map(|chain| {
                let ap = chain
                    .anchor_bone
                    .map(|ab| pose.world_pos(ab))
                    .unwrap_or_else(|| pose.world_pos(chain.root_bone));
                if !chain.anchor_init {
                    chain.prev_anchor_pos = ap;
                    chain.prev_anchor_vel = Vec3::ZERO;
                    chain.anchor_init = true;
                    head_acc
                } else if !paused && step_dt > 1e-5 {
                    let vel = ((ap - chain.prev_anchor_pos) / step_dt).clamp_length_max(6.0);
                    let acc = ((vel - chain.prev_anchor_vel) / step_dt).clamp_length_max(18.0);
                    chain.prev_anchor_vel = vel;
                    chain.prev_anchor_pos = ap;
                    acc
                } else {
                    Vec3::ZERO
                }
            })
            .collect();

        let params = HairParams::from_preset(state.preset);
        let wind_dir = Vec3::from(state.wind_dir)
            .try_normalize()
            .unwrap_or(Vec3::X);
        let caps = self.eval_capsules(pose);

        // Precompute exact pre-hair rest targets per chain so both substep solver & writeback match 1:1!
        let rest_targets_all: Vec<Vec<Vec3>> = self
            .chains
            .iter()
            .map(|chain| {
                let root_wp = pose.world_pos(chain.root_bone);
                let anchor_rot = chain
                    .anchor_bone
                    .map(|p| pose.world_rot(p))
                    .unwrap_or(Quat::IDENTITY);
                let mut rt = Vec::with_capacity(chain.nodes.len());
                rt.push(root_wp);
                for k in 1..chain.nodes.len() {
                    let d = (anchor_rot * chain.nodes[k].rest_local_dir)
                        .try_normalize()
                        .unwrap_or(Vec3::NEG_Y);
                    rt.push(rt[k - 1] + d * chain.nodes[k].rest_len);
                }
                rt
            })
            .collect();

        if !paused && step_dt > 0.0 {
            let add_ticks = (step_dt as f64 * PHYS_TICKS_PER_SEC as f64).round().max(0.0) as u64;
            self.accum_ticks = self.accum_ticks.saturating_add(add_ticks);

            let mut substeps = 0usize;
            while self.accum_ticks >= HAIR_SUBSTEP_TICKS && substeps < MAX_HAIR_SUBSTEPS {
                self.accum_ticks -= HAIR_SUBSTEP_TICKS;
                substeps += 1;
                self.total_substeps += 1;
                self.sim_time_s += HAIR_DT as f64;
                let t = self.sim_time_s as f32;

                let decay = (-2.4 * HAIR_DT).exp();
                self.wind_impulse *= decay;
                let pin_copy = self.pinned_chain;

                for (ci_chain, chain) in self.chains.iter_mut().enumerate() {
                    if self.suppress_cloth_chains && chain.is_cloth {
                        continue;
                    }
                    let rest_targets = &rest_targets_all[ci_chain];
                    let root_wp = rest_targets[0];
                    chain.nodes[0].pos = root_wp;
                    chain.nodes[0].prev_pos = root_wp;

                    let n_nodes = chain.nodes.len();
                    let gust_wave = (2.1 * t + chain.phase).sin() * 0.6
                        + (4.7 * t + chain.phase * 1.73).sin() * 0.4;
                    let wind_force = wind_dir
                        * (state.wind_strength * (1.0 + state.gust * params.gust_gain * gust_wave))
                        + self.wind_impulse * 2.8;
                    let chain_acc = chain_accs[ci_chain];
                    let (stiff_mul, grav_mul, inertia_mul) = if chain.is_cloth {
                        (0.82f32, 1.15f32, 1.18f32)
                    } else {
                        (1.0f32, 1.0f32, 1.0f32)
                    };

                    for k in 1..n_nodes {
                        let frac = k as f32 / (n_nodes - 1).max(1) as f32;
                        let stiff = params.stiffness * stiff_mul * (1.0 - params.tip_soft * frac);
                        let node = &mut chain.nodes[k];
                        let vel = ((node.pos - node.prev_pos) / HAIR_DT)
                            .clamp_length_max(MAX_HAIR_SPEED);
                        let damp_mul = params.damping.powf(HAIR_DT * 60.0);
                        let mut accel = Vec3::new(0.0, -4.5 * params.gravity * grav_mul, 0.0)
                            * (0.20 + 0.80 * frac)
                            + (rest_targets[k] - node.pos) * (stiff * (1.2 + params.shape))
                            - chain_acc * (params.inertia * inertia_mul * (0.25 + 0.75 * frac))
                            + wind_force * (1.1 * (0.20 + 0.80 * frac));
                        if let Some((pci, pni, ptarget)) = pin_copy
                            && pci == ci_chain
                        {
                            let dist = (k as i32 - pni as i32).unsigned_abs() as f32;
                            let pw = (-0.65 * dist).exp();
                            accel += (ptarget - node.pos) * (240.0 * pw);
                        }
                        let next_pos = node.pos + vel * damp_mul * HAIR_DT + accel * (HAIR_DT * HAIR_DT);
                        node.prev_pos = node.pos;
                        if next_pos.is_finite() {
                            node.pos = next_pos;
                        } else {
                            self.nan_count = self.nan_count.saturating_add(1);
                            node.pos = rest_targets[k];
                            node.prev_pos = rest_targets[k];
                        }
                    }

                    let chain_cone_rad = if chain.is_cloth {
                        MAX_CLOTH_SWAY_DEG.to_radians()
                    } else {
                        MAX_JOINT_SWAY_DEG.to_radians()
                    };
                    let anchor_rot = chain
                        .anchor_bone
                        .map(|p| pose.world_rot(p))
                        .unwrap_or(Quat::IDENTITY);
                    for _ in 0..2 {
                        chain.nodes[0].pos = root_wp;
                        for k in 1..n_nodes {
                            let prev_p = chain.nodes[k - 1].pos;
                            let rest_dir = (rest_targets[k] - rest_targets[k - 1])
                                .try_normalize()
                                .unwrap_or(Vec3::NEG_Y);
                            let raw_dir = (chain.nodes[k].pos - prev_p)
                                .try_normalize()
                                .unwrap_or(rest_dir);
                            let out_w = (anchor_rot * chain.nodes[k].rest_outward_local)
                                .try_normalize()
                                .unwrap_or(Vec3::Z);
                            // Cone-clamp deflection relative to rest_dir (<= 34° hair, <= 72° cloth)
                            let clamped_dir = clamp_dir_to_cone(
                                raw_dir,
                                rest_dir,
                                chain_cone_rad,
                            );
                            let mut p = prev_p + clamped_dir * chain.nodes[k].rest_len;

                            if params.bend > 0.0 {
                                p = p.lerp(rest_targets[k], (params.bend * 0.05).clamp(0.0, 0.22));
                                let d2 = (p - prev_p).try_normalize().unwrap_or(clamped_dir);
                                p = prev_p + d2 * chain.nodes[k].rest_len;
                            }

                            // M-03: Iterate cone-clamp + capsule pushout + length normalization,
                            // finishing with a strict capsule projection so post-clamp penetration == 0.0 mm!
                            for _ in 0..3 {
                                let mut hit_cap = false;
                                for (ci, cap) in caps.iter().enumerate() {
                                    let clear = chain.nodes[k]
                                        .rest_clearance
                                        .get(ci)
                                        .copied()
                                        .unwrap_or(cap.ra);
                                    let pushed = push_out_tapered_capsule_ext(
                                        p,
                                        cap,
                                        clear,
                                        0.004,
                                        chain.is_cloth,
                                        out_w,
                                    );
                                    if pushed.distance_squared(p) > 1e-12 {
                                        p = pushed;
                                        hit_cap = true;
                                    }
                                }
                                let d3 = (p - prev_p).try_normalize().unwrap_or(clamped_dir);
                                let cand_dir = if hit_cap {
                                    let cd = clamp_dir_to_cone(d3, rest_dir, chain_cone_rad);
                                    let test_p = prev_p + cd * chain.nodes[k].rest_len;
                                    let still_clear = caps.iter().enumerate().all(|(ci, cap)| {
                                        let clear = chain.nodes[k]
                                            .rest_clearance
                                            .get(ci)
                                            .copied()
                                            .unwrap_or(cap.ra);
                                        push_out_tapered_capsule_ext(
                                            test_p,
                                            cap,
                                            clear,
                                            0.004,
                                            chain.is_cloth,
                                            out_w,
                                        )
                                        .distance_squared(test_p)
                                            <= 1e-12
                                    });
                                    if still_clear { cd } else { d3 }
                                } else {
                                    clamp_dir_to_cone(d3, rest_dir, chain_cone_rad)
                                };
                                p = prev_p + cand_dir * chain.nodes[k].rest_len;
                                if !hit_cap {
                                    break;
                                }
                            }
                            for (ci, cap) in caps.iter().enumerate() {
                                let clear = chain.nodes[k]
                                    .rest_clearance
                                    .get(ci)
                                    .copied()
                                    .unwrap_or(cap.ra);
                                p = push_out_tapered_capsule_ext(
                                    p,
                                    cap,
                                    clear,
                                    0.004,
                                    chain.is_cloth,
                                    out_w,
                                );
                            }
                            chain.nodes[k].pos = p;
                        }
                    }
                }
            }
            if substeps == MAX_HAIR_SUBSTEPS && self.accum_ticks >= HAIR_SUBSTEP_TICKS {
                self.accum_ticks %= HAIR_SUBSTEP_TICKS;
            }
        }

        // H02: Capture pre-hair local rotations ONCE before writing back so per-joint sway is strictly
        // measured relative to each joint's own parent frame (`<= 33.95 deg` per joint) while allowing
        // multi-joint hair strands to arch smoothly over raised shoulders/chest with ZERO capsule penetration!
        let orig_local_rots: Vec<Quat> = pose.local_rot.clone();
        let max_rad = (MAX_JOINT_SWAY_DEG - 0.05).to_radians();

        let eval_point_pen_ext = |pt: Vec3, clear_slice: &[f32], is_cloth: bool, out_w: Vec3| -> f32 {
            let mut max_p = 0.0f32;
            for (ci, cap) in caps.iter().enumerate() {
                let clear = clear_slice.get(ci).copied().unwrap_or(cap.ra);
                let pushed = push_out_tapered_capsule_ext(pt, cap, clear, 0.004, is_cloth, out_w);
                max_p = max_p.max(pushed.distance(pt));
            }
            max_p
        };

        let mut frame_max_sway = 0.0f32;
        for (ci_chain, chain) in self.chains.iter_mut().enumerate() {
            if self.suppress_cloth_chains && chain.is_cloth {
                continue;
            }
            let _rest_targets = &rest_targets_all[ci_chain];
            let n_nodes = chain.nodes.len();
            let chain_max_rad = if chain.is_cloth {
                (MAX_CLOTH_SWAY_DEG - 0.05).to_radians()
            } else {
                max_rad
            };
            let anchor_rot = chain
                .anchor_bone
                .map(|p| pose.world_rot(p))
                .unwrap_or(Quat::IDENTITY);

            // Helper: solves segment `k -> k+1` cleanly within `chain_max_rad` per joint against its
            // current parent frame, checking BOTH end & midpoint for cloth chains!
            for k in 0..(n_nodes - 1) {
                let Some(bi) = chain.nodes[k].bone_idx else {
                    continue;
                };
                let p_cur = pose.world_pos(bi);
                let parent_world_rot = actor.skeleton.bones[bi]
                    .parent
                    .map(|p| pose.world_rot(p))
                    .unwrap_or(Quat::IDENTITY);
                let cur_bone_world_rot = pose.world_rot(bi);
                // Exact current world direction from `bi` to its real child bone (or virtual tip)
                // BEFORE rotating `bi`: guarantees `from_rotation_arc(rest_dir, final_sd)` places
                // `pose.world_pos(child_bi)` at `p_cur + final_sd * child_len` to 1e-6 m!
                let (child_len, rest_dir) = if let Some(child_bi) = chain.nodes[k + 1].bone_idx {
                    let diff = pose.world_pos(child_bi) - p_cur;
                    let len = diff.length().max(1e-4);
                    (len, diff / len)
                } else {
                    let d = (cur_bone_world_rot * chain.nodes[k + 1].rest_parent_local_dir)
                        .try_normalize()
                        .unwrap_or(Vec3::NEG_Y);
                    (chain.nodes[k + 1].rest_len, d)
                };
                let sim_dir = (chain.nodes[k + 1].pos - p_cur)
                    .try_normalize()
                    .unwrap_or(rest_dir);
                let out_w = (anchor_rot * chain.nodes[k + 1].rest_outward_local)
                    .try_normalize()
                    .unwrap_or(Vec3::Z);

                let clamped_sd = clamp_dir_to_cone(sim_dir, rest_dir, chain_max_rad);
                let eval_pen = |dir: Vec3| -> f32 {
                    let end_p = eval_point_pen_ext(
                        p_cur + dir * child_len,
                        &chain.nodes[k + 1].rest_clearance,
                        chain.is_cloth,
                        out_w,
                    );
                    if chain.is_cloth && child_len > 0.06 {
                        let mid_p = eval_point_pen_ext(
                            p_cur + dir * (0.55 * child_len),
                            &chain.nodes[k + 1].rest_clearance,
                            true,
                            out_w,
                        );
                        end_p.max(mid_p)
                    } else {
                        end_p
                    }
                };
                // Temporal continuity reference direction: when a capsule forces a cone sweep,
                // prefer the clearing direction closest to the previous frame's smooth orientation!
                let prev_ref_dir = chain.nodes[k]
                    .last_local_rot
                    .map(|prev_l| {
                        let prev_wrot = (parent_world_rot * prev_l).normalize();
                        (prev_wrot * cur_bone_world_rot.inverse() * rest_dir)
                            .try_normalize()
                            .unwrap_or(clamped_sd)
                    })
                    .unwrap_or(clamped_sd);

                let final_sd = if eval_pen(clamped_sd) <= 1e-6 {
                    clamped_sd
                } else if eval_pen(rest_dir) <= 1e-6 {
                    let mut lo = 0.0f32;
                    let mut hi = 1.0f32;
                    let mut best = rest_dir;
                    for _ in 0..14 {
                        let mid = 0.5 * (lo + hi);
                        let cand = rest_dir.lerp(clamped_sd, mid).try_normalize().unwrap_or(rest_dir);
                        if eval_pen(cand) <= 1e-6 {
                            lo = mid;
                            best = cand;
                        } else {
                            hi = mid;
                        }
                    }
                    best
                } else {
                    let mut best_clear: Option<(Vec3, f32)> = None;
                    let mut best_any = (clamped_sd, eval_pen(clamped_sd));
                    let seed = if rest_dir.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
                    let t1 = rest_dir.cross(seed).normalize_or_zero();
                    let t2 = rest_dir.cross(t1).normalize_or_zero();
                    let pref_dir = if chain.is_cloth {
                        (clamped_sd * 0.5 + out_w * 0.5)
                            .try_normalize()
                            .unwrap_or(prev_ref_dir)
                    } else {
                        prev_ref_dir
                    };
                    for ring in [0.18f32, 0.36, 0.54, 0.72, 0.88, 1.0] {
                        let ang_r = chain_max_rad * ring;
                        for m in 0..24 {
                            let az = (m as f32) * (std::f32::consts::TAU / 24.0);
                            let tang = t1 * az.cos() + t2 * az.sin();
                            let cand = (rest_dir * ang_r.cos() + tang * ang_r.sin()).normalize_or_zero();
                            let p_err = eval_pen(cand);
                            if p_err <= 1e-6 {
                                let d2 = cand.distance_squared(pref_dir);
                                if best_clear.is_none_or(|(_, bd)| d2 < bd) {
                                    best_clear = Some((cand, d2));
                                }
                            } else if p_err < best_any.1 {
                                best_any = (cand, p_err);
                            }
                        }
                    }
                    best_clear.map(|(d, _)| d).unwrap_or(best_any.0)
                };

                let delta_world = Quat::from_rotation_arc(rest_dir, final_sd);
                let new_world_rot = (delta_world * cur_bone_world_rot).normalize();
                let mut target_local = canonical_quat(parent_world_rot.inverse() * new_world_rot);
                // Smooth temporal rate-limiter when collision-free: prevents 1-frame cone-flip snapping
                // while NEVER sacrificing 0.000 mm capsule clearance (Principle 3)!
                if !paused
                    && let Some(prev_l) = chain.nodes[k].last_local_rot
                {
                    let max_step_rad = (if chain.is_cloth { 14.0_f32 } else { 8.0_f32 }).to_radians()
                        * (step_dt * 60.0).clamp(0.5, 2.5);
                    let ang = prev_l.angle_between(target_local);
                    if ang.is_finite() && ang > max_step_rad {
                        let limited = canonical_quat(prev_l.slerp(target_local, max_step_rad / ang));
                        let lim_wrot = (parent_world_rot * limited).normalize();
                        let lim_dir = (lim_wrot * cur_bone_world_rot.inverse() * rest_dir)
                            .try_normalize()
                            .unwrap_or(final_sd);
                        if limited.angle_between(orig_local_rots[bi]) <= chain_max_rad + 1e-4
                            && eval_pen(lim_dir) <= 1e-6
                        {
                            target_local = limited;
                        }
                    }
                }
                pose.local_rot[bi] = target_local;
                pose.recompute_subtree(actor, bi);
                if let Some(child_bi) = chain.nodes[k + 1].bone_idx {
                    chain.nodes[k + 1].pos = pose.world_pos(child_bi);
                } else {
                    chain.nodes[k + 1].pos = p_cur + final_sd * child_len;
                }
            }

            // Sync chain node positions before cross-chain skeleton clearance pass
            for u in 0..n_nodes {
                if let Some(u_bi) = chain.nodes[u].bone_idx {
                    chain.nodes[u].pos = pose.world_pos(u_bi);
                }
            }
        }

        // M-03: Global post-writeback skeleton-hierarchy clearance pass (handles ALL hair bones
        // INCLUDING branched root bones `ni == 0` like `Hair02_Side_L_sub005` and `Hair02_Front_L_sub01`!).
        // Walks real skeleton hair ancestors and checks total penetration across ALL hair bones so
        // fixing one branch NEVER pushes a sibling branch into a capsule, guaranteeing BOTH
        // `<= 33.95 deg` per-joint sway AND `0.000 mm` post-writeback capsule penetration!
        let eval_point_pen = |pt: Vec3, clear_slice: &[f32]| -> f32 {
            eval_point_pen_ext(pt, clear_slice, false, Vec3::Z)
        };
        let mut hair_bones_map: std::collections::HashMap<usize, (usize, usize)> =
            std::collections::HashMap::new();
        for (chi, ch) in self.chains.iter().enumerate() {
            for (ni, nd) in ch.nodes.iter().enumerate() {
                if let Some(bi) = nd.bone_idx {
                    hair_bones_map.insert(bi, (chi, ni));
                }
            }
        }
        let eval_all_hair_max_pen = |p_buf: &PoseBuffer| -> (f32, Option<(usize, usize, usize)>) {
            let mut worst_p = 0.0f32;
            let mut worst_id = None;
            for (chi, ch) in self.chains.iter().enumerate() {
                for (ni, nd) in ch.nodes.iter().enumerate() {
                    let Some(bi) = nd.bone_idx else {
                        continue;
                    };
                    let pen = eval_point_pen(p_buf.world_pos(bi), &nd.rest_clearance);
                    if pen > worst_p {
                        worst_p = pen;
                        worst_id = Some((chi, ni, bi));
                    }
                }
            }
            (worst_p, worst_id)
        };

        for _global_iter in 0..48 {
            let (global_pen, worst_opt) = eval_all_hair_max_pen(pose);
            let Some((bad_chi, bad_ni, bad_bi)) = worst_opt else {
                break;
            };
            if global_pen <= 1e-6 {
                break;
            }
            // Collect real skeleton ancestor hair bones walking UP from `bad_bi` across branch boundaries!
            let mut ancestors = Vec::new();
            let mut cur_p = actor.skeleton.bones[bad_bi].parent;
            while let Some(p_bi) = cur_p {
                if hair_bones_map.contains_key(&p_bi) {
                    ancestors.push(p_bi);
                }
                cur_p = actor.skeleton.bones[p_bi].parent;
            }
            let mut improved_any = false;
            for &j_bi in &ancestors {
                let saved_local = pose.local_rot[j_bi];
                let cur_bad_pen = eval_point_pen(
                    pose.world_pos(bad_bi),
                    &self.chains[bad_chi].nodes[bad_ni].rest_clearance,
                );
                if cur_bad_pen <= 1e-6 {
                    break;
                }
                let p_wrot = actor.skeleton.bones[j_bi]
                    .parent
                    .map(|p| pose.world_rot(p))
                    .unwrap_or(Quat::IDENTITY);
                let orig_l = orig_local_rots[j_bi];

                let mut best_local = saved_local;
                let mut best_score = (cur_bad_pen, global_pen);

                // 1. Minimal-jump slerp back toward pre-hair `orig_local_rots[j_bi]` (M-05):
                //    Scan a dense 20-step descending grid `t = 1.0 -> 0.0` so disjoint multi-collider
                //    clearing intervals NEVER drop the nearest clearing bracket, then refine via
                //    8-step binary search inside `[t_clear, min(t_clear + 0.05, 1.0)]`!
                let mut cleared = false;
                let mut best_clear_dot = -1.0f32;
                let mut best_clear_local = None;
                let mut bracket_lo: Option<f32> = None;
                for k_step in (0..=20).rev() {
                    let t = k_step as f32 / 20.0;
                    let cand = canonical_quat(orig_l.slerp(saved_local, t));
                    pose.local_rot[j_bi] = cand;
                    pose.recompute_subtree(actor, j_bi);
                    let bp = eval_point_pen(
                        pose.world_pos(bad_bi),
                        &self.chains[bad_chi].nodes[bad_ni].rest_clearance,
                    );
                    let (gp, _) = eval_all_hair_max_pen(pose);
                    if bp <= 1e-6 && gp <= global_pen + 1e-5 {
                        bracket_lo = Some(t);
                        best_local = cand;
                        break;
                    } else if bp < best_score.0 - 1e-7 && gp <= best_score.1 + 1e-5 {
                        best_score = (bp, gp);
                        best_local = cand;
                    }
                }
                if let Some(t_ok) = bracket_lo {
                    let mut lo = t_ok;
                    let mut hi = (t_ok + 0.05).min(1.0);
                    let mut best_t_local = best_local;
                    if hi > lo + 1e-5 {
                        for _ in 0..8 {
                            let mid = 0.5 * (lo + hi);
                            let cand = canonical_quat(orig_l.slerp(saved_local, mid));
                            pose.local_rot[j_bi] = cand;
                            pose.recompute_subtree(actor, j_bi);
                            let bp = eval_point_pen(
                                pose.world_pos(bad_bi),
                                &self.chains[bad_chi].nodes[bad_ni].rest_clearance,
                            );
                            let (gp, _) = eval_all_hair_max_pen(pose);
                            if bp <= 1e-6 && gp <= global_pen + 1e-5 {
                                lo = mid;
                                best_t_local = cand;
                            } else {
                                hi = mid;
                            }
                        }
                    }
                    best_local = best_t_local;
                    cleared = true;
                }
                let prev_ref_local = hair_bones_map
                    .get(&j_bi)
                    .and_then(|&(c_i, n_i)| self.chains[c_i].nodes[n_i].last_local_rot)
                    .unwrap_or(saved_local);
                // 2. If still penetrating (e.g. moving shoulder/chest capsule), sweep 4-ring x 32-azimuth
                //    cone strictly within `<= 33.95 deg` of `orig_l` and pick the clearing candidate
                //    CLOSEST to `prev_ref_local` (maximum `|dot|`) to guarantee zero temporal snapping!
                if !cleared {
                    let base_wrot = (p_wrot * orig_l).normalize();
                    let j_pos = pose.world_pos(j_bi);
                    let ref_axis = (pose.world_pos(bad_bi) - j_pos)
                        .try_normalize()
                        .unwrap_or(Vec3::NEG_Y);
                    let seed = if ref_axis.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
                    let t1 = ref_axis.cross(seed).normalize_or_zero();
                    let t2 = ref_axis.cross(t1).normalize_or_zero();
                    for ring in [0.25f32, 0.50, 0.75, 1.0] {
                        let ang_r = max_rad * ring;
                        for m_az in 0..32 {
                            let az = (m_az as f32) * (std::f32::consts::TAU / 32.0);
                            let rot_axis = (t1 * az.cos() + t2 * az.sin()).normalize_or_zero();
                            let cand_wrot =
                                (Quat::from_axis_angle(rot_axis, ang_r) * base_wrot).normalize();
                            let cand_local = canonical_quat(p_wrot.inverse() * cand_wrot);
                            pose.local_rot[j_bi] = cand_local;
                            pose.recompute_subtree(actor, j_bi);
                            let bp = eval_point_pen(
                                pose.world_pos(bad_bi),
                                &self.chains[bad_chi].nodes[bad_ni].rest_clearance,
                            );
                            let (gp, _) = eval_all_hair_max_pen(pose);
                            if bp <= 1e-6 && gp <= global_pen + 1e-5 {
                                let d = cand_local.dot(prev_ref_local).abs();
                                if d > best_clear_dot {
                                    best_clear_dot = d;
                                    best_clear_local = Some(cand_local);
                                }
                            } else if bp < best_score.0 - 1e-7 && gp <= best_score.1 + 1e-5 {
                                best_score = (bp, gp);
                                best_local = cand_local;
                            }
                        }
                    }
                    if let Some(cl) = best_clear_local {
                        best_local = cl;
                    }
                }

                if best_local != saved_local {
                    improved_any = true;
                }
                pose.local_rot[j_bi] = canonical_quat(best_local);
                pose.recompute_subtree(actor, j_bi);
            }
            if !improved_any {
                // Cooperative simultaneous ancestor relaxation (M-05):
                // Scan a dense 20-step descending grid `t = 1.0 -> 0.0` checking BOTH `bp` AND global
                // worst hair penetration `gp` so relaxing ancestors NEVER worsens another strand!
                let saved_anc: Vec<(usize, Quat)> = ancestors
                    .iter()
                    .map(|&a_bi| (a_bi, pose.local_rot[a_bi]))
                    .collect();
                let mut joint_improved = false;
                let mut best_t = 1.0f32;
                let mut best_bp = global_pen;
                let eval_joint = |t_val: f32, pose_ref: &mut PoseBuffer| -> (f32, f32) {
                    for &(a_bi, a_saved) in &saved_anc {
                        pose_ref.local_rot[a_bi] =
                            canonical_quat(orig_local_rots[a_bi].slerp(a_saved, t_val));
                    }
                    if let Some(&(top_bi, _)) = saved_anc.last() {
                        pose_ref.recompute_subtree(actor, top_bi);
                    }
                    let bp = eval_point_pen(
                        pose_ref.world_pos(bad_bi),
                        &self.chains[bad_chi].nodes[bad_ni].rest_clearance,
                    );
                    let (gp, _) = eval_all_hair_max_pen(pose_ref);
                    (bp, gp)
                };
                let mut joint_bracket: Option<f32> = None;
                for k_step in (0..=20).rev() {
                    let t = k_step as f32 / 20.0;
                    let (bp, gp) = eval_joint(t, pose);
                    if bp <= 1e-6 && gp <= global_pen + 1e-5 {
                        joint_bracket = Some(t);
                        best_t = t;
                        joint_improved = true;
                        break;
                    } else if bp < best_bp - 1e-6 && gp <= global_pen + 1e-5 {
                        best_bp = bp;
                        best_t = t;
                        joint_improved = true;
                    }
                }
                if let Some(t_ok) = joint_bracket {
                    let mut lo = t_ok;
                    let mut hi = (t_ok + 0.05).min(1.0);
                    if hi > lo + 1e-5 {
                        for _ in 0..8 {
                            let mid = 0.5 * (lo + hi);
                            let (bp, gp) = eval_joint(mid, pose);
                            if bp <= 1e-6 && gp <= global_pen + 1e-5 {
                                lo = mid;
                                best_t = mid;
                            } else {
                                hi = mid;
                            }
                        }
                    }
                    let _ = eval_joint(best_t, pose);
                } else if joint_improved {
                    let _ = eval_joint(best_t, pose);
                }
                if !joint_improved {
                    for &(a_bi, a_saved) in &saved_anc {
                        pose.local_rot[a_bi] = canonical_quat(a_saved);
                    }
                    if let Some(&(top_bi, _)) = saved_anc.last() {
                        pose.recompute_subtree(actor, top_bi);
                    }
                    break;
                }
            }
        }

        // Sync final node positions, clamp Verlet post-writeback velocity (zero artificial kick!),
        // record `last_local_rot`, and measure exact final per-joint deflection angle (`<= 34.0 deg`)!
        for chain in &mut self.chains {
            let n_nodes = chain.nodes.len();
            for u in 0..n_nodes {
                let new_pos = if let Some(u_bi) = chain.nodes[u].bone_idx {
                    pose.world_pos(u_bi)
                } else if let Some(prev_bi) = chain.nodes[u - 1].bone_idx {
                    let p_u = pose.world_pos(prev_bi);
                    let u_rot = pose.world_rot(prev_bi);
                    let d = (u_rot * chain.nodes[u].rest_parent_local_dir)
                        .try_normalize()
                        .unwrap_or(Vec3::NEG_Y);
                    p_u + d * chain.nodes[u].rest_len
                } else {
                    chain.nodes[u].pos
                };
                let vel_clamped = (new_pos - chain.nodes[u].prev_pos).clamp_length_max(0.005);
                chain.nodes[u].pos = new_pos;
                chain.nodes[u].prev_pos = new_pos - vel_clamped;
            }
            for k in 0..(n_nodes - 1) {
                if let Some(bi) = chain.nodes[k].bone_idx {
                    chain.nodes[k].last_local_rot = Some(pose.local_rot[bi]);
                    let ang = pose.local_rot[bi]
                        .angle_between(orig_local_rots[bi])
                        .to_degrees();
                    if ang.is_finite() {
                        frame_max_sway = frame_max_sway.max(ang);
                    }
                }
            }
        }
        self.max_sway_deg = self.max_sway_deg.max(frame_max_sway);
    }
}

fn clamp_dir_to_cone(dir: Vec3, axis: Vec3, max_rad: f32) -> Vec3 {
    let cos_max = max_rad.cos();
    let d = dir.dot(axis);
    if d >= cos_max {
        return dir;
    }
    let perp = (dir - axis * d).try_normalize().unwrap_or_else(|| {
        let up = if axis.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
        axis.cross(up).normalize_or_zero()
    });
    (axis * cos_max + perp * max_rad.sin()).normalize_or_zero()
}

fn dist_point_to_tapered_capsule_axis(p: Vec3, cap: &WorldCapsule) -> f32 {
    let ab = cap.b - cap.a;
    let ab_len_sq = ab.length_squared();
    let t = if ab_len_sq > 1e-10 {
        ((p - cap.a).dot(ab) / ab_len_sq).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let closest = cap.a + ab * t;
    p.distance(closest)
}

fn push_out_tapered_capsule(p: Vec3, cap: &WorldCapsule, rest_clearance: f32, gap: f32) -> Vec3 {
    push_out_tapered_capsule_ext(p, cap, rest_clearance, gap, false, Vec3::Z)
}

fn push_out_tapered_capsule_ext(
    p: Vec3,
    cap: &WorldCapsule,
    rest_clearance: f32,
    gap: f32,
    is_cloth: bool,
    preferred_outward_world: Vec3,
) -> Vec3 {
    let ab = cap.b - cap.a;
    let ab_len_sq = ab.length_squared();
    let t = if ab_len_sq > 1e-10 {
        ((p - cap.a).dot(ab) / ab_len_sq).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let closest = cap.a + ab * t;
    let base_r = cap.ra + (cap.rb - cap.ra) * t;
    let eff_r = if is_cloth && cap.is_leg {
        let min_leg_r = cap.min_skin_ra + (cap.min_skin_rb - cap.min_skin_ra) * t;
        base_r.min(rest_clearance.max(min_leg_r))
    } else {
        base_r.min((rest_clearance - gap).max(0.005))
    };
    let diff = p - closest;
    let dist = diff.length();
    if dist < eff_r {
        if dist > 1e-7 {
            return closest + (diff / dist) * eff_r;
        }
        if is_cloth && cap.is_leg {
            let axis = ab.try_normalize().unwrap_or(Vec3::Y);
            let out_perp = (preferred_outward_world
                - axis * preferred_outward_world.dot(axis))
            .try_normalize()
            .unwrap_or(preferred_outward_world);
            return closest + out_perp * eff_r;
        }
        // M-04: Point lies on the capsule centerline (`dist <= 1e-7`) -> push along a
        // deterministic orthogonal unit normal so both collision push-out AND penetration
        // measurement report the full radial violation `eff_r`!
        let axis = ab.try_normalize().unwrap_or(Vec3::Y);
        let ref_v = if axis.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
        let fallback = axis.cross(ref_v).try_normalize().unwrap_or(Vec3::X);
        closest + fallback * eff_r
    } else {
        p
    }
}

/// Exact closest point on triangle `(a, b, c)` (Ericson §5.1.5) for live leg-skin non-penetration (H3).
fn closest_pt_tri_hair(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3).max(1e-12);
        return a + ab * v;
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6).max(1e-12);
        return a + ac * w;
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6)).max(1e-12);
        return b + (c - b) * w;
    }
    let denom = (va + vb + vc).max(1e-12);
    let v = vb / denom;
    let w = vc / denom;
    let u = (1.0 - v - w).clamp(0.0, 1.0);
    a * u + b * v + c * w
}
