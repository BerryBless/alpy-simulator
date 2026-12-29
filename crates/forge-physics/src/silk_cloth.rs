use crate::pose::{DeformedSubMesh, PoseBuffer};
use crate::skin_collider::{BodySkinMeshCollider, GpuSkinDeformParams};
use crate::soft_tissue::PHYS_TICKS_PER_SEC;
use forge_assets::ForgeActor;
use forge_core::{ClothState, ForgeRanges, HairState, TextileKind};
use glam::{Quat, Vec2, Vec3, Vec4};
use std::collections::HashSet;
use std::f32::consts::PI;

/// Exact 120 Hz integer substep tick (`720_000 / 120 = 6_000` ticks).
pub const CLOTH_SUBSTEP_TICKS: u64 = PHYS_TICKS_PER_SEC / 120;
const CLOTH_DT: f32 = 1.0 / 120.0;
const MAX_CLOTH_SUBSTEPS: usize = 20;
const XPBD_PASSES: usize = 8;

/// Shared dynamic mesh descriptor streamed by Phase 2 solvers (`SilkClothSolver`, `NylonSnagSolver`)
/// straight into `ForgeRenderer`!
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum DynamicSurfaceKind {
    SilkJacquard = 5,
    ChantillyLace = 8,
    VelvetGarter = 9,
    NylonStocking = 10,
}

#[derive(Debug, Clone)]
pub struct DynamicRenderSurface {
    pub name: String,
    pub kind: DynamicSurfaceKind,
    pub base_color: [f32; 4],
    pub roughness: f32,
    pub metallic: f32,
    pub double_sided: bool,
    pub alpha_blend: bool,
    /// H-04: Topological leg ownership (`0.0 = non-leg`, `1.0 = left leg`, `2.0 = right leg`)
    /// propagated directly into `CharacterVertex.leg_id` for pose-invariant GPU skin-dent isolation!
    pub leg_id: f32,
    pub positions: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    pub tangents: Vec<Vec4>,
    pub uvs: Vec<Vec2>,
    pub indices: Vec<u32>,
}

#[derive(Debug, Clone, Copy)]
struct FibreParams {
    stretch_alpha: f32,
    bend_alpha: f32,
    damping: f32,
    friction: f32,
    base_color: [f32; 4],
    roughness: f32,
}

impl FibreParams {
    fn from_textile(t: TextileKind) -> Self {
        match t {
            TextileKind::Jacquard => Self {
                stretch_alpha: 1.0e-7,
                bend_alpha: 1.2e-4,
                damping: 0.990,
                friction: 0.24,
                base_color: [0.38, 0.035, 0.075, 1.0], // Deep Wine-Crimson Atelier Silk
                roughness: 0.24,
            },
            TextileKind::Chantilly => Self {
                stretch_alpha: 3.0e-7,
                bend_alpha: 4.5e-4,
                damping: 0.986,
                friction: 0.18,
                base_color: [0.09, 0.08, 0.12, 0.90], // Midnight Chantilly Lace
                roughness: 0.44,
            },
            TextileKind::Velvet => Self {
                stretch_alpha: 1.8e-7,
                bend_alpha: 6.0e-5,
                damping: 0.978,
                friction: 0.42,
                base_color: [0.14, 0.045, 0.22, 1.0], // Royal Plum Velvet
                roughness: 0.60,
            },
        }
    }
}

/// Exact `Relax.cpp` constraint descriptor:
/// `kind`: 0 = stretch, 1 = shear (`alpha * 6`), 2 = bend (`bend_alpha`), 3 = unilateral tether (`alpha * 3`).
#[derive(Debug, Clone, Copy)]
struct XpbdConstraint {
    a: u32,
    b: u32,
    rest: f32,
    kind: u8,
}

#[derive(Debug, Clone, Copy)]
struct TaperedCapsule {
    a: Vec3,
    b: Vec3,
    ra: f32,
    rb: f32,
}

#[derive(Debug, Clone)]
struct SilkPanel {
    name: String,
    kind: DynamicSurfaceKind,
    cols: usize,
    rows: usize,
    pos: Vec<Vec3>,
    prev: Vec<Vec3>,
    inv_mass: Vec<f32>,
    anchor_local: Vec<Vec3>,
    uvs: Vec<Vec2>,
    indices: Vec<u32>,
    constraints: Vec<XpbdConstraint>,
    /// M06: Per-constraint XPBD Lagrange multipliers (`lambda`) reset per substep for iteration-independent stiffness!
    lambdas: Vec<f32>,
}

/// Stage 36 Modifier: 120 Hz Serial Gauss-Seidel XPBD Silk Drape + Chantilly Lace + Thigh Garter
/// (faithful Rust port of `silk-cloth-garter-sim-unity/Relax.cpp`, `Dynamics.cs`, `DressForm.cs`).
pub struct SilkClothSolver {
    hips_bone: Option<usize>,
    l_thigh_bone: Option<usize>,
    r_thigh_bone: Option<usize>,
    l_shin_bone: Option<usize>,
    r_shin_bone: Option<usize>,
    l_foot_bone: Option<usize>,
    r_foot_bone: Option<usize>,
    spine_bone: Option<usize>,
    /// Torso/pelvis/leg bone set (excludes swinging arms/hands so Jogging hand-swing never yanks cloth edges!)
    body_core_bones: HashSet<usize>,

    waist_radius_x: f32,
    waist_radius_z: f32,
    hip_radius_x: f32,
    hip_radius_z: f32,
    skirt_length: f32,
    garter_radius: f32,
    rest_hips_rot: Quat,
    /// Measured 360-degree per-angle waist skin contour around `hips_p + (waist_cx, 0.045, waist_cz)`
    /// so waistband & top skirt row hug actual skin within ~1.2 mm instead of floating as a wide ellipse!
    waist_profile: Vec<f32>,
    waist_center_offset: Vec2,
    /// Measured per-angle thigh skin radius profile at garter height (un-inflated exact skin surface)
    /// + local `(fwd, right)` cross-section centroid offset so the garter seats flush INSIDE the skin groove!
    garter_profile: Vec<f32>,
    garter_center_offset: Vec2,

    panels: Vec<SilkPanel>,
    garter_surface: DynamicRenderSurface,
    pinned_panel_vert: Option<(usize, usize, Vec3)>,
    last_pin_resolved: Option<(Vec3, usize, usize)>,
    wind_impulse: Vec3,

    accum_ticks: u64,
    sim_time_s: f64,
    pub total_substeps: u64,
    pub live_stretch_pct: f32,
    pub live_penetration_mm: f32,
    pub max_stretch_pct: f32,
    pub max_penetration_mm: f32,
    pub garter_indent_mm: f32,
    pub garter_ring_center: Vec3,
    pub garter_ring_axis: Vec3,
    pub garter_ring_active: bool,
    pub nan_count: u32,
}

impl Default for SilkClothSolver {
    fn default() -> Self {
        Self {
            hips_bone: None,
            l_thigh_bone: None,
            r_thigh_bone: None,
            l_shin_bone: None,
            r_shin_bone: None,
            l_foot_bone: None,
            r_foot_bone: None,
            spine_bone: None,
            body_core_bones: HashSet::new(),
            waist_radius_x: 0.158,
            waist_radius_z: 0.128,
            hip_radius_x: 0.205,
            hip_radius_z: 0.160,
            skirt_length: 0.44,
            garter_radius: 0.088,
            rest_hips_rot: Quat::IDENTITY,
            waist_profile: vec![0.132; 37],
            waist_center_offset: Vec2::ZERO,
            garter_profile: vec![0.084; 29],
            garter_center_offset: Vec2::ZERO,
            panels: Vec::new(),
            garter_surface: DynamicRenderSurface {
                name: "SilkGarterBand".into(),
                kind: DynamicSurfaceKind::VelvetGarter,
                base_color: [0.11, 0.04, 0.08, 1.0],
                roughness: 0.40,
                metallic: 0.16,
                double_sided: true,
                alpha_blend: false,
                leg_id: 0.0,
                positions: Vec::new(),
                normals: Vec::new(),
                tangents: Vec::new(),
                uvs: Vec::new(),
                indices: Vec::new(),
            },
            pinned_panel_vert: None,
            last_pin_resolved: None,
            wind_impulse: Vec3::ZERO,
            accum_ticks: 0,
            sim_time_s: 0.0,
            total_substeps: 0,
            live_stretch_pct: 0.0,
            live_penetration_mm: 0.0,
            max_stretch_pct: 0.0,
            max_penetration_mm: 0.0,
            garter_indent_mm: 0.0,
            garter_ring_center: Vec3::ZERO,
            garter_ring_axis: Vec3::NEG_Y,
            garter_ring_active: false,
            nan_count: 0,
        }
    }
}

impl SilkClothSolver {
    pub fn total_vertex_count(&self) -> usize {
        self.panels.iter().map(|p| p.pos.len()).sum::<usize>() + self.garter_surface.positions.len()
    }

    pub fn active_pin_world(&self) -> Option<(Vec3, Vec3)> {
        let (pi, vi, target) = self.pinned_panel_vert?;
        let p = self.panels.get(pi)?.pos.get(vi).copied()?;
        Some((p, target))
    }

    pub fn bind(&mut self, actor: &ForgeActor, pose: &PoseBuffer, deformed: &[DeformedSubMesh]) {
        *self = Self::default();
        let skel = &actor.skeleton;
        let rig = crate::rig_resolver::UniversalRigMap::resolve(actor);
        self.hips_bone = rig.hips;
        self.spine_bone = rig.spine.or(rig.chest);
        self.l_thigh_bone = rig.l_thigh;
        self.r_thigh_bone = rig.r_thigh;
        self.l_shin_bone = rig.l_shin;
        self.r_shin_bone = rig.r_shin;
        self.l_foot_bone = rig.l_foot;
        self.r_foot_bone = rig.r_foot;
        if let Some(hi) = self.hips_bone {
            self.rest_hips_rot = pose.world_rot(hi);
        }

        // Measure actual waist/hip envelope STRICTLY from pelvis/spine/thigh weighted body vertices
        // (excludes hanging forearms/hands so the waistband hugs the exact waist contour with zero gap!)
        let (hips_p, _) = self.hips_frame(pose);
        let height = actor.height().clamp(1.0, 2.2);
        let scale = height / 1.62;
        let is_torso_or_hip = |bi: usize| -> bool {
            let n = skel.bones[bi].name.to_ascii_lowercase();
            n.contains("hip")
                || n.contains("pelvis")
                || n.contains("spine")
                || n.contains("waist")
                || n.contains("belly")
                || n.contains("butt")
                || n.contains("glute")
                || n.contains("thigh")
                || n.contains("upperleg")
                || n.contains("shin")
                || n.contains("lowerleg")
                || n.contains("knee")
                || n.contains("calf")
                || n.contains("foot")
                || n.contains("ankle")
        };
        self.body_core_bones.clear();
        for bi in 0..skel.bones.len() {
            if is_torso_or_hip(bi) {
                self.body_core_bones.insert(bi);
            }
        }
        let mut wx = 0.0f32;
        let mut wz = 0.0f32;
        let mut hx = 0.0f32;
        let mut hz = 0.0f32;
        let mut waist_pts: Vec<Vec3> = Vec::new();
        for (sm, def) in actor.submeshes.iter().zip(deformed.iter()) {
            if !sm.is_body_mesh {
                continue;
            }
            for (vi, &vp) in def.positions.iter().enumerate() {
                let j = sm.skin_joints[vi];
                let w = sm.skin_weights[vi];
                let torso_w: f32 = (0..4)
                    .filter(|&k| {
                        let ji = j[k] as usize;
                        ji < skel.bones.len() && is_torso_or_hip(ji)
                    })
                    .map(|k| w[k])
                    .sum();
                if torso_w < 0.5 {
                    continue;
                }
                let dy = vp.y - hips_p.y;
                // Tight ±14 mm band at exact waistband height (`y_off = 0.045`) for skin-hugging contour!
                if (dy - 0.045).abs() < 0.014 {
                    waist_pts.push(vp);
                    wx = wx.max((vp.x - hips_p.x).abs());
                    wz = wz.max((vp.z - hips_p.z).abs());
                }
                if (dy + 0.05).abs() < 0.045 {
                    hx = hx.max((vp.x - hips_p.x).abs());
                    hz = hz.max((vp.z - hips_p.z).abs());
                }
            }
        }
        self.waist_radius_x = if wx > 0.06 { wx + 0.0015 } else { 0.132 * scale };
        self.waist_radius_z = if wz > 0.04 { wz + 0.0015 } else { 0.104 * scale };
        self.hip_radius_x = if hx > 0.09 { hx + 0.004 } else { 0.180 * scale };
        self.hip_radius_z = if hz > 0.07 { hz + 0.004 } else { 0.138 * scale };
        self.skirt_length = 0.46 * scale;

        // Sample true 360-degree per-angle skin contour around the waist centroid (NO floating ellipse!)
        let w_segs = 36usize;
        self.waist_profile = vec![0.125 * scale; w_segs + 1];
        self.waist_center_offset = Vec2::ZERO;
        if waist_pts.len() >= 16 {
            let mut sum_xz = Vec2::ZERO;
            for &p in &waist_pts {
                sum_xz += Vec2::new(p.x - hips_p.x, p.z - hips_p.z);
            }
            let c_off = sum_xz / (waist_pts.len() as f32);
            self.waist_center_offset = c_off;
            let mut bins = vec![0.0f32; w_segs];
            for &p in &waist_pts {
                let rx = (p.x - hips_p.x) - c_off.x;
                let rz = (p.z - hips_p.z) - c_off.y;
                let r = rx.hypot(rz);
                if r > 0.03 && r < 0.30 {
                    // Angle 0 = +Z front, +PI/2 = +X
                    let ang = rx.atan2(rz).rem_euclid(2.0 * PI);
                    let b = ((ang / (2.0 * PI)) * w_segs as f32).floor() as usize % w_segs;
                    bins[b] = bins[b].max(r);
                }
            }
            let avg_w: f32 = {
                let (mut s, mut n) = (0.0, 0);
                for &v in &bins {
                    if v > 0.03 {
                        s += v;
                        n += 1;
                    }
                }
                if n > 0 { s / n as f32 } else { 0.125 * scale }
            };
            let raw_w: Vec<f32> = (0..w_segs)
                .map(|b| if bins[b] > 0.03 { bins[b] } else { avg_w })
                .collect();
            for b in 0..w_segs {
                let p0 = raw_w[(b + w_segs - 1) % w_segs];
                let p1 = raw_w[b];
                let p2 = raw_w[(b + 1) % w_segs];
                let sm = p0 * 0.25 + p1 * 0.50 + p2 * 0.25;
                self.waist_profile[b] = sm.max(p1) + 0.0012;
            }
            self.waist_profile[w_segs] = self.waist_profile[0];
        } else {
            for b in 0..=w_segs {
                let ang = (b as f32 / w_segs as f32) * 2.0 * PI;
                let px = ang.sin() * self.waist_radius_x;
                let pz = ang.cos() * self.waist_radius_z;
                self.waist_profile[b] = px.hypot(pz);
            }
        }

        // Sample exact left-thigh directional skin profile around its TRUE cross-section centroid
        // (zero `+4.5 mm` inflation so the garter band sits flush INSIDE the indented flesh groove!)
        let g_segs = 28usize;
        self.garter_profile = vec![0.082 * scale; g_segs + 1];
        self.garter_center_offset = Vec2::ZERO;
        if let (Some(thigh_b), Some(shin_b)) = (self.l_thigh_bone, self.l_shin_bone) {
            let pt = pose.world_pos(thigh_b);
            let ps = pose.world_pos(shin_b);
            let axis = (ps - pt).try_normalize().unwrap_or(Vec3::NEG_Y);
            let fwd = (Vec3::Z - axis * Vec3::Z.dot(axis))
                .try_normalize()
                .unwrap_or(Vec3::Z);
            let right = fwd.cross(axis).normalize_or_zero();
            let ring_c = pt.lerp(ps, 0.34);

            let mut slice_2d: Vec<Vec2> = Vec::new();
            for (sm, def) in actor.submeshes.iter().zip(deformed.iter()) {
                if !sm.is_body_mesh {
                    continue;
                }
                for (vi, &vp) in def.positions.iter().enumerate() {
                    let j = sm.skin_joints[vi];
                    let w = sm.skin_weights[vi];
                    let on_thigh = (0..4).any(|k| j[k] as usize == thigh_b && w[k] > 0.25);
                    if !on_thigh {
                        continue;
                    }
                    let rel = vp - ring_c;
                    if rel.dot(axis).abs() > 0.012 {
                        continue;
                    }
                    let rx = rel.dot(fwd);
                    let ry = rel.dot(right);
                    if rx.hypot(ry) > 0.025 && rx.hypot(ry) < 0.14 {
                        slice_2d.push(Vec2::new(rx, ry));
                    }
                }
            }
            let c2d = if slice_2d.len() >= 12 {
                slice_2d.iter().copied().sum::<Vec2>() / (slice_2d.len() as f32)
            } else {
                Vec2::ZERO
            };
            self.garter_center_offset = c2d;

            let mut bins = vec![0.0f32; g_segs];
            for p2 in &slice_2d {
                let d = *p2 - c2d;
                let r = d.length();
                if r > 0.025 && r < 0.14 {
                    let ang = d.y.atan2(d.x).rem_euclid(2.0 * PI);
                    let b = ((ang / (2.0 * PI)) * g_segs as f32).floor() as usize % g_segs;
                    bins[b] = bins[b].max(r);
                }
            }
            let avg_valid: f32 = {
                let mut sum = 0.0;
                let mut cnt = 0;
                for &v in &bins {
                    if v > 0.025 {
                        sum += v;
                        cnt += 1;
                    }
                }
                if cnt > 0 { sum / cnt as f32 } else { 0.080 * scale }
            };
            let raw_g: Vec<f32> = (0..g_segs)
                .map(|s| if bins[s] > 0.025 { bins[s] } else { avg_valid })
                .collect();
            for s in 0..g_segs {
                let p0 = raw_g[(s + g_segs - 1) % g_segs];
                let p1 = raw_g[s];
                let p2 = raw_g[(s + 1) % g_segs];
                // Store exact un-inflated skin surface radius!
                self.garter_profile[s] = p0 * 0.25 + p1 * 0.50 + p2 * 0.25;
            }
            self.garter_profile[g_segs] = self.garter_profile[0];
            self.garter_radius = avg_valid;
        }

        // Build 4 XPBD draped panels around pelvis (DressForm.cs slit-panel & Chantilly lace layout)
        self.panels.push(self.build_panel(
            "SilkFrontPanel",
            DynamicSurfaceKind::SilkJacquard,
            15,
            20,
            -0.42 * PI,
            0.42 * PI,
            self.skirt_length,
            0.055 * scale,
            pose,
        ));
        self.panels.push(self.build_panel(
            "SilkBackPanel",
            DynamicSurfaceKind::SilkJacquard,
            15,
            20,
            0.58 * PI,
            1.42 * PI,
            self.skirt_length * 1.06,
            0.060 * scale,
            pose,
        ));
        self.panels.push(self.build_panel(
            "ChantillySideL",
            DynamicSurfaceKind::ChantillyLace,
            8,
            12,
            0.40 * PI,
            0.60 * PI,
            self.skirt_length * 0.62,
            0.048 * scale,
            pose,
        ));
        self.panels.push(self.build_panel(
            "ChantillySideR",
            DynamicSurfaceKind::ChantillyLace,
            8,
            12,
            -0.60 * PI,
            -0.40 * PI,
            self.skirt_length * 0.62,
            0.048 * scale,
            pose,
        ));

        self.rebuild_garter_mesh(pose, 1.0);
    }

    #[allow(clippy::too_many_arguments)]
    fn build_panel(
        &self,
        name: &str,
        kind: DynamicSurfaceKind,
        cols: usize,
        rows: usize,
        ang_start: f32,
        ang_end: f32,
        length: f32,
        flare: f32,
        pose: &PoseBuffer,
    ) -> SilkPanel {
        let (hips_p, hips_q) = self.hips_frame(pose);
        let n = cols * rows;
        let mut pos = Vec::with_capacity(n);
        let mut prev = Vec::with_capacity(n);
        let mut inv_mass = Vec::with_capacity(n);
        let mut anchor_local = Vec::with_capacity(n);
        let mut uvs = Vec::with_capacity(n);

        let caps = self.eval_body_capsules(pose);
        for r in 0..rows {
            let v = r as f32 / (rows - 1).max(1) as f32;
            let y_off = 0.045 - v * length;
            let hip_blend = v.sqrt();
            for c in 0..cols {
                let u = c as f32 / (cols - 1).max(1) as f32;
                let ang = ang_start + (ang_end - ang_start) * u;
                // Sample exact conformal waist skin radius at `ang` so Row 0 hugs skin within ~1.2 mm!
                let waist_r = self.sample_waist_radius(ang);
                let hip_r = (ang.sin() * self.hip_radius_x).hypot(ang.cos() * self.hip_radius_z);
                let rad = waist_r + (hip_r - waist_r).max(0.0) * hip_blend + flare * v * v;
                let cx = self.waist_center_offset.x * (1.0 - hip_blend);
                let cz = self.waist_center_offset.y * (1.0 - hip_blend);
                let mut local = Vec3::new(cx + ang.sin() * rad, y_off, cz + ang.cos() * rad);
                let mut wp = hips_p + hips_q * local;
                // Tailor free skirt rows (r >= 1) cleanly over the rest body capsules before measuring
                // rest edge lengths so the drape wraps thighs with zero artificial rest-pose stretch!
                if r >= 1 {
                    for cap in &caps {
                        wp = push_out_capsule(wp, cap, 0.0032);
                    }
                    local = hips_q.inverse() * (wp - hips_p);
                }
                pos.push(wp);
                prev.push(wp);
                inv_mass.push(if r == 0 { 0.0 } else { 1.0 });
                anchor_local.push(local);
                uvs.push(Vec2::new(u, v));
            }
        }

        let mut indices = Vec::with_capacity((cols - 1) * (rows - 1) * 6);
        for r in 0..(rows - 1) {
            for c in 0..(cols - 1) {
                let i0 = (r * cols + c) as u32;
                let i1 = i0 + 1;
                let i2 = ((r + 1) * cols + c) as u32;
                let i3 = i2 + 1;
                indices.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
            }
        }

        // Exact Relax.cpp constraint graph: stretch (0), shear (1), bend (2), unilateral top tether (3)
        let mut constraints = Vec::new();
        let add_c = |out: &mut Vec<XpbdConstraint>, a: usize, b: usize, kind: u8| {
            let rest = pos[a].distance(pos[b]).max(1e-4);
            out.push(XpbdConstraint {
                a: a as u32,
                b: b as u32,
                rest,
                kind,
            });
        };

        for r in 0..rows {
            for c in 0..cols {
                let i = r * cols + c;
                if c + 1 < cols {
                    add_c(&mut constraints, i, i + 1, 0);
                }
                if r + 1 < rows {
                    add_c(&mut constraints, i, i + cols, 0);
                }
                if c + 1 < cols && r + 1 < rows {
                    add_c(&mut constraints, i, i + cols + 1, 1);
                    add_c(&mut constraints, i + 1, i + cols, 1);
                }
                if c + 2 < cols {
                    add_c(&mut constraints, i, i + 2, 2);
                }
                if r + 2 < rows {
                    add_c(&mut constraints, i, i + 2 * cols, 2);
                }
                // Unilateral long-range tether back to waist anchor keeps vertical drape crisp!
                if r >= 2 {
                    add_c(&mut constraints, c, i, 3);
                }
            }
        }

        let n_c = constraints.len();
        SilkPanel {
            name: name.to_string(),
            kind,
            cols,
            rows,
            pos,
            prev,
            inv_mass,
            anchor_local,
            uvs,
            indices,
            constraints,
            lambdas: vec![0.0; n_c],
        }
    }

    fn sample_waist_radius(&self, ang_rad: f32) -> f32 {
        let segs = self.waist_profile.len().saturating_sub(1);
        if segs == 0 {
            return (ang_rad.sin() * self.waist_radius_x).hypot(ang_rad.cos() * self.waist_radius_z);
        }
        let u = (ang_rad.rem_euclid(2.0 * PI) / (2.0 * PI)) * segs as f32;
        let i0 = (u.floor() as usize) % segs;
        let i1 = (i0 + 1) % segs;
        let f = u - u.floor();
        self.waist_profile[i0] * (1.0 - f) + self.waist_profile[i1] * f
    }

    fn hips_frame(&self, pose: &PoseBuffer) -> (Vec3, Quat) {
        if let Some(hi) = self.hips_bone {
            // World-space delta rotation from rest pose so world +Y up / +Z forward NEVER depend
            // on arbitrary FBX/Maya/VRM bone local axis conventions!
            let delta_rot = (pose.world_rot(hi) * self.rest_hips_rot.inverse()).normalize();
            (pose.world_pos(hi), delta_rot)
        } else {
            (Vec3::new(0.0, 0.92, 0.0), Quat::IDENTITY)
        }
    }

    fn eval_body_capsules(&self, pose: &PoseBuffer) -> Vec<TaperedCapsule> {
        let mut out = Vec::with_capacity(7);
        // M07: Rotate pelvis & left/right hip dome capsule offsets by `hips_q` (delta pelvis rotation)
        // so colliders stay 100% aligned with the cloth waist frame during torso twist/tilt!
        let (hips_p, hips_q) = self.hips_frame(pose);
        let spine_p = self
            .spine_bone
            .map(|b| pose.world_pos(b))
            .unwrap_or(hips_p + hips_q * Vec3::new(0.0, 0.22, 0.0));
        out.push(TaperedCapsule {
            a: hips_p + hips_q * Vec3::new(0.0, -0.05, 0.0),
            b: spine_p,
            ra: (self.hip_radius_z - 0.024).max(0.050),
            rb: (self.waist_radius_z - 0.022).max(0.046),
        });
        out.push(TaperedCapsule {
            a: hips_p + hips_q * Vec3::new(-self.hip_radius_x * 0.34, -0.05, -0.01),
            b: hips_p + hips_q * Vec3::new(-self.hip_radius_x * 0.34, 0.01, 0.0),
            ra: (self.hip_radius_z * 0.60).max(0.050),
            rb: (self.hip_radius_z * 0.52).max(0.044),
        });
        out.push(TaperedCapsule {
            a: hips_p + hips_q * Vec3::new(self.hip_radius_x * 0.34, -0.05, -0.01),
            b: hips_p + hips_q * Vec3::new(self.hip_radius_x * 0.34, 0.01, 0.0),
            ra: (self.hip_radius_z * 0.60).max(0.050),
            rb: (self.hip_radius_z * 0.52).max(0.044),
        });
        if let (Some(t), Some(s)) = (self.l_thigh_bone, self.l_shin_bone) {
            let pt = pose.world_pos(t);
            let ps = pose.world_pos(s);
            out.push(TaperedCapsule {
                a: pt.lerp(ps, 0.24),
                b: ps,
                ra: (self.garter_radius * 1.08).max(0.086),
                rb: (self.garter_radius * 0.72).max(0.056),
            });
            if let Some(f) = self.l_foot_bone {
                out.push(TaperedCapsule {
                    a: ps,
                    b: pose.world_pos(f),
                    ra: (self.garter_radius * 0.68).max(0.052),
                    rb: (self.garter_radius * 0.46).max(0.036),
                });
            }
        }
        if let (Some(t), Some(s)) = (self.r_thigh_bone, self.r_shin_bone) {
            let pt = pose.world_pos(t);
            let ps = pose.world_pos(s);
            out.push(TaperedCapsule {
                a: pt.lerp(ps, 0.24),
                b: ps,
                ra: (self.garter_radius * 1.08).max(0.086),
                rb: (self.garter_radius * 0.72).max(0.056),
            });
            if let Some(f) = self.r_foot_bone {
                out.push(TaperedCapsule {
                    a: ps,
                    b: pose.world_pos(f),
                    ra: (self.garter_radius * 0.68).max(0.052),
                    rb: (self.garter_radius * 0.46).max(0.036),
                });
            }
        }
        out
    }

    /// M11: True ray-to-cloth-surface picking returning the closest free cloth vertex position along a viewport ray.
    pub fn raycast_free_vertex(&self, ray_o: Vec3, ray_d: Vec3) -> Option<Vec3> {
        let dir = ray_d.try_normalize()?;
        let mut best: Option<(Vec3, f32)> = None;
        for panel in &self.panels {
            for (vi, &p) in panel.pos.iter().enumerate() {
                if panel.inv_mass[vi] == 0.0 {
                    continue;
                }
                let to_p = p - ray_o;
                let along = to_p.dot(dir);
                if along <= 0.0 {
                    continue;
                }
                let perp = dir.cross(to_p).length();
                if perp < 0.065 && best.is_none_or(|(_, ba)| along < ba) {
                    best = Some((p, along));
                }
            }
        }
        best.map(|(p, _)| p)
    }

    /// H01 + M11: Deterministic pose-based free-vertex lookup using undeformed `anchor_local`
    /// transformed by `hips_frame(pose)` so `can_pin_near_pose` and `sync_pin_from_doc` are 100%
    /// idempotent across cloth deformation, Undo/Redo, and Batch pose+pin validation!
    fn find_nearest_free_rest_vertex(
        &self,
        pose: &PoseBuffer,
        world_pos: Vec3,
    ) -> Option<(usize, usize, Vec3, f32)> {
        if !world_pos.is_finite() {
            return None;
        }
        let (hips_p, hips_q) = self.hips_frame(pose);
        let mut best: Option<(usize, usize, Vec3, f32)> = None;
        for (pi, panel) in self.panels.iter().enumerate() {
            for (vi, &al) in panel.anchor_local.iter().enumerate() {
                if panel.inv_mass[vi] == 0.0 {
                    continue;
                }
                let rest_wp = hips_p + hips_q * al;
                let d2 = rest_wp.distance_squared(world_pos);
                if best.is_none_or(|(_, _, _, bd)| d2 < bd) {
                    best = Some((pi, vi, rest_wp, d2));
                }
            }
        }
        best.filter(|&(_, _, _, d2)| d2 < 0.45 * 0.45)
    }

    /// M11: Pre-commit validation check for `PinClothVertex` evaluated against the exact post-command
    /// `PoseBuffer` so invalid picks (including Batch pose+pin!) fail cleanly before CommandStack commit!
    pub fn can_pin_near_pose(&self, pose: &PoseBuffer, world_pos: Vec3) -> bool {
        self.find_nearest_free_rest_vertex(pose, world_pos).is_some()
    }

    /// M-04: Resolves the stable `(panel_index, vertex_index)` for a pin world coordinate against `pose`.
    pub fn resolve_pin_vertex_for_pose(&self, pose: &PoseBuffer, world_pos: Vec3) -> Option<(usize, usize)> {
        self.find_nearest_free_rest_vertex(pose, world_pos)
            .map(|(pi, vi, _, _)| (pi, vi))
    }

    /// M-04: Strictly validates whether explicit `(panel_index, vertex_index)` addresses a valid free cloth vertex.
    pub fn is_valid_free_vertex(&self, pi: usize, vi: usize) -> bool {
        self.panels
            .get(pi)
            .is_some_and(|p| vi < p.pos.len() && p.inv_mass[vi] > 0.0)
    }

    /// H-03 + M-04: Pins an explicit `(panel_index, vertex_index)` for `pose`, projecting the target
    /// strictly OUTSIDE all body capsules AND running 4 local constraint + capsule pushout passes so
    /// even paused edits maintain `0.00 mm` body penetration!
    pub fn pin_vertex_for_pose(
        &mut self,
        pose: &PoseBuffer,
        pi: usize,
        vi: usize,
        pull_delta: Vec3,
    ) -> bool {
        if !pull_delta.is_finite() {
            return false;
        }
        let Some(panel) = self.panels.get(pi) else {
            return false;
        };
        if vi >= panel.pos.len() || panel.inv_mass[vi] == 0.0 {
            return false;
        }
        let (hips_p, hips_q) = self.hips_frame(pose);
        let caps = self.eval_body_capsules(pose);
        let rest_wp = hips_p + hips_q * panel.anchor_local[vi];
        let mut target = rest_wp + pull_delta.clamp_length_max(0.35);
        for _ in 0..4 {
            for cap in &caps {
                target = push_out_capsule(target, cap, 0.0032);
            }
            if target.y < 0.012 {
                target.y = 0.012;
            }
        }
        self.pinned_panel_vert = Some((pi, vi, target));
        let panel = &mut self.panels[pi];
        panel.pos[vi] = target;
        panel.prev[vi] = target;

        // H-03 + H01: Project any penetrating free vertex outside body capsules across ALL panels
        // (strictly idempotent so repeated `sync_pin_from_doc` calls produce bitwise-identical
        // positions AND exact `0.00 mm` capsule penetration even while paused!).
        for p_panel in &mut self.panels {
            let n = p_panel.pos.len();
            for i in 0..n {
                if p_panel.inv_mass[i] == 0.0 {
                    continue;
                }
                let mut p = p_panel.pos[i];
                for cap in &caps {
                    p = push_out_capsule(p, cap, 0.0032);
                }
                if p.y < 0.012 {
                    p.y = 0.012;
                }
                p_panel.pos[i] = p;
                p_panel.prev[i] = p;
            }
        }
        let mut live_pen_m = 0.0f32;
        for p_panel in &self.panels {
            for (i, &p) in p_panel.pos.iter().enumerate() {
                if p_panel.inv_mass[i] == 0.0 {
                    continue;
                }
                for cap in &caps {
                    live_pen_m = live_pen_m.max(capsule_penetration_m(p, cap));
                }
            }
        }
        self.live_penetration_mm = live_pen_m * 1000.0;
        true
    }

    pub fn pin_nearest_vertex_for_pose(
        &mut self,
        pose: &PoseBuffer,
        world_pos: Vec3,
        pull_delta: Vec3,
    ) -> bool {
        if !world_pos.is_finite() || !pull_delta.is_finite() {
            return false;
        }
        if let Some((pi, vi, _, _)) = self.find_nearest_free_rest_vertex(pose, world_pos) {
            self.last_pin_resolved = Some((world_pos, pi, vi));
            return self.pin_vertex_for_pose(pose, pi, vi, pull_delta);
        }
        false
    }

    pub fn release_pin(&mut self) {
        self.pinned_panel_vert = None;
        self.last_pin_resolved = None;
    }

    pub fn sync_pin_from_doc(&mut self, pose: &PoseBuffer, cloth_state: &ClothState) -> bool {
        if !cloth_state.enabled {
            self.pinned_panel_vert = None;
            self.last_pin_resolved = None;
            return true;
        }
        match &cloth_state.cloth_pin {
            Some(spec) => {
                let wp = Vec3::from(spec.world_pos);
                // M-04: If explicit `(panel_index, vertex_index)` is provided, STRICTLY validate it
                // and NEVER silently substitute a different vertex when out-of-range!
                if spec.panel_index.is_some() || spec.vertex_index.is_some() {
                    if let (Some(pi), Some(vi)) = (spec.panel_index, spec.vertex_index)
                        && self.pin_vertex_for_pose(pose, pi, vi, Vec3::from(spec.pull_delta))
                    {
                        self.last_pin_resolved = Some((wp, pi, vi));
                        return true;
                    }
                    self.pinned_panel_vert = None;
                    return false;
                }
                // Legacy/unspecified-index fallback: preserve the locked `(pi, vi)` across pose discontinuities!
                if let Some((prev_wp, pi, vi)) = self.last_pin_resolved
                    && prev_wp == wp
                    && self.pin_vertex_for_pose(pose, pi, vi, Vec3::from(spec.pull_delta))
                {
                    return true;
                }
                self.pin_nearest_vertex_for_pose(pose, wp, Vec3::from(spec.pull_delta))
            }
            None => {
                self.pinned_panel_vert = None;
                self.last_pin_resolved = None;
                true
            }
        }
    }

    /// M08: Returns `((center_xyz, indent_m), (thigh_axis_xyz, 0.0))` for `character.wgsl`
    /// tilted-thigh garter groove deformation!
    pub fn gpu_garter_groove_uniforms(&self, cloth_enabled: bool) -> ([f32; 4], [f32; 4]) {
        if cloth_enabled && self.garter_ring_active && self.garter_indent_mm > 0.05 {
            let axis = self.garter_ring_axis.try_normalize().unwrap_or(Vec3::NEG_Y);
            (
                [
                    self.garter_ring_center.x,
                    self.garter_ring_center.y,
                    self.garter_ring_center.z,
                    (self.garter_indent_mm * 0.001).clamp(0.0, 0.007),
                ],
                [axis.x, axis.y, axis.z, 0.0],
            )
        } else {
            ([0.0; 4], [0.0, -1.0, 0.0, 0.0])
        }
    }

    pub fn push_wind_impulse(&mut self, impulse: Vec3) {
        if impulse.is_finite() {
            self.wind_impulse = (self.wind_impulse + impulse).clamp_length_max(8.0);
        }
    }

    pub fn resync_to_pose(&mut self, pose: &PoseBuffer, garter_tension: f32) {
        self.accum_ticks = 0;
        self.wind_impulse = Vec3::ZERO;
        self.pinned_panel_vert = None;
        self.live_stretch_pct = 0.0;
        self.live_penetration_mm = 0.0;
        self.max_stretch_pct = 0.0;
        self.max_penetration_mm = 0.0;
        let (hips_p, hips_q) = self.hips_frame(pose);
        let caps = self.eval_body_capsules(pose);
        for panel in &mut self.panels {
            for i in 0..panel.pos.len() {
                let mut wp = hips_p + hips_q * panel.anchor_local[i];
                if panel.inv_mass[i] > 0.0 {
                    for cap in &caps {
                        wp = push_out_capsule(wp, cap, 0.0032);
                    }
                }
                panel.pos[i] = wp;
                panel.prev[i] = wp;
            }
        }
        self.rebuild_garter_mesh(pose, garter_tension);
    }

    /// H2-02: Resets solver clock, XPBD Lagrange multipliers, telemetry counters, and pin state so
    /// a pooled engine starts identically to a freshly bound `SilkClothSolver` with zero gust drift.
    pub fn reset_for_pool_reuse(&mut self, pose: &PoseBuffer, garter_tension: f32) {
        self.sim_time_s = 0.0;
        self.total_substeps = 0;
        self.nan_count = 0;
        self.last_pin_resolved = None;
        for panel in &mut self.panels {
            panel.lambdas.fill(0.0);
        }
        self.resync_to_pose(pose, garter_tension);
    }

    pub fn step(
        &mut self,
        pose: &PoseBuffer,
        cloth_state: &ClothState,
        hair_state: &HairState,
        dt: f32,
        time_scale: f32,
        paused: bool,
    ) {
        if !cloth_state.enabled || self.panels.is_empty() {
            return;
        }
        let fibre = FibreParams::from_textile(cloth_state.textile);
        let (hips_p, hips_q) = self.hips_frame(pose);
        let caps = self.eval_body_capsules(pose);
        let wind_dir = Vec3::from(hair_state.wind_dir)
            .try_normalize()
            .unwrap_or(Vec3::X);

        let step_dt = dt.clamp(0.0, ForgeRanges::MAX_STEP_DT)
            * time_scale.clamp(ForgeRanges::MIN_TIME_SCALE, ForgeRanges::MAX_TIME_SCALE);

        if !paused && step_dt > 0.0 {
            let add_ticks = (step_dt as f64 * PHYS_TICKS_PER_SEC as f64).round().max(0.0) as u64;
            self.accum_ticks = self.accum_ticks.saturating_add(add_ticks);

            let mut substeps = 0usize;
            while self.accum_ticks >= CLOTH_SUBSTEP_TICKS && substeps < MAX_CLOTH_SUBSTEPS {
                self.accum_ticks -= CLOTH_SUBSTEP_TICKS;
                substeps += 1;
                self.total_substeps += 1;
                self.sim_time_s += CLOTH_DT as f64;
                let t = self.sim_time_s as f32;
                let inv_dt2 = 1.0 / (CLOTH_DT * CLOTH_DT);

                let gust = 1.0 + hair_state.gust * (0.40 * (2.3 * t).sin() + 0.25 * (5.1 * t).cos());
                self.wind_impulse *= (-4.0 * CLOTH_DT).exp();
                // Physically scaled aerodynamic drag so silk billows gracefully instead of flying vertically!
                let wind_accel = wind_dir * (hair_state.wind_strength.min(4.0) * 0.85 * gust)
                    + self.wind_impulse * 2.4;
                let pin_copy = self.pinned_panel_vert;

                for (pi, panel) in self.panels.iter_mut().enumerate() {
                    let n = panel.pos.len();
                    for i in 0..n {
                        if panel.inv_mass[i] == 0.0 {
                            let wp = hips_p + hips_q * panel.anchor_local[i];
                            panel.prev[i] = panel.pos[i];
                            panel.pos[i] = wp;
                        } else {
                            let vel = ((panel.pos[i] - panel.prev[i]) * fibre.damping)
                                .clamp_length_max(0.045);
                            panel.prev[i] = panel.pos[i];
                            let next = panel.pos[i]
                                + vel
                                + (Vec3::new(0.0, -9.81, 0.0) + wind_accel)
                                    * (CLOTH_DT * CLOTH_DT);
                            if next.is_finite() {
                                panel.pos[i] = next;
                            } else {
                                self.nan_count = self.nan_count.saturating_add(1);
                                let fallback = hips_p + hips_q * panel.anchor_local[i];
                                panel.pos[i] = fallback;
                                panel.prev[i] = fallback;
                            }
                        }
                    }

                    // M06: True XPBD (Macklin et al. 2016) with per-constraint accumulated Lagrange
                    // multipliers `lambda`, reset ONCE at the start of every 120 Hz substep!
                    panel.lambdas.fill(0.0);
                    let alphas = [
                        fibre.stretch_alpha * inv_dt2,
                        fibre.stretch_alpha * 6.0 * inv_dt2,
                        fibre.bend_alpha * inv_dt2,
                        fibre.stretch_alpha * 3.0 * inv_dt2,
                    ];

                    for pass in 0..XPBD_PASSES {
                        let rev = (pass & 1) == 1;
                        let n_c = panel.constraints.len();
                        for ci_raw in 0..n_c {
                            let ci = if rev { n_c - 1 - ci_raw } else { ci_raw };
                            let c = panel.constraints[ci];
                            let a = c.a as usize;
                            let b = c.b as usize;
                            let wa = panel.inv_mass[a];
                            let wb = panel.inv_mass[b];
                            let wsum = wa + wb;
                            if wsum <= 0.0 {
                                continue;
                            }
                            let diff = panel.pos[b] - panel.pos[a];
                            let dist = diff.length();
                            if dist < 1e-7 {
                                continue;
                            }
                            let err = dist - c.rest;
                            if c.kind == 3 && err <= 0.0 && panel.lambdas[ci] == 0.0 {
                                continue;
                            }
                            let alpha = alphas[(c.kind as usize).min(3)];
                            let prev_lambda = panel.lambdas[ci];
                            let mut dlambda = (-err - alpha * prev_lambda) / (wsum + alpha);
                            if c.kind == 3 {
                                let next_lambda = (prev_lambda + dlambda).min(0.0);
                                dlambda = next_lambda - prev_lambda;
                                panel.lambdas[ci] = next_lambda;
                            } else {
                                panel.lambdas[ci] = prev_lambda + dlambda;
                            }
                            let corr = (diff / dist) * dlambda;
                            if wa > 0.0 {
                                panel.pos[a] -= corr * wa;
                            }
                            if wb > 0.0 {
                                panel.pos[b] += corr * wb;
                            }
                        }

                        if let Some((pin_p, pin_v, pin_target)) = pin_copy
                            && pin_p == pi
                            && pin_v < panel.pos.len()
                        {
                            panel.pos[pin_v] = panel.pos[pin_v].lerp(pin_target, 0.80);
                        }

                        // Tapered body capsule collision + Coulomb-like tangential friction
                        for i in 0..n {
                            if panel.inv_mass[i] == 0.0 {
                                continue;
                            }
                            let mut p = panel.pos[i];
                            for cap in &caps {
                                let pushed = push_out_capsule(p, cap, 0.0032);
                                if pushed.distance_squared(p) > 1e-10 {
                                    panel.prev[i] = panel.prev[i].lerp(pushed, fibre.friction);
                                    p = pushed;
                                }
                            }
                            if p.y < 0.012 {
                                p.y = 0.012;
                            }
                            panel.pos[i] = p;
                        }
                    }

                    // 6 alternating inextensibility clamp + capsule pushout passes so thigh swings distribute
                    // tension evenly in both directions (< 10% cumulative peak stretch AND 0.00mm penetration!)
                    for clamp_pass in 0..6 {
                        let rev = (clamp_pass & 1) == 1;
                        let n_c = panel.constraints.len();
                        for ci_raw in 0..n_c {
                            let ci = if rev { n_c - 1 - ci_raw } else { ci_raw };
                            let c = panel.constraints[ci];
                            if c.kind != 0 {
                                continue;
                            }
                            let a = c.a as usize;
                            let b = c.b as usize;
                            let wa = panel.inv_mass[a];
                            let wb = panel.inv_mass[b];
                            let wsum = wa + wb;
                            if wsum <= 0.0 {
                                continue;
                            }
                            let diff = panel.pos[b] - panel.pos[a];
                            let dist = diff.length();
                            let max_d = c.rest * 1.03;
                            if dist > max_d && dist > 1e-7 {
                                let corr = diff * ((dist - max_d) / (dist * wsum));
                                if wa > 0.0 {
                                    panel.pos[a] += corr * wa;
                                }
                                if wb > 0.0 {
                                    panel.pos[b] -= corr * wb;
                                }
                            }
                        }
                        for i in 0..n {
                            if panel.inv_mass[i] > 0.0 {
                                let mut p = panel.pos[i];
                                for cap in &caps {
                                    p = push_out_capsule(p, cap, 0.0032);
                                }
                                if p.y < 0.012 {
                                    p.y = 0.012;
                                }
                                panel.pos[i] = p;
                            }
                        }
                    }
                }
            }
            if substeps == MAX_CLOTH_SUBSTEPS && self.accum_ticks >= CLOTH_SUBSTEP_TICKS {
                self.accum_ticks %= CLOTH_SUBSTEP_TICKS;
            }
        }

        // M12: Track BOTH live frame AND cumulative episode peak stretch/penetration (never hide mid-run spikes!)
        let mut frame_stretch = 0.0f32;
        let mut frame_pen = 0.0f32;
        for panel in &self.panels {
            for c in &panel.constraints {
                if c.kind == 0 {
                    let d = panel.pos[c.a as usize].distance(panel.pos[c.b as usize]);
                    let pct = ((d - c.rest).max(0.0) / c.rest.max(1e-4)) * 100.0;
                    if pct.is_finite() {
                        frame_stretch = frame_stretch.max(pct);
                    }
                }
            }
            for (i, &p) in panel.pos.iter().enumerate() {
                if panel.inv_mass[i] == 0.0 {
                    continue;
                }
                for cap in &caps {
                    let pen_m = capsule_penetration_m(p, cap);
                    if pen_m > 0.0 {
                        frame_pen = frame_pen.max(pen_m * 1000.0);
                    }
                }
            }
        }
        self.live_stretch_pct = frame_stretch;
        self.live_penetration_mm = frame_pen;
        self.max_stretch_pct = self.max_stretch_pct.max(frame_stretch);
        self.max_penetration_mm = self.max_penetration_mm.max(frame_pen);

        self.rebuild_garter_mesh(pose, cloth_state.garter_tension);
    }

    fn rebuild_garter_mesh(&mut self, pose: &PoseBuffer, garter_tension: f32) {
        let t_clamped = garter_tension.clamp(0.0, 2.5);
        // Elastic flesh compression under thigh garter (`3.4 mm` at 1.0x tension up to `8.0 mm` at 2.5x!)
        self.garter_indent_mm = (3.4 * t_clamped).min(8.0);
        let garter_indent_m = self.garter_indent_mm * 0.001;

        let mut positions = Vec::new();
        let mut normals = Vec::new();
        let mut tangents = Vec::new();
        let mut uvs = Vec::new();
        let mut indices = Vec::new();

        // 1. Fitted Velvet Waistband (48 segs x 4 rows) clinging directly to the exact 360-degree waist contour!
        let (hips_p, hips_q) = self.hips_frame(pose);
        let segs = 48usize;
        let waist_rows = 4usize;
        let band_h = 0.032f32;
        let base_v = positions.len() as u32;
        for r in 0..waist_rows {
            let v = r as f32 / (waist_rows - 1) as f32;
            let y_off = 0.050 - v * band_h;
            for s in 0..=segs {
                let u = s as f32 / segs as f32;
                let ang = u * 2.0 * PI;
                let local_n = Vec3::new(ang.sin(), 0.0, ang.cos());
                // Hug actual skin contour tightly (+0.8 mm over Row 0 -> zero floating waist ring!)
                let rad = self.sample_waist_radius(ang) + 0.0008 + v * 0.0025;
                let local_p = Vec3::new(
                    self.waist_center_offset.x + ang.sin() * rad,
                    y_off,
                    self.waist_center_offset.y + ang.cos() * rad,
                );
                positions.push(hips_p + hips_q * local_p);
                let wn = (hips_q * local_n).normalize_or_zero();
                normals.push(wn);
                let wt = (hips_q * Vec3::new(ang.cos(), 0.0, -ang.sin())).normalize_or_zero();
                tangents.push(Vec4::new(wt.x, wt.y, wt.z, 1.0));
                uvs.push(Vec2::new(u * 4.0, v));
            }
        }
        let w_stride = (segs + 1) as u32;
        for r in 0..(waist_rows - 1) {
            let row0 = base_v + (r as u32) * w_stride;
            let row1 = row0 + w_stride;
            for s in 0..segs {
                let i0 = row0 + s as u32;
                let i1 = i0 + 1;
                let i2 = row1 + s as u32;
                let i3 = i2 + 1;
                indices.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
            }
        }

        // 2. Left-thigh fitted silk garter ring (3 rows) seated FLUSH INSIDE the indented thigh flesh groove!
        // `character.wgsl` compresses thigh skin inward by `-garter_indent_m` and bulges soft tissue
        // above/below the strap; the garter band hugs that indented skin at `+0.8 mm` clearance!
        self.garter_ring_active = false;
        if let (Some(thigh_b), Some(shin_b)) = (self.l_thigh_bone, self.l_shin_bone) {
            let pt = pose.world_pos(thigh_b);
            let ps = pose.world_pos(shin_b);
            let axis = (ps - pt).try_normalize().unwrap_or(Vec3::NEG_Y);
            let fwd = (Vec3::Z - axis * Vec3::Z.dot(axis))
                .try_normalize()
                .unwrap_or(Vec3::Z);
            let right = fwd.cross(axis).normalize_or_zero();
            let ring_center = pt.lerp(ps, 0.34)
                + fwd * self.garter_center_offset.x
                + right * self.garter_center_offset.y;
            self.garter_ring_center = ring_center;
            self.garter_ring_axis = axis;
            self.garter_ring_active = true;
            let g_segs = self.garter_profile.len().saturating_sub(1).max(16);
            let g_rows = 3usize;
            let g_half_h = 0.014f32;
            let g_base = positions.len() as u32;
            for r in 0..g_rows {
                let v = r as f32 / (g_rows - 1) as f32;
                let axial = (v - 0.5) * 2.0 * g_half_h;
                for s in 0..=g_segs {
                    let u = s as f32 / g_segs as f32;
                    let ang = u * 2.0 * PI;
                    let radial = (fwd * ang.cos() + right * ang.sin()).normalize_or_zero();
                    let tang = (-fwd * ang.sin() + right * ang.cos()).normalize_or_zero();
                    let skin_r = self.garter_profile[s.min(self.garter_profile.len() - 1)];
                    // Seat band inside the compressed skin groove (`skin_r - indent * 0.72 + 0.0008`)!
                    let ring_r = (skin_r - garter_indent_m * 0.72 + 0.0008).max(0.036);
                    positions.push(ring_center + axis * axial + radial * ring_r);
                    normals.push(radial);
                    tangents.push(Vec4::new(tang.x, tang.y, tang.z, 1.0));
                    uvs.push(Vec2::new(u * 3.0, v));
                }
            }
            let g_stride = (g_segs + 1) as u32;
            for r in 0..(g_rows - 1) {
                let row0 = g_base + (r as u32) * g_stride;
                let row1 = row0 + g_stride;
                for s in 0..g_segs {
                    let i0 = row0 + s as u32;
                    let i1 = i0 + 1;
                    let i2 = row1 + s as u32;
                    let i3 = i2 + 1;
                    indices.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
                }
            }
        }

        self.garter_surface.positions = positions;
        self.garter_surface.normals = normals;
        self.garter_surface.tangents = tangents;
        self.garter_surface.uvs = uvs;
        self.garter_surface.indices = indices;
    }

    /// High 2 + H2-01: Conforms the velvet waistband & thigh garter directly onto the LIVE GPU-matched
    /// deformed body skin (including active garter groove AND any co-worn nylon skin dent!) via radial
    /// raycasting (`<= 3.5 mm` tight hug!) and projects ALL 4 silk/lace panels + waistband + garter
    /// strictly clear of ALL 131k+ body/hand/finger/nail skin triangles!
    pub fn project_against_skin(
        &mut self,
        pose: &PoseBuffer,
        actor: &ForgeActor,
        deformed: &[DeformedSubMesh],
        cloth_enabled: bool,
    ) {
        self.project_against_skin_with_dent(
            pose,
            actor,
            deformed,
            cloth_enabled,
            GpuSkinDeformParams::default(),
            None,
        );
    }

    pub fn project_against_skin_with_dent(
        &mut self,
        pose: &PoseBuffer,
        actor: &ForgeActor,
        deformed: &[DeformedSubMesh],
        cloth_enabled: bool,
        skin_dent: GpuSkinDeformParams,
        dent_leg_bones: Option<&HashSet<usize>>,
    ) {
        if !cloth_enabled || self.panels.is_empty() {
            return;
        }
        let (gg, ga) = self.gpu_garter_groove_uniforms(true);
        let deform = GpuSkinDeformParams {
            dent_pos: skin_dent.dent_pos,
            dent_normal: skin_dent.dent_normal,
            dent_radius_m: skin_dent.dent_radius_m,
            dent_depth_m: skin_dent.dent_depth_m,
            garter_center: Vec3::new(gg[0], gg[1], gg[2]),
            garter_axis: Vec3::new(ga[0], ga[1], ga[2]),
            garter_indent_m: gg[3],
        };
        let core_filter = if self.body_core_bones.is_empty() {
            None
        } else {
            Some(&self.body_core_bones)
        };
        let collider = BodySkinMeshCollider::build(
            actor,
            deformed,
            core_filter,
            0.25,
            (-10.0, 10.0),
            deform,
            dent_leg_bones,
        );
        if collider.is_empty() {
            return;
        }
        // Clothed rigs (Endfield Laevat, Silver Palace Alf, Beacon VRM1, Catalog models) carry wide
        // flared dresses, capes, metal rings, and thigh holsters inside `is_body_mesh`. Preserve the
        // full 131k-tri `all_body_collider` + 160-iter strict escape on bare-skin rigs (Alet) for
        // exact H2-01 zero-intersection, while projecting clothed rigs strictly against core body
        // geometry so silk overlays NEVER explode horizontally against outer dresses or props!
        let is_bare_skin_rig =
            actor.skeleton.find("M_Hips").is_some() && actor.skeleton.find("L_Thigh").is_some();
        let all_body_collider = if is_bare_skin_rig {
            Some(BodySkinMeshCollider::build(
                actor,
                deformed,
                None,
                0.0,
                (-10.0, 10.0),
                deform,
                dent_leg_bones,
            ))
        } else {
            None
        };

        // 0. Conform VelvetWaist (48 segs x 4 rows) & Garter (g_segs x 3 rows) directly onto
        //    LIVE deformed waist/thigh skin via radial raycast (`+1.8 mm` tight hug, zero waist float!)
        let waist_segs = 48usize;
        let waist_rows = 4usize;
        let waist_stride = waist_segs + 1;
        let waist_v_count = waist_rows * waist_stride;
        if self.garter_surface.positions.len() >= waist_v_count {
            let (hips_p, hips_q) = self.hips_frame(pose);
            let band_h = 0.032f32;
            for r in 0..waist_rows {
                let v = r as f32 / (waist_rows - 1) as f32;
                let y_off = 0.050 - v * band_h;
                let ring_origin = hips_p
                    + hips_q
                        * Vec3::new(self.waist_center_offset.x, y_off, self.waist_center_offset.y);
                for s in 0..=waist_segs {
                    let u = s as f32 / waist_segs as f32;
                    let ang = u * 2.0 * PI;
                    let w_dir = (hips_q * Vec3::new(ang.sin(), 0.0, ang.cos())).normalize_or_zero();
                    let idx = r * waist_stride + s;
                    if let Some((t_hit, _)) =
                        collider.raycast_outermost(ring_origin, w_dir, 0.04, 0.22)
                    {
                        let cand = ring_origin + w_dir * (t_hit + 0.0018);
                        if let Some((q, n_out, sd)) = collider.closest_point(cand, 0.045)
                            && sd > 0.0024
                        {
                            self.garter_surface.positions[idx] = q + n_out * 0.0018;
                            self.garter_surface.normals[idx] = n_out;
                        } else {
                            self.garter_surface.positions[idx] = cand;
                            self.garter_surface.normals[idx] = w_dir;
                        }
                    } else if let Some((q, n_out, _)) =
                        collider.closest_point(self.garter_surface.positions[idx], 0.045)
                    {
                        self.garter_surface.positions[idx] = q + n_out * 0.0018;
                        self.garter_surface.normals[idx] = n_out;
                    }
                }
                let i0 = r * waist_stride;
                let i1 = r * waist_stride + waist_segs;
                let mid =
                    (self.garter_surface.positions[i0] + self.garter_surface.positions[i1]) * 0.5;
                self.garter_surface.positions[i0] = mid;
                self.garter_surface.positions[i1] = mid;
            }
        }
        if self.garter_ring_active
            && self.garter_surface.positions.len() > waist_v_count
            && let (Some(thigh_b), Some(shin_b)) = (self.l_thigh_bone, self.l_shin_bone)
        {
            let pt = pose.world_pos(thigh_b);
            let ps = pose.world_pos(shin_b);
            let axis = (ps - pt).try_normalize().unwrap_or(Vec3::NEG_Y);
            let fwd = (Vec3::Z - axis * Vec3::Z.dot(axis))
                .try_normalize()
                .unwrap_or(Vec3::Z);
            let right = fwd.cross(axis).normalize_or_zero();
            let ring_center = self.garter_ring_center;
            let g_segs = self.garter_profile.len().saturating_sub(1).max(16);
            let g_rows = 3usize;
            let g_stride = g_segs + 1;
            let g_half_h = 0.014f32;
            if self.garter_surface.positions.len() >= waist_v_count + g_rows * g_stride {
                for r in 0..g_rows {
                    let v = r as f32 / (g_rows - 1) as f32;
                    let axial = (v - 0.5) * 2.0 * g_half_h;
                    let origin = ring_center + axis * axial;
                    for s in 0..=g_segs {
                        let u = s as f32 / g_segs as f32;
                        let ang = u * 2.0 * PI;
                        let radial = (fwd * ang.cos() + right * ang.sin()).normalize_or_zero();
                        let idx = waist_v_count + r * g_stride + s;
                        let skin_r_ref = self.garter_profile[s.min(self.garter_profile.len() - 1)];
                        let g_max_r = (skin_r_ref + 0.014).min(0.115);
                        if let Some((t_hit, _)) =
                            collider.raycast_outermost(origin, radial, 0.025, g_max_r)
                        {
                            let cand = origin + radial * (t_hit + 0.0018);
                            if let Some((q, n_out, sd)) = collider.closest_point(cand, 0.04)
                                && sd > 0.0024
                            {
                                self.garter_surface.positions[idx] = q + n_out * 0.0018;
                                self.garter_surface.normals[idx] = n_out;
                            } else {
                                self.garter_surface.positions[idx] = cand;
                                self.garter_surface.normals[idx] = radial;
                            }
                        } else if let Some((q, n_out, _)) =
                            collider.closest_point(self.garter_surface.positions[idx], 0.04)
                        {
                            self.garter_surface.positions[idx] = q + n_out * 0.0018;
                            self.garter_surface.normals[idx] = n_out;
                        }
                    }
                    let i0 = waist_v_count + r * g_stride;
                    let i1 = waist_v_count + r * g_stride + g_segs;
                    let mid = (self.garter_surface.positions[i0]
                        + self.garter_surface.positions[i1])
                        * 0.5;
                    self.garter_surface.positions[i0] = mid;
                    self.garter_surface.positions[i1] = mid;
                }
            }
        }

        let (hips_p_fallback, _) = self.hips_frame(pose);
        for panel in &mut self.panels {
            // 1. Push clear of deformed core body skin (and touching hands/fingers/nails on bare-skin rigs)
            collider.project_surface_clear(&mut panel.pos, &panel.indices, 0.0026, 16);
            if let Some(ref all_body_collider) = all_body_collider {
                all_body_collider.project_triangles_only_clear(
                    &mut panel.pos,
                    &panel.indices,
                    0.0010,
                    16,
                );
            }
            // 2. Re-equalize any local edge stretch introduced by curved skin ridges OR finger nudges
            //    so neighboring free cloth vertices smoothly follow -> stretch stays `< 15%` AND 0 hits!
            for _ in 0..6 {
                let n_c = panel.constraints.len();
                for ci in 0..n_c {
                    let c = panel.constraints[ci];
                    if c.kind != 0 {
                        continue;
                    }
                    let a = c.a as usize;
                    let b = c.b as usize;
                    let wa = panel.inv_mass[a];
                    let wb = panel.inv_mass[b];
                    let wsum = wa + wb;
                    if wsum <= 0.0 {
                        continue;
                    }
                    let diff = panel.pos[b] - panel.pos[a];
                    let dist = diff.length();
                    let max_d = c.rest * 1.04;
                    if dist > max_d && dist > 1e-7 {
                        let corr = diff * ((dist - max_d) / (dist * wsum));
                        if wa > 0.0 {
                            panel.pos[a] += corr * wa;
                        }
                        if wb > 0.0 {
                            panel.pos[b] -= corr * wb;
                        }
                    }
                }
                let h_core = collider.project_surface_clear(&mut panel.pos, &panel.indices, 0.0024, 6);
                let h_all = all_body_collider
                    .as_ref()
                    .map(|c| c.project_triangles_only_clear(&mut panel.pos, &panel.indices, 0.0008, 12))
                    .unwrap_or(0);
                if h_core == 0 && h_all == 0 {
                    let mut st_max = 0.0f32;
                    for c in &panel.constraints {
                        if c.kind == 0 {
                            let d = panel.pos[c.a as usize].distance(panel.pos[c.b as usize]);
                            st_max = st_max.max(((d - c.rest).max(0.0) / c.rest.max(1e-4)) * 100.0);
                        }
                    }
                    if st_max < 9.5 {
                        break;
                    }
                }
            }
            // 3. Final strict 0-intersection clearance (core body always; full-body strict on bare-skin rigs)
            collider.project_surface_clear(&mut panel.pos, &panel.indices, 0.0024, 12);
            if let Some(ref all_body_collider) = all_body_collider {
                all_body_collider.project_triangles_only_clear(
                    &mut panel.pos,
                    &panel.indices,
                    0.0008,
                    16,
                );
                all_body_collider.resolve_remaining_intersections_strict(
                    &mut panel.pos,
                    &panel.indices,
                    hips_p_fallback,
                    160,
                );
            }
            for i in 0..panel.pos.len() {
                if panel.inv_mass[i] == 0.0 {
                    panel.prev[i] = panel.pos[i];
                }
            }
        }

        if !self.garter_surface.positions.is_empty() {
            let (hips_p, _) = self.hips_frame(pose);
            collider.project_surface_clear(
                &mut self.garter_surface.positions,
                &self.garter_surface.indices,
                0.0016,
                16,
            );
            if let Some(ref all_body_collider) = all_body_collider {
                all_body_collider.project_triangles_only_clear(
                    &mut self.garter_surface.positions,
                    &self.garter_surface.indices,
                    0.0008,
                    16,
                );
                let garter_fallback = if self.garter_ring_active {
                    self.garter_ring_center
                } else {
                    hips_p
                };
                all_body_collider.resolve_remaining_intersections_strict(
                    &mut self.garter_surface.positions,
                    &self.garter_surface.indices,
                    garter_fallback,
                    160,
                );
            }
            // Recompute smooth outward normals on the projected waistband + garter mesh
            let n = self.garter_surface.positions.len();
            let mut nrms = vec![Vec3::ZERO; n];
            for tri in self.garter_surface.indices.chunks_exact(3) {
                let i0 = tri[0] as usize;
                let i1 = tri[1] as usize;
                let i2 = tri[2] as usize;
                if i0 < n && i1 < n && i2 < n {
                    let fnrm = (self.garter_surface.positions[i1] - self.garter_surface.positions[i0])
                        .cross(self.garter_surface.positions[i2] - self.garter_surface.positions[i0]);
                    nrms[i0] += fnrm;
                    nrms[i1] += fnrm;
                    nrms[i2] += fnrm;
                }
            }
            for i in 0..n {
                if let Some(nn) = nrms[i].try_normalize() {
                    self.garter_surface.normals[i] = nn;
                }
            }
        }

        // Refresh honest post-skin-projection live/peak stretch telemetry!
        let mut frame_stretch = 0.0f32;
        for panel in &self.panels {
            for c in &panel.constraints {
                if c.kind == 0 {
                    let d = panel.pos[c.a as usize].distance(panel.pos[c.b as usize]);
                    let pct = ((d - c.rest).max(0.0) / c.rest.max(1e-4)) * 100.0;
                    if pct.is_finite() {
                        frame_stretch = frame_stretch.max(pct);
                    }
                }
            }
        }
        self.live_stretch_pct = frame_stretch;
        self.max_stretch_pct = self.max_stretch_pct.max(frame_stretch);
    }

    pub fn build_render_surfaces(&self, cloth_state: &ClothState) -> Vec<DynamicRenderSurface> {
        if !cloth_state.enabled || self.panels.is_empty() {
            return Vec::new();
        }
        let fibre = FibreParams::from_textile(cloth_state.textile);
        let mut out = Vec::with_capacity(self.panels.len() + 1);

        for panel in &self.panels {
            let n = panel.pos.len();
            let mut normals = vec![Vec3::ZERO; n];
            let mut tangents = vec![Vec4::new(1.0, 0.0, 0.0, 1.0); n];

            for tri in panel.indices.chunks_exact(3) {
                let i0 = tri[0] as usize;
                let i1 = tri[1] as usize;
                let i2 = tri[2] as usize;
                let fnrm = (panel.pos[i1] - panel.pos[i0]).cross(panel.pos[i2] - panel.pos[i0]);
                normals[i0] += fnrm;
                normals[i1] += fnrm;
                normals[i2] += fnrm;
            }
            for r in 0..panel.rows {
                for c in 0..panel.cols {
                    let i = r * panel.cols + c;
                    let nrm = normals[i].try_normalize().unwrap_or(Vec3::Z);
                    normals[i] = nrm;
                    let c_prev = c.saturating_sub(1);
                    let c_next = (c + 1).min(panel.cols - 1);
                    let du = panel.pos[r * panel.cols + c_next] - panel.pos[r * panel.cols + c_prev];
                    let t = (du - nrm * du.dot(nrm))
                        .try_normalize()
                        .unwrap_or_else(|| {
                            let up = if nrm.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
                            nrm.cross(up).normalize_or_zero()
                        });
                    tangents[i] = Vec4::new(t.x, t.y, t.z, 1.0);
                }
            }

            let is_lace = panel.kind == DynamicSurfaceKind::ChantillyLace
                || cloth_state.textile == TextileKind::Chantilly;
            let (surf_kind, col, rough, blend) = if is_lace {
                (
                    DynamicSurfaceKind::ChantillyLace,
                    [0.10, 0.09, 0.13, 0.90],
                    0.44,
                    true,
                )
            } else if cloth_state.textile == TextileKind::Velvet {
                (
                    DynamicSurfaceKind::VelvetGarter,
                    fibre.base_color,
                    fibre.roughness,
                    false,
                )
            } else {
                (
                    DynamicSurfaceKind::SilkJacquard,
                    fibre.base_color,
                    fibre.roughness,
                    false,
                )
            };

            out.push(DynamicRenderSurface {
                name: panel.name.clone(),
                kind: surf_kind,
                base_color: col,
                roughness: rough,
                metallic: if surf_kind == DynamicSurfaceKind::SilkJacquard {
                    0.18
                } else {
                    0.05
                },
                double_sided: true,
                alpha_blend: blend,
                leg_id: 0.0,
                positions: panel.pos.clone(),
                normals,
                tangents,
                uvs: panel.uvs.clone(),
                indices: panel.indices.clone(),
            });
        }

        if !self.garter_surface.positions.is_empty() {
            out.push(self.garter_surface.clone());
        }
        out
    }
}

fn push_out_capsule(p: Vec3, cap: &TaperedCapsule, margin: f32) -> Vec3 {
    let ab = cap.b - cap.a;
    let ab_sq = ab.length_squared();
    let t = if ab_sq > 1e-10 {
        ((p - cap.a).dot(ab) / ab_sq).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let closest = cap.a + ab * t;
    let r = cap.ra + (cap.rb - cap.ra) * t + margin;
    let diff = p - closest;
    let dist = diff.length();
    // H-03: Handle capsule centerline (`dist <= 1e-7`) deterministically AND skip already-outside
    // vertices (`dist >= r - 1e-5`) so repeated projection calls are 100% bitwise idempotent!
    if dist < r - 1e-5 {
        let dir = if dist > 1e-7 {
            diff / dist
        } else {
            let ab_dir = ab.try_normalize().unwrap_or(Vec3::Y);
            (Vec3::Z - ab_dir * ab_dir.z)
                .try_normalize()
                .or_else(|| (Vec3::X - ab_dir * ab_dir.x).try_normalize())
                .unwrap_or(Vec3::Z)
        };
        closest + dir * r
    } else {
        p
    }
}

fn capsule_penetration_m(p: Vec3, cap: &TaperedCapsule) -> f32 {
    let ab = cap.b - cap.a;
    let ab_sq = ab.length_squared();
    let t = if ab_sq > 1e-10 {
        ((p - cap.a).dot(ab) / ab_sq).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let closest = cap.a + ab * t;
    let r = cap.ra + (cap.rb - cap.ra) * t;
    (r - p.distance(closest)).max(0.0)
}
