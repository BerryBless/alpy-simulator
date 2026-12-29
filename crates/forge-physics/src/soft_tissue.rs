use crate::pose::{DeformedSubMesh, PoseBuffer};
use crate::rig_resolver::UniversalRigMap;
use forge_assets::{ForgeActor, SurfaceRole};
use forge_core::{ForgeRanges, SoftPhysicsPreset, SoftTissueState, SoftTissueTelemetry};
use glam::{Vec3, Vec4};
use std::collections::HashMap;
use std::f32::consts::PI;

pub const WAVEFORM_LEN: usize = 240;
/// M4-14: Supports exact 15 FPS x 2.0x speed (`(1/15) * 2.0 * 240 = 32` substeps) with zero time loss!
const MAX_SUBSTEPS_PER_FRAME: usize = 36;
const MAX_SPEED_MS: f32 = 20.0;
/// Exact integer physics clock (`720_000` ticks/sec): divisible evenly by 240, 120, 60, 30, 20 Hz, 4.5s, and 0.90s!
pub const PHYS_TICKS_PER_SEC: u64 = 720_000;
pub const SUBSTEP_TICKS: u64 = PHYS_TICKS_PER_SEC / 240; // 3_000 exact!

#[derive(Debug, Clone)]
pub struct SoftNode {
    pub bone_name: String,
    pub bone_idx: usize,
    pub parent_idx: Option<usize>,
    pub is_virtual: bool,
    pub anchor_bone_idx: Option<usize>,
    pub virtual_local_offset: Vec3,
    pub virtual_disp: Vec3,
    pub region_idx: usize,
    pub base_freq_hz: f32,
    pub base_damping: f32,
    pub base_max_d: Vec3,
    pub base_grav_sag: f32,
    pub base_squash: f32,
    pub heatmap_radius: f32,
    pub neighbor_indices: Vec<usize>,
    pub sim_pos: Vec3,
    pub sim_vel: Vec3,
    pub last_target_pos: Vec3,
    pub current_disp_mm: f32,
    pub peak_disp_mm: f32,
}

/// Stage 30 Modifier: Unconditionally stable 240 Hz fixed-accumulator 5-zone coupled
/// 3-axis hyperelastic soft-tissue solver with exponential damping, parent-before-child
/// writeback, 6-component finiteness checks, and exact 60 Hz waveform ring buffer.
pub struct SoftTissue240HzSolver {
    pub nodes: Vec<SoftNode>,

    pub waveform_history: [[f32; WAVEFORM_LEN]; 5],
    pub history_head: usize,
    pub total_substeps: u64,
    substep_counter: u64,
    substep_window_peak: [f32; 5],
    accum_ticks: u64,

    pub telemetry: SoftTissueTelemetry,
    pub gpu_node_pos_radius: [Vec4; 24],
    pub gpu_node_disp_mm: [f32; 24],
    pub last_event_note: String,
}

impl Default for SoftTissue240HzSolver {
    fn default() -> Self {
        Self {
            nodes: Vec::new(),
            waveform_history: [[0.0; WAVEFORM_LEN]; 5],
            history_head: 0,
            total_substeps: 0,
            substep_counter: 0,
            substep_window_peak: [0.0; 5],
            accum_ticks: 0,
            telemetry: SoftTissueTelemetry::default(),
            gpu_node_pos_radius: [Vec4::ZERO; 24],
            gpu_node_disp_mm: [0.0; 24],
            last_event_note: "대기 중".to_string(),
        }
    }
}

impl SoftTissue240HzSolver {
    pub fn bind(&mut self, actor: &ForgeActor, pose: &PoseBuffer) {
        *self = Self::default();
        let skel = &actor.skeleton;

        #[allow(clippy::type_complexity)]
        let defs: [(&str, usize, f32, f32, [f32; 3], f32, f32, f32, &[&str]); 20] = [
            ("L_Breast1_sub02", 0, 5.2, 0.25, [0.012, 0.017, 0.014], 0.0035, 0.07, 0.095, &["L_Breast2_sub02", "L_Breast3_sub03"]),
            ("L_Breast2_sub02", 0, 4.4, 0.22, [0.015, 0.023, 0.017], 0.0055, 0.08, 0.105, &["L_Breast1_sub02", "L_Breast3_sub03"]),
            ("L_Breast3_sub03", 0, 3.9, 0.20, [0.017, 0.027, 0.020], 0.0070, 0.09, 0.115, &["L_Breast1_sub02", "L_Breast2_sub02"]),
            ("L_Breast_Nipple", 0, 6.5, 0.30, [0.003, 0.004, 0.003], 0.0005, 0.00, 0.055, &["L_Breast3_sub03"]),
            ("R_Breast1_sub02", 0, 5.2, 0.25, [0.012, 0.017, 0.014], 0.0035, 0.07, 0.095, &["R_Breast2_sub02", "R_Breast3_sub03"]),
            ("R_Breast2_sub02", 0, 4.4, 0.22, [0.015, 0.023, 0.017], 0.0055, 0.08, 0.105, &["R_Breast1_sub02", "R_Breast3_sub03"]),
            ("R_Breast3_sub03", 0, 3.9, 0.20, [0.017, 0.027, 0.020], 0.0070, 0.09, 0.115, &["R_Breast1_sub02", "R_Breast2_sub02"]),
            ("R_Breast_Nipple", 0, 6.5, 0.30, [0.003, 0.004, 0.003], 0.0005, 0.00, 0.055, &["R_Breast3_sub03"]),
            ("JIG_Butt_Dome_L", 1, 6.2, 0.28, [0.011, 0.018, 0.014], 0.0030, 0.07, 0.135, &["JIG_Butt_Cheek_L"]),
            ("JIG_Butt_Cheek_L", 1, 5.5, 0.26, [0.012, 0.021, 0.016], 0.0040, 0.08, 0.140, &["JIG_Butt_Dome_L"]),
            ("JIG_Butt_Dome_R", 1, 6.2, 0.28, [0.011, 0.018, 0.014], 0.0030, 0.07, 0.135, &["JIG_Butt_Cheek_R"]),
            ("JIG_Butt_Cheek_R", 1, 5.5, 0.26, [0.012, 0.021, 0.016], 0.0040, 0.08, 0.140, &["JIG_Butt_Dome_R"]),
            ("JIG_Belly_Lower", 2, 5.8, 0.34, [0.007, 0.013, 0.012], 0.0020, 0.05, 0.115, &["JIG_Belly_Upper"]),
            ("JIG_Belly_Upper", 2, 6.6, 0.38, [0.006, 0.011, 0.010], 0.0010, 0.04, 0.105, &["JIG_Belly_Lower"]),
            ("L_ThighFat2", 3, 7.5, 0.36, [0.008, 0.014, 0.010], 0.0020, 0.05, 0.120, &["JIG_Thigh_Rear_L"]),
            ("R_ThighFat2", 3, 7.5, 0.36, [0.008, 0.014, 0.010], 0.0020, 0.05, 0.120, &["JIG_Thigh_Rear_R"]),
            ("JIG_Thigh_Rear_L", 3, 7.0, 0.33, [0.009, 0.015, 0.012], 0.0020, 0.05, 0.125, &["L_ThighFat2"]),
            ("JIG_Thigh_Rear_R", 3, 7.0, 0.33, [0.009, 0.015, 0.012], 0.0020, 0.05, 0.125, &["R_ThighFat2"]),
            ("L_ArmFat_SS", 4, 8.4, 0.40, [0.007, 0.010, 0.007], 0.0010, 0.04, 0.080, &[]),
            ("R_ArmFat_SS", 4, 8.4, 0.40, [0.007, 0.010, 0.007], 0.0010, 0.04, 0.080, &[]),
        ];

        let mut raw_nbs: HashMap<String, Vec<String>> = HashMap::new();
        for (bname, reg, freq, damp, max_d, sag, sq, rad, nbs) in defs {
            let Some(bi) = skel.find(bname) else {
                continue;
            };
            let wp = pose.world_pos(bi);
            self.nodes.push(SoftNode {
                bone_name: bname.to_string(),
                bone_idx: bi,
                parent_idx: skel.bones[bi].parent,
                is_virtual: false,
                anchor_bone_idx: None,
                virtual_local_offset: Vec3::ZERO,
                virtual_disp: Vec3::ZERO,
                region_idx: reg,
                base_freq_hz: freq,
                base_damping: damp,
                base_max_d: Vec3::from_array(max_d),
                base_grav_sag: sag,
                base_squash: sq,
                heatmap_radius: rad,
                neighbor_indices: Vec::new(),
                sim_pos: wp,
                sim_vel: Vec3::ZERO,
                last_target_pos: wp,
                current_disp_mm: 0.0,
                peak_disp_mm: 0.0,
            });
            raw_nbs.insert(
                bname.to_string(),
                nbs.iter().map(|s| (*s).to_string()).collect(),
            );
        }

        // Universal Tier 1 + Tier 2 soft-tissue binding for ALL non-Alet rigs (Silver Palace UE5,
        // Endfield Bip001, VRM 1.0, Mixamo, Catalog GLB/FBX/Blend) without altering Alet's exact 20 nodes!
        if self.nodes.is_empty() {
            // Tier 1: Auto-discover real anatomical jiggle/soft bones on the skeleton (max 4 per zone
            // so rich breast/thigh chains never starve the remaining anatomical zones out of 24 slots!)
            let mut tier1_per_reg = [0usize; 5];
            for (bi, b) in skel.bones.iter().enumerate() {
                if self.nodes.len() >= 16 || !b.is_skinned {
                    continue;
                }
                let low = b.name.to_ascii_lowercase();
                if low.ends_with("_end")
                    || low.contains("nub")
                    || low.starts_with("ik_")
                    || low.starts_with("wp_")
                    || low.starts_with("cm_")
                    || low.starts_with("fixed_")
                    || low.starts_with("rbf_")
                    || low.contains("face")
                    || low.contains("cheek")
                    || low.contains("button")
                    || low.contains("daizi")
                    || low.contains("bowknot")
                    || low.contains("ribbon")
                    || low.contains("cloth")
                    || low.contains("strap")
                    || low.contains("chain")
                    || low.contains("lace")
                    || low.contains("frill")
                    || low.contains("tassel")
                {
                    continue;
                }
                let reg_params: Option<(usize, f32, f32, [f32; 3], f32, f32, f32)> =
                    if low.contains("breast")
                        || low.contains("bust")
                        || low.contains("xiong")
                        || low.contains("boob")
                        || low.contains("mune")
                        || low.contains("oppai")
                        || low.starts_with("dyn_chest")
                        || low.starts_with("chestup")
                        || (low.starts_with("chest_")
                            && (low.ends_with("_l") || low.ends_with("_r")))
                    {
                        Some((0, 4.5, 0.24, [0.014, 0.022, 0.016], 0.0045, 0.07, 0.105))
                    } else if low.contains("butt")
                        || low.contains("glute")
                        || low.contains("shiri")
                        || ((low.contains("dyn_body_thigh") || low.contains("body_thigh"))
                            && low.contains("bck"))
                    {
                        Some((1, 5.8, 0.27, [0.011, 0.018, 0.014], 0.0030, 0.06, 0.130))
                    } else if low.contains("belly")
                        || low.contains("stomach")
                        || low.contains("abdomen")
                        || low.contains("dyn_body_spine")
                    {
                        Some((2, 6.0, 0.34, [0.007, 0.012, 0.011], 0.0018, 0.04, 0.110))
                    } else if low.contains("dyn_body_thigh")
                        || low.contains("body_thigh")
                        || low.contains("thighfat")
                        || low.contains("thigh_jiggle")
                    {
                        Some((3, 7.2, 0.34, [0.008, 0.014, 0.010], 0.0020, 0.04, 0.120))
                    } else if low.contains("armfat")
                        || low.contains("bicep")
                        || low.contains("tricep")
                    {
                        Some((4, 8.2, 0.40, [0.007, 0.010, 0.007], 0.0010, 0.03, 0.080))
                    } else {
                        None
                    };
                if let Some((reg, freq, damp, max_d, sag, sq, rad)) = reg_params {
                    if tier1_per_reg[reg] >= 4 {
                        continue;
                    }
                    tier1_per_reg[reg] += 1;
                    let wp = pose.world_pos(bi);
                    self.nodes.push(SoftNode {
                        bone_name: b.name.clone(),
                        bone_idx: bi,
                        parent_idx: b.parent,
                        is_virtual: false,
                        anchor_bone_idx: None,
                        virtual_local_offset: Vec3::ZERO,
                        virtual_disp: Vec3::ZERO,
                        region_idx: reg,
                        base_freq_hz: freq,
                        base_damping: damp,
                        base_max_d: Vec3::from_array(max_d),
                        base_grav_sag: sag,
                        base_squash: sq,
                        heatmap_radius: rad,
                        neighbor_indices: Vec::new(),
                        sim_pos: wp,
                        sim_vel: Vec3::ZERO,
                        last_target_pos: wp,
                        current_disp_mm: 0.0,
                        peak_disp_mm: 0.0,
                    });
                }
            }

            // Tier 2: Synthesize lightweight surface-anchored virtual soft nodes for any uncovered
            // anatomical zone (0=breast, 1=butt, 2=belly, 3=thigh, 4=arm) oriented cleanly by the
            // rig's true `(char_left, char_forward)` heading so EVERY character (facing +Z or -Z!)
            // responds to live motion inertia, shockwaves, and `[2] 찌르기`!
            let rig = UniversalRigMap::resolve(actor);
            let (char_left, char_fwd) = rig.char_axes(actor);
            let char_off = |left_m: f32, up_m: f32, fwd_m: f32| -> Vec3 {
                char_left * left_m + Vec3::Y * up_m + char_fwd * fwd_m
            };
            let h = actor.height().clamp(0.8, 2.4);
            let s = h / 1.62;
            let cx = 0.5 * (actor.bounds_min.x + actor.bounds_max.x);
            let cz = 0.5 * (actor.bounds_min.z + actor.bounds_max.z);
            let y0 = actor.bounds_min.y + pose.root_y_offset;
            let mut has_reg = [false; 5];
            for n in &self.nodes {
                has_reg[n.region_idx] = true;
            }
            let push_virtual = |nodes: &mut Vec<SoftNode>,
                                name: &str,
                                anchor: Option<usize>,
                                world_pt: Vec3,
                                reg: usize,
                                freq: f32,
                                damp: f32,
                                max_d: [f32; 3],
                                sag: f32,
                                rad: f32| {
                if nodes.len() >= 24 {
                    return;
                }
                let local_off = match anchor {
                    Some(ab) => pose.world_mats[ab].inverse().transform_point3(world_pt),
                    None => world_pt - Vec3::Y * pose.root_y_offset,
                };
                nodes.push(SoftNode {
                    bone_name: name.to_string(),
                    bone_idx: anchor.unwrap_or(0),
                    parent_idx: None,
                    is_virtual: true,
                    anchor_bone_idx: anchor,
                    virtual_local_offset: local_off,
                    virtual_disp: Vec3::ZERO,
                    region_idx: reg,
                    base_freq_hz: freq,
                    base_damping: damp,
                    base_max_d: Vec3::from_array(max_d),
                    base_grav_sag: sag,
                    base_squash: 0.0,
                    heatmap_radius: rad,
                    neighbor_indices: Vec::new(),
                    sim_pos: world_pt,
                    sim_vel: Vec3::ZERO,
                    last_target_pos: world_pt,
                    current_disp_mm: 0.0,
                    peak_disp_mm: 0.0,
                });
            };

            if !has_reg[0] {
                let anchor = rig.chest.or(rig.spine);
                let base = anchor
                    .map(|b| pose.world_pos(b))
                    .unwrap_or(Vec3::new(cx, y0 + 0.72 * h, cz));
                push_virtual(
                    &mut self.nodes,
                    "Virtual_Breast_L",
                    anchor,
                    base + char_off(0.085 * s, 0.03 * s, 0.115 * s),
                    0,
                    4.4,
                    0.23,
                    [0.015, 0.022, 0.018],
                    0.004,
                    0.105 * s,
                );
                push_virtual(
                    &mut self.nodes,
                    "Virtual_Breast_R",
                    anchor,
                    base + char_off(-0.085 * s, 0.03 * s, 0.115 * s),
                    0,
                    4.4,
                    0.23,
                    [0.015, 0.022, 0.018],
                    0.004,
                    0.105 * s,
                );
            }
            if !has_reg[1] {
                let anchor = rig.hips;
                let base = anchor
                    .map(|b| pose.world_pos(b))
                    .unwrap_or(Vec3::new(cx, y0 + 0.54 * h, cz));
                push_virtual(
                    &mut self.nodes,
                    "Virtual_Butt_L",
                    anchor,
                    base + char_off(0.090 * s, -0.04 * s, -0.115 * s),
                    1,
                    5.6,
                    0.26,
                    [0.012, 0.019, 0.015],
                    0.003,
                    0.130 * s,
                );
                push_virtual(
                    &mut self.nodes,
                    "Virtual_Butt_R",
                    anchor,
                    base + char_off(-0.090 * s, -0.04 * s, -0.115 * s),
                    1,
                    5.6,
                    0.26,
                    [0.012, 0.019, 0.015],
                    0.003,
                    0.130 * s,
                );
            }
            if !has_reg[2] {
                let anchor = rig.spine.or(rig.hips);
                let base = anchor
                    .map(|b| pose.world_pos(b))
                    .unwrap_or(Vec3::new(cx, y0 + 0.62 * h, cz));
                push_virtual(
                    &mut self.nodes,
                    "Virtual_Belly",
                    anchor,
                    base + char_off(0.0, 0.01 * s, 0.095 * s),
                    2,
                    6.0,
                    0.34,
                    [0.008, 0.013, 0.012],
                    0.0018,
                    0.110 * s,
                );
            }
            if !has_reg[3] {
                let l_base = rig
                    .l_thigh
                    .map(|b| {
                        let pt = pose.world_pos(b);
                        rig.l_shin
                            .map(|k| pt.lerp(pose.world_pos(k), 0.35))
                            .unwrap_or(pt + Vec3::new(0.0, -0.15 * s, 0.0))
                    })
                    .unwrap_or(Vec3::new(cx, y0 + 0.42 * h, cz) + char_off(0.095 * s, 0.0, 0.0));
                let r_base = rig
                    .r_thigh
                    .map(|b| {
                        let pt = pose.world_pos(b);
                        rig.r_shin
                            .map(|k| pt.lerp(pose.world_pos(k), 0.35))
                            .unwrap_or(pt + Vec3::new(0.0, -0.15 * s, 0.0))
                    })
                    .unwrap_or(Vec3::new(cx, y0 + 0.42 * h, cz) + char_off(-0.095 * s, 0.0, 0.0));
                push_virtual(
                    &mut self.nodes,
                    "Virtual_Thigh_L",
                    rig.l_thigh,
                    l_base + char_off(0.03 * s, 0.0, 0.045 * s),
                    3,
                    7.0,
                    0.33,
                    [0.009, 0.015, 0.012],
                    0.002,
                    0.120 * s,
                );
                push_virtual(
                    &mut self.nodes,
                    "Virtual_Thigh_R",
                    rig.r_thigh,
                    r_base + char_off(-0.03 * s, 0.0, 0.045 * s),
                    3,
                    7.0,
                    0.33,
                    [0.009, 0.015, 0.012],
                    0.002,
                    0.120 * s,
                );
            }
            if !has_reg[4] {
                if let Some(la) = rig.l_upper_arm {
                    push_virtual(
                        &mut self.nodes,
                        "Virtual_Arm_L",
                        Some(la),
                        pose.world_pos(la) + char_off(0.06 * s, -0.04 * s, 0.0),
                        4,
                        8.2,
                        0.38,
                        [0.007, 0.010, 0.007],
                        0.001,
                        0.080 * s,
                    );
                }
                if let Some(ra) = rig.r_upper_arm {
                    push_virtual(
                        &mut self.nodes,
                        "Virtual_Arm_R",
                        Some(ra),
                        pose.world_pos(ra) + char_off(-0.06 * s, -0.04 * s, 0.0),
                        4,
                        8.2,
                        0.38,
                        [0.007, 0.010, 0.007],
                        0.001,
                        0.080 * s,
                    );
                }
            }

            // Couple same-region nodes as wave neighbors
            let n_len = self.nodes.len();
            for i in 0..n_len {
                for j in 0..n_len {
                    if i != j && self.nodes[i].region_idx == self.nodes[j].region_idx {
                        self.nodes[i].neighbor_indices.push(j);
                    }
                }
            }
        }

        // Topological bone index order guarantees parent writes BEFORE child (`L_Breast3_sub03` before `L_Breast_Nipple`)!
        self.nodes.sort_by_key(|n| (n.is_virtual, n.bone_idx));

        let idx_map: HashMap<String, usize> = self
            .nodes
            .iter()
            .enumerate()
            .map(|(i, n)| (n.bone_name.clone(), i))
            .collect();
        for i in 0..self.nodes.len() {
            if let Some(nbs) = raw_nbs.get(&self.nodes[i].bone_name) {
                self.nodes[i].neighbor_indices = nbs
                    .iter()
                    .filter_map(|nb| idx_map.get(nb).copied())
                    .collect();
            }
        }
        self.telemetry.active_nodes = self.nodes.len();
        self.refresh_gpu_buffers();
    }

    pub fn reset_peaks(&mut self) {
        self.telemetry.peak_disp_mm = [0.0; 5];
        self.telemetry.peak_vel_ms = [0.0; 5];
        for n in &mut self.nodes {
            n.peak_disp_mm = 0.0;
        }
        self.waveform_history = [[0.0; WAVEFORM_LEN]; 5];
        self.substep_window_peak = [0.0; 5];
        self.substep_counter = 0;
        self.accum_ticks = 0;
    }

    #[inline]
    fn node_target_world(n: &SoftNode, pose: &PoseBuffer) -> Vec3 {
        if !n.is_virtual {
            pose.world_pos(n.bone_idx)
        } else if let Some(ab) = n.anchor_bone_idx {
            pose.world_mats[ab].transform_point3(n.virtual_local_offset)
        } else {
            n.virtual_local_offset + Vec3::Y * pose.root_y_offset
        }
    }

    pub fn has_virtual_nodes(&self) -> bool {
        self.nodes.iter().any(|n| n.is_virtual)
    }

    /// Smooth Gaussian radial vertex deformation for surface-anchored virtual soft-tissue nodes
    /// (zero overhead on Alet / pure-bone rigs where `has_virtual_nodes() == false`).
    pub fn apply_virtual_deform_to_submeshes(
        &self,
        actor: &ForgeActor,
        deformed: &mut [DeformedSubMesh],
    ) {
        let active: Vec<(Vec3, Vec3, f32)> = self
            .nodes
            .iter()
            .filter(|n| n.is_virtual && n.virtual_disp.length_squared() > 1e-10)
            .map(|n| (n.last_target_pos, n.virtual_disp, n.heatmap_radius.max(0.05)))
            .collect();
        if active.is_empty() {
            return;
        }
        for (sm, def) in actor.submeshes.iter().zip(deformed.iter_mut()) {
            let role = actor
                .materials
                .get(sm.material_index)
                .map(|m| m.surface_role)
                .unwrap_or(SurfaceRole::Fabric);
            if matches!(
                role,
                SurfaceRole::Hair
                    | SurfaceRole::Iris
                    | SurfaceRole::EyeCorneaCatchlight
                    | SurfaceRole::Detail
            ) {
                continue;
            }
            // Pre-identify loose cloth bones so virtual soft-tissue nodes NEVER yank loose skirts/feathers!
            let loose_cloth_bone: Vec<bool> = actor
                .skeleton
                .bones
                .iter()
                .map(|b| crate::hair_sim::is_loose_cloth_bone_name(&b.name))
                .collect();
            for (vi, vp) in def.positions.iter_mut().enumerate() {
                if sm.is_skinned {
                    let j = sm.skin_joints[vi];
                    let w = sm.skin_weights[vi];
                    let cw: f32 = (0..4)
                        .filter(|&k| loose_cloth_bone.get(j[k] as usize).copied().unwrap_or(false))
                        .map(|k| w[k])
                        .sum();
                    if cw > 0.05 {
                        continue;
                    }
                }
                let mut total_d = Vec3::ZERO;
                for &(center, disp, rad) in &active {
                    let cut = rad * 2.2;
                    let d2 = vp.distance_squared(center);
                    if d2 < cut * cut {
                        let inv_2s2 = 1.0 / (2.0 * rad * rad * 0.65);
                        let w = (-d2 * inv_2s2).exp();
                        total_d += disp * w;
                    }
                }
                if total_d.length_squared() > 1e-12 && total_d.is_finite() {
                    *vp += total_d.clamp_length_max(0.025);
                }
            }
        }
    }

    pub fn resync_to_pose(&mut self, actor: &ForgeActor, pose: &mut PoseBuffer) {
        self.accum_ticks = 0;
        self.substep_window_peak = [0.0; 5];
        self.substep_counter = 0;
        // M4-03 + M5-03: Never overwrite pose.local_pos/local_scale/local_rot during resync!
        // Only snap dynamic spring state cleanly to the current animated/overridden pose!
        pose.recompute_world(actor);

        for n in &mut self.nodes {
            let wp = Self::node_target_world(n, pose);
            n.sim_pos = wp;
            n.last_target_pos = wp;
            n.sim_vel = Vec3::ZERO;
            n.virtual_disp = Vec3::ZERO;
            n.current_disp_mm = 0.0;
        }
        self.telemetry.live_disp_mm = [0.0; 5];
        self.refresh_gpu_buffers();
    }

    /// H2-02: Resets waveform history, peaks, counters, and dynamic spring state for pool reuse.
    pub fn reset_for_pool_reuse(&mut self, actor: &ForgeActor, pose: &mut PoseBuffer) {
        self.reset_peaks();
        self.history_head = 0;
        self.total_substeps = 0;
        self.telemetry.nan_count = 0;
        self.last_event_note = "대기 중".to_string();
        self.resync_to_pose(actor, pose);
    }

    pub fn inject_global_shockwave(&mut self, strength: f32) {
        let s = strength.clamp(0.0, ForgeRanges::MAX_SHOCKWAVE_STRENGTH);
        for n in &mut self.nodes {
            let sx = if n.bone_name.starts_with("L_") || n.bone_name.ends_with("_L") {
                1.0
            } else {
                -1.0
            };
            n.sim_vel = (n.sim_vel + Vec3::new(sx * 0.25, -1.65, 0.35) * s)
                .clamp_length_max(MAX_SPEED_MS);
        }
        self.last_event_note = format!("전신 충격파 ({s:.1}x)");
    }

    pub fn try_poke_ray(
        &mut self,
        ray_origin: Vec3,
        ray_dir: Vec3,
        drag_world: Vec3,
        strength: f32,
    ) -> Option<String> {
        let dir = ray_dir.normalize_or_zero();
        if dir.length_squared() < 1e-6 {
            return None;
        }
        let mut best: Option<usize> = None;
        let mut best_dist = 0.18f32;
        for (i, n) in self.nodes.iter().enumerate() {
            let to_p = n.sim_pos - ray_origin;
            if to_p.dot(dir) < 0.0 {
                continue;
            }
            let d = dir.cross(to_p).length();
            if d < best_dist {
                best_dist = d;
                best = Some(i);
            }
        }
        // Fallback: if dragging anywhere near the character torso/limbs (within 0.30 m), engage closest node!
        if best.is_none() {
            let mut fb_dist = 0.30f32;
            for (i, n) in self.nodes.iter().enumerate() {
                let to_p = n.sim_pos - ray_origin;
                if to_p.dot(dir) < 0.0 {
                    continue;
                }
                let d = dir.cross(to_p).length();
                if d < fb_dist {
                    fb_dist = d;
                    best = Some(i);
                }
            }
        }
        let hit_idx = best?;
        let imp = (dir * 0.65 + drag_world * 4.5 + Vec3::NEG_Y * 0.25) * strength;
        self.nodes[hit_idx].sim_vel =
            (self.nodes[hit_idx].sim_vel + imp).clamp_length_max(MAX_SPEED_MS);
        let nbs = self.nodes[hit_idx].neighbor_indices.clone();
        for nb in nbs {
            self.nodes[nb].sim_vel =
                (self.nodes[nb].sim_vel + imp * 0.65).clamp_length_max(MAX_SPEED_MS);
        }
        let hit_name = self.nodes[hit_idx].bone_name.clone();
        self.last_event_note = format!("터치 충격: {hit_name}");
        Some(hit_name)
    }

    pub fn step_and_writeback(
        &mut self,
        actor: &ForgeActor,
        pose: &mut PoseBuffer,
        state: &SoftTissueState,
        mass_scales: &[f32; 5],
        raw_dt: f32,
        time_scale: f32,
        paused: bool,
    ) {
        let n_count = self.nodes.len();
        if n_count == 0 {
            return;
        }
        if !state.enabled || state.preset == SoftPhysicsPreset::Off {
            self.resync_to_pose(actor, pose);
            return;
        }

        // M4-14: Unified ForgeRanges::MAX_STEP_DT (1/15s) matching external motion & IK!
        let dt = raw_dt.clamp(0.0, ForgeRanges::MAX_STEP_DT)
            * time_scale.clamp(ForgeRanges::MIN_TIME_SCALE, ForgeRanges::MAX_TIME_SCALE);

        // Read clean skeleton target world positions (before soft-tissue offsets)
        let targets: Vec<Vec3> = self
            .nodes
            .iter()
            .map(|n| Self::node_target_world(n, pose))
            .collect();

        let mut steps_executed = 0usize;
        if !paused && dt > 1e-6 {
            // Exact integer-tick accumulator (eliminates f32 drift: 20 FPS * 2x * 90f == 2,160 exact substeps!)
            let dt_ticks = (dt as f64 * PHYS_TICKS_PER_SEC as f64).round().max(0.0) as u64;
            let max_ticks = (MAX_SUBSTEPS_PER_FRAME as u64) * SUBSTEP_TICKS;
            self.accum_ticks = self.accum_ticks.saturating_add(dt_ticks).min(max_ticks);
            let steps = (self.accum_ticks / SUBSTEP_TICKS) as usize;
            self.accum_ticks -= (steps as u64) * SUBSTEP_TICKS;
            steps_executed = steps;
            self.total_substeps += steps as u64;

            let mut eq_targets = vec![Vec3::ZERO; n_count];
            let mut rel_disps = vec![Vec3::ZERO; n_count];

            for s in 0..steps {
                let u = (s + 1) as f32 / steps as f32;
                for i in 0..n_count {
                    let nd = &self.nodes[i];
                    let rp = &state.regions[nd.region_idx];
                    let sm = mass_scales[nd.region_idx].max(0.6);
                    let tp = nd.last_target_pos.lerp(targets[i], u);
                    let sag = nd.base_grav_sag * state.gravity_scale * sm * rp.intensity;
                    eq_targets[i] = tp + Vec3::NEG_Y * sag;
                    rel_disps[i] = nd.sim_pos - eq_targets[i];
                }

                for i in 0..n_count {
                    let reg = self.nodes[i].region_idx;
                    let rp = &state.regions[reg];
                    let tp = self.nodes[i].last_target_pos.lerp(targets[i], u);
                    if rp.intensity <= 0.001 || rp.max_disp_scale <= 0.001 {
                        self.nodes[i].sim_pos = tp;
                        self.nodes[i].sim_vel = Vec3::ZERO;
                        continue;
                    }

                    let sm = mass_scales[reg].max(0.6);
                    let freq = self.nodes[i].base_freq_hz
                        * rp.stiffness_scale.clamp(ForgeRanges::MIN_STIFFNESS, ForgeRanges::MAX_STIFFNESS)
                        / sm.sqrt();
                    let omega = 2.0 * PI * freq.max(1.2);
                    let zeta = (self.nodes[i].base_damping * rp.damping_scale).clamp(0.12, 1.8);
                    let d_eq = rel_disps[i];
                    let md = (self.nodes[i].base_max_d
                        * (rp.max_disp_scale * rp.intensity * sm.sqrt()))
                    .max(Vec3::splat(0.002));

                    let d_from_t = self.nodes[i].sim_pos - tp;
                    let r2 = ((d_from_t.x / md.x).powi(2)
                        + (d_from_t.y / md.y).powi(2)
                        + (d_from_t.z / md.z).powi(2))
                    .min(2.25);
                    let stiff_mult = 1.0 + 2.8 * r2 * r2;
                    let damp_mult = 1.0 + 1.4 * r2;

                    let mut spring_acc = -(omega * omega * stiff_mult) * d_eq;
                    if !self.nodes[i].neighbor_indices.is_empty() {
                        let mut avg_nb = Vec3::ZERO;
                        for &ni in &self.nodes[i].neighbor_indices {
                            avg_nb += rel_disps[ni];
                        }
                        avg_nb /= self.nodes[i].neighbor_indices.len() as f32;
                        spring_acc += (state.coupling * omega * omega) * (avg_nb - d_eq);
                    }

                    // Soft anatomical ribcage / pelvis barrier
                    if reg == 0 && d_from_t.z < -md.z * 0.36 {
                        spring_acc.z -= (omega * omega * 4.0) * (d_from_t.z + md.z * 0.36);
                    } else if reg == 1 && d_from_t.z > md.z * 0.38 {
                        spring_acc.z -= (omega * omega * 4.0) * (d_from_t.z - md.z * 0.38);
                    } else if reg == 2 && d_from_t.z < -md.z * 0.35 {
                        spring_acc.z -= (omega * omega * 4.0) * (d_from_t.z + md.z * 0.35);
                    }

                    spring_acc = spring_acc.clamp_length_max(2500.0);
                    let decay = (-2.0 * zeta * omega * damp_mult * ForgeRanges::SUB_DT).exp();
                    let next_vel = ((self.nodes[i].sim_vel + spring_acc * ForgeRanges::SUB_DT)
                        * decay)
                        .clamp_length_max(MAX_SPEED_MS);
                    let mut next_pos = self.nodes[i].sim_pos + next_vel * ForgeRanges::SUB_DT;
                    let mut final_vel = next_vel;

                    let d_tot = next_pos - tp;
                    let n2 = (d_tot.x / (md.x * 1.15)).powi(2)
                        + (d_tot.y / (md.y * 1.15)).powi(2)
                        + (d_tot.z / (md.z * 1.15)).powi(2);
                    if n2 > 1.0 {
                        let inv = 1.0 / n2.sqrt();
                        next_pos = tp + d_tot * inv;
                        final_vel *= 0.78;
                    }

                    if !next_pos.is_finite() || !final_vel.is_finite() {
                        self.telemetry.nan_count += 1;
                        self.nodes[i].sim_pos = tp;
                        self.nodes[i].sim_vel = Vec3::ZERO;
                    } else {
                        self.nodes[i].sim_pos = next_pos;
                        self.nodes[i].sim_vel = final_vel;
                    }
                }

                // 4-substep peak envelope into 60 Hz oscilloscope so fast 240 Hz peaks are NEVER missed!
                // M-01: Track BOTH peak displacement AND peak velocity inside the 240 Hz substep loop!
                for i in 0..n_count {
                    let nd = &mut self.nodes[i];
                    let tp = nd.last_target_pos.lerp(targets[i], u);
                    let d_mm = (nd.sim_pos - tp).length() * 1000.0;
                    let vel_ms = nd.sim_vel.length();
                    let r = nd.region_idx;
                    self.substep_window_peak[r] = self.substep_window_peak[r].max(d_mm);
                    nd.peak_disp_mm = nd.peak_disp_mm.max(d_mm);
                    self.telemetry.peak_disp_mm[r] = self.telemetry.peak_disp_mm[r].max(d_mm);
                    self.telemetry.peak_vel_ms[r] = self.telemetry.peak_vel_ms[r].max(vel_ms);
                }
                self.substep_counter += 1;
                if (self.substep_counter & 3) == 0 {
                    for r in 0..5 {
                        self.waveform_history[r][self.history_head] = self.substep_window_peak[r];
                        self.substep_window_peak[r] = 0.0;
                    }
                    self.history_head = (self.history_head + 1) % WAVEFORM_LEN;
                }
            }
        }

        // Parent-before-child writeback using exact updated parent world inverse!
        self.telemetry.live_disp_mm = [0.0; 5];
        for i in 0..n_count {
            let nd = &mut self.nodes[i];
            let rp = &state.regions[nd.region_idx];
            if steps_executed > 0 {
                nd.last_target_pos = targets[i];
            }
            if rp.intensity <= 0.001 || rp.max_disp_scale <= 0.001 {
                nd.sim_pos = targets[i];
                nd.sim_vel = Vec3::ZERO;
                nd.last_target_pos = targets[i];
            }

            let d_world = nd.sim_pos - targets[i];
            let d_mm = d_world.length() * 1000.0;
            let vel_ms = nd.sim_vel.length();
            nd.current_disp_mm = d_mm;
            nd.peak_disp_mm = nd.peak_disp_mm.max(d_mm);
            self.telemetry.live_disp_mm[nd.region_idx] =
                self.telemetry.live_disp_mm[nd.region_idx].max(d_mm);
            self.telemetry.peak_disp_mm[nd.region_idx] =
                self.telemetry.peak_disp_mm[nd.region_idx].max(d_mm);
            self.telemetry.peak_vel_ms[nd.region_idx] =
                self.telemetry.peak_vel_ms[nd.region_idx].max(vel_ms);

            if nd.is_virtual {
                nd.virtual_disp = d_world;
                continue;
            }

            // Convert world sim_pos into current parent bone local space
            let local_pos = match nd.parent_idx {
                Some(pi) => pose.world_mats[pi].inverse().transform_point3(nd.sim_pos),
                None => nd.sim_pos - Vec3::Y * pose.root_y_offset,
            };
            pose.local_pos[nd.bone_idx] = local_pos;

            // Volume-preserving squash & stretch (det(S) == 1)
            if nd.base_squash > 1e-4 && rp.intensity > 0.001 && rp.max_disp_scale > 0.001 {
                let mdy = (nd.base_max_d.y * rp.max_disp_scale).max(0.005);
                let strain = 0.10 * ((nd.base_squash / 0.10) * (d_world.y / mdy) * rp.intensity).tanh();
                let sv = (1.0 + strain).clamp(0.88, 1.12);
                let sl = 1.0 / sv.sqrt();
                pose.local_scale[nd.bone_idx] =
                    actor.skeleton.bones[nd.bone_idx].rest_local_scale * Vec3::new(sl, sv, sl);
            }

            // Recompute THIS bone's world matrix immediately so children (`Nipple`) read updated parent!
            let b = &actor.skeleton.bones[nd.bone_idx];
            let loc = glam::Mat4::from_scale_rotation_translation(
                pose.local_scale[nd.bone_idx],
                pose.local_rot[nd.bone_idx],
                pose.local_pos[nd.bone_idx],
            );
            pose.world_mats[nd.bone_idx] = match b.parent {
                Some(pi) => pose.world_mats[pi] * loc,
                None => glam::Mat4::from_translation(Vec3::Y * pose.root_y_offset) * loc,
            };
        }

        pose.recompute_world(actor);
        self.refresh_gpu_buffers();
    }

    pub fn refresh_gpu_buffers(&mut self) {
        self.gpu_node_pos_radius = [Vec4::ZERO; 24];
        self.gpu_node_disp_mm = [0.0; 24];
        for (i, n) in self.nodes.iter().take(24).enumerate() {
            self.gpu_node_pos_radius[i] =
                Vec4::new(n.sim_pos.x, n.sim_pos.y, n.sim_pos.z, n.heatmap_radius);
            self.gpu_node_disp_mm[i] = n.current_disp_mm;
        }
    }
}
