use forge_assets::ForgeActor;
use std::collections::HashSet;

/// Universal anatomical bone resolution across Alet, Silver Palace (UE5), Endfield (Bip001),
/// VRM 1.0, Mixamo, Unity Humanoid, MMD, and generic Blender/glTF rigs.
#[derive(Debug, Clone, Copy, Default)]
pub struct UniversalRigMap {
    pub hips: Option<usize>,
    pub spine: Option<usize>,
    pub chest: Option<usize>,
    pub neck: Option<usize>,
    pub head: Option<usize>,
    pub l_clavicle: Option<usize>,
    pub r_clavicle: Option<usize>,
    pub l_upper_arm: Option<usize>,
    pub r_upper_arm: Option<usize>,
    pub l_forearm: Option<usize>,
    pub r_forearm: Option<usize>,
    pub l_hand: Option<usize>,
    pub r_hand: Option<usize>,
    pub l_thigh: Option<usize>,
    pub r_thigh: Option<usize>,
    pub l_shin: Option<usize>,
    pub r_shin: Option<usize>,
    pub l_foot: Option<usize>,
    pub r_foot: Option<usize>,
    pub l_toe: Option<usize>,
    pub r_toe: Option<usize>,
}

fn is_helper_or_secondary_bone(low: &str) -> bool {
    low.starts_with("ik_")
        || low.ends_with("_ik")
        || low.contains("_ik_")
        || low.starts_with("dyn_")
        || low.starts_with("wp_")
        || low.starts_with("cm_")
        || low.starts_with("jig_")
        || low.starts_with("slot_")
        || low.starts_with("face_")
        || low.contains("twist")
        || low.contains("corrective")
        || low.contains("_fix")
        || low.contains("nub")
        || low.ends_with("_end")
        || low.contains("_tip")
        || low.contains("helper")
        || low.contains("roll")
        || low.contains("breast")
        || low.contains("bust")
        || low.contains("xiong")
        || low.contains("tankhead")
        || low.contains("highlight")
        || low.contains("knee")
        || low.contains("bicep")
        || low.contains("tricep")
        || low.contains("_bck_")
        || low.contains("_ft_")
        || low.contains("_in_")
        || low.contains("_out_")
        || low.contains("skirt")
        || low.contains("hair")
        || low.contains("cloth")
        || low.contains("ribbon")
}

fn strip_rig_prefix(low: &str) -> &str {
    for pfx in [
        "mixamorig:",
        "mixamorig_",
        "bip001_",
        "bip001 ",
        "bip01_",
        "bip01 ",
        "cc_base_",
        "valvebiped.bip01_",
        "def-",
        "def_",
        "j_bip_c_",
        "j_bip_l_",
        "j_bip_r_",
    ] {
        if let Some(rest) = low.strip_prefix(pfx) {
            return rest;
        }
    }
    low
}

impl UniversalRigMap {
    pub fn resolve(actor: &ForgeActor) -> Self {
        let skel = &actor.skeleton;
        // Precompute lowercase bone names & helper flags ONCE per resolve (avoids millions of
        // heap allocations on large Mixamo/UE5/custom rigs!).
        let bone_meta: Vec<(String, bool)> = skel
            .bones
            .iter()
            .map(|b| {
                let bl = b.name.to_ascii_lowercase();
                let helper = is_helper_or_secondary_bone(&bl);
                (bl, helper)
            })
            .collect();
        let find_exact_or_vrm = |exact_names: &[&str], vrm_keys: &[&str]| -> Option<usize> {
            // 1. Exact case-sensitive match (fast path, preserves Alet 100%)
            for &n in exact_names {
                if let Some(i) = skel.find(n) {
                    return Some(i);
                }
            }
            // 2. VRM 1.0 humanoid metadata
            if let Some(vrm) = actor.vrm_meta.as_ref() {
                for &k in vrm_keys {
                    if let Some(&i) = vrm.humanoid_bones.get(k) {
                        return Some(i);
                    }
                }
            }
            // 3. Case-insensitive exact match (excluding obvious helper/secondary bones)
            for &n in exact_names {
                let target = n.to_ascii_lowercase();
                if let Some(i) = bone_meta.iter().position(|(bl, helper)| {
                    !*helper && (bl.as_str() == target || strip_rig_prefix(bl) == target)
                }) {
                    return Some(i);
                }
            }
            None
        };

        let hips = find_exact_or_vrm(
            &[
                "M_Hips",
                "Hips",
                "hips",
                "pelvis",
                "Pelvis",
                "Bip001_Pelvis",
                "Bip01_Pelvis",
                "Waist",
                "Center",
                "腰",
                "下半身",
                "センター",
            ],
            &["hips"],
        );
        let spine = find_exact_or_vrm(
            &[
                "M_Spine2",
                "spine_01",
                "Spine",
                "spine",
                "Bip001_Spine",
                "M_Spine1",
                "spine_02",
                "Spine1",
                "Bip001_Spine1",
                "M_Spine3",
                "上半身",
            ],
            &["spine"],
        );
        let chest = find_exact_or_vrm(
            &[
                "M_Spine4",
                "M_Spine3",
                "spine_03",
                "Bip001_Spine2",
                "UpperChest",
                "upperChest",
                "Chest",
                "chest",
                "Spine2",
                "spine_02",
                "Bip001_Spine1",
                "上半身2",
            ],
            &["upperChest", "chest", "spine"],
        );
        let neck = find_exact_or_vrm(
            &["M_Neck", "neck_01", "Bip001_Neck", "Neck", "neck", "Neck1", "首"],
            &["neck"],
        );
        let head = find_exact_or_vrm(
            &["M_Head", "head", "Bip001_Head", "Head", "頭"],
            &["head"],
        );
        let l_clavicle = find_exact_or_vrm(
            &[
                "L_Clavicle",
                "clavicle_l",
                "Bip001_L_Clavicle",
                "LeftShoulder",
                "leftShoulder",
                "Shoulder_L",
                "L_Shoulder",
                "左肩",
            ],
            &["leftShoulder"],
        );
        let r_clavicle = find_exact_or_vrm(
            &[
                "R_Clavicle",
                "clavicle_r",
                "Bip001_R_Clavicle",
                "RightShoulder",
                "rightShoulder",
                "Shoulder_R",
                "R_Shoulder",
                "右肩",
            ],
            &["rightShoulder"],
        );
        let l_upper_arm = find_exact_or_vrm(
            &[
                "L_UpperArm",
                "upperarm_l",
                "Bip001_L_UpperArm",
                "LeftUpperArm",
                "leftUpperArm",
                "LeftArm",
                "UpperArm_L",
                "Arm_L",
                "左腕",
            ],
            &["leftUpperArm"],
        );
        let r_upper_arm = find_exact_or_vrm(
            &[
                "R_UpperArm",
                "upperarm_r",
                "Bip001_R_UpperArm",
                "RightUpperArm",
                "rightUpperArm",
                "RightArm",
                "UpperArm_R",
                "Arm_R",
                "右腕",
            ],
            &["rightUpperArm"],
        );
        let l_forearm = find_exact_or_vrm(
            &[
                "L_Forearm",
                "lowerarm_l",
                "Bip001_L_Forearm",
                "LeftLowerArm",
                "leftLowerArm",
                "LeftForeArm",
                "Forearm_L",
                "LowerArm_L",
                "左ひじ",
                "左肘",
            ],
            &["leftLowerArm"],
        );
        let r_forearm = find_exact_or_vrm(
            &[
                "R_Forearm",
                "lowerarm_r",
                "Bip001_R_Forearm",
                "RightLowerArm",
                "rightLowerArm",
                "RightForeArm",
                "Forearm_R",
                "LowerArm_R",
                "右ひじ",
                "右肘",
            ],
            &["rightLowerArm"],
        );
        let l_hand = find_exact_or_vrm(
            &[
                "L_Hand",
                "hand_l",
                "Bip001_L_Hand",
                "LeftHand",
                "leftHand",
                "Hand_L",
                "左手首",
            ],
            &["leftHand"],
        );
        let r_hand = find_exact_or_vrm(
            &[
                "R_Hand",
                "hand_r",
                "Bip001_R_Hand",
                "RightHand",
                "rightHand",
                "Hand_R",
                "右手首",
            ],
            &["rightHand"],
        );
        let l_thigh = find_exact_or_vrm(
            &[
                "L_Thigh",
                "thigh_l",
                "Bip001_L_Thigh",
                "LeftUpperLeg",
                "leftUpperLeg",
                "LeftUpLeg",
                "UpperLeg_L",
                "Thigh_L",
                "Leg_L",
                "左足",
            ],
            &["leftUpperLeg"],
        );
        let r_thigh = find_exact_or_vrm(
            &[
                "R_Thigh",
                "thigh_r",
                "Bip001_R_Thigh",
                "RightUpperLeg",
                "rightUpperLeg",
                "RightUpLeg",
                "UpperLeg_R",
                "Thigh_R",
                "Leg_R",
                "右足",
            ],
            &["rightUpperLeg"],
        );
        let l_shin = find_exact_or_vrm(
            &[
                "L_Shin",
                "calf_l",
                "Bip001_L_Calf",
                "LeftLowerLeg",
                "leftLowerLeg",
                "LeftLeg",
                "LowerLeg_L",
                "Shin_L",
                "Calf_L",
                "左ひざ",
                "左膝",
            ],
            &["leftLowerLeg"],
        );
        let r_shin = find_exact_or_vrm(
            &[
                "R_Shin",
                "calf_r",
                "Bip001_R_Calf",
                "RightLowerLeg",
                "rightLowerLeg",
                "RightLeg",
                "LowerLeg_R",
                "Shin_R",
                "Calf_R",
                "右ひざ",
                "右膝",
            ],
            &["rightLowerLeg"],
        );
        let l_foot = find_exact_or_vrm(
            &[
                "L_Foot",
                "foot_l",
                "Bip001_L_Foot",
                "LeftFoot",
                "leftFoot",
                "Foot_L",
                "左足首",
            ],
            &["leftFoot"],
        );
        let r_foot = find_exact_or_vrm(
            &[
                "R_Foot",
                "foot_r",
                "Bip001_R_Foot",
                "RightFoot",
                "rightFoot",
                "Foot_R",
                "右足首",
            ],
            &["rightFoot"],
        );
        let l_toe = find_exact_or_vrm(
            &[
                "L_Toe",
                "ball_l",
                "Bip001_L_Toe0",
                "LeftToes",
                "leftToes",
                "LeftToeBase",
                "Toe_L",
                "左つま先",
                "左足首先",
            ],
            &["leftToes"],
        );
        let r_toe = find_exact_or_vrm(
            &[
                "R_Toe",
                "ball_r",
                "Bip001_R_Toe0",
                "RightToes",
                "rightToes",
                "RightToeBase",
                "Toe_R",
                "右つま先",
                "右足首先",
            ],
            &["rightToes"],
        );

        Self {
            hips,
            spine,
            chest,
            neck,
            head,
            l_clavicle,
            r_clavicle,
            l_upper_arm,
            r_upper_arm,
            l_forearm,
            r_forearm,
            l_hand,
            r_hand,
            l_thigh,
            r_thigh,
            l_shin,
            r_shin,
            l_foot,
            r_foot,
            l_toe,
            r_toe,
        }
    }

    /// True when the skeleton exposes core humanoid pelvis, spine/chest, and both upper legs.
    pub fn is_humanoid(&self) -> bool {
        self.hips.is_some()
            && (self.spine.is_some() || self.chest.is_some())
            && self.l_thigh.is_some()
            && self.r_thigh.is_some()
            && self.l_shin.is_some()
            && self.r_shin.is_some()
    }

    /// Returns strictly orthonormal `(char_left, char_forward)` horizontal rest axes for ANY rig
    /// (facing `+Z`, `-Z`, `+X`, or `-X`) using hip/shoulder span and foot-toe heading.
    pub fn char_axes(&self, actor: &ForgeActor) -> (glam::Vec3, glam::Vec3) {
        let skel = &actor.skeleton;
        let mut char_left = glam::Vec3::X;
        if let (Some(lt), Some(rt)) = (self.l_thigh, self.r_thigh) {
            let mut lr = skel.bones[lt].rest_world_pos - skel.bones[rt].rest_world_pos;
            lr.y = 0.0;
            if lr.length_squared() > 1e-6 {
                char_left = lr.normalize();
            }
        } else if let (Some(la), Some(ra)) = (self.l_upper_arm, self.r_upper_arm) {
            let mut lr = skel.bones[la].rest_world_pos - skel.bones[ra].rest_world_pos;
            lr.y = 0.0;
            if lr.length_squared() > 1e-6 {
                char_left = lr.normalize();
            }
        }
        let mut ortho_fwd = glam::Vec3::Y.cross(char_left).normalize_or_zero();
        if ortho_fwd.length_squared() < 1e-6 {
            ortho_fwd = glam::Vec3::Z;
        }
        let mut foot_fwd = glam::Vec3::ZERO;
        if let (Some(lf), Some(lt)) = (self.l_foot, self.l_toe) {
            foot_fwd += skel.bones[lt].rest_world_pos - skel.bones[lf].rest_world_pos;
        }
        if let (Some(rf), Some(rt)) = (self.r_foot, self.r_toe) {
            foot_fwd += skel.bones[rt].rest_world_pos - skel.bones[rf].rest_world_pos;
        }
        foot_fwd.y = 0.0;
        if foot_fwd.length_squared() > 1e-6 && ortho_fwd.dot(foot_fwd) < 0.0 {
            ortho_fwd = -ortho_fwd;
            char_left = ortho_fwd.cross(glam::Vec3::Y).normalize_or_zero();
        }
        (char_left, ortho_fwd)
    }

    /// Collects all descendant bone indices rooted at any of `roots` (including `roots` themselves).
    pub fn collect_subtree(actor: &ForgeActor, roots: &[Option<usize>]) -> HashSet<usize> {
        let skel = &actor.skeleton;
        let mut set = HashSet::new();
        for r in roots.iter().flatten() {
            set.insert(*r);
        }
        if set.is_empty() {
            return set;
        }
        for (bi, b) in skel.bones.iter().enumerate() {
            let mut cur = b.parent;
            while let Some(p) = cur {
                if set.contains(&p) {
                    set.insert(bi);
                    break;
                }
                cur = skel.bones[p].parent;
            }
        }
        set
    }
}
