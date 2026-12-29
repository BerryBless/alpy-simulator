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
    pub l_thigh: Option<usize>,
    pub r_thigh: Option<usize>,
    pub l_shin: Option<usize>,
    pub r_shin: Option<usize>,
    pub l_foot: Option<usize>,
    pub r_foot: Option<usize>,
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
                if let Some(i) = skel.bones.iter().position(|b| {
                    let bl = b.name.to_ascii_lowercase();
                    !is_helper_or_secondary_bone(&bl)
                        && (bl == target || strip_rig_prefix(&bl) == target)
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
            ],
            &["upperChest", "chest", "spine"],
        );
        let neck = find_exact_or_vrm(
            &["M_Neck", "neck_01", "Bip001_Neck", "Neck", "neck", "Neck1"],
            &["neck"],
        );
        let head = find_exact_or_vrm(
            &["M_Head", "head", "Bip001_Head", "Head"],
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
            ],
            &["rightUpperArm"],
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
            ],
            &["rightFoot"],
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
            l_thigh,
            r_thigh,
            l_shin,
            r_shin,
            l_foot,
            r_foot,
        }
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
