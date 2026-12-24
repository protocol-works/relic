//! Multi-convention humanoid bone name matching and bind-pose calibration helpers.

use glam::{Quat, Vec3};

use super::{HumanoidBone, Side};
use crate::rig::Rig;

const KNOWN_PREFIXES: &[&str] = &[
    "mixamorig:",
    "mixamorig_",
    "mixamorig",
    "valvebiped.bip01_",
    "armature|",
    "armature_",
    "bip001_",
    "bip01_",
    "cc_base_",
    "def-",
    "def_",
    "org-",
    "org_",
];

pub(super) fn infer_right_x_sign(rig: &Rig, mapping: &[Option<usize>; HumanoidBone::COUNT]) -> f32 {
    for (l_hb, r_hb) in [
        (HumanoidBone::LeftThigh, HumanoidBone::RightThigh),
        (HumanoidBone::LeftUpperArm, HumanoidBone::RightUpperArm),
        (HumanoidBone::LeftFoot, HumanoidBone::RightFoot),
    ] {
        if let (Some(lb), Some(rb)) = (mapping[l_hb.index()], mapping[r_hb.index()]) {
            let lx = rig.bind_model_matrix(lb).w_axis.x;
            let rx = rig.bind_model_matrix(rb).w_axis.x;
            if (rx - lx).abs() > 1e-4 {
                return (rx - lx).signum();
            }
        }
    }
    1.0
}

pub(super) fn compute_arm_to_vertical(
    rig: &Rig,
    mapping: &[Option<usize>; HumanoidBone::COUNT],
    side: Side,
    outward_x: f32,
) -> Quat {
    let (Some(arm), Some(fore)) = (
        mapping[HumanoidBone::upper_arm(side).index()],
        mapping[HumanoidBone::forearm(side).index()],
    ) else {
        return Quat::IDENTITY;
    };
    let p_arm = rig.bind_model_matrix(arm).w_axis.truncate();
    let p_fore = rig.bind_model_matrix(fore).w_axis.truncate();
    let diff = p_fore - p_arm;
    if Vec3::new(diff.x, diff.y, 0.0).length() <= 1e-4 {
        return Quat::IDENTITY;
    }
    let bind_abduct = (diff.x * outward_x).atan2(-diff.y);
    if bind_abduct.abs() < 8.0_f32.to_radians() {
        Quat::IDENTITY
    } else {
        Quat::from_rotation_z(-outward_x * bind_abduct)
    }
}

pub(super) fn normalize_bone_name(raw: &str) -> String {
    let trimmed = raw.trim();
    let stripped = strip_known_prefix(trimmed);
    let has_camel = stripped
        .as_bytes()
        .windows(2)
        .any(|w| w[0].is_ascii_lowercase() && w[1].is_ascii_uppercase());

    let mut s = String::with_capacity(stripped.len() + 6);
    for (i, ch) in stripped.chars().enumerate() {
        if has_camel && ch.is_ascii_uppercase() && i > 0 {
            let prev = stripped.as_bytes()[i - 1];
            if prev.is_ascii_lowercase() || prev.is_ascii_digit() {
                s.push('_');
            }
        }
        if matches!(ch, ':' | '.' | '-' | ' ' | '|') {
            s.push('_');
        } else {
            s.push(ch.to_ascii_lowercase());
        }
    }
    while s.contains("__") {
        s = s.replace("__", "_");
    }
    s.trim_matches('_').to_owned()
}

fn strip_known_prefix(s: &str) -> &str {
    let lower = s.to_ascii_lowercase();
    for prefix in KNOWN_PREFIXES {
        if lower.starts_with(prefix) {
            return &s[prefix.len()..];
        }
    }
    s
}

pub(super) fn detect_name_side(tokens: &[&str]) -> Option<Side> {
    for &t in tokens {
        if matches!(t, "l" | "left") {
            return Some(Side::Left);
        }
        if matches!(t, "r" | "right") {
            return Some(Side::Right);
        }
    }
    None
}

pub(super) fn match_bone_score(target: HumanoidBone, norm: &str) -> u32 {
    let tokens: Vec<&str> = norm.split('_').filter(|t| !t.is_empty()).collect();
    if target.side() != detect_name_side(&tokens) {
        return 0;
    }
    let has = |w: &str| tokens.contains(&w);
    let any = |ws: &[&str]| ws.iter().any(|w| tokens.contains(w));

    match target {
        HumanoidBone::Hips => {
            if matches!(norm, "hips" | "pelvis") {
                100
            } else if any(&["hips", "pelvis", "hip"]) {
                85
            } else {
                0
            }
        }
        HumanoidBone::Spine => {
            if matches!(
                norm,
                "spine" | "spine1" | "spine_1" | "spine_01" | "spine01"
            ) {
                100
            } else if any(&["abdomen", "waist"]) {
                85
            } else {
                0
            }
        }
        HumanoidBone::Chest => {
            if matches!(norm, "chest" | "upper_chest" | "thorax") {
                100
            } else if matches!(
                norm,
                "spine2" | "spine_2" | "spine_02" | "spine02" | "spine3" | "spine_03"
            ) {
                92
            } else if has("chest") {
                85
            } else {
                0
            }
        }
        HumanoidBone::Neck => {
            if matches!(norm, "neck" | "neck1" | "neck_1" | "neck_01" | "neck01") {
                100
            } else if has("neck") {
                80
            } else {
                0
            }
        }
        HumanoidBone::Head => {
            if matches!(norm, "head" | "head1" | "head_1" | "head_01") {
                100
            } else if has("head") && !any(&["top", "end", "tip", "eye", "jaw"]) {
                80
            } else {
                0
            }
        }
        HumanoidBone::LeftUpperArm | HumanoidBone::RightUpperArm => {
            if any(&[
                "twist", "roll", "forearm", "fore", "lower", "lowerarm", "hand",
            ]) {
                0
            } else if (has("upper") && has("arm")) || any(&["upperarm", "uparm"]) {
                100
            } else if has("arm") && !any(&["collar", "clavicle"]) {
                90
            } else {
                0
            }
        }
        HumanoidBone::LeftForearm | HumanoidBone::RightForearm => {
            if any(&["twist", "roll", "hand", "finger", "thumb"]) {
                0
            } else if any(&["forearm", "lowerarm", "loarm"])
                || (any(&["fore", "lower"]) && has("arm"))
            {
                100
            } else if has("elbow") {
                85
            } else {
                0
            }
        }
        HumanoidBone::LeftTwist | HumanoidBone::RightTwist => {
            if any(&["thigh", "calf", "leg", "upperarm"]) || (has("upper") && has("arm")) {
                0
            } else if any(&["twist", "roll"]) {
                100
            } else {
                0
            }
        }
        HumanoidBone::LeftHand | HumanoidBone::RightHand => {
            if any(&[
                "twist", "roll", "thumb", "index", "middle", "ring", "pinky", "finger", "end",
            ]) {
                0
            } else if has("hand") {
                100
            } else if has("wrist") {
                90
            } else {
                0
            }
        }
        HumanoidBone::LeftThigh | HumanoidBone::RightThigh => {
            if any(&["twist", "roll", "calf", "shin", "lower", "foot"]) {
                0
            } else if has("thigh")
                || any(&["upleg", "upperleg"])
                || (any(&["up", "upper"]) && has("leg"))
            {
                100
            } else {
                0
            }
        }
        HumanoidBone::LeftCalf | HumanoidBone::RightCalf => {
            if any(&[
                "twist", "roll", "thigh", "up", "upper", "upleg", "foot", "toe",
            ]) {
                0
            } else if any(&["calf", "shin", "lowerleg"]) || (has("lower") && has("leg")) {
                100
            } else if has("leg") || has("knee") {
                88
            } else {
                0
            }
        }
        HumanoidBone::LeftFoot | HumanoidBone::RightFoot => {
            if any(&["toe", "toes", "ball", "end", "ik"]) {
                0
            } else if has("foot") {
                100
            } else if has("ankle") {
                90
            } else {
                0
            }
        }
    }
}
