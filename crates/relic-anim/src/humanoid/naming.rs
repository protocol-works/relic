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

struct BoneTokens<'a> {
    norm: &'a str,
    tokens: [&'a str; 16],
    len: usize,
}

impl<'a> BoneTokens<'a> {
    fn parse(norm: &'a str) -> Self {
        let mut tokens = [""; 16];
        let mut len = 0;
        for t in norm.split('_').filter(|t| !t.is_empty()) {
            if len < tokens.len() {
                tokens[len] = t;
                len += 1;
            }
        }
        Self { norm, tokens, len }
    }

    #[inline]
    fn slice(&self) -> &[&'a str] {
        &self.tokens[..self.len]
    }

    #[inline]
    fn has(&self, word: &str) -> bool {
        self.slice().contains(&word)
    }

    #[inline]
    fn any(&self, words: &[&str]) -> bool {
        let slice = self.slice();
        words.iter().any(|w| slice.contains(w))
    }
}

pub(super) fn match_bone_score(target: HumanoidBone, norm: &str) -> u32 {
    let bt = BoneTokens::parse(norm);
    if target.side() != detect_name_side(bt.slice()) {
        return 0;
    }
    match target {
        HumanoidBone::Hips | HumanoidBone::Spine | HumanoidBone::Chest => score_torso(target, &bt),
        HumanoidBone::Neck | HumanoidBone::Head => score_head(target, &bt),
        HumanoidBone::LeftUpperArm
        | HumanoidBone::RightUpperArm
        | HumanoidBone::LeftForearm
        | HumanoidBone::RightForearm
        | HumanoidBone::LeftTwist
        | HumanoidBone::RightTwist
        | HumanoidBone::LeftHand
        | HumanoidBone::RightHand => score_arm(target, &bt),
        HumanoidBone::LeftThigh
        | HumanoidBone::RightThigh
        | HumanoidBone::LeftCalf
        | HumanoidBone::RightCalf
        | HumanoidBone::LeftFoot
        | HumanoidBone::RightFoot => score_leg(target, &bt),
    }
}

fn score_torso(target: HumanoidBone, bt: &BoneTokens<'_>) -> u32 {
    match target {
        HumanoidBone::Hips => {
            if matches!(bt.norm, "hips" | "pelvis") {
                100
            } else if bt.any(&["hips", "pelvis", "hip"]) {
                85
            } else {
                0
            }
        }
        HumanoidBone::Spine => {
            if matches!(
                bt.norm,
                "spine" | "spine1" | "spine_1" | "spine_01" | "spine01"
            ) {
                100
            } else if bt.any(&["abdomen", "waist"]) {
                85
            } else {
                0
            }
        }
        HumanoidBone::Chest => {
            if matches!(bt.norm, "chest" | "upper_chest" | "thorax") {
                100
            } else if matches!(
                bt.norm,
                "spine2" | "spine_2" | "spine_02" | "spine02" | "spine3" | "spine_03"
            ) {
                92
            } else if bt.has("chest") {
                85
            } else {
                0
            }
        }
        _ => 0,
    }
}

fn score_head(target: HumanoidBone, bt: &BoneTokens<'_>) -> u32 {
    match target {
        HumanoidBone::Neck => {
            if matches!(bt.norm, "neck" | "neck1" | "neck_1" | "neck_01" | "neck01") {
                100
            } else if bt.has("neck") {
                80
            } else {
                0
            }
        }
        HumanoidBone::Head => {
            if matches!(bt.norm, "head" | "head1" | "head_1" | "head_01") {
                100
            } else if bt.has("head") && !bt.any(&["top", "end", "tip", "eye", "jaw"]) {
                80
            } else {
                0
            }
        }
        _ => 0,
    }
}

fn score_arm(target: HumanoidBone, bt: &BoneTokens<'_>) -> u32 {
    match target {
        HumanoidBone::LeftUpperArm | HumanoidBone::RightUpperArm => {
            if bt.any(&[
                "twist", "roll", "forearm", "fore", "lower", "lowerarm", "hand",
            ]) {
                0
            } else if (bt.has("upper") && bt.has("arm")) || bt.any(&["upperarm", "uparm"]) {
                100
            } else if bt.has("arm") && !bt.any(&["collar", "clavicle"]) {
                90
            } else {
                0
            }
        }
        HumanoidBone::LeftForearm | HumanoidBone::RightForearm => {
            if bt.any(&["twist", "roll", "hand", "finger", "thumb"]) {
                0
            } else if bt.any(&["forearm", "lowerarm", "loarm"])
                || (bt.any(&["fore", "lower"]) && bt.has("arm"))
            {
                100
            } else if bt.has("elbow") {
                85
            } else {
                0
            }
        }
        HumanoidBone::LeftTwist | HumanoidBone::RightTwist => {
            if bt.any(&["thigh", "calf", "leg", "upperarm"]) || (bt.has("upper") && bt.has("arm")) {
                0
            } else if bt.any(&["twist", "roll"]) {
                100
            } else {
                0
            }
        }
        HumanoidBone::LeftHand | HumanoidBone::RightHand => {
            if bt.any(&[
                "twist", "roll", "thumb", "index", "middle", "ring", "pinky", "finger", "end",
            ]) {
                0
            } else if bt.has("hand") {
                100
            } else if bt.has("wrist") {
                90
            } else {
                0
            }
        }
        _ => 0,
    }
}

fn score_leg(target: HumanoidBone, bt: &BoneTokens<'_>) -> u32 {
    match target {
        HumanoidBone::LeftThigh | HumanoidBone::RightThigh => {
            if bt.any(&["twist", "roll", "calf", "shin", "lower", "foot"]) {
                0
            } else if bt.has("thigh")
                || bt.any(&["upleg", "upperleg"])
                || (bt.any(&["up", "upper"]) && bt.has("leg"))
            {
                100
            } else {
                0
            }
        }
        HumanoidBone::LeftCalf | HumanoidBone::RightCalf => {
            if bt.any(&[
                "twist", "roll", "thigh", "up", "upper", "upleg", "foot", "toe",
            ]) {
                0
            } else if bt.any(&["calf", "shin", "lowerleg"]) || (bt.has("lower") && bt.has("leg")) {
                100
            } else if bt.has("leg") || bt.has("knee") {
                88
            } else {
                0
            }
        }
        HumanoidBone::LeftFoot | HumanoidBone::RightFoot => {
            if bt.any(&["toe", "toes", "ball", "end", "ik"]) {
                0
            } else if bt.has("foot") {
                100
            } else if bt.has("ankle") {
                90
            } else {
                0
            }
        }
        _ => 0,
    }
}
