//! Skeleton of the humanoid and the rigid volume of each bone.

use glam::Vec3;
use relic_anim::{HumanoidRig, Rig};
use relic_core::Transform;

use super::landmarks::{FINGER_NAMES, Landmarks, side_sign};
use crate::skin_weights::BoneSegment;

pub(super) const B_HIPS: usize = 0;
pub(super) const B_SPINE: usize = 1;
pub(super) const B_CHEST: usize = 2;
pub(super) const B_NECK: usize = 3;
pub(super) const B_HEAD: usize = 4;
pub(super) const B_JAW: usize = 5;
/// Thigh, calf, foot and toe of each side.
pub(super) const B_LEG: [[usize; 4]; 2] = [[6, 7, 8, 9], [10, 11, 12, 13]];
/// Clavicle, upper arm, forearm, forearm twist and hand of each side.
pub(super) const B_ARM: [[usize; 5]; 2] = [[14, 15, 16, 17, 18], [19, 20, 21, 22, 23]];
/// Eyeballs of each side.
pub(super) const B_EYE: [usize; 2] = [24, 25];
const FIRST_FINGER: usize = 26;

/// Bone of `joint` (`0..3`) of `finger` (`0` = thumb).
pub(super) const fn finger_bone(side: usize, finger: usize, joint: usize) -> usize {
    FIRST_FINGER + side * 15 + finger * 3 + joint
}

pub(super) fn build_rig(lm: &Landmarks) -> Rig {
    // Every bind rotation is the identity, so a local offset is a difference of joint centers.
    let mut joints: Vec<(String, Option<usize>, Vec3)> = vec![
        ("hips".into(), None, lm.hips),
        ("spine".into(), Some(B_HIPS), lm.spine),
        ("chest".into(), Some(B_SPINE), lm.chest),
        ("neck".into(), Some(B_CHEST), lm.neck),
        ("head".into(), Some(B_NECK), lm.head),
        ("jaw".into(), Some(B_HEAD), lm.jaw),
    ];
    let tag = |side: usize| if side == 0 { "l" } else { "r" };
    for (side, leg) in lm.legs.iter().enumerate() {
        let [thigh, calf, foot, _] = B_LEG[side];
        for (name, parent, at) in [
            ("thigh", B_HIPS, leg.hip),
            ("calf", thigh, leg.knee),
            ("foot", calf, leg.ankle),
            ("toe", foot, leg.ball),
        ] {
            joints.push((format!("{}_{name}", tag(side)), Some(parent), at));
        }
    }
    for (side, arm) in lm.arms.iter().enumerate() {
        let [clavicle, upper, fore, twist, _] = B_ARM[side];
        for (name, parent, at) in [
            ("clavicle", B_CHEST, arm.clavicle),
            ("upper_arm", clavicle, arm.shoulder),
            ("forearm", upper, arm.elbow),
            ("twist", fore, arm.twist),
            ("hand", twist, arm.wrist),
        ] {
            joints.push((format!("{}_{name}", tag(side)), Some(parent), at));
        }
    }
    for (side, eye) in lm.eyes.iter().enumerate() {
        joints.push((format!("{}_eye", tag(side)), Some(B_HEAD), *eye));
    }
    for (side, arm) in lm.arms.iter().enumerate() {
        for (finger, chain) in arm.fingers.iter().enumerate() {
            for (joint, at) in chain[..3].iter().enumerate() {
                let parent = match joint {
                    0 => B_ARM[side][4],
                    _ => finger_bone(side, finger, joint - 1),
                };
                let name = format!("{}_{}_{}", tag(side), FINGER_NAMES[finger], joint + 1);
                joints.push((name, Some(parent), *at));
            }
        }
    }

    let mut b = Rig::builder();
    for (name, parent, at) in &joints {
        match parent {
            None => b.add_root(name.clone(), Transform::from_translation(*at)),
            Some(p) => b.add_bone(
                name.clone(),
                *p,
                Transform::from_translation(*at - joints[*p].2),
            ),
        };
    }
    b.build().unwrap_or_else(|_| HumanoidRig::standard_rig())
}

/// The rigid tissue around each bone, which seeds the skin weights.
///
/// Segments stop short of their joints, so the skin over a joint is shared by both bones.
pub(super) fn bone_segments(lm: &Landmarks) -> Vec<BoneSegment> {
    let s = lm.s;
    let bulk = 1.0 + 0.25 * lm.shape.fat;
    let mut out = Vec::with_capacity(72);
    let mut add = |bone: usize, a: Vec3, b: Vec3, radius: f32| {
        if let Ok(bone) = u16::try_from(bone) {
            out.push(BoneSegment::new(bone, a, b).with_radius(radius));
        }
    };

    // Trunk: a flat pelvis and ribcage are each two parallel capsules.
    for side in [0, 1] {
        let x = side_sign(side);
        add(
            B_HIPS,
            lm.torso(x * 0.072, 0.985, -0.030),
            lm.torso(x * 0.050, 0.905, -0.040),
            0.052 * s * bulk,
        );
        add(
            B_SPINE,
            lm.torso(x * 0.055, 1.105, 0.0),
            lm.torso(x * 0.055, 1.145, 0.0),
            0.058 * s * bulk,
        );
        add(
            B_CHEST,
            lm.torso(x * 0.066, 1.245, 0.0),
            lm.torso(x * 0.074, 1.335, 0.0),
            0.072 * s,
        );
    }
    add(
        B_CHEST,
        lm.torso(0.0, 1.30, -0.03),
        lm.torso(0.0, 1.40, -0.03),
        0.050 * s,
    );
    add(
        B_NECK,
        lm.neck + Vec3::Y * (0.022 * s),
        lm.neck.lerp(lm.head, 0.80),
        0.028 * s,
    );
    // Everything of the skull above the hinge of the jaw is rigid.
    add(
        B_HEAD,
        lm.face(0.0, 0.130, -0.030),
        lm.face(0.0, 0.140, 0.030),
        0.062 * lm.hs,
    );
    add(
        B_HEAD,
        lm.face(0.0, 0.085, -0.045),
        lm.face(0.0, 0.085, 0.080),
        0.022 * lm.hs,
    );
    add(
        B_JAW,
        lm.face(-0.022, 0.022, 0.048),
        lm.face(0.022, 0.022, 0.048),
        0.016 * lm.hs,
    );

    for (side, leg) in lm.legs.iter().enumerate() {
        let [thigh, calf, foot, toe] = B_LEG[side];
        add(
            thigh,
            leg.hip.lerp(leg.knee, 0.20),
            leg.hip.lerp(leg.knee, 0.88),
            0.034 * s,
        );
        add(
            calf,
            leg.knee.lerp(leg.ankle, 0.10),
            leg.knee.lerp(leg.ankle, 0.92),
            0.022 * s,
        );
        let sole = Vec3::new(leg.ankle.x, 0.032 * s, leg.ankle.z - 0.022 * s);
        add(foot, sole, leg.ankle.lerp(leg.ball, 0.72), 0.018 * s);
        let forward = Vec3::new(leg.ball.x - leg.ankle.x, 0.0, leg.ball.z - leg.ankle.z)
            .normalize_or(Vec3::Z);
        add(
            toe,
            leg.ball + forward * (0.018 * s),
            leg.ball + forward * (0.070 * s) - Vec3::Y * (0.008 * s),
            0.012 * s,
        );
    }

    for (side, arm) in lm.arms.iter().enumerate() {
        let [clavicle, upper, fore, twist, hand] = B_ARM[side];
        add(
            clavicle,
            arm.clavicle.lerp(arm.shoulder, 0.45),
            arm.clavicle.lerp(arm.shoulder, 0.80) + Vec3::Y * (0.012 * s),
            0.018 * s,
        );
        add(
            upper,
            arm.shoulder.lerp(arm.elbow, 0.10),
            arm.shoulder.lerp(arm.elbow, 0.90),
            0.026 * s,
        );
        add(
            fore,
            arm.elbow.lerp(arm.twist, 0.18),
            arm.elbow.lerp(arm.twist, 0.90),
            0.020 * s,
        );
        add(
            twist,
            arm.twist.lerp(arm.wrist, 0.12),
            arm.twist.lerp(arm.wrist, 0.86),
            0.016 * s,
        );
        let HandAxes { root, reach } = hand_axes(arm);
        for across in [-0.020, 0.0, 0.020] {
            let off = arm.hand.thumbward * (across * lm.hand_scale);
            add(
                hand,
                root + off * 0.7,
                root + reach + off,
                0.009 * lm.hand_scale,
            );
        }
        for (finger, chain) in arm.fingers.iter().enumerate() {
            for joint in 0..3 {
                let (a, b) = (chain[joint], chain[joint + 1]);
                add(
                    finger_bone(side, finger, joint),
                    a.lerp(b, 0.18),
                    a.lerp(b, if joint == 2 { 0.95 } else { 0.82 }),
                    0.0045 * lm.hand_scale,
                );
            }
        }
    }
    out
}

struct HandAxes {
    root: Vec3,
    reach: Vec3,
}

fn hand_axes(arm: &super::landmarks::ArmJoints) -> HandAxes {
    let knuckle = arm.fingers[2][0];
    let root = arm.wrist.lerp(knuckle, 0.18);
    HandAxes {
        root,
        reach: arm.wrist.lerp(knuckle, 0.80) - root,
    }
}
