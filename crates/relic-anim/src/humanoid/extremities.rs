//! Optional bones beyond the [`super::HumanoidBone`] set: collarbones, toes, eyes and fingers.
//!
//! They are found by name like the main bones. A rig that lacks them still works; the poses that
//! would drive them are skipped.

use glam::{Quat, Vec3};

use super::naming::{detect_name_side, normalize_bone_name};
use super::{HumanoidBone, Side};
use crate::hand_pose::HandPose;
use crate::math::{decompose_mat4_to_transform, safe_normalize_quat};
use crate::pose::LocalPose;
use crate::rig::Rig;

/// A finger joint with its hinge and splay axes in the space of the bone.
#[derive(Clone, Copy, Debug, PartialEq)]
struct FingerJoint {
    bone: usize,
    flex: Vec3,
    splay: Vec3,
}

/// Bones of both sides, indexed by [`Side::index`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Extremities {
    pub(super) clavicles: [Option<usize>; 2],
    pub(super) toes: [Option<usize>; 2],
    pub(super) eyes: [Option<usize>; 2],
    fingers: [[[Option<FingerJoint>; 3]; 5]; 2],
}

impl Extremities {
    pub(super) fn find(
        rig: &Rig,
        mapping: &[Option<usize>; HumanoidBone::COUNT],
        right_x_sign: f32,
    ) -> Self {
        let mut out = Self::default();
        let mut chains = [[[None::<usize>; 3]; 5]; 2];
        for bone in 0..rig.bone_count() {
            if mapping.contains(&Some(bone)) {
                continue;
            }
            let Some(name) = rig.bone_name(bone).map(normalize_bone_name) else {
                continue;
            };
            // `thumb1` and `thumb_1` are the same finger.
            let words: Vec<&str> = name
                .split('_')
                .map(|w| w.trim_end_matches(|c: char| c.is_ascii_digit()))
                .filter(|w| !w.is_empty())
                .collect();
            let has = |ws: &[&str]| words.iter().any(|w| ws.contains(w));
            let Some(side) = detect_name_side(&words) else {
                continue;
            };
            if has(&["end", "tip", "nub", "ik", "pole", "target", "twist"]) {
                continue;
            }
            let below = |parent: HumanoidBone| {
                mapping[parent.index()].is_some_and(|p| rig.is_ancestor(p, bone))
            };
            let at = side.index();
            if has(&["clavicle", "shoulder", "collar", "collarbone"]) {
                let carries_arm = mapping[HumanoidBone::upper_arm(side).index()]
                    .is_some_and(|arm| rig.is_ancestor(bone, arm));
                if carries_arm {
                    out.clavicles[at] = Some(bone);
                }
            } else if has(&["toe", "toes", "ball"]) || name.contains("toe_base") {
                if below(HumanoidBone::foot(side)) {
                    out.toes[at].get_or_insert(bone);
                }
            } else if has(&["eye", "eyeball"]) {
                if below(HumanoidBone::Head) {
                    out.eyes[at].get_or_insert(bone);
                }
            } else if below(HumanoidBone::hand(side)) {
                let finger = if has(&["thumb"]) {
                    0
                } else if has(&["metacarpal"]) {
                    continue;
                } else if has(&["index"]) {
                    1
                } else if has(&["middle"]) {
                    2
                } else if has(&["ring"]) {
                    3
                } else if has(&["pinky", "little"]) {
                    4
                } else {
                    continue;
                };
                // Parents come before children, so the joints arrive in order.
                if let Some(slot) = chains[at][finger].iter_mut().find(|j| j.is_none()) {
                    *slot = Some(bone);
                }
            }
        }
        for side in Side::ALL {
            let outward = match side {
                Side::Left => -right_x_sign,
                Side::Right => right_x_sign,
            };
            let at = side.index();
            out.fingers[at] = finger_joints(
                rig,
                mapping[HumanoidBone::hand(side).index()],
                &chains[at],
                outward,
            );
        }
        out
    }

    pub(super) fn finger(&self, side: Side, finger: usize, joint: usize) -> Option<usize> {
        let joint = self.fingers[side.index()][finger].get(joint)?;
        joint.map(|j| j.bone)
    }

    pub(super) fn write_hand(&self, rig: &Rig, side: Side, hand: HandPose, out: &mut LocalPose) {
        for (finger, joints) in self.fingers[side.index()].iter().enumerate() {
            for (k, joint) in joints.iter().enumerate() {
                let Some(joint) = joint else { continue };
                let flex = hand.flexion_deg(finger, k).to_radians();
                let mut q = Quat::from_axis_angle(joint.flex, flex);
                if k == 0 {
                    let splay = hand.splay_deg(finger).to_radians();
                    q = Quat::from_axis_angle(joint.splay, splay) * q;
                }
                if let Some(slot) = out.get_mut(joint.bone) {
                    let bind = rig.bind_transform(joint.bone).rotation;
                    slot.rotation = safe_normalize_quat(bind * q);
                }
            }
        }
    }
}

/// Derives the hinge of every finger from where the knuckles are in the bind pose.
fn finger_joints(
    rig: &Rig,
    hand: Option<usize>,
    chains: &[[Option<usize>; 3]; 5],
    outward: f32,
) -> [[Option<FingerJoint>; 3]; 5] {
    let mut out = [[None; 3]; 5];
    let at = |b: usize| rig.bind_model_matrix(b).w_axis.truncate();
    let knuckle = |finger: usize| chains[finger][0].map(at);
    let first = knuckle(1).or_else(|| knuckle(2));
    let last = knuckle(4).or_else(|| knuckle(3));
    let (Some(hand), Some(first), Some(last)) = (hand.map(at), first, last) else {
        return out;
    };
    let along = ((first + last) * 0.5 - hand).normalize_or_zero();
    let thumbward = (first - last).reject_from(along.normalize_or(Vec3::Y));
    let thumbward = thumbward.normalize_or_zero();
    // Hanging at the side the thumbs point forwards and the palms face the body.
    let palm = along.cross(thumbward) * outward;
    if palm.length_squared() < 0.5 {
        return out;
    }
    for (finger, chain) in chains.iter().enumerate() {
        let mut dir = along;
        for (k, bone) in chain.iter().enumerate() {
            let Some(bone) = *bone else { break };
            if let Some(next) = chain.get(k + 1).copied().flatten() {
                dir = (at(next) - at(bone)).normalize_or(dir);
            }
            // The thumb closes across the palm, the fingers into it.
            let towards = if finger == 0 {
                (palm - thumbward).normalize_or(palm)
            } else {
                palm
            };
            let to_bone = decompose_mat4_to_transform(rig.bind_model_matrix(bone))
                .rotation
                .conjugate();
            let axis = |v: Vec3| (to_bone * v).normalize_or(Vec3::X);
            out[finger][k] = Some(FingerJoint {
                bone,
                flex: axis(dir.cross(towards)),
                splay: axis(dir.cross(thumbward)),
            });
        }
    }
    out
}
