//! Anatomical [`JointLimits`], [`BoneJointLimit`], [`JointAngleRange`], and right-handed
//! Cardan Euler encode/decode routines.

use glam::{EulerRot, Quat};

use super::{HumanoidBone, Side};
use crate::math::safe_normalize_quat;

/// Inclusive `[min_deg, max_deg]` angular bound in degrees for one anatomical degree of freedom.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JointAngleRange {
    /// Minimum allowed angle in degrees.
    pub min_deg: f32,
    /// Maximum allowed angle in degrees.
    pub max_deg: f32,
}

impl JointAngleRange {
    /// Creates an inclusive `[min_deg, max_deg]` range (ordering endpoints if reversed).
    #[inline]
    pub const fn new(min_deg: f32, max_deg: f32) -> Self {
        if min_deg <= max_deg {
            Self { min_deg, max_deg }
        } else {
            Self {
                min_deg: max_deg,
                max_deg: min_deg,
            }
        }
    }

    /// Clamps `deg` into `[min_deg, max_deg]`.
    #[inline]
    pub fn clamp_deg(self, deg: f32) -> f32 {
        if deg.is_finite() {
            deg.clamp(self.min_deg, self.max_deg)
        } else {
            0.0_f32.clamp(self.min_deg, self.max_deg)
        }
    }

    /// Signed violation outside `[min_deg, max_deg]` (`0.0` when inside bounds).
    #[inline]
    pub fn signed_excess_deg(self, deg: f32) -> f32 {
        if !deg.is_finite() {
            return f32::INFINITY;
        }
        if deg < self.min_deg {
            deg - self.min_deg
        } else if deg > self.max_deg {
            deg - self.max_deg
        } else {
            0.0
        }
    }
}

/// 3-axis anatomical degree bounds `(pitch, abduct_or_roll, twist)` for a single [`HumanoidBone`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoneJointLimit {
    /// Sagittal flexion/extension range in degrees (e.g. `0°..145°` for knees and elbows).
    pub pitch_deg: JointAngleRange,
    /// Frontal abduction/raise (limbs) or lateral roll/sway/tilt (torso/head) range in degrees.
    pub abduct_deg: JointAngleRange,
    /// Transverse axial twist (limbs) or horizontal yaw (torso/head) range in degrees.
    pub twist_deg: JointAngleRange,
}

impl BoneJointLimit {
    /// Creates 3-axis degree bounds for a bone.
    #[inline]
    pub const fn new(
        pitch_deg: JointAngleRange,
        abduct_deg: JointAngleRange,
        twist_deg: JointAngleRange,
    ) -> Self {
        Self {
            pitch_deg,
            abduct_deg,
            twist_deg,
        }
    }

    /// Clamps `(pitch_deg, abduct_deg, twist_deg)` to these anatomical limits.
    #[inline]
    pub fn clamp_angles(self, pitch_deg: f32, abduct_deg: f32, twist_deg: f32) -> (f32, f32, f32) {
        (
            self.pitch_deg.clamp_deg(pitch_deg),
            self.abduct_deg.clamp_deg(abduct_deg),
            self.twist_deg.clamp_deg(twist_deg),
        )
    }
}

/// Complete table of anatomical joint limits across all 19 [`HumanoidBone`]s.
#[derive(Clone, Debug, PartialEq)]
pub struct JointLimits {
    bones: [BoneJointLimit; HumanoidBone::COUNT],
}

impl Default for JointLimits {
    fn default() -> Self {
        Self::human_default()
    }
}

impl JointLimits {
    /// Realistic human anatomical joint-limit ranges preventing backward knees/elbows, neck twists,
    /// or hinge-joint varus/valgus collapses.
    pub const fn human_default() -> Self {
        let r = JointAngleRange::new;
        let thigh = BoneJointLimit::new(r(-45.0, 125.0), r(-25.0, 60.0), r(-40.0, 45.0));
        let calf = BoneJointLimit::new(r(0.0, 145.0), r(-4.0, 4.0), r(-10.0, 10.0));
        let foot = BoneJointLimit::new(r(-50.0, 35.0), r(-25.0, 25.0), r(-25.0, 25.0));
        let upper_arm = BoneJointLimit::new(r(-65.0, 85.0), r(-35.0, 175.0), r(-75.0, 90.0));
        let forearm = BoneJointLimit::new(r(0.0, 145.0), r(-4.0, 4.0), r(-90.0, 90.0));
        let twist = BoneJointLimit::new(r(-2.0, 2.0), r(-2.0, 2.0), r(-90.0, 90.0));
        let hand = BoneJointLimit::new(r(-70.0, 75.0), r(-30.0, 35.0), r(-25.0, 25.0));

        let mut bones = [thigh; HumanoidBone::COUNT];
        bones[HumanoidBone::Hips.index()] =
            BoneJointLimit::new(r(-35.0, 45.0), r(-25.0, 25.0), r(-45.0, 45.0));
        bones[HumanoidBone::Spine.index()] =
            BoneJointLimit::new(r(-25.0, 45.0), r(-25.0, 25.0), r(-35.0, 35.0));
        bones[HumanoidBone::Chest.index()] =
            BoneJointLimit::new(r(-25.0, 45.0), r(-25.0, 25.0), r(-35.0, 35.0));
        bones[HumanoidBone::Neck.index()] =
            BoneJointLimit::new(r(-40.0, 45.0), r(-30.0, 30.0), r(-45.0, 45.0));
        bones[HumanoidBone::Head.index()] =
            BoneJointLimit::new(r(-40.0, 45.0), r(-30.0, 30.0), r(-65.0, 65.0));
        bones[HumanoidBone::LeftThigh.index()] = thigh;
        bones[HumanoidBone::LeftCalf.index()] = calf;
        bones[HumanoidBone::LeftFoot.index()] = foot;
        bones[HumanoidBone::RightThigh.index()] = thigh;
        bones[HumanoidBone::RightCalf.index()] = calf;
        bones[HumanoidBone::RightFoot.index()] = foot;
        bones[HumanoidBone::LeftUpperArm.index()] = upper_arm;
        bones[HumanoidBone::LeftForearm.index()] = forearm;
        bones[HumanoidBone::LeftTwist.index()] = twist;
        bones[HumanoidBone::LeftHand.index()] = hand;
        bones[HumanoidBone::RightUpperArm.index()] = upper_arm;
        bones[HumanoidBone::RightForearm.index()] = forearm;
        bones[HumanoidBone::RightTwist.index()] = twist;
        bones[HumanoidBone::RightHand.index()] = hand;
        Self { bones }
    }

    /// Returns the [`BoneJointLimit`] for `bone`.
    #[inline]
    pub const fn limit(&self, bone: HumanoidBone) -> BoneJointLimit {
        self.bones[bone.index()]
    }

    /// Overrides the [`BoneJointLimit`] for `bone`.
    #[inline]
    #[must_use]
    pub const fn with_limit(mut self, bone: HumanoidBone, limit: BoneJointLimit) -> Self {
        self.bones[bone.index()] = limit;
        self
    }
}

#[inline]
pub(super) fn encode_anatomical_quat(
    bone: HumanoidBone,
    rx: f32,
    pitch_deg: f32,
    abduct_deg: f32,
    twist_deg: f32,
) -> Quat {
    let p = pitch_deg.to_radians();
    let a = abduct_deg.to_radians();
    let t = twist_deg.to_radians();
    let out_x = if bone.side() == Some(Side::Left) {
        -rx
    } else {
        rx
    };
    match bone {
        HumanoidBone::Hips | HumanoidBone::Spine | HumanoidBone::Chest => {
            Quat::from_euler(EulerRot::YXZ, rx * t, p, -rx * a)
        }
        HumanoidBone::Neck | HumanoidBone::Head => {
            Quat::from_euler(EulerRot::YXZ, rx * t, -p, -rx * a)
        }
        HumanoidBone::LeftUpperArm | HumanoidBone::RightUpperArm => {
            Quat::from_euler(EulerRot::ZXY, out_x * a, -p, out_x * t)
        }
        HumanoidBone::LeftCalf | HumanoidBone::RightCalf => {
            Quat::from_euler(EulerRot::XZY, p, out_x * a, out_x * t)
        }
        _ => Quat::from_euler(EulerRot::XZY, -p, out_x * a, out_x * t),
    }
}

#[inline]
pub(super) fn decode_anatomical_quat(bone: HumanoidBone, rx: f32, q: Quat) -> (f32, f32, f32) {
    let nq = safe_normalize_quat(q);
    let out_x = if bone.side() == Some(Side::Left) {
        -rx
    } else {
        rx
    };
    match bone {
        HumanoidBone::Hips | HumanoidBone::Spine | HumanoidBone::Chest => {
            let (y, x, z) = unfold_cardan(nq.to_euler(EulerRot::YXZ));
            (
                x.to_degrees(),
                (-rx * z).to_degrees(),
                (rx * y).to_degrees(),
            )
        }
        HumanoidBone::Neck | HumanoidBone::Head => {
            let (y, x, z) = unfold_cardan(nq.to_euler(EulerRot::YXZ));
            (
                (-x).to_degrees(),
                (-rx * z).to_degrees(),
                (rx * y).to_degrees(),
            )
        }
        HumanoidBone::LeftUpperArm | HumanoidBone::RightUpperArm => {
            let (z, x, y) = unfold_cardan(nq.to_euler(EulerRot::ZXY));
            (
                (-x).to_degrees(),
                (out_x * z).to_degrees(),
                (out_x * y).to_degrees(),
            )
        }
        HumanoidBone::LeftCalf | HumanoidBone::RightCalf => {
            let (x, z, y) = unfold_cardan(nq.to_euler(EulerRot::XZY));
            (
                x.to_degrees(),
                (out_x * z).to_degrees(),
                (out_x * y).to_degrees(),
            )
        }
        _ => {
            let (x, z, y) = unfold_cardan(nq.to_euler(EulerRot::XZY));
            (
                (-x).to_degrees(),
                (out_x * z).to_degrees(),
                (out_x * y).to_degrees(),
            )
        }
    }
}

/// Unfolds Cardan Euler `(a, b, c)` when `|middle_angle| > 90°` caused `a` and `c` to flip `±180°`.
#[inline]
fn unfold_cardan((a, b, c): (f32, f32, f32)) -> (f32, f32, f32) {
    const FLIP_THRESH: f32 = 2.356_194_5; // 135 deg
    if a.abs() > FLIP_THRESH && c.abs() > FLIP_THRESH {
        let pi = std::f32::consts::PI;
        (
            crate::math::wrap_angle_pi(a - pi.copysign(a)),
            pi.copysign(b) - b,
            crate::math::wrap_angle_pi(c - pi.copysign(c)),
        )
    } else {
        (a, b, c)
    }
}
