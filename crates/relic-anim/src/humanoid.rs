//! Semantic [`HumanoidRig`], [`HumanoidBone`], [`Side`], anatomical [`JointLimits`], and
//! one-call [`HumanoidAnimator`] facade.

pub mod animator;
mod extremities;
mod limits;
mod naming;

use std::borrow::Borrow;

use glam::Quat;
use relic_core::Transform;

use crate::hand_pose::{Finger, HandPose};
use crate::math::{decompose_mat4_to_transform, safe_normalize_quat};
use crate::pose::{BoneMask, LocalPose};
use crate::pose_builder::PoseBuilder;
use crate::rig::Rig;

pub use animator::HumanoidAnimator;
use extremities::Extremities;
pub use limits::{BoneJointLimit, JointAngleRange, JointLimits};
use limits::{decode_anatomical_quat, encode_anatomical_quat};
use naming::{compute_arm_to_vertical, infer_right_x_sign, match_bone_score, normalize_bone_name};

/// Anatomical left or right side of a bilateral character.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Side {
    /// Character's left side.
    Left,
    /// Character's right side.
    Right,
}

impl Side {
    /// Both anatomical sides `[Side::Left, Side::Right]`.
    pub const ALL: [Self; 2] = [Self::Left, Self::Right];

    /// Returns the opposite anatomical side (`Left <-> Right`).
    #[inline]
    #[must_use]
    pub const fn opposite(self) -> Self {
        match self {
            Self::Left => Self::Right,
            Self::Right => Self::Left,
        }
    }

    /// Position of this side in [`Self::ALL`].
    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }
}

/// Canonical 19-bone humanoid semantic skeleton slots.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HumanoidBone {
    /// Pelvis / root hips bone.
    Hips,
    /// Lower spine / waist bone.
    Spine,
    /// Upper spine / ribcage / chest bone.
    Chest,
    /// Neck bone.
    Neck,
    /// Head bone.
    Head,
    /// Left upper arm (humerus).
    LeftUpperArm,
    /// Left forearm (radius/ulna).
    LeftForearm,
    /// Optional left forearm roll/twist helper bone.
    LeftTwist,
    /// Left wrist / hand bone.
    LeftHand,
    /// Right upper arm (humerus).
    RightUpperArm,
    /// Right forearm (radius/ulna).
    RightForearm,
    /// Optional right forearm roll/twist helper bone.
    RightTwist,
    /// Right wrist / hand bone.
    RightHand,
    /// Left upper leg / thigh (femur).
    LeftThigh,
    /// Left lower leg / calf / shin (tibia).
    LeftCalf,
    /// Left ankle / foot bone.
    LeftFoot,
    /// Right upper leg / thigh (femur).
    RightThigh,
    /// Right lower leg / calf / shin (tibia).
    RightCalf,
    /// Right ankle / foot bone.
    RightFoot,
}

impl HumanoidBone {
    /// Total number of canonical [`HumanoidBone`] slots.
    pub const COUNT: usize = 19;

    /// All 19 [`HumanoidBone`] variants in topological parent-before-child order.
    pub const ALL: [Self; Self::COUNT] = [
        Self::Hips,
        Self::Spine,
        Self::Chest,
        Self::Neck,
        Self::Head,
        Self::LeftThigh,
        Self::LeftCalf,
        Self::LeftFoot,
        Self::RightThigh,
        Self::RightCalf,
        Self::RightFoot,
        Self::LeftUpperArm,
        Self::LeftForearm,
        Self::LeftTwist,
        Self::LeftHand,
        Self::RightUpperArm,
        Self::RightForearm,
        Self::RightTwist,
        Self::RightHand,
    ];

    /// Dense array slot index (`0..HumanoidBone::COUNT`).
    #[inline]
    pub const fn index(self) -> usize {
        match self {
            Self::Hips => 0,
            Self::Spine => 1,
            Self::Chest => 2,
            Self::Neck => 3,
            Self::Head => 4,
            Self::LeftThigh => 5,
            Self::LeftCalf => 6,
            Self::LeftFoot => 7,
            Self::RightThigh => 8,
            Self::RightCalf => 9,
            Self::RightFoot => 10,
            Self::LeftUpperArm => 11,
            Self::LeftForearm => 12,
            Self::LeftTwist => 13,
            Self::LeftHand => 14,
            Self::RightUpperArm => 15,
            Self::RightForearm => 16,
            Self::RightTwist => 17,
            Self::RightHand => 18,
        }
    }

    /// Upper arm bone for `side`.
    #[inline]
    pub const fn upper_arm(side: Side) -> Self {
        match side {
            Side::Left => Self::LeftUpperArm,
            Side::Right => Self::RightUpperArm,
        }
    }

    /// Forearm bone for `side`.
    #[inline]
    pub const fn forearm(side: Side) -> Self {
        match side {
            Side::Left => Self::LeftForearm,
            Side::Right => Self::RightForearm,
        }
    }

    /// Forearm twist helper bone for `side`.
    #[inline]
    pub const fn twist(side: Side) -> Self {
        match side {
            Side::Left => Self::LeftTwist,
            Side::Right => Self::RightTwist,
        }
    }

    /// Hand / wrist bone for `side`.
    #[inline]
    pub const fn hand(side: Side) -> Self {
        match side {
            Side::Left => Self::LeftHand,
            Side::Right => Self::RightHand,
        }
    }

    /// Thigh / upper-leg bone for `side`.
    #[inline]
    pub const fn thigh(side: Side) -> Self {
        match side {
            Side::Left => Self::LeftThigh,
            Side::Right => Self::RightThigh,
        }
    }

    /// Calf / knee / shin bone for `side`.
    #[inline]
    pub const fn calf(side: Side) -> Self {
        match side {
            Side::Left => Self::LeftCalf,
            Side::Right => Self::RightCalf,
        }
    }

    /// Foot / ankle bone for `side`.
    #[inline]
    pub const fn foot(side: Side) -> Self {
        match side {
            Side::Left => Self::LeftFoot,
            Side::Right => Self::RightFoot,
        }
    }

    /// Anatomical side (`Some(Left)` / `Some(Right)`) or `None` for axial midline bones.
    #[inline]
    pub const fn side(self) -> Option<Side> {
        match self {
            Self::LeftUpperArm
            | Self::LeftForearm
            | Self::LeftTwist
            | Self::LeftHand
            | Self::LeftThigh
            | Self::LeftCalf
            | Self::LeftFoot => Some(Side::Left),
            Self::RightUpperArm
            | Self::RightForearm
            | Self::RightTwist
            | Self::RightHand
            | Self::RightThigh
            | Self::RightCalf
            | Self::RightFoot => Some(Side::Right),
            Self::Hips | Self::Spine | Self::Chest | Self::Neck | Self::Head => None,
        }
    }

    /// Sagittally mirrored counterpart (`Left* <-> Right*`, midline bones unchanged).
    #[inline]
    #[must_use]
    pub const fn mirrored(self) -> Self {
        match self {
            Self::LeftUpperArm => Self::RightUpperArm,
            Self::RightUpperArm => Self::LeftUpperArm,
            Self::LeftForearm => Self::RightForearm,
            Self::RightForearm => Self::LeftForearm,
            Self::LeftTwist => Self::RightTwist,
            Self::RightTwist => Self::LeftTwist,
            Self::LeftHand => Self::RightHand,
            Self::RightHand => Self::LeftHand,
            Self::LeftThigh => Self::RightThigh,
            Self::RightThigh => Self::LeftThigh,
            Self::LeftCalf => Self::RightCalf,
            Self::RightCalf => Self::LeftCalf,
            Self::LeftFoot => Self::RightFoot,
            Self::RightFoot => Self::LeftFoot,
            other => other,
        }
    }

    /// Returns `true` for spine, chest, neck, head, and arm/hand bones (above the pelvis).
    #[inline]
    pub const fn is_upper_body(self) -> bool {
        matches!(
            self,
            Self::Spine
                | Self::Chest
                | Self::Neck
                | Self::Head
                | Self::LeftUpperArm
                | Self::LeftForearm
                | Self::LeftTwist
                | Self::LeftHand
                | Self::RightUpperArm
                | Self::RightForearm
                | Self::RightTwist
                | Self::RightHand
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct BoneCalibration {
    rig_bone: usize,
    bind_local_rot: Quat,
    bind_model_rot: Quat,
    pre_rot: Quat,
    post_rot: Quat,
}

/// Manual mapping builder for [`HumanoidRig`].
#[derive(Clone, Debug)]
pub struct HumanoidRigBuilder {
    rig: Rig,
    mapping: [Option<usize>; HumanoidBone::COUNT],
    limits: JointLimits,
}

impl HumanoidRigBuilder {
    /// Creates a manual humanoid mapping builder around `rig`.
    pub fn new(rig: Rig) -> Self {
        Self {
            rig,
            mapping: [None; HumanoidBone::COUNT],
            limits: JointLimits::default(),
        }
    }

    /// Maps `humanoid_bone` to `rig_bone` index (ignored if out of range).
    #[inline]
    #[must_use]
    pub fn map(mut self, humanoid_bone: HumanoidBone, rig_bone: usize) -> Self {
        if rig_bone < self.rig.bone_count() {
            self.mapping[humanoid_bone.index()] = Some(rig_bone);
        }
        self
    }

    /// Maps `humanoid_bone` by looking up `bone_name` in the underlying [`Rig`].
    #[inline]
    #[must_use]
    pub fn map_name(mut self, humanoid_bone: HumanoidBone, bone_name: &str) -> Self {
        if let Some(idx) = self.rig.bone_index(bone_name) {
            self.mapping[humanoid_bone.index()] = Some(idx);
        }
        self
    }

    /// Overrides the anatomical [`JointLimits`] table.
    #[inline]
    #[must_use]
    pub fn with_joint_limits(mut self, limits: JointLimits) -> Self {
        self.limits = limits;
        self
    }

    /// Finalizes the [`HumanoidRig`], calibrating bind-pose lateral sign and T-pose/A-pose offsets.
    pub fn build(self) -> HumanoidRig {
        HumanoidRig::from_mapping(self.rig, self.mapping, self.limits)
    }
}

/// Semantic humanoid wrapper around a [`Rig`] with bind-pose calibration and anatomical [`JointLimits`].
#[derive(Clone, Debug, PartialEq)]
pub struct HumanoidRig {
    rig: Rig,
    mapping: [Option<usize>; HumanoidBone::COUNT],
    calibrations: [Option<BoneCalibration>; HumanoidBone::COUNT],
    extremities: Extremities,
    right_x_sign: f32,
    limits: JointLimits,
}

impl HumanoidRig {
    /// Starts a manual [`HumanoidRigBuilder`] from an owned or borrowed [`Rig`].
    pub fn builder(rig: impl Borrow<Rig>) -> HumanoidRigBuilder {
        HumanoidRigBuilder::new(rig.borrow().clone())
    }

    /// Builds a ready-to-use `1.75 m` 19-bone topological [`HumanoidRig`] with standard proportions.
    pub fn standard() -> Self {
        let rig = Self::standard_rig();
        Self::from_rig_by_name(&rig)
    }

    /// Builds a canonical 19-bone topological [`Rig`] (`hips` at `y = 0.94 m`, ankles at `y = 0.09 m`).
    pub fn standard_rig() -> Rig {
        let mut b = Rig::builder();
        let hips = b.add_root("hips", Transform::from_xyz(0.0, 0.94, 0.0));
        let spine = b.add_bone("spine", hips, Transform::from_xyz(0.0, 0.16, 0.0));
        let chest = b.add_bone("chest", spine, Transform::from_xyz(0.0, 0.22, 0.0));
        let neck = b.add_bone("neck", chest, Transform::from_xyz(0.0, 0.18, 0.0));
        let _head = b.add_bone("head", neck, Transform::from_xyz(0.0, 0.10, 0.01));

        let l_thigh = b.add_bone("l_thigh", hips, Transform::from_xyz(-0.105, -0.04, 0.0));
        let l_calf = b.add_bone("l_calf", l_thigh, Transform::from_xyz(0.0, -0.41, 0.015));
        let _l_foot = b.add_bone("l_foot", l_calf, Transform::from_xyz(0.0, -0.40, -0.015));

        let r_thigh = b.add_bone("r_thigh", hips, Transform::from_xyz(0.105, -0.04, 0.0));
        let r_calf = b.add_bone("r_calf", r_thigh, Transform::from_xyz(0.0, -0.41, 0.015));
        let _r_foot = b.add_bone("r_foot", r_calf, Transform::from_xyz(0.0, -0.40, -0.015));

        let l_arm = b.add_bone("l_upper_arm", chest, Transform::from_xyz(-0.20, 0.12, 0.0));
        let l_fore = b.add_bone("l_forearm", l_arm, Transform::from_xyz(0.0, -0.26, -0.01));
        let l_twist = b.add_bone("l_twist", l_fore, Transform::from_xyz(0.0, -0.13, 0.005));
        let _l_hand = b.add_bone("l_hand", l_twist, Transform::from_xyz(0.0, -0.12, 0.005));

        let r_arm = b.add_bone("r_upper_arm", chest, Transform::from_xyz(0.20, 0.12, 0.0));
        let r_fore = b.add_bone("r_forearm", r_arm, Transform::from_xyz(0.0, -0.26, -0.01));
        let r_twist = b.add_bone("r_twist", r_fore, Transform::from_xyz(0.0, -0.13, 0.005));
        let _r_hand = b.add_bone("r_hand", r_twist, Transform::from_xyz(0.0, -0.12, 0.005));

        b.build()
            .unwrap_or_else(|_| Rig::from_skeleton(&relic_core::Skeleton::new(vec![], vec![])))
    }

    /// Automatically maps [`HumanoidBone`] slots from `rig` bone names across Relic (`l_thigh`),
    /// Mixamo (`mixamorig:LeftUpLeg`), glTF/VRM (`LeftUpperLeg` / `UpperLeg_L`), Blender (`Thigh.L`),
    /// and Unreal (`thigh_l`) conventions.
    pub fn from_rig_by_name(rig: &Rig) -> Self {
        let mut mapping = [None; HumanoidBone::COUNT];
        let mut best_scores = [0_u32; HumanoidBone::COUNT];
        for bone_idx in 0..rig.bone_count() {
            let Some(raw_name) = rig.bone_name(bone_idx) else {
                continue;
            };
            let norm = normalize_bone_name(raw_name);
            if norm.is_empty() {
                continue;
            }
            for hb in HumanoidBone::ALL {
                let score = match_bone_score(hb, &norm);
                if score > best_scores[hb.index()] {
                    best_scores[hb.index()] = score;
                    mapping[hb.index()] = Some(bone_idx);
                }
            }
        }
        Self::from_mapping(rig.clone(), mapping, JointLimits::default())
    }

    fn from_mapping(
        rig: Rig,
        mapping: [Option<usize>; HumanoidBone::COUNT],
        limits: JointLimits,
    ) -> Self {
        let right_x_sign = infer_right_x_sign(&rig, &mapping);
        let mut calibrations = [None; HumanoidBone::COUNT];
        let arm_to_vert = [
            compute_arm_to_vertical(&rig, &mapping, Side::Left, -right_x_sign),
            compute_arm_to_vertical(&rig, &mapping, Side::Right, right_x_sign),
        ];

        for hb in HumanoidBone::ALL {
            let Some(b) = mapping[hb.index()] else {
                continue;
            };
            let bind_local_rot = safe_normalize_quat(rig.bind_transform(b).rotation);
            let bind_model_rot =
                safe_normalize_quat(decompose_mat4_to_transform(rig.bind_model_matrix(b)).rotation);
            let (pre_rot, post_rot) = match hb {
                HumanoidBone::LeftUpperArm => (arm_to_vert[0], Quat::IDENTITY),
                HumanoidBone::RightUpperArm => (arm_to_vert[1], Quat::IDENTITY),
                HumanoidBone::LeftForearm | HumanoidBone::LeftTwist | HumanoidBone::LeftHand => {
                    (arm_to_vert[0], arm_to_vert[0].conjugate())
                }
                HumanoidBone::RightForearm | HumanoidBone::RightTwist | HumanoidBone::RightHand => {
                    (arm_to_vert[1], arm_to_vert[1].conjugate())
                }
                _ => (Quat::IDENTITY, Quat::IDENTITY),
            };
            calibrations[hb.index()] = Some(BoneCalibration {
                rig_bone: b,
                bind_local_rot,
                bind_model_rot,
                pre_rot,
                post_rot,
            });
        }

        let extremities = Extremities::find(&rig, &mapping, right_x_sign);
        Self {
            rig,
            mapping,
            calibrations,
            extremities,
            right_x_sign,
            limits,
        }
    }

    /// Overrides the anatomical [`JointLimits`] on this humanoid rig.
    #[inline]
    #[must_use]
    pub fn with_joint_limits(mut self, limits: JointLimits) -> Self {
        self.limits = limits;
        self
    }

    /// Underlying topological [`Rig`].
    #[inline]
    pub fn rig(&self) -> &Rig {
        &self.rig
    }

    /// Anatomical [`JointLimits`] configured on this humanoid.
    #[inline]
    pub fn joint_limits(&self) -> &JointLimits {
        &self.limits
    }

    /// Starts an anatomical [`PoseBuilder`] bound to this humanoid.
    #[inline]
    pub fn pose(&self) -> PoseBuilder<'_> {
        PoseBuilder::new(self)
    }

    /// Looks up the [`Rig`] bone index mapped to `bone` (`None` if unmapped).
    #[inline]
    pub fn bone(&self, bone: HumanoidBone) -> Option<usize> {
        self.mapping[bone.index()]
    }

    /// Collarbone of `side`, if the rig has one.
    #[inline]
    pub fn clavicle(&self, side: Side) -> Option<usize> {
        self.extremities.clavicles[side.index()]
    }

    /// Bone that bends the toes of `side` at the ball of the foot, if the rig has one.
    #[inline]
    pub fn toe(&self, side: Side) -> Option<usize> {
        self.extremities.toes[side.index()]
    }

    /// Eyeball of `side`, if the rig has one.
    #[inline]
    pub fn eye(&self, side: Side) -> Option<usize> {
        self.extremities.eyes[side.index()]
    }

    /// Joint `joint` (`0` = knuckle) of `finger`, if the rig has it.
    #[inline]
    pub fn finger(&self, side: Side, finger: Finger, joint: usize) -> Option<usize> {
        self.extremities.finger(side, finger.index(), joint)
    }

    /// Writes `hand` to the finger bones of `side` in `out`; no-op without finger bones.
    pub fn write_hand_pose(&self, side: Side, hand: HandPose, out: &mut LocalPose) {
        self.extremities.write_hand(&self.rig, side, hand, out);
    }

    /// Local rotation of `bone` after turning it by `turn`, given in character space.
    pub(crate) fn turned_from_bind(&self, bone: usize, turn: Quat) -> Quat {
        let model = safe_normalize_quat(
            decompose_mat4_to_transform(self.rig.bind_model_matrix(bone)).rotation,
        );
        let local = safe_normalize_quat(self.rig.bind_transform(bone).rotation);
        safe_normalize_quat(local * (model.conjugate() * turn * model))
    }

    /// Number of [`HumanoidBone`] slots mapped in this rig (`0..=19`).
    pub fn mapped_bone_count(&self) -> usize {
        self.mapping.iter().filter(|m| m.is_some()).count()
    }

    /// Model-space `+X` sign (`+1.0` or `-1.0`) pointing toward the character's [`Side::Right`].
    #[inline]
    pub fn right_x_sign(&self) -> f32 {
        self.right_x_sign
    }

    /// Model-space `+X` sign (`+1.0` or `-1.0`) pointing toward the character's [`Side::Left`].
    #[inline]
    pub fn left_x_sign(&self) -> f32 {
        -self.right_x_sign
    }

    /// Bind-pose ankle height above `y = 0` in meters (`0.09` fallback if feet are unmapped).
    pub fn bind_ankle_height(&self) -> f32 {
        self.bone(HumanoidBone::LeftFoot)
            .or_else(|| self.bone(HumanoidBone::RightFoot))
            .map_or(0.09, |b| self.rig.bind_model_matrix(b).w_axis.y.max(0.0))
    }

    /// Builds a [`BoneMask`] selecting all upper-body bones (`Spine`, `Chest`, `Neck`, `Head`, and
    /// arms/hands, plus child branches) with weight `1.0` and lower-body bones with weight `0.0`.
    pub fn upper_body_mask(&self) -> BoneMask {
        if let Some(spine) = self.bone(HumanoidBone::Spine) {
            BoneMask::from_branch(&self.rig, spine, 1.0, 0.0)
        } else {
            let mut mask = BoneMask::zeros(self.rig.bone_count());
            for hb in HumanoidBone::ALL {
                if hb.is_upper_body()
                    && let Some(b) = self.bone(hb)
                {
                    mask.set_weight(b, 1.0);
                }
            }
            mask
        }
    }

    /// Decodes `bone`'s current local transform in `pose` into anatomical `[pitch_deg, abduct_deg, twist_deg]`.
    pub fn decode_bone_angles(&self, bone: HumanoidBone, pose: &LocalPose) -> Option<[f32; 3]> {
        let cal = self.calibrations[bone.index()]?;
        let local_rot = pose.get(cal.rig_bone)?.rotation;
        let (p, a, t) = self.decode_calibrated_angles(bone, cal, local_rot);
        Some([p, a, t])
    }

    /// Clamps all mapped [`HumanoidBone`] rotations in `pose` to [`Self::joint_limits`] (`0` allocations).
    pub fn clamp_pose_to_anatomy(&self, pose: &mut LocalPose) {
        for hb in HumanoidBone::ALL {
            let Some(cal) = self.calibrations[hb.index()] else {
                continue;
            };
            let Some(slot) = pose.get_mut(cal.rig_bone) else {
                continue;
            };
            let (p, a, t) = self.decode_calibrated_angles(hb, cal, slot.rotation);
            let lim = self.limits.limit(hb);
            if lim.pitch_deg.signed_excess_deg(p).abs() <= 1e-4
                && lim.abduct_deg.signed_excess_deg(a).abs() <= 1e-4
                && lim.twist_deg.signed_excess_deg(t).abs() <= 1e-4
            {
                continue;
            }
            let (cp, ca, ct) = lim.clamp_angles(p, a, t);
            slot.rotation = self.encode_calibrated_rotation(hb, cal, cp, ca, ct);
        }
    }

    pub(crate) fn encode_bone_local_rotation(
        &self,
        bone: HumanoidBone,
        pitch_deg: f32,
        abduct_deg: f32,
        twist_deg: f32,
    ) -> Option<(usize, Quat)> {
        let cal = self.calibrations[bone.index()]?;
        Some((
            cal.rig_bone,
            self.encode_calibrated_rotation(bone, cal, pitch_deg, abduct_deg, twist_deg),
        ))
    }

    fn encode_calibrated_rotation(
        &self,
        bone: HumanoidBone,
        cal: BoneCalibration,
        pitch_deg: f32,
        abduct_deg: f32,
        twist_deg: f32,
    ) -> Quat {
        let q_anat =
            encode_anatomical_quat(bone, self.right_x_sign, pitch_deg, abduct_deg, twist_deg);
        let q_char = cal.post_rot * q_anat * cal.pre_rot;
        let q_delta_local = cal.bind_model_rot.conjugate() * q_char * cal.bind_model_rot;
        safe_normalize_quat(cal.bind_local_rot * q_delta_local)
    }

    fn decode_calibrated_angles(
        &self,
        bone: HumanoidBone,
        cal: BoneCalibration,
        local_rot: Quat,
    ) -> (f32, f32, f32) {
        let q_delta_local = cal.bind_local_rot.conjugate() * safe_normalize_quat(local_rot);
        let q_char = cal.bind_model_rot * q_delta_local * cal.bind_model_rot.conjugate();
        let q_anat =
            safe_normalize_quat(cal.post_rot.conjugate() * q_char * cal.pre_rot.conjugate());
        decode_anatomical_quat(bone, self.right_x_sign, q_anat)
    }
}
