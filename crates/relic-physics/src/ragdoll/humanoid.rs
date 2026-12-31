//! Fourteen-segment anatomical humanoid ragdoll preset ([`HumanoidRagdollBone`],
//! [`HUMANOID_STANDING_PELVIS_HEIGHT`]).

use std::f32::consts::FRAC_PI_2;

use glam::{Quat, Vec3};
use relic_core::Transform;

use super::{RagdollBuilder, RagdollJointLimit};
use crate::body::PhysicsShape;

/// Vertical height in meters from the bottom sole of the feet (`y = 0.0`) to the root `Pelvis`
/// bone center in [`crate::Ragdoll::humanoid_preset`]'s standing pose.
pub const HUMANOID_STANDING_PELVIS_HEIGHT: f32 = 0.94;

/// Canonical bone slots of the 14-segment [`crate::Ragdoll::humanoid_preset`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(usize)]
pub enum HumanoidRagdollBone {
    /// Root pelvis capsule (`index = 0`).
    Pelvis = 0,
    /// Lumbar / lower-torso spine capsule (`index = 1`).
    Torso = 1,
    /// Thoracic ribcage / upper-chest capsule (`index = 2`).
    Chest = 2,
    /// Neck and head capsule (`index = 3`).
    Head = 3,
    /// Left upper-arm capsule (`index = 4`).
    UpperArmL = 4,
    /// Left forearm capsule (`index = 5`).
    LowerArmL = 5,
    /// Right upper-arm capsule (`index = 6`).
    UpperArmR = 6,
    /// Right forearm capsule (`index = 7`).
    LowerArmR = 7,
    /// Left thigh / upper-leg capsule (`index = 8`).
    UpperLegL = 8,
    /// Left shin / lower-leg capsule (`index = 9`).
    LowerLegL = 9,
    /// Left foot capsule (`index = 10`).
    FootL = 10,
    /// Right thigh / upper-leg capsule (`index = 11`).
    UpperLegR = 11,
    /// Right shin / lower-leg capsule (`index = 12`).
    LowerLegR = 12,
    /// Right foot capsule (`index = 13`).
    FootR = 13,
}

impl HumanoidRagdollBone {
    /// All 14 canonical humanoid ragdoll bones in parent-before-child index order.
    pub const ALL: [Self; 14] = [
        Self::Pelvis,
        Self::Torso,
        Self::Chest,
        Self::Head,
        Self::UpperArmL,
        Self::LowerArmL,
        Self::UpperArmR,
        Self::LowerArmR,
        Self::UpperLegL,
        Self::LowerLegL,
        Self::FootL,
        Self::UpperLegR,
        Self::LowerLegR,
        Self::FootR,
    ];

    /// Zero-based bone index inside [`crate::Ragdoll::bones`].
    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Canonical snake-case bone name stored in [`crate::RagdollBone::name`].
    pub const fn name(self) -> &'static str {
        match self {
            Self::Pelvis => "pelvis",
            Self::Torso => "torso",
            Self::Chest => "chest",
            Self::Head => "head",
            Self::UpperArmL => "upper_arm_l",
            Self::LowerArmL => "lower_arm_l",
            Self::UpperArmR => "upper_arm_r",
            Self::LowerArmR => "lower_arm_r",
            Self::UpperLegL => "upper_leg_l",
            Self::LowerLegL => "lower_leg_l",
            Self::FootL => "foot_l",
            Self::UpperLegR => "upper_leg_r",
            Self::LowerLegR => "lower_leg_r",
            Self::FootR => "foot_r",
        }
    }
}

#[inline]
fn pose(pos: Vec3, rot: Quat) -> Transform {
    Transform::from_translation(pos).with_rotation(rot)
}

#[inline]
fn align_y_to(dir: Vec3) -> Quat {
    let u = dir.normalize_or(Vec3::Y);
    if u.y < -0.999_9 {
        Quat::from_rotation_x(std::f32::consts::PI)
    } else {
        Quat::from_rotation_arc(Vec3::Y, u)
    }
}

pub(super) fn build_humanoid_preset(root_pos: Vec3) -> RagdollBuilder {
    let p = root_pos;
    let mut b = RagdollBuilder::new();

    // 0. Pelvis (horizontal capsule along X for natural hip stance width).
    let pelvis_rot = Quat::from_rotation_z(FRAC_PI_2);
    let pelvis = b.add_root(
        HumanoidRagdollBone::Pelvis.name(),
        PhysicsShape::capsule(0.095, 0.075),
        11.5,
        pose(p, pelvis_rot),
    );
    b.set_bone_motor_weight(pelvis, 1.35);

    // 1. Torso / lumbar spine.
    let torso_pos = p + Vec3::new(0.0, 0.21, 0.008);
    let waist_pivot = p + Vec3::new(0.0, 0.10, 0.0);
    let torso = b.add_bone_at_world_pivot(
        HumanoidRagdollBone::Torso.name(),
        pelvis,
        PhysicsShape::capsule(0.095, 0.06),
        11.0,
        pose(torso_pos, Quat::IDENTITY),
        waist_pivot,
        RagdollJointLimit::swing_twist(Vec3::Y, 0.42, 0.35, -0.38, 0.38),
    );
    b.set_bone_motor_weight(torso, 1.25);

    // 2. Chest / thorax ribcage.
    let chest_pos = p + Vec3::new(0.0, 0.47, 0.018);
    let sternum_pivot = p + Vec3::new(0.0, 0.33, 0.014);
    let chest = b.add_bone_at_world_pivot(
        HumanoidRagdollBone::Chest.name(),
        torso,
        PhysicsShape::capsule(0.115, 0.08),
        14.0,
        pose(chest_pos, Quat::IDENTITY),
        sternum_pivot,
        RagdollJointLimit::swing_twist(Vec3::Y, 0.38, 0.30, -0.40, 0.40),
    );
    b.set_bone_motor_weight(chest, 1.20);

    // 3. Head & neck.
    let head_pos = p + Vec3::new(0.0, 0.75, 0.015);
    let neck_pivot = p + Vec3::new(0.0, 0.64, 0.015);
    let head = b.add_bone_at_world_pivot(
        HumanoidRagdollBone::Head.name(),
        chest,
        PhysicsShape::capsule(0.095, 0.035),
        5.0,
        pose(head_pos, Quat::IDENTITY),
        neck_pivot,
        RagdollJointLimit::swing_twist(Vec3::Y, 0.52, 0.45, -0.75, 0.75),
    );
    b.set_bone_motor_weight(head, 0.85);

    // 4..7. Left & right upper/lower arms in an athletic A-pose clearing the ribcage and hips.
    for (side, upper_slot, lower_slot) in [
        (
            -1.0_f32,
            HumanoidRagdollBone::UpperArmL,
            HumanoidRagdollBone::LowerArmL,
        ),
        (
            1.0_f32,
            HumanoidRagdollBone::UpperArmR,
            HumanoidRagdollBone::LowerArmR,
        ),
    ] {
        let shoulder = p + Vec3::new(side * 0.20, 0.55, 0.015);
        let elbow = p + Vec3::new(side * 0.33, 0.30, 0.030);
        let wrist = p + Vec3::new(side * 0.41, 0.06, 0.095);

        let upper_pos = (shoulder + elbow) * 0.5;
        let upper_rot = align_y_to(shoulder - elbow);
        let upper_arm = b.add_bone_at_world_pivot(
            upper_slot.name(),
            chest,
            PhysicsShape::capsule(0.048, 0.09),
            2.8,
            pose(upper_pos, upper_rot),
            shoulder,
            RagdollJointLimit::swing_twist(Vec3::Y, 1.35, 1.15, -1.0, 1.0),
        );
        b.set_bone_motor_weight(upper_arm, 0.75);

        let lower_pos = (elbow + wrist) * 0.5;
        let lower_rot = align_y_to(elbow - wrist);
        // Right-hand rule around world `-X` curls `-Y` (downward forearm) toward `+Z` (forward flexion).
        let world_elbow_axis = Vec3::NEG_X;
        let elbow_limit = RagdollJointLimit::hinge_axes(
            upper_rot.conjugate() * world_elbow_axis,
            lower_rot.conjugate() * world_elbow_axis,
            -0.15,
            2.25,
        );
        let lower_arm = b.add_bone_at_world_pivot(
            lower_slot.name(),
            upper_arm,
            PhysicsShape::capsule(0.042, 0.085),
            2.0,
            pose(lower_pos, lower_rot),
            elbow,
            elbow_limit,
        );
        b.set_bone_motor_weight(lower_arm, 0.65);
    }

    // 8..13. Left & right upper legs, lower legs, and feet with natural 4-deg knee flexion
    // (`+2.8 cm` Z at knee) and flat horizontal foot capsules resting at `p.y - 0.94`.
    for (side, thigh_slot, shin_slot, foot_slot) in [
        (
            -1.0_f32,
            HumanoidRagdollBone::UpperLegL,
            HumanoidRagdollBone::LowerLegL,
            HumanoidRagdollBone::FootL,
        ),
        (
            1.0_f32,
            HumanoidRagdollBone::UpperLegR,
            HumanoidRagdollBone::LowerLegR,
            HumanoidRagdollBone::FootR,
        ),
    ] {
        let hip = p + Vec3::new(side * 0.145, -0.05, 0.0);
        let knee = p + Vec3::new(side * 0.155, -0.46, 0.028);
        let ankle = p + Vec3::new(side * 0.160, -0.87, -0.005);

        let thigh_pos = (hip + knee) * 0.5;
        let thigh_rot = align_y_to(hip - knee);
        let upper_leg = b.add_bone_at_world_pivot(
            thigh_slot.name(),
            pelvis,
            PhysicsShape::capsule(0.068, 0.135),
            7.8,
            pose(thigh_pos, thigh_rot),
            hip,
            RagdollJointLimit::swing_twist(Vec3::Y, 1.15, 0.65, -0.55, 0.55),
        );
        b.set_bone_motor_weight(upper_leg, 1.35);

        let shin_pos = (knee + ankle) * 0.5;
        let shin_rot = align_y_to(knee - ankle);
        // Right-hand rule around world `+X` curls `-Y` (downward shin) toward `-Z` (anatomical knee bend).
        let world_knee_axis = Vec3::X;
        let knee_limit = RagdollJointLimit::hinge_axes(
            thigh_rot.conjugate() * world_knee_axis,
            shin_rot.conjugate() * world_knee_axis,
            -0.08,
            2.25,
        );
        let lower_leg = b.add_bone_at_world_pivot(
            shin_slot.name(),
            upper_leg,
            PhysicsShape::capsule(0.054, 0.145),
            4.0,
            pose(shin_pos, shin_rot),
            knee,
            knee_limit,
        );
        b.set_bone_motor_weight(lower_leg, 1.30);

        // Foot capsule shaft runs horizontally along `+Z`, bottom sole at `p.y - 0.892 - 0.048 = p.y - 0.940`.
        let foot_pos = p + Vec3::new(side * 0.160, -0.892, 0.045);
        let foot_rot = Quat::from_rotation_x(FRAC_PI_2);
        let foot = b.add_bone_at_world_pivot(
            foot_slot.name(),
            lower_leg,
            PhysicsShape::capsule(0.048, 0.075),
            1.8,
            pose(foot_pos, foot_rot),
            ankle,
            RagdollJointLimit::swing_twist(Vec3::Y, 0.55, 0.30, -0.30, 0.30),
        );
        b.set_bone_motor_weight(foot, 1.15);
    }

    b
}
