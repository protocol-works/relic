//! Placing a foot on the ground: leg measurements of a rig and the solve that puts the ankle and
//! toes where a contact wants them. Used while clips are built, in character space.

use glam::{Quat, Vec3};

use crate::humanoid::{HumanoidBone, HumanoidRig, Side};
use crate::ik::{TwoBoneIkConfig, solve_two_bone_ik};
use crate::math::{decompose_mat4_to_transform, safe_normalize_quat};
use crate::pose::{LocalPose, ModelPose};

/// Bind-pose measurements of one leg.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Leg {
    side: Side,
    bones: [usize; 3],
    toe: Option<usize>,
    bind_foot: Quat,
    /// Ankle in the bind pose.
    pub(crate) ankle: Vec3,
    /// Length of thigh and shin together.
    pub(crate) length: f32,
    /// Joint at the ball of the foot, relative to the ground below the ankle.
    pub(crate) ball: Vec3,
    /// From below the ankle backwards to where the heel touches down.
    pub(crate) heel: f32,
}

/// Where a foot should be: ankle position, rotation from the bind pose and toe bend in radians.
#[derive(Clone, Copy, Debug)]
pub(crate) struct FootTarget {
    pub(crate) ankle: Vec3,
    pub(crate) turn: Quat,
    pub(crate) toe_bend: f32,
}

impl Leg {
    pub(crate) fn measure(humanoid: &HumanoidRig, side: Side) -> Option<Self> {
        let bones = [
            humanoid.bone(HumanoidBone::thigh(side))?,
            humanoid.bone(HumanoidBone::calf(side))?,
            humanoid.bone(HumanoidBone::foot(side))?,
        ];
        let rig = humanoid.rig();
        let [hip, knee, ankle] = bones.map(|b| rig.bind_model_matrix(b).w_axis.truncate());
        let length = hip.distance(knee) + knee.distance(ankle);
        if length < 1e-3 {
            return None;
        }
        let toe = humanoid.toe(side);
        let ball = toe
            .map(|b| rig.bind_model_matrix(b).w_axis.truncate() - ankle.with_y(0.0))
            .filter(|p| p.z > 0.04 * length)
            .map_or(Vec3::Z * (0.15 * length), |p| {
                Vec3::new(0.0, p.y.max(0.0), p.z)
            });
        Some(Self {
            side,
            bones,
            toe,
            bind_foot: safe_normalize_quat(
                decompose_mat4_to_transform(rig.bind_model_matrix(bones[2])).rotation,
            ),
            ankle,
            length,
            ball,
            heel: 0.40 * ball.z,
        })
    }

    /// Ankle relative to the point on the ground below it, for a flat foot turned by `yaw` and
    /// then pitched by `pitch` radians (positive lifts the toes) about the heel or the ball.
    pub(crate) fn roll(&self, pitch: f32, yaw: f32) -> (Vec3, Quat) {
        let pivot = if pitch > 0.0 {
            Vec3::Z * -self.heel
        } else {
            self.ball
        };
        let rest = Vec3::Y * self.ankle.y.max(0.0);
        let tilt = Quat::from_rotation_x(-pitch);
        let ankle = pivot + tilt * (rest - pivot);
        let turn = Quat::from_rotation_y(yaw);
        (turn * ankle, turn * tilt)
    }

    /// Hip joint and ankle of this leg in `model`.
    pub(crate) fn joints(&self, model: &ModelPose) -> [Vec3; 2] {
        [self.bones[0], self.bones[2]].map(|b| model.transform(b).position)
    }

    /// Ball of the foot in `model` and how high the lowest part of the sole is, for an ankle that
    /// is `ankle_height` above the ground when standing.
    pub(crate) fn sole(&self, model: &ModelPose, ankle_height: f32) -> (Vec3, f32) {
        let [_, ankle] = self.joints(model);
        let turn = self.foot_turn(model);
        let ball = ankle + turn * (self.ball - Vec3::Y * ankle_height);
        let heel = ankle + turn * Vec3::new(0.0, -ankle_height, -self.heel);
        (ball, (ball.y - self.ball.y).min(heel.y).max(0.0))
    }

    /// Point on the ground below the ankle and heading of the foot in `model`.
    pub(crate) fn spot(&self, model: &ModelPose) -> (Vec3, f32) {
        let [_, ankle] = self.joints(model);
        let toes = self.foot_turn(model) * Vec3::Z;
        (ankle.with_y(0.0), toes.x.atan2(toes.z))
    }

    /// Rotation of the foot in `model`, relative to the bind pose.
    pub(crate) fn foot_turn(&self, model: &ModelPose) -> Quat {
        safe_normalize_quat(model.transform(self.bones[2]).rotation * self.bind_foot.conjugate())
    }

    /// Bends hip, knee and ankle so that the foot reaches `target`.
    pub(crate) fn solve(
        &self,
        humanoid: &HumanoidRig,
        pose: &mut LocalPose,
        model: &mut ModelPose,
        target: FootTarget,
    ) {
        let rig = humanoid.rig();
        // A bent knee tells the solver where the hinge is.
        if let Some((bone, q)) =
            humanoid.encode_bone_local_rotation(HumanoidBone::calf(self.side), 25.0, 0.0, 0.0)
            && let Some(slot) = pose.get_mut(bone)
        {
            slot.rotation = q;
        }
        if let Some(toe) = self.toe
            && let Some(slot) = pose.get_mut(toe)
        {
            slot.rotation = humanoid.turned_from_bind(toe, Quat::from_rotation_x(-target.toe_bend));
        }
        model.compute_from(rig, pose);
        let hip = model.transform(self.bones[0]).position;
        // The knee points the way the foot does, also when the toes hang straight down.
        let ahead = (target.turn * Vec3::X).cross(Vec3::Y).normalize_or(Vec3::Z);
        let pole = hip + ahead * self.length * 2.0 - Vec3::Y * 0.4 * self.length;
        let [root, mid, end] = self.bones;
        let config = TwoBoneIkConfig::new(root, mid, end, target.ankle, pole)
            .with_target_rotation(safe_normalize_quat(target.turn * self.bind_foot))
            .with_soft_extension(0.008 * self.length);
        // A target the leg cannot solve leaves the authored pose in place.
        let _solved = solve_two_bone_ik(rig, pose, model, &config);
    }
}
