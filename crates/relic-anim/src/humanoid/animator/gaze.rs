//! Looking at a point: the eyes jump there first, and the head and trunk follow.

use glam::{Quat, Vec3};

use crate::humanoid::{HumanoidBone, HumanoidRig, Side};
use crate::ik::{LookAtBone, LookAtConfig, set_bone_model_rotation_weighted, solve_look_at_chain};
use crate::math::{
    clamp_dir_to_cone, decay_spring_damper_exact_f32, decay_spring_damper_exact_vec3,
    decompose_mat4_to_transform, safe_normalize_quat,
};
use crate::pose::{LocalPose, ModelPose};

/// Half-lives in seconds of the head turn and of taking up or giving up a target.
const HEAD_HALF_LIFE: f32 = 0.13;
const EYE_HALF_LIFE: f32 = 0.022;
const INTEREST_HALF_LIFE: f32 = 0.16;
/// How far the eyes turn in their sockets.
const EYE_RANGE: f32 = 0.52;

/// A direction that follows another one like a critically damped spring.
#[derive(Clone, Copy, Debug)]
struct Follow {
    point: Vec3,
    velocity: Vec3,
}

impl Follow {
    fn advance(&mut self, target: Vec3, half_life: f32, dt: f32) {
        let (offset, velocity) =
            decay_spring_damper_exact_vec3(self.point - target, self.velocity, half_life, dt);
        self.point = target + offset;
        self.velocity = velocity;
    }
}

/// Gaze of a character. Points are relative to the head, so that walking does not count as a
/// change of target.
#[derive(Clone, Debug, Default)]
pub(super) struct Gaze {
    pub(super) target: Option<Vec3>,
    pub(super) weight: f32,
    interest: f32,
    interest_velocity: f32,
    head: Option<Follow>,
    eyes: Option<Follow>,
}

impl Gaze {
    pub(super) fn new() -> Self {
        Self {
            weight: 1.0,
            ..Self::default()
        }
    }

    pub(super) fn apply(
        &mut self,
        humanoid: &HumanoidRig,
        pose: &mut LocalPose,
        model: &mut ModelPose,
        dt: f32,
    ) {
        let Some(head) = humanoid.bone(HumanoidBone::Head) else {
            return;
        };
        let wanted = if self.target.is_some() {
            self.weight
        } else {
            0.0
        };
        let (off, velocity) = decay_spring_damper_exact_f32(
            self.interest - wanted,
            self.interest_velocity,
            INTEREST_HALF_LIFE,
            dt,
        );
        self.interest = wanted + off;
        self.interest_velocity = velocity;
        if self.interest < 1e-3 && self.target.is_none() {
            self.head = None;
            self.eyes = None;
            return;
        }

        let origin = model.transform(head).position;
        // Without a target the last one is let go of slowly.
        let target = self.target.map(|t| t - origin);
        for (follow, half_life) in [
            (&mut self.head, HEAD_HALF_LIFE),
            (&mut self.eyes, EYE_HALF_LIFE),
        ] {
            match (follow.as_mut(), target) {
                (Some(follow), Some(target)) => follow.advance(target, half_life, dt),
                (None, Some(target)) => {
                    *follow = Some(Follow {
                        point: target,
                        velocity: Vec3::ZERO,
                    });
                }
                (_, None) => {}
            }
        }

        let weight = self.interest.clamp(0.0, 1.0);
        if let Some(follow) = self.head {
            turn_trunk(humanoid, pose, model, origin + follow.point, weight);
        }
        if let Some(follow) = self.eyes {
            let ahead = facing(humanoid, model, head) * Vec3::Z;
            for side in Side::ALL {
                let Some(eye) = humanoid.eye(side) else {
                    continue;
                };
                let turn = facing(humanoid, model, eye);
                let to = origin + follow.point - model.transform(eye).position;
                let wanted = clamp_dir_to_cone(to.normalize_or(ahead), ahead, EYE_RANGE);
                let arc = Quat::from_rotation_arc(
                    (turn * Vec3::Z).normalize_or(Vec3::Z),
                    wanted.normalize_or(Vec3::Z),
                );
                let rotation = safe_normalize_quat(arc * model.transform(eye).rotation);
                set_bone_model_rotation_weighted(
                    humanoid.rig(),
                    pose,
                    model,
                    eye,
                    rotation,
                    weight,
                );
            }
        }
    }
}

/// Turn of `bone` from the bind pose in model space.
fn facing(humanoid: &HumanoidRig, model: &ModelPose, bone: usize) -> Quat {
    let bind = decompose_mat4_to_transform(humanoid.rig().bind_model_matrix(bone)).rotation;
    safe_normalize_quat(model.transform(bone).rotation * bind.conjugate())
}

/// Spreads the turn towards `target` over spine, chest, neck and head.
fn turn_trunk(
    humanoid: &HumanoidRig,
    pose: &mut LocalPose,
    model: &mut ModelPose,
    target: Vec3,
    weight: f32,
) {
    const SHARES: [(HumanoidBone, f32, f32, f32); 4] = [
        (HumanoidBone::Spine, 0.14, 0.22, 0.14),
        (HumanoidBone::Chest, 0.20, 0.28, 0.18),
        (HumanoidBone::Neck, 0.30, 0.42, 0.28),
        (HumanoidBone::Head, 0.36, 0.68, 0.44),
    ];
    let mut chain = [LookAtBone::new(0, 0.0, 0.0, 0.0); 4];
    let mut len = 0_usize;
    for (bone, share, yaw, pitch) in SHARES {
        if let Some(b) = humanoid.bone(bone) {
            chain[len] = LookAtBone::new(b, share, yaw, pitch);
            len += 1;
        }
    }
    if len > 0 {
        solve_look_at_chain(
            humanoid.rig(),
            pose,
            model,
            &chain[..len],
            target,
            &LookAtConfig::new().with_weight(weight),
        );
    }
}
