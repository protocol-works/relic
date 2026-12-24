//! Morphology-agnostic procedural creature and humanoid locomotion ([`CreatureAnimator`]).
//!
//! Automatically drives **any** [`GeneratedCharacter`] (humanoid, biped, quadruped, hexapod,
//! arachnid) over arbitrary `ground_height(x, z)` terrain:
//! * **Humanoids** delegate seamlessly to [`relic_anim::HumanoidAnimator`] +
//!   [`relic_anim::GaitGenerator`] (`Idle` / `Walk` / `Run` blend space + terrain Two-Bone Foot IK
//!   + distributed Look-At IK).
//! * **Multi-legged creatures & non-human bipeds** combine embodiment-scaling phase-oscillator
//!   footfall scheduling (alternating biped, diagonal trot quadruped, alternating tripod hexapod,
//!   metachronal wave arachnid), world-anchored predictive footsteps with parabolic swing clearance,
//!   Center-of-Mass (CoM) support-polygon body leveling (height, pitch, and roll), analytical
//!   [`relic_anim::solve_two_bone_ik`] per leg, [`relic_anim::SpringBoneChain`] tail dynamics, and
//!   [`relic_anim::solve_look_at_chain`] head/neck tracking.

mod multileg;

use glam::{Mat4, Vec3};
use relic_anim::{
    AnimStateSource, BlendSpace1D, GaitGenerator, GaitParams, HumanoidAnimator, HumanoidRig,
    IdleParams, LocalPose, ModelPose, Rig, SpringBoneChain, SpringBoneConfig,
};
use relic_core::{DualQuat, Scene, Skeleton};

use crate::character::GeneratedCharacter;
use multileg::{FootState, MultiLegRuntime, canonical_phase_offset, step_multileg_creature};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HumanoidLocoState {
    Locomotion,
}

#[derive(Clone, Debug)]
enum AnimatorBackend {
    Humanoid(Box<HumanoidAnimator<HumanoidLocoState>>),
    Creature(Box<MultiLegRuntime>),
}

/// Morphology-agnostic procedural character & creature locomotion controller (`0` steady-state
/// heap allocations during [`Self::step`]).
#[derive(Clone, Debug)]
pub struct CreatureAnimator {
    backend: AnimatorBackend,
    position: Vec3,
    prev_position: Vec3,
    yaw: f32,
    look_at_target: Option<Vec3>,
    body_pitch_rad: f32,
    body_roll_rad: f32,
    gait_label: &'static str,
    has_stepped: bool,
}

impl CreatureAnimator {
    /// Constructs a ready-to-step [`CreatureAnimator`] tailored to `character`'s morphology.
    pub fn new(character: &GeneratedCharacter) -> Self {
        if let Some(humanoid) = &character.humanoid_rig {
            let animator = build_humanoid_delegate(humanoid.clone());
            return Self {
                backend: AnimatorBackend::Humanoid(Box::new(animator)),
                position: Vec3::ZERO,
                prev_position: Vec3::ZERO,
                yaw: 0.0,
                look_at_target: None,
                body_pitch_rad: 0.0,
                body_roll_rad: 0.0,
                gait_label: "Humanoid BlendSpace",
                has_stepped: false,
            };
        }

        let rig = character.rig.clone();
        let bind_pelvis = rig.bind_transform(0);
        let pair_count = character
            .limbs
            .iter()
            .map(|l| l.pair_index + 1)
            .max()
            .unwrap_or(1);
        let gait_label = match pair_count {
            1 => "Alternating Biped",
            2 => "Diagonal Trot",
            3 => "Alternating Tripod",
            _ => "Metachronal Wave",
        };

        let leg_reach = character
            .limbs
            .first()
            .map(|l| {
                let ph = rig.bind_model_matrix(l.hip_bone).w_axis.truncate();
                let pk = rig.bind_model_matrix(l.knee_bone).w_axis.truncate();
                let pf = rig.bind_model_matrix(l.foot_bone).w_axis.truncate();
                (ph.distance(pk) + pk.distance(pf)).max(0.25)
            })
            .unwrap_or(0.75);

        let feet: Vec<FootState> = character
            .limbs
            .iter()
            .map(|limb| {
                let rest = Vec3::new(
                    limb.rest_foot_offset.x,
                    limb.foot_height,
                    limb.rest_foot_offset.z,
                );
                FootState {
                    phase_offset: canonical_phase_offset(pair_count, limb.pair_index, limb.side),
                    planted_world: rest,
                    swing_start_world: rest,
                    swing_target_world: rest,
                    current_world: rest,
                    in_swing: false,
                    initialized: false,
                }
            })
            .collect();

        let mut arm_shoulders = Vec::new();
        if let Some(lb) = rig.bone_index("l_arm_upper") {
            arm_shoulders.push((lb, -1.0));
        }
        if let Some(rb) = rig.bone_index("r_arm_upper") {
            arm_shoulders.push((rb, 1.0));
        }

        let tail_spring = (character.tail_bones.len() >= 2).then(|| {
            SpringBoneChain::new(
                character.tail_bones.clone(),
                SpringBoneConfig::new()
                    .with_stiffness(115.0)
                    .with_damping(11.5)
                    .with_gravity(Vec3::new(0.0, -3.2, 0.0))
                    .with_inertia(0.80)
                    .with_max_cone_angle(0.75),
            )
        });

        let local_pose = LocalPose::from_rig(&rig);
        let model_pose = ModelPose::from_rig(&rig);

        Self {
            backend: AnimatorBackend::Creature(Box::new(MultiLegRuntime {
                rig,
                limbs: character.limbs.clone(),
                feet,
                head_bones: character.head_bones.clone(),
                arm_shoulders,
                tail_spring,
                local_pose,
                model_pose,
                bind_pelvis,
                leg_reach,
                pair_count,
                phase: 0.0,
                idle_time: 0.0,
                com_y: 0.0,
                com_y_vel: 0.0,
                com_pitch: 0.0,
                com_pitch_vel: 0.0,
                com_roll: 0.0,
                com_roll_vel: 0.0,
            })),
            position: Vec3::ZERO,
            prev_position: Vec3::ZERO,
            yaw: 0.0,
            look_at_target: None,
            body_pitch_rad: 0.0,
            body_roll_rad: 0.0,
            gait_label,
            has_stepped: false,
        }
    }

    /// Sets the character's world-space ground position `(x, ground_y, z)` and horizontal `yaw` (radians).
    pub fn set_transform(&mut self, position: Vec3, yaw: f32) {
        if position.is_finite() {
            if !self.has_stepped {
                self.prev_position = position;
            }
            self.position = position;
        }
        if yaw.is_finite() {
            self.yaw = yaw;
        }
        if let AnimatorBackend::Humanoid(h) = &mut self.backend {
            h.set_transform(self.position, self.yaw);
        }
    }

    /// Sets or clears the world-space Look-At target tracked by the character's neck & head chain.
    pub fn set_look_at(&mut self, target: Option<Vec3>) {
        self.look_at_target = target.filter(|t| t.is_finite());
        if let AnimatorBackend::Humanoid(h) = &mut self.backend {
            h.set_look_at(self.look_at_target);
        }
    }

    /// Descriptive label of the active biological gait pattern.
    #[inline]
    pub fn gait_label(&self) -> &'static str {
        self.gait_label
    }

    /// Current Center-of-Mass terrain pitch adaptation in radians.
    #[inline]
    pub fn body_pitch(&self) -> f32 {
        self.body_pitch_rad
    }

    /// Current Center-of-Mass terrain roll adaptation in radians.
    #[inline]
    pub fn body_roll(&self) -> f32 {
        self.body_roll_rad
    }

    /// Underlying topological [`Rig`].
    pub fn rig(&self) -> &Rig {
        match &self.backend {
            AnimatorBackend::Humanoid(h) => h.rig(),
            AnimatorBackend::Creature(c) => &c.rig,
        }
    }

    /// Current solved model/world-space [`ModelPose`].
    pub fn model_pose(&self) -> &ModelPose {
        match &self.backend {
            AnimatorBackend::Humanoid(h) => h.model_pose(),
            AnimatorBackend::Creature(c) => &c.model_pose,
        }
    }

    /// Advances procedural locomotion, CoM body leveling, multi-leg Two-Bone IK, Look-At IK, and
    /// tail spring-bone physics by `dt` seconds over `ground_height(x, z)`.
    pub fn step(&mut self, dt: f32, ground_speed: f32, ground_height: impl Fn(f32, f32) -> f32) {
        let safe_dt = if dt.is_finite() && dt > 0.0 {
            dt.min(0.1)
        } else {
            0.0
        };
        let speed = if ground_speed.is_finite() {
            ground_speed.max(0.0)
        } else {
            0.0
        };

        match &mut self.backend {
            AnimatorBackend::Humanoid(h) => {
                h.set_transform(self.position, self.yaw);
                h.set_look_at(self.look_at_target);
                h.step(safe_dt, speed, ground_height);
                self.body_pitch_rad = 0.0;
                self.body_roll_rad = 0.0;
            }
            AnimatorBackend::Creature(c) => {
                step_multileg_creature(
                    c,
                    safe_dt,
                    speed,
                    self.position,
                    self.prev_position,
                    self.yaw,
                    self.look_at_target,
                    self.has_stepped,
                    &ground_height,
                );
                self.body_pitch_rad = c.com_pitch;
                self.body_roll_rad = c.com_roll;
            }
        }

        self.prev_position = self.position;
        self.has_stepped = true;
    }

    /// Writes the solved pose directly into `skeleton`'s [`Scene`] graph nodes (`0` allocations).
    pub fn apply_to_scene(&self, skeleton: &Skeleton, scene: &mut Scene) {
        match &self.backend {
            AnimatorBackend::Humanoid(h) => h.apply_to_scene(skeleton, scene),
            AnimatorBackend::Creature(c) => c.model_pose.apply_to_scene(&c.rig, skeleton, scene),
        }
    }

    /// Writes linear-blend skinning matrices (`model * ibm`) into `out` (`0` allocations).
    pub fn write_joint_matrices(&self, out: &mut [Mat4]) -> usize {
        match &self.backend {
            AnimatorBackend::Humanoid(h) => h.write_joint_matrices(out),
            AnimatorBackend::Creature(c) => c.model_pose.write_joint_matrices(&c.rig, out),
        }
    }

    /// Writes dual-quaternion skinning transforms into `out` (`0` allocations).
    pub fn write_joint_dual_quats(&self, out: &mut [DualQuat]) -> usize {
        match &self.backend {
            AnimatorBackend::Humanoid(h) => h.write_joint_dual_quats(out),
            AnimatorBackend::Creature(c) => c.model_pose.write_joint_dual_quats(&c.rig, out),
        }
    }
}

fn build_humanoid_delegate(humanoid: HumanoidRig) -> HumanoidAnimator<HumanoidLocoState> {
    let ankle_scale = (humanoid.bind_ankle_height() / 0.082).clamp(0.75, 1.35);
    let walk_speed = 1.45 * ankle_scale;
    let run_speed = 3.20 * ankle_scale;

    let idle = GaitGenerator::idle(&humanoid, &IdleParams::default());
    let walk = GaitGenerator::walk(&humanoid, &GaitParams::default());
    let run = GaitGenerator::run(&humanoid, &GaitParams::default());

    let blend = BlendSpace1D::new()
        .with_sample(0.0, 0)
        .with_sample(walk_speed, 1)
        .with_sample(run_speed, 2);

    HumanoidAnimator::new(
        humanoid,
        vec![idle, walk, run],
        HumanoidLocoState::Locomotion,
        AnimStateSource::Blend1D(blend),
    )
}
