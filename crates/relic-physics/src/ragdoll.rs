//! Articulated ragdolls, active proportional-derivative (PD) physical animation motor tracking,
//! localized hit-reaction impulses, and Foot-IK ground adaptation ([`Ragdoll`],
//! [`RagdollBuilder`], [`RagdollBone`], [`RagdollJointLimit`], [`RagdollMode`],
//! [`FootGroundSolver`]).

use std::f32::consts::PI;

use glam::{Quat, Vec3};
use relic_core::Transform;

use crate::body::{BodyType, PhysicsShape, RigidBodyId, normalize_quat_safe};
use crate::joints::JointId;
use crate::world::PhysicsWorld;

mod builder;
mod foot_ik;
mod humanoid;

pub use builder::RagdollBuilder;
pub use foot_ik::{FootGroundOutput, FootGroundSample, FootGroundSolver};
pub use humanoid::{HUMANOID_STANDING_PELVIS_HEIGHT, HumanoidRagdollBone};

/// Physical simulation and motor-tracking mode of a [`Ragdoll`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RagdollMode {
    /// Bones are driven kinematically ([`BodyType::Kinematic`]) along animated target poses while
    /// pushing dynamic world bodies through velocity-driven contacts.
    Kinematic,
    /// Bones are simulated dynamically ([`BodyType::Dynamic`]) under gravity, contacts, and
    /// anatomical joint limits while proportional-derivative (PD) angular motors actively track
    /// animated target orientations.
    ActivePd {
        /// Proportional angular spring stiffness in `N·m / rad` (`>= 0.0`).
        stiffness: f32,
        /// Derivative angular velocity damping in `N·m·s / rad` (`>= 0.0`).
        damping: f32,
        /// Maximum world-space motor torque magnitude applied per bone in `N·m` (`>= 0.0`).
        max_torque: f32,
    },
    /// Unpowered physical ragdoll ([`BodyType::Dynamic`]) collapsing freely under gravity,
    /// external impacts, and anatomical joint limits.
    FullRagdoll,
    /// Transitional blend (`alpha` in `0.0..=1.0`, where `0.0` tracks the animated target pose
    /// and `1.0` yields unpowered full-ragdoll physics), scaling active PD gains by `1.0 - alpha`
    /// and interpolating output transforms via [`Ragdoll::blended_transforms`].
    Blending {
        /// Physics blend weight in `0.0..=1.0` (`0.0` = animated target pose, `1.0` = full ragdoll).
        alpha: f32,
    },
}

impl Default for RagdollMode {
    fn default() -> Self {
        Self::ActivePd {
            stiffness: 460.0,
            damping: 42.0,
            max_torque: 340.0,
        }
    }
}

impl RagdollMode {
    /// Constructs [`Self::ActivePd`] with non-negative clamped gains and torque limit.
    #[inline]
    pub const fn active_pd(stiffness: f32, damping: f32, max_torque: f32) -> Self {
        Self::ActivePd {
            stiffness: if stiffness > 0.0 { stiffness } else { 0.0 },
            damping: if damping > 0.0 { damping } else { 0.0 },
            max_torque: if max_torque > 0.0 { max_torque } else { 0.0 },
        }
    }

    /// Constructs [`Self::ActivePd`] with balanced derivative damping tuned to `stiffness`.
    #[inline]
    pub fn active_pd_balanced(stiffness: f32, max_torque: f32) -> Self {
        let kp = if stiffness.is_finite() {
            stiffness.max(0.0)
        } else {
            0.0
        };
        let kd = 1.95 * kp.sqrt();
        let cap = if max_torque.is_finite() {
            max_torque.max(0.0)
        } else {
            0.0
        };
        Self::ActivePd {
            stiffness: kp,
            damping: kd,
            max_torque: cap,
        }
    }
}

/// Anatomical angular constraint connecting a child [`RagdollBone`] to its parent.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RagdollJointLimit {
    /// Unconstrained 3-DOF ball-and-socket pivot (translation locked, all 3 rotational DOFs free).
    BallSocket,
    /// 1-DOF revolute hinge around aligned local axes (e.g. elbows and knees) with
    /// `[min_angle, max_angle]` twist limits in radians relative to the initial rest pose.
    Hinge {
        /// Unit hinge rotation axis in the parent bone's local space.
        parent_axis: Vec3,
        /// Unit hinge rotation axis in the child bone's local space.
        child_axis: Vec3,
        /// Minimum allowed hinge angle in radians (`<= max_angle`).
        min_angle: f32,
        /// Maximum allowed hinge angle in radians (`>= min_angle`).
        max_angle: f32,
    },
    /// 3-DOF anatomical swing-twist cone joint (e.g. spine, neck, shoulders, hips, ankles)
    /// constraining relative swing around two axes perpendicular to `twist_axis` within an
    /// elliptical cone `(swing_limit_1, swing_limit_2)` and axial twist within
    /// `[twist_min, twist_max]`.
    ConeTwist {
        /// Unit primary twist axis in the child bone's local space (`Vec3::Y` for `+Y` capsules).
        twist_axis: Vec3,
        /// Maximum swing half-angle in radians along the first perpendicular axis (`0.0..=PI`).
        swing_limit_1: f32,
        /// Maximum swing half-angle in radians along the second perpendicular axis (`0.0..=PI`).
        swing_limit_2: f32,
        /// Minimum axial twist angle in radians (`-PI..=twist_max`).
        twist_min: f32,
        /// Maximum axial twist angle in radians (`twist_min..=PI`).
        twist_max: f32,
    },
}

impl RagdollJointLimit {
    /// Unconstrained 3-DOF ball-and-socket joint.
    #[inline]
    pub const fn ball_socket() -> Self {
        Self::BallSocket
    }

    /// 1-DOF revolute hinge sharing `local_axis` on both bodies with `[min_angle, max_angle]` limits.
    #[inline]
    pub fn hinge(local_axis: Vec3, min_angle: f32, max_angle: f32) -> Self {
        let axis = local_axis.normalize_or(Vec3::X);
        Self::hinge_axes(axis, axis, min_angle, max_angle)
    }

    /// 1-DOF revolute hinge with explicit parent and child local axes and `[min_angle, max_angle]` limits.
    #[inline]
    pub fn hinge_axes(parent_axis: Vec3, child_axis: Vec3, min_angle: f32, max_angle: f32) -> Self {
        let lo = min_angle.min(max_angle);
        let hi = max_angle.max(min_angle);
        Self::Hinge {
            parent_axis: parent_axis.normalize_or(Vec3::X),
            child_axis: child_axis.normalize_or(Vec3::X),
            min_angle: lo,
            max_angle: hi,
        }
    }

    /// Symmetric circular swing-cone + axial twist limit around `twist_axis` in radians.
    #[inline]
    pub fn cone(twist_axis: Vec3, swing_limit: f32, twist_min: f32, twist_max: f32) -> Self {
        Self::swing_twist(twist_axis, swing_limit, swing_limit, twist_min, twist_max)
    }

    /// Elliptical `(swing_limit_1, swing_limit_2)` swing-cone + `[twist_min, twist_max]` axial
    /// twist limit around `twist_axis` in radians.
    #[inline]
    pub fn swing_twist(
        twist_axis: Vec3,
        swing_limit_1: f32,
        swing_limit_2: f32,
        twist_min: f32,
        twist_max: f32,
    ) -> Self {
        let lo = twist_min.min(twist_max).clamp(-PI, PI);
        let hi = twist_max.max(twist_min).clamp(-PI, PI);
        Self::ConeTwist {
            twist_axis: twist_axis.normalize_or(Vec3::Y),
            swing_limit_1: swing_limit_1.abs().clamp(1e-3, PI),
            swing_limit_2: swing_limit_2.abs().clamp(1e-3, PI),
            twist_min: lo,
            twist_max: hi,
        }
    }
}

/// Live bone descriptor inside a spawned [`Ragdoll`].
#[derive(Clone, Debug, PartialEq)]
pub struct RagdollBone {
    /// Human-readable bone identifier (e.g. `"pelvis"`, `"chest"`, `"upper_leg_l"`).
    pub name: String,
    /// Optional parent bone index (`None` for the root bone).
    pub parent: Option<usize>,
    /// Handle of this bone's rigid body inside [`PhysicsWorld`].
    pub body_id: RigidBodyId,
    /// Handle of the anatomical joint connecting `parent` to this bone (`None` for the root bone).
    pub joint_id: Option<JointId>,
    /// Collision shape attached to this segment.
    pub shape: PhysicsShape,
    /// Dynamic mass of this segment in kilograms (`> 0.0`).
    pub mass: f32,
    /// Initial world-space bind transform captured when the ragdoll was constructed.
    pub bind_transform: Transform,
    /// Joint pivot in the parent bone's local space (`Vec3::ZERO` for root).
    pub parent_anchor: Vec3,
    /// Joint pivot in this bone's local space (`Vec3::ZERO` for root).
    pub child_anchor: Vec3,
    /// Anatomical joint angle constraint relative to `parent`.
    pub limit: RagdollJointLimit,
    /// Per-bone active PD motor gain multiplier (`1.0` by default).
    pub motor_weight: f32,
}

/// Articulated physical ragdoll and active PD animation controller backed by [`PhysicsWorld`]
/// rigid bodies and anatomical joints.
#[derive(Clone, Debug)]
pub struct Ragdoll {
    bones: Vec<RagdollBone>,
    body_ids: Vec<RigidBodyId>,
    bind_transforms: Vec<Transform>,
    mode: RagdollMode,
    max_angular_velocity: f32,
}

impl Ragdoll {
    pub(crate) fn from_built(
        bones: Vec<RagdollBone>,
        body_ids: Vec<RigidBodyId>,
        bind_transforms: Vec<Transform>,
        mode: RagdollMode,
        max_angular_velocity: f32,
    ) -> Self {
        Self {
            bones,
            body_ids,
            bind_transforms,
            mode,
            max_angular_velocity,
        }
    }

    /// Creates an empty [`RagdollBuilder`].
    #[inline]
    pub fn builder() -> RagdollBuilder {
        RagdollBuilder::new()
    }

    /// Returns a 14-segment anatomical humanoid [`RagdollBuilder`] rooted at `root_pos`
    /// (`Pelvis` center; soles of the feet rest at `root_pos.y - HUMANOID_STANDING_PELVIS_HEIGHT`).
    ///
    /// Includes `Pelvis`, `Torso`, `Chest`, `Head`, left/right `UpperArm` & `LowerArm`, and
    /// left/right `UpperLeg`, `LowerLeg` & `Foot` capsule rigid bodies connected by anatomical
    /// swing-twist cone and revolute hinge joints with self-collision disabled between adjacent
    /// segments.
    #[inline]
    pub fn humanoid_preset(root_pos: Vec3) -> RagdollBuilder {
        humanoid::build_humanoid_preset(root_pos)
    }

    /// Convenience helper building [`Self::humanoid_preset`] directly into `world`.
    #[inline]
    pub fn spawn_humanoid(world: &mut PhysicsWorld, root_pos: Vec3) -> Self {
        Self::humanoid_preset(root_pos).build(world)
    }

    /// Current [`RagdollMode`] of this ragdoll.
    #[inline]
    pub const fn mode(&self) -> RagdollMode {
        self.mode
    }

    /// Transitions this ragdoll to `mode`, synchronizing bone [`BodyType`] and mass properties
    /// inside `world` immediately.
    pub fn set_mode(&mut self, world: &mut PhysicsWorld, mode: RagdollMode) {
        self.mode = mode;
        let want_kinematic = mode == RagdollMode::Kinematic;
        for bone in &self.bones {
            let Some(body) = world.body_mut(bone.body_id) else {
                continue;
            };
            if want_kinematic {
                if body.body_type != BodyType::Kinematic {
                    body.body_type = BodyType::Kinematic;
                    body.linear_velocity = Vec3::ZERO;
                    body.angular_velocity = Vec3::ZERO;
                    body.force_accum = Vec3::ZERO;
                    body.torque_accum = Vec3::ZERO;
                    body.sleeping = false;
                }
            } else {
                if body.body_type != BodyType::Dynamic {
                    body.body_type = BodyType::Dynamic;
                    body.set_mass(bone.mass);
                }
                body.wake_up();
            }
        }
    }

    /// Slice of all bones in topological parent-before-child order.
    #[inline]
    pub fn bones(&self) -> &[RagdollBone] {
        &self.bones
    }

    /// Number of articulated segments in this ragdoll.
    #[inline]
    pub fn bone_count(&self) -> usize {
        self.bones.len()
    }

    /// Looks up a bone by index.
    #[inline]
    pub fn bone(&self, index: usize) -> Option<&RagdollBone> {
        self.bones.get(index)
    }

    /// Looks up a bone index and reference by name.
    pub fn bone_by_name(&self, name: &str) -> Option<(usize, &RagdollBone)> {
        self.bones.iter().enumerate().find(|(_, b)| b.name == name)
    }

    /// Ordered slice of [`RigidBodyId`]s for all bones (suitable for passing to
    /// [`FootGroundSolver::solve`] as `exclude_bodies`).
    #[inline]
    pub fn body_ids(&self) -> &[RigidBodyId] {
        &self.body_ids
    }

    /// Initial world-space bind transforms of all bones in bone-index order.
    #[inline]
    pub fn bind_transforms(&self) -> &[Transform] {
        &self.bind_transforms
    }

    /// Reads the current world-space [`Transform`]s of all bones from `world`.
    pub fn current_transforms(&self, world: &PhysicsWorld) -> Vec<Transform> {
        self.bones
            .iter()
            .map(|bone| match world.body(bone.body_id) {
                Some(b) => Transform {
                    position: b.position,
                    rotation: b.rotation,
                    ..bone.bind_transform
                },
                None => bone.bind_transform,
            })
            .collect()
    }

    /// Computes output world-space [`Transform`]s blending `target_transforms` and the live
    /// [`PhysicsWorld`] poses according to [`Self::mode`].
    pub fn blended_transforms(
        &self,
        world: &PhysicsWorld,
        target_transforms: &[Transform],
    ) -> Vec<Transform> {
        let blend_alpha = match self.mode {
            RagdollMode::Kinematic => 0.0,
            RagdollMode::Blending { alpha } => {
                if alpha.is_finite() {
                    alpha.clamp(0.0, 1.0)
                } else {
                    1.0
                }
            }
            RagdollMode::ActivePd { .. } | RagdollMode::FullRagdoll => 1.0,
        };
        self.bones
            .iter()
            .enumerate()
            .map(|(i, bone)| {
                let target = target_transforms
                    .get(i)
                    .copied()
                    .unwrap_or(bone.bind_transform);
                let Some(b) = world.body(bone.body_id) else {
                    return target;
                };
                if blend_alpha <= 0.0 {
                    target
                } else if blend_alpha >= 1.0 {
                    Transform {
                        position: b.position,
                        rotation: b.rotation,
                        ..target
                    }
                } else {
                    let qt = normalize_quat_safe(target.rotation);
                    let mut qp = normalize_quat_safe(b.rotation);
                    if qt.dot(qp) < 0.0 {
                        qp = -qp;
                    }
                    Transform {
                        position: target.position.lerp(b.position, blend_alpha),
                        rotation: qt.slerp(qp, blend_alpha),
                        ..target
                    }
                }
            })
            .collect()
    }

    /// Resets every bone in `world` back to its initial [`Self::bind_transforms`] pose with zero
    /// linear/angular velocity and cleared force/torque accumulators.
    pub fn reset_to_bind(&self, world: &mut PhysicsWorld) {
        let want_kinematic = self.mode == RagdollMode::Kinematic;
        for bone in &self.bones {
            let Some(body) = world.body_mut(bone.body_id) else {
                continue;
            };
            body.position = bone.bind_transform.position;
            body.rotation = normalize_quat_safe(bone.bind_transform.rotation);
            body.linear_velocity = Vec3::ZERO;
            body.angular_velocity = Vec3::ZERO;
            body.force_accum = Vec3::ZERO;
            body.torque_accum = Vec3::ZERO;
            if want_kinematic {
                body.body_type = BodyType::Kinematic;
                body.sleeping = false;
            } else {
                body.body_type = BodyType::Dynamic;
                body.set_mass(bone.mass);
                body.wake_up();
            }
        }
    }

    /// Applies a localized instantaneous world-space hit `impulse` (`N·s`) to `bone_index` at
    /// `world_point`, waking the entire connected ragdoll island for immediate physical knockback
    /// or stagger reactions. Returns `true` if `bone_index` refers to a live dynamic bone.
    pub fn apply_hit_impulse(
        &self,
        world: &mut PhysicsWorld,
        bone_index: usize,
        impulse: Vec3,
        world_point: Vec3,
    ) -> bool {
        if !(impulse.is_finite() && world_point.is_finite()) {
            return false;
        }
        let Some(bone) = self.bones.get(bone_index) else {
            return false;
        };
        let _ = world.wake_island(bone.body_id);
        let Some(body) = world.body_mut(bone.body_id) else {
            return false;
        };
        if body.body_type != BodyType::Dynamic {
            return false;
        }
        body.apply_impulse_at_point(impulse, world_point);
        body.angular_velocity = body
            .angular_velocity
            .clamp_length_max(self.max_angular_velocity);
        true
    }

    /// Steps active motor controllers for `dt` seconds toward `target_transforms` (indexed by bone
    /// index, falling back to [`Self::bind_transforms`] for omitted trailing entries) prior to
    /// calling [`PhysicsWorld::step`].
    pub fn step_active_motors(
        &self,
        world: &mut PhysicsWorld,
        target_transforms: &[Transform],
        dt: f32,
    ) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        match self.mode {
            RagdollMode::Kinematic => {
                let inv_dt = 1.0 / dt.max(1e-5);
                for (i, bone) in self.bones.iter().enumerate() {
                    let target = target_transforms
                        .get(i)
                        .copied()
                        .unwrap_or(bone.bind_transform);
                    if !(target.position.is_finite() && target.rotation.is_finite()) {
                        continue;
                    }
                    let target_rot = normalize_quat_safe(target.rotation);
                    let Some(body) = world.body_mut(bone.body_id) else {
                        continue;
                    };
                    if body.body_type != BodyType::Kinematic {
                        body.body_type = BodyType::Kinematic;
                        body.sleeping = false;
                    }
                    let delta_pos = target.position - body.position;
                    if delta_pos.length_squared() > 9.0 {
                        body.position = target.position;
                        body.rotation = target_rot;
                        body.linear_velocity = Vec3::ZERO;
                        body.angular_velocity = Vec3::ZERO;
                    } else {
                        let angle_err = shortest_angular_error_world(body.rotation, target_rot);
                        body.linear_velocity = delta_pos * inv_dt;
                        body.angular_velocity = angle_err * inv_dt;
                    }
                }
            }
            RagdollMode::FullRagdoll => {
                for bone in &self.bones {
                    if let Some(body) = world.body_mut(bone.body_id) {
                        if body.body_type != BodyType::Dynamic {
                            body.body_type = BodyType::Dynamic;
                            body.set_mass(bone.mass);
                            body.wake_up();
                        }
                        if !body.sleeping {
                            body.angular_velocity = body
                                .angular_velocity
                                .clamp_length_max(self.max_angular_velocity);
                        }
                    }
                }
            }
            RagdollMode::ActivePd {
                stiffness,
                damping,
                max_torque,
            } => {
                self.apply_pd_torques(world, target_transforms, dt, stiffness, damping, max_torque);
            }
            RagdollMode::Blending { alpha } => {
                let phys_w = if alpha.is_finite() {
                    alpha.clamp(0.0, 1.0)
                } else {
                    1.0
                };
                let track_w = 1.0 - phys_w;
                if track_w <= 1e-4 {
                    for bone in &self.bones {
                        if let Some(body) = world.body_mut(bone.body_id)
                            && body.body_type != BodyType::Dynamic
                        {
                            body.body_type = BodyType::Dynamic;
                            body.set_mass(bone.mass);
                            body.wake_up();
                        }
                    }
                } else {
                    let kp = 460.0 * track_w;
                    let kd = 42.0 * track_w.sqrt();
                    let cap = 340.0 * track_w;
                    self.apply_pd_torques(world, target_transforms, dt, kp, kd, cap);
                }
            }
        }
    }

    fn apply_pd_torques(
        &self,
        world: &mut PhysicsWorld,
        target_transforms: &[Transform],
        dt: f32,
        stiffness: f32,
        damping: f32,
        max_torque: f32,
    ) {
        let base_kp = if stiffness.is_finite() {
            stiffness.max(0.0)
        } else {
            0.0
        };
        let base_kd = if damping.is_finite() {
            damping.max(0.0)
        } else {
            0.0
        };
        let torque_cap = if max_torque.is_finite() {
            max_torque.max(0.0)
        } else {
            0.0
        };
        if torque_cap <= 0.0 || (base_kp <= 0.0 && base_kd <= 0.0) {
            return;
        }

        for (i, bone) in self.bones.iter().enumerate() {
            let target = target_transforms
                .get(i)
                .copied()
                .unwrap_or(bone.bind_transform);
            if !target.rotation.is_finite() {
                continue;
            }
            let target_rot = normalize_quat_safe(target.rotation);
            let Some(body) = world.body_mut(bone.body_id) else {
                continue;
            };
            if body.body_type != BodyType::Dynamic {
                body.body_type = BodyType::Dynamic;
                body.set_mass(bone.mass);
                body.wake_up();
            }
            if !body.sleeping {
                body.angular_velocity = body
                    .angular_velocity
                    .clamp_length_max(self.max_angular_velocity);
            }

            let weight = bone.motor_weight.max(0.0);
            let kp = base_kp * weight;
            let kd = base_kd * weight;
            if kp <= 0.0 && kd <= 0.0 {
                continue;
            }

            let cur_rot = normalize_quat_safe(body.rotation);
            let inv_rot = cur_rot.conjugate();
            let err_world = shortest_angular_error_world(cur_rot, target_rot);
            let err_local = inv_rot * err_world;
            let vel_local = inv_rot * body.angular_velocity;
            let inv_i = body.local_inv_inertia();

            let mut torque_local = Vec3::ZERO;
            for axis in 0..3 {
                let ii = inv_i[axis];
                if ii <= 1e-12 {
                    continue;
                }
                let kp_eff = kp / (1.0 + 0.5 * kp * dt * dt * ii);
                let kd_eff = kd / (1.0 + kd * dt * ii);
                torque_local[axis] = kp_eff * err_local[axis] - kd_eff * vel_local[axis];
            }

            let torque_world = (cur_rot * torque_local).clamp_length_max(torque_cap);
            if torque_world.is_finite() && torque_world.length_squared() > 1e-10 {
                body.apply_torque(torque_world);
            }
        }
    }
}

/// Shortest-arc world-space rotation vector (`axis * angle`, `angle in 0..=PI`) rotating `current`
/// into `target` without `acos` domain singularities.
#[inline]
pub(crate) fn shortest_angular_error_world(current: Quat, target: Quat) -> Vec3 {
    let qc = normalize_quat_safe(current);
    let qt = normalize_quat_safe(target);
    let mut q_err = qt * qc.conjugate();
    if q_err.w < 0.0 {
        q_err = -q_err;
    }
    let v = Vec3::new(q_err.x, q_err.y, q_err.z);
    let sin_half = v.length();
    if sin_half > 1e-7 {
        let angle = 2.0 * sin_half.atan2(q_err.w.max(0.0));
        (v / sin_half) * angle
    } else {
        2.0 * v
    }
}
