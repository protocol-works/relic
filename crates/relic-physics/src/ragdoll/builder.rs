//! Declarative builder assembling an articulated [`Ragdoll`] into a [`PhysicsWorld`]
//! ([`RagdollBuilder`]).

use glam::Vec3;
use relic_core::{NodeId, Transform};

use super::{Ragdoll, RagdollBone, RagdollJointLimit, RagdollMode};
use crate::body::{
    BodyType, ColliderMaterial, PhysicsShape, RigidBody, RigidBodyId, normalize_quat_safe,
};
use crate::joints::{ConeTwistJoint, HingeJoint};
use crate::world::PhysicsWorld;

#[derive(Clone, Debug)]
struct PendingBone {
    name: String,
    parent: Option<usize>,
    shape: PhysicsShape,
    mass: f32,
    bind_transform: Transform,
    parent_anchor: Vec3,
    child_anchor: Vec3,
    limit: RagdollJointLimit,
    motor_weight: f32,
    scene_node: Option<NodeId>,
}

/// Declarative builder assembling an articulated [`Ragdoll`] into a [`PhysicsWorld`].
#[derive(Clone, Debug)]
pub struct RagdollBuilder {
    bones: Vec<PendingBone>,
    mode: RagdollMode,
    material: ColliderMaterial,
    linear_damping: f32,
    angular_damping: f32,
    max_angular_velocity: f32,
    ccd: bool,
    can_sleep: bool,
}

impl Default for RagdollBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl RagdollBuilder {
    /// Creates an empty [`RagdollBuilder`] defaulting to [`RagdollMode::default`] (`ActivePd`).
    pub fn new() -> Self {
        Self {
            bones: Vec::new(),
            mode: RagdollMode::default(),
            material: ColliderMaterial::new(0.08, 0.82),
            linear_damping: 0.12,
            angular_damping: 0.35,
            max_angular_velocity: 50.0,
            ccd: false,
            can_sleep: true,
        }
    }

    /// Sets the initial [`RagdollMode`] when spawned into a [`PhysicsWorld`].
    #[inline]
    #[must_use]
    pub fn with_mode(mut self, mode: RagdollMode) -> Self {
        self.mode = mode;
        self
    }

    /// Sets the surface [`ColliderMaterial`] shared by spawned bone capsules.
    #[inline]
    #[must_use]
    pub fn with_material(mut self, material: ColliderMaterial) -> Self {
        self.material = material;
        self
    }

    /// Sets exponential `(linear_damping, angular_damping)` rates for dynamic bone bodies.
    #[inline]
    #[must_use]
    pub fn with_damping(mut self, linear_damping: f32, angular_damping: f32) -> Self {
        self.linear_damping = linear_damping.max(0.0);
        self.angular_damping = angular_damping.max(0.0);
        self
    }

    /// Sets the per-bone angular speed safety ceiling in `rad/s` (`50.0` by default) preventing
    /// low-inertia extremity capsules from spinning excessively under extreme off-center impacts.
    #[inline]
    #[must_use]
    pub fn with_max_angular_velocity(mut self, max_angular_velocity: f32) -> Self {
        if max_angular_velocity.is_finite() {
            self.max_angular_velocity = max_angular_velocity.max(1.0);
        }
        self
    }

    /// Enables or disables Continuous Collision Detection (CCD) on all ragdoll bone bodies.
    #[inline]
    #[must_use]
    pub const fn with_ccd(mut self, ccd: bool) -> Self {
        self.ccd = ccd;
        self
    }

    /// Configures whether dynamic ragdoll bones may enter sleep when stationary.
    #[inline]
    #[must_use]
    pub const fn with_can_sleep(mut self, can_sleep: bool) -> Self {
        self.can_sleep = can_sleep;
        self
    }

    /// Number of bones currently queued in this builder.
    #[inline]
    pub fn bone_count(&self) -> usize {
        self.bones.len()
    }

    /// Appends an unconstrained root bone (typically `"pelvis"`) and returns its bone index.
    pub fn add_root(
        &mut self,
        name: impl Into<String>,
        shape: PhysicsShape,
        mass: f32,
        bind_transform: Transform,
    ) -> usize {
        let idx = self.bones.len();
        self.bones.push(PendingBone {
            name: name.into(),
            parent: None,
            shape,
            mass: mass.max(1e-3),
            bind_transform: Transform {
                rotation: normalize_quat_safe(bind_transform.rotation),
                ..bind_transform
            },
            parent_anchor: Vec3::ZERO,
            child_anchor: Vec3::ZERO,
            limit: RagdollJointLimit::BallSocket,
            motor_weight: 1.0,
            scene_node: None,
        });
        idx
    }

    /// Appends a child bone attached to `parent` at shared `world_pivot` (automatically computing
    /// exact local anchors in both `parent` and child bind frames) and returns its bone index.
    pub fn add_bone_at_world_pivot(
        &mut self,
        name: impl Into<String>,
        parent: usize,
        shape: PhysicsShape,
        mass: f32,
        bind_transform: Transform,
        world_pivot: Vec3,
        limit: RagdollJointLimit,
    ) -> usize {
        let child_rot = normalize_quat_safe(bind_transform.rotation);
        let (parent_anchor, valid_parent) = match self.bones.get(parent) {
            Some(p) => {
                let anchor = p.bind_transform.rotation.conjugate()
                    * (world_pivot - p.bind_transform.position);
                (anchor, Some(parent))
            }
            None => (Vec3::ZERO, None),
        };
        let child_anchor = child_rot.conjugate() * (world_pivot - bind_transform.position);
        self.add_bone_with_local_anchors(
            name,
            valid_parent,
            shape,
            mass,
            Transform {
                rotation: child_rot,
                ..bind_transform
            },
            parent_anchor,
            child_anchor,
            limit,
        )
    }

    /// Appends a child bone with explicit `(parent_anchor, child_anchor)` local pivots and returns
    /// its bone index.
    pub fn add_bone_with_local_anchors(
        &mut self,
        name: impl Into<String>,
        parent: Option<usize>,
        shape: PhysicsShape,
        mass: f32,
        bind_transform: Transform,
        parent_anchor: Vec3,
        child_anchor: Vec3,
        limit: RagdollJointLimit,
    ) -> usize {
        let valid_parent = parent.filter(|&p| p < self.bones.len());
        let idx = self.bones.len();
        self.bones.push(PendingBone {
            name: name.into(),
            parent: valid_parent,
            shape,
            mass: mass.max(1e-3),
            bind_transform: Transform {
                rotation: normalize_quat_safe(bind_transform.rotation),
                ..bind_transform
            },
            parent_anchor,
            child_anchor,
            limit,
            motor_weight: 1.0,
            scene_node: None,
        });
        idx
    }

    /// Adjusts the active PD motor gain weight (`>= 0.0`) on `bone_index`.
    pub fn set_bone_motor_weight(&mut self, bone_index: usize, weight: f32) -> &mut Self {
        if let Some(bone) = self.bones.get_mut(bone_index)
            && weight.is_finite()
        {
            bone.motor_weight = weight.max(0.0);
        }
        self
    }

    /// Links `bone_index` to a [`relic_core::Scene`] `node` so [`PhysicsWorld::sync_to_scene`]
    /// updates its transform automatically.
    pub fn set_bone_scene_node(&mut self, bone_index: usize, node: NodeId) -> &mut Self {
        if let Some(bone) = self.bones.get_mut(bone_index) {
            bone.scene_node = Some(node);
        }
        self
    }

    /// Instantiates all rigid bodies and anatomical joints (with self-collision disabled between
    /// adjacent connected bones) inside `world` and returns the live [`Ragdoll`].
    pub fn build(self, world: &mut PhysicsWorld) -> Ragdoll {
        let is_kinematic = self.mode == RagdollMode::Kinematic;
        let mut spawned_bones: Vec<RagdollBone> = Vec::with_capacity(self.bones.len());
        let mut body_ids: Vec<RigidBodyId> = Vec::with_capacity(self.bones.len());
        let mut bind_transforms: Vec<Transform> = Vec::with_capacity(self.bones.len());

        for pending in self.bones {
            let body_type = if is_kinematic {
                BodyType::Kinematic
            } else {
                BodyType::Dynamic
            };
            let mut rb = match body_type {
                BodyType::Kinematic => RigidBody::kinematic(pending.shape.clone()),
                BodyType::Dynamic | BodyType::Static => {
                    RigidBody::dynamic(pending.shape.clone(), pending.mass)
                }
            };
            rb = rb
                .with_position(pending.bind_transform.position)
                .with_rotation(pending.bind_transform.rotation)
                .with_restitution(self.material.restitution)
                .with_friction(self.material.friction)
                .with_damping(self.linear_damping, self.angular_damping)
                .with_ccd(self.ccd)
                .with_can_sleep(self.can_sleep);
            if let Some(node) = pending.scene_node {
                rb = rb.with_scene_node(node);
            }
            let body_id = world.add_body(rb);

            let joint_id = pending.parent.and_then(|p_idx| {
                let parent_body_id = *body_ids.get(p_idx)?;
                Some(match pending.limit {
                    RagdollJointLimit::BallSocket => world.add_cone_twist_joint(
                        ConeTwistJoint::new(
                            parent_body_id,
                            pending.parent_anchor,
                            body_id,
                            pending.child_anchor,
                        )
                        .with_collide_connected(false),
                    ),
                    RagdollJointLimit::Hinge {
                        parent_axis,
                        child_axis,
                        min_angle,
                        max_angle,
                    } => world.add_hinge_joint(
                        HingeJoint::new(
                            parent_body_id,
                            pending.parent_anchor,
                            parent_axis,
                            body_id,
                            pending.child_anchor,
                            child_axis,
                        )
                        .with_limits(min_angle, max_angle)
                        .with_collide_connected(false),
                    ),
                    RagdollJointLimit::ConeTwist {
                        twist_axis,
                        swing_limit_1,
                        swing_limit_2,
                        twist_min,
                        twist_max,
                    } => world.add_cone_twist_joint(
                        ConeTwistJoint::new(
                            parent_body_id,
                            pending.parent_anchor,
                            body_id,
                            pending.child_anchor,
                        )
                        .with_twist_axis(twist_axis)
                        .with_swing_limits(swing_limit_1, swing_limit_2)
                        .with_twist_limits(twist_min, twist_max)
                        .with_collide_connected(false),
                    ),
                })
            });

            body_ids.push(body_id);
            bind_transforms.push(pending.bind_transform);
            spawned_bones.push(RagdollBone {
                name: pending.name,
                parent: pending.parent,
                body_id,
                joint_id,
                shape: pending.shape,
                mass: pending.mass,
                bind_transform: pending.bind_transform,
                parent_anchor: pending.parent_anchor,
                child_anchor: pending.child_anchor,
                limit: pending.limit,
                motor_weight: pending.motor_weight,
            });
        }

        Ragdoll::from_built(
            spawned_bones,
            body_ids,
            bind_transforms,
            self.mode,
            self.max_angular_velocity,
        )
    }

    /// Alias for [`Self::build`]: spawns the ragdoll into `world`.
    #[inline]
    pub fn spawn(self, world: &mut PhysicsWorld) -> Ragdoll {
        self.build(world)
    }
}
