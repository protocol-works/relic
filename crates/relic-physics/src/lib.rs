//! # relic-physics
//!
//! Deterministic GPU-free rigid-body simulation, collision manifolds, constraints, spatial queries,
//! damped springs, and spring-eased orbit camera helpers for
//! [Relic](https://github.com/protocol-works/relic):
//!
//! * [`PhysicsWorld`] — deterministic fixed-substep (`<= 1/240 s`) rigid-body & collision engine
//!   with dynamic fattened-AABB [`DynamicBvh`] + SAH static broadphase, cohesive sleeping islands,
//!   opt-in per-body [`RigidBody::with_ccd`] continuous collision detection, exact `Sphere` /
//!   `Box` / `Capsule` / `O(log N)` concave `TriMesh` contact manifolds, sequential-impulse (PGS)
//!   Coulomb friction & Baumgarte position projection, [`DistanceJoint`] and [`HingeJoint`]
//!   constraints, raycasts, continuous sphere & capsule sweeps, [`KinematicCharacterController`]
//!   (`move_and_slide`) character locomotion, raycast vehicle suspension, and
//!   [`relic_core::Scene`] transform synchronization.
//! * [`SpringValue`] and [`SpringVec3`] — 1D and 3D damped springs integrated with fixed
//!   sub-steps (≤ 1/240 s) so stiff and elastic springs stay stable at any framerate.
//! * [`SpringCamera`] — smooth damped orbit, pan, and zoom camera controller.
//! * [`MapControls`] / [`ArcballControls`] / [`FlyControls`] — ground-plane map, free-rotation
//!   arcball, and free-flight camera rigs ([`controls`]).
//! * [`NavMesh`] & [`CrowdSimulator`] — walkable triangle-soup / [`relic_core::MeshData`] navmesh
//!   baking with `O(log N)` BVH nearest-point & surface raycasting, A* + Simple Stupid Funnel
//!   string-pulling ([`NavPath`]) with [`OffMeshLink`] support, and RVO2 / ORCA multi-agent crowd
//!   avoidance ([`nav`]).
//!
//! Everything here is a pure function of the `dt` inputs you feed it: no clocks, no global RNG.
//!
//! ```
//! use relic_physics::{PhysicsShape, PhysicsWorld, RigidBody, SpringCamera, SpringValue};
//! use glam::Vec3;
//!
//! let mut pulse = SpringValue::underdamped(0.0, 140.0, 0.45);
//! pulse.impulse(6.0);
//! assert!(pulse.step(1.0 / 60.0) > 0.0);
//!
//! let mut rig = SpringCamera::new(Vec3::ZERO, 0.4, 0.3, 10.0);
//! rig.orbit_by(0.25, -0.1);
//! rig.step(1.0 / 60.0);
//! let cam = rig.camera(16.0 / 9.0);
//! assert!(cam.eye.length() > 9.0);
//!
//! let mut world = PhysicsWorld::new();
//! world.add_body(
//!     RigidBody::fixed(PhysicsShape::box_shape(Vec3::new(10.0, 0.5, 10.0)))
//!         .with_xyz(0.0, -0.5, 0.0),
//! );
//! let ball = world.add_body(
//!     RigidBody::dynamic(PhysicsShape::sphere(0.5), 1.0).with_xyz(0.0, 2.0, 0.0),
//! );
//! for _ in 0..120 {
//!     world.step(1.0 / 60.0);
//! }
//! assert!((world.body(ball).expect("ball").position.y - 0.5).abs() < 0.05);
//! ```

#![forbid(unsafe_code)]
#![warn(missing_docs)]
#![warn(clippy::expect_used, clippy::panic)]

pub mod body;
mod broadphase;
pub mod buoyancy;
pub mod bvh;
mod ccd;
pub mod character;
pub mod collide;
pub mod controls;
pub mod destructible;
pub mod dynamic_bvh;
pub mod joints;
pub mod kcc;
mod manifold;
pub mod nav;
pub mod query;
pub mod ragdoll;
pub mod solver;
pub mod spring;
pub mod world;

pub use body::{BodyType, ColliderMaterial, PhysicsShape, RigidBody, RigidBodyId};
pub use buoyancy::{
    BuoyancyConfig, BuoyancyPontoon, BuoyancyStepStats, BuoyantBody, DEFAULT_BUOYANCY_ANGULAR_DRAG,
    DEFAULT_BUOYANCY_FLOW_DRAG, DEFAULT_BUOYANCY_LINEAR_DRAG, DEFAULT_FLUID_DENSITY,
    PontoonProfile, SEAWATER_FLUID_DENSITY, apply_buoyancy_step, apply_buoyancy_step_with_config,
    evaluate_body_submergence,
};
pub use bvh::{CachedTriangle, TriBvhNode, TriMeshBvh};
pub use character::{CharacterController, CharacterControllerConfig, CharacterMoveInput};
pub use collide::{
    ContactManifold, ContactPoint, MAX_MANIFOLD_POINTS, ManifoldPoints, closest_point_on_triangle,
    closest_points_segment_segment, collide_bodies, collide_shapes,
};
pub use controls::{
    ArcballControls, ArcballDrag, FlyControls, FlyInput, MapControls, MapDrag, PointerButton,
    PointerEvent, arcball_point,
};
pub use destructible::{
    DestructibleBody, DestructibleConfig, DestructibleState, ImpactOutcome, ShardState,
};
pub use dynamic_bvh::{
    DEFAULT_FATTEN_MARGIN, DynamicAabbTree, DynamicBvh, DynamicBvhProxyId, DynamicBvhUpdate,
};
pub use joints::{ConeTwistJoint, DistanceJoint, HingeJoint, JointId};
pub use kcc::KinematicCharacterController;
pub use nav::{
    CrowdAgent, CrowdAgentConfig, CrowdAgentId, CrowdAgentState, CrowdObstacleSegment,
    CrowdSimulator, NavMesh, NavMeshBuilder, NavMeshConfig, NavNearestPoint, NavPath, NavPoly,
    NavPolyId, NavRayHit, NavWaypointKind, OffMeshLink, OffMeshLinkId,
};
pub use query::{CharacterMoveResult, PhysicsRayHit, SweepHit, WheelSuspensionSample};
pub use ragdoll::{
    FootGroundOutput, FootGroundSample, FootGroundSolver, HUMANOID_STANDING_PELVIS_HEIGHT,
    HumanoidRagdollBone, Ragdoll, RagdollBone, RagdollBuilder, RagdollJointLimit, RagdollMode,
};
pub use solver::{POSITION_BETA, POSITION_SLOP};
pub use spring::{SpringCamera, SpringValue, SpringVec3};
pub use world::{ContactRefresh, PhysicsWorld};

/// Re-export of the math library used in this crate's public API.
pub use relic_core::glam;
