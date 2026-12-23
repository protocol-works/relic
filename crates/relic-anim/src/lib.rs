//! # relic-anim
//!
//! Deterministic, GPU- and UI-free character animation, spring inertialization, blend spaces,
//! inverse kinematics, procedural spring bones, and lightweight motion matching for
//! [Relic](https://github.com/protocol-works/relic):
//!
//! * [`Rig`] / [`LocalPose`] / [`ModelPose`] / [`BoneMask`] / [`RootMotionDelta`] — flat,
//!   topological (`parent < child`) bone hierarchies and reusable pose buffers (`0` steady-state
//!   heap allocations), bridging directly with [`relic_core::Skeleton`] and [`relic_core::Scene`].
//! * [`PoseClip`] / [`BoneTrack`] / [`AnimEvent`] — rig-indexed keyframe sampling (`Step`,
//!   `Linear`, `CubicSpline`), wrap-safe root-motion extraction, deterministic `[prev_t, cur_t)`
//!   timeline events, and conversion from [`relic_core::AnimationClip`].
//! * [`Inertializer`] — David Bollo / Daniel Holden ("Spring-It-On") critically-damped spring
//!   inertialization evaluating a single target clip per frame with zero-pop mid-transition
//!   re-interrupts.
//! * [`AnimStateMachine`] / [`BlendSpace1D`] / [`BlendSpace2D`] — explicit `enum`-typed state
//!   machine with inertialized or crossfaded transitions plus phase-synchronized 1D and 2D
//!   (polar gradient-band & Shepard inverse-distance) locomotion blend spaces.
//! * [`solve_two_bone_ik`] / [`solve_fabrik`] / [`solve_look_at_chain`] / [`apply_stride_warp`] /
//!   [`apply_orientation_warp`] — closed-form Two-Bone IK (terrain foot-planting & VR arm/elbow
//!   IK), multi-bone FABRIK with cone limits, distributed spine/neck/head aim IK, and locomotion
//!   stride & orientation warping.
//! * [`apply_twist_bone`] / [`SpringBoneChain`] / [`SpringBoneCollider`] — swing-twist roll
//!   redistribution and deterministic sub-stepped spring-bone chains with sphere/capsule collider
//!   push-out for hair, capes, and straps.
//! * [`MotionDatabase`] / [`TrajectoryPredictor`] / [`search_best_frame`] — pure-Rust z-score
//!   normalized motion matching paired with [`Inertializer`].
//!
//! ```
//! use glam::{Quat, Vec3};
//! use relic_anim::{
//!     Inertializer, LocalPose, ModelPose, Rig, TwoBoneIkConfig, solve_two_bone_ik,
//! };
//! use relic_core::Transform;
//!
//! let mut builder = Rig::builder();
//! let hip = builder.add_root("hip", Transform::from_xyz(0.0, 1.0, 0.0));
//! let knee = builder.add_bone("knee", hip, Transform::from_xyz(0.0, -0.45, 0.02));
//! let foot = builder.add_bone("foot", knee, Transform::from_xyz(0.0, -0.45, 0.0));
//! let rig = builder.build().expect("valid topological rig");
//!
//! let mut local = LocalPose::from_rig(&rig);
//! let mut inertial = Inertializer::new(rig.bone_count(), 0.08);
//! inertial.update_and_apply(1.0 / 60.0, &mut local);
//!
//! let mut model = ModelPose::from_rig(&rig);
//! model.compute_from(&rig, &local);
//!
//! let target = Vec3::new(0.0, 0.22, 0.18);
//! let ik = TwoBoneIkConfig::new(hip, knee, foot, target, Vec3::new(0.0, 0.6, 1.0));
//! assert!(solve_two_bone_ik(&rig, &mut local, &mut model, &ik));
//! assert!(model.transform(foot).position.distance(target) < 1e-4);
//! ```

#![forbid(unsafe_code)]
#![warn(missing_docs)]
#![warn(clippy::expect_used, clippy::panic)]

pub mod clip;
pub mod graph;
pub mod ik;
pub mod inertialize;
pub mod math;
pub mod motion_match;
pub mod pose;
pub mod rig;
pub mod secondary;

pub use clip::{AnimEvent, BoneTrack, PoseClip};
pub use graph::{
    AnimParams, AnimStateMachine, AnimStateSource, BlendMode2D, BlendSample1D, BlendSample2D,
    BlendSpace1D, BlendSpace2D, BlendWeights1D, MAX_BLEND2D_ACTIVE, TransitionKind,
};
pub use ik::{
    FabrikConfig, LookAtBone, LookAtConfig, OrientationWarpConfig, StrideWarpConfig,
    TwoBoneIkConfig, apply_orientation_warp, apply_stride_warp, solve_fabrik, solve_look_at_chain,
    solve_two_bone_ik,
};
pub use inertialize::{BoneInertialState, DEFAULT_INERTIAL_HALF_LIFE, Inertializer};
pub use motion_match::{
    DEFAULT_TRAJECTORY_HORIZONS, MOTION_FEATURE_DIM, MotionDatabase, MotionDatabaseBuilder,
    MotionFeature, MotionFeatureWeights, MotionFrameMeta, MotionMatchResult, MotionQuery,
    TrajectoryPredictor, search_best_frame,
};
pub use pose::{BoneMask, LocalPose, ModelPose, RootMotionDelta, RootMotionMode};
pub use rig::{Rig, RigBuilder, RigError};
pub use secondary::{
    SpringBoneChain, SpringBoneCollider, SpringBoneConfig, TwistHelper, apply_twist_bone,
    apply_twist_chain,
};

/// Re-export of the math library used across this crate's public API.
pub use relic_core::glam;
