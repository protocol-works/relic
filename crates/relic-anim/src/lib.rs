//! # relic-anim
//!
//! Deterministic, GPU- and UI-free character animation, spring inertialization, blend spaces,
//! inverse kinematics, procedural spring bones, and lightweight motion matching for
//! [Relic](https://github.com/protocol-works/relic):
//!
//! * [`Rig`] / [`LocalPose`] / [`ModelPose`] / [`BoneMask`] / [`RootMotionDelta`] — flat,
//!   topological (`parent < child`) bone hierarchies, subtree & per-joint blend masks, and
//!   reusable pose buffers (`0` steady-state heap allocations), bridging directly with
//!   [`relic_core::Skeleton`] and [`relic_core::Scene`].
//! * [`PoseClip`] / [`BoneTrack`] / [`AnimEvent`] / [`EventTrack`] — rig-indexed keyframe sampling
//!   (`Step`, `Linear`, `CubicSpline`), wrap-safe root-motion extraction, deterministic
//!   `[prev_t, cur_t)` timeline notifies across loop wraps, and conversion from
//!   [`relic_core::AnimationClip`].
//! * [`Inertializer`] — David Bollo / Daniel Holden ("Spring-It-On") critically-damped spring
//!   inertialization evaluating a single target clip per frame with zero-pop mid-transition
//!   re-interrupts.
//! * [`DeadBlender`] — blends out of a motion that carries on with fading velocity, for transitions
//!   between very different motions.
//! * [`AnimStateMachine`] / [`LayeredAnimGraph`] / [`AnimPoseLayer`] / [`LayerBlendMode`] /
//!   [`AnimBlackboard`] / [`AnimParam`] / [`AnimTransition`] / [`TransitionCondition`] /
//!   [`BlendSpace1D`] / [`BlendSpace2D`] — explicit `enum`-typed or blackboard-driven state
//!   machines with priority-ordered crossfade & spring-inertialized transitions, exit times,
//!   masked `Override` and reference-pose `Additive` layers, and phase-synchronized 1D & 2D
//!   locomotion blend spaces.
//! * [`solve_two_bone_ik`] / [`solve_fabrik`] / [`solve_look_at_chain`] / [`apply_stride_warp`] /
//!   [`apply_orientation_warp`] — closed-form Two-Bone IK (terrain foot-planting & VR arm/elbow
//!   IK), multi-bone FABRIK with cone limits, distributed spine/neck/head aim IK, and locomotion
//!   stride & orientation warping.
//! * [`apply_twist_bone`] / [`SpringBoneChain`] / [`SpringBoneCollider`] — swing-twist roll
//!   redistribution and deterministic sub-stepped spring-bone chains with sphere/capsule collider
//!   push-out for hair, capes, and straps.
//! * [`MotionDatabase`] / [`TrajectoryPredictor`] / [`search_best_frame`] — pure-Rust z-score
//!   normalized motion matching paired with [`Inertializer`].
//! * [`HumanoidRig`] / [`PoseBuilder`] / [`ClipBuilder`] / [`GaitGenerator`] /
//!   [`HumanoidAnimator`] / [`audit_clip`] — degree-based anatomical DSL, pose-to-pose spline &
//!   overlapping-action clip authoring with foot plants, locomotion & gesture synthesizers, one-call
//!   character controller facade, and self-verifying clip auditing.
//! * [`HandPose`] / [`GaitCycle`] / [`LocomotionSet`] — finger poses, gaits derived from speed and
//!   leg length, and a whole set of them from standing to running.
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
//!
//! Or synthesize, self-audit, and drive a full humanoid character with zero raw quaternion math:
//!
//! ```
//! use glam::Vec3;
//! use relic_anim::{
//!     AnimStateSource, GaitGenerator, GaitParams, HumanoidAnimator, HumanoidRig, IdleParams,
//!     audit_clip,
//! };
//!
//! #[derive(Clone, Copy, PartialEq, Eq)]
//! enum Loco { Idle, Walk }
//!
//! let humanoid = HumanoidRig::standard();
//! let idle = GaitGenerator::idle(&humanoid, &IdleParams::default());
//! let walk = GaitGenerator::walk(&humanoid, &GaitParams::default());
//! assert!(audit_clip(&humanoid, &walk, 1.2).is_clean());
//!
//! let mut animator = HumanoidAnimator::new(
//!     humanoid,
//!     vec![idle, walk],
//!     Loco::Idle,
//!     AnimStateSource::looping_clip(0),
//! )
//! .with_state(Loco::Walk, AnimStateSource::looping_clip(1));
//!
//! animator.set_state(Loco::Walk);
//! animator.set_look_at(Some(Vec3::new(0.4, 1.6, 2.5)));
//! animator.step(1.0 / 60.0, 1.2, |_x, _z| 0.0);
//! ```

#![forbid(unsafe_code)]
#![warn(missing_docs)]
#![warn(clippy::expect_used, clippy::panic)]

pub mod audit;
pub mod clip;
pub mod clip_builder;
pub mod dead_blend;
mod foot;
pub mod gait;
pub mod graph;
pub mod hand_pose;
pub mod humanoid;
pub mod ik;
pub mod inertialize;
pub mod math;
pub mod motion_match;
pub mod pose;
pub mod pose_builder;
mod pose_motion;
pub mod rig;
pub mod secondary;

pub use audit::{
    AuditedState, ClipAuditIssue, ClipAuditReport, ClipAuditThresholds, GroundMotion, JointAxis,
    JointLimitViolation, TransitionAuditConfig, TransitionAuditReport, TransitionQuality,
    audit_clip, audit_clip_with_thresholds, audit_transitions,
};
pub use clip::{AnimEvent, BoneTrack, EventTrack, PoseClip};
pub use clip_builder::{ClipBuilder, Ease};
pub use dead_blend::DeadBlender;
pub use gait::{
    GaitCycle, GaitGenerator, GaitKind, GaitParams, IdleParams, JumpParams, LocomotionSet,
    SitParams, StairParams,
};
pub use graph::{
    AnimBlackboard, AnimGraph, AnimLayer, AnimParam, AnimParams, AnimPoseLayer, AnimStateMachine,
    AnimStateSource, AnimStepOutput, AnimTransition, BlendMode2D, BlendSample1D, BlendSample2D,
    BlendSpace1D, BlendSpace2D, BlendWeights1D, Entry, FloatCompare, LayerBlendMode, LayerMode,
    LayeredAnimGraph, MAX_BLEND2D_ACTIVE, MotionMatching, RuleBuilder, RuleError, Transition,
    TransitionCondition, TransitionKind, TransitionRules,
};
pub use hand_pose::{Finger, HandPose};
pub use humanoid::{
    BoneJointLimit, HumanoidAnimator, HumanoidBone, HumanoidRig, HumanoidRigBuilder,
    JointAngleRange, JointLimits, Side,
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
pub use pose_builder::{ArmPose, LegPose, PoseBuilder};
pub use pose_motion::PoseMotion;
pub use rig::{Rig, RigBuilder, RigError};
pub use secondary::{
    SpringBoneChain, SpringBoneCollider, SpringBoneConfig, TwistHelper, apply_twist_bone,
    apply_twist_chain,
};

/// Re-export of the math library used across this crate's public API.
pub use relic_core::glam;
