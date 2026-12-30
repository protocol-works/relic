//! Animation graphs: states that play clips or blend spaces, and smooth transitions between them.
//!
//! [`AnimStateMachine`] plays one state at a time, each with its [`AnimStateSource`], and blends
//! from what is on screen into the next one. An [`AnimGraph`] adds [`TransitionRules`] that say
//! when that happens, and an [`AnimLayer`] plays one graph on top of another.
//!
//! ```
//! use std::sync::Arc;
//! use relic_anim::{
//!     AnimGraph, AnimParams, AnimStateMachine, AnimStateSource, Entry, GaitGenerator, GaitParams,
//!     HumanoidBone, HumanoidRig, IdleParams, JumpParams, LocalPose, MotionDatabase,
//!     MotionMatching, Side, TransitionRules,
//! };
//! use relic_core::LoopMode;
//!
//! #[derive(Clone, Copy, Debug, PartialEq, Eq)]
//! enum Act { Move, Jump }
//! #[derive(Clone, Copy, Debug, PartialEq, Eq)]
//! enum Press { Jump }
//! struct Input { speed: f32, grounded: bool }
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let humanoid = HumanoidRig::standard();
//! let clips = [
//!     GaitGenerator::idle(&humanoid, &IdleParams::default()),
//!     GaitGenerator::walk(&humanoid, &GaitParams::default().with_speed(1.4)),
//!     GaitGenerator::jump(&humanoid, &JumpParams::default()),
//! ];
//!
//! // A state that picks the best frame of standing and walking by itself.
//! let bone = |bone| humanoid.bone(bone).ok_or("the rig lacks a bone");
//! let mut frames = MotionDatabase::builder(
//!     bone(HumanoidBone::Hips)?,
//!     bone(HumanoidBone::foot(Side::Left))?,
//!     bone(HumanoidBone::foot(Side::Right))?,
//! );
//! for clip in 0..2 {
//!     frames.add_clip(clip, &clips[clip], LoopMode::Loop, humanoid.rig());
//! }
//! let moving = MotionMatching::new(Arc::new(frames.build()), humanoid.rig());
//!
//! let machine = AnimStateMachine::new(
//!     humanoid.rig(),
//!     Act::Move,
//!     AnimStateSource::Motion(Box::new(moving)),
//! )
//! .with_state(Act::Jump, AnimStateSource::one_shot_clip(2))
//! .with_prepared_entries(&humanoid, &clips);
//!
//! let rules = TransitionRules::new()
//!     .rule(Act::Move, Act::Jump).on(Press::Jump).when(|i: &Input| i.grounded).enter(Entry::Start)
//!     .rule(Act::Jump, Act::Move).after_phase(0.85);
//! let mut graph = AnimGraph::new(machine, rules)?
//!     .with_drive(|input: &Input| AnimParams::from_scalar(input.speed));
//!
//! let mut pose = LocalPose::from_rig(humanoid.rig());
//! graph.trigger(Press::Jump);
//! let input = Input { speed: 1.4, grounded: true };
//! let changed = graph.step(1.0 / 60.0, &input, humanoid.rig(), &clips, &mut pose);
//! assert_eq!(changed, Some(Act::Jump));
//! # Ok(())
//! # }
//! ```

mod blackboard;
mod blend_space;
mod driven;
mod entry;
mod layer;
mod layer_stack;
mod machine;
mod machine_blackboard;
mod mix;
mod motion;
mod root;
mod rules;
mod source;
mod transition;

use glam::Vec2;

pub use blackboard::{
    AnimBlackboard, AnimParam, AnimStepOutput, AnimTransition, FloatCompare, TransitionCondition,
};
pub use blend_space::{
    BlendMode2D, BlendSample1D, BlendSample2D, BlendSpace1D, BlendSpace2D, BlendWeights1D,
    MAX_BLEND2D_ACTIVE,
};
pub use driven::AnimGraph;
pub use entry::Entry;
pub use layer::{AnimLayer, LayerBlendMode, LayerMode};
pub use layer_stack::{AnimPoseLayer, LayeredAnimGraph};
pub use machine::AnimStateMachine;
pub use motion::MotionMatching;
pub use rules::{RuleBuilder, RuleError, TransitionRules};
pub use source::AnimStateSource;
pub use transition::{Transition, TransitionKind};

/// Runtime control parameters fed into [`AnimStateMachine::step`] to drive 1D and 2D blend spaces.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AnimParams {
    /// Scalar parameter driving [`BlendSpace1D`] states (such as planar movement speed).
    pub scalar: f32,
    /// 2D parameter driving [`BlendSpace2D`] states (such as `(strafe_x, forward_z)` velocity).
    pub vec2: Vec2,
    /// How far the character wants to turn from where it is heading, in radians. Drives
    /// [`MotionMatching`] states.
    pub facing: f32,
}

impl AnimParams {
    /// Convenience constructor with `scalar` and `Vec2::ZERO`.
    #[inline]
    pub const fn from_scalar(scalar: f32) -> Self {
        Self {
            scalar,
            vec2: Vec2::ZERO,
            facing: 0.0,
        }
    }

    /// Convenience constructor with `vec2` and `scalar = vec2.length()`.
    #[inline]
    pub fn from_vec2(vec2: Vec2) -> Self {
        Self {
            scalar: vec2.length(),
            vec2,
            facing: 0.0,
        }
    }

    /// Sets how far the character wants to turn, in radians.
    #[must_use]
    pub const fn with_facing(mut self, facing: f32) -> Self {
        self.facing = facing;
        self
    }

    /// Velocity that the character wants, to the side and forward. With [`Self::scalar`] alone,
    /// that is straight ahead.
    pub fn velocity(&self) -> Vec2 {
        if self.vec2 == Vec2::ZERO {
            Vec2::new(0.0, self.scalar)
        } else {
            self.vec2
        }
    }
}
