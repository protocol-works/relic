//! Blackboard parameter binding and data-driven transition evaluation for [`AnimStateMachine`].

use glam::Vec2;

use super::{
    AnimBlackboard, AnimParams, AnimStateMachine, AnimStepOutput, AnimTransition,
    TransitionCondition,
};
use crate::clip::{AnimEvent, PoseClip};
use crate::pose::LocalPose;
use crate::rig::Rig;

const EXIT_TIME_EPS: f32 = 1e-6;

#[derive(Clone, Debug)]
pub(super) struct BlackboardBindings {
    pub(super) scalar: String,
    pub(super) vec_x: String,
    pub(super) vec_z: String,
    pub(super) facing: String,
}

impl Default for BlackboardBindings {
    fn default() -> Self {
        Self {
            scalar: "speed".to_owned(),
            vec_x: "strafe_x".to_owned(),
            vec_z: "forward_z".to_owned(),
            facing: "facing".to_owned(),
        }
    }
}

impl<S: Copy + Eq> AnimStateMachine<S> {
    /// Registers a data-driven [`AnimTransition`], maintaining descending priority order while
    /// preserving registration order among equal priorities.
    pub fn add_transition(&mut self, transition: AnimTransition<S>) {
        let idx = self
            .data_transitions
            .partition_point(|t| t.priority >= transition.priority);
        self.data_transitions.insert(idx, transition);
    }

    /// Builder helper registering a data-driven [`AnimTransition`].
    #[must_use]
    pub fn with_transition(mut self, transition: AnimTransition<S>) -> Self {
        self.add_transition(transition);
        self
    }

    /// Priority-sorted slice of data-driven transitions attached to this state machine.
    #[inline]
    pub fn transitions(&self) -> &[AnimTransition<S>] {
        &self.data_transitions
    }

    /// Binds the blackboard [`super::AnimParam::Float`] parameter name driving 1D blend spaces
    /// (defaults to `"speed"`).
    #[must_use]
    pub fn with_scalar_param(mut self, param: impl Into<String>) -> Self {
        self.param_bindings.scalar = param.into();
        self
    }

    /// Binds the blackboard [`super::AnimParam::Float`] parameter names `(x_param, z_param)`
    /// driving 2D blend spaces (defaults to `("strafe_x", "forward_z")`).
    #[must_use]
    pub fn with_vec2_params(
        mut self,
        x_param: impl Into<String>,
        z_param: impl Into<String>,
    ) -> Self {
        self.param_bindings.vec_x = x_param.into();
        self.param_bindings.vec_z = z_param.into();
        self
    }

    /// Binds the blackboard [`super::AnimParam::Float`] parameter name driving motion-matching
    /// turn angle in radians (defaults to `"facing"`).
    #[must_use]
    pub fn with_facing_param(mut self, param: impl Into<String>) -> Self {
        self.param_bindings.facing = param.into();
        self
    }

    /// Normalized playback progress (`elapsed / duration`) of the active state (`>= 0.0`, where
    /// `1.0` corresponds to one full clip or blend-space cycle duration).
    pub fn normalized_state_time(&self, params: AnimParams, clips: &[PoseClip]) -> f32 {
        let len = self.length_of(self.current_state(), params, clips);
        if len <= 1e-6 {
            1.0
        } else {
            self.state_elapsed / len
        }
    }

    /// Maps blackboard [`super::AnimParam::Float`] entries into [`AnimParams`] using the configured
    /// parameter bindings.
    pub fn resolve_anim_params(&self, params: &AnimBlackboard) -> AnimParams {
        let vx = params.get_float(&self.param_bindings.vec_x);
        let vz = params.get_float(&self.param_bindings.vec_z);
        let vec2 = match (vx, vz) {
            (Some(x), Some(z)) => Vec2::new(x, z),
            (Some(x), None) => Vec2::new(x, 0.0),
            (None, Some(z)) => Vec2::new(0.0, z),
            (None, None) => Vec2::ZERO,
        };
        let scalar = params
            .get_float(&self.param_bindings.scalar)
            .unwrap_or_else(|| vec2.length());
        let facing = params.get_float(&self.param_bindings.facing).unwrap_or(0.0);
        AnimParams {
            scalar,
            vec2,
            facing,
        }
    }

    /// Evaluates priority-ordered [`AnimTransition`] rules against `params`, consuming any fired
    /// triggers and queueing the winning state transition.
    pub(super) fn evaluate_blackboard_transitions(
        &mut self,
        params: &mut AnimBlackboard,
        clips: &[PoseClip],
    ) -> Option<S> {
        if !self.is_transitioning() {
            self.locked_priority = None;
        }
        if self.data_transitions.is_empty() {
            return None;
        }

        let current = self.current_state();
        let anim_params = self.resolve_anim_params(params);
        let norm_time = self.normalized_state_time(anim_params, clips);
        let elapsed = self.state_elapsed;

        let matched_idx = self.data_transitions.iter().position(|tr| {
            tr.to != current
                && tr.from.is_none_or(|src| src == current)
                && self.locked_priority.is_none_or(|lock| tr.priority > lock)
                && elapsed + EXIT_TIME_EPS >= tr.min_duration
                && tr
                    .exit_time
                    .is_none_or(|exit| norm_time + EXIT_TIME_EPS >= exit)
                && tr.conditions.iter().all(|c| c.evaluate(params))
        })?;

        let to = self.data_transitions[matched_idx].to;
        let how = self.data_transitions[matched_idx].how;
        let handoff = self.data_transitions[matched_idx].handoff_half_life;
        let interruptible = self.data_transitions[matched_idx].interruptible;
        let priority = self.data_transitions[matched_idx].priority;

        if !self.request_transition(to, how, handoff) {
            return None;
        }

        for cond in &self.data_transitions[matched_idx].conditions {
            if let TransitionCondition::Trigger { param } = cond {
                params.consume_trigger(param);
            }
        }
        self.locked_priority = (!interruptible).then_some(priority);
        Some(to)
    }

    /// Evaluates data-driven [`AnimTransition`] rules against `params`, advances playback by `dt`
    /// seconds, extracts [`crate::RootMotionDelta`], and collects fired [`AnimEvent`]s into an
    /// [`AnimStepOutput`].
    pub fn step_blackboard(
        &mut self,
        dt: f32,
        params: &mut AnimBlackboard,
        rig: &Rig,
        clips: &[PoseClip],
    ) -> AnimStepOutput<S> {
        let mut pose = LocalPose::from_rig(rig);
        let mut events = Vec::new();
        let transitioned_to =
            self.step_blackboard_into(dt, params, rig, clips, &mut pose, &mut events);
        AnimStepOutput {
            pose,
            root_motion: self.root_motion(),
            events,
            state: self.current_state(),
            transitioned_to,
        }
    }

    /// Zero-steady-state-allocation variant of [`Self::step_blackboard`], writing the evaluated
    /// pose into `out_pose` and appending fired events to `out_events`.
    pub fn step_blackboard_into(
        &mut self,
        dt: f32,
        params: &mut AnimBlackboard,
        rig: &Rig,
        clips: &[PoseClip],
        out_pose: &mut LocalPose,
        out_events: &mut Vec<AnimEvent>,
    ) -> Option<S> {
        let pre_state = self.current_state();
        let rule_fired = self.evaluate_blackboard_transitions(params, clips);
        let anim_params = self.resolve_anim_params(params);
        self.step(dt, anim_params, rig, clips, out_pose);
        self.collect_events_owned(clips, out_events);
        let post_state = self.current_state();
        rule_fired.or_else(|| (post_state != pre_state).then_some(post_state))
    }
}
