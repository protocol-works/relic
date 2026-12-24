//! A state machine that changes its state by rules ([`AnimGraph`]).

use std::fmt;
use std::sync::Arc;

use super::{AnimParams, AnimStateMachine, RuleError, TransitionRules};
use crate::clip::PoseClip;
use crate::pose::LocalPose;
use crate::rig::Rig;

type Drive<P> = Arc<dyn Fn(&P) -> AnimParams + Send + Sync>;

/// A state machine together with the rules that drive it.
///
/// `P` is a type of yours with all inputs, such as speed or whether the character is on the
/// ground. Give it to [`Self::step`] in every frame, and report what happens in a moment, such as
/// the press of a button, with [`Self::trigger`].
#[derive(Clone)]
pub struct AnimGraph<S, P, T = ()> {
    pub(super) machine: AnimStateMachine<S>,
    rules: TransitionRules<S, P, T>,
    drive: Drive<P>,
}

impl<S: fmt::Debug, P: fmt::Debug, T: fmt::Debug> fmt::Debug for AnimGraph<S, P, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AnimGraph")
            .field("machine", &self.machine)
            .field("rules", &self.rules)
            .finish_non_exhaustive()
    }
}

impl<S: Copy + Eq, P, T: Copy + Eq> AnimGraph<S, P, T> {
    /// Combines a state machine with rules.
    ///
    /// # Errors
    ///
    /// Returns a [`RuleError`] if a rule names a state that `machine` does not have, or would
    /// always fire.
    pub fn new(
        machine: AnimStateMachine<S>,
        rules: impl Into<TransitionRules<S, P, T>>,
    ) -> Result<Self, RuleError<S>> {
        let rules = rules.into();
        rules.check(&machine)?;
        Ok(Self {
            machine,
            rules,
            drive: Arc::new(|_| AnimParams::default()),
        })
    }

    /// Sets how the inputs of the blend spaces follow from `P`.
    #[must_use]
    pub fn with_drive(mut self, drive: impl Fn(&P) -> AnimParams + Send + Sync + 'static) -> Self {
        self.drive = Arc::new(drive);
        self
    }

    /// Reports that something has happened. One rule may use it up.
    pub fn trigger(&mut self, trigger: T) {
        self.rules.trigger(trigger);
    }

    /// Applies the rules, advances by `dt` seconds and writes the pose into `out`. Returns the new
    /// state if a rule has fired.
    pub fn step(
        &mut self,
        dt: f32,
        input: &P,
        rig: &Rig,
        clips: &[PoseClip],
        out: &mut LocalPose,
    ) -> Option<S> {
        let changed = self.update(dt, input, clips);
        self.advance(dt, input, rig, clips, out);
        changed
    }

    /// The first half of [`Self::step`]: applies the rules.
    pub(super) fn update(&mut self, dt: f32, input: &P, clips: &[PoseClip]) -> Option<S> {
        self.rules.update(dt, input, &mut self.machine, clips)
    }

    /// The second half of [`Self::step`]: plays.
    pub(super) fn advance(
        &mut self,
        dt: f32,
        input: &P,
        rig: &Rig,
        clips: &[PoseClip],
        out: &mut LocalPose,
    ) {
        self.machine.step(dt, (self.drive)(input), rig, clips, out);
    }

    /// The state that is playing or coming in.
    pub fn current_state(&self) -> S {
        self.machine.current_state()
    }

    /// The state machine.
    pub const fn machine(&self) -> &AnimStateMachine<S> {
        &self.machine
    }

    /// The state machine, for transitions that no rule covers.
    pub const fn machine_mut(&mut self) -> &mut AnimStateMachine<S> {
        &mut self.machine
    }
}
