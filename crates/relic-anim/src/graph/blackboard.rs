//! Data-driven animation blackboard parameters ([`AnimParam`], [`AnimBlackboard`]), transition
//! conditions ([`FloatCompare`], [`TransitionCondition`], [`AnimTransition`]), and step output
//! ([`AnimStepOutput`]).

use super::{Entry, Transition, TransitionKind};
use crate::clip::AnimEvent;
use crate::inertialize::DEFAULT_INERTIAL_HALF_LIFE;
use crate::pose::{LocalPose, RootMotionDelta};

const FLOAT_APPROX_EPS: f32 = 1e-4;

/// Typed blackboard parameter value driving data-driven animation transitions and blend weights.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AnimParam {
    /// Continuous floating-point parameter (such as `"speed"` or `"aim_pitch"`).
    Float(f32),
    /// Boolean state flag (such as `"grounded"` or `"crouching"`).
    Bool(bool),
    /// One-shot impulse trigger flag (such as `"jump"` or `"attack"`), consumed automatically when
    /// a transition conditioned on it fires.
    Trigger(bool),
}

impl AnimParam {
    /// Creates an [`AnimParam::Float`] value (non-finite inputs clamp to `0.0`).
    #[inline]
    pub const fn float(value: f32) -> Self {
        Self::Float(if value.is_finite() { value } else { 0.0 })
    }

    /// Creates an [`AnimParam::Bool`] value.
    #[inline]
    pub const fn bool(value: bool) -> Self {
        Self::Bool(value)
    }

    /// Creates an armed (`true`) [`AnimParam::Trigger`].
    #[inline]
    pub const fn trigger() -> Self {
        Self::Trigger(true)
    }

    /// Creates an [`AnimParam::Trigger`] with explicit `armed` state.
    #[inline]
    pub const fn trigger_state(armed: bool) -> Self {
        Self::Trigger(armed)
    }

    /// Returns the float payload if this is [`Self::Float`].
    #[inline]
    pub const fn as_float(self) -> Option<f32> {
        match self {
            Self::Float(v) => Some(v),
            Self::Bool(_) | Self::Trigger(_) => None,
        }
    }

    /// Returns the boolean payload if this is [`Self::Bool`].
    #[inline]
    pub const fn as_bool(self) -> Option<bool> {
        match self {
            Self::Bool(v) => Some(v),
            Self::Float(_) | Self::Trigger(_) => None,
        }
    }

    /// Returns `true` if this is an armed [`Self::Trigger`] (`true`).
    #[inline]
    pub const fn is_triggered(self) -> bool {
        matches!(self, Self::Trigger(true))
    }
}

impl From<f32> for AnimParam {
    #[inline]
    fn from(value: f32) -> Self {
        Self::float(value)
    }
}

impl From<bool> for AnimParam {
    #[inline]
    fn from(value: bool) -> Self {
        Self::Bool(value)
    }
}

/// Deterministic, zero-hash-seed typed parameter blackboard driving [`crate::AnimStateMachine`]
/// and [`crate::LayeredAnimGraph`].
///
/// Updating already-registered parameters performs `0` heap allocations.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AnimBlackboard {
    entries: Vec<(String, AnimParam)>,
}

impl AnimBlackboard {
    /// Creates an empty parameter blackboard.
    pub const fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    /// Builder inserting or updating `name` with `param`.
    #[must_use]
    pub fn with_param(mut self, name: impl Into<String>, param: impl Into<AnimParam>) -> Self {
        let key = name.into();
        self.insert_owned(key, param.into());
        self
    }

    /// Builder inserting or updating a [`AnimParam::Float`] parameter.
    #[must_use]
    pub fn with_float(self, name: impl Into<String>, value: f32) -> Self {
        self.with_param(name, AnimParam::float(value))
    }

    /// Builder inserting or updating a [`AnimParam::Bool`] parameter.
    #[must_use]
    pub fn with_bool(self, name: impl Into<String>, value: bool) -> Self {
        self.with_param(name, AnimParam::Bool(value))
    }

    /// Builder arming a [`AnimParam::Trigger`] parameter (`Trigger(true)`).
    #[must_use]
    pub fn with_trigger(self, name: impl Into<String>) -> Self {
        self.with_param(name, AnimParam::Trigger(true))
    }

    /// Sets `name` to `param`, reusing the existing slot without allocating if `name` is present.
    pub fn set(&mut self, name: &str, param: impl Into<AnimParam>) {
        let param = param.into();
        if let Some((_, slot)) = self.entries.iter_mut().find(|(k, _)| k == name) {
            *slot = param;
        } else {
            self.entries.push((name.to_owned(), param));
        }
    }

    /// Sets a [`AnimParam::Float`] parameter (`0` allocations once registered).
    pub fn set_float(&mut self, name: &str, value: f32) {
        self.set(name, AnimParam::float(value));
    }

    /// Sets a [`AnimParam::Bool`] parameter (`0` allocations once registered).
    pub fn set_bool(&mut self, name: &str, value: bool) {
        self.set(name, AnimParam::Bool(value));
    }

    /// Arms a one-shot [`AnimParam::Trigger`] parameter (`Trigger(true)`).
    pub fn set_trigger(&mut self, name: &str) {
        self.set(name, AnimParam::Trigger(true));
    }

    /// Alias for [`Self::set_trigger`].
    #[inline]
    pub fn fire_trigger(&mut self, name: &str) {
        self.set_trigger(name);
    }

    /// Disarms a [`AnimParam::Trigger`] parameter (`Trigger(false)`).
    pub fn reset_trigger(&mut self, name: &str) {
        if let Some((_, slot)) = self.entries.iter_mut().find(|(k, _)| k == name) {
            if matches!(*slot, AnimParam::Trigger(_)) {
                *slot = AnimParam::Trigger(false);
            }
        } else {
            self.entries
                .push((name.to_owned(), AnimParam::Trigger(false)));
        }
    }

    /// Consumes `name` if it is currently `Trigger(true)`, resetting it to `Trigger(false)` and
    /// returning `true`.
    pub fn consume_trigger(&mut self, name: &str) -> bool {
        if let Some((_, slot)) = self.entries.iter_mut().find(|(k, _)| k == name)
            && matches!(*slot, AnimParam::Trigger(true))
        {
            *slot = AnimParam::Trigger(false);
            return true;
        }
        false
    }

    /// Resets all armed [`AnimParam::Trigger`] parameters back to `Trigger(false)`.
    pub fn reset_all_triggers(&mut self) {
        for (_, slot) in &mut self.entries {
            if matches!(*slot, AnimParam::Trigger(true)) {
                *slot = AnimParam::Trigger(false);
            }
        }
    }

    /// Looks up `name` in the blackboard.
    #[inline]
    pub fn get(&self, name: &str) -> Option<AnimParam> {
        self.entries
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| *v)
    }

    /// Looks up a [`AnimParam::Float`] value by `name`.
    #[inline]
    pub fn get_float(&self, name: &str) -> Option<f32> {
        self.get(name).and_then(AnimParam::as_float)
    }

    /// Looks up a [`AnimParam::Bool`] value by `name`.
    #[inline]
    pub fn get_bool(&self, name: &str) -> Option<bool> {
        self.get(name).and_then(AnimParam::as_bool)
    }

    /// Returns `true` when `name` is currently an armed [`AnimParam::Trigger`] (`true`).
    #[inline]
    pub fn is_triggered(&self, name: &str) -> bool {
        self.get(name).is_some_and(AnimParam::is_triggered)
    }

    /// Number of parameters stored in the blackboard.
    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the blackboard has zero parameters.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Iterates over `(name, value)` pairs in deterministic registration order.
    pub fn iter(&self) -> impl Iterator<Item = (&str, AnimParam)> {
        self.entries.iter().map(|(k, v)| (k.as_str(), *v))
    }

    fn insert_owned(&mut self, name: String, param: AnimParam) {
        if let Some((_, slot)) = self.entries.iter_mut().find(|(k, _)| *k == name) {
            *slot = param;
        } else {
            self.entries.push((name, param));
        }
    }
}

/// Comparison operator for [`TransitionCondition::Float`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FloatCompare {
    /// Fires when `param > threshold`.
    Greater,
    /// Fires when `param >= threshold`.
    GreaterOrEqual,
    /// Fires when `param < threshold`.
    Less,
    /// Fires when `param <= threshold`.
    LessOrEqual,
    /// Fires when `(param - threshold).abs() <= 1e-4`.
    ApproxEqual,
}

impl FloatCompare {
    /// Tests `value` against `threshold` under this comparison operator.
    #[inline]
    pub fn matches(self, value: f32, threshold: f32) -> bool {
        if !value.is_finite() || !threshold.is_finite() {
            return false;
        }
        match self {
            Self::Greater => value > threshold,
            Self::GreaterOrEqual => value >= threshold,
            Self::Less => value < threshold,
            Self::LessOrEqual => value <= threshold,
            Self::ApproxEqual => (value - threshold).abs() <= FLOAT_APPROX_EPS,
        }
    }
}

/// Pure data-driven predicate guarding an [`AnimTransition`] against an [`AnimBlackboard`].
#[derive(Clone, Debug, PartialEq)]
pub enum TransitionCondition {
    /// Requires float parameter `param` to satisfy `op` relative to `threshold`.
    Float {
        /// Blackboard parameter name.
        param: String,
        /// Relational comparison operator.
        op: FloatCompare,
        /// Comparison threshold.
        threshold: f32,
    },
    /// Requires boolean parameter `param` to equal `expected`.
    Bool {
        /// Blackboard parameter name.
        param: String,
        /// Expected boolean value.
        expected: bool,
    },
    /// Requires trigger parameter `param` to be armed (`Trigger(true)`).
    ///
    /// Consumed (`Trigger(false)`) automatically when the owning transition fires.
    Trigger {
        /// Blackboard trigger parameter name.
        param: String,
    },
}

impl TransitionCondition {
    /// Condition requiring `param > threshold`.
    pub fn float_gt(param: impl Into<String>, threshold: f32) -> Self {
        Self::Float {
            param: param.into(),
            op: FloatCompare::Greater,
            threshold,
        }
    }

    /// Condition requiring `param >= threshold`.
    pub fn float_ge(param: impl Into<String>, threshold: f32) -> Self {
        Self::Float {
            param: param.into(),
            op: FloatCompare::GreaterOrEqual,
            threshold,
        }
    }

    /// Condition requiring `param < threshold`.
    pub fn float_lt(param: impl Into<String>, threshold: f32) -> Self {
        Self::Float {
            param: param.into(),
            op: FloatCompare::Less,
            threshold,
        }
    }

    /// Condition requiring `param <= threshold`.
    pub fn float_le(param: impl Into<String>, threshold: f32) -> Self {
        Self::Float {
            param: param.into(),
            op: FloatCompare::LessOrEqual,
            threshold,
        }
    }

    /// Condition requiring `(param - threshold).abs() <= 1e-4`.
    pub fn float_approx(param: impl Into<String>, threshold: f32) -> Self {
        Self::Float {
            param: param.into(),
            op: FloatCompare::ApproxEqual,
            threshold,
        }
    }

    /// Condition requiring boolean `param == expected`.
    pub fn bool_is(param: impl Into<String>, expected: bool) -> Self {
        Self::Bool {
            param: param.into(),
            expected,
        }
    }

    /// Condition requiring boolean `param == true`.
    pub fn bool_true(param: impl Into<String>) -> Self {
        Self::bool_is(param, true)
    }

    /// Condition requiring boolean `param == false`.
    pub fn bool_false(param: impl Into<String>) -> Self {
        Self::bool_is(param, false)
    }

    /// Condition requiring trigger `param` to be armed (`Trigger(true)`).
    pub fn trigger(param: impl Into<String>) -> Self {
        Self::Trigger {
            param: param.into(),
        }
    }

    /// Evaluates this predicate against `params` without mutating triggers.
    pub fn evaluate(&self, params: &AnimBlackboard) -> bool {
        match self {
            Self::Float {
                param,
                op,
                threshold,
            } => params
                .get_float(param)
                .is_some_and(|v| op.matches(v, *threshold)),
            Self::Bool { param, expected } => params.get_bool(param) == Some(*expected),
            Self::Trigger { param } => params.is_triggered(param),
        }
    }
}

/// Data-driven state transition rule on [`crate::AnimStateMachine`], supporting priority ordering,
/// crossfade duration, optional spring inertialization handoff, and normalized exit time.
#[derive(Clone, Debug, PartialEq)]
pub struct AnimTransition<S = usize> {
    pub(super) from: Option<S>,
    pub(super) to: S,
    pub(super) conditions: Vec<TransitionCondition>,
    pub(super) priority: i32,
    pub(super) how: Transition,
    pub(super) handoff_half_life: Option<f32>,
    pub(super) exit_time: Option<f32>,
    pub(super) min_duration: f32,
    pub(super) interruptible: bool,
}

impl<S: Copy + Eq> AnimTransition<S> {
    /// Creates a transition from `from` to `to` defaulting to a `0.2 s` crossfade at [`Entry::Start`].
    pub fn new(from: S, to: S) -> Self {
        Self {
            from: Some(from),
            to,
            conditions: Vec::new(),
            priority: 0,
            how: TransitionKind::Crossfade { duration: 0.2 }.entering(Entry::Start),
            handoff_half_life: None,
            exit_time: None,
            min_duration: 0.0,
            interruptible: true,
        }
    }

    /// Creates an any-state transition to `to` (fires from any state `s != to`).
    pub fn from_any(to: S) -> Self {
        Self {
            from: None,
            to,
            conditions: Vec::new(),
            priority: 0,
            how: TransitionKind::Crossfade { duration: 0.2 }.entering(Entry::Start),
            handoff_half_life: None,
            exit_time: None,
            min_duration: 0.0,
            interruptible: true,
        }
    }

    /// Appends a required [`TransitionCondition`] (all conditions must hold simultaneously).
    #[must_use]
    pub fn with_condition(mut self, condition: TransitionCondition) -> Self {
        self.conditions.push(condition);
        self
    }

    /// Appends multiple required [`TransitionCondition`]s.
    #[must_use]
    pub fn with_conditions(
        mut self,
        conditions: impl IntoIterator<Item = TransitionCondition>,
    ) -> Self {
        self.conditions.extend(conditions);
        self
    }

    /// Sets evaluation priority (higher values take precedence; ties break in registration order).
    #[must_use]
    pub const fn with_priority(mut self, priority: i32) -> Self {
        self.priority = priority;
        self
    }

    /// Configures a dual-state crossfade blend over `duration` seconds (`0.0` = hard cut).
    #[must_use]
    pub fn with_crossfade(mut self, duration: f32) -> Self {
        let d = if duration.is_finite() {
            duration.max(0.0)
        } else {
            0.0
        };
        self.how.kind = if d <= 1e-5 {
            TransitionKind::Immediate
        } else {
            TransitionKind::Crossfade { duration: d }
        };
        self
    }

    /// Configures single-clip critically-damped spring inertialization with `half_life` seconds.
    #[must_use]
    pub fn with_inertialization(mut self, half_life: f32) -> Self {
        let hl = sanitize_half_life(half_life);
        self.how.kind = TransitionKind::Inertialized { half_life: hl };
        self.handoff_half_life = Some(hl);
        self
    }

    /// Configures an explicit spring inertialization `half_life` used when this transition
    /// interrupts an already-running crossfade mid-blend.
    #[must_use]
    pub fn with_inertialization_handoff(mut self, half_life: f32) -> Self {
        self.handoff_half_life = Some(sanitize_half_life(half_life));
        self
    }

    /// Sets an arbitrary [`TransitionKind`] blend mode (`Inertialized`, `Crossfade`, `DeadBlend`,
    /// `Adaptive`, or `Immediate`).
    #[must_use]
    pub const fn with_blend(mut self, kind: TransitionKind) -> Self {
        self.how.kind = kind;
        self
    }

    /// Sets where playback enters the destination state ([`Entry::Start`], [`Entry::SamePhase`],
    /// [`Entry::BestMatch`], or [`Entry::Phase`]).
    #[must_use]
    pub const fn with_entry(mut self, entry: Entry) -> Self {
        self.how.entry = entry;
        self
    }

    /// Requires at least `normalized_time` (`>= 0.0`, where `1.0` = one full clip duration) of the
    /// source state to have elapsed before this transition can fire.
    #[must_use]
    pub fn with_exit_time(mut self, normalized_time: f32) -> Self {
        if normalized_time.is_finite() {
            self.exit_time = Some(normalized_time.max(0.0));
        }
        self
    }

    /// Requires at least `seconds` to have elapsed in the source state before firing.
    #[must_use]
    pub fn with_min_duration(mut self, seconds: f32) -> Self {
        if seconds.is_finite() {
            self.min_duration = seconds.max(0.0);
        }
        self
    }

    /// Controls whether lower- or equal-priority transitions may interrupt this transition while
    /// its blend is still active (`true` by default; when `false`, only strictly higher-priority
    /// transitions can interrupt).
    #[must_use]
    pub const fn with_interruptible(mut self, interruptible: bool) -> Self {
        self.interruptible = interruptible;
        self
    }

    /// Source state (`None` for [`Self::from_any`]).
    #[inline]
    pub const fn from_state(&self) -> Option<S> {
        self.from
    }

    /// Destination state.
    #[inline]
    pub const fn to_state(&self) -> S {
        self.to
    }

    /// Attached blackboard conditions.
    #[inline]
    pub fn conditions(&self) -> &[TransitionCondition] {
        &self.conditions
    }

    /// Priority value (higher fires first).
    #[inline]
    pub const fn priority(&self) -> i32 {
        self.priority
    }

    /// Normalized exit-time requirement, if configured.
    #[inline]
    pub const fn exit_time(&self) -> Option<f32> {
        self.exit_time
    }

    /// Configured blend [`Transition`].
    #[inline]
    pub const fn transition(&self) -> Transition {
        self.how
    }

    /// Configured spring inertialization handoff half-life in seconds, if set.
    #[inline]
    pub const fn inertialization_handoff(&self) -> Option<f32> {
        self.handoff_half_life
    }

    /// Whether equal/lower-priority transitions can interrupt this transition mid-blend.
    #[inline]
    pub const fn is_interruptible(&self) -> bool {
        self.interruptible
    }
}

/// Pure deterministic output of stepping a data-driven [`crate::AnimStateMachine`] or
/// [`crate::LayeredAnimGraph`] by `dt` seconds.
#[derive(Clone, Debug, PartialEq)]
pub struct AnimStepOutput<S = usize> {
    /// Final evaluated skeletal local pose (with root XZ/yaw zeroed to bind when root-motion
    /// extraction is enabled).
    pub pose: LocalPose,
    /// Incremental character-space root translation & yaw/rotation delta extracted over `dt`.
    pub root_motion: RootMotionDelta,
    /// All timeline [`AnimEvent`]s crossed during `[prev_time, curr_time]` in chronological order.
    pub events: Vec<AnimEvent>,
    /// Active state after transition evaluation for this step.
    pub state: S,
    /// `Some(new_state)` if a transition fired on this step.
    pub transitioned_to: Option<S>,
}

#[inline]
fn sanitize_half_life(half_life: f32) -> f32 {
    if half_life.is_finite() {
        half_life.max(1e-4)
    } else {
        DEFAULT_INERTIAL_HALF_LIFE
    }
}
