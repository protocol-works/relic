//! Rules that decide when a state machine changes its state ([`TransitionRules`]).

use std::fmt;
use std::sync::Arc;

use super::{AnimStateMachine, Entry, Transition, TransitionKind};
use crate::clip::PoseClip;

/// Seconds for which a trigger waits for a rule by default.
const TRIGGER_PATIENCE: f32 = 0.2;

type Condition<P> = Arc<dyn Fn(&P) -> bool + Send + Sync>;

#[derive(Clone, Debug, PartialEq)]
enum Sources<S> {
    Any,
    OneOf(Vec<S>),
}

#[derive(Clone)]
struct Rule<S, P, T> {
    from: Sources<S>,
    to: S,
    conditions: Vec<Condition<P>>,
    trigger: Option<T>,
    /// Share of the state's length in which it may be left.
    window: Option<(f32, f32)>,
    after_seconds: f32,
    priority: i32,
    locked: bool,
    how: Transition,
}

impl<S: Copy + Eq, P, T: Copy + Eq> Rule<S, P, T> {
    fn new(from: Sources<S>, to: S) -> Self {
        Self {
            from,
            to,
            conditions: Vec::new(),
            trigger: None,
            window: None,
            after_seconds: 0.0,
            priority: 0,
            locked: false,
            how: TransitionKind::ADAPTIVE.entering(Entry::BestMatch),
        }
    }

    fn leaves(&self, state: S) -> bool {
        state != self.to
            && match &self.from {
                Sources::Any => true,
                Sources::OneOf(states) => states.contains(&state),
            }
    }

    /// Whether it would fire at any time.
    fn is_unconditional(&self) -> bool {
        self.conditions.is_empty()
            && self.trigger.is_none()
            && self.window.is_none()
            && self.after_seconds <= 0.0
    }
}

impl<S: fmt::Debug, P, T: fmt::Debug> fmt::Debug for Rule<S, P, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Rule")
            .field("from", &self.from)
            .field("to", &self.to)
            .field("conditions", &self.conditions.len())
            .field("trigger", &self.trigger)
            .field("window", &self.window)
            .field("after_seconds", &self.after_seconds)
            .field("priority", &self.priority)
            .field("locked", &self.locked)
            .field("how", &self.how)
            .finish()
    }
}

/// Why rules do not fit a state machine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RuleError<S> {
    /// A rule names a state that the machine does not have.
    UnknownState(S),
    /// A rule that leads to this state has no condition, trigger or time, so it would always fire.
    Unconditional(S),
}

impl<S: fmt::Debug> fmt::Display for RuleError<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownState(state) => write!(f, "a rule names the unknown state {state:?}"),
            Self::Unconditional(state) => {
                write!(
                    f,
                    "a rule to {state:?} has no condition and would always fire"
                )
            }
        }
    }
}

impl<S: fmt::Debug> std::error::Error for RuleError<S> {}

/// Decides from the inputs `P` and the triggers `T` when to change between the states `S`.
///
/// In each step the rule with the highest priority that applies fires; among equals it is the one
/// added first. Transitions blend from whatever is on screen, so a rule may fire while another
/// transition is still running, unless that one is [locked](RuleBuilder::locked).
///
/// ```
/// use relic_anim::{Entry, TransitionRules};
///
/// #[derive(Clone, Copy, Debug, PartialEq, Eq)]
/// enum Act { Walk, Run, Jump }
/// #[derive(Clone, Copy, Debug, PartialEq, Eq)]
/// enum Press { Jump }
/// struct Input { speed: f32 }
///
/// let rules: TransitionRules<Act, Input, Press> = TransitionRules::new()
///     .rule(Act::Walk, Act::Run).when(|p: &Input| p.speed > 2.5)
///     .rule(Act::Run, Act::Walk).when(|p| p.speed < 2.2).after_seconds(0.3)
///     .rule_from_any(Act::Jump).on(Press::Jump).priority(10).enter(Entry::Start).locked()
///     .rule(Act::Jump, Act::Walk).after_phase(0.8)
///     .into();
/// ```
#[derive(Clone, Debug)]
pub struct TransitionRules<S, P, T = ()> {
    /// Sorted by falling priority.
    rules: Vec<Rule<S, P, T>>,
    patience: f32,
    /// Triggers that no rule has used yet, with the seconds that they still wait.
    pending: Vec<(T, f32)>,
    seconds_in_state: f32,
    last_phase: f32,
    /// Priority of the locked rule whose transition is running.
    lock: Option<i32>,
}

impl<S, P, T> Default for TransitionRules<S, P, T> {
    fn default() -> Self {
        Self {
            rules: Vec::new(),
            patience: TRIGGER_PATIENCE,
            pending: Vec::new(),
            seconds_in_state: 0.0,
            last_phase: 0.0,
            lock: None,
        }
    }
}

impl<S: Copy + Eq, P, T: Copy + Eq> TransitionRules<S, P, T> {
    /// Creates an empty set of rules.
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a rule that leads from one state to another.
    pub fn rule(self, from: S, to: S) -> RuleBuilder<S, P, T> {
        self.rule_from([from], to)
    }

    /// Adds a rule that leads from any of some states to another.
    pub fn rule_from(self, from: impl IntoIterator<Item = S>, to: S) -> RuleBuilder<S, P, T> {
        let from = Sources::OneOf(from.into_iter().collect());
        RuleBuilder {
            rules: self,
            rule: Rule::new(from, to),
        }
    }

    /// Adds a rule that leads from every other state to one.
    pub fn rule_from_any(self, to: S) -> RuleBuilder<S, P, T> {
        RuleBuilder {
            rules: self,
            rule: Rule::new(Sources::Any, to),
        }
    }

    /// Sets for how many seconds a trigger waits for a rule that can use it, so that a button
    /// pressed a little too early still counts.
    #[must_use]
    pub fn with_trigger_patience(mut self, seconds: f32) -> Self {
        self.patience = seconds.max(0.0);
        self
    }

    /// Checks that all states exist in `machine` and no rule fires unconditionally.
    ///
    /// # Errors
    ///
    /// Returns the first [`RuleError`] found.
    pub fn check(&self, machine: &AnimStateMachine<S>) -> Result<(), RuleError<S>> {
        for rule in &self.rules {
            let from = match &rule.from {
                Sources::Any => &[],
                Sources::OneOf(states) => states.as_slice(),
            };
            if let Some(state) = from
                .iter()
                .chain([&rule.to])
                .find(|s| !machine.has_state(**s))
            {
                return Err(RuleError::UnknownState(*state));
            }
            if rule.is_unconditional() {
                return Err(RuleError::Unconditional(rule.to));
            }
        }
        Ok(())
    }

    /// Reports that something has happened. One rule may use it up.
    pub fn trigger(&mut self, trigger: T) {
        match self.pending.iter_mut().find(|(t, _)| *t == trigger) {
            Some((_, left)) => *left = self.patience,
            None => self.pending.push((trigger, self.patience)),
        }
    }

    /// Applies the rules to `machine`. Call it once per frame, before stepping the machine by the
    /// same `dt`. Returns the new state if a rule has fired.
    pub fn update(
        &mut self,
        dt: f32,
        input: &P,
        machine: &mut AnimStateMachine<S>,
        clips: &[PoseClip],
    ) -> Option<S> {
        let state = machine.current_state();
        let phase = machine.current_phase(clips);
        if !machine.is_transitioning() {
            self.lock = None;
        }
        let fired = self
            .rules
            .iter()
            .find(|rule| {
                rule.leaves(state)
                    && self.lock.is_none_or(|lock| rule.priority > lock)
                    && self.seconds_in_state >= rule.after_seconds
                    && rule
                        .window
                        .is_none_or(|window| passes(self.last_phase, phase, window))
                    && rule
                        .trigger
                        .is_none_or(|t| self.pending.iter().any(|(p, _)| *p == t))
                    && rule.conditions.iter().all(|holds| holds(input))
            })
            .map(|rule| (rule.to, rule.how, rule.trigger, rule.locked, rule.priority));
        self.last_phase = phase;
        self.seconds_in_state += dt;
        let fired = fired.and_then(|(to, how, trigger, locked, priority)| {
            machine.transition_to(to, how).then(|| {
                self.pending.retain(|(t, _)| Some(*t) != trigger);
                self.lock = locked.then_some(priority);
                self.seconds_in_state = 0.0;
                // Nothing of the new state has been played yet, so no window may have passed.
                self.last_phase = f32::NAN;
                to
            })
        });
        self.pending.retain_mut(|(_, left)| {
            *left -= dt;
            *left > 0.0
        });
        fired
    }
}

/// Whether playback has been inside `window` on its way from phase `last` to phase `now`.
fn passes(last: f32, now: f32, (start, end): (f32, f32)) -> bool {
    let overlaps = |from: f32, to: f32| from <= end && to >= start;
    if last.is_nan() {
        overlaps(now, now)
    } else if now >= last {
        overlaps(last, now)
    } else {
        overlaps(last, 1.0) || overlaps(0.0, now)
    }
}

/// Describes one rule of [`TransitionRules`], and adds it when the next one begins or the whole is
/// turned into [`TransitionRules`].
#[derive(Clone, Debug)]
#[must_use = "a rule counts once it is turned into `TransitionRules`"]
pub struct RuleBuilder<S, P, T = ()> {
    rules: TransitionRules<S, P, T>,
    rule: Rule<S, P, T>,
}

impl<S: Copy + Eq, P, T: Copy + Eq> RuleBuilder<S, P, T> {
    /// Fires only while `condition` holds. Several conditions have to hold together.
    pub fn when(mut self, condition: impl Fn(&P) -> bool + Send + Sync + 'static) -> Self {
        self.rule.conditions.push(Arc::new(condition));
        self
    }

    /// Fires only after `trigger`, and uses it up.
    pub fn on(mut self, trigger: T) -> Self {
        self.rule.trigger = Some(trigger);
        self
    }

    /// Fires only once this share of the state's length has been played, `0.0..=1.0`. In a state
    /// that loops, that counts for each cycle.
    pub fn after_phase(self, phase: f32) -> Self {
        self.within_phases(phase, 1.0)
    }

    /// Fires only between these two shares of the state's length, `0.0..=1.0`.
    pub fn within_phases(mut self, start: f32, end: f32) -> Self {
        self.rule.window = Some((start.clamp(0.0, 1.0), end.clamp(0.0, 1.0)));
        self
    }

    /// Fires when a state that plays once is over.
    pub fn at_end(self) -> Self {
        self.after_phase(1.0)
    }

    /// Fires only after this many seconds in the state. Keeps two states from alternating.
    pub fn after_seconds(mut self, seconds: f32) -> Self {
        self.rule.after_seconds = seconds;
        self
    }

    /// Goes before rules with a lower priority. The default is `0`.
    pub fn priority(mut self, priority: i32) -> Self {
        self.rule.priority = priority;
        self
    }

    /// While the transition of this rule is blending, only rules with a higher priority may
    /// interrupt it.
    pub fn locked(mut self) -> Self {
        self.rule.locked = true;
        self
    }

    /// Where to enter the new state. The default is [`Entry::BestMatch`].
    pub fn enter(mut self, entry: Entry) -> Self {
        self.rule.how.entry = entry;
        self
    }

    /// How to blend. The default is [`TransitionKind::ADAPTIVE`].
    pub fn blend(mut self, kind: TransitionKind) -> Self {
        self.rule.how.kind = kind;
        self
    }

    /// Ends this rule and adds one that leads from one state to another.
    pub fn rule(self, from: S, to: S) -> Self {
        TransitionRules::from(self).rule(from, to)
    }

    /// Ends this rule and adds one that leads from any of some states to another.
    pub fn rule_from(self, from: impl IntoIterator<Item = S>, to: S) -> Self {
        TransitionRules::from(self).rule_from(from, to)
    }

    /// Ends this rule and adds one that leads from every other state to one.
    pub fn rule_from_any(self, to: S) -> Self {
        TransitionRules::from(self).rule_from_any(to)
    }
}

impl<S, P, T> From<RuleBuilder<S, P, T>> for TransitionRules<S, P, T> {
    fn from(builder: RuleBuilder<S, P, T>) -> Self {
        let RuleBuilder { mut rules, rule } = builder;
        let at = rules.rules.partition_point(|r| r.priority >= rule.priority);
        rules.rules.insert(at, rule);
        rules
    }
}

#[cfg(test)]
mod tests {
    use super::passes;

    #[test]
    fn windows_are_not_missed_between_two_frames() {
        assert!(passes(0.40, 0.44, (0.41, 0.42)), "inside one frame");
        assert!(!passes(0.40, 0.44, (0.5, 0.6)));
        assert!(passes(0.97, 0.03, (0.98, 0.99)), "at the end of a cycle");
        assert!(passes(0.97, 0.03, (0.0, 0.01)), "at the start of the next");
        assert!(!passes(0.97, 0.03, (0.2, 0.9)));
        assert!(!passes(f32::NAN, 0.0, (0.8, 1.0)), "nothing played yet");
        assert!(passes(1.0, 1.0, (1.0, 1.0)), "a clip that is over");
    }
}
