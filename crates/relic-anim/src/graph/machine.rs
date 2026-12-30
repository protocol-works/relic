//! The state machine that plays states and blends between them ([`AnimStateMachine`]).

use std::sync::Arc;

use relic_core::LoopMode;
use relic_core::math::smoothstep;

use super::entry::{EntryTable, Place};
use super::machine_blackboard::BlackboardBindings;
use super::mix::{Played, Travel};
use super::root::RootBlend;
use super::source::{Player, Stage};
use super::{AnimParams, AnimStateSource, AnimTransition, Entry, Transition, TransitionKind};
use crate::clip::{AnimEvent, PoseClip};
use crate::dead_blend::DeadBlender;
use crate::humanoid::HumanoidRig;
use crate::inertialize::{DEFAULT_INERTIAL_HALF_LIFE, Inertializer};
use crate::pose::{LocalPose, RootMotionDelta, RootMotionMode};
use crate::pose_motion::PoseMotion;
use crate::rig::Rig;

#[derive(Clone, Debug)]
struct State<S> {
    id: S,
    player: Player,
}

#[derive(Clone, Copy, Debug)]
struct AutoFinishRule<S> {
    from: S,
    to: S,
    how: Transition,
}

/// What is being played. States are indices.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Phase {
    Steady {
        state: usize,
    },
    Crossfading {
        from: usize,
        to: usize,
        elapsed: f32,
        duration: f32,
        /// Whether both go through their cycles together.
        in_step: bool,
    },
    /// An empty state has been entered; the last one plays on below it.
    Leaving {
        from: usize,
        empty: usize,
    },
}

impl Phase {
    /// The state that is playing or coming in.
    const fn state(self) -> usize {
        match self {
            Self::Steady { state } => state,
            Self::Crossfading { to, .. } => to,
            Self::Leaving { empty, .. } => empty,
        }
    }

    /// The state that is seen, also when an empty one has been entered.
    const fn shown(self) -> usize {
        match self {
            Self::Leaving { from, .. } => from,
            phase => phase.state(),
        }
    }
}

/// What has been played in one step and how the character has moved.
type Step = (Option<Played>, Travel);

/// A transition asked for since the last step.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Request {
    target: usize,
    how: Transition,
    handoff_half_life: Option<f32>,
}

/// Plays one state at a time and blends into the next one.
///
/// A transition always starts from the motion that was shown last. So it may interrupt another
/// one, and of several requests between two steps only the last one counts.
#[derive(Clone, Debug)]
pub struct AnimStateMachine<S = usize> {
    states: Vec<State<S>>,
    auto_finish_rules: Vec<AutoFinishRule<S>>,
    pub(super) data_transitions: Vec<AnimTransition<S>>,
    phase: Phase,
    request: Option<Request>,
    pub(super) state_elapsed: f32,
    pub(super) locked_priority: Option<i32>,
    pub(super) param_bindings: BlackboardBindings,
    inertializer: Inertializer,
    dead_blender: DeadBlender,
    prev_output: LocalPose,
    prev_prev_output: LocalPose,
    prev_dt: f32,
    prev_params: AnimParams,
    has_history: bool,
    entries: Arc<EntryTable>,
    root_mode: Option<RootMotionMode>,
    root_blend: RootBlend,
    travel: Travel,
    played: Option<Played>,
    scratch_a: LocalPose,
    scratch_b: LocalPose,
}

impl<S: Copy + Eq> AnimStateMachine<S> {
    /// Creates a state machine starting in `(initial_state, initial_source)` sized for `rig`.
    pub fn new(rig: &Rig, initial_state: S, initial_source: AnimStateSource) -> Self {
        let bind = LocalPose::from_rig(rig);
        Self {
            states: vec![State {
                id: initial_state,
                player: Player::new(initial_source),
            }],
            auto_finish_rules: Vec::new(),
            data_transitions: Vec::new(),
            phase: Phase::Steady { state: 0 },
            request: None,
            state_elapsed: 0.0,
            locked_priority: None,
            param_bindings: BlackboardBindings::default(),
            inertializer: Inertializer::new(rig.bone_count(), DEFAULT_INERTIAL_HALF_LIFE),
            dead_blender: DeadBlender::new(),
            prev_output: bind.clone(),
            prev_prev_output: bind.clone(),
            prev_dt: 1.0 / 60.0,
            prev_params: AnimParams::default(),
            has_history: false,
            entries: Arc::default(),
            root_mode: None,
            root_blend: RootBlend::Done,
            travel: Travel::default(),
            played: None,
            scratch_a: bind.clone(),
            scratch_b: bind,
        }
    }

    /// Registers an additional state (or replaces its source if `state` already exists).
    pub fn add_state(&mut self, state: S, source: AnimStateSource) {
        let player = Player::new(source);
        if let Some(existing) = self.states.iter_mut().find(|s| s.id == state) {
            existing.player = player;
        } else {
            self.states.push(State { id: state, player });
        }
    }

    /// Builder helper registering `(state, source)`.
    #[must_use]
    pub fn with_state(mut self, state: S, source: AnimStateSource) -> Self {
        self.add_state(state, source);
        self
    }

    /// Registers an automatic transition triggered when a [`relic_core::LoopMode::Once`] clip in
    /// `from` reaches the end of its duration.
    pub fn add_on_finish_transition(&mut self, from: S, to: S, how: impl Into<Transition>) {
        let how = how.into();
        self.auto_finish_rules
            .push(AutoFinishRule { from, to, how });
    }

    /// Builder helper registering an automatic clip-completion transition.
    #[must_use]
    pub fn with_on_finish_transition(mut self, from: S, to: S, how: impl Into<Transition>) -> Self {
        self.add_on_finish_transition(from, to, how);
        self
    }

    /// Takes the movement of the root-motion bone out of the pose and adds it to
    /// [`Self::root_motion`].
    #[must_use]
    pub const fn with_root_motion(mut self, mode: RootMotionMode) -> Self {
        self.root_mode = Some(mode);
        self
    }

    /// How the character moves in the last step, relative to where it is heading.
    ///
    /// That is the [travel](PoseClip::with_travel) of the clips and, after
    /// [`Self::with_root_motion`], the movement of their root bone. It is blended like the pose,
    /// so a character that moves by it keeps its feet on the ground also during transitions.
    pub fn root_motion(&self) -> RootMotionDelta {
        self.travel.delta()
    }

    /// Configured root-motion extraction mode, if enabled.
    #[inline]
    pub const fn root_motion_mode(&self) -> Option<RootMotionMode> {
        self.root_mode
    }

    /// Seconds elapsed since entering the current active state.
    #[inline]
    pub const fn state_elapsed(&self) -> f32 {
        self.state_elapsed
    }

    /// Appends the events of the last step to `out`. Of several clips that are blended, only those
    /// of the one that counts most fire, so a step is heard once.
    pub fn collect_events<'a>(&self, clips: &'a [PoseClip], out: &mut Vec<&'a AnimEvent>) {
        if let Some(played) = self.played
            && let Some(clip) = clips.get(played.what.clip)
        {
            clip.collect_events(played.from, played.to, played.what.mode, out);
        }
    }

    /// Appends owned clones of the events fired during the last step to `out`.
    pub fn collect_events_owned(&self, clips: &[PoseClip], out: &mut Vec<AnimEvent>) {
        if let Some(played) = self.played
            && let Some(clip) = clips.get(played.what.clip)
        {
            clip.collect_events_owned(played.from, played.to, played.what.mode, out);
        }
    }

    /// Compares all clips of the states added so far, so that [`Entry::BestMatch`] knows where to
    /// enter them.
    ///
    /// The result is a table that copies of this state machine share. It has to be made again
    /// after adding states.
    pub fn prepare_entries(&mut self, humanoid: &HumanoidRig, clips: &[PoseClip]) {
        let mut played = Vec::new();
        for state in &self.states {
            state.player.collect_clips(&mut played);
        }
        self.entries = Arc::new(EntryTable::build(humanoid, clips, played));
    }

    /// Builder helper for [`Self::prepare_entries`].
    #[must_use]
    pub fn with_prepared_entries(mut self, humanoid: &HumanoidRig, clips: &[PoseClip]) -> Self {
        self.prepare_entries(humanoid, clips);
        self
    }

    /// Whether `state` is registered.
    pub fn has_state(&self, state: S) -> bool {
        self.states.iter().any(|s| s.id == state)
    }

    /// The state that is playing, or the one it is changing to.
    pub fn current_state(&self) -> S {
        let index = self.request.map_or(self.phase.state(), |r| r.target);
        self.states[index].id
    }

    /// Share of its length that the current state has reached, `0.0..=1.0`. For a state that loops,
    /// that is the place in its cycle.
    pub fn current_phase(&self, clips: &[PoseClip]) -> f32 {
        match self.request {
            Some(_) => 0.0,
            None => self.states[self.phase.state()].player.share(clips),
        }
    }

    /// The clip played in the last step. Of several that are blended, it is the one that counts
    /// most.
    pub fn playing_clip(&self) -> Option<usize> {
        self.played.map(|played| played.what.clip)
    }

    /// Returns `true` while a transition is blending or about to start.
    #[inline]
    pub fn is_transitioning(&self) -> bool {
        self.request.is_some()
            || matches!(self.phase, Phase::Crossfading { .. })
            || !self.inertializer.is_settled()
            || !self.dead_blender.is_settled()
    }

    /// Access to the internal [`Inertializer`].
    #[inline]
    pub fn inertializer(&self) -> &Inertializer {
        &self.inertializer
    }

    /// Asks for a transition to `next`, which starts with the next [`Self::step`].
    ///
    /// Returns `false` if `next` is unregistered or already the current state.
    pub fn transition_to(&mut self, next: S, how: impl Into<Transition>) -> bool {
        self.request_transition(next, how.into(), None)
    }

    pub(super) fn request_transition(
        &mut self,
        next: S,
        how: Transition,
        handoff_half_life: Option<f32>,
    ) -> bool {
        let Some(target) = self.states.iter().position(|s| s.id == next) else {
            return false;
        };
        if self.current_state() == next {
            return false;
        }
        // Back to the state on screen before anything has changed: there is nothing to do.
        self.request = (target != self.phase.state()).then_some(Request {
            target,
            how,
            handoff_half_life,
        });
        true
    }

    /// Advances the active state(s) and transition blend by `dt` seconds into `out` (`0` allocations).
    pub fn step(
        &mut self,
        dt: f32,
        params: AnimParams,
        rig: &Rig,
        clips: &[PoseClip],
        out: &mut LocalPose,
    ) {
        let dt = if dt.is_finite() && dt > 0.0 { dt } else { 0.0 };
        let stage = Stage {
            params,
            rig,
            clips,
            root_motion: self.root_mode,
        };
        self.request_after_finish(clips);
        let begun = self
            .request
            .take()
            .and_then(|request| self.begin(request, dt, stage, out));
        let (played, travel) = match begun {
            Some(step) => step,
            None => self.play(dt, stage, out),
        };
        self.state_elapsed += dt;
        self.played = played;
        self.travel = self.root_blend.apply(dt, travel);
        self.inertializer.update_and_apply(dt, out);
        self.dead_blender.update_and_apply(dt, out);
        if let Some(mode) = self.root_mode {
            out.lock_root_motion_bone(rig, mode);
        }
        if !self.is_transitioning() {
            self.locked_priority = None;
        }
        self.remember(dt, out);
        self.prev_params = params;
    }

    /// Starts a transition. If `out` already holds the new state after `dt`, returns that step.
    fn begin(
        &mut self,
        request: Request,
        dt: f32,
        stage: Stage<'_>,
        out: &mut LocalPose,
    ) -> Option<Step> {
        let Request {
            target,
            how: Transition { kind, entry },
            handoff_half_life,
        } = request;
        self.state_elapsed = 0.0;
        if self.states[target].player.is_empty() {
            if matches!(self.phase, Phase::Crossfading { .. }) {
                let shown =
                    PoseMotion::since(&self.prev_output, &self.prev_prev_output, self.prev_dt);
                self.dead_blender.start(shown, 0.1, 0.2);
            }
            self.phase = Phase::Leaving {
                from: self.phase.shown(),
                empty: target,
            };
            return None;
        }
        let place = self.entry_place(target, entry, stage);
        let player = &mut self.states[target].player;
        player.enter(place, stage.clips);
        player.take_over(
            &self.prev_output,
            &self.prev_prev_output,
            self.prev_dt,
            self.travel,
        );
        let shown = PoseMotion::since(&self.prev_output, &self.prev_prev_output, self.prev_dt);
        let velocity = self.travel.scaled(1.0 / self.prev_dt.max(1e-6));
        let kind = match kind {
            _ if !self.has_history => TransitionKind::Immediate,
            // Two clips can crossfade, a third one takes over from what is shown via spring inertialization.
            TransitionKind::Crossfade { duration }
                if matches!(self.phase, Phase::Crossfading { .. }) =>
            {
                TransitionKind::Inertialized {
                    half_life: handoff_half_life.unwrap_or_else(|| (0.5 * duration).max(0.03)),
                }
            }
            kind => kind,
        };
        let last = self.phase.shown();
        let places = [last, target].map(|state| self.states[state].player.place(stage.clips));
        let in_step = entry == Entry::SamePhase
            && matches!(places, [Place::Cycle(a), Place::Cycle(b)] if (a - b).abs() < 1e-3);
        self.phase = Phase::Steady { state: target };
        let player = &mut self.states[target].player;
        match kind {
            TransitionKind::Crossfade { duration } if duration.is_finite() && duration > 1e-5 => {
                self.phase = Phase::Crossfading {
                    from: last,
                    to: target,
                    elapsed: 0.0,
                    duration,
                    in_step,
                };
                None
            }
            TransitionKind::Immediate | TransitionKind::Crossfade { .. } => {
                self.inertializer.reset();
                self.dead_blender.reset();
                self.root_blend = RootBlend::Done;
                None
            }
            TransitionKind::DeadBlend { .. } | TransitionKind::Adaptive { .. } => {
                self.inertializer.reset();
                if let TransitionKind::DeadBlend {
                    half_life,
                    duration,
                } = kind
                {
                    self.dead_blender.start(shown, half_life, duration);
                } else if let TransitionKind::Adaptive { shortest, longest } = kind {
                    player.advance(0.0, stage, &mut self.scratch_a, &mut self.scratch_b);
                    let entry = PoseMotion::still(&self.scratch_b);
                    self.dead_blender
                        .start_adaptive(shown, entry, shortest, longest);
                }
                self.root_blend = RootBlend::Fade {
                    velocity,
                    elapsed: 0.0,
                    duration: self.dead_blender.duration(),
                };
                None
            }
            TransitionKind::Inertialized { half_life } => {
                self.dead_blender.reset();
                self.inertializer.set_half_life(half_life);
                // The velocity at the entry, measured the same way as that of the shown motion.
                // A clip that plays once has none before its start.
                let past = self.prev_dt;
                let (scratch, before) = (&mut self.scratch_a, &mut self.scratch_b);
                let (step, new_velocity) = if player.has_past(past) {
                    player.advance(-past, stage, scratch, before);
                    let (_, travel) = player.advance(past, stage, scratch, out);
                    let entry = PoseMotion::since(out, before, past);
                    self.inertializer.transition(shown, entry);
                    (None, travel.scaled(1.0 / past.max(1e-6)))
                } else {
                    player.advance(0.0, stage, scratch, before);
                    let (played, travel) = player.advance(dt, stage, scratch, out);
                    let entry = PoseMotion::until(before, out, dt);
                    self.inertializer.transition(shown, entry);
                    let velocity = travel.scaled(1.0 / dt.max(1e-6));
                    (Some((played, travel)), velocity)
                };
                self.root_blend = RootBlend::Decay {
                    offset: velocity.plus(new_velocity.scaled(-1.0)),
                    half_life,
                };
                step
            }
        }
    }

    /// Where to enter `target`.
    fn entry_place(&self, target: usize, entry: Entry, stage: Stage<'_>) -> Place {
        let from = &self.states[self.phase.shown()].player;
        let start = Place::Share(0.0);
        let (Some(last), Some(next)) = (
            from.lead(self.prev_params),
            self.states[target].player.lead(stage.params),
        ) else {
            return start;
        };
        let place = from.place(stage.clips);
        let same = || match (last.mode, next.mode) {
            (LoopMode::Loop, LoopMode::Loop) => place,
            _ => start,
        };
        match entry {
            Entry::Phase(phase) if phase.is_finite() => Place::Share(phase.clamp(0.0, 1.0)),
            Entry::Start | Entry::Phase(_) => start,
            Entry::SamePhase => same(),
            Entry::BestMatch => self.entries.look_up(last, place, next).unwrap_or_else(same),
        }
    }

    /// Advances the states that are playing and writes their pose into `out`.
    fn play(&mut self, dt: f32, stage: Stage<'_>, out: &mut LocalPose) -> Step {
        if let Phase::Crossfading {
            from,
            to,
            elapsed,
            duration,
            in_step,
        } = self.phase
        {
            let elapsed = elapsed + dt;
            if elapsed < duration {
                self.phase = Phase::Crossfading {
                    from,
                    to,
                    elapsed,
                    duration,
                    in_step,
                };
                let t = smoothstep(0.0, duration, elapsed);
                return self.crossfade([from, to], t, in_step, dt, stage, out);
            }
            self.phase = Phase::Steady { state: to };
        }
        self.states[self.phase.shown()]
            .player
            .advance(dt, stage, &mut self.scratch_a, out)
    }

    /// Advances two states and writes the pose at `t` between them into `out`.
    fn crossfade(
        &mut self,
        states: [usize; 2],
        t: f32,
        in_step: bool,
        dt: f32,
        stage: Stage<'_>,
        out: &mut LocalPose,
    ) -> Step {
        let Stage { params, clips, .. } = stage;
        let coming = &mut self.scratch_b;
        let paces = states.map(|s| 1.0 / self.states[s].player.length(params, clips).max(1e-3));
        let pace = paces[0] + (paces[1] - paces[0]) * t;
        // The one that counts more goes first. In step, it keeps time for both, at a pace between
        // their own.
        let order = if t < 0.5 { [0, 1] } else { [1, 0] };
        let mut leader = None;
        let mut steps = [(None, Travel::default()); 2];
        for i in order {
            let player = &mut self.states[states[i]].player;
            let seconds = match leader {
                _ if !in_step => dt,
                None => dt * pace / paces[i],
                Some(place) => player.seconds_until(place, params, clips),
            };
            let pose = if i == 0 { &mut *out } else { &mut *coming };
            steps[i] = player.advance(seconds, stage, &mut self.scratch_a, pose);
            leader = leader.or(Some(player.place(clips).value()));
        }
        out.blend_lerp(coming, t);
        let [(_, old), (_, new)] = steps;
        let active_played = if in_step {
            steps[order[0]].0
        } else {
            steps[1].0
        };
        (active_played, old.lerp(new, t))
    }

    fn remember(&mut self, dt: f32, out: &LocalPose) {
        if !self.has_history {
            self.prev_prev_output.copy_from(out);
            self.prev_output.copy_from(out);
            self.has_history = true;
        } else if dt > 0.0 {
            std::mem::swap(&mut self.prev_prev_output, &mut self.prev_output);
            self.prev_output.copy_from(out);
            self.prev_dt = dt;
        }
    }

    fn request_after_finish(&mut self, clips: &[PoseClip]) {
        let Phase::Steady { state } = self.phase else {
            return;
        };
        let current = &self.states[state];
        if self.request.is_some() || !current.player.is_finished(clips) {
            return;
        }
        let id = current.id;
        if let Some(rule) = self
            .auto_finish_rules
            .iter()
            .copied()
            .find(|r| r.from == id)
        {
            self.transition_to(rule.to, rule.how);
        }
    }

    /// Seconds from start to end of `state`, or for one cycle.
    pub(crate) fn length_of(&self, state: S, params: AnimParams, clips: &[PoseClip]) -> f32 {
        self.states
            .iter()
            .find(|s| s.id == state)
            .map_or(0.0, |s| s.player.length(params, clips))
    }

    /// Forgets what has been shown, so that the next transition starts at once.
    pub(super) const fn forget(&mut self) {
        self.has_history = false;
    }

    /// Whether the current state is [`AnimStateSource::Empty`].
    pub(super) fn is_empty(&self) -> bool {
        let state = self.request.map_or(self.phase.state(), |r| r.target);
        self.states[state].player.is_empty()
    }

    /// Drops automatic transitions, so that a state goes on for as long as it is played.
    pub(crate) fn clear_on_finish_transitions(&mut self) {
        self.auto_finish_rules.clear();
    }
}
