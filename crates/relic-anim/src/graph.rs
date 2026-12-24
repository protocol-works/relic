//! Explicit `enum`-typed [`AnimStateMachine`] and re-exported 1D/2D blend spaces.

mod blend_space;

use glam::Vec2;
use relic_core::LoopMode;

use crate::clip::PoseClip;
use crate::dead_blend::DeadBlender;
use crate::inertialize::{DEFAULT_INERTIAL_HALF_LIFE, Inertializer};
use crate::pose::LocalPose;
use crate::rig::Rig;

pub use blend_space::{
    BlendMode2D, BlendSample1D, BlendSample2D, BlendSpace1D, BlendSpace2D, BlendWeights1D,
    MAX_BLEND2D_ACTIVE,
};

/// Runtime control parameters fed into [`AnimStateMachine::step`] to drive 1D and 2D blend spaces.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AnimParams {
    /// Scalar parameter driving [`BlendSpace1D`] states (such as planar movement speed).
    pub scalar: f32,
    /// 2D parameter driving [`BlendSpace2D`] states (such as `(strafe_x, forward_z)` velocity).
    pub vec2: Vec2,
}

impl AnimParams {
    /// Convenience constructor with `scalar` and `Vec2::ZERO`.
    #[inline]
    pub const fn from_scalar(scalar: f32) -> Self {
        Self {
            scalar,
            vec2: Vec2::ZERO,
        }
    }

    /// Convenience constructor with `vec2` and `scalar = vec2.length()`.
    #[inline]
    pub fn from_vec2(vec2: Vec2) -> Self {
        Self {
            scalar: vec2.length(),
            vec2,
        }
    }
}

/// Animation source bound to a state inside [`AnimStateMachine`].
#[derive(Clone, Debug, PartialEq)]
pub enum AnimStateSource {
    /// Single clip playback.
    Clip {
        /// Index into `&[PoseClip]`.
        clip_index: usize,
        /// Wrap/clamp behavior.
        loop_mode: LoopMode,
        /// Playback rate multiplier (`1.0` = authored speed).
        speed: f32,
    },
    /// Continuous 1D blend space driven by [`AnimParams::scalar`].
    Blend1D(BlendSpace1D),
    /// Continuous 2D directional blend space driven by [`AnimParams::vec2`].
    Blend2D(BlendSpace2D),
}

impl AnimStateSource {
    /// Convenience constructor for a looping single-clip state at normal speed.
    #[inline]
    pub const fn looping_clip(clip_index: usize) -> Self {
        Self::Clip {
            clip_index,
            loop_mode: LoopMode::Loop,
            speed: 1.0,
        }
    }

    /// Convenience constructor for a one-shot single-clip state (such as Jump or Attack).
    #[inline]
    pub const fn one_shot_clip(clip_index: usize) -> Self {
        Self::Clip {
            clip_index,
            loop_mode: LoopMode::Once,
            speed: 1.0,
        }
    }
}

/// How [`AnimStateMachine`] blends when switching between states.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TransitionKind {
    /// Instant single-clip switch smoothed via [`Inertializer`] critically-damped springs.
    Inertialized {
        /// Spring decay half-life in seconds.
        half_life: f32,
    },
    /// Carries the old motion on with fading velocity while blending into the new clip; see
    /// [`DeadBlender`]. Best between very different motions, where a spring would overshoot.
    DeadBlend {
        /// Time in seconds in which the velocity of the old motion halves.
        half_life: f32,
        /// Duration of the blend in seconds.
        duration: f32,
    },
    /// Dual-evaluation linear crossfade ramp over `duration` seconds.
    Crossfade {
        /// Total crossfade duration in seconds.
        duration: f32,
    },
    /// Unblended hard cut on the next frame.
    Immediate,
}

impl Default for TransitionKind {
    fn default() -> Self {
        Self::Inertialized {
            half_life: DEFAULT_INERTIAL_HALF_LIFE,
        }
    }
}

#[derive(Clone, Debug)]
struct StateEntry<S> {
    id: S,
    source: AnimStateSource,
    cursor_time: f32,
}

#[derive(Clone, Copy, Debug)]
struct AutoFinishRule<S> {
    from: S,
    to: S,
    kind: TransitionKind,
}

/// Explicit internal transition phase (no clusters of booleans or invalid optional fields).
#[derive(Clone, Copy, Debug, PartialEq)]
enum MachinePhase {
    Steady {
        state_idx: usize,
    },
    PendingInertial {
        target_idx: usize,
        half_life: f32,
    },
    PendingDeadBlend {
        target_idx: usize,
        half_life: f32,
        duration: f32,
    },
    Crossfading {
        from_idx: usize,
        to_idx: usize,
        elapsed: f32,
        duration: f32,
    },
}

/// Strongly-typed `enum` state machine combining single clips, [`BlendSpace1D`], and
/// [`BlendSpace2D`] with zero-pop [`Inertializer`] or [`TransitionKind::Crossfade`] transitions.
#[derive(Clone, Debug)]
pub struct AnimStateMachine<S> {
    states: Vec<StateEntry<S>>,
    auto_finish_rules: Vec<AutoFinishRule<S>>,
    phase: MachinePhase,
    inertializer: Inertializer,
    dead_blender: DeadBlender,
    prev_output: LocalPose,
    prev_prev_output: LocalPose,
    prev_dt: f32,
    has_history: bool,
    scratch_a: LocalPose,
    scratch_b: LocalPose,
}

impl<S: Copy + Eq> AnimStateMachine<S> {
    /// Creates a state machine starting in `(initial_state, initial_source)` sized for `rig`.
    pub fn new(rig: &Rig, initial_state: S, initial_source: AnimStateSource) -> Self {
        let bind = LocalPose::from_rig(rig);
        Self {
            states: vec![StateEntry {
                id: initial_state,
                source: initial_source,
                cursor_time: 0.0,
            }],
            auto_finish_rules: Vec::new(),
            phase: MachinePhase::Steady { state_idx: 0 },
            inertializer: Inertializer::new(rig.bone_count(), DEFAULT_INERTIAL_HALF_LIFE),
            dead_blender: DeadBlender::new(),
            prev_output: bind.clone(),
            prev_prev_output: bind.clone(),
            prev_dt: 1.0 / 60.0,
            has_history: false,
            scratch_a: bind.clone(),
            scratch_b: bind,
        }
    }

    /// Registers an additional state (or replaces its source if `state` already exists).
    pub fn add_state(&mut self, state: S, source: AnimStateSource) {
        if let Some(existing) = self.states.iter_mut().find(|s| s.id == state) {
            existing.source = source;
        } else {
            self.states.push(StateEntry {
                id: state,
                source,
                cursor_time: 0.0,
            });
        }
    }

    /// Builder helper registering `(state, source)`.
    #[must_use]
    pub fn with_state(mut self, state: S, source: AnimStateSource) -> Self {
        self.add_state(state, source);
        self
    }

    /// Registers an automatic transition triggered when a [`LoopMode::Once`] clip in `from` reaches
    /// the end of its duration.
    pub fn add_on_finish_transition(&mut self, from: S, to: S, kind: TransitionKind) {
        self.auto_finish_rules
            .push(AutoFinishRule { from, to, kind });
    }

    /// Builder helper registering an automatic clip-completion transition.
    #[must_use]
    pub fn with_on_finish_transition(mut self, from: S, to: S, kind: TransitionKind) -> Self {
        self.add_on_finish_transition(from, to, kind);
        self
    }

    /// Currently active target state identifier.
    pub fn current_state(&self) -> S {
        let idx = match self.phase {
            MachinePhase::Steady { state_idx } => state_idx,
            MachinePhase::PendingInertial { target_idx, .. }
            | MachinePhase::PendingDeadBlend { target_idx, .. } => target_idx,
            MachinePhase::Crossfading { to_idx, .. } => to_idx,
        };
        self.states[idx].id
    }

    /// Returns `true` if a crossfade ramp or inertialization spring decay is currently active.
    #[inline]
    pub fn is_transitioning(&self) -> bool {
        !matches!(self.phase, MachinePhase::Steady { .. })
            || !self.inertializer.is_settled()
            || !self.dead_blender.is_settled()
    }

    /// Access to the internal [`Inertializer`].
    #[inline]
    pub fn inertializer(&self) -> &Inertializer {
        &self.inertializer
    }

    /// Requests a transition to `next` using `kind`.
    ///
    /// Returns `false` if `next` is unregistered or already the current target state.
    /// Mid-transition interrupts (both crossfade and inertialized) are handled seamlessly without popping.
    pub fn transition_to(&mut self, next: S, kind: TransitionKind) -> bool {
        let Some(target_idx) = self.states.iter().position(|s| s.id == next) else {
            return false;
        };
        if self.current_state() == next {
            return false;
        }
        reset_state_cursor(&mut self.states[target_idx]);

        match kind {
            TransitionKind::Immediate => {
                self.inertializer.reset();
                self.dead_blender.reset();
                self.phase = MachinePhase::Steady {
                    state_idx: target_idx,
                };
            }
            TransitionKind::Inertialized { half_life } => {
                if self.has_history {
                    self.phase = MachinePhase::PendingInertial {
                        target_idx,
                        half_life,
                    };
                } else {
                    self.phase = MachinePhase::Steady {
                        state_idx: target_idx,
                    };
                }
            }
            TransitionKind::DeadBlend {
                half_life,
                duration,
            } => {
                self.phase = if self.has_history {
                    MachinePhase::PendingDeadBlend {
                        target_idx,
                        half_life,
                        duration,
                    }
                } else {
                    MachinePhase::Steady {
                        state_idx: target_idx,
                    }
                };
            }
            TransitionKind::Crossfade { duration } => {
                if !duration.is_finite() || duration <= 1e-5 || !self.has_history {
                    self.phase = MachinePhase::Steady {
                        state_idx: target_idx,
                    };
                } else {
                    let cur_idx = match self.phase {
                        MachinePhase::Steady { state_idx } => state_idx,
                        MachinePhase::PendingInertial { target_idx: ti, .. }
                        | MachinePhase::PendingDeadBlend { target_idx: ti, .. } => ti,
                        MachinePhase::Crossfading {
                            from_idx,
                            to_idx,
                            elapsed,
                            duration: cur_dur,
                        } => {
                            if elapsed < cur_dur && from_idx != to_idx {
                                self.phase = MachinePhase::PendingInertial {
                                    target_idx,
                                    half_life: (0.5 * duration).max(0.03),
                                };
                                return true;
                            }
                            to_idx
                        }
                    };
                    self.phase = MachinePhase::Crossfading {
                        from_idx: cur_idx,
                        to_idx: target_idx,
                        elapsed: 0.0,
                        duration,
                    };
                }
            }
        }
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
        let safe_dt = if dt.is_finite() && dt > 0.0 { dt } else { 0.0 };
        self.check_auto_finish_rules(clips);

        match self.phase {
            MachinePhase::PendingInertial {
                target_idx,
                half_life,
            } => {
                evaluate_state_entry(
                    &mut self.states[target_idx],
                    0.0,
                    params,
                    rig,
                    clips,
                    &mut self.scratch_a,
                    out,
                );
                self.dead_blender.reset();
                self.inertializer.set_half_life(half_life);
                self.inertializer.transition(
                    &self.prev_output,
                    &self.prev_prev_output,
                    self.prev_dt,
                    out,
                );
                self.phase = MachinePhase::Steady {
                    state_idx: target_idx,
                };
                if safe_dt > 0.0 {
                    evaluate_state_entry(
                        &mut self.states[target_idx],
                        safe_dt,
                        params,
                        rig,
                        clips,
                        &mut self.scratch_a,
                        out,
                    );
                    self.inertializer.update_and_apply(safe_dt, out);
                } else {
                    self.inertializer.apply(out);
                }
            }
            MachinePhase::Steady { state_idx } => {
                evaluate_state_entry(
                    &mut self.states[state_idx],
                    safe_dt,
                    params,
                    rig,
                    clips,
                    &mut self.scratch_a,
                    out,
                );
                self.inertializer.update_and_apply(safe_dt, out);
            }
            MachinePhase::PendingDeadBlend {
                target_idx,
                half_life,
                duration,
            } => {
                self.inertializer.reset();
                self.dead_blender.start(
                    &self.prev_output,
                    &self.prev_prev_output,
                    self.prev_dt,
                    half_life,
                    duration,
                );
                self.phase = MachinePhase::Steady {
                    state_idx: target_idx,
                };
                evaluate_state_entry(
                    &mut self.states[target_idx],
                    safe_dt,
                    params,
                    rig,
                    clips,
                    &mut self.scratch_a,
                    out,
                );
            }
            MachinePhase::Crossfading {
                from_idx,
                to_idx,
                elapsed,
                duration,
            } => {
                let next_elapsed = elapsed + safe_dt;
                if next_elapsed >= duration {
                    self.phase = MachinePhase::Steady { state_idx: to_idx };
                    evaluate_state_entry(
                        &mut self.states[to_idx],
                        safe_dt,
                        params,
                        rig,
                        clips,
                        &mut self.scratch_a,
                        out,
                    );
                } else {
                    let alpha = (next_elapsed / duration).clamp(0.0, 1.0);
                    let smooth_alpha = alpha * alpha * (3.0 - 2.0 * alpha);
                    self.phase = MachinePhase::Crossfading {
                        from_idx,
                        to_idx,
                        elapsed: next_elapsed,
                        duration,
                    };
                    evaluate_state_entry(
                        &mut self.states[from_idx],
                        safe_dt,
                        params,
                        rig,
                        clips,
                        &mut self.scratch_a,
                        out,
                    );
                    evaluate_state_entry(
                        &mut self.states[to_idx],
                        safe_dt,
                        params,
                        rig,
                        clips,
                        &mut self.scratch_a,
                        &mut self.scratch_b,
                    );
                    out.blend_lerp(&self.scratch_b, smooth_alpha);
                }
                self.inertializer.update_and_apply(safe_dt, out);
            }
        }

        self.dead_blender.update_and_apply(safe_dt, out);

        if !self.has_history {
            self.prev_prev_output.copy_from(out);
            self.prev_output.copy_from(out);
            self.has_history = true;
        } else if safe_dt > 0.0 {
            self.prev_prev_output.copy_from(&self.prev_output);
            self.prev_output.copy_from(out);
            self.prev_dt = safe_dt;
        }
    }

    fn check_auto_finish_rules(&mut self, clips: &[PoseClip]) {
        let MachinePhase::Steady { state_idx } = self.phase else {
            return;
        };
        let entry = &self.states[state_idx];
        let AnimStateSource::Clip {
            clip_index,
            loop_mode: LoopMode::Once,
            ..
        } = entry.source
        else {
            return;
        };
        let dur = clips.get(clip_index).map_or(0.0, |c| c.duration);
        if entry.cursor_time < dur {
            return;
        }
        let cur_id = entry.id;
        if let Some(rule) = self
            .auto_finish_rules
            .iter()
            .copied()
            .find(|r| r.from == cur_id)
        {
            self.transition_to(rule.to, rule.kind);
        }
    }
}

fn reset_state_cursor<S>(entry: &mut StateEntry<S>) {
    entry.cursor_time = 0.0;
    match &mut entry.source {
        AnimStateSource::Clip { .. } => {}
        AnimStateSource::Blend1D(bs) => bs.reset_phase(),
        AnimStateSource::Blend2D(bs) => bs.reset_phase(),
    }
}

fn evaluate_state_entry<S>(
    entry: &mut StateEntry<S>,
    dt: f32,
    params: AnimParams,
    rig: &Rig,
    clips: &[PoseClip],
    scratch: &mut LocalPose,
    out: &mut LocalPose,
) {
    match &mut entry.source {
        AnimStateSource::Clip {
            clip_index,
            loop_mode,
            speed,
        } => {
            entry.cursor_time += dt * *speed;
            if let Some(clip) = clips.get(*clip_index) {
                if *loop_mode == LoopMode::Loop && clip.duration > 1e-6 {
                    entry.cursor_time = entry.cursor_time.rem_euclid(clip.duration);
                } else if *loop_mode == LoopMode::Once {
                    entry.cursor_time = entry.cursor_time.clamp(0.0, clip.duration);
                }
                clip.sample_into(rig, entry.cursor_time, *loop_mode, out);
            } else {
                out.reset_to_bind(rig);
            }
        }
        AnimStateSource::Blend1D(bs) => {
            bs.evaluate(dt, params.scalar, rig, clips, scratch, out);
        }
        AnimStateSource::Blend2D(bs) => {
            bs.evaluate(dt, params.vec2, rig, clips, scratch, out);
        }
    }
}
