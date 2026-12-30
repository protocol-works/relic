//! What a state plays ([`AnimStateSource`]) and the place it has reached ([`Player`]).

use relic_core::LoopMode;

use super::entry::{Place, Playing};
use super::mix::{Played, Travel, sample};
use super::motion::MotionMatching;
use super::{AnimParams, BlendSpace1D, BlendSpace2D};
use crate::clip::PoseClip;
use crate::pose::{LocalPose, RootMotionMode};
use crate::rig::Rig;

/// Animation source bound to a state inside [`crate::AnimStateMachine`].
#[derive(Clone, Debug)]
pub enum AnimStateSource {
    /// Nothing. In an [`crate::AnimLayer`] it lets the pose below through; elsewhere the last
    /// state plays on.
    Empty,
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
    /// Picks its own frames from a database.
    Motion(Box<MotionMatching>),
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

/// Plays the source of one state.
#[derive(Clone, Debug)]
pub(super) struct Player {
    pub(super) source: AnimStateSource,
    time: f32,
}

/// What a [`Player`] reads while it runs.
#[derive(Clone, Copy)]
pub(super) struct Stage<'a> {
    pub(super) params: AnimParams,
    pub(super) rig: &'a Rig,
    pub(super) clips: &'a [PoseClip],
    /// How to take the movement of the root bone out of the pose, if at all.
    pub(super) root_motion: Option<RootMotionMode>,
}

impl Player {
    pub(super) const fn new(source: AnimStateSource) -> Self {
        Self { source, time: 0.0 }
    }

    /// Whether it lets through what lies below, see [`AnimStateSource::Empty`].
    pub(super) const fn is_empty(&self) -> bool {
        matches!(self.source, AnimStateSource::Empty)
    }

    /// Goes to a place in the state.
    pub(super) fn enter(&mut self, place: Place, clips: &[PoseClip]) {
        match &mut self.source {
            AnimStateSource::Empty => {}
            AnimStateSource::Clip { clip_index, .. } => {
                self.time = clips.get(*clip_index).map_or(0.0, |clip| match place {
                    Place::Share(share) => share * clip.duration,
                    Place::Cycle(cycle) => clip.time_at_cycle(cycle),
                });
            }
            AnimStateSource::Blend1D(space) => space.set_phase(place.value()),
            AnimStateSource::Blend2D(space) => space.set_phase(place.value()),
            AnimStateSource::Motion(_) => {}
        }
    }

    /// Lets a state that picks its own frames go on from the motion shown before it.
    pub(super) fn take_over(&mut self, now: &LocalPose, before: &LocalPose, dt: f32, was: Travel) {
        if let AnimStateSource::Motion(motion) = &mut self.source {
            motion.take_over(now, before, dt, was);
        }
    }

    /// Share of its length that it has played. For a blend space, the place in the cycle.
    pub(super) fn share(&self, clips: &[PoseClip]) -> f32 {
        match &self.source {
            AnimStateSource::Empty => 0.0,
            AnimStateSource::Clip { clip_index, .. } => {
                let length = clips.get(*clip_index).map_or(0.0, |c| c.duration);
                (self.time / length.max(1e-4)).rem_euclid(1.0 + 1e-6)
            }
            AnimStateSource::Blend1D(space) => space.phase(),
            AnimStateSource::Blend2D(space) => space.phase(),
            AnimStateSource::Motion(motion) => {
                let clip = motion.lead().and_then(|lead| clips.get(lead.clip));
                clip.map_or(0.0, |c| (motion.time() / c.duration.max(1e-4)).min(1.0))
            }
        }
    }

    /// The place that it has reached.
    pub(super) fn place(&self, clips: &[PoseClip]) -> Place {
        match &self.source {
            AnimStateSource::Clip {
                clip_index,
                loop_mode: LoopMode::Loop,
                ..
            } => Place::Cycle(
                clips
                    .get(*clip_index)
                    .map_or(0.0, |c| c.cycle_at(self.time)),
            ),
            AnimStateSource::Clip { .. } | AnimStateSource::Empty => {
                Place::Share(self.share(clips))
            }
            AnimStateSource::Blend1D(space) => Place::Cycle(space.phase()),
            AnimStateSource::Blend2D(space) => Place::Cycle(space.phase()),
            AnimStateSource::Motion(motion) => match motion.lead() {
                Some(lead) if lead.mode == LoopMode::Loop => {
                    let clip = clips.get(lead.clip);
                    Place::Cycle(clip.map_or(0.0, |c| c.cycle_at(motion.time())))
                }
                _ => Place::Share(self.share(clips)),
            },
        }
    }

    /// The clip that counts most.
    pub(super) fn lead(&self, params: AnimParams) -> Option<Playing> {
        let looping = |clip| Playing {
            clip,
            mode: LoopMode::Loop,
        };
        match &self.source {
            AnimStateSource::Empty => None,
            AnimStateSource::Clip {
                clip_index: clip,
                loop_mode: mode,
                ..
            } => Some(Playing {
                clip: *clip,
                mode: *mode,
            }),
            AnimStateSource::Blend1D(space) => space.mix(params.scalar).lead().map(looping),
            AnimStateSource::Blend2D(space) => space.mix(params.vec2).lead().map(looping),
            AnimStateSource::Motion(motion) => motion.lead(),
        }
    }

    /// Adds every clip that it may play to `out` (deduplicated by `EntryTable::build`).
    pub(super) fn collect_clips(&self, out: &mut Vec<Playing>) {
        let mut add = |clip, mode| out.push(Playing { clip, mode });
        match &self.source {
            AnimStateSource::Empty => {}
            AnimStateSource::Clip {
                clip_index,
                loop_mode,
                ..
            } => add(*clip_index, *loop_mode),
            AnimStateSource::Blend1D(space) => space.clips().for_each(|c| add(c, LoopMode::Loop)),
            AnimStateSource::Blend2D(space) => space.clips().for_each(|c| add(c, LoopMode::Loop)),
            AnimStateSource::Motion(motion) => motion.clips().for_each(|p| add(p.clip, p.mode)),
        }
    }

    /// Whether the motion goes on `dt` seconds before the place it has reached.
    pub(super) fn has_past(&self, dt: f32) -> bool {
        match self.source {
            AnimStateSource::Clip {
                loop_mode: LoopMode::Once,
                speed,
                ..
            } => self.time >= dt * speed,
            // It picks its frames for the future alone.
            AnimStateSource::Motion(_) => false,
            _ => true,
        }
    }

    /// Whether a clip that plays once has reached its end.
    pub(super) fn is_finished(&self, clips: &[PoseClip]) -> bool {
        match self.source {
            AnimStateSource::Clip {
                clip_index,
                loop_mode: LoopMode::Once,
                ..
            } => self.time >= clips.get(clip_index).map_or(0.0, |c| c.duration),
            _ => false,
        }
    }

    /// Seconds from start to end, or for one cycle.
    pub(super) fn length(&self, params: AnimParams, clips: &[PoseClip]) -> f32 {
        match &self.source {
            AnimStateSource::Empty => 0.0,
            AnimStateSource::Clip {
                clip_index, speed, ..
            } => clips.get(*clip_index).map_or(0.0, |c| c.duration) / speed.abs().max(1e-3),
            AnimStateSource::Blend1D(space) => space.mix(params.scalar).cycle_time(clips),
            AnimStateSource::Blend2D(space) => space.mix(params.vec2).cycle_time(clips),
            AnimStateSource::Motion(motion) => {
                let clip = motion.lead().and_then(|lead| clips.get(lead.clip));
                clip.map_or(1.0, |c| c.duration)
            }
        }
    }

    /// Seconds that it has to play to reach `cycle`, a little further on in its cycle.
    pub(super) fn seconds_until(&self, cycle: f32, params: AnimParams, clips: &[PoseClip]) -> f32 {
        let lead = self.lead(params).and_then(|lead| clips.get(lead.clip));
        let (Some(clip), Place::Cycle(now)) = (lead, self.place(clips)) else {
            return 0.0;
        };
        let way = clip.time_at_cycle(cycle) - clip.time_at_cycle(now);
        let share = (way / clip.duration.max(1e-6)).rem_euclid(1.0);
        // Almost a whole cycle means that it is there already, but for a rounding error.
        if share > 0.9 {
            0.0
        } else {
            share * self.length(params, clips)
        }
    }

    /// Moves on by `dt` seconds and writes the pose reached into `out`. Returns what has been
    /// played and how the character has moved meanwhile.
    pub(super) fn advance(
        &mut self,
        dt: f32,
        stage: Stage<'_>,
        scratch: &mut LocalPose,
        out: &mut LocalPose,
    ) -> (Option<Played>, Travel) {
        let clips = stage.clips;
        let played = match &mut self.source {
            AnimStateSource::Empty => return (None, Travel::default()),
            AnimStateSource::Clip {
                clip_index,
                loop_mode: mode,
                speed,
            } => clips.get(*clip_index).map(|clip| {
                let from = self.time;
                let to_unwrapped = from + dt * *speed;
                self.time = match mode {
                    LoopMode::Loop | LoopMode::Once => clip.map_time(to_unwrapped, *mode),
                    LoopMode::PingPong => to_unwrapped,
                };
                let seconds = match mode {
                    LoopMode::Once => self.time - from,
                    LoopMode::Loop | LoopMode::PingPong => dt * *speed,
                };
                let played_to = match mode {
                    LoopMode::Loop => to_unwrapped,
                    LoopMode::Once | LoopMode::PingPong => self.time,
                };
                let travel = sample(clip, [from, played_to], *mode, seconds, stage, out);
                let what = Playing {
                    clip: *clip_index,
                    mode: *mode,
                };
                (
                    Played {
                        what,
                        from,
                        to: played_to,
                    },
                    travel,
                )
            }),
            AnimStateSource::Blend1D(space) => {
                let mix = space.mix(stage.params.scalar);
                mix.play(space.cycle_mut(), dt, stage, scratch, out)
            }
            AnimStateSource::Blend2D(space) => {
                let mix = space.mix(stage.params.vec2);
                mix.play(space.cycle_mut(), dt, stage, scratch, out)
            }
            AnimStateSource::Motion(motion) => motion.advance(dt, stage, scratch, out),
        };
        match played {
            Some((played, travel)) => (Some(played), travel),
            None => {
                out.reset_to_bind(stage.rig);
                (None, Travel::default())
            }
        }
    }
}
