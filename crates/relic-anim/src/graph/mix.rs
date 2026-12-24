//! Plays several clips in step and mixes them ([`Mix`]).

use glam::{Quat, Vec3};
use relic_core::LoopMode;

use super::AnimParams;
use super::blend_space::MAX_BLEND2D_ACTIVE;
use super::entry::Playing;
use super::source::Stage;
use crate::clip::PoseClip;
use crate::math::{quat_from_scaled_angle_axis, quat_to_scaled_angle_axis};
use crate::pose::{LocalPose, RootMotionDelta};
use crate::rig::Rig;

/// The part of a clip that has been played in one step.
#[derive(Clone, Copy, Debug)]
pub(super) struct Played {
    pub(super) what: Playing,
    pub(super) from: f32,
    pub(super) to: f32,
}

/// Movement of the root in one step: a translation and a turn as a scaled axis.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Travel {
    pub(super) shift: Vec3,
    pub(super) turn: Vec3,
}

impl Travel {
    pub(super) fn lerp(self, other: Self, t: f32) -> Self {
        Self {
            shift: self.shift.lerp(other.shift, t),
            turn: self.turn.lerp(other.turn, t),
        }
    }

    pub(super) fn scaled(self, k: f32) -> Self {
        Self {
            shift: self.shift * k,
            turn: self.turn * k,
        }
    }

    pub(super) fn plus(self, other: Self) -> Self {
        Self {
            shift: self.shift + other.shift,
            turn: self.turn + other.turn,
        }
    }

    pub(super) fn delta(self) -> RootMotionDelta {
        RootMotionDelta {
            translation: self.shift,
            rotation: quat_from_scaled_angle_axis(self.turn),
        }
    }
}

impl From<RootMotionDelta> for Travel {
    fn from(delta: RootMotionDelta) -> Self {
        let turn = if delta.rotation == Quat::IDENTITY {
            Vec3::ZERO
        } else {
            quat_to_scaled_angle_axis(delta.rotation)
        };
        Self {
            shift: delta.translation,
            turn,
        }
    }
}

/// Samples `clip` at `to` and measures the movement since `from`.
pub(super) fn sample(
    clip: &PoseClip,
    [from, to]: [f32; 2],
    mode: LoopMode,
    seconds: f32,
    stage: Stage<'_>,
    out: &mut LocalPose,
) -> Travel {
    let in_place = Travel {
        shift: clip.travel() * seconds,
        turn: Vec3::ZERO,
    };
    let Some(root) = stage.root_motion else {
        clip.sample_into(stage.rig, to, mode, out);
        return in_place;
    };
    let moved = if seconds > 0.0 {
        clip.root_motion_between(stage.rig, from, to, mode, root)
    } else {
        RootMotionDelta::IDENTITY
    };
    clip.sample_into(stage.rig, to, mode, out);
    out.lock_root_motion_bone(stage.rig, root);
    in_place.plus(moved.into())
}

/// Clips of a blend space with their weights and speeds.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Mix {
    active: [(usize, f32, f32); MAX_BLEND2D_ACTIVE],
    count: usize,
}

impl Mix {
    /// Adds a clip. Those without weight and those beyond the fourth are left out.
    pub(super) fn add(&mut self, clip: usize, weight: f32, speed: f32) {
        if weight > 1e-6
            && let Some(slot) = self.active.get_mut(self.count)
        {
            *slot = (clip, weight, speed);
            self.count += 1;
        }
    }

    fn active(&self) -> &[(usize, f32, f32)] {
        &self.active[..self.count]
    }

    /// The clip that counts most. It sets the pace, the others follow.
    pub(super) fn lead(&self) -> Option<usize> {
        self.active()
            .iter()
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(clip, ..)| *clip)
    }

    fn total(&self, value: impl Fn(&(usize, f32, f32)) -> f32) -> f32 {
        let weight: f32 = self.active().iter().map(|c| c.1).sum();
        self.active().iter().map(|c| c.1 * value(c)).sum::<f32>() / weight.max(1e-6)
    }

    /// Cycles per second.
    fn pace(&self, clips: &[PoseClip]) -> f32 {
        let length = |c: usize| clips.get(c).map_or(1.0, |c| c.duration.max(1e-4));
        self.total(|c| c.2) / self.total(|c| length(c.0)).max(1e-4)
    }

    /// Seconds for one cycle.
    pub(super) fn cycle_time(&self, clips: &[PoseClip]) -> f32 {
        if self.count == 0 {
            return 0.0;
        }
        1.0 / self.pace(clips).abs().max(1e-3)
    }

    /// Moves `cycle` on by `dt` seconds and writes the mixed pose into `out`.
    pub(super) fn play(
        &self,
        cycle: &mut f32,
        dt: f32,
        stage: Stage<'_>,
        scratch: &mut LocalPose,
        out: &mut LocalPose,
    ) -> Option<(Played, Travel)> {
        let Some((index, lead)) = self
            .lead()
            .and_then(|i| stage.clips.get(i).map(|clip| (i, clip)))
        else {
            out.reset_to_bind(stage.rig);
            return None;
        };
        // The leading clip plays evenly, whatever the distances between its markers.
        let cycles = if dt.is_finite() {
            dt * self.pace(stage.clips)
        } else {
            0.0
        };
        let before = *cycle;
        let from = lead.time_at_cycle(before);
        let to = lead.map_time(from + cycles * lead.duration, LoopMode::Loop);
        *cycle = lead.cycle_at(to);

        let mut travel = Travel::default();
        let mut total = 0.0;
        for (index, weight, _) in self.active() {
            let Some(clip) = stage.clips.get(*index) else {
                continue;
            };
            let times = [before, *cycle].map(|c| clip.time_at_cycle(c));
            let seconds = cycles * clip.duration;
            total += weight;
            let share = weight / total;
            let moved = if share >= 1.0 {
                sample(clip, times, LoopMode::Loop, seconds, stage, out)
            } else {
                let moved = sample(clip, times, LoopMode::Loop, seconds, stage, scratch);
                out.blend_lerp(scratch, share);
                moved
            };
            travel = travel.lerp(moved, share);
        }
        let played = Played {
            what: Playing {
                clip: index,
                mode: LoopMode::Loop,
            },
            from,
            to,
        };
        Some((played, travel))
    }

    /// [`Self::play`] without root motion.
    pub(super) fn evaluate(
        &self,
        cycle: &mut f32,
        dt: f32,
        rig: &Rig,
        clips: &[PoseClip],
        scratch: &mut LocalPose,
        out: &mut LocalPose,
    ) {
        let stage = Stage {
            params: AnimParams::default(),
            rig,
            clips,
            root_motion: None,
        };
        self.play(cycle, dt, stage, scratch, out);
    }
}
