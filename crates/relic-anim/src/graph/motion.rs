//! A state that picks its own frames ([`MotionMatching`]).

use std::sync::Arc;

use glam::Vec2;
use relic_core::LoopMode;

use super::entry::Playing;
use super::mix::{Played, Travel, sample};
use super::root::RootBlend;
use super::source::Stage;
use crate::dead_blend::DeadBlender;
use crate::motion_match::{MotionDatabase, MotionQuery, TrajectoryPredictor};
use crate::pose::{LocalPose, ModelPose};
use crate::pose_motion::PoseMotion;
use crate::rig::Rig;

/// Time by which a jump inside of the same clip has to differ from playing on, in seconds.
const SMALLEST_JUMP: f32 = 0.12;
/// Shortest and longest blend after a jump, in seconds.
const BLEND: (f32, f32) = (0.15, 0.35);

/// Plays whatever part of a [`MotionDatabase`] fits best to the pose and to where the character
/// wants to go. Use it as [`super::AnimStateSource::Motion`].
///
/// The velocity that the character wants comes from [`super::AnimParams::vec2`], and how far it
/// wants to turn from [`super::AnimParams::facing`]. When a transition leads here, it starts in the
/// frame that is closest to what is shown, whatever its [`super::Entry`] says.
#[derive(Clone, Debug)]
pub struct MotionMatching {
    database: Arc<MotionDatabase>,
    search_seconds: f32,
    predictor: TrajectoryPredictor,
    current: Option<Cursor>,
    until_search: f32,
    blender: DeadBlender,
    root_blend: RootBlend,
    /// What was shown in the last frame and in the one before.
    shown: [LocalPose; 2],
    models: [ModelPose; 2],
    dt: f32,
    travel: Travel,
}

#[derive(Clone, Copy, Debug)]
struct Cursor {
    playing: Playing,
    time: f32,
}

impl MotionMatching {
    /// Plays from `database`, which several characters may share.
    pub fn new(database: Arc<MotionDatabase>, rig: &Rig) -> Self {
        let pose = LocalPose::from_rig(rig);
        let model = ModelPose::from_rig(rig);
        Self {
            database,
            search_seconds: 0.1,
            predictor: TrajectoryPredictor::new(),
            current: None,
            until_search: 0.0,
            blender: DeadBlender::new(),
            root_blend: RootBlend::Done,
            shown: [pose.clone(), pose],
            models: [model.clone(), model],
            dt: 1.0 / 60.0,
            travel: Travel::default(),
        }
    }

    /// Sets how often it looks for a better frame, in seconds (default `0.1`).
    #[must_use]
    pub const fn with_search_interval(mut self, seconds: f32) -> Self {
        self.search_seconds = seconds.max(0.0);
        self
    }

    /// Sets how the path that the character wants is predicted.
    #[must_use]
    pub const fn with_predictor(mut self, predictor: TrajectoryPredictor) -> Self {
        self.predictor = predictor;
        self
    }

    /// The frames to choose from.
    pub fn database(&self) -> &MotionDatabase {
        &self.database
    }

    /// Clip and time in seconds that are being played.
    pub fn current(&self) -> Option<(usize, f32)> {
        self.current.map(|c| (c.playing.clip, c.time))
    }

    pub(super) fn lead(&self) -> Option<Playing> {
        self.current.map(|c| c.playing)
    }

    pub(super) const fn time(&self) -> f32 {
        match self.current {
            Some(current) => current.time,
            None => 0.0,
        }
    }

    pub(super) fn clips(&self) -> impl Iterator<Item = Playing> + '_ {
        let modes = self.database.clips().iter();
        modes.map(|(clip, mode)| Playing {
            clip: *clip,
            mode: *mode,
        })
    }

    /// Forgets what it has played and goes on from a motion that something else has shown.
    pub(super) fn take_over(&mut self, now: &LocalPose, before: &LocalPose, dt: f32, was: Travel) {
        self.current = None;
        self.shown[0].copy_from(now);
        self.shown[1].copy_from(before);
        self.dt = dt;
        self.travel = was;
        self.blender.reset();
        self.root_blend = RootBlend::Done;
        let velocity = was.shift / dt.max(1e-4);
        self.predictor.velocity = Vec2::new(velocity.x, velocity.z);
        self.predictor.acceleration = Vec2::ZERO;
        self.predictor.yaw_velocity = 0.0;
    }

    /// Moves on by `dt` seconds and writes the pose reached into `out`.
    pub(super) fn advance(
        &mut self,
        dt: f32,
        stage: Stage<'_>,
        scratch: &mut LocalPose,
        out: &mut LocalPose,
    ) -> Option<(Played, Travel)> {
        self.predict(dt, stage);
        self.until_search -= dt;
        let ended = self.current.is_some_and(|c| {
            let length = stage.clips.get(c.playing.clip).map_or(0.0, |c| c.duration);
            c.playing.mode == LoopMode::Once && c.time >= length
        });
        if self.current.is_none() || ended || self.until_search <= 0.0 {
            self.until_search = self.search_seconds;
            self.search(stage, scratch);
        }
        let current = self.current.as_mut()?;
        let playing = current.playing;
        let clip = stage.clips.get(playing.clip)?;
        let from = current.time;
        current.time = clip.map_time(from + dt, playing.mode);
        let to = current.time;
        let seconds = match playing.mode {
            LoopMode::Once => to - from,
            LoopMode::Loop | LoopMode::PingPong => dt,
        };
        let travel = sample(clip, [from, to], playing.mode, seconds, stage, out);
        let travel = self.root_blend.apply(dt, travel);
        self.blender.update_and_apply(dt, out);
        if dt > 0.0 {
            self.shown.swap(0, 1);
            self.shown[0].copy_from(out);
            self.dt = dt;
            self.travel = travel;
        }
        let what = playing;
        Some((Played { what, from, to }, travel))
    }

    /// Moves the wanted path on. It is relative to where the character is heading.
    fn predict(&mut self, dt: f32, stage: Stage<'_>) {
        let path = &mut self.predictor;
        path.step(dt, stage.params.velocity(), stage.params.facing);
        let back = Vec2::from_angle(path.facing_yaw);
        path.velocity = back.rotate(path.velocity);
        path.acceleration = back.rotate(path.acceleration);
        path.facing_yaw = 0.0;
        path.position = Vec2::ZERO;
    }

    /// Looks for the best frame and jumps there if that is not where it is anyway.
    fn search(&mut self, stage: Stage<'_>, scratch: &mut LocalPose) {
        for (model, pose) in self.models.iter_mut().zip(&self.shown) {
            model.compute_from(stage.rig, pose);
        }
        let [now, before] = &self.models;
        let mut query = MotionQuery::from_poses_and_predictor(
            &self.database,
            stage.rig,
            before,
            now,
            self.dt,
            &self.predictor,
            stage.params.velocity(),
            stage.params.facing,
        );
        let frame = self
            .current
            .and_then(|c| self.database.frame_at(c.playing.clip, c.time));
        if let Some(frame) = frame {
            query = query.with_current_frame(frame);
        }
        let Some(best) = self.database.search(&query) else {
            return;
        };
        let next = Cursor {
            playing: Playing {
                clip: best.clip_index,
                mode: self.database.clip_mode(best.clip_index),
            },
            time: best.time,
        };
        let Some(clip) = stage.clips.get(next.playing.clip) else {
            return;
        };
        if let Some(current) = self.current {
            let mut gap = (next.time - current.time).abs();
            if next.playing.mode == LoopMode::Loop {
                gap = gap.min(clip.duration - gap);
            }
            if next.playing == current.playing && gap < SMALLEST_JUMP {
                return;
            }
            clip.sample_into(stage.rig, next.time, next.playing.mode, scratch);
            if let Some(root) = stage.root_motion {
                scratch.lock_root_motion_bone(stage.rig, root);
            }
            let [now, before] = &self.shown;
            self.blender.start_adaptive(
                PoseMotion::since(now, before, self.dt),
                PoseMotion::still(scratch),
                BLEND.0,
                BLEND.1,
            );
            self.root_blend = RootBlend::Fade {
                velocity: self.travel.scaled(1.0 / self.dt.max(1e-4)),
                elapsed: 0.0,
                duration: self.blender.duration(),
            };
        }
        self.current = Some(next);
    }
}
