//! Movement of the root bone over a clip.

use relic_core::{LoopMode, Transform};

use super::PoseClip;
use crate::pose::{LocalPose, RootMotionDelta, RootMotionMode};
use crate::rig::Rig;

impl PoseClip {
    /// Evaluates `cur_time` into `out`, locks the root-motion bone in `out`, and returns how the
    /// root has moved since `prev_time`; see [`Self::root_motion_between`] (`0` allocations).
    pub fn sample_with_root_motion(
        &self,
        rig: &Rig,
        prev_time: f32,
        cur_time: f32,
        loop_mode: LoopMode,
        mode: RootMotionMode,
        out: &mut LocalPose,
    ) -> RootMotionDelta {
        self.sample_into(rig, cur_time, loop_mode, out);
        out.lock_root_motion_bone(rig, mode);
        self.root_motion_between(rig, prev_time, cur_time, loop_mode, mode)
    }

    /// Movement of the root-motion bone from `prev_time` to `cur_time`.
    ///
    /// In a clip that loops, both pre-wrapped cursors (`0 <= cur_time < prev_time <= duration`)
    /// and monotonically advancing cursors (`cur_time > prev_time`, crossing one or multiple loop
    /// boundaries) accumulate seamlessly without backward snaps.
    pub fn root_motion_between(
        &self,
        rig: &Rig,
        prev_time: f32,
        cur_time: f32,
        loop_mode: LoopMode,
        mode: RootMotionMode,
    ) -> RootMotionDelta {
        if !prev_time.is_finite() || !cur_time.is_finite() {
            return RootMotionDelta::IDENTITY;
        }
        let Some(root) = rig.root_motion_bone() else {
            return RootMotionDelta::IDENTITY;
        };
        let between = |from: f32, to: f32| {
            let [from, to] = [from, to].map(|time| self.bone_at(rig, root, time));
            RootMotionDelta::extract_between(from, to, mode)
        };
        if loop_mode == LoopMode::Loop && self.duration > 1e-6 {
            if prev_time >= 0.0
                && prev_time <= self.duration
                && cur_time >= 0.0
                && cur_time < prev_time
            {
                return between(prev_time, self.duration).then(between(0.0, cur_time));
            }
            if cur_time > prev_time {
                let span = cur_time - prev_time;
                let p = prev_time.rem_euclid(self.duration);
                if p + span < self.duration {
                    return between(p, p + span);
                }
                let mut delta = between(p, self.duration);
                let remaining = (p + span) - self.duration;
                let full_loops = (remaining / self.duration).floor() as usize;
                if full_loops > 0 {
                    let full_cycle = between(0.0, self.duration);
                    for _ in 0..full_loops {
                        delta = delta.then(full_cycle);
                    }
                }
                let tail = remaining - (full_loops as f32) * self.duration;
                if tail > 1e-8 {
                    delta = delta.then(between(0.0, tail));
                }
                return delta;
            }
        }
        between(
            self.map_time(prev_time, loop_mode),
            self.map_time(cur_time, loop_mode),
        )
    }

    /// Transform of one bone at a time inside of the clip.
    fn bone_at(&self, rig: &Rig, bone: usize, time: f32) -> Transform {
        let mut out = rig.bind_transform(bone);
        if let Some(track) = self.tracks.iter().find(|t| t.bone == bone) {
            out.position = track.sample_translation(time).unwrap_or(out.position);
            out.rotation = track.sample_rotation(time).unwrap_or(out.rotation);
        }
        out
    }
}
