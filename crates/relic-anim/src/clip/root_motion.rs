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
    /// In a clip that loops, a `cur_time` before `prev_time` means that the end has been passed.
    pub fn root_motion_between(
        &self,
        rig: &Rig,
        prev_time: f32,
        cur_time: f32,
        loop_mode: LoopMode,
        mode: RootMotionMode,
    ) -> RootMotionDelta {
        let Some(root) = rig.root_motion_bone() else {
            return RootMotionDelta::IDENTITY;
        };
        let between = |from: f32, to: f32| {
            let [from, to] = [from, to].map(|time| self.bone_at(rig, root, time));
            RootMotionDelta::extract_between(from, to, mode)
        };
        if loop_mode == LoopMode::Loop && self.duration > 1e-6 {
            let [from, to] = [prev_time, cur_time].map(|t| t.rem_euclid(self.duration));
            let passed_end = if cur_time > prev_time {
                cur_time - prev_time >= self.duration - 1e-6 || to < from
            } else {
                cur_time >= 0.0 && prev_time <= self.duration && cur_time < prev_time
            };
            if passed_end {
                return between(from, self.duration).then(between(0.0, to));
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
