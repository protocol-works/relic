//! Rig-indexed [`PoseClip`], [`BoneTrack`], deterministic wrap-safe [`AnimEvent`] timeline
//! firing, and conversion from [`relic_core::AnimationClip`].

use std::collections::HashMap;

use glam::{Quat, Vec3, Vec4};
use relic_core::{
    AnimationClip, Interpolation, LoopMode, NodeId, Skeleton, TrackTarget, TrackValues,
};

use crate::math::{quat_slerp_shortest, safe_normalize_quat};
use crate::pose::{LocalPose, RootMotionDelta, RootMotionMode};
use crate::rig::Rig;

/// Deterministic timeline marker fired when clip playback crosses [`Self::time`].
#[derive(Clone, Debug, PartialEq)]
pub struct AnimEvent {
    /// Timestamp in seconds within `[0.0, clip.duration]`.
    pub time: f32,
    /// Event identifier (such as `"footstep_l"`, `"footstep_r"`, or `"release_arrow"`).
    pub name: String,
    /// Optional application-defined integer tag.
    pub payload: u32,
}

impl AnimEvent {
    /// Creates a timeline event at `time` seconds (`>= 0.0`) with `payload = 0`.
    pub fn new(time: f32, name: impl Into<String>) -> Self {
        Self {
            time: if time.is_finite() { time.max(0.0) } else { 0.0 },
            name: name.into(),
            payload: 0,
        }
    }

    /// Attaches an integer payload to this event.
    #[must_use]
    pub const fn with_payload(mut self, payload: u32) -> Self {
        self.payload = payload;
        self
    }
}

/// Keyframe channels driving a single bone in a [`Rig`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BoneTrack {
    /// Target bone index in [`Rig`].
    pub bone: usize,
    /// Interpolation mode for translation keys.
    pub translation_interp: Interpolation,
    /// Monotonically non-decreasing translation timestamps.
    pub translation_times: Vec<f32>,
    /// Translation keyframe values (`3 * len(times)` for [`Interpolation::CubicSpline`]).
    pub translations: Vec<Vec3>,
    /// Interpolation mode for rotation keys.
    pub rotation_interp: Interpolation,
    /// Monotonically non-decreasing rotation timestamps.
    pub rotation_times: Vec<f32>,
    /// Rotation keyframe values (`3 * len(times)` for [`Interpolation::CubicSpline`]).
    pub rotations: Vec<Quat>,
    /// Interpolation mode for scale keys.
    pub scale_interp: Interpolation,
    /// Monotonically non-decreasing scale timestamps.
    pub scale_times: Vec<f32>,
    /// Scale keyframe values (`3 * len(times)` for [`Interpolation::CubicSpline`]).
    pub scales: Vec<Vec3>,
}

impl BoneTrack {
    /// Creates an empty track targeting `bone`.
    pub fn new(bone: usize) -> Self {
        Self {
            bone,
            ..Self::default()
        }
    }

    /// Populates linear translation keyframes.
    #[must_use]
    pub fn with_translations(mut self, times: Vec<f32>, values: Vec<Vec3>) -> Self {
        self.translation_interp = Interpolation::Linear;
        self.translation_times = times;
        self.translations = values;
        self
    }

    /// Populates linear shortest-arc `slerp` rotation keyframes.
    #[must_use]
    pub fn with_rotations(mut self, times: Vec<f32>, values: Vec<Quat>) -> Self {
        self.rotation_interp = Interpolation::Linear;
        self.rotation_times = times;
        self.rotations = values;
        self
    }

    /// Populates linear scale keyframes.
    #[must_use]
    pub fn with_scales(mut self, times: Vec<f32>, values: Vec<Vec3>) -> Self {
        self.scale_interp = Interpolation::Linear;
        self.scale_times = times;
        self.scales = values;
        self
    }

    /// Maximum finite keyframe timestamp across all channels in this track.
    pub fn duration(&self) -> f32 {
        max_finite_time(&self.translation_times)
            .max(max_finite_time(&self.rotation_times))
            .max(max_finite_time(&self.scale_times))
    }

    /// Samples the translation channel at `time` (`None` if unanimated).
    #[inline]
    pub fn sample_translation(&self, time: f32) -> Option<Vec3> {
        sample_vec3_channel(
            self.translation_interp,
            &self.translation_times,
            &self.translations,
            time,
        )
    }

    /// Samples the rotation channel at `time` (`None` if unanimated).
    #[inline]
    pub fn sample_rotation(&self, time: f32) -> Option<Quat> {
        sample_quat_channel(
            self.rotation_interp,
            &self.rotation_times,
            &self.rotations,
            time,
        )
    }

    /// Samples the scale channel at `time` (`None` if unanimated).
    #[inline]
    pub fn sample_scale(&self, time: f32) -> Option<Vec3> {
        sample_vec3_channel(self.scale_interp, &self.scale_times, &self.scales, time)
    }
}

/// Rig-indexed skeletal animation clip with deterministic wrap-safe [`AnimEvent`] firing.
#[derive(Clone, Debug, PartialEq)]
pub struct PoseClip {
    /// Clip name (such as `"Idle"`, `"Walk"`, or `"Run"`).
    pub name: String,
    /// Total clip duration in seconds (`>= 0.0`).
    pub duration: f32,
    tracks: Vec<BoneTrack>,
    events: Vec<AnimEvent>,
}

impl PoseClip {
    /// Creates a new clip with `name` and explicit `duration` (`>= 0.0`).
    pub fn new(name: impl Into<String>, duration: f32) -> Self {
        Self {
            name: name.into(),
            duration: if duration.is_finite() {
                duration.max(0.0)
            } else {
                0.0
            },
            tracks: Vec::new(),
            events: Vec::new(),
        }
    }

    /// Creates a clip from `tracks`, inferring [`Self::duration`] from the maximum keyframe time.
    pub fn from_tracks(name: impl Into<String>, mut tracks: Vec<BoneTrack>) -> Self {
        tracks.sort_by_key(|t| t.bone);
        let duration = tracks
            .iter()
            .map(BoneTrack::duration)
            .fold(0.0_f32, f32::max);
        Self {
            name: name.into(),
            duration,
            tracks,
            events: Vec::new(),
        }
    }

    /// Bridges a scene-node [`relic_core::AnimationClip`] into a rig-indexed [`PoseClip`] using
    /// `skeleton` and `rig`.
    pub fn from_animation_clip(clip: &AnimationClip, skeleton: &Skeleton, rig: &Rig) -> Self {
        let joint_count = skeleton.joint_count();
        let mut node_to_bone: HashMap<NodeId, usize> = HashMap::with_capacity(joint_count);
        for (j, &nid) in skeleton.joints.iter().take(joint_count).enumerate() {
            if let Some(bone) = rig.bone_for_skeleton_joint(j) {
                node_to_bone.insert(nid, bone);
            }
        }
        Self::from_animation_clip_with_map(clip, |nid| node_to_bone.get(&nid).copied())
    }

    /// Bridges a [`relic_core::AnimationClip`] into a [`PoseClip`] using a custom `NodeId -> bone`
    /// mapping closure.
    pub fn from_animation_clip_with_map(
        clip: &AnimationClip,
        mut map_node: impl FnMut(NodeId) -> Option<usize>,
    ) -> Self {
        let mut by_bone: HashMap<usize, BoneTrack> = HashMap::new();
        for track in &clip.tracks {
            let Some(bone) = map_node(track.target.node()) else {
                continue;
            };
            let entry = by_bone.entry(bone).or_insert_with(|| BoneTrack::new(bone));
            match (&track.target, &track.values) {
                (TrackTarget::Translation(_), TrackValues::Vec3(vals)) => {
                    entry.translation_interp = track.interpolation;
                    entry.translation_times.clone_from(&track.times);
                    entry.translations.clone_from(vals);
                }
                (TrackTarget::Rotation(_), TrackValues::Quat(vals)) => {
                    entry.rotation_interp = track.interpolation;
                    entry.rotation_times.clone_from(&track.times);
                    entry.rotations.clone_from(vals);
                }
                (TrackTarget::Scale(_), TrackValues::Vec3(vals)) => {
                    entry.scale_interp = track.interpolation;
                    entry.scale_times.clone_from(&track.times);
                    entry.scales.clone_from(vals);
                }
                _ => {}
            }
        }
        let mut tracks: Vec<BoneTrack> = by_bone.into_values().collect();
        tracks.sort_by_key(|t| t.bone);
        let inferred = tracks
            .iter()
            .map(BoneTrack::duration)
            .fold(0.0_f32, f32::max);
        let duration = if clip.duration.is_finite() && clip.duration > 0.0 {
            clip.duration.max(inferred)
        } else {
            inferred
        };
        Self {
            name: clip.name.clone(),
            duration,
            tracks,
            events: Vec::new(),
        }
    }

    /// Overrides clip duration (`>= 0.0`).
    #[must_use]
    pub fn with_duration(mut self, duration: f32) -> Self {
        if duration.is_finite() {
            self.duration = duration.max(0.0);
        }
        self
    }

    /// Appends or merges a [`BoneTrack`] (extending clip duration if needed).
    pub fn add_track(&mut self, track: BoneTrack) {
        self.duration = self.duration.max(track.duration());
        if let Some(existing) = self.tracks.iter_mut().find(|t| t.bone == track.bone) {
            if !track.translations.is_empty() {
                existing.translation_interp = track.translation_interp;
                existing.translation_times = track.translation_times;
                existing.translations = track.translations;
            }
            if !track.rotations.is_empty() {
                existing.rotation_interp = track.rotation_interp;
                existing.rotation_times = track.rotation_times;
                existing.rotations = track.rotations;
            }
            if !track.scales.is_empty() {
                existing.scale_interp = track.scale_interp;
                existing.scale_times = track.scale_times;
                existing.scales = track.scales;
            }
        } else {
            self.tracks.push(track);
            self.tracks.sort_by_key(|t| t.bone);
        }
    }

    /// Builder helper attaching a [`BoneTrack`].
    #[must_use]
    pub fn with_track(mut self, track: BoneTrack) -> Self {
        self.add_track(track);
        self
    }

    /// Inserts a timeline [`AnimEvent`], keeping [`Self::events`] stably sorted by timestamp.
    pub fn add_event(&mut self, event: AnimEvent) {
        self.events.push(event);
        self.events.sort_by(|a, b| a.time.total_cmp(&b.time));
    }

    /// Builder helper attaching an [`AnimEvent`].
    #[must_use]
    pub fn with_event(mut self, event: AnimEvent) -> Self {
        self.add_event(event);
        self
    }

    /// Registered bone tracks sorted by bone index.
    #[inline]
    pub fn tracks(&self) -> &[BoneTrack] {
        &self.tracks
    }

    /// Sorted timeline events attached to this clip.
    #[inline]
    pub fn events(&self) -> &[AnimEvent] {
        &self.events
    }

    /// Maps an arbitrary playback cursor `time` into `[0.0, duration]` according to `loop_mode`.
    #[inline]
    pub fn map_time(&self, time: f32, loop_mode: LoopMode) -> f32 {
        if !time.is_finite() || self.duration <= 1e-8 {
            return 0.0;
        }
        match loop_mode {
            LoopMode::Once => time.clamp(0.0, self.duration),
            LoopMode::Loop => time.rem_euclid(self.duration),
            LoopMode::PingPong => {
                let period = 2.0 * self.duration;
                let m = time.rem_euclid(period);
                if m <= self.duration { m } else { period - m }
            }
        }
    }

    /// Evaluates this clip at `time` under `loop_mode` into `out` (`0` allocations).
    ///
    /// Bones without tracks in this clip retain `rig`'s bind-pose local transform.
    pub fn sample_into(&self, rig: &Rig, time: f32, loop_mode: LoopMode, out: &mut LocalPose) {
        out.reset_to_bind(rig);
        let t = self.map_time(time, loop_mode);
        let tfs = out.transforms_mut();
        for track in &self.tracks {
            let Some(dst) = tfs.get_mut(track.bone) else {
                continue;
            };
            if let Some(pos) = track.sample_translation(t) {
                dst.position = pos;
            }
            if let Some(rot) = track.sample_rotation(t) {
                dst.rotation = rot;
            }
            if let Some(scale) = track.sample_scale(t) {
                dst.scale = scale;
            }
        }
    }

    /// Evaluates `cur_time` into `out`, locks the root-motion bone in `out`, and returns the
    /// wrap-safe [`RootMotionDelta`] accumulated between `prev_time` and `cur_time` (`0` allocations).
    pub fn sample_with_root_motion(
        &self,
        rig: &Rig,
        prev_time: f32,
        cur_time: f32,
        loop_mode: LoopMode,
        mode: RootMotionMode,
        scratch: &mut LocalPose,
        out: &mut LocalPose,
    ) -> RootMotionDelta {
        let Some(root_bone) = rig.root_motion_bone() else {
            self.sample_into(rig, cur_time, loop_mode, out);
            return RootMotionDelta::IDENTITY;
        };

        if loop_mode == LoopMode::Loop && self.duration > 1e-6 {
            let p_wrapped = prev_time.rem_euclid(self.duration);
            let c_wrapped = cur_time.rem_euclid(self.duration);
            let wrapped = (cur_time > prev_time && (cur_time - prev_time) >= self.duration - 1e-6)
                || (cur_time >= 0.0
                    && prev_time >= 0.0
                    && prev_time <= self.duration
                    && cur_time < prev_time)
                || (cur_time > prev_time && c_wrapped < p_wrapped);

            if wrapped {
                self.sample_into(rig, p_wrapped, LoopMode::Once, scratch);
                let tf_prev = scratch
                    .get(root_bone)
                    .copied()
                    .unwrap_or_else(|| rig.bind_transform(root_bone));

                self.sample_into(rig, self.duration, LoopMode::Once, scratch);
                let tf_end = scratch
                    .get(root_bone)
                    .copied()
                    .unwrap_or_else(|| rig.bind_transform(root_bone));

                self.sample_into(rig, 0.0, LoopMode::Once, scratch);
                let tf_start = scratch
                    .get(root_bone)
                    .copied()
                    .unwrap_or_else(|| rig.bind_transform(root_bone));

                self.sample_into(rig, c_wrapped, LoopMode::Once, out);
                let tf_cur = out
                    .get(root_bone)
                    .copied()
                    .unwrap_or_else(|| rig.bind_transform(root_bone));

                let d1 = RootMotionDelta::extract_between(tf_prev, tf_end, mode);
                let d2 = RootMotionDelta::extract_between(tf_start, tf_cur, mode);
                out.lock_root_motion_bone(rig, mode);
                return d1.then(d2);
            }
        }

        self.sample_into(rig, prev_time, loop_mode, scratch);
        let tf_prev = scratch
            .get(root_bone)
            .copied()
            .unwrap_or_else(|| rig.bind_transform(root_bone));
        self.sample_into(rig, cur_time, loop_mode, out);
        let tf_cur = out
            .get(root_bone)
            .copied()
            .unwrap_or_else(|| rig.bind_transform(root_bone));
        let delta = RootMotionDelta::extract_between(tf_prev, tf_cur, mode);
        out.lock_root_motion_bone(rig, mode);
        delta
    }

    /// Collects all [`AnimEvent`]s firing on the half-open playback window `[prev_t, cur_t)`
    /// into `out`, handling loop wrap-around (`prev_t > cur_t` or `cur_t > duration`) deterministically.
    ///
    /// Does not clear `out` before appending so callers can aggregate events across multiple steps.
    pub fn collect_events<'a>(
        &'a self,
        prev_t: f32,
        cur_t: f32,
        loop_mode: LoopMode,
        out: &mut Vec<&'a AnimEvent>,
    ) {
        if self.events.is_empty() || !prev_t.is_finite() || !cur_t.is_finite() {
            return;
        }
        if (cur_t - prev_t).abs() <= 1e-8 {
            return;
        }
        if self.duration <= 1e-8 {
            return;
        }

        match loop_mode {
            LoopMode::Once => {
                if cur_t < prev_t {
                    return;
                }
                let lo = prev_t.max(0.0);
                let hi = cur_t.min(self.duration);
                if lo >= self.duration {
                    return;
                }
                let include_end = prev_t < self.duration && cur_t >= self.duration;
                self.push_events_in_span(lo, hi, include_end, out);
            }
            LoopMode::Loop => {
                // Case 1: caller already wrapped cursor into `[0, duration)` (`0 <= cur_t < prev_t <= duration`).
                if prev_t >= 0.0 && prev_t <= self.duration && cur_t >= 0.0 && cur_t < prev_t {
                    self.push_events_in_span(prev_t, self.duration, true, out);
                    self.push_events_in_span(0.0, cur_t, false, out);
                    return;
                }
                if cur_t < prev_t {
                    return;
                }
                // Case 2: monotonic advancing `cur_t > prev_t` (may cross 0, 1, or N loop boundaries).
                let span = cur_t - prev_t;
                let p = prev_t.rem_euclid(self.duration);
                if p + span < self.duration {
                    self.push_events_in_span(p, p + span, false, out);
                } else {
                    self.push_events_in_span(p, self.duration, true, out);
                    let remaining = (p + span) - self.duration;
                    let full_loops = (remaining / self.duration).floor() as usize;
                    for _ in 0..full_loops {
                        self.push_events_in_span(0.0, self.duration, true, out);
                    }
                    let tail = remaining - (full_loops as f32) * self.duration;
                    if tail > 1e-8 {
                        self.push_events_in_span(0.0, tail, false, out);
                    }
                }
            }
            LoopMode::PingPong => {
                if cur_t > prev_t {
                    let lo = self.map_time(prev_t, LoopMode::PingPong);
                    let hi = self.map_time(cur_t, LoopMode::PingPong);
                    let (a, b) = if lo <= hi { (lo, hi) } else { (hi, lo) };
                    self.push_events_in_span(a, b, false, out);
                }
            }
        }
    }

    fn push_events_in_span<'a>(
        &'a self,
        lo: f32,
        hi: f32,
        include_hi: bool,
        out: &mut Vec<&'a AnimEvent>,
    ) {
        let start = self.events.partition_point(|e| e.time < lo);
        for ev in &self.events[start..] {
            if include_hi {
                if ev.time <= hi {
                    out.push(ev);
                } else {
                    break;
                }
            } else if ev.time < hi {
                out.push(ev);
            } else {
                break;
            }
        }
    }
}

#[derive(Clone, Copy)]
enum KeySegment {
    Clamped(usize),
    Span {
        i0: usize,
        i1: usize,
        dt: f32,
        t: f32,
    },
}

#[inline]
fn max_finite_time(times: &[f32]) -> f32 {
    times.iter().copied().fold(
        0.0_f32,
        |acc, t| if t.is_finite() { acc.max(t) } else { acc },
    )
}

#[inline]
fn locate_key_segment(times: &[f32], time: f32) -> Option<KeySegment> {
    if times.is_empty() || !time.is_finite() {
        return None;
    }
    if times.len() == 1 || time <= times[0] {
        return Some(KeySegment::Clamped(0));
    }
    let last = times.len() - 1;
    if time >= times[last] {
        return Some(KeySegment::Clamped(last));
    }
    let idx = times.partition_point(|&tk| tk <= time);
    let i0 = idx.saturating_sub(1);
    let i1 = idx.min(last);
    let dt = times[i1] - times[i0];
    if dt <= 1e-8 {
        Some(KeySegment::Clamped(i1))
    } else {
        let t = ((time - times[i0]) / dt).clamp(0.0, 1.0);
        Some(KeySegment::Span { i0, i1, dt, t })
    }
}

#[inline]
fn hermite_basis(dt: f32, t: f32) -> (f32, f32, f32, f32) {
    let t2 = t * t;
    let t3 = t2 * t;
    let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
    let h10 = (t3 - 2.0 * t2 + t) * dt;
    let h01 = -2.0 * t3 + 3.0 * t2;
    let h11 = (t3 - t2) * dt;
    (h00, h10, h01, h11)
}

fn sample_vec3_channel(
    interp: Interpolation,
    times: &[f32],
    vals: &[Vec3],
    time: f32,
) -> Option<Vec3> {
    let per_key = if interp == Interpolation::CubicSpline {
        3
    } else {
        1
    };
    let n = times.len().min(vals.len() / per_key);
    if n == 0 {
        return None;
    }
    match (interp, locate_key_segment(&times[..n], time)?) {
        (Interpolation::CubicSpline, KeySegment::Clamped(k)) => Some(vals[3 * k + 1]),
        (_, KeySegment::Clamped(k)) => Some(vals[k]),
        (Interpolation::Step, KeySegment::Span { i0, .. }) => Some(vals[i0]),
        (Interpolation::Linear, KeySegment::Span { i0, i1, t, .. }) => {
            Some(vals[i0].lerp(vals[i1], t))
        }
        (Interpolation::CubicSpline, KeySegment::Span { i0, i1, dt, t }) => {
            let (h00, h10, h01, h11) = hermite_basis(dt, t);
            Some(
                vals[3 * i0 + 1] * h00
                    + vals[3 * i0 + 2] * h10
                    + vals[3 * i1 + 1] * h01
                    + vals[3 * i1] * h11,
            )
        }
    }
}

fn sample_quat_channel(
    interp: Interpolation,
    times: &[f32],
    vals: &[Quat],
    time: f32,
) -> Option<Quat> {
    let per_key = if interp == Interpolation::CubicSpline {
        3
    } else {
        1
    };
    let n = times.len().min(vals.len() / per_key);
    if n == 0 {
        return None;
    }
    match (interp, locate_key_segment(&times[..n], time)?) {
        (Interpolation::CubicSpline, KeySegment::Clamped(k)) => {
            Some(safe_normalize_quat(vals[3 * k + 1]))
        }
        (_, KeySegment::Clamped(k)) => Some(safe_normalize_quat(vals[k])),
        (Interpolation::Step, KeySegment::Span { i0, .. }) => Some(safe_normalize_quat(vals[i0])),
        (Interpolation::Linear, KeySegment::Span { i0, i1, t, .. }) => {
            Some(quat_slerp_shortest(vals[i0], vals[i1], t))
        }
        (Interpolation::CubicSpline, KeySegment::Span { i0, i1, dt, t }) => {
            let v0 = Vec4::from(vals[3 * i0 + 1]);
            let m0 = Vec4::from(vals[3 * i0 + 2]);
            let mut m1 = Vec4::from(vals[3 * i1]);
            let mut v1 = Vec4::from(vals[3 * i1 + 1]);
            if v0.dot(v1) < 0.0 {
                v1 = -v1;
                m1 = -m1;
            }
            let (h00, h10, h01, h11) = hermite_basis(dt, t);
            let p = v0 * h00 + m0 * h10 + v1 * h01 + m1 * h11;
            Some(safe_normalize_quat(Quat::from_vec4(p)))
        }
    }
}
