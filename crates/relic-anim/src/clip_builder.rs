//! Pose-to-pose [`ClipBuilder`] with [`Ease`] curves, automatic sagittal half-cycle mirroring,
//! Disney overlapping action (`.with_overlap`), and respiratory micro-motion (`.with_breathing`).

mod spline;

use std::f32::consts::TAU;

use glam::{Quat, Vec3};

use crate::clip::{AnimEvent, BoneTrack, PoseClip};
use crate::humanoid::{HumanoidBone, HumanoidRig};
use crate::pose::LocalPose;
use crate::pose_builder::PoseBuilder;
use spline::{
    POSE_CHANNEL_COUNT, RawKey, compute_steffen_tangents, eval_cubic_bezier, pack_pose_channels,
    sample_channels, unpack_pose_channels,
};

const DEFAULT_SAMPLE_FPS: f32 = 60.0;
const MIN_CLIP_SAMPLES: usize = 16;
const MAX_CLIP_SAMPLES: usize = 2400;

/// Normalized `[0.0, 1.0] -> R` segment easing function for [`ClipBuilder::key_eased`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Ease {
    /// Constant-rate linear interpolation (`f(t) = t`).
    Linear,
    /// Monotone `C^1` smooth cubic spline across adjacent keyframes (default).
    #[default]
    Smooth,
    /// Cubic ease-in (`t^3` — gentle departure, fast arrival).
    EaseIn,
    /// Cubic ease-out (`1 - (1 - t)^3` — brisk departure, cushioned settle).
    EaseOut,
    /// Disney anticipation wind-up (`~ -5.5%` dip before accelerating to `1.0`).
    Anticipate,
    /// Disney follow-through overshoot (`~ 105.5%` peak before settling cleanly to `1.0`).
    Overshoot,
    /// CSS / motion-design cubic Bezier `(x1, y1, x2, y2)` from `(0, 0)` to `(1, 1)`.
    CubicBezier(f32, f32, f32, f32),
}

impl Ease {
    /// Evaluates this easing curve at `t` (clamped to `0.0..=1.0`), guaranteeing `0.0 -> 0.0` and
    /// `1.0 -> 1.0`.
    pub fn eval(self, t: f32) -> f32 {
        if !t.is_finite() || t <= 0.0 {
            return 0.0;
        }
        if t >= 1.0 {
            return 1.0;
        }
        match self {
            Self::Linear => t,
            Self::Smooth => t * t * (3.0 - 2.0 * t),
            Self::EaseIn => t * t * t,
            Self::EaseOut => {
                let u = 1.0 - t;
                1.0 - u * u * u
            }
            Self::Anticipate => {
                const S: f32 = 1.20;
                (S + 1.0) * t * t * t - S * t * t
            }
            Self::Overshoot => {
                const S: f32 = 1.20;
                let u = t - 1.0;
                1.0 + (S + 1.0) * u * u * u + S * u * u
            }
            Self::CubicBezier(x1, y1, x2, y2) => eval_cubic_bezier(x1, y1, x2, y2, t),
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct BreathingSpec {
    chest_pitch_deg: f32,
    shoulder_lift_deg: f32,
    cycles_per_loop: f32,
}

/// High-level pose-to-pose [`PoseClip`] builder with easing, bilateral cycle mirroring,
/// overlapping action phase lag, breathing micro-motion, and timeline events.
#[derive(Clone, Debug)]
pub struct ClipBuilder<'a> {
    name: String,
    duration: f32,
    humanoid: &'a HumanoidRig,
    keys: Vec<RawKey>,
    overlaps: Vec<(HumanoidBone, f32)>,
    breathing: Option<BreathingSpec>,
    events: Vec<(f32, String, u32)>,
    mirror_half: bool,
    clamp_all: bool,
    sample_fps: f32,
}

impl<'a> ClipBuilder<'a> {
    /// Starts a new [`ClipBuilder`] with `name` and `duration` seconds bound to `humanoid`.
    pub fn new(name: impl Into<String>, duration: f32, humanoid: &'a HumanoidRig) -> Self {
        let safe_dur = if duration.is_finite() && duration > 1e-4 {
            duration
        } else {
            1.0
        };
        Self {
            name: name.into(),
            duration: safe_dur,
            humanoid,
            keys: Vec::new(),
            overlaps: Vec::new(),
            breathing: None,
            events: Vec::new(),
            mirror_half: false,
            clamp_all: false,
            sample_fps: DEFAULT_SAMPLE_FPS,
        }
    }

    /// Inserts a keyframe at `normalized_t` (`0.0..=1.0`) using default smooth spline interpolation.
    #[inline]
    #[must_use]
    pub fn key(self, normalized_t: f32, pose: PoseBuilder<'_>) -> Self {
        self.key_eased(normalized_t, Ease::Smooth, pose)
    }

    /// Inserts a keyframe at `normalized_t` (`0.0..=1.0`) using `ease` when arriving at this pose.
    #[must_use]
    pub fn key_eased(mut self, normalized_t: f32, ease: Ease, pose: PoseBuilder<'_>) -> Self {
        let t = if normalized_t.is_finite() {
            normalized_t.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let entry = RawKey {
            norm_t: t,
            ease,
            channels: pack_pose_channels(&pose),
            clamp_anatomy: pose.clamp_anatomy,
        };
        if let Some(existing) = self.keys.iter_mut().find(|k| (k.norm_t - t).abs() <= 1e-6) {
            *existing = entry;
        } else {
            self.keys.push(entry);
            self.keys.sort_by(|a, b| a.norm_t.total_cmp(&b.norm_t));
        }
        self
    }

    /// Mirrors keys authored in `[0.0, 0.5)` into `[0.5, 1.0)` via [`PoseBuilder::mirror_left_right`]
    /// and closes `1.0 == 0.0` seamlessly — halving authoring effort for cyclic bilateral gaits.
    #[inline]
    #[must_use]
    pub const fn mirror_second_half(mut self) -> Self {
        self.mirror_half = true;
        self
    }

    /// Adds Disney overlapping action / follow-through on `bone` by shifting its track phase by
    /// `phase_lag_norm` (`0.0..1.0` fraction of clip duration; positive values trail behind parent motion).
    #[must_use]
    pub fn with_overlap(mut self, bone: HumanoidBone, phase_lag_norm: f32) -> Self {
        if phase_lag_norm.is_finite() && phase_lag_norm.abs() > 1e-6 {
            if let Some(slot) = self.overlaps.iter_mut().find(|(b, _)| *b == bone) {
                slot.1 = phase_lag_norm;
            } else {
                self.overlaps.push((bone, phase_lag_norm));
            }
        }
        self
    }

    /// Adds subtle periodic respiratory motion (`chest_pitch_deg` across spine/chest and
    /// `shoulder_lift_deg` outward/upward shoulder rise) repeating `cycles_per_loop` times per clip.
    #[inline]
    #[must_use]
    pub const fn with_breathing(
        mut self,
        chest_pitch_deg: f32,
        shoulder_lift_deg: f32,
        cycles_per_loop: f32,
    ) -> Self {
        self.breathing = Some(BreathingSpec {
            chest_pitch_deg,
            shoulder_lift_deg,
            cycles_per_loop,
        });
        self
    }

    /// Attaches a timeline [`AnimEvent`] at `normalized_t` (`0.0..=1.0` of clip duration).
    #[inline]
    #[must_use]
    pub fn event(self, normalized_t: f32, name: impl Into<String>) -> Self {
        self.event_with_payload(normalized_t, name, 0)
    }

    /// Attaches a timeline [`AnimEvent`] with an integer `payload` at `normalized_t` (`0.0..=1.0`).
    #[must_use]
    pub fn event_with_payload(
        mut self,
        normalized_t: f32,
        name: impl Into<String>,
        payload: u32,
    ) -> Self {
        let u = if normalized_t.is_finite() {
            normalized_t.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.events.push((u, name.into(), payload));
        self
    }

    /// Enforces anatomical [`crate::JointLimits`] clamping across all sampled frames.
    #[inline]
    #[must_use]
    pub const fn clamped(mut self) -> Self {
        self.clamp_all = true;
        self
    }

    /// Overrides the baking sample rate in frames/second (default `60.0` Hz).
    #[inline]
    #[must_use]
    pub fn with_sample_fps(mut self, sample_fps: f32) -> Self {
        if sample_fps.is_finite() && sample_fps >= 8.0 {
            self.sample_fps = sample_fps;
        }
        self
    }

    /// Samples smooth periodic tracks with exact `t = 0 == t = duration` loop continuity.
    pub fn build_looping(&self) -> PoseClip {
        self.bake(true)
    }

    /// Samples smooth one-shot tracks clamped at `[0.0, duration]`.
    pub fn build_once(&self) -> PoseClip {
        self.bake(false)
    }

    fn expand_keys(&self, looping: bool) -> Vec<RawKey> {
        if self.keys.is_empty() {
            return vec![RawKey {
                norm_t: 0.0,
                ease: Ease::Smooth,
                channels: [0.0; POSE_CHANNEL_COUNT],
                clamp_anatomy: self.clamp_all,
            }];
        }

        let mut working = if self.mirror_half {
            let mut half: Vec<RawKey> = self
                .keys
                .iter()
                .copied()
                .filter(|k| k.norm_t < 0.5 - 1e-6)
                .collect();
            if half.is_empty() {
                half.push(RawKey {
                    norm_t: 0.0,
                    ..self.keys[0]
                });
            } else if half[0].norm_t > 1e-6 {
                half.insert(
                    0,
                    RawKey {
                        norm_t: 0.0,
                        ..half[0]
                    },
                );
            }
            let mirrored: Vec<RawKey> = half
                .iter()
                .map(|k| {
                    let mirrored_pose =
                        unpack_pose_channels(&k.channels, k.clamp_anatomy).mirror_left_right();
                    RawKey {
                        norm_t: (k.norm_t + 0.5).clamp(0.0, 1.0),
                        ease: k.ease,
                        channels: pack_pose_channels(&mirrored_pose),
                        clamp_anatomy: k.clamp_anatomy,
                    }
                })
                .collect();
            half.extend(mirrored);
            half
        } else {
            self.keys.clone()
        };

        working.sort_by(|a, b| a.norm_t.total_cmp(&b.norm_t));
        if looping
            && working.len() > 1
            && working[0].norm_t <= 1e-6
            && (working[working.len() - 1].norm_t - 1.0).abs() <= 1e-5
        {
            let end_ease = working[working.len() - 1].ease;
            working.pop();
            working[0].ease = end_ease;
        }
        working
    }

    fn bake(&self, looping: bool) -> PoseClip {
        let keys = self.expand_keys(looping);
        let clamp = self.clamp_all || keys.iter().any(|k| k.clamp_anatomy);
        let tangents = compute_steffen_tangents(&keys, looping);

        let steps = ((self.duration * self.sample_fps).ceil() as usize)
            .clamp(MIN_CLIP_SAMPLES, MAX_CLIP_SAMPLES);
        let rig = self.humanoid.rig();
        let bone_count = rig.bone_count();

        let mut times = Vec::with_capacity(steps + 1);
        let mut frames: Vec<LocalPose> = Vec::with_capacity(steps + 1);
        let mut scratch_pose = LocalPose::from_rig(rig);

        for i in 0..=steps {
            let u = (i as f32) / (steps as f32);
            times.push(u * self.duration);

            if looping && i == steps && !frames.is_empty() {
                frames.push(frames[0].clone());
                continue;
            }

            let mut pose = LocalPose::from_rig(rig);
            self.eval_pose_at(u, looping, clamp, &keys, &tangents, &mut pose);

            for &(hb, lag) in &self.overlaps {
                let u_lag = if looping {
                    (u - lag).rem_euclid(1.0)
                } else {
                    (u - lag).clamp(0.0, 1.0)
                };
                self.eval_pose_at(u_lag, looping, clamp, &keys, &tangents, &mut scratch_pose);
                if let Some(b) = self.humanoid.bone(hb)
                    && let Some(&tf) = scratch_pose.get(b)
                {
                    pose.set(b, tf);
                }
                if let Some(side) = hb.side()
                    && hb == HumanoidBone::forearm(side)
                {
                    let twist_hb = HumanoidBone::twist(side);
                    let has_explicit_twist = self.overlaps.iter().any(|(b, _)| *b == twist_hb);
                    if !has_explicit_twist
                        && let Some(tb) = self.humanoid.bone(twist_hb)
                        && let Some(&tf) = scratch_pose.get(tb)
                    {
                        pose.set(tb, tf);
                    }
                }
            }

            if clamp {
                self.humanoid.clamp_pose_to_anatomy(&mut pose);
            }
            frames.push(pose);
        }

        let mut tracks = Vec::new();
        for b in 0..bone_count {
            let bind_tf = rig.bind_transform(b);
            let mut pos_varies = false;
            let mut rot_varies = false;
            for frame in &frames {
                if let Some(tf) = frame.get(b) {
                    pos_varies |= tf.position.distance_squared(bind_tf.position) > 1e-10;
                    rot_varies |= tf.rotation.dot(bind_tf.rotation).abs() < 1.0 - 1e-7;
                }
            }
            if !pos_varies && !rot_varies {
                continue;
            }
            let mut track = BoneTrack::new(b);
            if pos_varies {
                let vals: Vec<Vec3> = frames
                    .iter()
                    .map(|f| f.get(b).map_or(bind_tf.position, |tf| tf.position))
                    .collect();
                track = track.with_translations(times.clone(), vals);
            }
            if rot_varies {
                let vals: Vec<Quat> = frames
                    .iter()
                    .map(|f| f.get(b).map_or(bind_tf.rotation, |tf| tf.rotation))
                    .collect();
                track = track.with_rotations(times.clone(), vals);
            }
            tracks.push(track);
        }

        let mut clip = PoseClip::from_tracks(&self.name, tracks).with_duration(self.duration);
        for &(u, ref ev_name, payload) in &self.events {
            clip.add_event(
                AnimEvent::new(u * self.duration, ev_name.clone()).with_payload(payload),
            );
        }
        clip
    }

    fn eval_pose_at(
        &self,
        u: f32,
        looping: bool,
        clamp: bool,
        keys: &[RawKey],
        tangents: &[[f32; POSE_CHANNEL_COUNT]],
        out: &mut LocalPose,
    ) {
        let mut ch = sample_channels(u, looping, keys, tangents);
        if let Some(br) = self.breathing {
            let cycles = if looping {
                if br.cycles_per_loop.abs() <= 1e-4 {
                    0.0
                } else {
                    br.cycles_per_loop.round().max(1.0)
                }
            } else {
                br.cycles_per_loop.max(0.0)
            };
            if cycles > 0.0 {
                let wave = (u * TAU * cycles).sin();
                ch[6] += wave * br.chest_pitch_deg;
                ch[21] += (0.5 + 0.5 * wave) * br.shoulder_lift_deg;
                ch[26] += (0.5 + 0.5 * wave) * br.shoulder_lift_deg;
            }
        }
        unpack_pose_channels(&ch, clamp).write_into(self.humanoid, out);
    }
}
