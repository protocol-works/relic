//! Pose-to-pose [`ClipBuilder`] with [`Ease`] curves, automatic sagittal half-cycle mirroring,
//! Disney overlapping action (`.with_overlap`), and respiratory micro-motion (`.with_breathing`).

mod spline;

use std::f32::consts::TAU;

use glam::{Quat, Vec3};

use crate::clip::{AnimEvent, BoneTrack, PoseClip};
use crate::foot::{FootTarget, Leg};
use crate::humanoid::{HumanoidBone, HumanoidRig, Side};
use crate::pose::{LocalPose, ModelPose};
use crate::pose_builder::PoseBuilder;
use crate::rig::Rig;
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
    /// Minimum-jerk profile (`10 t^3 - 15 t^4 + 6 t^5`), the bell-shaped speed of a reaching hand.
    MinJerk,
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
            Self::MinJerk => t * t * t * (10.0 - 15.0 * t + 6.0 * t * t),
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

/// A stretch of the clip in which one foot stands still, in fractions of the duration.
#[derive(Clone, Copy, Debug)]
struct FootPlant {
    side: Side,
    from: f32,
    to: f32,
    /// Where the foot stands; `None` = where it is at `from`.
    spot: Option<(Vec3, f32)>,
}

impl FootPlant {
    /// Time over which the foot eases between the plant and the authored pose.
    const FADE: f32 = 0.05;

    fn weight(self, u: f32) -> f32 {
        let outside = (self.from - u).max(u - self.to).max(0.0);
        Ease::Smooth.eval(1.0 - outside / Self::FADE)
    }
}

/// Part of the clip in which only gravity moves the body up and down, in clip time `0..=1`.
#[derive(Clone, Copy, Debug)]
struct Flight {
    from: f32,
    to: f32,
}

impl Flight {
    /// Height at `u` of a body thrown so that it is at the heights `ends` at both ends.
    fn height(self, u: f32, ends: [f32; 2], duration: f32) -> f32 {
        const GRAVITY: f32 = 9.81;
        let time = (self.to - self.from) * duration;
        let s = (u - self.from) / (self.to - self.from);
        ends[0] + (ends[1] - ends[0]) * s + 0.5 * GRAVITY * time * time * s * (1.0 - s)
    }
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
    plants: Vec<FootPlant>,
    flights: Vec<Flight>,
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
            plants: Vec::new(),
            flights: Vec::new(),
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

    /// Keeps the foot of `side` where it is at `from` until `to` (fractions of the duration).
    ///
    /// The foot rests on the ground plane and the leg bends to follow the pelvis, whatever leg
    /// angles the keys give. A key that points the foot down lifts the heel over the ball.
    #[must_use]
    pub fn with_foot_plant(mut self, side: Side, from: f32, to: f32) -> Self {
        if from.is_finite() && to.is_finite() && to > from {
            self.plants.push(FootPlant {
                side,
                from,
                to,
                spot: None,
            });
        }
        self
    }

    /// Keeps both feet in place for the whole clip.
    #[must_use]
    pub fn with_planted_feet(self) -> Self {
        self.with_foot_plant(Side::Left, 0.0, 1.0)
            .with_foot_plant(Side::Right, 0.0, 1.0)
    }

    /// Lets the hips rise and fall under gravity between the normalized times `from` and `to`.
    ///
    /// The poses at both ends keep their height; those in between only shape the limbs. The apex
    /// follows from the duration, so choose that to match the height of the jump.
    #[must_use]
    pub fn with_flight(mut self, from: f32, to: f32) -> Self {
        let (from, to) = (from.clamp(0.0, 1.0), to.clamp(0.0, 1.0));
        if to > from {
            self.flights.push(Flight { from, to });
        }
        self
    }

    /// Keeps both feet flat where they are in `stance` between the normalized times `from` and `to`.
    ///
    /// For feet that stand where the keys do not put them, like when rising from a chair.
    #[must_use]
    pub fn with_foot_stance(mut self, stance: PoseBuilder<'_>, from: f32, to: f32) -> Self {
        let rig = self.humanoid.rig();
        let mut model = ModelPose::from_rig(rig);
        model.compute_from(rig, &stance.build_for(self.humanoid));
        for side in Side::ALL {
            if let Some(leg) = Leg::measure(self.humanoid, side) {
                self.plants.push(FootPlant {
                    side,
                    from,
                    to,
                    spot: Some(leg.spot(&model)),
                });
            }
        }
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

        let mut frames: Vec<LocalPose> = Vec::with_capacity(steps + 1);
        let mut scratch_pose = LocalPose::from_rig(rig);
        let mut model = ModelPose::from_rig(rig);
        let plants: Vec<_> = self
            .plants
            .iter()
            .filter_map(|&plant| {
                let leg = Leg::measure(self.humanoid, plant.side)?;
                if let Some(spot) = plant.spot {
                    return Some((plant, leg, spot));
                }
                self.eval_pose_at(
                    plant.from,
                    looping,
                    clamp,
                    &keys,
                    &tangents,
                    &mut scratch_pose,
                );
                model.compute_from(rig, &scratch_pose);
                Some((plant, leg, leg.spot(&model)))
            })
            .collect();
        let hips = self.humanoid.bone(HumanoidBone::Hips);
        let flights: Vec<_> = self
            .flights
            .iter()
            .filter_map(|&flight| {
                let ends = [flight.from, flight.to].map(|u| {
                    self.eval_pose_at(u, looping, clamp, &keys, &tangents, &mut scratch_pose);
                    hips.and_then(|b| scratch_pose.get(b))
                        .map(|tf| tf.position.y)
                });
                Some((flight, [ends[0]?, ends[1]?]))
            })
            .collect();

        for i in 0..=steps {
            let u = (i as f32) / (steps as f32);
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

            for &(flight, ends) in &flights {
                if (flight.from..=flight.to).contains(&u)
                    && let Some(slot) = hips.and_then(|b| pose.get_mut(b))
                {
                    slot.position.y = flight.height(u, ends, self.duration);
                }
            }

            if clamp {
                self.humanoid.clamp_pose_to_anatomy(&mut pose);
            }
            for &(plant, leg, spot) in &plants {
                // A stance given by the caller is flat; otherwise the keys may lift the heel.
                let flat = plant.spot.is_some();
                self.hold_foot(&mut pose, &mut model, plant.weight(u), &leg, spot, flat);
            }
            frames.push(pose);
        }

        let mut clip = clip_from_frames(rig, &self.name, self.duration, &frames);
        for &(u, ref ev_name, payload) in &self.events {
            clip.add_event(
                AnimEvent::new(u * self.duration, ev_name.clone()).with_payload(payload),
            );
        }
        clip
    }

    /// Moves the foot of `leg` towards standing at `spot` (point on the ground and heading).
    fn hold_foot(
        &self,
        pose: &mut LocalPose,
        model: &mut ModelPose,
        weight: f32,
        leg: &Leg,
        (ground, yaw): (Vec3, f32),
        flat: bool,
    ) {
        if weight <= 0.0 {
            return;
        }
        model.compute_from(self.humanoid.rig(), pose);
        let [_, free_ankle] = leg.joints(model);
        let free_turn = leg.foot_turn(model);
        // Small pitch comes from leg angles that do not quite add up, a large one is meant.
        const SLACK: f32 = 0.14;
        let pitch = if flat {
            0.0
        } else {
            ((free_turn * Vec3::Z).y.clamp(-1.0, 1.0).asin() + SLACK).min(0.0)
        };
        let (ankle, turn) = leg.roll(pitch, yaw);
        leg.solve(
            self.humanoid,
            pose,
            model,
            FootTarget {
                ankle: free_ankle.lerp(ground + ankle, weight),
                turn: free_turn.slerp(turn, weight),
                toe_bend: -pitch * weight,
            },
        );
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

/// Turns evenly spaced `frames` over `duration` seconds into a clip, dropping bones that never
/// leave the bind pose.
pub(crate) fn clip_from_frames(
    rig: &Rig,
    name: &str,
    duration: f32,
    frames: &[LocalPose],
) -> PoseClip {
    let bone_count = rig.bone_count();
    let last = frames.len().saturating_sub(1).max(1) as f32;
    let times: Vec<f32> = (0..frames.len())
        .map(|i| i as f32 / last * duration)
        .collect();
    let mut tracks = Vec::new();
    for b in 0..bone_count {
        let bind_tf = rig.bind_transform(b);
        let mut pos_varies = false;
        let mut rot_varies = false;
        for frame in frames {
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
    PoseClip::from_tracks(name, tracks).with_duration(duration)
}
