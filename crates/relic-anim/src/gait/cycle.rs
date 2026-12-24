//! Walking and running as one speed-dependent cycle ([`GaitCycle`]).
//!
//! The cycle starts from what the ground allows: a foot in stance stays where it landed, so it
//! moves backwards below the pelvis at exactly the travel speed while it rolls from heel to toe.
//! The pelvis and trunk follow the usual determinants of gait, and the legs are solved to connect
//! the two. Stride length and stance share scale with speed over the square root of leg length
//! (dynamic similarity), so short and tall characters both move naturally.

use std::f32::consts::{PI, TAU};

use glam::Vec3;
use relic_core::math::smoothstep;

use super::curve::{Curve, hermite};
use super::{FOOT_PLANTS, GaitParams};
use crate::clip::{AnimEvent, PoseClip};
use crate::clip_builder::clip_from_frames;
use crate::foot::{FootTarget, Leg};
use crate::hand_pose::HandPose;
use crate::humanoid::{HumanoidRig, Side};
use crate::pose::ModelPose;
use crate::pose_builder::{ArmPose, PoseBuilder};

const GRAVITY: f32 = 9.81;
const SAMPLE_FPS: f32 = 60.0;
/// Speed over `sqrt(g * leg length)` at which people switch from walking to running.
const WALK_RUN_TRANSITION: f32 = 0.70;

/// Whether one foot is always on the ground.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GaitKind {
    /// Both feet touch the ground between steps.
    Walk,
    /// Both feet leave the ground between steps.
    Run,
}

/// Timing of a gait cycle: how fast, how long and how often a character steps.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GaitCycle {
    /// Walking or running.
    pub kind: GaitKind,
    /// Ground speed in meters per second at which the feet of the clip do not slide.
    pub speed: f32,
    /// Distance covered by one cycle (two steps) in meters.
    pub stride_length: f32,
    /// Duration of one cycle in seconds.
    pub duration: f32,
    /// Share of the cycle that each foot spends on the ground.
    pub duty_factor: f32,
}

impl GaitCycle {
    /// Plans the cycle of `humanoid` for `params`.
    ///
    /// Speed, stride and duration depend on each other. A speed given in `params` wins; without
    /// one, a comfortable speed for the leg length is used, scaled by the stride and duration that
    /// `params` ask for.
    pub fn plan(humanoid: &HumanoidRig, kind: GaitKind, params: &GaitParams) -> Self {
        let leg = Leg::measure(humanoid, Side::Left)
            .or_else(|| Leg::measure(humanoid, Side::Right))
            .map_or(0.86, |leg| leg.length + leg.ankle.y);
        let unit = (GRAVITY * leg).sqrt();
        let (comfortable, range) = match kind {
            GaitKind::Walk => (0.44, 0.06..=0.95),
            GaitKind::Run => (1.02, 0.55..=3.2),
        };
        let stride_scale = finite(params.stride_scale, 1.0).clamp(0.35, 1.6);
        // Alexander's relation between stride and Froude number.
        let natural_stride = |v: f32| 2.4 * leg * (v * v).powf(0.3) * stride_scale;
        let duration = params
            .cycle_duration
            .filter(|d| d.is_finite())
            .map(|d| d.clamp(0.28, 4.0));

        let relative = |speed: f32| (speed / unit).clamp(*range.start(), *range.end());
        let (v, stride) = match (params.speed.filter(|s| s.is_finite() && *s > 0.0), duration) {
            (Some(speed), Some(duration)) => {
                let v = relative(speed);
                (v, v * unit * duration)
            }
            (Some(speed), None) => {
                let v = relative(speed);
                (v, natural_stride(v))
            }
            (None, Some(duration)) => {
                let stride = natural_stride(comfortable);
                (relative(stride / duration), stride)
            }
            (None, None) => (
                relative(comfortable * unit * stride_scale),
                natural_stride(comfortable),
            ),
        };
        let speed = v * unit;
        let duty_factor = match kind {
            GaitKind::Walk => (0.665 - 0.10 * v).clamp(0.53, 0.68),
            // Contact gets shorter with speed, but levels off in a sprint.
            GaitKind::Run => 0.20 + 0.33 * (-0.80 * v).exp(),
        };
        Self {
            kind,
            speed,
            stride_length: stride,
            duration: stride / speed,
            duty_factor,
        }
    }

    /// Whether people of this leg length would walk rather than run at `speed`.
    pub fn natural_kind(humanoid: &HumanoidRig, speed: f32) -> GaitKind {
        let leg = Leg::measure(humanoid, Side::Left).map_or(0.86, |leg| leg.length + leg.ankle.y);
        if speed <= WALK_RUN_TRANSITION * (GRAVITY * leg).sqrt() {
            GaitKind::Walk
        } else {
            GaitKind::Run
        }
    }
}

/// Path of one foot over the cycle, starting with its heel strike.
struct FootPath {
    leg: Leg,
    pitch: Curve,
    duty: f32,
    stride: f32,
    /// Ankle in front of the hips at heel strike.
    reach: f32,
    /// Extra height in mid-swing.
    lift: f32,
    /// Sideways distance of the ankle from the midline, signed.
    track: f32,
    yaw: f32,
    /// Shares of the ground speed that shape the whole swing, at push-off and at strike.
    carry: [f32; 2],
}

impl FootPath {
    fn new(leg: Leg, cycle: &GaitCycle, params: &GaitParams, outward: f32) -> Self {
        let d = cycle.duty_factor;
        let swing = 1.0 - d;
        // Reference: a walk of 1.3 m/s or a run of 3 m/s with an adult leg.
        let vigor = (cycle.stride_length / leg.length.max(1e-3)).min(4.5);
        let (pitch, lift, center) = match cycle.kind {
            GaitKind::Walk => {
                let k = (vigor / 1.6).clamp(0.3, 1.25);
                let (strike, push) = (18.0 * k, 34.0 + 24.0 * k);
                let keys = [
                    [0.0, strike],
                    [0.14 * d, 0.0],
                    [0.60 * d, 0.0],
                    [0.83 * d, -0.26 * push],
                    [d, -push],
                    [d + 0.10 * swing, -1.10 * push],
                    [d + 0.52 * swing, -10.0],
                    [d + 0.86 * swing, 1.06 * strike],
                ];
                (keys, 0.012 + 0.018 * k, 0.465)
            }
            GaitKind::Run => {
                let k = (vigor / 2.6).clamp(0.5, 1.5);
                // The shorter the contact, the earlier the heel lifts.
                let early = smoothstep(0.34, 0.25, d);
                let keys = [
                    [0.0, 7.0],
                    [0.16 * d, 0.0],
                    [(0.46 - 0.14 * early) * d, 0.0],
                    [0.74 * d, -24.0 - 10.0 * early],
                    [d, -(48.0 + 12.0 * k)],
                    [d + 0.28 * swing, -(66.0 + 30.0 * k)],
                    [d + 0.62 * swing, -38.0],
                    [d + 0.90 * swing, 7.0],
                ];
                // The runner lands closer to below the body than it pushes off behind it.
                (keys, 0.09 + 0.13 * k, 0.38)
            }
        };
        let width = match cycle.kind {
            GaitKind::Walk => 0.055,
            GaitKind::Run => 0.022,
        };
        let scale = leg.length / 0.80;
        let hip = leg.ankle.x.abs();
        let track = (hip * 0.15 + width * scale * 0.85) * finite(params.step_width_scale, 1.0);
        Self {
            pitch: Curve::periodic(&pitch.map(|[u, deg]| [u, deg.to_radians()])),
            duty: d,
            stride: cycle.stride_length,
            reach: cycle.stride_length * d * center - 0.5 * (leg.ball.z - leg.heel),
            lift: lift * scale * finite(params.bounce_scale, 1.0).clamp(0.4, 1.6),
            track: outward * track.clamp(0.0, 0.3),
            yaw: outward * 5.0_f32.to_radians(),
            carry: match cycle.kind {
                GaitKind::Walk => [0.6, 0.35],
                GaitKind::Run => [0.25, 0.2],
            },
            leg,
        }
    }

    /// Foot at `u` of its own cycle, relative to the point below the hips.
    fn at(&self, u: f32) -> FootTarget {
        let u = u.rem_euclid(1.0);
        let pitch = self.pitch.at(u);
        let (_, turn) = self.leg.roll(pitch, self.yaw);
        let ankle = if u <= self.duty {
            self.stance(u)
        } else {
            self.swing((u - self.duty) / (1.0 - self.duty))
        };
        // On the ground the toes stay flat below the lifted heel; in the air they relax.
        let since_push = (u - self.duty).max(0.0) / (1.0 - self.duty);
        let on_toes = (-pitch).clamp(0.0, 0.95) * smoothstep(0.42, 0.0, since_push);
        let cocked = 0.16
            * smoothstep(0.70, 0.95, since_push)
            * (1.0 - smoothstep(0.0, 0.08, u) * f32::from(u <= self.duty));
        FootTarget {
            ankle,
            turn,
            toe_bend: on_toes + cocked,
        }
    }

    fn stance(&self, u: f32) -> Vec3 {
        let (ankle, _) = self.leg.roll(self.pitch.at(u), self.yaw);
        Vec3::new(self.track, 0.0, self.reach - self.stride * u) + ankle
    }

    fn swing(&self, t: f32) -> Vec3 {
        const E: f32 = 2e-3;
        let span = 1.0 - self.duty;
        let off = self.stance(self.duty);
        let on = self.stance(0.0);
        let off_rate = (off - self.stance(self.duty - E)) * (span / E);
        let on_rate = (self.stance(E) - on) * (span / E);
        // A cubic with the full speed at both ends would overshoot far beyond the step, so most of
        // that speed fades within a short time after push-off and builds up shortly before strike.
        const FADE: f32 = 0.07;
        let fade = |t: f32| FADE * (1.0 - (-t / FADE).exp()) * smoothstep(0.7, 0.1, t);
        let [keep_off, keep_on] = self.carry;
        let path = hermite_vec(t, off, off_rate * keep_off, on, on_rate * keep_on)
            + off_rate * ((1.0 - keep_off) * fade(t))
            - on_rate * ((1.0 - keep_on) * fade(1.0 - t));
        // Rises early, while the knee folds.
        let bump = 3.6 * t.powf(1.35) * (1.0 - t).powf(1.9);
        let u = self.duty + t * span;
        let mut ankle = path + Vec3::Y * self.lift * bump;
        // Toes and heel clear the ground whatever the pitch.
        let pitch = self.pitch.at(u);
        let height = self.leg.ankle.y.max(0.0);
        let toe = 1.45 * self.leg.ball.z;
        let below = height * pitch.cos()
            + (toe * -pitch.sin())
                .max(self.leg.heel * pitch.sin())
                .max(0.0);
        let clear = below + 0.022 * self.leg.length * (PI * t).sin();
        let window = smoothstep(0.0, 0.30, t) * smoothstep(1.0, 0.85, t);
        ankle.y += softplus(clear - ankle.y, 0.02 * self.leg.length) * window;
        ankle
    }
}

/// Bakes the gait of `cycle` into a loop that starts with the strike of the left heel.
pub(super) fn build(humanoid: &HumanoidRig, cycle: &GaitCycle, params: &GaitParams) -> PoseClip {
    let rig = humanoid.rig();
    let trunk = Trunk::new(cycle, params);
    let feet: Vec<(f32, FootPath)> = [(Side::Left, 0.0), (Side::Right, 0.5)]
        .into_iter()
        .filter_map(|(side, start)| {
            let leg = Leg::measure(humanoid, side)?;
            let outward = match side {
                Side::Left => humanoid.left_x_sign(),
                Side::Right => humanoid.right_x_sign(),
            };
            Some((start, FootPath::new(leg, cycle, params, outward)))
        })
        .collect();

    let steps = ((cycle.duration * SAMPLE_FPS).ceil() as usize).clamp(16, 480);
    let mut frames = Vec::with_capacity(steps + 1);
    let mut models = Vec::with_capacity(steps);
    for i in 0..steps {
        let pose = trunk
            .pose(humanoid, i as f32 / steps as f32)
            .build_for(humanoid);
        let mut model = ModelPose::from_rig(rig);
        model.compute_from(rig, &pose);
        frames.push(pose);
        models.push(model);
    }

    // Lower the hips just enough for every foot to be in reach over the whole cycle.
    let mut drop = f32::MIN;
    for (i, model) in models.iter().enumerate() {
        for (start, foot) in &feet {
            let u = (i as f32 / steps as f32 - start).rem_euclid(1.0);
            let target = foot.at(u);
            let [hip, _] = foot.leg.joints(model);
            let far = (target.ankle - hip).with_y(0.0).length();
            // In the air a straight knee does no harm.
            let extension = if u <= foot.duty {
                trunk.extension
            } else {
                0.998
            };
            let most = extension * foot.leg.length;
            let rise = (most * most - far * far).max(0.0).sqrt();
            drop = drop.max(hip.y - target.ankle.y - rise);
        }
    }
    let crouch = finite(params.crouch, 0.0).clamp(0.0, 1.0);
    for (i, (pose, model)) in frames.iter_mut().zip(&mut models).enumerate() {
        if let Some((_, foot)) = feet.first()
            && let Some(hips) = humanoid.bone(crate::humanoid::HumanoidBone::Hips)
            && let Some(slot) = pose.get_mut(hips)
        {
            slot.position.y -= drop + 0.30 * crouch * foot.leg.length;
        }
        for (start, foot) in &feet {
            let target = foot.at(i as f32 / steps as f32 - start);
            foot.leg.solve(humanoid, pose, model, target);
        }
        humanoid.clamp_pose_to_anatomy(pose);
    }
    if let Some(first) = frames.first().cloned() {
        frames.push(first);
    }

    let name = match cycle.kind {
        GaitKind::Walk => "walk",
        GaitKind::Run => "run",
    };
    let mut clip = clip_from_frames(rig, name, cycle.duration, &frames);
    for (u, event) in [(0.02, FOOT_PLANTS[0]), (0.52, FOOT_PLANTS[1])] {
        clip.add_event(AnimEvent::new(u * cycle.duration, event));
    }
    clip.with_sync_markers(&FOOT_PLANTS)
        .with_travel(Vec3::Z * cycle.speed)
}

/// Motion of everything above the legs.
struct Trunk {
    kind: GaitKind,
    /// Stride relative to a comfortable one.
    k: f32,
    arms: f32,
    sway: f32,
    lean: f32,
    slouch: f32,
    crouch: f32,
    /// Half the vertical travel of the hips in meters, and when they are lowest.
    bob: f32,
    low: f32,
    /// Middle of the stance of the left foot.
    mid: f32,
    /// Longest leg over its bone length.
    extension: f32,
    scale: f32,
}

impl Trunk {
    fn new(cycle: &GaitCycle, params: &GaitParams) -> Self {
        let d = cycle.duty_factor;
        let bounce = finite(params.bounce_scale, 1.0).clamp(0.0, 1.8);
        let (natural, bob, low, lean, extension) = match cycle.kind {
            GaitKind::Walk => {
                // The body vaults over the straight leg.
                let half_step = 0.25 * cycle.stride_length;
                let arc = 0.80 - (0.64 - half_step * half_step).max(0.0).sqrt();
                (1.35, 0.28 * arc, 0.5 * (d - 0.5), 2.5, 0.992)
            }
            GaitKind::Run => (2.1, 0.027, 0.5 * d, 5.5, 0.975),
        };
        let k = (cycle.stride_length / natural).clamp(0.25, 1.45);
        Self {
            kind: cycle.kind,
            k,
            arms: finite(params.arm_swing_scale, 1.0).clamp(0.0, 1.8),
            sway: finite(params.hip_sway_scale, 1.0).clamp(0.0, 2.5),
            lean: params.lean_forward_deg.filter(|v| v.is_finite()).unwrap_or(
                lean + if cycle.kind == GaitKind::Run {
                    3.5 * k
                } else {
                    1.0 * k
                },
            ),
            slouch: finite(params.slouch_deg, 0.0).clamp(-15.0, 40.0),
            crouch: finite(params.crouch, 0.0).clamp(0.0, 1.0),
            bob: bob * bounce,
            low,
            mid: 0.5 * d,
            extension,
            scale: cycle.stride_length / natural,
        }
    }

    fn pose<'a>(&self, humanoid: &'a HumanoidRig, u: f32) -> PoseBuilder<'a> {
        let run = self.kind == GaitKind::Run;
        let k = self.k;
        // `1.0` with the left leg in front, and over the left foot.
        let stride = (TAU * u).cos();
        let side = (TAU * (u - self.mid) + 0.5 * PI).sin();
        let step = (2.0 * TAU * (u - self.low)).cos();

        let sway_deg = self.sway * side * if run { 4.0 } else { 3.6 * k.min(1.1) };
        let twist = k * stride * if run { 6.5 } else { 4.8 };
        // The shoulders turn against the hips, a little late.
        let counter =
            -k * (TAU * (u - 0.03)).cos() * if run { 15.0 } else { 10.0 } * (0.4 + 0.6 * self.arms);
        let lean = self.lean + 14.0 * self.crouch + 0.8 * step;
        let lean_side = -0.75 * sway_deg - 0.8 * self.sway * side;
        let offset = Vec3::new(
            -side
                * self.sway
                * if run {
                    0.010
                } else {
                    0.022 * (1.25 - 0.35 * k)
                },
            -self.bob * step,
            0.006 * self.scale * (2.0 * TAU * (u - self.low) + 0.5 * PI).cos(),
        );

        let arm = |forward: f32| {
            let late = forward;
            if run {
                ArmPose::new()
                    .with_shoulder_swing_deg(-15.0 + 32.0 * k.min(1.3) * self.arms * late)
                    .with_shoulder_raise_deg(12.0)
                    .with_elbow_bend_deg(86.0 + 7.0 * late * self.arms)
                    .with_forearm_twist_deg(-6.0)
            } else {
                ArmPose::new()
                    .with_shoulder_swing_deg(-3.0 + 20.0 * k * self.arms * late)
                    .with_shoulder_raise_deg(7.0)
                    .with_elbow_bend_deg(
                        9.0 + 10.0 * self.crouch + 11.0 * k * self.arms * (0.5 + 0.5 * late),
                    )
                    .with_forearm_twist_deg(-10.0)
                    .with_wrist_pitch_deg(4.0 * k * self.arms * late)
            }
        };
        let lag = 0.035;
        let right_forward = (TAU * (u - lag)).cos();
        let hand = if run {
            HandPose::relaxed().lerp(HandPose::fist(), 0.35)
        } else {
            HandPose::relaxed()
        };
        let inward = if run { 14.0 } else { 6.0 };
        humanoid
            .pose()
            .hips_offset(offset)
            .hips_sway_deg(sway_deg)
            .hips_twist_deg(twist)
            .pelvis_tilt_deg(if run { 4.0 } else { 2.0 })
            .lean_forward_deg(lean + self.slouch)
            .lean_side_deg(lean_side)
            .chest_twist_deg(counter)
            // The head holds the gaze still while the trunk moves below it.
            .head_look_deg(
                -0.92 * (twist + counter),
                0.85 * lean + 0.55 * self.slouch,
                -0.85 * (sway_deg + lean_side),
            )
            .arm(Side::Left, arm(-right_forward))
            .arm(Side::Right, arm(right_forward))
            .shoulder_twist_deg(Side::Left, inward)
            .shoulder_twist_deg(Side::Right, inward)
            .hands(hand)
            .clamped()
    }
}

fn hermite_vec(t: f32, a: Vec3, da: Vec3, b: Vec3, db: Vec3) -> Vec3 {
    Vec3::from_array(std::array::from_fn(|i| {
        hermite(t, [a[i], da[i]], [b[i], db[i]])
    }))
}

/// Smooth `max(x, 0.0)` with a transition of about `width`.
fn softplus(x: f32, width: f32) -> f32 {
    let w = width.max(1e-5);
    0.5 * (x + (x * x + w * w * 0.25).sqrt())
}

fn finite(v: f32, fallback: f32) -> f32 {
    if v.is_finite() { v } else { fallback }
}
