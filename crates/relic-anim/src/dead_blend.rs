//! Dead blending ([`DeadBlender`]): transitions that carry the old motion on instead of
//! springing it away.
//!
//! At a switch only the last pose and its velocity are kept. The old motion is extrapolated from
//! them with a decaying velocity and cross-faded into the new clip. Unlike an offset spring, the
//! result always lies between two plausible poses, so transitions between very different motions
//! do not overshoot. After Daniel Holden, "Dead Blending" (2023).
//!
//! [`DeadBlender::start_adaptive`] also picks the times. How long a velocity lasts depends on
//! whether it leads towards the new pose, for each axis of each bone on its own, and the length of
//! the blend on how far apart the poses are.

use std::f32::consts::LN_2;

use glam::{Quat, Vec3};
use relic_core::math::smoothstep;

use crate::math::{quat_abs, quat_from_scaled_angle_axis, quat_log, safe_normalize_quat};
use crate::pose::LocalPose;
use crate::pose_motion::{BoneMotion, PoseMotion};

/// Fastest rotation carried over a transition, in radians per second.
const MAX_SPIN: f32 = 14.0;
/// How fast a bone may turn at most because of a blend, in radians per second.
const BLEND_SPIN: f32 = 6.0;
/// Shortest and longest time in which a velocity halves, in seconds.
const HALF_LIVES: (f32, f32) = (0.05, 0.5);

#[derive(Clone, Copy, Debug, Default)]
struct Extrapolated {
    position: Vec3,
    velocity: Vec3,
    rotation: Quat,
    spin: Vec3,
    scale: Vec3,
    /// How fast `velocity` and `spin` fade along each axis, per second.
    fade: [Vec3; 2],
    /// Difference to the new pose in the last frame. Keeping its sign stops the blend from
    /// changing sides when the poses are about half a turn apart.
    difference: Option<Quat>,
}

impl Extrapolated {
    fn new(bone: &BoneMotion, fade: [Vec3; 2]) -> Self {
        Self {
            position: bone.position,
            velocity: bone.velocity,
            rotation: bone.rotation,
            spin: bone.spin.clamp_length_max(MAX_SPIN),
            scale: bone.scale,
            fade,
            difference: None,
        }
    }

    fn advance(&mut self, dt: f32) {
        let [moved, turned] = [(self.velocity, self.fade[0]), (self.spin, self.fade[1])]
            .map(|(v, fade)| (v, (-fade * dt).exp(), fade))
            .map(|(v, left, fade)| (v * left, v * (Vec3::ONE - left) / fade));
        self.velocity = moved.0;
        self.position += moved.1;
        self.spin = turned.0;
        self.rotation = safe_normalize_quat(quat_from_scaled_angle_axis(turned.1) * self.rotation);
    }
}

/// How fast `velocity` should fade along each axis when the way to the new pose is `way`: it lasts
/// for about a third of the time in which it would get there.
fn fade_towards(way: Vec3, velocity: Vec3) -> Vec3 {
    let half_life = |way: f32, velocity: f32| {
        let time = if velocity.abs() > 1e-6 {
            way / velocity
        } else {
            0.0
        };
        LN_2 / (0.3 * time).clamp(HALF_LIVES.0, HALF_LIVES.1)
    };
    Vec3::new(
        half_life(way.x, velocity.x),
        half_life(way.y, velocity.y),
        half_life(way.z, velocity.z),
    )
}

/// Blends out of a pose that is no longer being sampled.
#[derive(Clone, Debug, Default)]
pub struct DeadBlender {
    bones: Vec<Extrapolated>,
    duration: f32,
    elapsed: f32,
}

impl DeadBlender {
    /// Creates an idle blender.
    pub fn new() -> Self {
        Self::default()
    }

    /// Whether no transition is running.
    #[inline]
    pub fn is_settled(&self) -> bool {
        self.elapsed >= self.duration
    }

    /// Seconds that the last transition takes in all.
    pub const fn duration(&self) -> f32 {
        self.duration
    }

    /// Ends a running transition at once.
    pub fn reset(&mut self) {
        self.elapsed = 0.0;
        self.duration = 0.0;
    }

    /// Starts a transition of `duration` seconds away from `from`, the motion shown last.
    ///
    /// Its velocity halves every `half_life` seconds.
    pub fn start(&mut self, from: PoseMotion<'_>, half_life: f32, duration: f32) {
        let half_life = if half_life.is_finite() {
            half_life.max(1e-3)
        } else {
            0.1
        };
        let fade = Vec3::splat(LN_2 / half_life);
        self.bones.clear();
        self.bones
            .extend(from.bones().map(|bone| Extrapolated::new(&bone, [fade; 2])));
        self.duration = if duration.is_finite() {
            duration.max(0.0)
        } else {
            0.0
        };
        self.elapsed = 0.0;
    }

    /// Starts a transition from `from`, the motion shown last, to `to`, the new one, that takes
    /// between `shortest` and `longest` seconds.
    ///
    /// The further the poses are apart, the longer it takes. Velocities that lead towards the new
    /// pose last longer than those that lead away from it.
    pub fn start_adaptive(
        &mut self,
        from: PoseMotion<'_>,
        to: PoseMotion<'_>,
        shortest: f32,
        longest: f32,
    ) {
        let mut widest = 0.0_f32;
        self.bones.clear();
        self.bones
            .extend(from.bones().zip(to.bones()).map(|(from, to)| {
                let turn = quat_log(quat_abs(to.rotation * from.rotation.conjugate()));
                widest = widest.max(turn.length());
                let fade = [
                    fade_towards(to.position - from.position, from.velocity),
                    fade_towards(turn, from.spin),
                ];
                Extrapolated::new(&from, fade)
            }));
        let shortest = if shortest.is_finite() {
            shortest.max(0.0)
        } else {
            0.0
        };
        let longest = if longest.is_finite() { longest } else { 1.0 };
        // The blend is 1.5 times as fast in the middle as on average.
        self.duration = (1.5 * widest / BLEND_SPIN).clamp(shortest, longest.max(shortest));
        self.elapsed = 0.0;
    }

    /// Advances by `dt` seconds and blends the old motion into `pose`, the new one.
    pub fn update_and_apply(&mut self, dt: f32, pose: &mut LocalPose) {
        if self.is_settled() {
            return;
        }
        self.elapsed += dt;
        let alpha = smoothstep(0.0, self.duration, self.elapsed);
        for (tf, bone) in pose.transforms_mut().iter_mut().zip(&mut self.bones) {
            bone.advance(dt);

            let to_new = safe_normalize_quat(tf.rotation) * bone.rotation.conjugate();
            let difference = match bone.difference {
                Some(last) if last.dot(to_new) < 0.0 => -to_new,
                Some(_) => to_new,
                None => quat_abs(to_new),
            };
            bone.difference = Some(difference);
            tf.position = bone.position.lerp(tf.position, alpha);
            tf.scale = bone.scale.lerp(tf.scale, alpha);
            tf.rotation = safe_normalize_quat(partial_turn(difference, alpha) * bone.rotation);
        }
    }
}

/// The share `t` of the turn `q`, the long way round if `q.w` is negative.
fn partial_turn(q: Quat, t: f32) -> Quat {
    quat_from_scaled_angle_axis(quat_log(q) * t)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::humanoid::HumanoidRig;
    use crate::math::quat_to_scaled_angle_axis;

    fn turned(rig: &crate::rig::Rig, angle: f32) -> LocalPose {
        let mut pose = LocalPose::from_rig(rig);
        if let Some(slot) = pose.get_mut(1) {
            slot.rotation = Quat::from_rotation_x(angle);
        }
        pose
    }

    fn angle(pose: &LocalPose) -> f32 {
        pose.get(1)
            .map_or(0.0, |t| quat_to_scaled_angle_axis(t.rotation).x)
    }

    #[test]
    fn starts_with_the_old_velocity_and_ends_on_the_new_pose() {
        let rig = HumanoidRig::standard_rig();
        let dt = 1.0 / 60.0;
        let mut blend = DeadBlender::new();
        let (now, before) = (turned(&rig, 0.30), turned(&rig, 0.28));
        blend.start(PoseMotion::since(&now, &before, dt), 0.1, 0.3);
        let mut angles = vec![];
        for _ in 0..19 {
            let mut pose = turned(&rig, -0.6);
            blend.update_and_apply(dt, &mut pose);
            angles.push(angle(&pose));
        }
        assert!(angles[0] > 0.30, "keeps moving on: {angles:?}");
        assert!((angles[18] + 0.6).abs() < 1e-3, "arrives: {angles:?}");
        assert!(angles.iter().all(|a| *a > -0.601), "never overshoots");
        assert!(blend.is_settled());
    }

    #[test]
    fn adaptive_blends_follow_helpful_motion_and_take_longer_for_wider_gaps() {
        let rig = HumanoidRig::standard_rig();
        let dt = 1.0 / 60.0;
        let (now, before) = (turned(&rig, 0.30), turned(&rig, 0.25));
        // Where the bone would drift to if the new pose did not pull at it.
        let drift = |target: f32| {
            let mut blend = DeadBlender::new();
            let target = turned(&rig, target);
            let from = PoseMotion::since(&now, &before, dt);
            blend.start_adaptive(from, PoseMotion::still(&target), 0.05, 0.6);
            let duration = blend.duration;
            for _ in 0..60 {
                blend.bones[1].advance(dt);
            }
            let turn = quat_to_scaled_angle_axis(blend.bones[1].rotation).x - 0.30;
            (turn, duration)
        };
        let (towards, near) = drift(1.0);
        let (away, _) = drift(-0.4);
        assert!(away > 0.0 && away < 0.25, "fades fast: {away}");
        assert!(towards > 1.2 * away && towards < 0.7, "{towards}");
        let (_, far) = drift(2.3);
        assert!(near < 0.2 && far > 0.45, "{near} s and {far} s");
    }

    #[test]
    fn does_not_change_sides_when_the_poses_are_half_a_turn_apart() {
        let rig = HumanoidRig::standard_rig();
        let dt = 1.0 / 60.0;
        let mut blend = DeadBlender::new();
        blend.start(PoseMotion::still(&turned(&rig, 0.0)), 0.1, 0.5);
        let mut last: Option<Quat> = None;
        for i in 0..30 {
            // The new pose wanders across the antipode of the old one.
            let mut pose = turned(&rig, 3.05 + 0.02 * i as f32);
            blend.update_and_apply(dt, &mut pose);
            let q = pose.get(1).map_or(Quat::IDENTITY, |t| t.rotation);
            if let Some(last) = last {
                assert!(q.angle_between(last) < 0.45, "jump at frame {i}");
            }
            last = Some(q);
        }
    }
}
