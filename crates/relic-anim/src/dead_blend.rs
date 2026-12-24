//! Dead blending ([`DeadBlender`]): transitions that carry the old motion on instead of
//! springing it away.
//!
//! At a switch only the last pose and its velocity are kept. The old motion is extrapolated from
//! them with a decaying velocity and cross-faded into the new clip. Unlike an offset spring, the
//! result always lies between two plausible poses, so transitions between very different motions
//! do not overshoot. After Daniel Holden, "Dead Blending" (2023).

use glam::{Quat, Vec3};
use relic_core::math::smoothstep;

use crate::math::{
    quat_abs, quat_from_scaled_angle_axis, quat_to_scaled_angle_axis, safe_normalize_quat,
};
use crate::pose::LocalPose;

/// Fastest rotation carried over a transition, in radians per second.
const MAX_SPIN: f32 = 14.0;

#[derive(Clone, Copy, Debug, Default)]
struct Extrapolated {
    position: Vec3,
    velocity: Vec3,
    rotation: Quat,
    spin: Vec3,
    /// Difference to the new pose in the last frame. Keeping its sign stops the blend from
    /// changing sides when the poses are about half a turn apart.
    difference: Option<Quat>,
}

/// Blends out of a pose that is no longer being sampled.
#[derive(Clone, Debug, Default)]
pub struct DeadBlender {
    bones: Vec<Extrapolated>,
    half_life: f32,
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

    /// Ends a running transition at once.
    pub fn reset(&mut self) {
        self.elapsed = 0.0;
        self.duration = 0.0;
    }

    /// Starts a transition of `duration` seconds away from `previous`, the pose shown last.
    ///
    /// `before` is the pose shown `dt` seconds earlier. The velocity between them halves every
    /// `half_life` seconds.
    pub fn start(
        &mut self,
        previous: &LocalPose,
        before: &LocalPose,
        dt: f32,
        half_life: f32,
        duration: f32,
    ) {
        let rate = if dt.is_finite() && dt > 1e-6 {
            1.0 / dt
        } else {
            0.0
        };
        self.bones.clear();
        self.bones
            .extend(
                previous
                    .transforms()
                    .iter()
                    .zip(before.transforms())
                    .map(|(now, then)| {
                        let turned = now.rotation * safe_normalize_quat(then.rotation).conjugate();
                        Extrapolated {
                            position: now.position,
                            velocity: (now.position - then.position) * rate,
                            rotation: safe_normalize_quat(now.rotation),
                            spin: (quat_to_scaled_angle_axis(quat_abs(turned)) * rate)
                                .clamp_length_max(MAX_SPIN),
                            difference: None,
                        }
                    }),
            );
        self.half_life = if half_life.is_finite() {
            half_life.max(1e-3)
        } else {
            0.1
        };
        self.duration = if duration.is_finite() {
            duration.max(0.0)
        } else {
            0.0
        };
        self.elapsed = 0.0;
    }

    /// Advances by `dt` seconds and blends the old motion into `pose`, the new one.
    pub fn update_and_apply(&mut self, dt: f32, pose: &mut LocalPose) {
        if self.is_settled() {
            return;
        }
        self.elapsed += dt;
        let decay = (-std::f32::consts::LN_2 * dt / self.half_life).exp();
        let alpha = smoothstep(0.0, self.duration, self.elapsed);
        for (tf, bone) in pose.transforms_mut().iter_mut().zip(&mut self.bones) {
            bone.velocity *= decay;
            bone.position += bone.velocity * dt;
            bone.spin *= decay;
            bone.rotation =
                safe_normalize_quat(quat_from_scaled_angle_axis(bone.spin * dt) * bone.rotation);

            let to_new = safe_normalize_quat(tf.rotation) * bone.rotation.conjugate();
            let difference = match bone.difference {
                Some(last) if last.dot(to_new) < 0.0 => -to_new,
                Some(_) => to_new,
                None => quat_abs(to_new),
            };
            bone.difference = Some(difference);
            tf.position = bone.position.lerp(tf.position, alpha);
            tf.rotation = safe_normalize_quat(partial_turn(difference, alpha) * bone.rotation);
        }
    }
}

/// The share `t` of the turn `q`, the long way round if `q.w` is negative.
fn partial_turn(q: Quat, t: f32) -> Quat {
    let v = Vec3::new(q.x, q.y, q.z);
    let sin_half = v.length();
    if sin_half < 1e-6 {
        return Quat::IDENTITY;
    }
    let angle = 2.0 * sin_half.atan2(q.w);
    Quat::from_axis_angle(v / sin_half, angle * t)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::humanoid::HumanoidRig;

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
        blend.start(&turned(&rig, 0.30), &turned(&rig, 0.28), dt, 0.1, 0.3);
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
    fn does_not_change_sides_when_the_poses_are_half_a_turn_apart() {
        let rig = HumanoidRig::standard_rig();
        let dt = 1.0 / 60.0;
        let mut blend = DeadBlender::new();
        blend.start(&turned(&rig, 0.0), &turned(&rig, 0.0), dt, 0.1, 0.5);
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
