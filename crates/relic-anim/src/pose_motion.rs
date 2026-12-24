//! A pose together with its velocity ([`PoseMotion`]), as transitions need it on both sides.

use glam::{Quat, Vec3};

use crate::math::{quat_to_scaled_angle_axis, safe_normalize_quat};
use crate::pose::LocalPose;

/// A pose and how fast every bone is moving in it, taken from a second pose of the same motion.
#[derive(Clone, Copy, Debug)]
pub struct PoseMotion<'a> {
    pose: &'a LocalPose,
    neighbor: &'a LocalPose,
    /// One over the seconds from `pose` to `neighbor`; negative if `neighbor` came first.
    rate: f32,
}

/// One bone of a [`PoseMotion`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct BoneMotion {
    pub(crate) position: Vec3,
    pub(crate) velocity: Vec3,
    pub(crate) rotation: Quat,
    /// Angular velocity in the space of the parent bone, in radians per second.
    pub(crate) spin: Vec3,
    pub(crate) scale: Vec3,
    pub(crate) scale_velocity: Vec3,
}

impl<'a> PoseMotion<'a> {
    /// A pose at rest.
    pub const fn still(pose: &'a LocalPose) -> Self {
        Self {
            pose,
            neighbor: pose,
            rate: 0.0,
        }
    }

    /// `pose`, reached from the pose `before` it in `dt` seconds.
    pub fn since(pose: &'a LocalPose, before: &'a LocalPose, dt: f32) -> Self {
        Self {
            pose,
            neighbor: before,
            rate: -rate(dt),
        }
    }

    /// `pose`, which moves on to the pose `after` it in `dt` seconds.
    pub fn until(pose: &'a LocalPose, after: &'a LocalPose, dt: f32) -> Self {
        Self {
            pose,
            neighbor: after,
            rate: rate(dt),
        }
    }

    /// The pose itself.
    pub const fn pose(&self) -> &'a LocalPose {
        self.pose
    }

    pub(crate) fn bones(self) -> impl Iterator<Item = BoneMotion> + 'a {
        let Self {
            pose,
            neighbor,
            rate,
        } = self;
        pose.transforms().iter().enumerate().map(move |(i, now)| {
            let other = neighbor.get(i).unwrap_or(now);
            let rotation = safe_normalize_quat(now.rotation);
            BoneMotion {
                position: now.position,
                velocity: (other.position - now.position) * rate,
                rotation,
                spin: quat_to_scaled_angle_axis(other.rotation * rotation.conjugate()) * rate,
                scale: now.scale,
                scale_velocity: (other.scale - now.scale) * rate,
            }
        })
    }
}

fn rate(dt: f32) -> f32 {
    if dt.is_finite() && dt > 1e-6 {
        1.0 / dt
    } else {
        0.0
    }
}
