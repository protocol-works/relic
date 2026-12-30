//! Incremental character-space root-motion extraction ([`RootMotionMode`], [`RootMotionDelta`]).

use glam::{Quat, Vec3};
use relic_core::Transform;

use crate::math::{
    quat_slerp_shortest, quat_to_scaled_angle_axis, safe_normalize_quat, swing_twist_decomposition,
};

/// How root-motion extraction separates character world locomotion from in-place skeletal pose.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum RootMotionMode {
    /// Extracts horizontal `XZ` translation and `Y`-axis yaw, keeping vertical bounce and pitch/roll on the hips.
    #[default]
    PlanarXz,
    /// Extracts full 3D translation and full 3D rotation from the root-motion bone.
    Full3D,
}

/// Incremental character-space translation and rotation delta extracted from a root-motion bone.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RootMotionDelta {
    /// Local-frame translation delta (relative to the character's previous orientation).
    pub translation: Vec3,
    /// Local-frame rotation delta (`prev_rot.conjugate() * cur_rot`).
    pub rotation: Quat,
}

impl Default for RootMotionDelta {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl RootMotionDelta {
    /// Zero translation and identity rotation delta.
    pub const IDENTITY: Self = Self {
        translation: Vec3::ZERO,
        rotation: Quat::IDENTITY,
    };

    /// Constructs a planar `XZ` + `Y`-yaw root-motion delta (`translation.y` zeroed).
    #[inline]
    pub fn from_planar(translation_xz: Vec3, yaw_rad: f32) -> Self {
        let planar = if translation_xz.is_finite() {
            Vec3::new(translation_xz.x, 0.0, translation_xz.z)
        } else {
            Vec3::ZERO
        };
        let rot = if yaw_rad.is_finite() {
            Quat::from_rotation_y(yaw_rad)
        } else {
            Quat::IDENTITY
        };
        Self {
            translation: planar,
            rotation: rot,
        }
    }

    /// Horizontal `XZ` component of [`Self::translation`] (`y = 0.0`).
    #[inline]
    pub const fn planar_translation(&self) -> Vec3 {
        Vec3::new(self.translation.x, 0.0, self.translation.z)
    }

    /// Signed `Y`-axis yaw rotation delta in radians (`[-pi, pi]`), ready to feed into a
    /// kinematic character controller.
    #[inline]
    pub fn yaw_delta(&self) -> f32 {
        let (_, twist) = swing_twist_decomposition(self.rotation, Vec3::Y);
        quat_to_scaled_angle_axis(twist).y
    }

    /// Rotates [`Self::translation`] into world space given the character's current `yaw_rad`
    /// heading around `+Y`.
    #[inline]
    pub fn world_translation(&self, yaw_rad: f32) -> Vec3 {
        let heading = if yaw_rad.is_finite() {
            Quat::from_rotation_y(yaw_rad)
        } else {
            Quat::IDENTITY
        };
        heading * self.translation
    }

    /// Linearly / spherically interpolates between `self` and `other` by `t` (`0.0..=1.0`).
    #[inline]
    #[must_use]
    pub fn lerp(self, other: Self, t: f32) -> Self {
        let alpha = if t.is_finite() {
            t.clamp(0.0, 1.0)
        } else {
            0.0
        };
        Self {
            translation: self.translation.lerp(other.translation, alpha),
            rotation: quat_slerp_shortest(self.rotation, other.rotation, alpha),
        }
    }

    /// Extracts the root-motion delta from `prev_root` to `cur_root` under `mode`.
    pub fn extract_between(
        prev_root: Transform,
        cur_root: Transform,
        mode: RootMotionMode,
    ) -> Self {
        match mode {
            RootMotionMode::Full3D => {
                let prev_inv = safe_normalize_quat(prev_root.rotation).conjugate();
                let translation = prev_inv * (cur_root.position - prev_root.position);
                let rotation = safe_normalize_quat(prev_inv * cur_root.rotation);
                Self {
                    translation,
                    rotation,
                }
            }
            RootMotionMode::PlanarXz => {
                let (_, prev_yaw) = swing_twist_decomposition(prev_root.rotation, Vec3::Y);
                let (_, cur_yaw) = swing_twist_decomposition(cur_root.rotation, Vec3::Y);
                let prev_yaw_inv = prev_yaw.conjugate();
                let world_xz = Vec3::new(
                    cur_root.position.x - prev_root.position.x,
                    0.0,
                    cur_root.position.z - prev_root.position.z,
                );
                Self {
                    translation: prev_yaw_inv * world_xz,
                    rotation: safe_normalize_quat(prev_yaw_inv * cur_yaw),
                }
            }
        }
    }

    /// Composes `self` followed by `next` in character space.
    #[inline]
    #[must_use]
    pub fn then(self, next: Self) -> Self {
        Self {
            translation: self.translation + self.rotation * next.translation,
            rotation: safe_normalize_quat(self.rotation * next.rotation),
        }
    }

    /// Applies this delta to a character controller / root scene [`Transform`].
    #[inline]
    pub fn apply_to_transform(&self, character: &mut Transform) {
        character.position += character.rotation * self.translation;
        character.rotation = safe_normalize_quat(character.rotation * self.rotation);
    }
}
