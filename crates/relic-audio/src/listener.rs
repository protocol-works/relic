//! 3D spatial audio listener pose, orthonormal basis, and world-space velocity.

use glam::Vec3;
use relic_core::{Camera, NodeId};

/// 3D listener pose and velocity in Relic's right-handed world space (`+X` right, `+Y` up,
/// `-Z` default forward).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AudioListener {
    /// Listener ear-center position in world space (meters).
    pub position: Vec3,
    /// Unit forward gaze direction.
    pub forward: Vec3,
    /// Unit upward head direction (orthonormalized against `forward` when building the ear basis).
    pub up: Vec3,
    /// Listener velocity in world space (`m/s`), used for Doppler pitch shifting.
    pub velocity: Vec3,
    /// Optional scene node (e.g. player capsule/head mesh) ignored during BVH occlusion raycasts.
    pub ignore_node: Option<NodeId>,
}

impl Default for AudioListener {
    fn default() -> Self {
        Self::new()
    }
}

impl AudioListener {
    /// Creates a stationary listener at the world origin looking along `-Z` with `+Y` up.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            position: Vec3::ZERO,
            forward: Vec3::NEG_Z,
            up: Vec3::Y,
            velocity: Vec3::ZERO,
            ignore_node: None,
        }
    }

    /// Creates a listener positioned at `position` looking toward `target` with `up` hint.
    #[must_use]
    pub fn look_at(position: Vec3, target: Vec3, up: Vec3) -> Self {
        Self::new()
            .with_position(position)
            .with_orientation(target - position, up)
    }

    /// Creates a listener matching a [`Camera`]'s eye, target, and up vectors.
    #[must_use]
    pub fn from_camera(camera: &Camera) -> Self {
        Self::look_at(camera.eye, camera.target, camera.up)
    }

    /// Sets the world-space listener position.
    #[must_use]
    pub fn with_position(mut self, position: Vec3) -> Self {
        if position.is_finite() {
            self.position = position;
        }
        self
    }

    /// Sets the world-space `(x, y, z)` listener position.
    #[must_use]
    pub fn with_xyz(self, x: f32, y: f32, z: f32) -> Self {
        self.with_position(Vec3::new(x, y, z))
    }

    /// Sets and normalizes the `forward` and `up` orientation basis vectors.
    #[must_use]
    pub fn with_orientation(mut self, forward: Vec3, up: Vec3) -> Self {
        let fwd = sanitize_unit(forward, Vec3::NEG_Z);
        let up_hint = sanitize_unit(up, Vec3::Y);
        let right = sanitize_right(fwd, up_hint);
        let ortho_up = right.cross(fwd).normalize_or(Vec3::Y);
        self.forward = fwd;
        self.up = ortho_up;
        self
    }

    /// Sets the listener's world-space velocity (`m/s`) for Doppler calculation.
    #[must_use]
    pub fn with_velocity(mut self, velocity: Vec3) -> Self {
        if velocity.is_finite() {
            self.velocity = velocity;
        }
        self
    }

    /// Attaches an optional [`NodeId`] whose subtree is excluded from occlusion raycasts.
    #[must_use]
    pub const fn with_ignore_node(mut self, node: Option<NodeId>) -> Self {
        self.ignore_node = node;
        self
    }

    /// Returns the right-handed orthonormal head basis `(right, up, forward)`, where `+right`
    /// points out of the listener's right ear and `-right` points out of the left ear.
    #[inline]
    #[must_use]
    pub fn basis(&self) -> (Vec3, Vec3, Vec3) {
        let fwd = sanitize_unit(self.forward, Vec3::NEG_Z);
        let up_hint = sanitize_unit(self.up, Vec3::Y);
        let right = sanitize_right(fwd, up_hint);
        let ortho_up = right.cross(fwd).normalize_or(Vec3::Y);
        (right, ortho_up, fwd)
    }
}

#[inline]
fn sanitize_unit(v: Vec3, fallback: Vec3) -> Vec3 {
    if v.is_finite() {
        v.try_normalize().unwrap_or(fallback)
    } else {
        fallback
    }
}

#[inline]
fn sanitize_right(fwd: Vec3, up_hint: Vec3) -> Vec3 {
    if let Some(r) = fwd.cross(up_hint).try_normalize() {
        r
    } else if let Some(r) = fwd.cross(Vec3::Y).try_normalize() {
        r
    } else {
        fwd.cross(Vec3::Z).normalize_or(Vec3::X)
    }
}
