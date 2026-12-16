//! Damped springs and a spring-driven orbit camera.
//!
//! Springs integrate semi-implicitly with fixed sub-steps (≤ 1/240 s), so they stay stable
//! for stiff settings and produce identical results for identical `dt` sequences.

use std::f32::consts::TAU;

use glam::{Vec3, Vec3A};
use relic_core::Camera;

const MAX_SUBSTEP: f32 = 1.0 / 240.0;
const MAX_DT: f32 = 0.1;
/// How close to its target, relative to the target's magnitude, a spring must be before a step
/// that fails to move it counts as having arrived.
const STALL_TOLERANCE: f32 = 1e-4;

/// A 1D damped spring pulling `value` towards `target`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpringValue {
    /// Current value.
    pub value: f32,
    /// Rest position.
    pub target: f32,
    /// Current velocity.
    pub velocity: f32,
    /// Spring constant (higher = snappier).
    pub stiffness: f32,
    /// Damping coefficient (`2·√stiffness` is critical).
    pub damping: f32,
}

impl SpringValue {
    /// A spring at rest at `initial`.
    pub const fn new(initial: f32, stiffness: f32, damping: f32) -> Self {
        Self {
            value: initial,
            target: initial,
            velocity: 0.0,
            stiffness,
            damping,
        }
    }

    /// A critically damped spring at rest at `initial` (no overshoot).
    pub fn critical(initial: f32, stiffness: f32) -> Self {
        Self::new(initial, stiffness, 2.0 * stiffness.max(0.0).sqrt())
    }

    /// A spring with explicit damping `ratio` (`1.0` = critical, `0.3..0.7` = elastic bounce).
    pub fn underdamped(initial: f32, stiffness: f32, ratio: f32) -> Self {
        let crit = 2.0 * stiffness.max(0.0).sqrt();
        Self::new(initial, stiffness, crit * ratio.max(0.0))
    }

    /// Sets the rest position.
    #[inline]
    pub fn set_target(&mut self, target: f32) {
        self.target = target;
    }

    /// Adds instantaneous velocity (a "kick").
    #[inline]
    pub fn impulse(&mut self, dv: f32) {
        self.velocity += dv;
    }

    /// Jumps to `value` and stops.
    #[inline]
    pub fn snap(&mut self, value: f32) {
        self.value = value;
        self.target = value;
        self.velocity = 0.0;
    }

    /// Whether the spring is at rest within `eps`.
    pub fn is_settled(&self, eps: f32) -> bool {
        (self.target - self.value).abs() <= eps && self.velocity.abs() <= eps
    }

    /// Advances by `dt` seconds (clamped to `0..=0.1`) and returns the new value.
    pub fn step(&mut self, dt: f32) -> f32 {
        let dt = dt.clamp(0.0, MAX_DT);
        if dt <= 0.0 {
            return self.value;
        }
        let steps = (dt / MAX_SUBSTEP).ceil().max(1.0) as u32;
        let h = dt / steps as f32;
        let before = self.value;
        for _ in 0..steps {
            let accel = (self.target - self.value) * self.stiffness - self.velocity * self.damping;
            self.velocity += accel * h;
            self.value += self.velocity * h;
        }
        // Far from zero, the last stretch is shorter than the float spacing: `velocity * h` rounds
        // away, the value stops just short, and the velocity never decays. A step that leaves the
        // value untouched this close to the target has arrived.
        let stalled = self.value.to_bits() == before.to_bits()
            && (self.target - self.value).abs() <= STALL_TOLERANCE * self.target.abs().max(1.0);
        if stalled || self.is_settled(1e-5) {
            self.snap(self.target);
        }
        self.value
    }
}

/// A 3D damped spring (three independent axes sharing constants).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpringVec3 {
    /// Current value.
    pub value: Vec3,
    /// Rest position.
    pub target: Vec3,
    /// Current velocity.
    pub velocity: Vec3,
    /// Spring constant.
    pub stiffness: f32,
    /// Damping coefficient.
    pub damping: f32,
}

impl SpringVec3 {
    /// A 3D spring at rest at `initial`.
    pub const fn new(initial: Vec3, stiffness: f32, damping: f32) -> Self {
        Self {
            value: initial,
            target: initial,
            velocity: Vec3::ZERO,
            stiffness,
            damping,
        }
    }

    /// A critically damped spring at rest at `initial`.
    pub fn critical(initial: Vec3, stiffness: f32) -> Self {
        Self::new(initial, stiffness, 2.0 * stiffness.max(0.0).sqrt())
    }

    /// Sets the rest position.
    #[inline]
    pub fn set_target(&mut self, target: Vec3) {
        self.target = target;
    }

    /// Adds instantaneous 3D velocity.
    #[inline]
    pub fn impulse(&mut self, dv: Vec3) {
        self.velocity += dv;
    }

    /// Jumps to `value` and stops.
    #[inline]
    pub fn snap(&mut self, value: Vec3) {
        self.value = value;
        self.target = value;
        self.velocity = Vec3::ZERO;
    }

    /// Whether all three axes are settled within `eps`.
    pub fn is_settled(&self, eps: f32) -> bool {
        (self.target - self.value).length() <= eps && self.velocity.length() <= eps
    }

    /// Advances by `dt` seconds and returns the new value.
    pub fn step(&mut self, dt: f32) -> Vec3 {
        let dt = dt.clamp(0.0, MAX_DT);
        if dt <= 0.0 {
            return self.value;
        }
        let steps = (dt / MAX_SUBSTEP).ceil().max(1.0) as u32;
        let h = dt / steps as f32;
        let before = self.value;
        let target = Vec3A::from(self.target);
        let mut value = Vec3A::from(self.value);
        let mut velocity = Vec3A::from(self.velocity);
        let stiffness = self.stiffness;
        let damping = self.damping;
        for _ in 0..steps {
            let accel = (target - value) * stiffness - velocity * damping;
            velocity += accel * h;
            value += velocity * h;
        }
        self.value = Vec3::from(value);
        self.velocity = Vec3::from(velocity);
        // See `SpringValue::step`: a step that cannot move the value any closer has arrived.
        let reach = STALL_TOLERANCE * self.target.abs().max_element().max(1.0);
        let stalled =
            self.value == before && (self.target - self.value).abs().max_element() <= reach;
        if stalled || self.is_settled(1e-5) {
            self.snap(self.target);
        }
        self.value
    }
}

/// An orbit camera whose yaw, pitch, distance, and focus point ease with springs.
///
/// Set targets from input (drag → yaw/pitch, right-drag → pan, wheel → distance) and call
/// [`Self::step`] once per frame; [`Self::camera`] yields the current [`Camera`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpringCamera {
    /// Rotation about world `+Y`, radians.
    pub yaw: SpringValue,
    /// Elevation above the horizon, radians.
    pub pitch: SpringValue,
    /// Eye distance from the focus point.
    pub distance: SpringValue,
    /// Focus point.
    pub focus: SpringVec3,
    /// Vertical field of view in radians.
    pub fov_y: f32,
    /// Pitch limits `(min, max)` in radians.
    pub pitch_limits: (f32, f32),
    /// Distance limits `(min, max)` in world units enforced by [`Self::zoom_by`] and [`Self::fly_to`].
    pub distance_limits: (f32, f32),
}

impl SpringCamera {
    /// A camera orbiting `focus` from `(yaw, pitch, distance)`.
    pub fn new(focus: Vec3, yaw: f32, pitch: f32, distance: f32) -> Self {
        Self {
            yaw: SpringValue::critical(yaw, 90.0),
            pitch: SpringValue::critical(pitch, 90.0),
            distance: SpringValue::critical(distance, 60.0),
            focus: SpringVec3::critical(focus, 60.0),
            fov_y: 0.75,
            pitch_limits: (-1.2, 1.45),
            distance_limits: (0.1, 10_000.0),
        }
    }

    /// Sets vertical field of view in radians.
    #[must_use]
    pub fn with_fov_y(mut self, fov_y: f32) -> Self {
        self.fov_y = fov_y;
        self
    }

    /// Sets `(min, max)` pitch limits in radians.
    #[must_use]
    pub fn with_pitch_limits(mut self, min: f32, max: f32) -> Self {
        let hi = max.max(min);
        self.pitch_limits = (min, hi);
        self
    }

    /// Sets `(min, max)` zoom distance limits in world units.
    #[must_use]
    pub fn with_distance_limits(mut self, min: f32, max: f32) -> Self {
        let lo = min.max(0.01);
        let hi = max.max(lo);
        self.distance_limits = (lo, hi);
        self.distance.value = self.distance.value.clamp(lo, hi);
        self.distance.target = self.distance.target.clamp(lo, hi);
        self
    }

    /// Adds `(d_yaw, d_pitch)` radians to the targets (pitch is clamped).
    pub fn orbit_by(&mut self, d_yaw: f32, d_pitch: f32) {
        self.yaw.target += d_yaw;
        self.pitch.target =
            (self.pitch.target + d_pitch).clamp(self.pitch_limits.0, self.pitch_limits.1);
    }

    /// Translates the target focus point by `delta` in world space.
    pub fn pan_by(&mut self, delta: Vec3) {
        self.focus.target += delta;
    }

    /// Translates the target focus point in the camera's view plane so a 3D point at the
    /// focus depth tracks a `(dx_px, dy_px)` screen-space pointer drag 1:1.
    pub fn pan_pixels(&mut self, dx_px: f32, dy_px: f32, viewport_height: f32) {
        let forward = (self.focus.value - self.eye()).normalize_or(Vec3::NEG_Z);
        let right = forward.cross(Vec3::Y).normalize_or(Vec3::X);
        let up = right.cross(forward).normalize_or(Vec3::Y);
        let world_per_px = self.distance.value.max(0.01) * 2.0 * (self.fov_y * 0.5).tan()
            / viewport_height.max(1.0);
        self.pan_by((-right * dx_px + up * dy_px) * world_per_px);
    }

    /// Multiplies the target distance by `factor` (clamped to [`Self::distance_limits`]).
    pub fn zoom_by(&mut self, factor: f32) {
        self.distance.target =
            (self.distance.target * factor).clamp(self.distance_limits.0, self.distance_limits.1);
    }

    /// Smoothly animates `(focus, yaw, pitch, distance)` towards new targets, wrapping `yaw`
    /// along the shortest `2π` arc from the current angle and clamping pitch and distance.
    pub fn fly_to(&mut self, focus: Vec3, yaw: f32, pitch: f32, distance: f32) {
        let nearest_yaw = yaw + ((self.yaw.value - yaw) / TAU).round() * TAU;
        self.focus.set_target(focus);
        self.yaw.set_target(nearest_yaw);
        self.pitch
            .set_target(pitch.clamp(self.pitch_limits.0, self.pitch_limits.1));
        self.distance
            .set_target(distance.clamp(self.distance_limits.0, self.distance_limits.1));
    }

    /// Immediately jumps `(focus, yaw, pitch, distance)` to the given pose with zero velocity.
    pub fn snap_to(&mut self, focus: Vec3, yaw: f32, pitch: f32, distance: f32) {
        self.focus.snap(focus);
        self.yaw.snap(yaw);
        self.pitch
            .snap(pitch.clamp(self.pitch_limits.0, self.pitch_limits.1));
        self.distance
            .snap(distance.clamp(self.distance_limits.0, self.distance_limits.1));
    }

    /// Advances every spring by `dt` seconds.
    pub fn step(&mut self, dt: f32) {
        self.yaw.step(dt);
        self.pitch.step(dt);
        self.distance.step(dt);
        self.focus.step(dt);
    }

    /// Current eye position.
    pub fn eye(&self) -> Vec3 {
        let (sy, cy) = self.yaw.value.sin_cos();
        let (sp, cp) = self.pitch.value.sin_cos();
        self.focus.value + Vec3::new(sy * cp, sp, cy * cp) * self.distance.value
    }

    /// The current perspective camera for a viewport of `aspect` (width / height).
    pub fn camera(&self, aspect: f32) -> Camera {
        let d = self.distance.value.max(0.1);
        Camera::perspective(
            self.eye(),
            self.focus.value,
            Vec3::Y,
            self.fov_y,
            aspect,
            (d * 0.01).max(0.01),
            d * 20.0 + 50.0,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn springs_far_from_the_origin_still_come_to_rest() {
        // Near rest a step moves the value by less than half a float increment, so it used to
        // stop a few increments short of the target with a small velocity that never decayed.
        for magnitude in [1.0f32, 30.0, 500.0, 20_000.0, -4_000.0] {
            let mut scalar = SpringValue::critical(magnitude, 70.0);
            scalar.set_target(magnitude * 1.37);
            let mut vector = SpringVec3::critical(Vec3::new(magnitude, 0.0, -magnitude), 70.0);
            vector.set_target(Vec3::new(magnitude * 0.6, 2.0, magnitude));
            for _ in 0..1200 {
                scalar.step(1.0 / 60.0);
                vector.step(1.0 / 60.0);
            }
            assert!(scalar.is_settled(0.0), "at {magnitude}: {scalar:?}");
            assert!(vector.is_settled(0.0), "at {magnitude}: {vector:?}");
        }
    }

    #[test]
    fn critical_spring_settles_without_overshoot() {
        let mut s = SpringValue::critical(0.0, 80.0);
        s.set_target(1.0);
        let mut max = 0.0_f32;
        for _ in 0..120 {
            max = max.max(s.step(1.0 / 60.0));
        }
        assert!(s.is_settled(1e-3), "{s:?}");
        assert!(max <= 1.0 + 1e-3, "overshoot {max}");
    }

    #[test]
    fn underdamped_spring_overshoots_before_settling() {
        let mut s = SpringValue::underdamped(0.0, 120.0, 0.35);
        s.set_target(1.0);
        let mut peak = 0.0_f32;
        for _ in 0..180 {
            peak = peak.max(s.step(1.0 / 60.0));
        }
        assert!(peak > 1.15, "expected elastic overshoot, got {peak}");
        assert!(s.is_settled(1e-2));
    }

    #[test]
    fn identical_dt_sequences_are_deterministic() {
        let run = || {
            let mut s = SpringValue::new(0.0, 120.0, 6.0);
            s.set_target(3.0);
            s.impulse(-2.0);
            (0..50)
                .map(|i| s.step(0.01 + (i % 3) as f32 * 0.004))
                .collect::<Vec<_>>()
        };
        assert_eq!(run(), run());
    }

    #[test]
    fn spring_camera_orbits_and_pans_towards_targets() {
        let mut cam = SpringCamera::new(Vec3::ZERO, 0.0, 0.3, 10.0);
        cam.orbit_by(std::f32::consts::FRAC_PI_2, 5.0);
        cam.pan_by(Vec3::new(1.0, 2.0, -1.0));
        assert!((cam.pitch.target - cam.pitch_limits.1).abs() < 1e-6);
        for _ in 0..240 {
            cam.step(1.0 / 60.0);
        }
        assert!((cam.yaw.value - std::f32::consts::FRAC_PI_2).abs() < 1e-3);
        assert!(cam.focus.value.distance(Vec3::new(1.0, 2.0, -1.0)) < 1e-3);
        assert!(((cam.eye() - cam.focus.value).length() - 10.0).abs() < 1e-2);
    }

    #[test]
    fn spring_camera_pan_pixels_zoom_limits_and_fly_to_shortest_arc() {
        let mut cam = SpringCamera::new(Vec3::ZERO, TAU * 2.0 + 0.2, 0.0, 10.0)
            .with_fov_y(0.6)
            .with_distance_limits(2.5, 25.0);

        // Dragging right (`+dx_px`) shifts the focus left (`-X`) so the scene tracks the cursor.
        cam.pan_pixels(120.0, -60.0, 600.0);
        assert!(cam.focus.target.x < -0.1);
        assert!(cam.focus.target.y < -0.05);

        cam.zoom_by(0.01);
        assert!((cam.distance.target - 2.5).abs() < 1e-6);
        cam.zoom_by(1_000.0);
        assert!((cam.distance.target - 25.0).abs() < 1e-6);

        // `fly_to` wraps yaw=0.0 to `2*TAU` (only 0.2 rad away) instead of spinning 2 full turns.
        cam.fly_to(Vec3::Y, 0.0, 0.15, 8.0);
        assert!((cam.yaw.target - TAU * 2.0).abs() < 1e-6);
        assert!((cam.distance.target - 8.0).abs() < 1e-6);
    }
}
