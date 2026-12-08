//! Damped springs and a spring-driven orbit camera.
//!
//! Springs integrate semi-implicitly with fixed sub-steps (≤ 1/240 s), so they stay stable
//! for stiff settings and produce identical results for identical `dt` sequences.

use glam::Vec3;
use relic_core::Camera;

const MAX_SUBSTEP: f32 = 1.0 / 240.0;
const MAX_DT: f32 = 0.1;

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
        for _ in 0..steps {
            let accel = (self.target - self.value) * self.stiffness - self.velocity * self.damping;
            self.velocity += accel * h;
            self.value += self.velocity * h;
        }
        if self.is_settled(1e-5) {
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
        for _ in 0..steps {
            let accel = (self.target - self.value) * self.stiffness - self.velocity * self.damping;
            self.velocity += accel * h;
            self.value += self.velocity * h;
        }
        if self.is_settled(1e-5) {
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
        }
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

    /// Multiplies the target distance by `factor` (clamped to `0.1..`).
    pub fn zoom_by(&mut self, factor: f32) {
        self.distance.target = (self.distance.target * factor).max(0.1);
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
}
