//! Free-flight camera.

use glam::{Mat3, Quat, Vec2, Vec3};
use relic_core::Camera;

use super::arcball::unit;
use super::step_dt;

/// Largest pitch, in radians, the camera may reach in upright mode.
const UPRIGHT_PITCH_LIMIT: f32 = 1.5;

/// One step of input for [`FlyControls::step`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FlyInput {
    /// Thrust along the camera's right (`x`), up (`y`), and forward (`z`) axes, each in
    /// `-1.0..=1.0` (for example `D − A`, `Space − Ctrl`, `W − S`). Longer vectors are shortened to
    /// unit length, so diagonals are not faster.
    pub thrust: Vec3,
    /// Cursor movement since the last step, in pixels (`+x` right, `+y` down).
    pub look: Vec2,
    /// Roll rate in `-1.0..=1.0`; positive rolls clockwise as seen by the pilot. Ignored in upright
    /// mode.
    pub roll: f32,
    /// Whether the boost key is held.
    pub boost: bool,
}

/// A free-flying camera (`THREE.FlyControls` analogue).
///
/// By default it has no fixed up direction: it can loop and roll. With
/// [`Self::with_upright`] it behaves like a first-person camera instead: yaw turns about world
/// `+Y`, pitch stops short of straight up and down, and the horizon stays level.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlyControls {
    /// Eye position.
    pub position: Vec3,
    /// World-space velocity in units per second.
    pub velocity: Vec3,
    /// Cruise speed at full thrust, in units per second.
    pub speed: f32,
    /// Speed multiplier while [`FlyInput::boost`] is held.
    pub boost: f32,
    /// How fast velocity closes on the commanded velocity, per second (`0` makes it instant).
    pub response: f32,
    /// Radians turned per pixel of [`FlyInput::look`].
    pub look_speed: f32,
    /// Radians rolled per second at full [`FlyInput::roll`].
    pub roll_speed: f32,
    /// Vertical field of view in radians.
    pub fov_y: f32,
    /// Near and far clip distances.
    pub clip: (f32, f32),
    upright: bool,
    orientation: Quat,
}

impl FlyControls {
    /// A camera at `position` looking toward `target`, level with the horizon.
    pub fn new(position: Vec3, target: Vec3) -> Self {
        let forward = (target - position).normalize_or(Vec3::NEG_Z);
        let right = forward.cross(Vec3::Y).normalize_or(Vec3::X);
        let up = right.cross(forward);
        Self {
            position,
            velocity: Vec3::ZERO,
            speed: 5.0,
            boost: 4.0,
            response: 8.0,
            look_speed: 0.003,
            roll_speed: 1.2,
            fov_y: 0.9,
            clip: (0.05, 2000.0),
            upright: false,
            orientation: unit(Quat::from_mat3(&Mat3::from_cols(right, up, -forward))),
        }
    }

    /// Sets cruise speed in units per second.
    #[must_use]
    pub fn with_speed(mut self, speed: f32) -> Self {
        self.speed = speed.max(0.0);
        self
    }

    /// Sets vertical field of view in radians.
    #[must_use]
    pub fn with_fov_y(mut self, fov_y: f32) -> Self {
        self.fov_y = fov_y;
        self
    }

    /// Chooses first-person behavior (`true`: level horizon, clamped pitch, no roll) or free
    /// flight (`false`, the default).
    #[must_use]
    pub fn with_upright(mut self, upright: bool) -> Self {
        self.upright = upright;
        if upright {
            self.level();
        }
        self
    }

    /// Whether the camera keeps a level horizon.
    pub const fn is_upright(&self) -> bool {
        self.upright
    }

    /// Camera-to-world orientation: `-Z` is forward, `+Y` is up on screen.
    pub const fn orientation(&self) -> Quat {
        self.orientation
    }

    /// Unit view direction.
    pub fn forward(&self) -> Vec3 {
        self.orientation * Vec3::NEG_Z
    }

    /// Advances the camera by `dt` seconds under `input`.
    ///
    /// Velocity eases toward the commanded velocity exponentially and position is integrated in
    /// closed form, so under steady thrust with no look or roll input the path does not depend on
    /// how `dt` is subdivided. Turning is applied once at the start of each step, so a turning
    /// path does depend on the step size. A `dt` that is negative or not finite is skipped.
    pub fn step(&mut self, input: &FlyInput, dt: f32) {
        let dt = step_dt(dt);
        self.turn(input, dt);

        let thrust = Vec3::new(input.thrust.x, input.thrust.y, -input.thrust.z);
        let thrust = if thrust.is_finite() {
            thrust.clamp_length_max(1.0)
        } else {
            Vec3::ZERO
        };
        let boost = if input.boost { self.boost } else { 1.0 };
        let commanded = self.orientation * thrust * self.speed * boost;

        let excess = self.velocity - commanded;
        if self.response > 0.0 {
            let decay = (-self.response * dt).exp();
            self.position += commanded * dt + excess * (1.0 - decay) / self.response;
            self.velocity = commanded + excess * decay;
        } else {
            self.position += commanded * dt;
            self.velocity = commanded;
        }
        if commanded == Vec3::ZERO && self.velocity.length_squared() < 1e-8 {
            self.velocity = Vec3::ZERO;
        }
    }

    fn turn(&mut self, input: &FlyInput, dt: f32) {
        let look = if input.look.is_finite() {
            input.look
        } else {
            Vec2::ZERO
        };
        let yaw = -look.x * self.look_speed;
        let pitch = -look.y * self.look_speed;
        if self.upright {
            let current = self.forward().y.clamp(-1.0, 1.0).asin();
            let wanted = (current + pitch).clamp(-UPRIGHT_PITCH_LIMIT, UPRIGHT_PITCH_LIMIT);
            self.orientation = unit(
                Quat::from_rotation_y(yaw)
                    * self.orientation
                    * Quat::from_rotation_x(wanted - current),
            );
            self.level();
        } else {
            let roll = -input.roll.clamp(-1.0, 1.0) * self.roll_speed * dt;
            self.orientation = unit(
                self.orientation
                    * Quat::from_rotation_y(yaw)
                    * Quat::from_rotation_x(pitch)
                    * Quat::from_rotation_z(roll),
            );
        }
    }

    /// Removes roll, keeping the view direction.
    fn level(&mut self) {
        let forward = self.forward();
        let right = forward
            .cross(Vec3::Y)
            .normalize_or(self.orientation * Vec3::X);
        let up = right.cross(forward);
        self.orientation = unit(Quat::from_mat3(&Mat3::from_cols(right, up, -forward)));
    }

    /// Whether the camera has stopped moving (speed at most `eps`).
    pub fn is_settled(&self, eps: f32) -> bool {
        self.velocity.length() <= eps
    }

    /// The current camera for a viewport of `aspect` (width / height).
    pub fn camera(&self, aspect: f32) -> Camera {
        Camera::perspective(
            self.position,
            self.position + self.forward(),
            self.orientation * Vec3::Y,
            self.fov_y,
            aspect,
            self.clip.0,
            self.clip.1,
        )
    }
}
