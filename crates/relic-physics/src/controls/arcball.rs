//! Free-rotation arcball camera.

use glam::{Quat, Vec2, Vec3};
use relic_core::Camera;

use super::{PointerButton, PointerEvent, clip_planes, distance_range, step_dt};
use crate::{SpringValue, SpringVec3};

/// Phase of a pointer drag on [`ArcballControls`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum ArcballDrag {
    /// No button is held.
    #[default]
    Idle,
    /// The virtual sphere is being turned.
    Rotating {
        /// Point on the unit sphere picked at press, in camera space.
        anchor: Vec3,
        /// Goal orientation at press; every move rotates from here, so error never accumulates.
        start: Quat,
    },
    /// The focus is being dragged in the view plane.
    Panning {
        /// Cursor position of the previous event, in pixels.
        last: Vec2,
    },
}

/// What an [`ArcballDrag`] transition asks the rig to do.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum ArcballEffect {
    None,
    /// Replace the goal orientation.
    Orient(Quat),
    /// Pan by this cursor movement in pixels.
    Pan(Vec2),
}

impl ArcballDrag {
    /// Advances the drag for `event`. `orientation` is the rig's goal orientation and `viewport`
    /// its size in pixels.
    pub(super) fn transition(
        self,
        event: PointerEvent,
        orientation: Quat,
        viewport: Vec2,
    ) -> (Self, ArcballEffect) {
        match (self, event) {
            (_, PointerEvent::Release) => (Self::Idle, ArcballEffect::None),
            (_, PointerEvent::Press { button, cursor }) => {
                let next = match button {
                    PointerButton::Primary => Self::Rotating {
                        anchor: arcball_point(cursor, viewport),
                        start: orientation,
                    },
                    PointerButton::Secondary => Self::Panning { last: cursor },
                };
                (next, ArcballEffect::None)
            }
            (Self::Idle, PointerEvent::Move { .. }) => (Self::Idle, ArcballEffect::None),
            (Self::Rotating { anchor, start }, PointerEvent::Move { cursor }) => {
                // Turning the camera by the inverse arc carries the grabbed point to the cursor.
                let arc = Quat::from_rotation_arc(anchor, arcball_point(cursor, viewport));
                (
                    self,
                    ArcballEffect::Orient((start * arc.inverse()).normalize()),
                )
            }
            (Self::Panning { last }, PointerEvent::Move { cursor }) => (
                Self::Panning { last: cursor },
                ArcballEffect::Pan(cursor - last),
            ),
        }
    }
}

/// Maps a cursor position to a unit vector on the arcball, in camera space (`+X` right, `+Y` up,
/// `+Z` toward the viewer).
///
/// The ball is centered in the viewport with a radius of half its shorter side. Inside, the
/// cursor lands on the sphere; outside, on a hyperbolic sheet that meets the sphere smoothly, so
/// dragging past the rim keeps turning the view about its axis instead of stalling.
pub fn arcball_point(cursor: Vec2, viewport: Vec2) -> Vec3 {
    let radius = (viewport.x.min(viewport.y) * 0.5).max(1.0);
    let x = (cursor.x - viewport.x * 0.5) / radius;
    let y = (viewport.y * 0.5 - cursor.y) / radius;
    let d2 = x * x + y * y;
    let z = if d2 <= 0.5 {
        (1.0 - d2).sqrt()
    } else {
        0.5 / d2.sqrt()
    };
    Vec3::new(x, y, z).normalize_or(Vec3::Z)
}

/// A camera that turns freely about a focus point (`THREE.ArcballControls` analogue).
///
/// Orientation is a quaternion with no fixed up direction, so there is no pole to lock at and the
/// horizon can roll. Primary drag turns the ball: the point grabbed at press follows the cursor.
/// Secondary drag pans in the view plane.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ArcballControls {
    /// Point the camera turns about.
    pub focus: SpringVec3,
    /// Eye distance from the focus.
    pub distance: SpringValue,
    /// Vertical field of view in radians.
    pub fov_y: f32,
    /// Distance limits `(min, max)` in world units. Read in either order, and never closer than
    /// `1e-3`.
    pub distance_limits: (f32, f32),
    /// How fast the orientation closes on its goal, per second (`0` turns easing off).
    pub responsiveness: f32,
    orientation: Quat,
    goal: Quat,
    drag: ArcballDrag,
}

impl ArcballControls {
    /// A camera `distance` away from `focus` on the `+Z` side, upright.
    pub fn new(focus: Vec3, distance: f32) -> Self {
        Self {
            focus: SpringVec3::critical(focus, 70.0),
            distance: SpringValue::critical(distance, 70.0),
            fov_y: 0.75,
            distance_limits: (0.1, 10_000.0),
            responsiveness: 18.0,
            orientation: Quat::IDENTITY,
            goal: Quat::IDENTITY,
            drag: ArcballDrag::Idle,
        }
    }

    /// Sets the camera-to-world orientation: the eye sits along its `+Z` axis and its `+Y` axis
    /// is up on screen.
    #[must_use]
    pub fn with_orientation(mut self, orientation: Quat) -> Self {
        let orientation = unit(orientation);
        self.orientation = orientation;
        self.goal = orientation;
        self
    }

    /// Starts upright at `(yaw, pitch)` radians, the same angles
    /// [`SpringCamera`](crate::SpringCamera) uses.
    #[must_use]
    pub fn with_yaw_pitch(self, yaw: f32, pitch: f32) -> Self {
        self.with_orientation(Quat::from_rotation_y(yaw) * Quat::from_rotation_x(-pitch))
    }

    /// Sets vertical field of view in radians.
    #[must_use]
    pub fn with_fov_y(mut self, fov_y: f32) -> Self {
        self.fov_y = fov_y;
        self
    }

    /// Sets `(min, max)` distance limits in world units.
    #[must_use]
    pub fn with_distance_limits(mut self, min: f32, max: f32) -> Self {
        let (lo, hi) = distance_range((min, max));
        self.distance_limits = (lo, hi);
        self.distance.snap(self.distance.target.clamp(lo, hi));
        self
    }

    /// Current camera-to-world orientation.
    pub const fn orientation(&self) -> Quat {
        self.orientation
    }

    /// Orientation the camera is easing toward.
    pub const fn goal_orientation(&self) -> Quat {
        self.goal
    }

    /// Current drag phase.
    pub const fn drag(&self) -> ArcballDrag {
        self.drag
    }

    /// Feeds a pointer event. `viewport` is the viewport size in pixels. An event whose cursor
    /// is not finite is ignored.
    pub fn pointer(&mut self, event: PointerEvent, viewport: Vec2) {
        if !event.has_finite_cursor() {
            return;
        }
        let (drag, effect) = self.drag.transition(event, self.goal, viewport);
        self.drag = drag;
        match effect {
            ArcballEffect::None => {}
            ArcballEffect::Orient(goal) => self.goal = goal,
            ArcballEffect::Pan(pixels) => self.pan_pixels(pixels.x, pixels.y, viewport.y),
        }
    }

    /// Applies `rotation`, expressed in camera space, to the goal orientation.
    pub fn rotate_by(&mut self, rotation: Quat) {
        self.goal = unit(self.goal * rotation);
    }

    /// Rolls the view about its own axis by `angle` radians (positive tilts the horizon
    /// clockwise on screen).
    pub fn roll_by(&mut self, angle: f32) {
        self.rotate_by(Quat::from_rotation_z(angle));
    }

    /// Multiplies the distance by `factor`, clamped to [`Self::distance_limits`].
    pub fn zoom_by(&mut self, factor: f32) {
        let (lo, hi) = distance_range(self.distance_limits);
        self.distance.target = (self.distance.target * factor.max(0.0)).clamp(lo, hi);
    }

    /// Moves the focus in the view plane so a point at the focus depth follows a
    /// `(dx_px, dy_px)` cursor drag.
    pub fn pan_pixels(&mut self, dx_px: f32, dy_px: f32, viewport_height: f32) {
        let world_per_px =
            self.distance.target * 2.0 * (self.fov_y * 0.5).tan() / viewport_height.max(1.0);
        let offset = self.goal * Vec3::new(-dx_px, dy_px, 0.0) * world_per_px;
        self.focus.target += offset;
    }

    /// Advances the easing by `dt` seconds. A `dt` that is negative or not finite is skipped.
    pub fn step(&mut self, dt: f32) {
        let dt = step_dt(dt);
        self.focus.step(dt);
        self.distance.step(dt);
        let blend = if self.responsiveness > 0.0 {
            1.0 - (-self.responsiveness * dt).exp()
        } else {
            1.0
        };
        self.orientation = unit(self.orientation.slerp(self.goal, blend));
        if remaining_angle(self.orientation, self.goal) < 1e-4 {
            self.orientation = self.goal;
        }
    }

    /// Whether the camera has reached its goal pose within `eps`.
    pub fn is_settled(&self, eps: f32) -> bool {
        (self.orientation == self.goal || remaining_angle(self.orientation, self.goal) <= eps)
            && self.focus.is_settled(eps)
            && self.distance.is_settled(eps)
    }

    /// Current eye position.
    pub fn eye(&self) -> Vec3 {
        self.focus.value + self.orientation * Vec3::Z * self.distance.value
    }

    /// The current camera for a viewport of `aspect` (width / height).
    pub fn camera(&self, aspect: f32) -> Camera {
        let (near, far) = clip_planes(self.distance.value);
        Camera::perspective(
            self.eye(),
            self.focus.value,
            self.orientation * Vec3::Y,
            self.fov_y,
            aspect,
            near,
            far,
        )
    }
}

/// Angle in radians of the rotation that takes `from` to `to`.
///
/// `Quat::angle_between` goes through `acos` of the dot product, which cannot tell angles below
/// about `7e-4` from zero: two equal quaternions whose length rounds a hair under one read as that
/// far apart. `atan2` of the delta's vector and scalar parts keeps full precision near zero.
fn remaining_angle(from: Quat, to: Quat) -> f32 {
    let delta = from.conjugate() * to;
    2.0 * delta.xyz().length().atan2(delta.w.abs())
}

/// Normalizes `q`, falling back to the identity for a zero or non-finite quaternion.
pub(super) fn unit(q: Quat) -> Quat {
    if q.is_finite() && q.length_squared() > 1e-12 {
        q.normalize()
    } else {
        Quat::IDENTITY
    }
}
