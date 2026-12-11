//! Ground-plane map camera.

use glam::{Vec2, Vec3};
use relic_core::Camera;

use super::{PointerButton, PointerEvent, clip_planes, distance_range, ordered_limits, step_dt};
use crate::{SpringValue, SpringVec3};

/// Ground hits farther than this many camera distances away are ignored: near the horizon one
/// pixel spans an unbounded stretch of ground.
const MAX_REACH: f32 = 60.0;

/// Pitch range, in radians, that keeps the eye above the ground and off the vertical.
const PITCH_RANGE: (f32, f32) = (0.01, 1.56);

/// Phase of a pointer drag on [`MapControls`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum MapDrag {
    /// No button is held.
    #[default]
    Idle,
    /// The ground is being dragged.
    Panning {
        /// Ground point picked at press; it stays under the cursor for the whole drag.
        anchor: Vec3,
    },
    /// The view is being turned about the focus.
    Rotating {
        /// Cursor position of the previous event, in pixels.
        last: Vec2,
    },
}

/// What a [`MapDrag`] transition asks the rig to do.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum MapEffect {
    None,
    /// Translate the focus by this world-space offset.
    Pan(Vec3),
    /// Turn by this cursor movement in pixels.
    Rotate(Vec2),
}

impl MapDrag {
    /// Advances the drag for `event`. `ground` maps a cursor position to the ground point under
    /// it, if the cursor is over ground.
    pub(super) fn transition(
        self,
        event: PointerEvent,
        ground: impl Fn(Vec2) -> Option<Vec3>,
    ) -> (Self, MapEffect) {
        match (self, event) {
            (_, PointerEvent::Release) => (Self::Idle, MapEffect::None),
            (_, PointerEvent::Press { button, cursor }) => {
                let next = match button {
                    PointerButton::Primary => {
                        ground(cursor).map_or(Self::Idle, |anchor| Self::Panning { anchor })
                    }
                    PointerButton::Secondary => Self::Rotating { last: cursor },
                };
                (next, MapEffect::None)
            }
            (Self::Idle, PointerEvent::Move { .. }) => (Self::Idle, MapEffect::None),
            (Self::Panning { anchor }, PointerEvent::Move { cursor }) => {
                let effect =
                    ground(cursor).map_or(MapEffect::None, |hit| MapEffect::Pan(anchor - hit));
                (self, effect)
            }
            (Self::Rotating { last }, PointerEvent::Move { cursor }) => (
                Self::Rotating { last: cursor },
                MapEffect::Rotate(cursor - last),
            ),
        }
    }
}

/// A camera that looks down at a horizontal ground plane (`THREE.MapControls` analogue).
///
/// Primary drag pans: the ground point picked at press stays under the cursor. Secondary drag
/// turns about the focus within [`Self::pitch_limits`]. [`Self::zoom_at`] zooms toward the ground
/// point under the cursor. The focus always lies on the plane `y = ground_height`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MapControls {
    /// Point on the ground the camera looks at.
    pub focus: SpringVec3,
    /// Rotation about world `+Y`, radians.
    pub yaw: SpringValue,
    /// Elevation above the horizon, radians.
    pub pitch: SpringValue,
    /// Eye distance from the focus.
    pub distance: SpringValue,
    /// Vertical field of view in radians.
    pub fov_y: f32,
    /// Pitch limits `(min, max)` in radians. Read in either order and kept inside `0.01..=1.56`,
    /// so the eye stays above the ground and never looks exactly straight down.
    pub pitch_limits: (f32, f32),
    /// Distance limits `(min, max)` in world units. Read in either order, and never closer than
    /// `1e-3`.
    pub distance_limits: (f32, f32),
    /// Radians turned per pixel of secondary drag.
    pub rotate_speed: f32,
    ground_height: f32,
    drag: MapDrag,
}

impl MapControls {
    /// A camera `distance` away from `focus`, looking north (`-Z`) and down at about 50°. The
    /// ground plane passes through `focus`.
    pub fn new(focus: Vec3, distance: f32) -> Self {
        Self {
            focus: SpringVec3::critical(focus, 70.0),
            yaw: SpringValue::critical(0.0, 90.0),
            pitch: SpringValue::critical(0.9, 90.0),
            distance: SpringValue::critical(distance, 70.0),
            fov_y: 0.75,
            pitch_limits: (0.2, 1.5),
            distance_limits: (0.1, 10_000.0),
            rotate_speed: 0.005,
            ground_height: focus.y,
            drag: MapDrag::Idle,
        }
    }

    /// Sets the starting yaw and pitch in radians (pitch is clamped to the limits).
    #[must_use]
    pub fn with_yaw_pitch(mut self, yaw: f32, pitch: f32) -> Self {
        let (lo, hi) = ordered_limits(self.pitch_limits, PITCH_RANGE);
        self.yaw.snap(yaw);
        self.pitch.snap(pitch.clamp(lo, hi));
        self
    }

    /// Sets vertical field of view in radians.
    #[must_use]
    pub fn with_fov_y(mut self, fov_y: f32) -> Self {
        self.fov_y = fov_y;
        self
    }

    /// Sets `(min, max)` pitch limits in radians, kept inside `0.01..=1.56` so the camera stays
    /// above the ground and never looks exactly straight down. A NaN bound counts as no bound on that side.
    #[must_use]
    pub fn with_pitch_limits(mut self, min: f32, max: f32) -> Self {
        let (lo, hi) = ordered_limits((min, max), PITCH_RANGE);
        self.pitch_limits = (lo, hi);
        self.pitch.snap(self.pitch.target.clamp(lo, hi));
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

    /// Moves the ground plane (and the focus with it) to `y = height`.
    #[must_use]
    pub fn with_ground_height(mut self, height: f32) -> Self {
        self.ground_height = height;
        let focus = self.focus.target.with_y(height);
        self.focus.snap(focus);
        self
    }

    /// Height of the ground plane.
    pub const fn ground_height(&self) -> f32 {
        self.ground_height
    }

    /// Current drag phase.
    pub const fn drag(&self) -> MapDrag {
        self.drag
    }

    /// Feeds a pointer event. `viewport` is the viewport size in pixels. An event whose cursor
    /// is not finite is ignored.
    pub fn pointer(&mut self, event: PointerEvent, viewport: Vec2) {
        if !event.has_finite_cursor() {
            return;
        }
        let (drag, effect) = self
            .drag
            .transition(event, |cursor| self.ground_point(cursor, viewport));
        self.drag = drag;
        match effect {
            MapEffect::None => {}
            MapEffect::Pan(offset) => self.focus.target += offset.with_y(0.0),
            MapEffect::Rotate(pixels) => {
                self.rotate_by(-pixels.x * self.rotate_speed, pixels.y * self.rotate_speed);
            }
        }
    }

    /// The ground point under `cursor` for the camera's goal pose, or `None` when the cursor is
    /// above the horizon or the hit is too far away to be useful.
    pub fn ground_point(&self, cursor: Vec2, viewport: Vec2) -> Option<Vec3> {
        let aspect = viewport.x.max(1.0) / viewport.y.max(1.0);
        let ray = self
            .goal_camera(aspect)
            .screen_ray(cursor.x, cursor.y, viewport.x, viewport.y);
        let t = ray.intersect_plane(Vec3::Y, self.ground_height)?;
        (t <= MAX_REACH * self.distance.target).then(|| ray.at(t).with_y(self.ground_height))
    }

    /// Multiplies the distance by `factor` (below `1.0` zooms in) while keeping the ground point
    /// under `cursor` where it is on screen. Falls back to [`Self::zoom_by`] when the cursor is
    /// not over ground.
    pub fn zoom_at(&mut self, cursor: Vec2, viewport: Vec2, factor: f32) {
        let pivot = self.ground_point(cursor, viewport);
        let before = self.distance.target;
        self.zoom_by(factor);
        if let Some(pivot) = pivot
            && before > 0.0
        {
            // Scaling the whole rig about the pivot leaves the pivot's screen position unchanged.
            let applied = self.distance.target / before;
            self.focus.target = pivot + (self.focus.target - pivot) * applied;
        }
    }

    /// Multiplies the distance by `factor`, clamped to [`Self::distance_limits`].
    pub fn zoom_by(&mut self, factor: f32) {
        let (lo, hi) = distance_range(self.distance_limits);
        self.distance.target = (self.distance.target * factor.max(0.0)).clamp(lo, hi);
    }

    /// Slides the focus along the ground by `right` and `forward` world units relative to the
    /// current heading (for arrow keys or screen-edge scrolling).
    pub fn pan_by(&mut self, right: f32, forward: f32) {
        let (sin, cos) = self.yaw.target.sin_cos();
        self.focus.target +=
            Vec3::new(cos, 0.0, -sin) * right + Vec3::new(-sin, 0.0, -cos) * forward;
    }

    /// Adds `(d_yaw, d_pitch)` radians (pitch is clamped to [`Self::pitch_limits`]).
    pub fn rotate_by(&mut self, d_yaw: f32, d_pitch: f32) {
        let (lo, hi) = ordered_limits(self.pitch_limits, PITCH_RANGE);
        self.yaw.target += d_yaw;
        self.pitch.target = (self.pitch.target + d_pitch).clamp(lo, hi);
    }

    /// Advances the easing by `dt` seconds. A `dt` that is negative or not finite is skipped.
    pub fn step(&mut self, dt: f32) {
        let dt = step_dt(dt);
        self.focus.step(dt);
        self.yaw.step(dt);
        self.pitch.step(dt);
        self.distance.step(dt);
    }

    /// Whether the camera has reached its goal pose within `eps`.
    pub fn is_settled(&self, eps: f32) -> bool {
        self.focus.is_settled(eps)
            && self.yaw.is_settled(eps)
            && self.pitch.is_settled(eps)
            && self.distance.is_settled(eps)
    }

    /// Current eye position.
    pub fn eye(&self) -> Vec3 {
        eye(
            self.focus.value,
            self.yaw.value,
            self.pitch.value,
            self.distance.value,
        )
    }

    /// The current camera for a viewport of `aspect` (width / height).
    pub fn camera(&self, aspect: f32) -> Camera {
        let (near, far) = clip_planes(self.distance.value);
        Camera::perspective(
            self.eye(),
            self.focus.value,
            Vec3::Y,
            self.fov_y,
            aspect,
            near,
            far,
        )
    }

    /// The camera once every spring has settled. Cursor picking uses this pose so that a burst
    /// of events composes exactly, whatever the easing is doing.
    fn goal_camera(&self, aspect: f32) -> Camera {
        let (near, far) = clip_planes(self.distance.target);
        let focus = self.focus.target;
        let eye = eye(
            focus,
            self.yaw.target,
            self.pitch.target,
            self.distance.target,
        );
        Camera::perspective(eye, focus, Vec3::Y, self.fov_y, aspect, near, far)
    }
}

fn eye(focus: Vec3, yaw: f32, pitch: f32, distance: f32) -> Vec3 {
    let (sin_yaw, cos_yaw) = yaw.sin_cos();
    let (sin_pitch, cos_pitch) = pitch.sin_cos();
    focus + Vec3::new(sin_yaw * cos_pitch, sin_pitch, cos_yaw * cos_pitch) * distance
}
