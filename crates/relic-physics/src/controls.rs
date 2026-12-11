//! Interactive camera rigs that complement the orbiting [`SpringCamera`](crate::SpringCamera):
//!
//! * [`MapControls`] — pans across a ground plane, zooms toward the cursor, and turns within
//!   pitch limits. For maps, level editors, and strategy cameras.
//! * [`ArcballControls`] — rotates freely about a focus point with no preferred up direction, so
//!   it never locks at the poles. For inspecting a model from any side.
//! * [`FlyControls`] — free flight from thrust and look input. For walkthroughs.
//!
//! The rigs are host-independent: they take cursor positions in pixels, wheel factors, and thrust
//! axes, and return a [`relic_core::Camera`]. Each one eases toward its goal and reports
//! `is_settled`, so a host can stop redrawing once motion ends. Time only advances through
//! `step(dt)`; identical input and `dt` sequences give identical cameras.
//!
//! Pointer drags are explicit state machines ([`MapDrag`], [`ArcballDrag`]) advanced by pure
//! transition functions; the rigs apply the effect each transition returns.
//!
//! ```
//! use glam::{Vec2, Vec3};
//! use relic_physics::{MapControls, PointerButton, PointerEvent};
//!
//! let viewport = Vec2::new(1280.0, 720.0);
//! let mut map = MapControls::new(Vec3::ZERO, 20.0);
//!
//! // Drag the ground 200 px to the right, then zoom in on the cursor.
//! let press = PointerEvent::Press { button: PointerButton::Primary, cursor: Vec2::new(640.0, 400.0) };
//! map.pointer(press, viewport);
//! map.pointer(PointerEvent::Move { cursor: Vec2::new(840.0, 400.0) }, viewport);
//! map.pointer(PointerEvent::Release, viewport);
//! map.zoom_at(Vec2::new(840.0, 400.0), viewport, 0.8);
//!
//! // Ease toward the goal; a host redraws only while `is_settled` is false.
//! for _ in 0..240 {
//!     map.step(1.0 / 60.0);
//! }
//! assert!(map.is_settled(1e-3));
//! let camera = map.camera(viewport.x / viewport.y);
//! assert!(camera.target.x < 0.0, "dragging the ground right moves the view left");
//! ```

mod arcball;
mod fly;
mod map;
#[cfg(test)]
mod tests;

use glam::Vec2;

pub use arcball::{ArcballControls, ArcballDrag, arcball_point};
pub use fly::{FlyControls, FlyInput};
pub use map::{MapControls, MapDrag};

/// Pointer button of a [`PointerEvent::Press`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PointerButton {
    /// Left mouse button, or a one-finger touch.
    Primary,
    /// Right mouse button, or a two-finger touch.
    Secondary,
}

/// Pointer input for [`MapControls::pointer`] and [`ArcballControls::pointer`]. Cursor positions
/// are in pixels from the viewport's top-left corner.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PointerEvent {
    /// A button went down at `cursor`.
    Press {
        /// Which button.
        button: PointerButton,
        /// Cursor position in pixels.
        cursor: Vec2,
    },
    /// The cursor moved to `cursor`.
    Move {
        /// Cursor position in pixels.
        cursor: Vec2,
    },
    /// The button was released or the pointer was cancelled.
    Release,
}

impl PointerEvent {
    /// Whether the event's cursor position, if it carries one, is finite. The rigs drop events
    /// that fail this, so one bad sample from a host cannot poison a drag.
    fn has_finite_cursor(self) -> bool {
        match self {
            Self::Press { cursor, .. } | Self::Move { cursor } => cursor.is_finite(),
            Self::Release => true,
        }
    }
}

/// Smallest eye distance a rig allows, in world units.
const MIN_DISTANCE: f32 = 1e-3;

/// The time a rig advances by for a `step(dt)` call: `dt` when it is finite and positive,
/// otherwise zero, so a bad frame time skips the step instead of poisoning the pose.
fn step_dt(dt: f32) -> f32 {
    if dt.is_finite() { dt.max(0.0) } else { 0.0 }
}

/// `limits` in ascending order with both ends inside `range`, which makes the result safe to
/// pass to `f32::clamp` whatever a host wrote into a public limit field. A NaN bound counts as
/// no bound on that side: it is replaced by the matching end of `range`.
fn ordered_limits((a, b): (f32, f32), range: (f32, f32)) -> (f32, f32) {
    let a = if a.is_nan() { range.0 } else { a };
    let b = if b.is_nan() { range.1 } else { b };
    (
        a.min(b).clamp(range.0, range.1),
        a.max(b).clamp(range.0, range.1),
    )
}

/// Distance limits as [`ordered_limits`], never closer than [`MIN_DISTANCE`].
fn distance_range(limits: (f32, f32)) -> (f32, f32) {
    ordered_limits(limits, (MIN_DISTANCE, f32::INFINITY))
}

/// Near and far clip distances for a camera `distance` away from what it looks at.
fn clip_planes(distance: f32) -> (f32, f32) {
    let d = distance.max(0.1);
    ((d * 0.01).max(0.01), d * 20.0 + 50.0)
}
