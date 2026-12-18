//! Tracked XR hand controller poses and digital/analog inputs ([`XrHand`], [`XrButtons`],
//! [`XrControllerState`]).

use std::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign};

use glam::Vec2;

use super::XrPose;
use crate::camera::Ray;

/// Handedness of a tracked XR motion controller.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum XrHand {
    /// Left hand controller.
    Left,
    /// Right hand controller.
    Right,
}

impl XrHand {
    /// Both hands in `[Left, Right]` order.
    pub const ALL: [Self; 2] = [Self::Left, Self::Right];

    /// Zero-based hand index (`0` for [`Self::Left`], `1` for [`Self::Right`]).
    #[inline]
    pub const fn index(self) -> usize {
        match self {
            Self::Left => 0,
            Self::Right => 1,
        }
    }
}

/// Compact digital button bitmask for an [`XrControllerState`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct XrButtons(u32);

impl XrButtons {
    /// No buttons pressed.
    pub const NONE: Self = Self(0);
    /// Primary face button (`A` on right Touch, `X` on left Touch).
    pub const PRIMARY: Self = Self(1 << 0);
    /// Secondary face button (`B` on right Touch, `Y` on left Touch).
    pub const SECONDARY: Self = Self(1 << 1);
    /// Thumbstick / trackpad click.
    pub const THUMBSTICK_CLICK: Self = Self(1 << 2);
    /// Application menu button.
    pub const MENU: Self = Self(1 << 3);
    /// Capacitive touch on the index trigger.
    pub const TRIGGER_TOUCH: Self = Self(1 << 4);
    /// Capacitive touch on the thumbstick / trackpad.
    pub const THUMBSTICK_TOUCH: Self = Self(1 << 5);
    /// Digital click threshold reached on the index trigger.
    pub const TRIGGER_CLICK: Self = Self(1 << 6);
    /// Digital click threshold reached on the grip squeeze.
    pub const SQUEEZE_CLICK: Self = Self(1 << 7);

    /// Wraps raw button bits.
    #[inline]
    pub const fn from_bits(bits: u32) -> Self {
        Self(bits)
    }

    /// Underlying raw `u32` bitmask.
    #[inline]
    pub const fn bits(self) -> u32 {
        self.0
    }

    /// Returns `true` if no buttons are active.
    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Returns `true` when every button flag in `other` is pressed in `self`.
    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// Returns `self` with `other` flags set.
    #[inline]
    #[must_use]
    pub const fn with(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

impl BitOr for XrButtons {
    type Output = Self;
    #[inline]
    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

impl BitOrAssign for XrButtons {
    #[inline]
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

impl BitAnd for XrButtons {
    type Output = Self;
    #[inline]
    fn bitand(self, rhs: Self) -> Self {
        Self(self.0 & rhs.0)
    }
}

impl BitAndAssign for XrButtons {
    #[inline]
    fn bitand_assign(&mut self, rhs: Self) {
        self.0 &= rhs.0;
    }
}

/// Snapshot of one tracked XR hand controller's poses and analog/digital inputs for a frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct XrControllerState {
    /// Which hand this controller represents.
    pub hand: XrHand,
    /// Whether this controller is currently active and bound in the XR session.
    pub active: bool,
    /// Pointing / laser aim pose (`-Z` along the pointing ray), if tracked this frame.
    pub aim_pose: Option<XrPose>,
    /// Palm / grip pose for attached hand or tool geometry, if tracked this frame.
    pub grip_pose: Option<XrPose>,
    /// Analog index-finger trigger pull in `0.0..=1.0`.
    pub trigger: f32,
    /// Analog grip / middle-finger squeeze in `0.0..=1.0`.
    pub squeeze: f32,
    /// 2D thumbstick deflection in `-1.0..=1.0` (`+X` right, `+Y` forward).
    pub thumbstick: Vec2,
    /// Pressed / touched digital button flags.
    pub buttons: XrButtons,
}

impl XrControllerState {
    /// Disconnected / untracked default state for `hand`.
    #[inline]
    pub const fn inactive(hand: XrHand) -> Self {
        Self {
            hand,
            active: false,
            aim_pose: None,
            grip_pose: None,
            trigger: 0.0,
            squeeze: 0.0,
            thumbstick: Vec2::ZERO,
            buttons: XrButtons::NONE,
        }
    }

    /// Active controller state for `hand` with neutral inputs and no poses yet assigned.
    #[inline]
    pub const fn new(hand: XrHand) -> Self {
        Self {
            active: true,
            ..Self::inactive(hand)
        }
    }

    /// Sets the pointing / laser [`Self::aim_pose`].
    #[inline]
    #[must_use]
    pub const fn with_aim_pose(mut self, pose: Option<XrPose>) -> Self {
        self.aim_pose = pose;
        self
    }

    /// Sets the palm [`Self::grip_pose`].
    #[inline]
    #[must_use]
    pub const fn with_grip_pose(mut self, pose: Option<XrPose>) -> Self {
        self.grip_pose = pose;
        self
    }

    /// Sets the analog trigger value, clamped to `0.0..=1.0`.
    #[inline]
    #[must_use]
    pub fn with_trigger(mut self, trigger: f32) -> Self {
        self.trigger = if trigger.is_finite() {
            trigger.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self
    }

    /// Sets the analog squeeze value, clamped to `0.0..=1.0`.
    #[inline]
    #[must_use]
    pub fn with_squeeze(mut self, squeeze: f32) -> Self {
        self.squeeze = if squeeze.is_finite() {
            squeeze.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self
    }

    /// Sets the 2D thumbstick deflection, each axis clamped to `-1.0..=1.0`.
    #[inline]
    #[must_use]
    pub fn with_thumbstick(mut self, thumbstick: Vec2) -> Self {
        let x = if thumbstick.x.is_finite() {
            thumbstick.x.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let y = if thumbstick.y.is_finite() {
            thumbstick.y.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        self.thumbstick = Vec2::new(x, y);
        self
    }

    /// Sets the digital [`XrButtons`] bitmask.
    #[inline]
    #[must_use]
    pub const fn with_buttons(mut self, buttons: XrButtons) -> Self {
        self.buttons = buttons;
        self
    }

    /// World-space pointing [`Ray`] along [`Self::aim_pose`], when active and tracked.
    #[inline]
    pub fn aim_ray(&self) -> Option<Ray> {
        self.active
            .then_some(self.aim_pose)
            .flatten()
            .map(XrPose::ray)
    }

    /// Transforms both aim and grip poses from tracking space into world space via `origin`.
    #[inline]
    #[must_use]
    pub fn transformed_by(mut self, origin: XrPose) -> Self {
        self.aim_pose = self.aim_pose.map(|p| origin.transform_pose(p));
        self.grip_pose = self.grip_pose.map(|p| origin.transform_pose(p));
        self
    }
}
