//! # relic-physics
//!
//! Deterministic damped springs and spring-eased orbit camera helpers for
//! [Relic](https://github.com/protocol-works/relic):
//!
//! * [`SpringValue`] and [`SpringVec3`] — 1D and 3D damped springs integrated with fixed
//!   sub-steps (≤ 1/240 s) so stiff and elastic springs stay stable at any framerate.
//! * [`SpringCamera`] — smooth damped orbit, pan, and zoom camera controller.
//!
//! Everything here is a pure function of the `dt` inputs you feed it: no clocks, no global RNG.
//!
//! ```
//! use relic_physics::{SpringCamera, SpringValue};
//! use glam::Vec3;
//!
//! let mut pulse = SpringValue::underdamped(0.0, 140.0, 0.45);
//! pulse.impulse(6.0);
//! assert!(pulse.step(1.0 / 60.0) > 0.0);
//!
//! let mut rig = SpringCamera::new(Vec3::ZERO, 0.4, 0.3, 10.0);
//! rig.orbit_by(0.25, -0.1);
//! rig.step(1.0 / 60.0);
//! let cam = rig.camera(16.0 / 9.0);
//! assert!(cam.eye.length() > 9.0);
//! ```

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod spring;

pub use spring::{SpringCamera, SpringValue, SpringVec3};

/// Re-export of the math library used in this crate's public API.
pub use relic_core::glam;
