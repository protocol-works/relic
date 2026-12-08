//! # relic-physics
//!
//! Small, deterministic motion helpers for [Relic](https://github.com/protocol-works/relic):
//!
//! * [`SpringValue`], [`SpringVec3`], [`SpringCamera`] — stable damped springs and a
//!   spring-eased orbit camera.
//! * [`VoxelScatterSim`] — knock voxels loose, fling them with gravity and tumble, then regrow
//!   them in place or rebuild them on demand.
//!
//! Everything here is a pure function of the inputs you feed it: no clocks, no global RNG.
//!
//! ```
//! use relic_physics::{ScatterConfig, VoxelScatterSim, CubeState};
//! use glam::Vec3;
//!
//! let homes: Vec<Vec3> = (0..16).map(|i| Vec3::new(i as f32, 0.0, 0.0)).collect();
//! let mut sim = VoxelScatterSim::new(homes, ScatterConfig::default());
//! assert_eq!(sim.poke(8, 0.0), 7);
//! assert_eq!(sim.pose(8, 0.5).state, CubeState::Flying);
//! sim.step(10.0);
//! assert_eq!(sim.intact_count(10.0), 16);
//! ```

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod scatter;
pub mod spring;

pub use scatter::{
    CubePose, CubeState, Recovery, ScatterConfig, VoxelScatterSim, ease_out_back, nearest_indices,
};
pub use spring::{SpringCamera, SpringValue, SpringVec3};

/// Re-export of the math library used in this crate's public API.
pub use relic_core::glam;
