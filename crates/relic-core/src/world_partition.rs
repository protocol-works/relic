//! Deterministic, GPU- and UI-free Open-World Spatial Cell Streaming & Hierarchical
//! Level-of-Detail (HLOD) partitioning ([`WorldPartition`], [`WorldPartitionConfig`],
//! [`CellCoord`], [`CellState`], [`CellAssetRef`], [`CellTransition`], [`WorldPartitionStats`]).
//!
//! Designed to pair directly with double-precision [`WorldOrigin`](crate::WorldOrigin) (`DVec3`)
//! floating-origin rebasing and `.relicpack` [`AssetBundle`](crate::AssetBundle) containers so
//! multi-kilometre open worlds stream detailed cells in and out under bounded per-frame hitch
//! budgets (`max_loads_per_step`, `max_unloads_per_step`), hysteresis bands
//! (`unload_radius > load_radius`), forward view-cone priority (`camera_cone_bias`), and automatic
//! mid-range HLOD proxy swaps (`hlod_distance`).
//!
//! ```
//! use glam::{DVec3, Vec3};
//! use relic_core::{
//!     CellAssetRef, CellCoord, CellTransition, WorldPartition, WorldPartitionConfig,
//! };
//!
//! let config = WorldPartitionConfig::new()
//!     .with_cell_size(200.0)
//!     .with_hlod_distance(350.0)
//!     .with_load_radius(750.0)
//!     .with_unload_radius(850.0)
//!     .with_max_loads_per_step(4);
//!
//! let mut partition = WorldPartition::new(config);
//! for z in -2..=2 {
//!     for x in -2..=2 {
//!         let coord = CellCoord::new(x, z);
//!         partition.register_cell(coord, CellAssetRef::procedural_for_coord(coord, 0x5EED));
//!     }
//! }
//!
//! let transitions = partition.step(DVec3::new(100.0, 0.0, 100.0), Vec3::NEG_Z);
//! assert!(!transitions.is_empty());
//! assert!(transitions.len() <= 4);
//! assert!(transitions.iter().any(|t| matches!(t, CellTransition::LoadDetail(_))));
//! ```

mod bundle_bridge;
mod config;
mod manager;
mod state;

#[cfg(test)]
mod tests;

pub use bundle_bridge::spawn_bundle_entry_anchored;
pub use config::{
    CellAssetRef, CellCoord, DEFAULT_CAMERA_CONE_BIAS, DEFAULT_MAX_LOADS_PER_STEP,
    DEFAULT_MAX_UNLOADS_PER_STEP, DEFAULT_PARTITION_CELL_SIZE, DEFAULT_PARTITION_HLOD_DISTANCE,
    DEFAULT_PARTITION_LOAD_RADIUS, DEFAULT_PARTITION_UNLOAD_RADIUS, MIN_PARTITION_CELL_SIZE,
    WorldPartitionConfig,
};
pub use manager::{RegisteredCell, WorldPartition};
pub use state::{
    CellState, CellStepBudget, CellTransition, WorldPartitionStats, compute_cell_priority,
    step_cell_state,
};
