//! Spatial cell coordinates ([`CellCoord`]), cell asset references ([`CellAssetRef`]), and
//! hysteresis/budget configuration ([`WorldPartitionConfig`]).

use std::fmt;

use glam::DVec3;

use crate::bundle::MAX_BUNDLE_NAME_LEN;
use crate::origin::WorldOrigin;

/// Default square cell edge length in world metres (`200.0 m`).
pub const DEFAULT_PARTITION_CELL_SIZE: f64 = 200.0;

/// Default outer streaming radius in world metres (`850.0 m`) within which cells become resident.
pub const DEFAULT_PARTITION_LOAD_RADIUS: f64 = 850.0;

/// Default hysteresis outer unload radius in world metres (`950.0 m`, `> load_radius`).
pub const DEFAULT_PARTITION_UNLOAD_RADIUS: f64 = 950.0;

/// Default distance in world metres (`420.0 m`) at which resident cells swap from full detail to
/// simplified HLOD proxies.
pub const DEFAULT_PARTITION_HLOD_DISTANCE: f64 = 420.0;

/// Default maximum incoming cell loads / HLOD-to-detail promotions per step (`4`).
pub const DEFAULT_MAX_LOADS_PER_STEP: usize = 4;

/// Default maximum outgoing cell unloads / detail-to-HLOD demotions per step (`8`).
pub const DEFAULT_MAX_UNLOADS_PER_STEP: usize = 8;

/// Default forward view-cone priority boost (`0.5`).
pub const DEFAULT_CAMERA_CONE_BIAS: f32 = 0.5;

/// Minimum sanitized cell edge length in metres (`1.0 m`).
pub const MIN_PARTITION_CELL_SIZE: f64 = 1.0;

pub(super) const MIN_HYSTERESIS_MARGIN: f64 = 1.0e-3;

#[inline]
pub(super) fn sanitize_cell_size(cell_size: f64) -> f64 {
    if cell_size.is_finite() {
        cell_size.max(MIN_PARTITION_CELL_SIZE)
    } else {
        DEFAULT_PARTITION_CELL_SIZE
    }
}

#[inline]
fn clamp_f64_to_i32(v: f64) -> i32 {
    if !v.is_finite() {
        return 0;
    }
    let floored = v.floor();
    if floored <= f64::from(i32::MIN) {
        i32::MIN
    } else if floored >= f64::from(i32::MAX) {
        i32::MAX
    } else {
        floored as i32
    }
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Discrete 2D spatial grid coordinate (`x`, `z`) with an optional streaming `layer` (`0` by
/// default, e.g. for separating terrain/architecture, foliage, or interior streaming grids).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CellCoord {
    /// Streaming grid layer index (`0` = primary world layer).
    pub layer: u8,
    /// North–south (`+Z`) cell index.
    pub z: i32,
    /// East–west (`+X`) cell index.
    pub x: i32,
}

impl CellCoord {
    /// Creates a [`CellCoord`] on primary layer `0`.
    #[inline]
    #[must_use]
    pub const fn new(x: i32, z: i32) -> Self {
        Self { layer: 0, z, x }
    }

    /// Creates a [`CellCoord`] on explicit streaming `layer`.
    #[inline]
    #[must_use]
    pub const fn layered(x: i32, z: i32, layer: u8) -> Self {
        Self { layer, z, x }
    }

    /// Returns a copy of this coordinate assigned to streaming `layer`.
    #[inline]
    #[must_use]
    pub const fn with_layer(mut self, layer: u8) -> Self {
        self.layer = layer;
        self
    }

    /// Maps an absolute double-precision `world_pos` (`DVec3`) to its containing cell on layer `0`
    /// for a grid of `cell_size` metres.
    #[inline]
    #[must_use]
    pub fn from_world_pos(world_pos: DVec3, cell_size: f64) -> Self {
        Self::from_world_pos_layer(world_pos, cell_size, 0)
    }

    /// Maps an absolute double-precision `world_pos` (`DVec3`) to its containing cell on `layer`
    /// for a grid of `cell_size` metres.
    #[inline]
    #[must_use]
    pub fn from_world_pos_layer(world_pos: DVec3, cell_size: f64, layer: u8) -> Self {
        let size = sanitize_cell_size(cell_size);
        let x = clamp_f64_to_i32(world_pos.x / size);
        let z = clamp_f64_to_i32(world_pos.z / size);
        Self { layer, z, x }
    }

    /// Minimum `(x, 0.0, z)` corner of this cell in double-precision world metres.
    #[inline]
    #[must_use]
    pub fn world_min(self, cell_size: f64) -> DVec3 {
        let size = sanitize_cell_size(cell_size);
        DVec3::new(f64::from(self.x) * size, 0.0, f64::from(self.z) * size)
    }

    /// Horizontal center `((x + 0.5) * cell_size, 0.0, (z + 0.5) * cell_size)` of this cell in
    /// double-precision world metres.
    #[inline]
    #[must_use]
    pub fn world_center(self, cell_size: f64) -> DVec3 {
        let size = sanitize_cell_size(cell_size);
        DVec3::new(
            (f64::from(self.x) + 0.5) * size,
            0.0,
            (f64::from(self.z) + 0.5) * size,
        )
    }

    /// Double-precision [`WorldOrigin`] anchored at [`Self::world_center`], ready to attach to the
    /// cell's root group via [`crate::Scene::add_group_with_origin`].
    #[inline]
    #[must_use]
    pub fn world_origin(self, cell_size: f64) -> WorldOrigin {
        WorldOrigin::from_dvec3(self.world_center(cell_size))
    }

    /// Inclusive `(min_corner, max_corner)` horizontal XZ bounds (`y = 0.0`) of this cell in
    /// double-precision world metres.
    #[inline]
    #[must_use]
    pub fn world_bounds_xz(self, cell_size: f64) -> (DVec3, DVec3) {
        let size = sanitize_cell_size(cell_size);
        let min = DVec3::new(f64::from(self.x) * size, 0.0, f64::from(self.z) * size);
        let max = DVec3::new(min.x + size, 0.0, min.z + size);
        (min, max)
    }

    /// Double-precision horizontal XZ Euclidean distance in metres between `observer_pos` and
    /// [`Self::world_center`].
    #[inline]
    #[must_use]
    pub fn distance_xz(self, observer_pos: DVec3, cell_size: f64) -> f64 {
        if !observer_pos.x.is_finite() || !observer_pos.z.is_finite() {
            return f64::INFINITY;
        }
        let center = self.world_center(cell_size);
        (center.x - observer_pos.x).hypot(center.z - observer_pos.z)
    }

    /// Formats a deterministic `.relicpack` TOC entry identifier (`"{prefix}_{x}_{z}_{suffix}"`,
    /// or `"{prefix}_l{layer}_{x}_{z}_{suffix}"` when `layer > 0`) clamped to
    /// [`MAX_BUNDLE_NAME_LEN`].
    #[must_use]
    pub fn bundle_entry_name(self, prefix: &str, suffix: &str) -> String {
        let mut name = if self.layer == 0 {
            format!("{prefix}_{}_{}_{suffix}", self.x, self.z)
        } else {
            format!("{prefix}_l{}_{}_{}_{suffix}", self.layer, self.x, self.z)
        };
        if name.len() > MAX_BUNDLE_NAME_LEN {
            name.truncate(MAX_BUNDLE_NAME_LEN);
            while !name.is_char_boundary(name.len()) {
                let _ = name.pop();
            }
        }
        name
    }
}

impl fmt::Display for CellCoord {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.layer == 0 {
            write!(f, "({}, {})", self.x, self.z)
        } else {
            write!(f, "({}, {}, L{})", self.x, self.z, self.layer)
        }
    }
}

/// Asset source descriptor for a spatial cell, compatible with both `.relicpack`
/// [`crate::AssetBundle`] / [`crate::BundleReader`] entry names and deterministic procedural cell
/// generators.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum CellAssetRef {
    /// Named entries inside a `.relicpack` asset bundle container.
    Bundle {
        /// TOC entry name for the full-detail cell scene or mesh.
        detail_entry: String,
        /// Optional TOC entry name for the simplified mid-range HLOD proxy scene or mesh.
        hlod_entry: Option<String>,
    },
    /// Deterministic procedural cell generator parameters.
    Procedural {
        /// Biome or architectural archetype index selected for this cell.
        archetype: u32,
        /// Deterministic 64-bit procedural seed unique to this cell.
        seed: u64,
    },
}

impl CellAssetRef {
    /// References a `.relicpack` detail entry without a separate HLOD bundle entry.
    #[inline]
    #[must_use]
    pub fn bundle(detail_entry: impl Into<String>) -> Self {
        Self::Bundle {
            detail_entry: detail_entry.into(),
            hlod_entry: None,
        }
    }

    /// References paired `.relicpack` full-detail and HLOD proxy entries.
    #[inline]
    #[must_use]
    pub fn bundle_with_hlod(
        detail_entry: impl Into<String>,
        hlod_entry: impl Into<String>,
    ) -> Self {
        Self::Bundle {
            detail_entry: detail_entry.into(),
            hlod_entry: Some(hlod_entry.into()),
        }
    }

    /// Builds canonical `.relicpack` `"detail"` and `"hlod"` entry names for `coord` under
    /// `prefix` (see [`CellCoord::bundle_entry_name`]).
    #[inline]
    #[must_use]
    pub fn bundle_for_coord(prefix: &str, coord: CellCoord) -> Self {
        Self::Bundle {
            detail_entry: coord.bundle_entry_name(prefix, "detail"),
            hlod_entry: Some(coord.bundle_entry_name(prefix, "hlod")),
        }
    }

    /// Creates a procedural cell descriptor from an explicit `archetype` and `seed`.
    #[inline]
    #[must_use]
    pub const fn procedural(archetype: u32, seed: u64) -> Self {
        Self::Procedural { archetype, seed }
    }

    /// Derives a deterministic procedural cell `seed` and `archetype` by hashing `coord` and
    /// `world_seed` via 64-bit SplitMix mixing (platform- and insertion-order-independent).
    #[inline]
    #[must_use]
    pub fn procedural_for_coord(coord: CellCoord, world_seed: u64) -> Self {
        let packed_xz = ((coord.x as u32 as u64) << 32) | (coord.z as u32 as u64);
        let layer_mix = u64::from(coord.layer).wrapping_mul(0x517c_c1b7_2722_0a95);
        let seed = splitmix64(world_seed ^ splitmix64(packed_xz ^ layer_mix));
        let archetype = (seed >> 32) as u32;
        Self::Procedural { archetype, seed }
    }

    /// `.relicpack` full-detail entry name, when backed by [`Self::Bundle`].
    #[inline]
    #[must_use]
    pub fn detail_bundle_entry(&self) -> Option<&str> {
        match self {
            Self::Bundle { detail_entry, .. } => Some(detail_entry.as_str()),
            Self::Procedural { .. } => None,
        }
    }

    /// `.relicpack` HLOD proxy entry name, when backed by [`Self::Bundle`] with an HLOD entry.
    #[inline]
    #[must_use]
    pub fn hlod_bundle_entry(&self) -> Option<&str> {
        match self {
            Self::Bundle { hlod_entry, .. } => hlod_entry.as_deref(),
            Self::Procedural { .. } => None,
        }
    }
}

/// Spatial streaming radii, hysteresis deadband, HLOD switch threshold, per-frame hitch budgets,
/// and camera-cone priority bias for a [`super::WorldPartition`].
///
/// Distance bands around the observer (after [`Self::sanitized`]):
/// - `0 ..= min(hlod_distance, load_radius)`: full-detail cells ([`super::CellState::Loaded`]).
/// - `hlod_distance ..= load_radius`: simplified mid-range HLOD proxies
///   ([`super::CellState::HlodProxy`]), with an automatic inner hysteresis deadband preventing
///   detail/HLOD flicker.
/// - `load_radius ..= unload_radius` (`unload_radius > load_radius`): outer hysteresis deadband
///   where already-resident cells remain resident and unloaded cells remain unloaded.
/// - `> unload_radius`: cells transition through [`super::CellState::Unloading`] to
///   [`super::CellState::Unloaded`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WorldPartitionConfig {
    /// Edge length of each square XZ cell in world metres (`>= 1.0`, default `200.0`).
    pub cell_size: f64,
    /// Outer streaming radius in world metres within which unloaded cells queue for loading
    /// (default `850.0`).
    pub load_radius: f64,
    /// Hysteresis outer unload radius in world metres (`> load_radius`, default `950.0`) beyond
    /// which resident cells unload.
    pub unload_radius: f64,
    /// Distance in world metres at which resident cells swap from full detail to simplified HLOD
    /// proxies (default `420.0`; `<= 0.0` or `>= unload_radius` disables the HLOD proxy tier so
    /// all resident cells remain full detail).
    pub hlod_distance: f64,
    /// Maximum incoming cell loads and HLOD-to-detail promotions executed in a single step
    /// (default `4`).
    pub max_loads_per_step: usize,
    /// Maximum outgoing cell unloads and detail-to-HLOD demotions executed in a single step
    /// (default `8`).
    pub max_unloads_per_step: usize,
    /// Forward view-cone priority boost in `[0.0, 2.0]` (default `0.5`): cells ahead of the
    /// observer's horizontal forward direction load before equidistant cells behind.
    pub camera_cone_bias: f32,
}

impl Default for WorldPartitionConfig {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl WorldPartitionConfig {
    /// Default open-world configuration (`200 m` cells, `420 m` HLOD distance, `850 m` load
    /// radius, `950 m` unload radius, `4` loads/step, `8` unloads/step, `0.5` cone bias).
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            cell_size: DEFAULT_PARTITION_CELL_SIZE,
            load_radius: DEFAULT_PARTITION_LOAD_RADIUS,
            unload_radius: DEFAULT_PARTITION_UNLOAD_RADIUS,
            hlod_distance: DEFAULT_PARTITION_HLOD_DISTANCE,
            max_loads_per_step: DEFAULT_MAX_LOADS_PER_STEP,
            max_unloads_per_step: DEFAULT_MAX_UNLOADS_PER_STEP,
            camera_cone_bias: DEFAULT_CAMERA_CONE_BIAS,
        }
    }

    /// Sets the square XZ cell edge length in world metres.
    #[inline]
    #[must_use]
    pub const fn with_cell_size(mut self, cell_size: f64) -> Self {
        self.cell_size = cell_size;
        self
    }

    /// Sets the outer streaming load radius in world metres.
    #[inline]
    #[must_use]
    pub const fn with_load_radius(mut self, load_radius: f64) -> Self {
        self.load_radius = load_radius;
        self
    }

    /// Sets the hysteresis outer unload radius in world metres (`> load_radius`).
    #[inline]
    #[must_use]
    pub const fn with_unload_radius(mut self, unload_radius: f64) -> Self {
        self.unload_radius = unload_radius;
        self
    }

    /// Sets the detail-to-HLOD transition distance in world metres (`<= 0.0` disables HLOD).
    #[inline]
    #[must_use]
    pub const fn with_hlod_distance(mut self, hlod_distance: f64) -> Self {
        self.hlod_distance = hlod_distance;
        self
    }

    /// Sets the per-step cap on incoming cell loads and HLOD-to-detail promotions.
    #[inline]
    #[must_use]
    pub const fn with_max_loads_per_step(mut self, max_loads_per_step: usize) -> Self {
        self.max_loads_per_step = max_loads_per_step;
        self
    }

    /// Sets the per-step cap on outgoing cell unloads and detail-to-HLOD demotions.
    #[inline]
    #[must_use]
    pub const fn with_max_unloads_per_step(mut self, max_unloads_per_step: usize) -> Self {
        self.max_unloads_per_step = max_unloads_per_step;
        self
    }

    /// Sets the forward view-cone priority boost (`0.0` = isotropic radial priority).
    #[inline]
    #[must_use]
    pub const fn with_camera_cone_bias(mut self, camera_cone_bias: f32) -> Self {
        self.camera_cone_bias = camera_cone_bias;
        self
    }

    /// Clamps non-finite or out-of-order parameters to valid invariants, guaranteeing
    /// `cell_size >= 1.0`, `load_radius >= 0.0`, and `unload_radius > load_radius`.
    #[inline]
    #[must_use]
    pub fn sanitized(self) -> Self {
        let cell_size = sanitize_cell_size(self.cell_size);
        let load_radius = if self.load_radius.is_finite() {
            self.load_radius.max(0.0)
        } else {
            DEFAULT_PARTITION_LOAD_RADIUS
        };
        let default_margin = (cell_size * 0.25).max(MIN_HYSTERESIS_MARGIN);
        let unload_radius = if self.unload_radius.is_finite() && self.unload_radius > load_radius {
            self.unload_radius
        } else {
            load_radius + default_margin
        };
        let hlod_distance = if self.hlod_distance.is_finite() {
            self.hlod_distance.max(0.0)
        } else {
            0.0
        };
        let camera_cone_bias = if self.camera_cone_bias.is_finite() {
            self.camera_cone_bias.clamp(0.0, 2.0)
        } else {
            DEFAULT_CAMERA_CONE_BIAS
        };
        Self {
            cell_size,
            load_radius,
            unload_radius,
            hlod_distance,
            max_loads_per_step: self.max_loads_per_step,
            max_unloads_per_step: self.max_unloads_per_step,
            camera_cone_bias,
        }
    }

    #[inline]
    pub(super) fn resolved_bands(self) -> ResolvedBands {
        let s = self.sanitized();
        let hyst = s.unload_radius - s.load_radius;
        let hlod_enabled = s.hlod_distance > 0.0 && s.hlod_distance < s.unload_radius;
        let detail_load_radius = if hlod_enabled {
            s.hlod_distance.min(s.load_radius)
        } else {
            s.load_radius
        };
        let detail_hyst = (hyst * 0.5)
            .min(s.cell_size * 0.25)
            .max(MIN_HYSTERESIS_MARGIN);
        let detail_demote_radius = if hlod_enabled {
            (detail_load_radius + detail_hyst).min(s.unload_radius)
        } else {
            s.unload_radius
        };
        ResolvedBands {
            cell_size: s.cell_size,
            load_radius: s.load_radius,
            unload_radius: s.unload_radius,
            hlod_enabled,
            detail_load_radius,
            detail_demote_radius,
            camera_cone_bias: s.camera_cone_bias,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct ResolvedBands {
    pub(super) cell_size: f64,
    pub(super) load_radius: f64,
    pub(super) unload_radius: f64,
    pub(super) hlod_enabled: bool,
    pub(super) detail_load_radius: f64,
    pub(super) detail_demote_radius: f64,
    pub(super) camera_cone_bias: f32,
}
