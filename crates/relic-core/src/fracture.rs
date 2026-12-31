//! Deterministic 3D Voronoi mesh fracturing ([`VoronoiFracturer`], [`FractureConfig`],
//! [`FracturePattern`], [`FractureShard`], [`FractureBond`], [`ConvexPolyhedron`]).
//!
//! Partitions boxes and arbitrary convex polyhedra into clean, watertight convex shards via
//! double-precision 3D half-space Sutherland–Hodgman polygon clipping, topological boundary-loop
//! face capping, planar interior UV projection, and reciprocal structural bond extraction.
//!
//! ```
//! use glam::Vec3;
//! use relic_core::{FractureConfig, VoronoiFracturer};
//!
//! let half_extents = Vec3::new(0.5, 1.0, 0.5);
//! let config = FractureConfig::new(16)
//!     .with_seed(42)
//!     .with_impact(Vec3::new(0.0, 0.2, 0.5), 0.7)
//!     .with_interior_uv_scale(2.0);
//! let pattern = VoronoiFracturer::fracture_box(half_extents, &config);
//!
//! assert_eq!(pattern.shard_count(), 16);
//! assert!(!pattern.bonds.is_empty());
//! let err = (pattern.total_shard_volume() - pattern.original_volume).abs()
//!     / pattern.original_volume;
//! assert!(err < 0.01);
//! ```

mod clip;
mod polyhedron;
mod voronoi;

#[cfg(test)]
mod tests;

use glam::Vec3;

use crate::geometry::MeshData;
use crate::raycast::Aabb;

pub use polyhedron::{ConvexFace, ConvexPolyhedron};

/// Parameters controlling deterministic 3D Voronoi cell generation and interior fracture-face UVs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FractureConfig {
    /// Deterministic seed driving Voronoi site placement.
    pub seed: u32,
    /// Target number of Voronoi shards (`>= 1`).
    pub shard_count: usize,
    /// Optional parent-local impact point around which Voronoi sites concentrate.
    pub impact_point: Option<Vec3>,
    /// Concentration strength (`0.0..=1.0`) pulling Voronoi sites toward [`Self::impact_point`]
    /// so smaller, denser splinters form near the impact while outer regions stay chunkier.
    pub impact_concentration: f32,
    /// Planar UV tiling scale (UV units per local length unit) applied to newly exposed interior
    /// fracture faces (`> 0.0`).
    pub interior_uv_scale: f32,
}

impl Default for FractureConfig {
    fn default() -> Self {
        Self::new(16)
    }
}

impl FractureConfig {
    /// Creates a fracture configuration targeting `shard_count` Voronoi cells (`>= 1`) with
    /// `seed = 1`, no impact concentration, and unit `interior_uv_scale = 1.0`.
    #[inline]
    pub const fn new(shard_count: usize) -> Self {
        Self {
            seed: 1,
            shard_count: if shard_count >= 1 { shard_count } else { 1 },
            impact_point: None,
            impact_concentration: 0.65,
            interior_uv_scale: 1.0,
        }
    }

    /// Sets the deterministic Voronoi site seed.
    #[inline]
    #[must_use]
    pub const fn with_seed(mut self, seed: u32) -> Self {
        self.seed = seed;
        self
    }

    /// Sets the target shard count (`>= 1`).
    #[inline]
    #[must_use]
    pub const fn with_shard_count(mut self, shard_count: usize) -> Self {
        self.shard_count = if shard_count >= 1 { shard_count } else { 1 };
        self
    }

    /// Sets a parent-local impact point around which shards cluster according to
    /// [`Self::impact_concentration`].
    #[inline]
    #[must_use]
    pub const fn with_impact_point(mut self, point: Vec3) -> Self {
        self.impact_point = Some(point);
        self
    }

    /// Clears [`Self::impact_point`] so Voronoi sites distribute quasi-uniformly across the volume.
    #[inline]
    #[must_use]
    pub const fn without_impact_point(mut self) -> Self {
        self.impact_point = None;
        self
    }

    /// Sets the impact clustering strength (`0.0..=1.0`).
    #[inline]
    #[must_use]
    pub fn with_impact_concentration(mut self, concentration: f32) -> Self {
        if concentration.is_finite() {
            self.impact_concentration = concentration.clamp(0.0, 1.0);
        }
        self
    }

    /// Sets both [`Self::impact_point`] and [`Self::impact_concentration`] (`0.0..=1.0`).
    #[inline]
    #[must_use]
    pub fn with_impact(mut self, point: Vec3, concentration: f32) -> Self {
        self.impact_point = Some(point);
        if concentration.is_finite() {
            self.impact_concentration = concentration.clamp(0.0, 1.0);
        }
        self
    }

    /// Sets the planar UV scale applied to interior fracture cut faces (`> 0.0`).
    #[inline]
    #[must_use]
    pub fn with_interior_uv_scale(mut self, scale: f32) -> Self {
        if scale.is_finite() && scale > 0.0 {
            self.interior_uv_scale = scale;
        }
        self
    }
}

/// One watertight convex shard produced by [`VoronoiFracturer`].
///
/// [`Self::mesh`] has its vertex positions expressed in **shard-local coordinates** relative to
/// [`Self::centroid`], so placing a mesh node or rigid body at `parent_origin + parent_rot * shard.centroid`
/// reconstructs the unfractured solid seamlessly and rotates around the shard's true center of mass.
#[derive(Clone, Debug, PartialEq)]
pub struct FractureShard {
    /// Closed, outward-wound convex triangle mesh centered at [`Self::centroid`].
    pub mesh: MeshData,
    /// Volume-weighted center of mass in parent-local coordinates.
    pub centroid: Vec3,
    /// Enclosed polyhedral volume in cubic local units (`> 0.0`).
    pub volume: f32,
    /// Half-dimensions `0.5 * (max - min)` of the shard's tight axis-aligned bounding box.
    pub half_extents: Vec3,
    /// Tight axis-aligned bounding box of this shard in parent-local coordinates.
    pub local_bounds: Aabb,
    /// `true` when at least one face of this shard lies on the original exterior surface; `false`
    /// for purely internal core shards bounded entirely by Voronoi fracture planes.
    pub is_exterior: bool,
}

/// Structural adjacency bond between two neighboring [`FractureShard`]s sharing an interior
/// Voronoi fracture face of positive [`Self::contact_area`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FractureBond {
    /// First shard index (`shard_a < shard_b`).
    pub shard_a: usize,
    /// Second shard index (`shard_a < shard_b`).
    pub shard_b: usize,
    /// Shared Voronoi contact-polygon area (`> 0.0`).
    pub contact_area: f32,
    /// Area-weighted center of the shared contact polygon in parent-local coordinates.
    pub centroid: Vec3,
    /// Unit normal of the shared contact plane pointing from [`Self::shard_a`] toward [`Self::shard_b`].
    pub normal: Vec3,
}

impl FractureBond {
    /// Returns the partner shard index when `shard` equals [`Self::shard_a`] or [`Self::shard_b`].
    #[inline]
    pub const fn other_shard(&self, shard: usize) -> Option<usize> {
        if shard == self.shard_a {
            Some(self.shard_b)
        } else if shard == self.shard_b {
            Some(self.shard_a)
        } else {
            None
        }
    }

    /// Returns the unit contact normal pointing outward from `shard` toward its bonded neighbor.
    #[inline]
    pub fn outward_normal_from(&self, shard: usize) -> Option<Vec3> {
        if shard == self.shard_a {
            Some(self.normal)
        } else if shard == self.shard_b {
            Some(-self.normal)
        } else {
            None
        }
    }
}

/// Complete 3D Voronoi decomposition of a solid into watertight [`FractureShard`]s and structural
/// [`FractureBond`]s.
#[derive(Clone, Debug, PartialEq)]
pub struct FracturePattern {
    /// Convex shards ordered deterministically (`0..shards.len()`).
    pub shards: Vec<FractureShard>,
    /// Reciprocal structural bonds sorted deterministically by `(shard_a, shard_b)`.
    pub bonds: Vec<FractureBond>,
    /// Tight parent-local bounding box of the unfractured input polyhedron.
    pub bounds: Aabb,
    /// Exact enclosed volume of the unfractured input polyhedron.
    pub original_volume: f32,
}

impl FracturePattern {
    /// Number of generated shards.
    #[inline]
    pub fn shard_count(&self) -> usize {
        self.shards.len()
    }

    /// Number of structural adjacency bonds.
    #[inline]
    pub fn bond_count(&self) -> usize {
        self.bonds.len()
    }

    /// Sum of [`FractureShard::volume`] over all shards in this pattern.
    pub fn total_shard_volume(&self) -> f32 {
        self.shards.iter().map(|s| s.volume).sum()
    }

    /// Indices of all shards touching the bottom support plane (`bounds.min.y + tolerance`).
    pub fn bottom_support_shards(&self, tolerance: f32) -> Vec<usize> {
        let tol = if tolerance.is_finite() {
            tolerance.max(0.0)
        } else {
            0.0
        };
        let threshold_y = self.bounds.min.y + tol;
        self.shards
            .iter()
            .enumerate()
            .filter_map(|(i, s)| (s.local_bounds.min.y <= threshold_y).then_some(i))
            .collect()
    }
}

/// Stateless 3D Voronoi mesh fracturer partitioning boxes and convex polyhedra into watertight
/// [`FracturePattern`]s.
#[derive(Clone, Copy, Debug, Default)]
pub struct VoronoiFracturer;

impl VoronoiFracturer {
    /// Fractures an axis-aligned box spanning `-half_extents..=+half_extents` around the local
    /// origin into a watertight [`FracturePattern`].
    pub fn fracture_box(half_extents: Vec3, config: &FractureConfig) -> FracturePattern {
        let poly = ConvexPolyhedron::from_box(half_extents);
        Self::fracture_convex_polyhedron(&poly, config)
    }

    /// Fractures an arbitrary closed [`ConvexPolyhedron`] into a watertight [`FracturePattern`].
    pub fn fracture_convex_polyhedron(
        polyhedron: &ConvexPolyhedron,
        config: &FractureConfig,
    ) -> FracturePattern {
        voronoi::fracture_polyhedron(polyhedron, config)
    }

    /// Builds a [`ConvexPolyhedron`] from a closed, outward-wound convex [`MeshData`] and
    /// fractures it into a [`FracturePattern`], returning `None` if `mesh` is empty or degenerate.
    pub fn fracture_convex_mesh(
        mesh: &MeshData,
        config: &FractureConfig,
    ) -> Option<FracturePattern> {
        let poly = ConvexPolyhedron::from_convex_mesh(mesh)?;
        Some(Self::fracture_convex_polyhedron(&poly, config))
    }
}
