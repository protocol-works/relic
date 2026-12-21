//! [`GeoKey`]: which instanced batch a mesh is drawn from, and the mesh that batch uploads.

use std::sync::Arc;

use glam::Vec3;
use relic_core::{Geometry, MeshData, NodeId};

/// Stacks of the shared unit sphere used by every [`Geometry::Sphere`] instance.
const SPHERE_STACKS: u32 = 44;
/// Slices of the shared unit sphere used by every [`Geometry::Sphere`] instance.
const SPHERE_SLICES: u32 = 68;

/// Instancing bucket: meshes with equal keys share one [`crate::InstancedMeshPass`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum GeoKey {
    Box,
    Sphere,
    Plane,
    Cylinder {
        top: u32,
        bottom: u32,
        height: u32,
        segments: u32,
        open: bool,
    },
    Cone {
        radius: u32,
        height: u32,
        segments: u32,
        open: bool,
    },
    Torus {
        radius: u32,
        tube: u32,
        radial: u32,
        tubular: u32,
    },
    Capsule {
        radius: u32,
        length: u32,
        cap: u32,
        radial: u32,
    },
    /// Keyed by `Arc` pointer; the cache keeps the `Arc` alive so the address cannot be reused.
    Custom(usize),
    /// Per-(scene, node) morphed unskinned mesh updated in place only when `morph_generation`
    /// changes.
    Morphed(u64, NodeId),
    /// Per-(scene, node) mesh lit by a reflection probe: a batch binds one environment.
    Probed(u64, NodeId),
    /// Per-(scene, node) [`relic_core::InstancedMesh`]: its instances stay in the batch's buffer
    /// across frames (see [`super::instanced`]).
    Instanced(u64, NodeId),
    /// One per-instance LOD tier of a [`relic_core::InstancedMesh`] (tier `0` = base geometry,
    /// `1..` = extra [`relic_core::LodLevel`] tiers), scoped by `(scene_id, node, tier)`.
    InstancedLod(u64, NodeId, u32),
    /// One geometry of a per-(scene, node) [`relic_core::BatchedMesh`], by its id in the batch:
    /// retained like [`Self::Instanced`].
    Batched(u64, NodeId, u32),
}

impl GeoKey {
    pub(super) fn of(geometry: &Geometry) -> Self {
        match geometry {
            Geometry::Box(_) => Self::Box,
            Geometry::Sphere { .. } => Self::Sphere,
            Geometry::Plane(_) => Self::Plane,
            Geometry::Cylinder {
                radius_top,
                radius_bottom,
                height,
                radial_segments,
                open_ended,
            } => Self::Cylinder {
                top: radius_top.to_bits(),
                bottom: radius_bottom.to_bits(),
                height: height.to_bits(),
                segments: *radial_segments,
                open: *open_ended,
            },
            Geometry::Cone {
                radius,
                height,
                radial_segments,
                open_ended,
            } => Self::Cone {
                radius: radius.to_bits(),
                height: height.to_bits(),
                segments: *radial_segments,
                open: *open_ended,
            },
            Geometry::Torus {
                radius,
                tube,
                radial_segments,
                tubular_segments,
            } => Self::Torus {
                radius: radius.to_bits(),
                tube: tube.to_bits(),
                radial: *radial_segments,
                tubular: *tubular_segments,
            },
            Geometry::Capsule {
                radius,
                length,
                cap_segments,
                radial_segments,
            } => Self::Capsule {
                radius: radius.to_bits(),
                length: length.to_bits(),
                cap: *cap_segments,
                radial: *radial_segments,
            },
            Geometry::Custom(mesh) => Self::Custom(Arc::as_ptr(mesh) as usize),
        }
    }

    /// Box, sphere, and plane batches are shared unit meshes that are never evicted.
    pub(super) fn is_persistent(self) -> bool {
        matches!(self, Self::Box | Self::Sphere | Self::Plane)
    }
}

/// Mesh uploaded for a [`GeoKey`]: unit meshes for boxes/spheres/planes (scaled per instance),
/// exact meshes for every other geometry.
pub(super) fn base_mesh(geometry: &Geometry) -> Arc<MeshData> {
    match geometry {
        Geometry::Box(_) => Arc::new(MeshData::unit_box()),
        Geometry::Sphere { .. } => Arc::new(MeshData::unit_sphere(SPHERE_STACKS, SPHERE_SLICES)),
        Geometry::Plane(_) => Arc::new(MeshData::unit_plane()),
        Geometry::Custom(mesh) => Arc::clone(mesh),
        other => Arc::new(other.to_mesh_data()),
    }
}

/// Local scale mapping [`base_mesh`] onto the authored geometry dimensions.
pub(super) fn base_scale(geometry: &Geometry) -> Vec3 {
    match geometry {
        Geometry::Box(size) => *size,
        Geometry::Sphere { radius, .. } => Vec3::splat(*radius),
        Geometry::Plane(ext) => Vec3::new(ext.x, 1.0, ext.y),
        _ => Vec3::ONE,
    }
}
