//! Procedural 3D triangle mesh primitives ([`MeshData`], [`Vertex`]) and Three.js-style
//! [`Geometry`] descriptors ([`BoxGeometry`], [`SphereGeometry`], [`PlaneGeometry`]).
//!
//! All meshes use right-handed `+Y`-up coordinates and counter-clockwise outward front faces.

use std::f32::consts::{PI, TAU};
use std::sync::Arc;

use glam::{Vec2, Vec3};

use crate::raycast::Aabb;

/// One vertex of a [`MeshData`]: position, unit outward normal, and `[0..1]` UV coordinates.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Vertex {
    /// Local-space position.
    pub pos: [f32; 3],
    /// Outward surface normal.
    pub normal: [f32; 3],
    /// Texture / face coordinates in `0.0..=1.0`.
    pub uv: [f32; 2],
}

impl Vertex {
    /// Creates a vertex.
    #[inline]
    pub const fn new(pos: [f32; 3], normal: [f32; 3], uv: [f32; 2]) -> Self {
        Self { pos, normal, uv }
    }
}

/// CPU-side indexed triangle mesh (`u16` indices, counter-clockwise front faces).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MeshData {
    /// Vertex buffer data.
    pub vertices: Vec<Vertex>,
    /// Triangle list indices (`indices.len()` is a multiple of 3).
    pub indices: Vec<u16>,
}

impl MeshData {
    /// Wraps `vertices` and `indices`.
    pub fn new(vertices: Vec<Vertex>, indices: Vec<u16>) -> Self {
        Self { vertices, indices }
    }

    /// A unit `1 × 1 × 1` box centered at the origin (`-0.5..=0.5` on every axis).
    pub fn unit_box() -> Self {
        box_mesh(Vec3::ONE)
    }

    /// A unit-radius (`r = 1.0`) UV sphere centered at the origin.
    pub fn unit_sphere(stacks: u32, slices: u32) -> Self {
        sphere_mesh(1.0, stacks, slices)
    }

    /// A unit `1 × 1` horizontal plane on `Y = 0` with `+Y` normal.
    pub fn unit_plane() -> Self {
        plane_mesh(1.0, 1.0)
    }

    /// Number of triangles (`indices.len() / 3`).
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }

    /// Whether the mesh has no triangles.
    pub fn is_empty(&self) -> bool {
        self.indices.len() < 3 || self.vertices.is_empty()
    }

    /// Local-space axis-aligned bounding box of all vertices (`None` if `vertices` is empty).
    pub fn local_aabb(&self) -> Option<Aabb> {
        let first = self.vertices.first()?;
        let mut lo = Vec3::from(first.pos);
        let mut hi = lo;
        for v in &self.vertices[1..] {
            let p = Vec3::from(v.pos);
            lo = lo.min(p);
            hi = hi.max(p);
        }
        Some(Aabb::new(lo, hi))
    }
}

/// High-level geometry descriptor attached to a [`crate::Mesh`].
///
/// Parametric shapes (`Box`, `Sphere`, `Plane`) allow `relic-render`'s `Renderer` to hardware-instance
/// meshes of different dimensions together in a single draw call while still supporting arbitrary
/// [`Geometry::custom`] triangle meshes.
#[derive(Clone, Debug, PartialEq)]
pub enum Geometry {
    /// Axis-aligned box of `(width, height, depth)` centered at the local origin.
    Box(Vec3),
    /// UV sphere of `radius` and `segments` subdivisions centered at the local origin.
    Sphere {
        /// Sphere radius in local units.
        radius: f32,
        /// Longitudinal slice count (stacks default to `2/3 * segments`).
        segments: u32,
    },
    /// Horizontal `XZ` plane of `(width, depth)` on `Y = 0` facing `+Y`.
    Plane(Vec2),
    /// Arbitrary caller-supplied indexed triangle mesh.
    Custom(Arc<MeshData>),
}

impl Geometry {
    /// Wraps custom indexed triangle [`MeshData`].
    pub fn custom(mesh: MeshData) -> Self {
        Self::Custom(Arc::new(mesh))
    }

    /// Materializes the CPU [`MeshData`] for this geometry.
    pub fn to_mesh_data(&self) -> MeshData {
        match self {
            Self::Box(size) => box_mesh(*size),
            Self::Sphere { radius, segments } => {
                let slices = (*segments).max(6);
                let stacks = ((slices * 2) / 3).max(4);
                sphere_mesh(*radius, stacks, slices)
            }
            Self::Plane(ext) => plane_mesh(ext.x, ext.y),
            Self::Custom(data) => (**data).clone(),
        }
    }
}

/// Three.js-style box geometry builder (`BoxGeometry::new(width, height, depth)`).
#[derive(Clone, Copy, Debug)]
pub struct BoxGeometry;

impl BoxGeometry {
    /// A box of `(width, height, depth)` centered at the local origin.
    #[expect(
        clippy::new_ret_no_self,
        reason = "Three.js-style geometry constructor returning the unified Geometry enum"
    )]
    pub fn new(width: f32, height: f32, depth: f32) -> Geometry {
        Geometry::Box(Vec3::new(width.abs(), height.abs(), depth.abs()))
    }

    /// A uniform cube of edge `size`.
    pub fn cube(size: f32) -> Geometry {
        Geometry::Box(Vec3::splat(size.abs()))
    }
}

/// Three.js-style sphere geometry builder (`SphereGeometry::new(radius, segments)`).
#[derive(Clone, Copy, Debug)]
pub struct SphereGeometry;

impl SphereGeometry {
    /// A smooth UV sphere of `radius` with `segments` subdivisions.
    #[expect(
        clippy::new_ret_no_self,
        reason = "Three.js-style geometry constructor returning the unified Geometry enum"
    )]
    pub fn new(radius: f32, segments: u32) -> Geometry {
        Geometry::Sphere {
            radius: radius.abs().max(1e-5),
            segments: segments.clamp(6, 180),
        }
    }
}

/// Three.js-style plane geometry builder (`PlaneGeometry::new(width, depth)`).
#[derive(Clone, Copy, Debug)]
pub struct PlaneGeometry;

impl PlaneGeometry {
    /// A horizontal `width × depth` plane on `Y = 0` facing `+Y`.
    #[expect(
        clippy::new_ret_no_self,
        reason = "Three.js-style geometry constructor returning the unified Geometry enum"
    )]
    pub fn new(width: f32, depth: f32) -> Geometry {
        Geometry::Plane(Vec2::new(width.abs(), depth.abs()))
    }
}

/// Builds a flat-shaded box of `size` (`(width, height, depth)`) centered at the origin
/// (24 vertices, 36 indices, counter-clockwise outward faces, per-face `0..=1` UVs).
pub fn box_mesh(size: Vec3) -> MeshData {
    let half = size.abs() * 0.5;
    let faces: [([f32; 3], [f32; 3], [f32; 3]); 6] = [
        ([0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
        ([0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
        ([1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]),
        ([-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]),
        ([0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]),
        ([0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
    ];
    let corners = [[-1.0_f32, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]];
    let mut vertices = Vec::with_capacity(24);
    let mut indices = Vec::with_capacity(36);
    for (fi, (n, u, v)) in faces.iter().enumerate() {
        let base = (fi * 4) as u16;
        for [cu, cv] in corners {
            let unit_pos = [
                n[0] + u[0] * cu + v[0] * cv,
                n[1] + u[1] * cu + v[1] * cv,
                n[2] + u[2] * cu + v[2] * cv,
            ];
            let pos = [
                unit_pos[0] * half.x,
                unit_pos[1] * half.y,
                unit_pos[2] * half.z,
            ];
            vertices.push(Vertex::new(pos, *n, [cu * 0.5 + 0.5, cv * 0.5 + 0.5]));
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    MeshData::new(vertices, indices)
}

/// Builds a smooth-shaded UV sphere of `radius` centered at the origin with `stacks × slices`
/// quads (clamped so vertex count fits in `u16`).
pub fn sphere_mesh(radius: f32, stacks: u32, slices: u32) -> MeshData {
    let radius = radius.abs().max(1e-5);
    let stacks = stacks.clamp(2, 180);
    let slices = slices.clamp(3, 180);
    let mut vertices = Vec::with_capacity(((stacks + 1) * (slices + 1)) as usize);
    let mut indices = Vec::with_capacity((stacks * slices * 6) as usize);
    for i in 0..=stacks {
        let v = i as f32 / stacks as f32;
        let phi = v * PI;
        let (sin_phi, cos_phi) = phi.sin_cos();
        for j in 0..=slices {
            let u = j as f32 / slices as f32;
            let theta = u * TAU;
            let n = [sin_phi * theta.cos(), cos_phi, sin_phi * theta.sin()];
            let pos = [n[0] * radius, n[1] * radius, n[2] * radius];
            vertices.push(Vertex::new(pos, n, [u, v]));
        }
    }
    let stride = slices + 1;
    for i in 0..stacks {
        for j in 0..slices {
            let a = (i * stride + j) as u16;
            let b = ((i + 1) * stride + j) as u16;
            let c = ((i + 1) * stride + j + 1) as u16;
            let d = (i * stride + j + 1) as u16;
            indices.extend_from_slice(&[a, d, b, b, d, c]);
        }
    }
    MeshData::new(vertices, indices)
}

/// Builds a horizontal `width × depth` plane on `Y = 0` centered at the origin, facing `+Y`.
pub fn plane_mesh(width: f32, depth: f32) -> MeshData {
    let hw = width.abs() * 0.5;
    let hd = depth.abs() * 0.5;
    let n = [0.0, 1.0, 0.0];
    let vertices = vec![
        Vertex::new([-hw, 0.0, hd], n, [0.0, 0.0]),
        Vertex::new([hw, 0.0, hd], n, [1.0, 0.0]),
        Vertex::new([hw, 0.0, -hd], n, [1.0, 1.0]),
        Vertex::new([-hw, 0.0, -hd], n, [0.0, 1.0]),
    ];
    let indices = vec![0, 1, 2, 0, 2, 3];
    MeshData::new(vertices, indices)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tri_normal(p: [[f32; 3]; 3]) -> Vec3 {
        let [a, b, c] = p.map(Vec3::from);
        (b - a).cross(c - a)
    }

    #[test]
    fn box_geometry_and_mesh_wind_outward_and_respect_extents() {
        let m = BoxGeometry::new(2.0, 4.0, 6.0).to_mesh_data();
        assert_eq!((m.vertices.len(), m.indices.len()), (24, 36));
        assert_eq!(m.triangle_count(), 12);
        let aabb = m.local_aabb().expect("non-empty box AABB");
        assert!((aabb.min - Vec3::new(-1.0, -2.0, -3.0)).length() < 1e-6);
        assert!((aabb.max - Vec3::new(1.0, 2.0, 3.0)).length() < 1e-6);
        for v in &m.vertices {
            assert!((v.pos[0].abs() - 1.0).abs() < 1e-6);
            assert!((v.pos[1].abs() - 2.0).abs() < 1e-6);
            assert!((v.pos[2].abs() - 3.0).abs() < 1e-6);
        }
        for tri in m.indices.as_chunks::<3>().0 {
            let p = [
                m.vertices[tri[0] as usize].pos,
                m.vertices[tri[1] as usize].pos,
                m.vertices[tri[2] as usize].pos,
            ];
            let n = Vec3::from(m.vertices[tri[0] as usize].normal);
            assert!(tri_normal(p).dot(n) > 0.0, "face {n} winds inward");
        }
    }

    #[test]
    fn sphere_geometry_and_mesh_wind_outward_at_requested_radius() {
        let m = SphereGeometry::new(2.5, 16).to_mesh_data();
        assert!(!m.is_empty());
        for v in &m.vertices {
            assert!((Vec3::from(v.pos).length() - 2.5).abs() < 1e-4);
            assert!((Vec3::from(v.normal).length() - 1.0).abs() < 1e-4);
        }
        for tri in m.indices.as_chunks::<3>().0 {
            let p = [
                m.vertices[tri[0] as usize].pos,
                m.vertices[tri[1] as usize].pos,
                m.vertices[tri[2] as usize].pos,
            ];
            let centroid = (Vec3::from(p[0]) + Vec3::from(p[1]) + Vec3::from(p[2])) / 3.0;
            let n = tri_normal(p);
            if n.length_squared() > 1e-10 {
                assert!(n.dot(centroid) > 0.0);
            }
        }
    }

    #[test]
    fn plane_geometry_lies_on_xz_and_faces_positive_y() {
        let m = PlaneGeometry::new(10.0, 6.0).to_mesh_data();
        assert_eq!((m.vertices.len(), m.indices.len()), (4, 6));
        for tri in m.indices.as_chunks::<3>().0 {
            let p = [
                m.vertices[tri[0] as usize].pos,
                m.vertices[tri[1] as usize].pos,
                m.vertices[tri[2] as usize].pos,
            ];
            assert!(tri_normal(p).dot(Vec3::Y) > 0.0);
        }
    }
}
