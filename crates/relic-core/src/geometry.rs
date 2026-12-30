//! Procedural 3D triangle mesh primitives ([`MeshData`], [`Vertex`]) and Three.js-style
//! [`Geometry`] descriptors ([`BoxGeometry`], [`SphereGeometry`], [`PlaneGeometry`],
//! [`CylinderGeometry`], [`ConeGeometry`], [`TorusGeometry`], [`CapsuleGeometry`]).
//!
//! All meshes use right-handed `+Y`-up coordinates and counter-clockwise outward front faces.

use std::collections::HashSet;
use std::f32::consts::{FRAC_PI_2, PI, TAU};
use std::sync::{Arc, OnceLock};

use glam::{Mat4, Vec2, Vec3};

use crate::bvh::Bvh;
use crate::camera::Ray;
use crate::raycast::{Aabb, InverseWorldRay, TriangleHit, raycast_triangle};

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

type CachedLocalAabb = (usize, [f32; 3], [f32; 3], Option<Aabb>);

#[inline]
fn pos_bits_eq(a: [f32; 3], b: [f32; 3]) -> bool {
    a[0].to_bits() == b[0].to_bits()
        && a[1].to_bits() == b[1].to_bits()
        && a[2].to_bits() == b[2].to_bits()
}

fn compute_vertices_aabb(vertices: &[Vertex]) -> Option<Aabb> {
    let first = vertices.first()?;
    let mut lo = Vec3::from(first.pos);
    let mut hi = lo;
    for v in &vertices[1..] {
        let p = Vec3::from(v.pos);
        lo = lo.min(p);
        hi = hi.max(p);
    }
    Some(Aabb::new(lo, hi))
}

/// CPU-side indexed triangle mesh (`u16` indices, counter-clockwise front faces).
///
/// Meshes lazily cache their local-space [`Aabb`] on the first [`MeshData::local_aabb`] call and
/// (for meshes with at least 24 triangles) construct and cache an internal [`Bvh`] on the first
/// raycast (or [`MeshData::bvh`] call). If [`Self::vertices`] or [`Self::indices`] are mutated in
/// place after caching, call [`MeshData::rebuild_bvh`] to refresh the cached bounds and hierarchy.
#[derive(Debug, Default)]
pub struct MeshData {
    /// Vertex buffer data.
    pub vertices: Vec<Vertex>,
    /// Triangle list indices (`indices.len()` is a multiple of 3).
    pub indices: Vec<u16>,
    /// Second UV set addressing a [`crate::Lightmap`]: one entry per vertex, or empty when the
    /// mesh has none (a lightmap then reads [`Vertex::uv`]).
    pub lightmap_uvs: Vec<[f32; 2]>,
    bvh_cache: OnceLock<Arc<Bvh>>,
    aabb_cache: OnceLock<CachedLocalAabb>,
}

impl Clone for MeshData {
    fn clone(&self) -> Self {
        let bvh_cache = self
            .bvh_cache
            .get()
            .map_or_else(OnceLock::new, |cached| OnceLock::from(Arc::clone(cached)));
        let aabb_cache = self
            .aabb_cache
            .get()
            .copied()
            .map_or_else(OnceLock::new, OnceLock::from);
        Self {
            vertices: self.vertices.clone(),
            indices: self.indices.clone(),
            lightmap_uvs: self.lightmap_uvs.clone(),
            bvh_cache,
            aabb_cache,
        }
    }
}

/// Compares vertices, indices and lightmap UVs, not the caches.
///
/// A mesh equals itself without being read, so comparing two handles to one shared mesh costs
/// the same whatever its size. It also means a mesh holding NaN equals itself, though not a copy.
impl PartialEq for MeshData {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self, other)
            || (self.vertices.len() == other.vertices.len()
                && self.indices.len() == other.indices.len()
                && self.lightmap_uvs.len() == other.lightmap_uvs.len()
                && self.vertices == other.vertices
                && self.indices == other.indices
                && self.lightmap_uvs == other.lightmap_uvs)
    }
}

impl MeshData {
    /// Wraps `vertices` and `indices`.
    pub fn new(vertices: Vec<Vertex>, indices: Vec<u16>) -> Self {
        Self {
            vertices,
            indices,
            lightmap_uvs: Vec::new(),
            bvh_cache: OnceLock::new(),
            aabb_cache: OnceLock::new(),
        }
    }

    /// Gives the mesh a second UV set for a [`crate::Lightmap`], one entry per vertex.
    ///
    /// A set whose length differs from [`Self::vertices`] is dropped, so the mesh keeps reading
    /// its lightmap through [`Vertex::uv`].
    #[must_use]
    pub fn with_lightmap_uvs(mut self, uvs: Vec<[f32; 2]>) -> Self {
        self.lightmap_uvs = if uvs.len() == self.vertices.len() {
            uvs
        } else {
            Vec::new()
        };
        self
    }

    /// Whether [`Self::lightmap_uvs`] holds one entry per vertex.
    #[inline]
    pub fn has_lightmap_uvs(&self) -> bool {
        !self.vertices.is_empty() && self.lightmap_uvs.len() == self.vertices.len()
    }

    /// Reorders [`Self::indices`] in place using Forsyth's linear-speed vertex-cache optimization
    /// algorithm to minimize GPU post-transform vertex cache misses (ACMR).
    ///
    /// Preserves the exact triangle set and vertex winding while invalidating any cached [`Bvh`]
    /// so subsequent raycasts stay consistent with the new triangle order.
    pub fn optimize_vertex_cache(&mut self) {
        crate::mesh_opt::optimize_vertex_cache_indices(&mut self.indices, self.vertices.len());
        self.bvh_cache.take();
    }

    /// Computes the Average Cache Miss Ratio (ACMR) of [`Self::indices`] against a FIFO
    /// post-transform vertex cache of `cache_size` entries.
    ///
    /// Lower is better (`3.0` is worst-case with zero reuse; well-optimized closed meshes approach
    /// `~0.6–0.8`). Returns `0.0` for empty meshes or `cache_size == 0`.
    #[inline]
    pub fn vertex_cache_acmr(&self, cache_size: usize) -> f32 {
        crate::mesh_opt::compute_acmr(&self.indices, cache_size)
    }

    /// The UV a lightmap is read at for vertex `index`: its [`Self::lightmap_uvs`] entry, or
    /// [`Vertex::uv`] when the mesh has no second set (`[0.0, 0.0]` past the last vertex).
    #[inline]
    pub fn lightmap_uv(&self, index: usize) -> [f32; 2] {
        if self.has_lightmap_uvs() {
            self.lightmap_uvs.get(index).copied().unwrap_or_default()
        } else {
            self.vertices.get(index).map_or([0.0; 2], |v| v.uv)
        }
    }

    /// Returns the lazily constructed 12-bin SAH [`Bvh`] over this mesh's triangles.
    pub fn bvh(&self) -> &Bvh {
        self.bvh_cache
            .get_or_init(|| Arc::new(Bvh::build(&self.vertices, &self.indices)))
    }

    /// The hierarchy, if it has been built and cached.
    #[inline]
    pub(crate) fn cached_bvh(&self) -> Option<&Arc<Bvh>> {
        self.bvh_cache.get()
    }

    /// Returns `true` if this mesh's acceleration [`Bvh`] has already been built and cached.
    #[inline]
    pub fn has_cached_bvh(&self) -> bool {
        self.bvh_cache.get().is_some()
    }

    /// Pre-builds and caches the 12-bin SAH [`Bvh`] over this mesh's triangles.
    ///
    /// Safe to call from a background or loading thread (`&self` backed by `OnceLock`) so the
    /// first interactive raycast never stalls on BVH construction. Calling this when the BVH is
    /// already cached is a cheap no-op.
    #[inline]
    pub fn warm_bvh(&self) {
        let _ = self.bvh();
    }

    /// Discards any stale cached bounds and hierarchy and immediately rebuilds the [`Bvh`] from the
    /// current [`Self::vertices`] and [`Self::indices`].
    pub fn rebuild_bvh(&mut self) {
        self.bvh_cache = OnceLock::new();
        self.aabb_cache = OnceLock::new();
        let _ = self.bvh();
    }

    pub(crate) fn from_cooked_parts(
        vertices: Vec<Vertex>,
        indices: Vec<u16>,
        lightmap_uvs: Vec<[f32; 2]>,
        precomputed_aabb: Option<Aabb>,
    ) -> Self {
        let aabb_cache = match (vertices.first(), vertices.last()) {
            (Some(first), Some(last)) => {
                OnceLock::from((vertices.len(), first.pos, last.pos, precomputed_aabb))
            }
            _ => OnceLock::new(),
        };
        let lightmap_uvs = if lightmap_uvs.len() == vertices.len() {
            lightmap_uvs
        } else {
            Vec::new()
        };
        Self {
            vertices,
            indices,
            lightmap_uvs,
            bvh_cache: OnceLock::new(),
            aabb_cache,
        }
    }

    pub(crate) fn set_prebaked_bvh(&mut self, bvh: Arc<Bvh>) {
        self.bvh_cache = OnceLock::from(bvh);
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

    /// Scales every vertex's UV coordinates by `scale`.
    #[must_use]
    pub fn with_uv_scale(mut self, scale: Vec2) -> Self {
        for v in &mut self.vertices {
            v.uv[0] *= scale.x;
            v.uv[1] *= scale.y;
        }
        self
    }

    /// Local-space axis-aligned bounding box of all vertices (`None` if `vertices` is empty).
    ///
    /// Lazily cached in `O(1)` after the first call so repeated per-frame frustum and shadow
    /// culling on shared `Arc<MeshData>` assets never re-scans vertex buffers.
    pub fn local_aabb(&self) -> Option<Aabb> {
        let first = self.vertices.first()?;
        let last = self.vertices.last()?;
        let len = self.vertices.len();
        let &(cached_len, cached_first, cached_last, cached_aabb) =
            self.aabb_cache.get_or_init(|| {
                (
                    len,
                    first.pos,
                    last.pos,
                    compute_vertices_aabb(&self.vertices),
                )
            });
        if cached_len == len
            && pos_bits_eq(cached_first, first.pos)
            && pos_bits_eq(cached_last, last.pos)
        {
            cached_aabb
        } else {
            compute_vertices_aabb(&self.vertices)
        }
    }

    /// Deduplicated undirected 3D triangle edges suitable for wireframe [`crate::LineSegments`].
    ///
    /// Endpoints are matched by quantized 3D position so split-normal faces (such as the 24
    /// vertices of [`box_mesh`]) and UV seams share edges without duplicate segments, and
    /// zero-length pole edges are omitted.
    pub fn unique_edges(&self) -> Vec<[Vec3; 2]> {
        let Some(aabb) = self.local_aabb() else {
            return Vec::new();
        };
        if self.indices.len() < 3 {
            return Vec::new();
        }
        let extent = aabb.size().max_element().max(1e-4);
        let inv = 1e5 / extent;
        let quantize = |p: Vec3| -> [i64; 3] {
            [
                (p.x * inv).round() as i64,
                (p.y * inv).round() as i64,
                (p.z * inv).round() as i64,
            ]
        };

        let tri_count = self.triangle_count();
        let mut seen: HashSet<([i64; 3], [i64; 3])> = HashSet::with_capacity(tri_count * 2);
        let mut edges = Vec::with_capacity(tri_count * 2);
        for tri in self.indices.as_chunks::<3>().0 {
            let (Some(v0), Some(v1), Some(v2)) = (
                self.vertices.get(tri[0] as usize),
                self.vertices.get(tri[1] as usize),
                self.vertices.get(tri[2] as usize),
            ) else {
                continue;
            };
            let p0 = Vec3::from(v0.pos);
            let p1 = Vec3::from(v1.pos);
            let p2 = Vec3::from(v2.pos);
            for (a, b) in [(p0, p1), (p1, p2), (p2, p0)] {
                let ka = quantize(a);
                let kb = quantize(b);
                if ka == kb {
                    continue;
                }
                let key = if ka < kb { (ka, kb) } else { (kb, ka) };
                if seen.insert(key) {
                    edges.push([a, b]);
                }
            }
        }
        edges
    }

    /// Exact local-space Möller–Trumbore raycast culling backfaces (`double_sided = false`).
    pub fn raycast(&self, ray: &Ray) -> Option<TriangleHit> {
        self.raycast_sided(ray, false)
    }

    /// Exact local-space Möller–Trumbore raycast, testing backfaces when `double_sided` is `true`.
    ///
    /// Automatically accelerates meshes of `>= 24` triangles via [`Self::bvh`].
    pub fn raycast_sided(&self, ray: &Ray, double_sided: bool) -> Option<TriangleHit> {
        if ray.dir.length_squared() < 1e-12 {
            return None;
        }
        self.raycast_local_inner(ray, double_sided, false)
    }

    /// Exact world-space raycast against this mesh transformed by `world`.
    ///
    /// Performs a local-space [`Aabb`] slab test first, runs Möller–Trumbore on triangles, and
    /// transforms the winning hit point, ray distance, and normal (`(world⁻¹)ᵀ`) back to world space.
    pub fn raycast_world(&self, ray: &Ray, world: Mat4, double_sided: bool) -> Option<TriangleHit> {
        let aabb = self.local_aabb()?;
        self.raycast_world_with_aabb(ray, &aabb, world, double_sided)
    }

    pub(crate) fn raycast_world_with_aabb(
        &self,
        ray: &Ray,
        local_aabb: &Aabb,
        world: Mat4,
        double_sided: bool,
    ) -> Option<TriangleHit> {
        self.raycast_world_within(ray, local_aabb, world, double_sided, f32::INFINITY)
    }

    pub(crate) fn raycast_world_within(
        &self,
        ray: &Ray,
        local_aabb: &Aabb,
        world: Mat4,
        double_sided: bool,
        max_world_dist: f32,
    ) -> Option<TriangleHit> {
        let inv_ray = InverseWorldRay::new(ray, world, max_world_dist)?;
        if !inv_ray.pierces_aabb(local_aabb) {
            return None;
        }
        let local_dir_len = inv_ray.local_dir_unnorm.length();
        if local_dir_len <= 1e-12 {
            return None;
        }
        let local_ray = Ray {
            origin: inv_ray.local_origin,
            dir: inv_ray.local_dir_unnorm / local_dir_len,
        };
        let local_hit = self.raycast_local_inner(&local_ray, double_sided, inv_ray.det_negative)?;
        let point = world.transform_point3(local_hit.point);
        let distance = (point - ray.origin).dot(ray.dir).max(0.0);
        if distance > max_world_dist {
            return None;
        }
        let normal = inv_ray.world_normal(local_hit.normal, ray.dir);
        Some(TriangleHit {
            distance,
            point,
            normal,
            uv: local_hit.uv,
            barycentric: local_hit.barycentric,
            face_index: local_hit.face_index,
        })
    }

    fn raycast_local_inner(
        &self,
        ray: &Ray,
        double_sided: bool,
        flip_winding: bool,
    ) -> Option<TriangleHit> {
        const BVH_MIN_TRIANGLES: usize = 24;
        if self.triangle_count() >= BVH_MIN_TRIANGLES {
            let bvh = self.bvh();
            if bvh.triangle_count() == self.triangle_count()
                && bvh.matches_source(&self.vertices, &self.indices)
            {
                return bvh
                    .raycast_inner(
                        &self.vertices,
                        &self.indices,
                        ray,
                        double_sided,
                        flip_winding,
                    )
                    .0;
            }
        }
        self.raycast_brute_force(ray, double_sided, flip_winding)
    }

    fn raycast_brute_force(
        &self,
        ray: &Ray,
        double_sided: bool,
        flip_winding: bool,
    ) -> Option<TriangleHit> {
        let cull_backfaces = !double_sided;
        let mut best: Option<(f32, f32, f32, usize, Vertex, Vertex, Vertex)> = None;
        for (face_index, tri) in self.indices.as_chunks::<3>().0.iter().enumerate() {
            let (Some(&va), Some(&vb), Some(&vc)) = (
                self.vertices.get(tri[0] as usize),
                self.vertices.get(tri[1] as usize),
                self.vertices.get(tri[2] as usize),
            ) else {
                continue;
            };
            let a = Vec3::from(va.pos);
            let b = Vec3::from(vb.pos);
            let c = Vec3::from(vc.pos);
            let hit = if flip_winding && cull_backfaces {
                raycast_triangle(ray, a, c, b, true).map(|(t, u_ac, v_ab)| (t, v_ab, u_ac))
            } else {
                raycast_triangle(ray, a, b, c, cull_backfaces)
            };
            let Some((t, u, v)) = hit else {
                continue;
            };
            if best.is_none_or(|(bt, ..)| t < bt) {
                best = Some((t, u, v, face_index, va, vb, vc));
            }
        }
        let (distance, u, v, face_index, va, vb, vc) = best?;
        let w = (1.0 - u - v).max(0.0);
        let a = Vec3::from(va.pos);
        let b = Vec3::from(vb.pos);
        let c = Vec3::from(vc.pos);
        let mut normal = (b - a).cross(c - a).normalize_or(Vec3::Y);
        if normal.dot(ray.dir) > 0.0 {
            normal = -normal;
        }
        let uv = Vec2::from(va.uv) * w + Vec2::from(vb.uv) * u + Vec2::from(vc.uv) * v;
        Some(TriangleHit {
            distance,
            point: ray.at(distance),
            normal,
            uv,
            barycentric: Vec3::new(w, u, v),
            face_index,
        })
    }
}

/// High-level geometry descriptor attached to a [`crate::Mesh`].
///
/// Parametric shapes allow `relic-render`'s `Renderer` to hardware-instance meshes of identical
/// topology together while supporting arbitrary [`Geometry::custom`] triangle meshes.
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
    /// Vertical cylinder or tapered frustum along `Y` (`-height/2..=+height/2`).
    Cylinder {
        /// Radius of the top cap at `+height / 2` (`>= 0.0`).
        radius_top: f32,
        /// Radius of the bottom cap at `-height / 2` (`>= 0.0`).
        radius_bottom: f32,
        /// Total height along `Y`.
        height: f32,
        /// Radial slice subdivisions around `Y`.
        radial_segments: u32,
        /// When `true`, omits top and bottom disc caps.
        open_ended: bool,
    },
    /// Vertical cone along `Y` with apex at `+height / 2` and circular base at `-height / 2`.
    Cone {
        /// Base radius at `-height / 2`.
        radius: f32,
        /// Total height along `Y`.
        height: f32,
        /// Radial slice subdivisions around `Y`.
        radial_segments: u32,
        /// When `true`, omits the bottom disc cap.
        open_ended: bool,
    },
    /// Torus ring in the `XY` plane centered at the origin (hole along `Z`, matching Three.js).
    Torus {
        /// Major ring radius from the origin to the center of the tube.
        radius: f32,
        /// Minor cross-sectional tube radius.
        tube: f32,
        /// Subdivisions around the minor tube cross-section.
        radial_segments: u32,
        /// Subdivisions around the major ring circumference.
        tubular_segments: u32,
    },
    /// Vertical capsule along `Y`: a cylinder of height `length` capped by two hemispheres of `radius`
    /// (total height `length + 2 * radius`).
    Capsule {
        /// Hemisphere and shaft radius.
        radius: f32,
        /// Straight cylindrical shaft height between hemisphere centers.
        length: f32,
        /// Latitude rings per hemispherical cap.
        cap_segments: u32,
        /// Longitudinal slices around `Y`.
        radial_segments: u32,
    },
    /// Arbitrary caller-supplied indexed triangle mesh.
    Custom(Arc<MeshData>),
}

impl Geometry {
    /// Wraps custom indexed triangle [`MeshData`].
    pub fn custom(mesh: MeshData) -> Self {
        Self::Custom(Arc::new(mesh))
    }

    /// Wraps an already reference-counted [`MeshData`] (such as one memoized via [`crate::Cx3d::mesh_with`])
    /// without cloning vertices or indices.
    #[inline]
    pub fn from_shared(mesh: Arc<MeshData>) -> Self {
        Self::Custom(mesh)
    }

    /// Whether this geometry produces zero triangles (true only for an empty [`Self::Custom`]
    /// [`MeshData`]).
    #[inline]
    pub fn is_empty(&self) -> bool {
        match self {
            Self::Custom(data) => data.is_empty(),
            _ => false,
        }
    }

    /// Analytic `O(1)` local-space bounding box for parametric shapes, or [`MeshData::local_aabb`]
    /// for [`Self::Custom`].
    pub fn local_aabb(&self) -> Option<Aabb> {
        match self {
            Self::Box(size) => Some(Aabb::from_center_half(Vec3::ZERO, size.abs() * 0.5)),
            Self::Sphere { radius, .. } => {
                let r = radius.abs().max(1e-5);
                Some(Aabb::from_center_half(Vec3::ZERO, Vec3::splat(r)))
            }
            Self::Plane(ext) => Some(Aabb::from_center_half(
                Vec3::ZERO,
                Vec3::new(ext.x.abs() * 0.5, 0.0, ext.y.abs() * 0.5),
            )),
            Self::Cylinder {
                radius_top,
                radius_bottom,
                height,
                ..
            } => {
                let r = radius_top.abs().max(radius_bottom.abs()).max(1e-5);
                let hh = height.abs().max(1e-5) * 0.5;
                Some(Aabb::from_center_half(Vec3::ZERO, Vec3::new(r, hh, r)))
            }
            Self::Cone { radius, height, .. } => {
                let r = radius.abs().max(1e-5);
                let hh = height.abs().max(1e-5) * 0.5;
                Some(Aabb::from_center_half(Vec3::ZERO, Vec3::new(r, hh, r)))
            }
            Self::Torus { radius, tube, .. } => {
                let major = radius.abs().max(1e-5);
                let minor = tube.abs().max(1e-5);
                let outer = major + minor;
                Some(Aabb::from_center_half(
                    Vec3::ZERO,
                    Vec3::new(outer, outer, minor),
                ))
            }
            Self::Capsule { radius, length, .. } => {
                let r = radius.abs().max(1e-5);
                let hh = length.abs() * 0.5 + r;
                Some(Aabb::from_center_half(Vec3::ZERO, Vec3::new(r, hh, r)))
            }
            Self::Custom(data) => data.local_aabb(),
        }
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
            Self::Cylinder {
                radius_top,
                radius_bottom,
                height,
                radial_segments,
                open_ended,
            } => cylinder_mesh(
                *radius_top,
                *radius_bottom,
                *height,
                *radial_segments,
                *open_ended,
            ),
            Self::Cone {
                radius,
                height,
                radial_segments,
                open_ended,
            } => cone_mesh(*radius, *height, *radial_segments, *open_ended),
            Self::Torus {
                radius,
                tube,
                radial_segments,
                tubular_segments,
            } => torus_mesh(*radius, *tube, *radial_segments, *tubular_segments),
            Self::Capsule {
                radius,
                length,
                cap_segments,
                radial_segments,
            } => capsule_mesh(*radius, *length, *cap_segments, *radial_segments),
            Self::Custom(data) => (**data).clone(),
        }
    }
}

impl From<MeshData> for Geometry {
    #[inline]
    fn from(mesh: MeshData) -> Self {
        Self::custom(mesh)
    }
}

impl From<Arc<MeshData>> for Geometry {
    #[inline]
    fn from(mesh: Arc<MeshData>) -> Self {
        Self::Custom(mesh)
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

/// Three.js-style cylinder / frustum geometry builder (`CylinderGeometry::new(r_top, r_bot, h, segs)`).
#[derive(Clone, Copy, Debug)]
pub struct CylinderGeometry;

impl CylinderGeometry {
    /// A capped cylinder or tapered frustum along `Y` centered at the origin.
    #[expect(
        clippy::new_ret_no_self,
        reason = "Three.js-style geometry constructor returning the unified Geometry enum"
    )]
    pub fn new(radius_top: f32, radius_bottom: f32, height: f32, radial_segments: u32) -> Geometry {
        Geometry::Cylinder {
            radius_top: radius_top.abs(),
            radius_bottom: radius_bottom.abs(),
            height: height.abs().max(1e-5),
            radial_segments: radial_segments.clamp(3, 4096),
            open_ended: false,
        }
    }

    /// A capped cylinder of uniform `radius` and `height`.
    pub fn uniform(radius: f32, height: f32, radial_segments: u32) -> Geometry {
        Self::new(radius, radius, height, radial_segments)
    }

    /// An open-ended cylinder or frustum (without top or bottom disc caps).
    pub fn open(
        radius_top: f32,
        radius_bottom: f32,
        height: f32,
        radial_segments: u32,
    ) -> Geometry {
        Geometry::Cylinder {
            radius_top: radius_top.abs(),
            radius_bottom: radius_bottom.abs(),
            height: height.abs().max(1e-5),
            radial_segments: radial_segments.clamp(3, 4096),
            open_ended: true,
        }
    }
}

/// Three.js-style cone geometry builder (`ConeGeometry::new(radius, height, radial_segments)`).
#[derive(Clone, Copy, Debug)]
pub struct ConeGeometry;

impl ConeGeometry {
    /// A capped vertical cone with apex at `+height / 2` and circular base of `radius` at `-height / 2`.
    #[expect(
        clippy::new_ret_no_self,
        reason = "Three.js-style geometry constructor returning the unified Geometry enum"
    )]
    pub fn new(radius: f32, height: f32, radial_segments: u32) -> Geometry {
        Geometry::Cone {
            radius: radius.abs().max(1e-5),
            height: height.abs().max(1e-5),
            radial_segments: radial_segments.clamp(3, 4096),
            open_ended: false,
        }
    }

    /// An open-ended vertical cone (without the bottom disc cap).
    pub fn open(radius: f32, height: f32, radial_segments: u32) -> Geometry {
        Geometry::Cone {
            radius: radius.abs().max(1e-5),
            height: height.abs().max(1e-5),
            radial_segments: radial_segments.clamp(3, 4096),
            open_ended: true,
        }
    }
}

/// Three.js-style torus geometry builder (`TorusGeometry::new(radius, tube, radial_segments, tubular_segments)`).
#[derive(Clone, Copy, Debug)]
pub struct TorusGeometry;

impl TorusGeometry {
    /// A torus ring in the `XY` plane centered at the origin (major `radius`, minor `tube` radius).
    #[expect(
        clippy::new_ret_no_self,
        reason = "Three.js-style geometry constructor returning the unified Geometry enum"
    )]
    pub fn new(radius: f32, tube: f32, radial_segments: u32, tubular_segments: u32) -> Geometry {
        Geometry::Torus {
            radius: radius.abs().max(1e-5),
            tube: tube.abs().max(1e-5),
            radial_segments: radial_segments.clamp(3, 250),
            tubular_segments: tubular_segments.clamp(3, 250),
        }
    }
}

/// Three.js-style capsule geometry builder (`CapsuleGeometry::new(radius, length, cap_segments, radial_segments)`).
#[derive(Clone, Copy, Debug)]
pub struct CapsuleGeometry;

impl CapsuleGeometry {
    /// A vertical capsule along `Y` with straight shaft `length` and hemispherical end caps of `radius`.
    #[expect(
        clippy::new_ret_no_self,
        reason = "Three.js-style geometry constructor returning the unified Geometry enum"
    )]
    pub fn new(radius: f32, length: f32, cap_segments: u32, radial_segments: u32) -> Geometry {
        Geometry::Capsule {
            radius: radius.abs().max(1e-5),
            length: length.abs(),
            cap_segments: cap_segments.clamp(2, 120),
            radial_segments: radial_segments.clamp(3, 240),
        }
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
            let theta = if j == slices { 0.0 } else { u * TAU };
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

/// Builds a vertical cylinder or tapered frustum along `Y` centered at the origin (`-height/2..=+height/2`),
/// with sloped unit lateral normals, separate flat cap vertices, `[0..=1]` UVs, and `u16`-safe clamping.
pub fn cylinder_mesh(
    radius_top: f32,
    radius_bottom: f32,
    height: f32,
    radial_segments: u32,
    open_ended: bool,
) -> MeshData {
    let mut r_top = radius_top.abs();
    let mut r_bot = radius_bottom.abs();
    if r_top <= 1e-6 && r_bot <= 1e-6 {
        r_top = 1e-5;
        r_bot = 1e-5;
    }
    let h = height.abs().max(1e-5);
    let half_h = h * 0.5;
    let seg = radial_segments.clamp(3, 4096);

    let slope_len = h.hypot(r_bot - r_top);
    let n_radial = h / slope_len;
    let n_y = (r_bot - r_top) / slope_len;

    let mut vertices = Vec::with_capacity((4 * (seg + 1) + 2) as usize);
    let mut indices = Vec::with_capacity((seg * 12) as usize);

    let has_top_ring = r_top > 1e-6;
    let has_bot_ring = r_bot > 1e-6;

    if has_top_ring && has_bot_ring {
        for j in 0..=seg {
            let u = j as f32 / seg as f32;
            let theta = if j == seg { 0.0 } else { u * TAU };
            let (sin_t, cos_t) = theta.sin_cos();
            let n = [n_radial * sin_t, n_y, n_radial * cos_t];
            vertices.push(Vertex::new(
                [r_top * sin_t, half_h, r_top * cos_t],
                n,
                [u, 0.0],
            ));
            vertices.push(Vertex::new(
                [r_bot * sin_t, -half_h, r_bot * cos_t],
                n,
                [u, 1.0],
            ));
        }
        for j in 0..seg {
            let t0 = (j * 2) as u16;
            let b0 = t0 + 1;
            let t1 = t0 + 2;
            let b1 = t0 + 3;
            indices.extend_from_slice(&[t0, b0, b1, t0, b1, t1]);
        }
    } else if has_bot_ring {
        // Apex at +half_h (standard cone): one non-degenerate triangle per radial slice.
        let apex_base = vertices.len() as u16;
        for j in 0..seg {
            let u_mid = (j as f32 + 0.5) / seg as f32;
            let (sin_m, cos_m) = (u_mid * TAU).sin_cos();
            let n = [n_radial * sin_m, n_y, n_radial * cos_m];
            vertices.push(Vertex::new([0.0, half_h, 0.0], n, [u_mid, 0.0]));
        }
        let ring_base = vertices.len() as u16;
        for j in 0..=seg {
            let u = j as f32 / seg as f32;
            let theta = if j == seg { 0.0 } else { u * TAU };
            let (sin_t, cos_t) = theta.sin_cos();
            let n = [n_radial * sin_t, n_y, n_radial * cos_t];
            vertices.push(Vertex::new(
                [r_bot * sin_t, -half_h, r_bot * cos_t],
                n,
                [u, 1.0],
            ));
        }
        for j in 0..seg {
            let apex = apex_base + j as u16;
            let b0 = ring_base + j as u16;
            let b1 = b0 + 1;
            indices.extend_from_slice(&[apex, b0, b1]);
        }
    } else {
        // Inverted cone: apex at -half_h, ring at +half_h.
        let apex_base = vertices.len() as u16;
        for j in 0..seg {
            let u_mid = (j as f32 + 0.5) / seg as f32;
            let (sin_m, cos_m) = (u_mid * TAU).sin_cos();
            let n = [n_radial * sin_m, n_y, n_radial * cos_m];
            vertices.push(Vertex::new([0.0, -half_h, 0.0], n, [u_mid, 1.0]));
        }
        let ring_base = vertices.len() as u16;
        for j in 0..=seg {
            let u = j as f32 / seg as f32;
            let theta = if j == seg { 0.0 } else { u * TAU };
            let (sin_t, cos_t) = theta.sin_cos();
            let n = [n_radial * sin_t, n_y, n_radial * cos_t];
            vertices.push(Vertex::new(
                [r_top * sin_t, half_h, r_top * cos_t],
                n,
                [u, 0.0],
            ));
        }
        for j in 0..seg {
            let t0 = ring_base + j as u16;
            let t1 = t0 + 1;
            let apex = apex_base + j as u16;
            indices.extend_from_slice(&[t0, apex, t1]);
        }
    }

    if !open_ended && has_top_ring {
        let center_idx = vertices.len() as u16;
        vertices.push(Vertex::new([0.0, half_h, 0.0], [0.0, 1.0, 0.0], [0.5, 0.5]));
        let ring_start = vertices.len() as u16;
        for j in 0..=seg {
            let u = j as f32 / seg as f32;
            let theta = if j == seg { 0.0 } else { u * TAU };
            let (sin_t, cos_t) = theta.sin_cos();
            vertices.push(Vertex::new(
                [r_top * sin_t, half_h, r_top * cos_t],
                [0.0, 1.0, 0.0],
                [0.5 + 0.5 * sin_t, 0.5 + 0.5 * cos_t],
            ));
        }
        for j in 0..seg {
            let p0 = ring_start + j as u16;
            indices.extend_from_slice(&[center_idx, p0, p0 + 1]);
        }
    }

    if !open_ended && has_bot_ring {
        let center_idx = vertices.len() as u16;
        vertices.push(Vertex::new(
            [0.0, -half_h, 0.0],
            [0.0, -1.0, 0.0],
            [0.5, 0.5],
        ));
        let ring_start = vertices.len() as u16;
        for j in 0..=seg {
            let u = j as f32 / seg as f32;
            let theta = if j == seg { 0.0 } else { u * TAU };
            let (sin_t, cos_t) = theta.sin_cos();
            vertices.push(Vertex::new(
                [r_bot * sin_t, -half_h, r_bot * cos_t],
                [0.0, -1.0, 0.0],
                [0.5 + 0.5 * sin_t, 0.5 - 0.5 * cos_t],
            ));
        }
        for j in 0..seg {
            let p0 = ring_start + j as u16;
            indices.extend_from_slice(&[center_idx, p0 + 1, p0]);
        }
    }

    MeshData::new(vertices, indices)
}

/// Builds a vertical cone along `Y` with apex at `+height / 2` and circular base of `radius` at `-height / 2`.
pub fn cone_mesh(radius: f32, height: f32, radial_segments: u32, open_ended: bool) -> MeshData {
    cylinder_mesh(
        0.0,
        radius.abs().max(1e-5),
        height,
        radial_segments,
        open_ended,
    )
}

/// Builds a smooth torus ring in the `XY` plane centered at the origin (major `radius` around `Z`,
/// cross-sectional `tube` radius, clamped so vertex count fits in `u16`).
pub fn torus_mesh(radius: f32, tube: f32, radial_segments: u32, tubular_segments: u32) -> MeshData {
    let major = radius.abs().max(1e-5);
    let minor = tube.abs().max(1e-5);
    let rad_seg = radial_segments.clamp(3, 250);
    let tub_seg = tubular_segments.clamp(3, 250);

    let mut vertices = Vec::with_capacity(((rad_seg + 1) * (tub_seg + 1)) as usize);
    let mut indices = Vec::with_capacity((rad_seg * tub_seg * 6) as usize);

    for i in 0..=rad_seg {
        let v = i as f32 / rad_seg as f32;
        let phi = if i == rad_seg { 0.0 } else { v * TAU };
        let (sin_phi, cos_phi) = phi.sin_cos();
        for j in 0..=tub_seg {
            let u = j as f32 / tub_seg as f32;
            let theta = if j == tub_seg { 0.0 } else { u * TAU };
            let (sin_theta, cos_theta) = theta.sin_cos();
            let ring_r = major + minor * cos_phi;
            let pos = [ring_r * cos_theta, ring_r * sin_theta, minor * sin_phi];
            let n = [cos_phi * cos_theta, cos_phi * sin_theta, sin_phi];
            vertices.push(Vertex::new(pos, n, [u, v]));
        }
    }

    let stride = tub_seg + 1;
    for i in 0..rad_seg {
        for j in 0..tub_seg {
            let a = (i * stride + j) as u16;
            let b = (i * stride + j + 1) as u16;
            let c = ((i + 1) * stride + j + 1) as u16;
            let d = ((i + 1) * stride + j) as u16;
            indices.extend_from_slice(&[a, b, d, b, c, d]);
        }
    }

    MeshData::new(vertices, indices)
}

/// Builds a smooth vertical capsule along `Y` centered at the origin (`length` straight cylinder
/// shaft plus two hemispherical caps of `radius`, clamped so vertex count fits in `u16`).
pub fn capsule_mesh(radius: f32, length: f32, cap_segments: u32, radial_segments: u32) -> MeshData {
    let r = radius.abs().max(1e-5);
    let len = length.abs();
    let half_len = len * 0.5;
    let cap_seg = cap_segments.clamp(2, 120);
    let rad_seg = radial_segments.clamp(3, 240);

    let total_arc = (PI * r + len).max(1e-5);
    let has_shaft = len > 1e-6;
    let ring_count = if has_shaft {
        2 * cap_seg + 2
    } else {
        2 * cap_seg + 1
    };

    let mut vertices = Vec::with_capacity((ring_count * (rad_seg + 1)) as usize);
    let mut indices = Vec::with_capacity(((ring_count - 1) * rad_seg * 6) as usize);

    // Top hemisphere: north pole (+half_len + r) down to upper equator (+half_len).
    for k in 0..=cap_seg {
        let t = k as f32 / cap_seg as f32;
        let phi = t * FRAC_PI_2;
        let v = ((phi * r) / total_arc).clamp(0.0, 1.0);
        push_capsule_ring(&mut vertices, r, half_len, phi, v, rad_seg);
    }

    // Bottom hemisphere: lower equator (-half_len) down to south pole (-half_len - r).
    let start_k = if has_shaft { 0 } else { 1 };
    for k in start_k..=cap_seg {
        let t = k as f32 / cap_seg as f32;
        let phi = FRAC_PI_2 + t * FRAC_PI_2;
        let arc = FRAC_PI_2 * r + len + t * FRAC_PI_2 * r;
        let v = (arc / total_arc).clamp(0.0, 1.0);
        push_capsule_ring(&mut vertices, r, -half_len, phi, v, rad_seg);
    }

    let stride = rad_seg + 1;
    let bands = ring_count - 1;
    for row in 0..bands {
        for j in 0..rad_seg {
            let a = (row * stride + j) as u16;
            let b = ((row + 1) * stride + j) as u16;
            let c = ((row + 1) * stride + j + 1) as u16;
            let d = (row * stride + j + 1) as u16;
            if row > 0 {
                indices.extend_from_slice(&[a, d, b]);
            }
            if row + 1 < bands {
                indices.extend_from_slice(&[b, d, c]);
            }
        }
    }

    MeshData::new(vertices, indices)
}

fn push_capsule_ring(
    vertices: &mut Vec<Vertex>,
    radius: f32,
    center_y: f32,
    phi: f32,
    v: f32,
    rad_seg: u32,
) {
    let (sin_phi, cos_phi) = phi.sin_cos();
    for j in 0..=rad_seg {
        let u = j as f32 / rad_seg as f32;
        let theta = if j == rad_seg { 0.0 } else { u * TAU };
        let (sin_t, cos_t) = theta.sin_cos();
        let n = [sin_phi * cos_t, cos_phi, sin_phi * sin_t];
        let pos = [n[0] * radius, center_y + n[1] * radius, n[2] * radius];
        vertices.push(Vertex::new(pos, n, [u, v]));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tri_normal(p: [[f32; 3]; 3]) -> Vec3 {
        let [a, b, c] = p.map(Vec3::from);
        (b - a).cross(c - a)
    }

    fn assert_valid_outward_mesh(geom: &Geometry) {
        let mesh = geom.to_mesh_data();
        assert!(!mesh.is_empty());
        assert!(mesh.vertices.len() <= usize::from(u16::MAX));

        let analytic_aabb = geom.local_aabb().expect("analytic AABB");
        let mesh_aabb = mesh.local_aabb().expect("mesh AABB");
        assert!(analytic_aabb.size().min_element() >= 0.0);
        assert!(
            mesh_aabb
                .min
                .cmpge(analytic_aabb.min - Vec3::splat(1e-4))
                .all()
        );
        assert!(
            mesh_aabb
                .max
                .cmple(analytic_aabb.max + Vec3::splat(1e-4))
                .all()
        );

        for v in &mesh.vertices {
            let n_len = Vec3::from(v.normal).length();
            assert!((n_len - 1.0).abs() < 1e-4, "unnormalized normal: {n_len}");
            assert!(
                (0.0..=1.0).contains(&v.uv[0]),
                "u out of bounds: {}",
                v.uv[0]
            );
            assert!(
                (0.0..=1.0).contains(&v.uv[1]),
                "v out of bounds: {}",
                v.uv[1]
            );
        }

        for tri in mesh.indices.as_chunks::<3>().0 {
            let va = mesh.vertices[tri[0] as usize];
            let vb = mesh.vertices[tri[1] as usize];
            let vc = mesh.vertices[tri[2] as usize];
            let face_n = tri_normal([va.pos, vb.pos, vc.pos]);
            assert!(
                face_n.length_squared() > 1e-12,
                "degenerate zero-area triangle emitted"
            );
            let avg_vertex_n =
                (Vec3::from(va.normal) + Vec3::from(vb.normal) + Vec3::from(vc.normal)) / 3.0;
            assert!(
                face_n.dot(avg_vertex_n) > 0.0,
                "triangle winds opposite its outward vertex normals: face={face_n}, vn={avg_vertex_n}"
            );
        }
    }

    #[test]
    fn box_geometry_and_mesh_wind_outward_and_respect_extents() {
        let m = BoxGeometry::new(2.0, 4.0, 6.0).to_mesh_data();
        assert_eq!((m.vertices.len(), m.indices.len()), (24, 36));
        assert_eq!(m.triangle_count(), 12);
        assert_eq!(m.unique_edges().len(), 18);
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
        assert_eq!(m.unique_edges().len(), 5);
        for tri in m.indices.as_chunks::<3>().0 {
            let p = [
                m.vertices[tri[0] as usize].pos,
                m.vertices[tri[1] as usize].pos,
                m.vertices[tri[2] as usize].pos,
            ];
            assert!(tri_normal(p).dot(Vec3::Y) > 0.0);
        }
    }

    #[test]
    fn cylinder_cone_torus_and_capsule_wind_ccw_outward_with_valid_uvs_and_aabbs() {
        for geom in [
            CylinderGeometry::uniform(1.0, 2.5, 24),
            CylinderGeometry::new(0.4, 1.2, 2.0, 20),
            CylinderGeometry::open(0.6, 1.0, 1.8, 16),
            ConeGeometry::new(1.1, 2.4, 24),
            ConeGeometry::open(1.1, 2.4, 16),
            TorusGeometry::new(1.8, 0.45, 20, 36),
            CapsuleGeometry::new(0.6, 1.8, 10, 24),
        ] {
            assert_valid_outward_mesh(&geom);
            assert!(!geom.to_mesh_data().unique_edges().is_empty());
        }

        // Verify extreme subdivision counts clamp safely into u16.
        let big_torus = torus_mesh(2.0, 0.5, 9999, 9999);
        assert!(big_torus.vertices.len() <= usize::from(u16::MAX));
        let big_cyl = cylinder_mesh(1.0, 1.0, 2.0, 999_999, false);
        assert!(big_cyl.vertices.len() <= usize::from(u16::MAX));

        // Verify with_uv_scale multiplies UV coordinates cleanly.
        let scaled = PlaneGeometry::new(2.0, 2.0)
            .to_mesh_data()
            .with_uv_scale(Vec2::new(4.0, 2.0));
        assert!((scaled.vertices[2].uv[0] - 4.0).abs() < 1e-6);
        assert!((scaled.vertices[2].uv[1] - 2.0).abs() < 1e-6);
    }

    #[test]
    fn warm_bvh_prebuilds_and_caches_hierarchy_across_threads() {
        let mesh = Arc::new(MeshData::unit_sphere(16, 24));
        assert!(!mesh.has_cached_bvh());
        let bg = Arc::clone(&mesh);
        std::thread::spawn(move || bg.warm_bvh())
            .join()
            .expect("background warm_bvh thread should not panic");
        assert!(mesh.has_cached_bvh());
        // Calling warm_bvh again is an idempotent no-op.
        mesh.warm_bvh();
        assert!(mesh.has_cached_bvh());
    }

    #[test]
    fn a_shared_mesh_equals_itself_unread_and_equal_content_still_compares_equal() {
        let mut mesh = MeshData::unit_sphere(8, 12);
        let twin = Geometry::custom(mesh.clone());
        let shared = Geometry::custom(mesh.clone());
        assert_eq!(shared, shared.clone());
        assert_eq!(shared, twin, "equal content in another allocation");
        let mut moved = mesh.clone();
        moved.vertices[7].pos[1] += 0.5;
        assert_ne!(shared, Geometry::custom(moved));
        let lightmapped = mesh.clone();
        let uvs = vec![[0.5; 2]; lightmapped.vertices.len()];
        assert_ne!(shared, Geometry::custom(lightmapped.with_lightmap_uvs(uvs)));

        mesh.vertices[3].pos[0] = f32::NAN;
        let shared = Arc::new(mesh);
        assert_eq!(shared, Arc::clone(&shared));
        assert_ne!(
            *shared,
            MeshData::clone(&shared),
            "a copy is read, and NaN differs"
        );

        // Re-stating the same shared mesh leaves the picking hierarchy alone.
        let mut scene = crate::Scene::new();
        let material = crate::StandardMaterial::default();
        scene.upsert_mesh("mesh", Geometry::from_shared(Arc::clone(&shared)), material);
        let revision = scene.meshes_tlas_revision;
        scene.upsert_mesh("mesh", Geometry::from_shared(Arc::clone(&shared)), material);
        assert_eq!(scene.meshes_tlas_revision, revision);
        scene.upsert_mesh("mesh", twin, material);
        assert_ne!(scene.meshes_tlas_revision, revision);
    }

    #[test]
    fn local_aabb_caches_preserves_clone_eq_and_refreshes_on_mutation() {
        let mut mesh = BoxGeometry::new(2.0, 4.0, 6.0).to_mesh_data();
        let uncached = mesh.clone();
        let initial = mesh.local_aabb().expect("box AABB");
        assert_eq!(initial.min, Vec3::new(-1.0, -2.0, -3.0));
        assert_eq!(initial.max, Vec3::new(1.0, 2.0, 3.0));
        // Cached state does not affect PartialEq against an uncached twin, and Clone carries it.
        assert_eq!(mesh, uncached);
        let cloned = mesh.clone();
        assert_eq!(cloned.local_aabb(), Some(initial));

        // Mutating an endpoint or length invalidates the fast-path guard immediately.
        mesh.vertices[0].pos[0] = -10.0;
        assert_eq!(mesh.local_aabb().expect("mutated endpoint").min.x, -10.0);

        // Mutating an interior vertex followed by rebuild_bvh refreshes the cached AABB.
        mesh.vertices[0].pos[0] = -1.0;
        mesh.vertices[10].pos[1] = 25.0;
        mesh.rebuild_bvh();
        assert_eq!(mesh.local_aabb().expect("rebuilt interior").max.y, 25.0);

        // Empty custom geometry reports is_empty() and None AABB.
        let empty = MeshData::default();
        assert_eq!(empty.local_aabb(), None);
        assert!(Geometry::custom(empty).is_empty());
        assert!(!BoxGeometry::cube(1.0).is_empty());
    }
}
