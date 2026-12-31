//! Global 3D Signed Distance Field (SDF) volume baker, analytic + SAH-[`Bvh`] mesh primitives,
//! and CPU reference sphere-traced soft-shadow (DFSS) & Distance Field Ambient Occlusion (DFAO)
//! evaluators.
//!
//! [`GlobalSdfVolume`] evaluates exact signed Euclidean distances across a world-space AABB
//! (default `64 × 32 × 64`, configurable up to `128 × 128 × 128` including `96 × 48 × 96`) for
//! analytic [`SdfPrimitiveShape`]s (`Box`, `Sphere`, `Capsule`, `Cylinder`, `Torus`) and arbitrary
//! [`MeshData`] via [`Bvh::signed_distance`]. The baked voxel grid exports compact IEEE-754
//! `R16Float` ([`GlobalSdfVolume::volume_r16f`]) and signed-bias + gradient `Rgba8Unorm`
//! ([`GlobalSdfVolume::volume_rgba8`]) buffers for `wgpu::Features::empty()` 3D texture upload.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use glam::{Mat4, Quat, Vec2, Vec3};

use crate::bvh::Bvh;
use crate::cull::transform_aabb;
use crate::geometry::{Geometry, MeshData};
use crate::raycast::Aabb;
use crate::scene::Transform;
use crate::world::Scene;

mod baker;
mod queries;
#[cfg(test)]
mod tests;

pub use baker::{decode_sdf_f16, encode_sdf_f16, extract_scene_sdf_primitives};

static NEXT_SDF_CONTENT_ID: AtomicU64 = AtomicU64::new(1);

#[inline]
fn next_sdf_content_id() -> u64 {
    NEXT_SDF_CONTENT_ID.fetch_add(1, Ordering::Relaxed)
}

/// Minimum voxel count along any axis of a [`GlobalSdfVolume`].
pub const MIN_GLOBAL_SDF_RESOLUTION: u32 = 8;

/// Maximum voxel count along any axis of a [`GlobalSdfVolume`] (fits comfortably within
/// `Limits::downlevel_defaults().max_texture_dimension_3d == 256`).
pub const MAX_GLOBAL_SDF_RESOLUTION: u32 = 128;

/// Default `[nx, ny, nz]` voxel dimensions of a [`GlobalSdfConfig`] (`64 × 32 × 64` = `256 KiB` in
/// `R16Float`).
pub const DEFAULT_GLOBAL_SDF_RESOLUTION: [u32; 3] = [64, 32, 64];

/// Minimum DFSS sphere-trace step budget accepted by [`GlobalSdfConfig`].
pub const MIN_SDF_TRACE_STEPS: u32 = 4;

/// Maximum DFSS sphere-trace step budget accepted by [`GlobalSdfConfig`].
pub const MAX_SDF_TRACE_STEPS: u32 = 64;

/// Default DFSS sphere-trace step budget (`24` steps).
pub const DEFAULT_SDF_TRACE_STEPS: u32 = 24;

/// Default DFAO hemisphere cone-march step count (`5` steps).
pub const DEFAULT_DFAO_STEPS: u32 = 5;

/// Geometric shape evaluated by the [`GlobalSdfVolume`] baker in local coordinates.
#[derive(Clone, Debug)]
pub enum SdfPrimitiveShape {
    /// Axis-aligned box centered at the local origin with positive `half_extents`.
    Box {
        /// Half-width, half-height, and half-depth in local units.
        half_extents: Vec3,
    },
    /// Sphere centered at the local origin with positive `radius`.
    Sphere {
        /// Sphere radius in local units.
        radius: f32,
    },
    /// Vertical (`Y`-axis) capsule centered at the local origin with straight shaft extending
    /// `[-half_height, +half_height]` and hemispherical caps of `radius`.
    Capsule {
        /// Hemisphere and shaft radius in local units.
        radius: f32,
        /// Half of the straight cylindrical shaft length along `Y`.
        half_height: f32,
    },
    /// Vertical (`Y`-axis) capped cylinder centered at the local origin with circular `radius` in
    /// `XZ` and height spanning `[-half_height, +half_height]`.
    Cylinder {
        /// Circular radius in the `XZ` plane.
        radius: f32,
        /// Half-height along `Y`.
        half_height: f32,
    },
    /// Torus ring in the `XY` plane (revolved around the `Z` axis, matching
    /// [`crate::TorusGeometry`]) with `major_radius` and tube `minor_radius`.
    Torus {
        /// Distance from the origin to the center of the tube ring in `XY`.
        major_radius: f32,
        /// Radius of the circular tube cross-section.
        minor_radius: f32,
    },
    /// Arbitrary indexed triangle mesh accelerated by a 12-bin SAH [`Bvh`].
    MeshBvh {
        /// Source triangle mesh.
        mesh: Arc<MeshData>,
        /// Pre-built SAH [`Bvh`] over `mesh`.
        bvh: Arc<Bvh>,
    },
}

impl SdfPrimitiveShape {
    /// Builds a box shape from full `(width, height, depth)` extents.
    #[inline]
    #[must_use]
    pub fn from_box_size(size: Vec3) -> Self {
        Self::Box {
            half_extents: size.abs() * 0.5,
        }
    }

    /// Builds an arbitrary mesh SDF primitive shape, constructing or reusing its SAH [`Bvh`].
    #[must_use]
    pub fn from_mesh(mesh: Arc<MeshData>) -> Self {
        let bvh = Arc::new(Bvh::from_mesh(&mesh));
        Self::MeshBvh { mesh, bvh }
    }

    /// Converts a Relic [`Geometry`] descriptor into its tightest [`SdfPrimitiveShape`], choosing
    /// exact analytic primitives where available and falling back to [`Self::MeshBvh`] for tapered
    /// frusta, cones, and custom procedural meshes. Single-sided zero-thickness planes return a
    /// thin slab box so ground floors participate cleanly in DFAO and contact grounding.
    #[must_use]
    pub fn from_geometry(geometry: &Geometry) -> Self {
        match geometry {
            Geometry::Box(size) => Self::Box {
                half_extents: size.abs().max(Vec3::splat(1.0e-4)) * 0.5,
            },
            Geometry::Sphere { radius, .. } => Self::Sphere {
                radius: radius.abs().max(1.0e-4),
            },
            Geometry::Capsule { radius, length, .. } => Self::Capsule {
                radius: radius.abs().max(1.0e-4),
                half_height: length.abs() * 0.5,
            },
            Geometry::Cylinder {
                radius_top,
                radius_bottom,
                height,
                open_ended: false,
                ..
            } if (radius_top - radius_bottom).abs() <= 1.0e-4 => Self::Cylinder {
                radius: radius_top.abs().max(1.0e-4),
                half_height: height.abs().max(1.0e-4) * 0.5,
            },
            Geometry::Torus { radius, tube, .. } => Self::Torus {
                major_radius: radius.abs().max(1.0e-4),
                minor_radius: tube.abs().max(1.0e-4),
            },
            Geometry::Plane(size) => Self::Box {
                half_extents: Vec3::new(
                    size.x.abs().max(1.0e-4) * 0.5,
                    0.025,
                    size.y.abs().max(1.0e-4) * 0.5,
                ),
            },
            Geometry::Custom(mesh) => Self::from_mesh(Arc::clone(mesh)),
            other => Self::from_mesh(Arc::new(other.to_mesh_data())),
        }
    }

    /// Local-space axis-aligned bounding box of this primitive shape.
    #[must_use]
    pub fn local_aabb(&self) -> Aabb {
        match self {
            Self::Box { half_extents } => {
                let h = half_extents.abs();
                Aabb::new(-h, h)
            }
            Self::Sphere { radius } => {
                let r = radius.abs();
                Aabb::new(Vec3::splat(-r), Vec3::splat(r))
            }
            Self::Capsule {
                radius,
                half_height,
            } => {
                let r = radius.abs();
                let hy = half_height.abs() + r;
                Aabb::new(Vec3::new(-r, -hy, -r), Vec3::new(r, hy, r))
            }
            Self::Cylinder {
                radius,
                half_height,
            } => {
                let r = radius.abs();
                let hy = half_height.abs();
                Aabb::new(Vec3::new(-r, -hy, -r), Vec3::new(r, hy, r))
            }
            Self::Torus {
                major_radius,
                minor_radius,
            } => {
                let r_xy = major_radius.abs() + minor_radius.abs();
                let r_z = minor_radius.abs();
                Aabb::new(Vec3::new(-r_xy, -r_xy, -r_z), Vec3::new(r_xy, r_xy, r_z))
            }
            Self::MeshBvh { mesh, bvh } => bvh
                .root_aabb()
                .or_else(|| mesh.local_aabb())
                .unwrap_or_else(|| Aabb::new(Vec3::ZERO, Vec3::ZERO)),
        }
    }

    /// Exact local-space signed Euclidean distance at `p` (`< 0` inside, `0` on surface, `> 0`
    /// outside).
    #[inline]
    #[must_use]
    pub fn local_signed_distance(&self, p: Vec3) -> f32 {
        match self {
            Self::Box { half_extents } => {
                let q = p.abs() - half_extents.abs();
                q.max(Vec3::ZERO).length() + q.x.max(q.y.max(q.z)).min(0.0)
            }
            Self::Sphere { radius } => p.length() - radius.abs(),
            Self::Capsule {
                radius,
                half_height,
            } => {
                let hh = half_height.abs();
                let q = Vec3::new(p.x, p.y - p.y.clamp(-hh, hh), p.z);
                q.length() - radius.abs()
            }
            Self::Cylinder {
                radius,
                half_height,
            } => {
                let r_xz = Vec2::new(p.x, p.z).length();
                let d = Vec2::new(r_xz - radius.abs(), p.y.abs() - half_height.abs());
                d.max(Vec2::ZERO).length() + d.x.max(d.y).min(0.0)
            }
            Self::Torus {
                major_radius,
                minor_radius,
            } => {
                let q = Vec2::new(Vec2::new(p.x, p.y).length() - major_radius.abs(), p.z);
                q.length() - minor_radius.abs()
            }
            Self::MeshBvh { mesh, bvh } => bvh
                .signed_distance(&mesh.vertices, &mesh.indices, p)
                .unwrap_or(f32::INFINITY),
        }
    }
}

/// Alias for [`SdfPrimitive`] avoiding name collisions when `relic-character` is also imported.
pub type GlobalSdfPrimitive = SdfPrimitive;

/// One placed geometric primitive fed into [`GlobalSdfVolume::bake`].
#[derive(Clone, Debug)]
pub struct SdfPrimitive {
    /// Local-space primitive shape.
    pub shape: SdfPrimitiveShape,
    /// Local → world affine matrix.
    pub world_from_local: Mat4,
}

impl SdfPrimitive {
    /// Places `shape` at `world_from_local`.
    #[inline]
    #[must_use]
    pub const fn new(shape: SdfPrimitiveShape, world_from_local: Mat4) -> Self {
        Self {
            shape,
            world_from_local,
        }
    }

    /// Places `shape` at [`Transform::IDENTITY`].
    #[inline]
    #[must_use]
    pub const fn identity(shape: SdfPrimitiveShape) -> Self {
        Self::new(shape, Mat4::IDENTITY)
    }

    /// Places `shape` using a [`Transform`].
    #[inline]
    #[must_use]
    pub fn from_transform(shape: SdfPrimitiveShape, transform: Transform) -> Self {
        Self::new(shape, transform.local_matrix())
    }

    /// Translates this primitive in world space to `(x, y, z)`, preserving rotation and scale.
    #[inline]
    #[must_use]
    pub fn with_xyz(mut self, x: f32, y: f32, z: f32) -> Self {
        self.world_from_local.w_axis = glam::Vec4::new(x, y, z, 1.0);
        self
    }

    /// Translates this primitive in world space to `position`, preserving rotation and scale.
    #[inline]
    #[must_use]
    pub fn with_translation(self, position: Vec3) -> Self {
        self.with_xyz(position.x, position.y, position.z)
    }

    /// Sets the rotation of this primitive while preserving its translation and column scales.
    #[must_use]
    pub fn with_rotation(mut self, rotation: Quat) -> Self {
        let sx = self.world_from_local.x_axis.truncate().length().max(1.0e-6);
        let sy = self.world_from_local.y_axis.truncate().length().max(1.0e-6);
        let sz = self.world_from_local.z_axis.truncate().length().max(1.0e-6);
        let pos = self.world_from_local.w_axis.truncate();
        self.world_from_local =
            Mat4::from_scale_rotation_translation(Vec3::new(sx, sy, sz), rotation, pos);
        self
    }

    /// Applies non-uniform scale `scale` to this primitive's local axes.
    #[must_use]
    pub fn with_scale(mut self, scale: Vec3) -> Self {
        let s = scale.abs().max(Vec3::splat(1.0e-6));
        let ax = self
            .world_from_local
            .x_axis
            .truncate()
            .normalize_or(Vec3::X)
            * s.x;
        let ay = self
            .world_from_local
            .y_axis
            .truncate()
            .normalize_or(Vec3::Y)
            * s.y;
        let az = self
            .world_from_local
            .z_axis
            .truncate()
            .normalize_or(Vec3::Z)
            * s.z;
        let pos = self.world_from_local.w_axis.truncate();
        self.world_from_local = Mat4::from_cols(
            ax.extend(0.0),
            ay.extend(0.0),
            az.extend(0.0),
            pos.extend(1.0),
        );
        self
    }

    /// Conservative world-space [`Aabb`] enclosing this primitive.
    #[inline]
    #[must_use]
    pub fn world_aabb(&self) -> Aabb {
        transform_aabb(self.shape.local_aabb(), self.world_from_local)
    }

    /// Evaluates the 1-Lipschitz world-space signed distance from `world_pos` to this primitive
    /// (`< 0.0` inside, `0.0` on surface, `> 0.0` outside).
    #[must_use]
    pub fn signed_distance(&self, world_pos: Vec3) -> f32 {
        baker::PreparedPrimitive::from_primitive(self).signed_distance(world_pos)
    }
}

/// Configuration for [`GlobalSdfVolume`] baking, sphere-traced Distance Field Soft Shadows (DFSS),
/// Distance Field Ambient Occlusion (DFAO), and the optional SDF Iso-Slice Debug Overlay.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GlobalSdfConfig {
    /// Whether DFSS, DFAO, and debug visualization execute when rendered.
    pub enabled: bool,
    /// World-space minimum corner of the 3D SDF volume.
    pub bounds_min: Vec3,
    /// World-space maximum corner of the 3D SDF volume.
    pub bounds_max: Vec3,
    /// Voxel counts `[nx, ny, nz]` along `X`, `Y`, and `Z` (clamped to `8..=128` per axis).
    pub resolution: [u32; 3],
    /// Light angular radius / penumbra softness in radians (`0.005..=0.85`, default `0.10`):
    /// smaller values yield crisp sun edges; larger values yield wide, velvety soft penumbras.
    pub penumbra_softness: f32,
    /// Directional soft-shadow darkening strength in `0.0..=1.0` (default `0.90`).
    pub shadow_intensity: f32,
    /// World-space hemisphere reach of Distance Field Ambient Occlusion in metres (default `3.0`).
    pub dfao_radius: f32,
    /// Distance Field Ambient Occlusion darkening strength in `0.0..=2.0` (default `0.80`).
    pub dfao_strength: f32,
    /// Maximum DFSS sphere-tracing steps toward the directional light (`4..=64`, default `24`).
    pub max_trace_steps: u32,
    /// Hemisphere normal cone-marching steps for DFAO (`2..=12`, default `5`).
    pub dfao_steps: u32,
    /// Surface normal offset in voxel units preventing self-shadow acne (default `1.1`).
    pub normal_bias: f32,
    /// Enables the real-time horizontal **SDF Iso-Slice Debug Overlay** contour visualization.
    pub debug_slice: bool,
    /// World-space `Y` height (metres) of the horizontal SDF Iso-Slice cutting plane.
    pub debug_slice_height: f32,
    /// When `true` (default), `Renderer` suppresses rasterized CSM shadow maps on the primary
    /// directional light while DFSS is active so wide SDF penumbras are never clipped by hard CSM
    /// edges.
    pub replace_directional_shadow_map: bool,
}

impl Default for GlobalSdfConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl GlobalSdfConfig {
    /// Creates an enabled [`GlobalSdfConfig`] with `64 × 32 × 64` resolution over
    /// `[-16, -2, -16]..=[16, 14, 16]`.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            enabled: true,
            bounds_min: Vec3::new(-16.0, -2.0, -16.0),
            bounds_max: Vec3::new(16.0, 14.0, 16.0),
            resolution: DEFAULT_GLOBAL_SDF_RESOLUTION,
            penumbra_softness: 0.10,
            shadow_intensity: 0.90,
            dfao_radius: 3.0,
            dfao_strength: 0.80,
            max_trace_steps: DEFAULT_SDF_TRACE_STEPS,
            dfao_steps: DEFAULT_DFAO_STEPS,
            normal_bias: 1.1,
            debug_slice: false,
            debug_slice_height: 1.35,
            replace_directional_shadow_map: true,
        }
    }

    /// Enables or disables the global SDF pass.
    #[inline]
    #[must_use]
    pub const fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    /// Sets the world-space AABB `[min, max]` covered by the 3D SDF volume.
    #[inline]
    #[must_use]
    pub fn with_bounds(mut self, min: Vec3, max: Vec3) -> Self {
        self.bounds_min = min.min(max);
        self.bounds_max = min.max(max);
        self
    }

    /// Sets the `[nx, ny, nz]` voxel grid resolution (clamped to `8..=128` per axis on bake).
    #[inline]
    #[must_use]
    pub const fn with_resolution(mut self, resolution: [u32; 3]) -> Self {
        self.resolution = resolution;
        self
    }

    /// Sets the penumbra softness / light angular radius in radians (`0.005..=0.85`).
    #[inline]
    #[must_use]
    pub const fn with_penumbra_softness(mut self, softness: f32) -> Self {
        self.penumbra_softness = softness;
        self
    }

    /// Alias for [`Self::with_penumbra_softness`] setting the directional light's effective
    /// angular radius in radians.
    #[inline]
    #[must_use]
    pub const fn with_light_angular_radius(self, radians: f32) -> Self {
        self.with_penumbra_softness(radians)
    }

    /// Sets the DFSS shadow darkening strength (`0.0..=1.0`).
    #[inline]
    #[must_use]
    pub const fn with_shadow_intensity(mut self, intensity: f32) -> Self {
        self.shadow_intensity = intensity;
        self
    }

    /// Sets the DFAO world-space hemisphere occlusion reach in metres.
    #[inline]
    #[must_use]
    pub const fn with_dfao_radius(mut self, radius: f32) -> Self {
        self.dfao_radius = radius;
        self
    }

    /// Sets the DFAO darkening strength (`0.0..=2.0`).
    #[inline]
    #[must_use]
    pub const fn with_dfao_strength(mut self, strength: f32) -> Self {
        self.dfao_strength = strength;
        self
    }

    /// Sets the maximum DFSS sphere-trace step count (`4..=64`, e.g. `16..=32`).
    #[inline]
    #[must_use]
    pub const fn with_max_trace_steps(mut self, steps: u32) -> Self {
        self.max_trace_steps = steps;
        self
    }

    /// Sets the DFAO cone-march step count (`2..=12`, typically `4..=6`).
    #[inline]
    #[must_use]
    pub const fn with_dfao_steps(mut self, steps: u32) -> Self {
        self.dfao_steps = steps;
        self
    }

    /// Sets the receiver surface normal offset in voxel units (`0.0..=4.0`).
    #[inline]
    #[must_use]
    pub const fn with_normal_bias(mut self, bias: f32) -> Self {
        self.normal_bias = bias;
        self
    }

    /// Enables or disables the real-time horizontal **SDF Iso-Slice Debug Overlay**.
    #[inline]
    #[must_use]
    pub const fn with_debug_slice(mut self, debug_slice: bool) -> Self {
        self.debug_slice = debug_slice;
        self
    }

    /// Sets the world-space `Y` height (metres) of the horizontal SDF Iso-Slice debug plane.
    #[inline]
    #[must_use]
    pub const fn with_debug_slice_height(mut self, height: f32) -> Self {
        self.debug_slice_height = height;
        self
    }

    /// Controls whether DFSS replaces rasterized CSM shadow maps on the primary directional light.
    #[inline]
    #[must_use]
    pub const fn with_replace_directional_shadow_map(mut self, replace: bool) -> Self {
        self.replace_directional_shadow_map = replace;
        self
    }

    /// Clamps all numeric fields to finite, valid ranges.
    #[must_use]
    pub fn sanitized(self) -> Self {
        let lo = if self.bounds_min.is_finite() {
            self.bounds_min
        } else {
            Vec3::splat(-16.0)
        };
        let hi = if self.bounds_max.is_finite() {
            self.bounds_max
        } else {
            Vec3::splat(16.0)
        };
        let min = lo.min(hi);
        let max = lo.max(hi).max(min + Vec3::splat(0.25));
        let resolution = self
            .resolution
            .map(|n| n.clamp(MIN_GLOBAL_SDF_RESOLUTION, MAX_GLOBAL_SDF_RESOLUTION));
        let finite_or = |v: f32, fallback: f32| if v.is_finite() { v } else { fallback };
        Self {
            enabled: self.enabled,
            bounds_min: min,
            bounds_max: max,
            resolution,
            penumbra_softness: finite_or(self.penumbra_softness, 0.10).clamp(0.005, 0.85),
            shadow_intensity: finite_or(self.shadow_intensity, 0.90).clamp(0.0, 1.0),
            dfao_radius: finite_or(self.dfao_radius, 3.0).clamp(0.1, 64.0),
            dfao_strength: finite_or(self.dfao_strength, 0.80).clamp(0.0, 2.0),
            max_trace_steps: self
                .max_trace_steps
                .clamp(MIN_SDF_TRACE_STEPS, MAX_SDF_TRACE_STEPS),
            dfao_steps: self.dfao_steps.clamp(2, 12),
            normal_bias: finite_or(self.normal_bias, 1.1).clamp(0.0, 4.0),
            debug_slice: self.debug_slice,
            debug_slice_height: finite_or(self.debug_slice_height, (min.y + max.y) * 0.35)
                .clamp(min.y, max.y),
            replace_directional_shadow_map: self.replace_directional_shadow_map,
        }
    }

    /// Whether any GPU shading or debug slice output is active.
    #[inline]
    #[must_use]
    pub fn active(&self) -> bool {
        self.enabled
            && (self.shadow_intensity > 0.0 || self.dfao_strength > 0.0 || self.debug_slice)
    }

    /// World-space dimensions `(width, height, depth)` of one voxel cell.
    #[inline]
    #[must_use]
    pub fn voxel_size(&self) -> Vec3 {
        let s = self.sanitized();
        let res = Vec3::new(
            s.resolution[0] as f32,
            s.resolution[1] as f32,
            s.resolution[2] as f32,
        );
        (s.bounds_max - s.bounds_min) / res
    }

    /// Inigo Quilez penumbra sharpness factor `k = 1.0 / tan(penumbra_softness)` derived from
    /// [`Self::penumbra_softness`].
    #[inline]
    #[must_use]
    pub fn penumbra_k(&self) -> f32 {
        let theta = if self.penumbra_softness.is_finite() {
            self.penumbra_softness.clamp(0.005, 0.85)
        } else {
            0.10
        };
        1.0 / theta.tan().max(0.005)
    }
}

/// Baked 3D Global Signed Distance Field volume over a world-space AABB.
///
/// Attach to [`Scene::global_sdf`] (or via [`Scene::with_global_sdf`]). Mutating runtime shading
/// fields on [`Self::config`] (`penumbra_softness`, `dfao_strength`, `dfao_radius`, `debug_slice`,
/// `max_trace_steps`, etc.) preserves [`Self::content_id`] so the renderer updates uniforms in
/// `O(1)` with zero 3D texture re-uploads.
#[derive(Clone, Debug)]
pub struct GlobalSdfVolume {
    bounds_min: Vec3,
    bounds_max: Vec3,
    resolution: [u32; 3],
    voxels: Vec<f32>,
    content_id: u64,
    /// Live DFSS, DFAO, and debug-slice shading parameters paired with this baked volume.
    pub config: GlobalSdfConfig,
}

impl GlobalSdfVolume {
    /// Heap memory occupied by the CPU `f32` voxel buffer.
    #[inline]
    pub(crate) fn heap_bytes(&self) -> usize {
        self.voxels.capacity() * size_of::<f32>()
    }

    /// Bakes a deterministic 3D [`GlobalSdfVolume`] from explicit `primitives` over `config`'s
    /// world AABB and resolution.
    #[must_use]
    pub fn bake(config: GlobalSdfConfig, primitives: &[SdfPrimitive]) -> Self {
        let cfg = config.sanitized();
        let voxels = baker::bake_voxels(&cfg, primitives);
        Self {
            bounds_min: cfg.bounds_min,
            bounds_max: cfg.bounds_max,
            resolution: cfg.resolution,
            voxels,
            content_id: next_sdf_content_id(),
            config: cfg,
        }
    }

    /// Extracts all visible shadow-casting [`crate::Mesh`], [`crate::InstancedMesh`], and
    /// [`crate::BatchedMesh`] surfaces from `scene` and bakes a 3D [`GlobalSdfVolume`].
    #[must_use]
    pub fn bake_scene(config: GlobalSdfConfig, scene: &Scene) -> Self {
        let primitives = extract_scene_sdf_primitives(scene);
        Self::bake(config, &primitives)
    }

    /// Minimum world-space corner of the baked volume.
    #[inline]
    #[must_use]
    pub const fn bounds_min(&self) -> Vec3 {
        self.bounds_min
    }

    /// Maximum world-space corner of the baked volume.
    #[inline]
    #[must_use]
    pub const fn bounds_max(&self) -> Vec3 {
        self.bounds_max
    }

    /// Baked `[nx, ny, nz]` voxel grid dimensions.
    #[inline]
    #[must_use]
    pub const fn resolution(&self) -> [u32; 3] {
        self.resolution
    }

    /// World-space dimensions `(dx, dy, dz)` of each voxel cell.
    #[inline]
    #[must_use]
    pub fn voxel_size(&self) -> Vec3 {
        let res = Vec3::new(
            self.resolution[0] as f32,
            self.resolution[1] as f32,
            self.resolution[2] as f32,
        );
        (self.bounds_max - self.bounds_min) / res
    }

    /// Revision identifier for GPU 3D texture upload caching; increments only when voxels are
    /// baked or mutated.
    #[inline]
    #[must_use]
    pub const fn content_id(&self) -> u64 {
        self.content_id
    }

    /// Raw contiguous `f32` signed-distance voxels in `z * ny * nx + y * nx + x` order (metres).
    #[inline]
    #[must_use]
    pub fn volume_f32(&self) -> &[f32] {
        &self.voxels
    }

    /// Encodes all signed-distance voxels as IEEE-754 binary16 (`u16`, `2` bytes/voxel) in
    /// `z * ny * nx + y * nx + x` order, directly uploadable to `wgpu::TextureDimension::D3`
    /// `wgpu::TextureFormat::R16Float`.
    #[must_use]
    pub fn volume_r16f(&self) -> Vec<u16> {
        self.voxels.iter().map(|&d| encode_sdf_f16(d)).collect()
    }

    /// Encodes the 3D volume as 4-channel `Rgba8Unorm` (`z * ny * nx + y * nx + x` order,
    /// `4` bytes/voxel): `.r` stores signed-bias distance `0.5 + 0.5 * clamp(d / band, -1, 1)`
    /// (with `band` equal to half the volume's diagonal) and `.gba` stores the outward unit SDF
    /// gradient normal `0.5 + 0.5 * n`.
    #[must_use]
    pub fn volume_rgba8(&self) -> Vec<u8> {
        baker::pack_volume_rgba8(self)
    }

    /// World-space center of voxel `index` (`[ix, iy, iz]`).
    #[inline]
    #[must_use]
    pub fn voxel_center(&self, index: [u32; 3]) -> Vec3 {
        let [nx, ny, nz] = self.resolution;
        let uvw = Vec3::new(
            (index[0].min(nx - 1) as f32 + 0.5) / nx as f32,
            (index[1].min(ny - 1) as f32 + 0.5) / ny as f32,
            (index[2].min(nz - 1) as f32 + 0.5) / nz as f32,
        );
        self.bounds_min + uvw * (self.bounds_max - self.bounds_min)
    }

    /// Exact stored `f32` signed distance at clamped integer voxel coordinates `[ix, iy, iz]`.
    #[inline]
    #[must_use]
    pub fn voxel(&self, index: [u32; 3]) -> f32 {
        let [nx, ny, nz] = self.resolution;
        let ix = index[0].min(nx - 1) as usize;
        let iy = index[1].min(ny - 1) as usize;
        let iz = index[2].min(nz - 1) as usize;
        let flat = (iz * ny as usize + iy) * nx as usize + ix;
        self.voxels.get(flat).copied().unwrap_or(0.0)
    }
}
