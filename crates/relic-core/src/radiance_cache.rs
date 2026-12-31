//! GPU-free World-Space Signed Distance Field (SDF) and multi-bounce Surface Radiance Cache
//! ([`SurfaceCacheConfig`], [`SurfaceProxy`], [`SurfaceCacheVolume`]).

mod bake;
mod extract;

use std::sync::atomic::{AtomicU64, Ordering};

use glam::{Quat, Vec3};

use crate::color::{hex_rgb, srgb_to_linear};
use crate::raycast::Aabb;
use crate::scene::Transform;

pub use crate::sdf_volume::{decode_sdf_f16, encode_sdf_f16};

static NEXT_SURFACE_CACHE_ID: AtomicU64 = AtomicU64::new(1);

#[inline]
fn next_surface_cache_id() -> u64 {
    NEXT_SURFACE_CACHE_ID.fetch_add(1, Ordering::Relaxed)
}

/// Default 3D voxel resolution `[nx, ny, nz]` of a [`SurfaceCacheVolume`] (`64 × 32 × 64`).
pub const DEFAULT_SURFACE_CACHE_DIMS: [u32; 3] = [64, 32, 64];
/// Minimum voxel count along any single axis of a [`SurfaceCacheVolume`].
pub const MIN_SURFACE_CACHE_AXIS: u32 = 4;
/// Maximum voxel count along any single axis of a [`SurfaceCacheVolume`].
pub const MAX_SURFACE_CACHE_AXIS: u32 = 128;
/// Maximum total voxel count (`nx * ny * nz`) permitted in a [`SurfaceCacheVolume`].
pub const MAX_SURFACE_CACHE_VOXELS: u32 = 524_288;
/// Maximum number of scene proxies extracted automatically into a [`SurfaceCacheVolume`].
pub const MAX_SURFACE_CACHE_PROXIES: usize = 512;
/// Maximum number of 3D mip levels stored in a [`SurfaceCacheVolume`] for glossy cone tracing.
pub const MAX_SURFACE_CACHE_MIPS: usize = 4;

const DEFAULT_BOUNDS_MIN: Vec3 = Vec3::new(-16.0, -2.0, -16.0);
const DEFAULT_BOUNDS_MAX: Vec3 = Vec3::new(16.0, 14.0, 16.0);

/// Configuration for baking and maintaining a world-space SDF + Surface Radiance Cache volume on a
/// [`crate::Scene`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfaceCacheConfig {
    /// Whether world-space surface cache baking is enabled.
    pub enabled: bool,
    /// 3D voxel grid dimensions `[nx, ny, nz]` (default `[64, 32, 64]`, clamped safely).
    pub grid_dims: [u32; 3],
    /// Explicit world-space axis-aligned bounding box covered by the 3D volume.
    pub bounds: Aabb,
    /// When `true`, expands or fits the volume bounds automatically around the extracted
    /// [`SurfaceProxy`] set padded by [`Self::bounds_padding`].
    pub auto_bounds: bool,
    /// World-space margin in metres added around automatically fitted proxy bounds (default `1.5`).
    pub bounds_padding: f32,
    /// Energy-conserving proxy-to-proxy multi-bounce emissive GI transfer factor (`0.0..=0.95`,
    /// default `0.65`).
    pub bounce_intensity: f32,
}

impl Default for SurfaceCacheConfig {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl SurfaceCacheConfig {
    /// Creates an enabled [`SurfaceCacheConfig`] at `64 × 32 × 64` resolution with automatic proxy
    /// bounds fitting and multi-bounce emissive radiance transfer.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            enabled: true,
            grid_dims: DEFAULT_SURFACE_CACHE_DIMS,
            bounds: Aabb {
                min: DEFAULT_BOUNDS_MIN,
                max: DEFAULT_BOUNDS_MAX,
            },
            auto_bounds: true,
            bounds_padding: 1.5,
            bounce_intensity: 0.65,
        }
    }

    /// Creates a disabled [`SurfaceCacheConfig`] (`enabled = false`).
    #[inline]
    #[must_use]
    pub const fn disabled() -> Self {
        Self {
            enabled: false,
            ..Self::new()
        }
    }

    /// Enables or disables surface cache baking.
    #[inline]
    #[must_use]
    pub const fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    /// Sets the 3D voxel grid resolution `[nx, ny, nz]` (clamped safely on bake).
    #[inline]
    #[must_use]
    pub const fn with_grid_dims(mut self, grid_dims: [u32; 3]) -> Self {
        self.grid_dims = grid_dims;
        self
    }

    /// Sets explicit world-space `[min, max]` bounds and disables [`Self::auto_bounds`].
    #[inline]
    #[must_use]
    pub fn with_bounds(mut self, min: Vec3, max: Vec3) -> Self {
        self.bounds = Aabb::new(min.min(max), min.max(max));
        self.auto_bounds = false;
        self
    }

    /// Sets explicit world-space [`Aabb`] bounds and disables [`Self::auto_bounds`].
    #[inline]
    #[must_use]
    pub fn with_aabb(mut self, bounds: Aabb) -> Self {
        self.bounds = Aabb::new(bounds.min.min(bounds.max), bounds.min.max(bounds.max));
        self.auto_bounds = false;
        self
    }

    /// Enables or disables automatic world-bounds fitting around the proxy set.
    #[inline]
    #[must_use]
    pub const fn with_auto_bounds(mut self, auto_bounds: bool) -> Self {
        self.auto_bounds = auto_bounds;
        self
    }

    /// Sets the world-space padding in metres added around automatic bounds (`0.25..=32.0`).
    #[inline]
    #[must_use]
    pub const fn with_bounds_padding(mut self, bounds_padding: f32) -> Self {
        self.bounds_padding = bounds_padding;
        self
    }

    /// Sets the proxy-to-proxy multi-bounce emissive transfer strength (`0.0..=0.95`).
    #[inline]
    #[must_use]
    pub const fn with_bounce_intensity(mut self, bounce_intensity: f32) -> Self {
        self.bounce_intensity = bounce_intensity;
        self
    }

    /// Returns a finite, clamped copy safe for CPU baking and 3D GPU texture allocation.
    #[must_use]
    pub fn sanitized(self) -> Self {
        let mut dims = [
            self.grid_dims[0].clamp(MIN_SURFACE_CACHE_AXIS, MAX_SURFACE_CACHE_AXIS),
            self.grid_dims[1].clamp(MIN_SURFACE_CACHE_AXIS, MAX_SURFACE_CACHE_AXIS),
            self.grid_dims[2].clamp(MIN_SURFACE_CACHE_AXIS, MAX_SURFACE_CACHE_AXIS),
        ];
        while dims[0] * dims[1] * dims[2] > MAX_SURFACE_CACHE_VOXELS {
            if dims[0] >= dims[1] && dims[0] >= dims[2] && dims[0] > MIN_SURFACE_CACHE_AXIS {
                dims[0] -= 1;
            } else if dims[2] >= dims[1] && dims[2] > MIN_SURFACE_CACHE_AXIS {
                dims[2] -= 1;
            } else if dims[1] > MIN_SURFACE_CACHE_AXIS {
                dims[1] -= 1;
            } else {
                break;
            }
        }
        let padding = if self.bounds_padding.is_finite() {
            self.bounds_padding.clamp(0.25, 32.0)
        } else {
            1.5
        };
        let bounce = if self.bounce_intensity.is_finite() {
            self.bounce_intensity.clamp(0.0, 0.95)
        } else {
            0.65
        };
        Self {
            enabled: self.enabled,
            grid_dims: dims,
            bounds: sanitize_aabb(self.bounds),
            auto_bounds: self.auto_bounds,
            bounds_padding: padding,
            bounce_intensity: bounce,
        }
    }

    /// Resolves the world-space [`Aabb`] for `proxies`, fitting around the proxies when
    /// [`Self::auto_bounds`] is `true`.
    #[must_use]
    pub fn resolved_bounds(&self, proxies: &[SurfaceProxy]) -> Aabb {
        let clean = self.sanitized();
        if !clean.auto_bounds || proxies.is_empty() {
            return clean.bounds;
        }
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = Vec3::splat(f32::NEG_INFINITY);
        let mut any = false;
        for proxy in proxies {
            let aabb = proxy.world_aabb();
            let span = (aabb.max - aabb.min).max_element();
            if !aabb.min.is_finite() || !aabb.max.is_finite() || span > 96.0 {
                continue;
            }
            lo = lo.min(aabb.min);
            hi = hi.max(aabb.max);
            any = true;
        }
        if !any {
            return clean.bounds;
        }
        let pad = Vec3::splat(clean.bounds_padding);
        sanitize_aabb(Aabb::new(lo - pad, hi + pad))
    }
}

fn sanitize_aabb(bounds: Aabb) -> Aabb {
    if !bounds.min.is_finite() || !bounds.max.is_finite() {
        return Aabb::new(DEFAULT_BOUNDS_MIN, DEFAULT_BOUNDS_MAX);
    }
    let lo = bounds
        .min
        .min(bounds.max)
        .clamp(Vec3::splat(-100_000.0), Vec3::splat(100_000.0));
    let hi = bounds
        .min
        .max(bounds.max)
        .clamp(Vec3::splat(-100_000.0), Vec3::splat(100_000.0));
    let center = 0.5 * (lo + hi);
    let half = (0.5 * (hi - lo)).max(Vec3::splat(0.5));
    Aabb::new(center - half, center + half)
}

/// Analytic 1-Lipschitz signed-distance primitive shape in a [`SurfaceProxy`]'s local frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SurfaceProxyShape {
    /// Axis-aligned box in local space spanning `[-half_extents, +half_extents]`.
    Box {
        /// Positive half-extents `(hx, hy, hz)` in metres.
        half_extents: Vec3,
    },
    /// Sphere centered on the local origin.
    Sphere {
        /// Positive sphere radius in metres.
        radius: f32,
    },
    /// Y-axis capsule spanning `(0, -half_segment, 0)` to `(0, +half_segment, 0)` with spherical
    /// end-caps of `radius`.
    Capsule {
        /// Positive capsule radius in metres.
        radius: f32,
        /// Half-length of the interior line segment along local `Y` in metres (`>= 0.0`).
        half_segment: f32,
    },
    /// Capped Y-axis cylinder spanning `-half_height..=+half_height` with radial extent `radius`.
    Cylinder {
        /// Positive cylinder radius in metres.
        radius: f32,
        /// Positive half-height along local `Y` in metres.
        half_height: f32,
    },
}

impl SurfaceProxyShape {
    /// Evaluates the exact Euclidean signed distance (`< 0` inside, `0` on surface, `> 0` outside)
    /// at `local_point`.
    #[inline]
    #[must_use]
    pub fn signed_distance(self, local_point: Vec3) -> f32 {
        match self {
            Self::Box { half_extents } => {
                let b = half_extents.abs().max(Vec3::splat(1e-4));
                let d = local_point.abs() - b;
                d.max(Vec3::ZERO).length() + d.max_element().min(0.0)
            }
            Self::Sphere { radius } => local_point.length() - radius.abs().max(1e-4),
            Self::Capsule {
                radius,
                half_segment,
            } => {
                let h = half_segment.abs();
                let r = radius.abs().max(1e-4);
                let cy = local_point.y.clamp(-h, h);
                Vec3::new(local_point.x, local_point.y - cy, local_point.z).length() - r
            }
            Self::Cylinder {
                radius,
                half_height,
            } => {
                let r = radius.abs().max(1e-4);
                let h = half_height.abs().max(1e-4);
                let radial = (local_point.x * local_point.x + local_point.z * local_point.z).sqrt();
                let dx = radial - r;
                let dy = local_point.y.abs() - h;
                let ox = dx.max(0.0);
                let oy = dy.max(0.0);
                (ox * ox + oy * oy).sqrt() + dx.max(dy).min(0.0)
            }
        }
    }

    /// Conservative local-space half-extents enclosing this primitive.
    #[inline]
    #[must_use]
    pub fn local_half_extents(self) -> Vec3 {
        match self {
            Self::Box { half_extents } => half_extents.abs().max(Vec3::splat(1e-4)),
            Self::Sphere { radius } => Vec3::splat(radius.abs().max(1e-4)),
            Self::Capsule {
                radius,
                half_segment,
            } => {
                let r = radius.abs().max(1e-4);
                Vec3::new(r, half_segment.abs() + r, r)
            }
            Self::Cylinder {
                radius,
                half_height,
            } => {
                let r = radius.abs().max(1e-4);
                Vec3::new(r, half_height.abs().max(1e-4), r)
            }
        }
    }

    #[inline]
    #[must_use]
    pub(crate) fn surface_area(self) -> f32 {
        let pi = std::f32::consts::PI;
        match self {
            Self::Box { half_extents } => {
                let e = half_extents.abs() * 2.0;
                2.0 * (e.x * e.y + e.y * e.z + e.z * e.x)
            }
            Self::Sphere { radius } => 4.0 * pi * radius.abs().powi(2),
            Self::Capsule {
                radius,
                half_segment,
            } => 2.0 * pi * radius.abs() * (2.0 * radius.abs() + half_segment.abs() * 2.0),
            Self::Cylinder {
                radius,
                half_height,
            } => 2.0 * pi * radius.abs() * (radius.abs() + half_height.abs() * 2.0),
        }
    }

    #[inline]
    pub(crate) fn with_scale(self, scale: Vec3) -> Self {
        let s = scale.abs().max(Vec3::splat(1e-4));
        match self {
            Self::Box { half_extents } => Self::Box {
                half_extents: (half_extents.abs() * s).max(Vec3::splat(1e-4)),
            },
            Self::Sphere { radius } => Self::Sphere {
                radius: (radius.abs() * ((s.x + s.y + s.z) * (1.0 / 3.0))).max(1e-4),
            },
            Self::Capsule {
                radius,
                half_segment,
            } => Self::Capsule {
                radius: (radius.abs() * 0.5 * (s.x + s.z)).max(1e-4),
                half_segment: half_segment.abs() * s.y,
            },
            Self::Cylinder {
                radius,
                half_height,
            } => Self::Cylinder {
                radius: (radius.abs() * 0.5 * (s.x + s.z)).max(1e-4),
                half_height: (half_height.abs() * s.y).max(1e-4),
            },
        }
    }
}

/// Analytic world-space SDF and PBR surface-radiance proxy baked into a [`SurfaceCacheVolume`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfaceProxy {
    /// Analytic primitive shape in local coordinates.
    pub shape: SurfaceProxyShape,
    /// World-space center position in metres.
    pub position: Vec3,
    /// Unit orientation quaternion from local space to world space.
    pub rotation: Quat,
    /// Linear RGB base albedo (`0.0..=1.0` per channel).
    pub albedo: [f32; 3],
    /// Linear RGB self-emission radiance (`>= 0.0`, HDR-capable).
    pub emissive: [f32; 3],
    /// Perceptual microfacet roughness (`0.0..=1.0`).
    pub roughness: f32,
    /// Metallic reflectance factor (`0.0..=1.0`).
    pub metallic: f32,
}

impl Default for SurfaceProxy {
    #[inline]
    fn default() -> Self {
        Self::box_shape(Vec3::splat(0.5))
    }
}

impl SurfaceProxy {
    /// Creates a [`SurfaceProxy`] with `shape` at the world origin and neutral matte albedo.
    #[inline]
    #[must_use]
    pub const fn new(shape: SurfaceProxyShape) -> Self {
        Self {
            shape,
            position: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            albedo: [0.5, 0.5, 0.5],
            emissive: [0.0, 0.0, 0.0],
            roughness: 0.5,
            metallic: 0.0,
        }
    }

    /// Creates a box [`SurfaceProxy`] with `half_extents` (`[-hx..hx, -hy..hy, -hz..hz]`).
    #[inline]
    #[must_use]
    pub const fn box_shape(half_extents: Vec3) -> Self {
        Self::new(SurfaceProxyShape::Box { half_extents })
    }

    /// Creates a box [`SurfaceProxy`] from full `(width, height, depth)` extents.
    #[inline]
    #[must_use]
    pub fn from_box_size(size: Vec3) -> Self {
        Self::box_shape(size.abs() * 0.5)
    }

    /// Creates a sphere [`SurfaceProxy`] of `radius` metres.
    #[inline]
    #[must_use]
    pub const fn sphere(radius: f32) -> Self {
        Self::new(SurfaceProxyShape::Sphere { radius })
    }

    /// Creates a Y-axis capsule [`SurfaceProxy`] with end-cap `radius` and `half_segment` length.
    #[inline]
    #[must_use]
    pub const fn capsule(radius: f32, half_segment: f32) -> Self {
        Self::new(SurfaceProxyShape::Capsule {
            radius,
            half_segment,
        })
    }

    /// Creates a capped Y-axis cylinder [`SurfaceProxy`] with `radius` and `half_height`.
    #[inline]
    #[must_use]
    pub const fn cylinder(radius: f32, half_height: f32) -> Self {
        Self::new(SurfaceProxyShape::Cylinder {
            radius,
            half_height,
        })
    }

    /// Sets the world-space center position.
    #[inline]
    #[must_use]
    pub const fn with_position(mut self, position: Vec3) -> Self {
        self.position = position;
        self
    }

    /// Sets the world-space center `(x, y, z)`.
    #[inline]
    #[must_use]
    pub const fn with_xyz(mut self, x: f32, y: f32, z: f32) -> Self {
        self.position = Vec3::new(x, y, z);
        self
    }

    /// Sets the local-to-world orientation quaternion (normalized safely).
    #[inline]
    #[must_use]
    pub fn with_rotation(mut self, rotation: Quat) -> Self {
        self.rotation = if rotation.is_finite() && rotation.length_squared() > 1e-8 {
            rotation.normalize()
        } else {
            Quat::IDENTITY
        };
        self
    }

    /// Applies a [`Transform`], folding non-unit scale into [`Self::shape`] so the resulting SDF
    /// remains strictly 1-Lipschitz.
    #[inline]
    #[must_use]
    pub fn with_transform(mut self, transform: Transform) -> Self {
        if transform.position.is_finite() {
            self.position = transform.position;
        }
        self = self.with_rotation(transform.rotation);
        if transform.scale.is_finite() {
            self.shape = self.shape.with_scale(transform.scale);
        }
        self
    }

    /// Sets the **linear** RGB base albedo (`0.0..=1.0` per channel).
    #[inline]
    #[must_use]
    pub const fn with_albedo(mut self, albedo: [f32; 3]) -> Self {
        self.albedo = albedo;
        self
    }

    /// Sets the base albedo from an sRGB `0xRRGGBB` hex literal.
    #[inline]
    #[must_use]
    pub fn with_albedo_hex(mut self, hex_srgb: u32) -> Self {
        self.albedo = srgb_to_linear(hex_rgb(hex_srgb));
        self
    }

    /// Sets the **linear** RGB HDR emissive radiance (`>= 0.0` per channel).
    #[inline]
    #[must_use]
    pub const fn with_emissive(mut self, emissive: [f32; 3]) -> Self {
        self.emissive = emissive;
        self
    }

    /// Sets the emissive radiance from an sRGB `0xRRGGBB` color multiplied by `intensity`.
    #[inline]
    #[must_use]
    pub fn with_emissive_hex(mut self, hex_srgb: u32, intensity: f32) -> Self {
        let lin = srgb_to_linear(hex_rgb(hex_srgb));
        let scale = if intensity.is_finite() {
            intensity.max(0.0)
        } else {
            0.0
        };
        self.emissive = [lin[0] * scale, lin[1] * scale, lin[2] * scale];
        self
    }

    /// Sets the perceptual roughness (`0.0..=1.0`).
    #[inline]
    #[must_use]
    pub const fn with_roughness(mut self, roughness: f32) -> Self {
        self.roughness = roughness;
        self
    }

    /// Sets the metallic reflectance factor (`0.0..=1.0`).
    #[inline]
    #[must_use]
    pub const fn with_metallic(mut self, metallic: f32) -> Self {
        self.metallic = metallic;
        self
    }

    /// Evaluates the exact signed distance from `world_point` to this proxy's surface.
    #[inline]
    #[must_use]
    pub fn signed_distance(&self, world_point: Vec3) -> f32 {
        let rot = if self.rotation.is_finite() && self.rotation.length_squared() > 1e-8 {
            self.rotation.normalize()
        } else {
            Quat::IDENTITY
        };
        let local = rot.conjugate() * (world_point - self.position);
        self.shape.signed_distance(local)
    }

    /// Evaluates the outward unit world-space surface normal at or near `world_point` using an
    /// isotropic 4-tap tetrahedral central difference.
    #[must_use]
    pub fn normal(&self, world_point: Vec3) -> Vec3 {
        let h = 1e-3_f32;
        let k0 = Vec3::new(1.0, -1.0, -1.0);
        let k1 = Vec3::new(-1.0, -1.0, 1.0);
        let k2 = Vec3::new(-1.0, 1.0, -1.0);
        let k3 = Vec3::new(1.0, 1.0, 1.0);
        let grad = k0 * self.signed_distance(world_point + k0 * h)
            + k1 * self.signed_distance(world_point + k1 * h)
            + k2 * self.signed_distance(world_point + k2 * h)
            + k3 * self.signed_distance(world_point + k3 * h);
        grad.normalize_or(Vec3::Y)
    }

    /// Computes the world-space [`Aabb`] enclosing this oriented primitive.
    #[must_use]
    pub fn world_aabb(&self) -> Aabb {
        let he = self.shape.local_half_extents();
        let rot = if self.rotation.is_finite() && self.rotation.length_squared() > 1e-8 {
            self.rotation.normalize()
        } else {
            Quat::IDENTITY
        };
        let ax = (rot * Vec3::X).abs();
        let ay = (rot * Vec3::Y).abs();
        let az = (rot * Vec3::Z).abs();
        let world_he = ax * he.x + ay * he.y + az * he.z;
        Aabb::new(self.position - world_he, self.position + world_he)
    }
}

/// One 3D mip level of a [`SurfaceCacheVolume`]'s surface albedo and HDR radiance grids.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SurfaceCacheMip {
    /// Mip dimensions `[nx, ny, nz]`.
    pub dims: [u32; 3],
    /// Packed `[r, g, b, roughness]` `Rgba8Unorm` texels (`nx * ny * nz`).
    pub albedo_rgba8: Vec<[u8; 4]>,
    /// Packed `[r_f16, g_f16, b_f16, metallic_f16]` `Rgba16Float` texels (`nx * ny * nz`).
    pub radiance_rgba16f: Vec<[u16; 4]>,
}

/// Baked 3D World-Space Signed Distance Field (`R16Float`) and prefiltered Surface Radiance Cache
/// (`Rgba8Unorm` albedo/roughness + `Rgba16Float` HDR emissive/multi-bounce radiance).
#[derive(Clone, Debug)]
pub struct SurfaceCacheVolume {
    bounds: Aabb,
    dims: [u32; 3],
    voxel_size: Vec3,
    content_id: u64,
    sdf_f16: Vec<u16>,
    mips: Vec<SurfaceCacheMip>,
}

impl SurfaceCacheVolume {
    /// Deterministically bakes `proxies` over `bounds` at [`DEFAULT_SURFACE_CACHE_DIMS`]
    /// (`64 × 32 × 64`).
    #[must_use]
    pub fn bake(bounds: Aabb, proxies: &[SurfaceProxy]) -> Self {
        let cfg = SurfaceCacheConfig::new().with_aabb(bounds);
        Self::bake_with_config(&cfg, proxies)
    }

    /// Deterministically bakes `proxies` using the resolution, bounds policy, and multi-bounce
    /// settings of `config`.
    #[must_use]
    pub fn bake_with_config(config: &SurfaceCacheConfig, proxies: &[SurfaceProxy]) -> Self {
        let clean = config.sanitized();
        let bounds = clean.resolved_bounds(proxies);
        let (sdf_f16, mips, voxel_size) =
            bake::bake_volume_arrays(bounds, clean.grid_dims, clean.bounce_intensity, proxies);
        Self {
            bounds,
            dims: clean.grid_dims,
            voxel_size,
            content_id: next_surface_cache_id(),
            sdf_f16,
            mips,
        }
    }

    /// World-space [`Aabb`] covered by the 3D volume.
    #[inline]
    #[must_use]
    pub const fn bounds(&self) -> Aabb {
        self.bounds
    }

    /// Base (mip `0`) 3D voxel dimensions `[nx, ny, nz]`.
    #[inline]
    #[must_use]
    pub const fn dims(&self) -> [u32; 3] {
        self.dims
    }

    /// World-space size `(dx, dy, dz)` of one base-level voxel in metres.
    #[inline]
    #[must_use]
    pub const fn voxel_size(&self) -> Vec3 {
        self.voxel_size
    }

    /// Monotonic identifier unique to this baked volume instance.
    #[inline]
    #[must_use]
    pub const fn content_id(&self) -> u64 {
        self.content_id
    }

    /// Number of prefiltered 3D mip levels (`1..=MAX_SURFACE_CACHE_MIPS`).
    #[inline]
    #[must_use]
    pub fn mip_count(&self) -> u32 {
        self.mips.len() as u32
    }

    /// Dimensions `[nx, ny, nz]` of `mip_level`, or `None` if out of range.
    #[inline]
    #[must_use]
    pub fn mip_dims(&self, mip_level: u32) -> Option<[u32; 3]> {
        self.mips.get(mip_level as usize).map(|m| m.dims)
    }

    /// Base-level IEEE-754 binary16 signed-distance voxels (`nx * ny * nz` `u16` values).
    #[inline]
    #[must_use]
    pub fn sdf_f16(&self) -> &[u16] {
        &self.sdf_f16
    }

    /// Little-endian raw bytes of the 3D `R16Float` signed-distance field (`2` bytes/voxel).
    #[inline]
    #[must_use]
    pub fn sdf_bytes(&self) -> &[u8] {
        bytemuck::cast_slice(&self.sdf_f16)
    }

    /// Base-level `[r, g, b, roughness]` `Rgba8Unorm` surface voxels.
    #[inline]
    #[must_use]
    pub fn albedo_rgba8(&self) -> &[[u8; 4]] {
        self.mips.first().map_or(&[], |m| m.albedo_rgba8.as_slice())
    }

    /// Raw bytes of mip `0` of the `Rgba8Unorm` surface albedo + roughness 3D texture.
    #[inline]
    #[must_use]
    pub fn albedo_bytes(&self) -> &[u8] {
        self.albedo_mip_bytes(0).unwrap_or(&[])
    }

    /// Raw bytes of `mip_level` of the `Rgba8Unorm` surface albedo + roughness 3D texture.
    #[inline]
    #[must_use]
    pub fn albedo_mip_bytes(&self, mip_level: u32) -> Option<&[u8]> {
        self.mips
            .get(mip_level as usize)
            .map(|m| bytemuck::cast_slice(&m.albedo_rgba8))
    }

    /// Base-level `[r_f16, g_f16, b_f16, metallic_f16]` `Rgba16Float` HDR emissive + multi-bounce
    /// radiance voxels.
    #[inline]
    #[must_use]
    pub fn radiance_rgba16f(&self) -> &[[u16; 4]] {
        self.mips
            .first()
            .map_or(&[], |m| m.radiance_rgba16f.as_slice())
    }

    /// Raw bytes of mip `0` of the `Rgba16Float` HDR surface radiance + metallic 3D texture.
    #[inline]
    #[must_use]
    pub fn radiance_bytes(&self) -> &[u8] {
        self.radiance_mip_bytes(0).unwrap_or(&[])
    }

    /// Raw bytes of `mip_level` of the `Rgba16Float` HDR surface radiance + metallic 3D texture.
    #[inline]
    #[must_use]
    pub fn radiance_mip_bytes(&self, mip_level: u32) -> Option<&[u8]> {
        self.mips
            .get(mip_level as usize)
            .map(|m| bytemuck::cast_slice(&m.radiance_rgba16f))
    }

    /// Trilinearly samples the baked signed distance field at `world_pos` on the CPU.
    #[must_use]
    pub fn sample_distance(&self, world_pos: Vec3) -> f32 {
        bake::sample_trilinear_sdf(&self.sdf_f16, self.dims, self.bounds, world_pos)
    }

    /// Evaluates the central-difference SDF surface normal at `world_pos` on the CPU.
    #[must_use]
    pub fn sample_normal(&self, world_pos: Vec3) -> Vec3 {
        let h = (self.voxel_size.min_element() * 0.5).max(1e-3);
        Vec3::new(
            self.sample_distance(world_pos + Vec3::X * h)
                - self.sample_distance(world_pos - Vec3::X * h),
            self.sample_distance(world_pos + Vec3::Y * h)
                - self.sample_distance(world_pos - Vec3::Y * h),
            self.sample_distance(world_pos + Vec3::Z * h)
                - self.sample_distance(world_pos - Vec3::Z * h),
        )
        .normalize_or(Vec3::Y)
    }

    /// Trilinearly samples the linear RGB surface albedo at `world_pos` on the CPU.
    #[must_use]
    pub fn sample_albedo(&self, world_pos: Vec3) -> [f32; 3] {
        self.mips.first().map_or([0.0; 3], |m| {
            bake::sample_trilinear_albedo(&m.albedo_rgba8, self.dims, self.bounds, world_pos)
        })
    }

    /// Trilinearly samples the linear HDR emissive + multi-bounce radiance at `world_pos`.
    #[must_use]
    pub fn sample_radiance(&self, world_pos: Vec3) -> [f32; 3] {
        self.mips.first().map_or([0.0; 3], |m| {
            bake::sample_trilinear_radiance(&m.radiance_rgba16f, self.dims, self.bounds, world_pos)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::{BoxGeometry, CapsuleGeometry, CylinderGeometry, SphereGeometry};
    use crate::material::StandardMaterial;
    use crate::world::{Mesh, Scene};

    #[test]
    fn analytic_sdf_primitives_and_normals_are_exact() {
        let sphere = SurfaceProxy::sphere(1.5).with_xyz(2.0, 1.0, -3.0);
        assert!((sphere.signed_distance(Vec3::new(3.5, 1.0, -3.0))).abs() < 1e-5);
        assert!((sphere.signed_distance(Vec3::new(2.0, 1.0, -3.0)) + 1.5).abs() < 1e-5);
        assert!((sphere.normal(Vec3::new(4.0, 1.0, -3.0)) - Vec3::X).length() < 1e-3);

        let rot = Quat::from_rotation_y(std::f32::consts::FRAC_PI_2);
        let obb = SurfaceProxy::box_shape(Vec3::new(2.0, 1.0, 0.5))
            .with_xyz(0.0, 1.0, 0.0)
            .with_rotation(rot);
        assert!((obb.signed_distance(Vec3::new(0.0, 1.0, -2.0))).abs() < 1e-4);
        assert!((obb.signed_distance(Vec3::new(0.5, 1.0, 0.0))).abs() < 1e-4);

        let cap = SurfaceProxy::capsule(0.4, 1.0);
        assert!((cap.signed_distance(Vec3::new(0.0, 1.4, 0.0))).abs() < 1e-5);
        assert!((cap.signed_distance(Vec3::new(0.4, 0.5, 0.0))).abs() < 1e-5);

        let cyl = SurfaceProxy::cylinder(0.6, 1.2);
        assert!((cyl.signed_distance(Vec3::new(0.6, 0.0, 0.0))).abs() < 1e-5);
        assert!((cyl.signed_distance(Vec3::new(0.0, 1.2, 0.0))).abs() < 1e-5);
    }

    #[test]
    fn surface_cache_volume_bakes_accurately_with_multi_bounce_radiance() {
        let bounds = Aabb::new(Vec3::splat(-4.0), Vec3::splat(4.0));
        let emitter = SurfaceProxy::sphere(0.9)
            .with_xyz(-1.4, 0.0, 0.0)
            .with_albedo([0.1, 0.05, 0.02])
            .with_emissive([6.0, 2.0, 0.5]);
        let receiver = SurfaceProxy::box_shape(Vec3::new(0.6, 1.2, 1.2))
            .with_xyz(1.2, 0.0, 0.0)
            .with_albedo([0.85, 0.85, 0.85])
            .with_roughness(0.35);

        let vol = SurfaceCacheVolume::bake(bounds, &[emitter, receiver]);
        assert_eq!(vol.dims(), DEFAULT_SURFACE_CACHE_DIMS);
        assert_eq!(vol.mip_count(), 4);
        assert_eq!(vol.sdf_bytes().len(), 64 * 32 * 64 * 2);
        assert_eq!(vol.albedo_bytes().len(), 64 * 32 * 64 * 4);
        assert_eq!(vol.radiance_bytes().len(), 64 * 32 * 64 * 8);

        for i in 0..64 {
            let t = i as f32 / 63.0;
            let p = Vec3::new(-3.2 + 6.4 * t, -1.5 + 3.0 * t, 0.4 - 0.8 * t);
            let exact = emitter.signed_distance(p).min(receiver.signed_distance(p));
            let baked = vol.sample_distance(p);
            assert!(
                (baked - exact).abs() < 0.16,
                "SDF mismatch at {p}: baked={baked}, exact={exact}"
            );
        }

        let em_rad = vol.sample_radiance(Vec3::new(-0.5, 0.0, 0.0));
        assert!(em_rad[0] > 3.5 && em_rad[0] > em_rad[2]);
        let bounce_rad = vol.sample_radiance(Vec3::new(0.6, 0.0, 0.0));
        assert!(
            bounce_rad[0] > 0.05 && bounce_rad[0] > bounce_rad[2],
            "neutral receiver should pick up warm multi-bounce glow from emitter: {bounce_rad:?}"
        );
    }

    #[test]
    fn scene_extracts_proxies_and_sanitizes_hostile_configs() {
        let cfg = SurfaceCacheConfig::new()
            .with_grid_dims([512, 512, 512])
            .with_bounds_padding(f32::NAN)
            .with_bounce_intensity(9.0);
        let clean = cfg.sanitized();
        assert!(
            clean.grid_dims[0] * clean.grid_dims[1] * clean.grid_dims[2]
                <= MAX_SURFACE_CACHE_VOXELS
        );
        assert!((clean.bounce_intensity - 0.95).abs() < 1e-6);

        let mut scene = Scene::new().with_surface_cache(SurfaceCacheConfig::new());
        scene.add_mesh(
            Mesh::new(
                BoxGeometry::new(2.0, 1.0, 2.0),
                StandardMaterial::obsidian(),
            )
            .with_xyz(0.0, -0.5, 0.0),
        );
        scene.add_mesh(
            Mesh::new(
                SphereGeometry::new(0.6, 24),
                StandardMaterial::emissive_hex(0xff9a36, 3.5),
            )
            .with_xyz(0.0, 1.2, 4.0),
        );
        scene.add_mesh(
            Mesh::new(
                CapsuleGeometry::new(0.3, 1.0, 8, 16),
                StandardMaterial::gold(),
            )
            .with_xyz(-2.0, 1.0, 0.0),
        );
        scene.add_mesh(
            Mesh::new(
                CylinderGeometry::new(0.4, 0.4, 2.0, 16),
                StandardMaterial::dielectric_hex(0xd8cfc2, 0.4),
            )
            .with_xyz(2.0, 1.0, 0.0),
        );

        let proxies = scene.extract_surface_proxies();
        assert_eq!(proxies.len(), 4);
        let volume = scene.bake_surface_cache();
        assert!(volume.sample_distance(Vec3::new(0.0, 1.2, 4.0)) < 0.0);
        assert!(volume.sample_radiance(Vec3::new(0.0, 1.2, 4.0))[0] > 1.0);
    }

    #[test]
    fn cpu_bake_64x32x64_with_32_proxies_is_fast_and_deterministic() {
        let mut proxies = Vec::with_capacity(32);
        for i in 0..32 {
            let angle = (i as f32) * 0.196_349_55;
            let p = Vec3::new(angle.cos() * 7.5, 1.5 + (i % 4) as f32, angle.sin() * 7.5);
            let proxy = match i % 4 {
                0 => SurfaceProxy::box_shape(Vec3::new(0.5, 1.8, 0.5)),
                1 => SurfaceProxy::sphere(0.65).with_emissive([3.5, 1.1, 0.4]),
                2 => SurfaceProxy::capsule(0.35, 0.9),
                _ => SurfaceProxy::cylinder(0.45, 1.4),
            }
            .with_position(p)
            .with_albedo([0.65, 0.62, 0.58]);
            proxies.push(proxy);
        }
        let bounds = Aabb::new(Vec3::new(-12.0, -1.0, -12.0), Vec3::new(12.0, 8.0, 12.0));
        let vol_a = SurfaceCacheVolume::bake(bounds, &proxies);
        let t0 = std::time::Instant::now();
        let vol_b = SurfaceCacheVolume::bake(bounds, &proxies);
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(vol_a.sdf_f16(), vol_b.sdf_f16());
        assert_eq!(vol_a.albedo_rgba8(), vol_b.albedo_rgba8());
        assert_eq!(vol_a.radiance_rgba16f(), vol_b.radiance_rgba16f());
        eprintln!("SurfaceCacheVolume::bake(64x32x64, 32 proxies) warm = {elapsed_ms:.3} ms");
    }
}
