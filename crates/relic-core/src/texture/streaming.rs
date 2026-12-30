//! Demand-driven texture mip-streaming configuration ([`TextureStreamingConfig`]), per-frame
//! residency telemetry ([`TextureStreamingStats`]), and deterministic screen-space mip demand
//! calculations.

use glam::Vec3;

use super::{full_mip_level_count, mip_extent};
use crate::camera::{Camera, Projection};
use crate::raycast::Aabb;

/// Default VRAM residency budget for 2D scene textures when streaming is enabled (`256 MiB`).
pub const DEFAULT_STREAMING_VRAM_BUDGET_BYTES: u64 = 256 * 1024 * 1024;

/// Default per-frame high-resolution upload budget when streaming is enabled (`4 MiB`).
pub const DEFAULT_STREAMING_UPLOAD_BUDGET_BYTES: u64 = 4 * 1024 * 1024;

/// Default maximum width or height (in texels) of the initial low-resolution resident tail (`128`).
pub const DEFAULT_STREAMING_MIN_RESIDENT_DIM: u32 = 128;

/// Default number of unused frames before a cached 2D texture is evicted completely (`240`).
pub const DEFAULT_STREAMING_EVICT_AFTER_FRAMES: u64 = 240;

/// Demand-driven 2D texture mip-streaming and GPU VRAM residency budget configuration.
///
/// Defaults to **disabled** (`enabled: false`), preserving immediate full-resolution uploads for
/// existing callers. When enabled:
///
/// 1. **Zero-hitch first sight:** newly encountered textures larger than [`Self::min_resident_dim`]
///    upload only their low-resolution tail (`<= min_resident_dim` on both axes) on the first
///    frame they appear.
/// 2. **Demand-driven promotion:** each frame, visible objects record their screen-space texel
///    demand from camera distance and bounding radius, and pending textures promote toward their
///    desired mip level up to [`Self::max_upload_bytes_per_frame`].
/// 3. **Deterministic VRAM budgeting:** whenever total resident 2D scene texture memory exceeds
///    [`Self::vram_budget_bytes`], cold high-resolution textures are deterministically demoted back
///    to their low-resolution tail (or evicted completely once unused past
///    [`Self::evict_after_frames`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TextureStreamingConfig {
    /// Whether demand-driven mip streaming and VRAM residency budgeting are active (`false` by
    /// default).
    pub enabled: bool,
    /// Target maximum GPU residency in bytes across cached 2D scene textures.
    pub vram_budget_bytes: u64,
    /// Maximum texel bytes uploaded to promote textures to higher-resolution mips in one frame.
    pub max_upload_bytes_per_frame: u64,
    /// Maximum width or height (in texels, clamped to `>= 1`) of the always-resident low-resolution
    /// tail uploaded on first sight and retained on demotion.
    pub min_resident_dim: u32,
    /// Number of frames an unused texture stays cached before full eviction from GPU memory.
    pub evict_after_frames: u64,
}

impl Default for TextureStreamingConfig {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl TextureStreamingConfig {
    /// Creates the default configuration with streaming disabled (`enabled: false`).
    #[inline]
    pub const fn new() -> Self {
        Self {
            enabled: false,
            vram_budget_bytes: DEFAULT_STREAMING_VRAM_BUDGET_BYTES,
            max_upload_bytes_per_frame: DEFAULT_STREAMING_UPLOAD_BUDGET_BYTES,
            min_resident_dim: DEFAULT_STREAMING_MIN_RESIDENT_DIM,
            evict_after_frames: DEFAULT_STREAMING_EVICT_AFTER_FRAMES,
        }
    }

    /// Creates a streaming configuration with `enabled: true` and default budgets (`256 MiB` VRAM,
    /// `4 MiB`/frame upload cap, `128 × 128` resident tail, `240`-frame idle eviction).
    #[inline]
    pub const fn enabled() -> Self {
        Self::new().with_enabled(true)
    }

    /// Enables or disables demand-driven mip streaming and VRAM residency budgeting.
    #[inline]
    #[must_use]
    pub const fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    /// Sets the target maximum GPU residency budget in bytes for cached 2D scene textures.
    #[inline]
    #[must_use]
    pub const fn with_vram_budget_bytes(mut self, vram_budget_bytes: u64) -> Self {
        self.vram_budget_bytes = vram_budget_bytes;
        self
    }

    /// Sets the maximum bytes uploaded per frame when promoting textures to higher-resolution mips.
    #[inline]
    #[must_use]
    pub const fn with_max_upload_bytes_per_frame(
        mut self,
        max_upload_bytes_per_frame: u64,
    ) -> Self {
        self.max_upload_bytes_per_frame = max_upload_bytes_per_frame;
        self
    }

    /// Sets the maximum width or height (in texels, clamped to `>= 1`) of the low-resolution
    /// resident tail uploaded on first sight and retained upon demotion.
    #[inline]
    #[must_use]
    pub const fn with_min_resident_dim(mut self, min_resident_dim: u32) -> Self {
        self.min_resident_dim = if min_resident_dim == 0 {
            1
        } else {
            min_resident_dim
        };
        self
    }

    /// Sets the number of unused frames before a cached texture is evicted completely.
    #[inline]
    #[must_use]
    pub const fn with_evict_after_frames(mut self, evict_after_frames: u64) -> Self {
        self.evict_after_frames = evict_after_frames;
        self
    }

    /// Returns a normalized copy with [`Self::min_resident_dim`] clamped to `>= 1`.
    #[inline]
    #[must_use]
    pub const fn normalized(mut self) -> Self {
        if self.min_resident_dim == 0 {
            self.min_resident_dim = 1;
        }
        self
    }
}

/// Per-frame GPU texture residency and mip-streaming telemetry exposed by `Renderer` and
/// `EmbeddedViewport`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct TextureStreamingStats {
    /// Logical GPU memory currently occupied by cached 2D scene textures, in bytes.
    pub resident_bytes: u64,
    /// Active VRAM residency budget in bytes (`0` when [`TextureStreamingConfig::enabled`] is
    /// `false`).
    pub budget_bytes: u64,
    /// Visible textures currently resident at a coarser mip than desired and awaiting promotion.
    pub pending_promotions: u32,
    /// Textures promoted to a higher-resolution mip tier during the most recent frame.
    pub promoted_this_frame: u32,
    /// Textures demoted back to their low-resolution tail to respect [`Self::budget_bytes`] during
    /// the most recent frame.
    pub demoted_this_frame: u32,
    /// Cached streamable textures currently resident only at their low-resolution tail
    /// (`<= min_resident_dim`).
    pub tail_only_textures: u32,
    /// High-resolution promotion bytes uploaded during the most recent frame.
    pub uploaded_bytes_this_frame: u64,
}

/// Projects a world-space bounding sphere (`world_center`, `world_radius`) onto `camera` at a
/// viewport of `viewport_height_px` pixels and returns the target texture resolution in pixels.
///
/// Uses the surface distance `(eye.distance(world_center) - world_radius).max(0.0)` with a `1.5×`
/// grazing/anisotropy margin so large architectural surfaces stay sharp when the camera stands near
/// an edge while distant objects request coarse mips. Returns `0.0` for non-positive radii and
/// `f32::INFINITY` when the camera lies inside or on the bounding sphere.
pub fn projected_texture_footprint_px(
    camera: &Camera,
    world_center: Vec3,
    world_radius: f32,
    viewport_height_px: f32,
) -> f32 {
    if !world_radius.is_finite() || world_radius <= 0.0 {
        return 0.0;
    }
    let nearest_dist = (camera.eye.distance(world_center) - world_radius).max(0.0);
    footprint_at_surface_distance(camera, world_radius, nearest_dist, viewport_height_px)
}

/// Upper bound on the projected texture resolution (in pixels) of an individual instance of radius
/// `instance_radius` inside a cluster bounding box `cluster_aabb`.
pub fn projected_aabb_instance_footprint_px(
    camera: &Camera,
    cluster_aabb: Aabb,
    instance_radius: f32,
    viewport_height_px: f32,
) -> f32 {
    if !instance_radius.is_finite() || instance_radius <= 0.0 {
        return 0.0;
    }
    let closest = camera.eye.clamp(cluster_aabb.min, cluster_aabb.max);
    let nearest_dist = camera.eye.distance(closest);
    footprint_at_surface_distance(camera, instance_radius, nearest_dist, viewport_height_px)
}

#[inline]
fn footprint_at_surface_distance(
    camera: &Camera,
    radius: f32,
    nearest_dist: f32,
    viewport_height_px: f32,
) -> f32 {
    const QUALITY_MARGIN: f32 = 1.5;
    let vh = if viewport_height_px.is_finite() {
        viewport_height_px.max(1.0)
    } else {
        720.0
    };
    match camera.projection {
        Projection::Perspective { fov_y_rad, .. } => {
            if nearest_dist <= 1e-4 {
                return f32::INFINITY;
            }
            let half_tan = (fov_y_rad * 0.5).tan().abs();
            let denom = nearest_dist * half_tan;
            if !denom.is_finite() || denom <= 1e-6 {
                f32::INFINITY
            } else {
                QUALITY_MARGIN * (radius / denom) * vh
            }
        }
        Projection::AsymmetricPerspective { fov, .. } => {
            if nearest_dist <= 1e-4 {
                return f32::INFINITY;
            }
            let (_, _, tan_u, tan_d) = fov.tan_bounds();
            let half_tan = ((tan_u - tan_d) * 0.5).abs();
            let denom = nearest_dist * half_tan;
            if !denom.is_finite() || denom <= 1e-6 {
                f32::INFINITY
            } else {
                QUALITY_MARGIN * (radius / denom) * vh
            }
        }
        Projection::Orthographic { half_height, .. } => {
            if !half_height.is_finite() || half_height <= 1e-6 {
                f32::INFINITY
            } else {
                QUALITY_MARGIN * (radius / half_height) * vh
            }
        }
    }
}

/// Selects the coarsest mip level (`0..full_mip_level_count(width, height)`) of a `width × height`
/// texture whose longest side is still at least `desired_dim_px` (`0` = full base resolution).
pub fn desired_mip_level(width: u32, height: u32, desired_dim_px: f32) -> u32 {
    let total = full_mip_level_count(width, height);
    if desired_dim_px.is_nan() || desired_dim_px <= 1.0 {
        return total.saturating_sub(1);
    }
    if !desired_dim_px.is_finite() {
        return 0;
    }
    let mut level = 0_u32;
    while level + 1 < total {
        let (nw, nh) = mip_extent(width, height, level + 1);
        if (nw.max(nh) as f32) >= desired_dim_px {
            level += 1;
        } else {
            break;
        }
    }
    level
}

#[cfg(test)]
mod tests {
    use glam::Vec3;

    use super::*;
    use crate::camera::{OrthographicCamera, PerspectiveCamera};

    #[test]
    fn streaming_config_defaults_to_disabled_and_builders_clamp_min_dim() {
        let cfg = TextureStreamingConfig::default();
        assert!(!cfg.enabled);
        assert_eq!(cfg.vram_budget_bytes, DEFAULT_STREAMING_VRAM_BUDGET_BYTES);
        assert_eq!(
            cfg.max_upload_bytes_per_frame,
            DEFAULT_STREAMING_UPLOAD_BUDGET_BYTES
        );
        assert_eq!(cfg.min_resident_dim, DEFAULT_STREAMING_MIN_RESIDENT_DIM);
        assert_eq!(cfg.evict_after_frames, DEFAULT_STREAMING_EVICT_AFTER_FRAMES);

        let custom = TextureStreamingConfig::enabled()
            .with_vram_budget_bytes(32 * 1024 * 1024)
            .with_max_upload_bytes_per_frame(512 * 1024)
            .with_min_resident_dim(0)
            .with_evict_after_frames(60);
        assert!(custom.enabled);
        assert_eq!(custom.vram_budget_bytes, 32 * 1024 * 1024);
        assert_eq!(custom.max_upload_bytes_per_frame, 512 * 1024);
        assert_eq!(custom.min_resident_dim, 1);
        assert_eq!(custom.evict_after_frames, 60);

        let mut mutated = custom;
        mutated.min_resident_dim = 0;
        assert_eq!(mutated.normalized().min_resident_dim, 1);
    }

    #[test]
    fn desired_mip_level_and_projected_footprint_vary_monotonically_with_distance() {
        assert_eq!(desired_mip_level(1024, 1024, f32::INFINITY), 0);
        assert_eq!(desired_mip_level(1024, 1024, 1024.0), 0);
        assert_eq!(desired_mip_level(1024, 1024, 600.0), 0);
        assert_eq!(desired_mip_level(1024, 1024, 512.0), 1);
        assert_eq!(desired_mip_level(1024, 1024, 300.0), 1);
        assert_eq!(desired_mip_level(1024, 1024, 256.0), 2);
        assert_eq!(desired_mip_level(1024, 1024, 128.0), 3);
        assert_eq!(desired_mip_level(1024, 1024, 0.5), 10);
        assert_eq!(desired_mip_level(1024, 1024, f32::NAN), 10);

        let cam = PerspectiveCamera::new(60.0_f32.to_radians(), 16.0 / 9.0, 0.1, 500.0)
            .look_at(Vec3::ZERO, Vec3::NEG_Z)
            .into_camera();
        let inside = projected_texture_footprint_px(&cam, Vec3::new(0.0, 0.0, -0.5), 1.0, 720.0);
        assert!(inside.is_infinite());

        let near = projected_texture_footprint_px(&cam, Vec3::new(0.0, 0.0, -2.0), 0.8, 720.0);
        let mid = projected_texture_footprint_px(&cam, Vec3::new(0.0, 0.0, -10.0), 0.8, 720.0);
        let far = projected_texture_footprint_px(&cam, Vec3::new(0.0, 0.0, -60.0), 0.8, 720.0);
        assert!(near > mid && mid > far);
        assert_eq!(desired_mip_level(1024, 1024, near), 0);
        assert!(desired_mip_level(1024, 1024, mid) >= 1);
        assert!(desired_mip_level(1024, 1024, far) >= 3);

        let ortho = OrthographicCamera::new(10.0, 1.0, 0.1, 100.0)
            .look_at(Vec3::new(0.0, 0.0, 10.0), Vec3::ZERO)
            .into_camera();
        let ortho_fp = projected_texture_footprint_px(&ortho, Vec3::ZERO, 1.0, 800.0);
        assert!((ortho_fp - 120.0).abs() < 1e-3);
    }
}
