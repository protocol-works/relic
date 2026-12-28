//! Opt-in 3D froxel volumetric fog configuration ([`VolumetricFogConfig`]) and local world-space
//! mist / colored-fog volumes ([`FogVolume`], [`FogVolumeShape`]).
//!
//! GPU- and UI-free: describes global exponential height fog, Henyey-Greenstein forward/backward
//! phase scattering, directional sun / local light / ambient scattering weights, temporal
//! reprojection blending, optional room AABB bounds, and up to [`MAX_FOG_VOLUMES`] local
//! world-space box or sphere mist volumes. Attach to a [`crate::Scene`] via
//! [`crate::Scene::set_volumetric_fog`] and [`crate::Scene::add_fog_volume`] when the
//! `volumetric-fog` Cargo feature is enabled (default OFF so lean default/WASM builds pay zero
//! code size when unused).

use glam::Vec3;

use crate::color::{hex_rgb, srgb_to_linear};
use crate::world::Scene;

/// Maximum number of local [`FogVolume`]s evaluated per froxel in a single frame.
pub const MAX_FOG_VOLUMES: usize = 32;

/// Global 3D froxel volumetric fog configuration stored on a [`Scene`].
///
/// Requires the `volumetric-fog` Cargo feature (default OFF so lean default/WASM builds pay zero
/// code size when unused).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VolumetricFogConfig {
    /// Master enable switch (when `false`, no froxel volumes or passes are allocated or executed).
    pub enabled: bool,
    /// Base global volumetric extinction/scattering density per world unit at
    /// [`Self::base_height`] (`>= 0.0`, default `0.025`; set to `0.0` to render only local
    /// [`FogVolume`]s).
    pub density: f32,
    /// **Linear** RGB single-scattering albedo tint of the global participating medium
    /// (default `[0.88, 0.91, 0.96]`).
    pub albedo: [f32; 3],
    /// Henyey-Greenstein phase asymmetry `g` in `-0.95..=0.95`: positive values bias forward
    /// scattering toward light sources, `0.0` scatters isotropically (default `0.55`).
    pub anisotropy: f32,
    /// Exponential vertical density falloff rate above [`Self::base_height`]
    /// (`density * exp(-height_falloff * max(y - base_height, 0.0))`, default `0.18`; `0.0` gives
    /// uniform vertical density).
    pub height_falloff: f32,
    /// World-space `Y` elevation (metres) below/at which global fog reaches full [`Self::density`]
    /// (default `0.0`).
    pub base_height: f32,
    /// Far distance of the frustum-aligned 3D froxel grid from the camera in world units
    /// (default `80.0`).
    pub max_distance: f32,
    /// Temporal reprojection blend factor in `0.0..=0.95` (`0.0` disables temporal accumulation;
    /// default `0.88`).
    pub temporal_blend: f32,
    /// Multiplier on scene ambient and sky/hemisphere irradiance scattered into the volume
    /// (default `0.35`).
    pub ambient_scatter: f32,
    /// Multiplier on local point-light and spotlight radiance scattered into the volume
    /// (default `1.0`).
    pub light_scatter: f32,
    /// Multiplier on directional sun radiance (occluded by the CSM shadow atlas) scattered into
    /// the volume (default `1.0`).
    pub sun_scatter: f32,
    /// Optional 3D animated mist wisp turbulence strength in `0.0..=1.0` (`0.0` = smooth
    /// analytical medium with zero noise ALU overhead; default `0.0`).
    pub turbulence: f32,
    /// World-space spatial frequency (radians per metre) of the 3D gyroid mist wisps when
    /// [`Self::turbulence`] is positive (default `0.55`).
    pub turbulence_scale: f32,
    /// Convection drift speed (metres per second, driven deterministically by `Scene::time`) of
    /// the 3D mist wisps when [`Self::turbulence`] is positive (default `0.35`).
    pub turbulence_speed: f32,
    /// Optional world-space axis-aligned bounding box `(min, max)` clipping froxel density and
    /// ray integration strictly inside an interior room or portal volume (default `None`).
    pub bounds: Option<([f32; 3], [f32; 3])>,
}

impl Default for VolumetricFogConfig {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl VolumetricFogConfig {
    /// Creates an enabled [`VolumetricFogConfig`] with balanced atmospheric scattering defaults.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            enabled: true,
            density: 0.025,
            albedo: [0.88, 0.91, 0.96],
            anisotropy: 0.55,
            height_falloff: 0.18,
            base_height: 0.0,
            max_distance: 80.0,
            temporal_blend: 0.88,
            ambient_scatter: 0.35,
            light_scatter: 1.0,
            sun_scatter: 1.0,
            turbulence: 0.0,
            turbulence_scale: 0.55,
            turbulence_speed: 0.35,
            bounds: None,
        }
    }

    /// Creates a disabled [`VolumetricFogConfig`] (`enabled = false`).
    #[inline]
    #[must_use]
    pub const fn disabled() -> Self {
        Self {
            enabled: false,
            ..Self::new()
        }
    }

    /// Enables or disables volumetric fog.
    #[inline]
    #[must_use]
    pub const fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    /// Sets the base global volumetric extinction/scattering density per world unit.
    #[inline]
    #[must_use]
    pub const fn with_density(mut self, density: f32) -> Self {
        self.density = density;
        self
    }

    /// Sets the **linear** RGB single-scattering albedo tint.
    #[inline]
    #[must_use]
    pub const fn with_albedo(mut self, albedo: [f32; 3]) -> Self {
        self.albedo = albedo;
        self
    }

    /// Sets the single-scattering albedo tint from an sRGB `0xRRGGBB` hex literal.
    #[inline]
    #[must_use]
    pub fn with_albedo_hex(mut self, hex_srgb: u32) -> Self {
        self.albedo = srgb_to_linear(hex_rgb(hex_srgb));
        self
    }

    /// Sets the Henyey-Greenstein phase asymmetry `g` (clamped to `-0.95..=0.95` on upload).
    #[inline]
    #[must_use]
    pub const fn with_anisotropy(mut self, anisotropy: f32) -> Self {
        self.anisotropy = anisotropy;
        self
    }

    /// Sets the exponential vertical density falloff rate above [`Self::base_height`].
    #[inline]
    #[must_use]
    pub const fn with_height_falloff(mut self, height_falloff: f32) -> Self {
        self.height_falloff = height_falloff;
        self
    }

    /// Sets the world-space `Y` base height of the global fog layer in metres.
    #[inline]
    #[must_use]
    pub const fn with_base_height(mut self, base_height: f32) -> Self {
        self.base_height = base_height;
        self
    }

    /// Sets the far plane of the 3D froxel volume in world units.
    #[inline]
    #[must_use]
    pub const fn with_max_distance(mut self, max_distance: f32) -> Self {
        self.max_distance = max_distance;
        self
    }

    /// Sets the temporal reprojection blend weight (`0.0..=0.95` on upload).
    #[inline]
    #[must_use]
    pub const fn with_temporal_blend(mut self, temporal_blend: f32) -> Self {
        self.temporal_blend = temporal_blend;
        self
    }

    /// Sets the ambient & sky scattering multiplier (`>= 0.0` on upload).
    #[inline]
    #[must_use]
    pub const fn with_ambient_scatter(mut self, ambient_scatter: f32) -> Self {
        self.ambient_scatter = ambient_scatter;
        self
    }

    /// Sets the local point/spot light scattering multiplier (`>= 0.0` on upload).
    #[inline]
    #[must_use]
    pub const fn with_light_scatter(mut self, light_scatter: f32) -> Self {
        self.light_scatter = light_scatter;
        self
    }

    /// Sets the directional sun scattering multiplier (`>= 0.0` on upload).
    #[inline]
    #[must_use]
    pub const fn with_sun_scatter(mut self, sun_scatter: f32) -> Self {
        self.sun_scatter = sun_scatter;
        self
    }

    /// Sets the 3D animated mist wisp turbulence strength (`0.0..=1.0` on upload; `0.0` disables
    /// turbulence with zero shader overhead).
    #[inline]
    #[must_use]
    pub const fn with_turbulence(mut self, turbulence: f32) -> Self {
        self.turbulence = turbulence;
        self
    }

    /// Sets the spatial frequency (radians per metre) of the 3D mist wisp turbulence.
    #[inline]
    #[must_use]
    pub const fn with_turbulence_scale(mut self, turbulence_scale: f32) -> Self {
        self.turbulence_scale = turbulence_scale;
        self
    }

    /// Sets the deterministic drift speed (metres per second) of the 3D mist wisp turbulence.
    #[inline]
    #[must_use]
    pub const fn with_turbulence_speed(mut self, turbulence_speed: f32) -> Self {
        self.turbulence_speed = turbulence_speed;
        self
    }

    /// Clips froxel density and ray integration strictly inside the world-space axis-aligned box
    /// `[min, max]`, preventing volumetric fog and light beams from leaking outside room walls.
    #[inline]
    #[must_use]
    pub const fn with_bounds(mut self, min: [f32; 3], max: [f32; 3]) -> Self {
        self.bounds = Some((min, max));
        self
    }

    /// Clears any world-space AABB clip set by [`Self::with_bounds`].
    #[inline]
    #[must_use]
    pub const fn without_bounds(mut self) -> Self {
        self.bounds = None;
        self
    }

    /// Returns a finite, range-clamped copy safe for direct GPU uniform upload.
    #[must_use]
    pub fn sanitized(self) -> Self {
        let bounds = self.bounds.and_then(|(lo, hi)| {
            if lo.iter().chain(hi.iter()).all(|v| v.is_finite()) {
                let bmin = [lo[0].min(hi[0]), lo[1].min(hi[1]), lo[2].min(hi[2])];
                let bmax = [lo[0].max(hi[0]), lo[1].max(hi[1]), lo[2].max(hi[2])];
                if bmax[0] > bmin[0] + 1e-3 && bmax[1] > bmin[1] + 1e-3 && bmax[2] > bmin[2] + 1e-3
                {
                    return Some((bmin, bmax));
                }
            }
            None
        });
        Self {
            enabled: self.enabled,
            density: clamp_finite(self.density, 0.0, 64.0, 0.0),
            albedo: [
                clamp_finite(self.albedo[0], 0.0, 4.0, 0.88),
                clamp_finite(self.albedo[1], 0.0, 4.0, 0.91),
                clamp_finite(self.albedo[2], 0.0, 4.0, 0.96),
            ],
            anisotropy: clamp_finite(self.anisotropy, -0.95, 0.95, 0.0),
            height_falloff: clamp_finite(self.height_falloff, 0.0, 64.0, 0.18),
            base_height: clamp_finite(self.base_height, -10_000.0, 10_000.0, 0.0),
            max_distance: clamp_finite(self.max_distance, 0.0, 10_000.0, 0.0),
            temporal_blend: clamp_finite(self.temporal_blend, 0.0, 0.95, 0.88),
            ambient_scatter: clamp_finite(self.ambient_scatter, 0.0, 32.0, 0.35),
            light_scatter: clamp_finite(self.light_scatter, 0.0, 32.0, 1.0),
            sun_scatter: clamp_finite(self.sun_scatter, 0.0, 32.0, 1.0),
            turbulence: clamp_finite(self.turbulence, 0.0, 1.0, 0.0),
            turbulence_scale: clamp_finite(self.turbulence_scale, 0.01, 32.0, 0.55),
            turbulence_speed: clamp_finite(self.turbulence_speed, -32.0, 32.0, 0.35),
            bounds,
        }
    }

    /// Returns `true` when global volumetric fog alone is enabled and contributes non-zero density.
    #[inline]
    #[must_use]
    pub fn active(&self) -> bool {
        self.active_with_volumes(false)
    }

    /// Returns `true` when volumetric fog is enabled, has a positive `max_distance`, and either
    /// global [`Self::density`] is positive or `has_active_volumes` is `true`.
    #[inline]
    #[must_use]
    pub fn active_with_volumes(&self, has_active_volumes: bool) -> bool {
        self.enabled
            && self.max_distance.is_finite()
            && self.max_distance > 0.0
            && ((self.density.is_finite() && self.density > 0.0) || has_active_volumes)
    }
}

/// Geometric shape of a local world-space [`FogVolume`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FogVolumeShape {
    /// World-space axis-aligned box with half-extents `(hx, hy, hz)` in metres around
    /// [`FogVolume::center`].
    Box {
        /// Positive half-extents `(hx, hy, hz)` in metres.
        extents: Vec3,
    },
    /// World-space sphere of `radius` metres around [`FogVolume::center`].
    Sphere {
        /// Positive sphere radius in metres.
        radius: f32,
    },
}

/// A local world-space mist, steam, or colored-fog volume injected into the 3D froxel grid.
///
/// Up to [`MAX_FOG_VOLUMES`] active volumes on a [`Scene`] are evaluated per froxel alongside
/// global [`VolumetricFogConfig`] height fog.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FogVolume {
    /// World-space center position of the volume in metres.
    pub center: Vec3,
    /// Geometric shape (axis-aligned box half-extents or sphere radius).
    pub shape: FogVolumeShape,
    /// Local extinction/scattering density per world unit added at the core of this volume
    /// (`>= 0.0`, default `0.18`).
    pub density: f32,
    /// **Linear** RGB single-scattering albedo tint of this volume (default `[0.92, 0.95, 1.0]`).
    pub albedo: [f32; 3],
    /// Normalized smooth boundary falloff width in `0.0..=1.0` (`0.0` = sharp boundary,
    /// `1.0` = smooth cubic falloff from center to boundary; default `0.40`).
    pub edge_falloff: f32,
    /// **Linear** RGB self-emissive radiance per unit density (`[0.0; 3]` by default).
    pub emission: [f32; 3],
}

impl Default for FogVolume {
    #[inline]
    fn default() -> Self {
        Self::sphere(Vec3::ZERO, 2.0)
    }
}

impl FogVolume {
    /// Creates an axis-aligned box [`FogVolume`] centered at `center` with half-extents `extents`.
    #[inline]
    #[must_use]
    pub const fn box_volume(center: Vec3, extents: Vec3) -> Self {
        Self {
            center,
            shape: FogVolumeShape::Box { extents },
            density: 0.18,
            albedo: [0.92, 0.95, 1.0],
            edge_falloff: 0.40,
            emission: [0.0, 0.0, 0.0],
        }
    }

    /// Alias for [`Self::box_volume`]: creates an axis-aligned box [`FogVolume`] centered at
    /// `center` with half-extents `extents`.
    #[inline]
    #[must_use]
    pub const fn new(center: Vec3, extents: Vec3) -> Self {
        Self::box_volume(center, extents)
    }

    /// Creates a spherical [`FogVolume`] centered at `center` with `radius` metres.
    #[inline]
    #[must_use]
    pub const fn sphere(center: Vec3, radius: f32) -> Self {
        Self {
            center,
            shape: FogVolumeShape::Sphere { radius },
            density: 0.18,
            albedo: [0.92, 0.95, 1.0],
            edge_falloff: 0.40,
            emission: [0.0, 0.0, 0.0],
        }
    }

    /// Sets the world-space center of the volume.
    #[inline]
    #[must_use]
    pub const fn with_center(mut self, center: Vec3) -> Self {
        self.center = center;
        self
    }

    /// Replaces the volume's [`FogVolumeShape`].
    #[inline]
    #[must_use]
    pub const fn with_shape(mut self, shape: FogVolumeShape) -> Self {
        self.shape = shape;
        self
    }

    /// Configures this volume as an axis-aligned box with half-extents `extents`.
    #[inline]
    #[must_use]
    pub const fn with_extents(mut self, extents: Vec3) -> Self {
        self.shape = FogVolumeShape::Box { extents };
        self
    }

    /// Configures this volume as a sphere of `radius` metres.
    #[inline]
    #[must_use]
    pub const fn with_radius(mut self, radius: f32) -> Self {
        self.shape = FogVolumeShape::Sphere { radius };
        self
    }

    /// Sets the local extinction/scattering density per world unit.
    #[inline]
    #[must_use]
    pub const fn with_density(mut self, density: f32) -> Self {
        self.density = density;
        self
    }

    /// Sets the **linear** RGB single-scattering albedo tint.
    #[inline]
    #[must_use]
    pub const fn with_albedo(mut self, albedo: [f32; 3]) -> Self {
        self.albedo = albedo;
        self
    }

    /// Sets the single-scattering albedo tint from an sRGB `0xRRGGBB` hex literal.
    #[inline]
    #[must_use]
    pub fn with_albedo_hex(mut self, hex_srgb: u32) -> Self {
        self.albedo = srgb_to_linear(hex_rgb(hex_srgb));
        self
    }

    /// Sets the normalized edge-feathering width in `0.0..=1.0`.
    #[inline]
    #[must_use]
    pub const fn with_edge_falloff(mut self, edge_falloff: f32) -> Self {
        self.edge_falloff = edge_falloff;
        self
    }

    /// Sets the **linear** RGB self-emissive radiance per unit density.
    #[inline]
    #[must_use]
    pub const fn with_emission(mut self, emission: [f32; 3]) -> Self {
        self.emission = emission;
        self
    }

    /// Sets the self-emissive radiance from an sRGB `0xRRGGBB` hex color and linear `intensity`.
    #[inline]
    #[must_use]
    pub fn with_emission_hex(mut self, hex_srgb: u32, intensity: f32) -> Self {
        let scale = if intensity.is_finite() {
            intensity.max(0.0)
        } else {
            0.0
        };
        self.emission = srgb_to_linear(hex_rgb(hex_srgb)).map(|c| c * scale);
        self
    }

    /// Box half-extents if this volume is a [`FogVolumeShape::Box`].
    #[inline]
    #[must_use]
    pub const fn extents(&self) -> Option<Vec3> {
        match self.shape {
            FogVolumeShape::Box { extents } => Some(extents),
            FogVolumeShape::Sphere { .. } => None,
        }
    }

    /// Sphere radius if this volume is a [`FogVolumeShape::Sphere`].
    #[inline]
    #[must_use]
    pub const fn radius(&self) -> Option<f32> {
        match self.shape {
            FogVolumeShape::Sphere { radius } => Some(radius),
            FogVolumeShape::Box { .. } => None,
        }
    }

    /// Returns a finite, clamped copy safe for direct GPU uniform upload.
    #[must_use]
    pub fn sanitized(self) -> Self {
        let center = if self.center.is_finite() {
            self.center
        } else {
            Vec3::ZERO
        };
        let shape = match self.shape {
            FogVolumeShape::Box { extents } => FogVolumeShape::Box {
                extents: Vec3::new(
                    clamp_finite(extents.x, 0.0, 10_000.0, 0.0),
                    clamp_finite(extents.y, 0.0, 10_000.0, 0.0),
                    clamp_finite(extents.z, 0.0, 10_000.0, 0.0),
                ),
            },
            FogVolumeShape::Sphere { radius } => FogVolumeShape::Sphere {
                radius: clamp_finite(radius, 0.0, 10_000.0, 0.0),
            },
        };
        Self {
            center,
            shape,
            density: clamp_finite(self.density, 0.0, 128.0, 0.0),
            albedo: [
                clamp_finite(self.albedo[0], 0.0, 4.0, 0.92),
                clamp_finite(self.albedo[1], 0.0, 4.0, 0.95),
                clamp_finite(self.albedo[2], 0.0, 4.0, 1.0),
            ],
            edge_falloff: clamp_finite(self.edge_falloff, 0.0, 1.0, 0.40),
            emission: [
                clamp_finite(self.emission[0], 0.0, 256.0, 0.0),
                clamp_finite(self.emission[1], 0.0, 256.0, 0.0),
                clamp_finite(self.emission[2], 0.0, 256.0, 0.0),
            ],
        }
    }

    /// Returns `true` when this volume has positive density and non-degenerate dimensions.
    #[inline]
    #[must_use]
    pub fn active(&self) -> bool {
        if !self.center.is_finite() || !self.density.is_finite() || self.density <= 0.0 {
            return false;
        }
        match self.shape {
            FogVolumeShape::Box { extents } => {
                extents.is_finite() && extents.x > 1e-4 && extents.y > 1e-4 && extents.z > 1e-4
            }
            FogVolumeShape::Sphere { radius } => radius.is_finite() && radius > 1e-4,
        }
    }

    /// Evaluates the normalized `[0.0, 1.0]` density weight of this volume at `world_pos`,
    /// matching the GPU compute injection kernel.
    #[must_use]
    pub fn evaluate_weight(&self, world_pos: Vec3) -> f32 {
        let clean = self.sanitized();
        if !clean.active() || !world_pos.is_finite() {
            return 0.0;
        }
        let d_norm = match clean.shape {
            FogVolumeShape::Box { extents } => {
                let q = (world_pos - clean.center).abs() / extents.max(Vec3::splat(1e-4));
                q.x.max(q.y.max(q.z))
            }
            FogVolumeShape::Sphere { radius } => {
                (world_pos - clean.center).length() / radius.max(1e-4)
            }
        };
        if d_norm >= 1.0 {
            return 0.0;
        }
        if clean.edge_falloff <= 1e-4 {
            return 1.0;
        }
        let inner = (1.0 - clean.edge_falloff).clamp(0.0, 0.9999);
        let t = ((d_norm - inner) / (1.0 - inner)).clamp(0.0, 1.0);
        1.0 - t * t * (3.0 - 2.0 * t)
    }
}

#[inline]
fn clamp_finite(v: f32, lo: f32, hi: f32, fallback: f32) -> f32 {
    if v.is_finite() {
        v.clamp(lo, hi)
    } else {
        fallback
    }
}

impl Scene {
    /// Attaches 3D froxel volumetric fog ([`VolumetricFogConfig`]) to this scene.
    #[must_use]
    pub fn with_volumetric_fog(mut self, config: VolumetricFogConfig) -> Self {
        self.volumetric_fog = Some(config);
        self
    }

    /// Sets or clears (`None`) the scene's [`VolumetricFogConfig`].
    pub fn set_volumetric_fog(&mut self, config: Option<VolumetricFogConfig>) {
        self.volumetric_fog = config;
    }

    /// Active [`VolumetricFogConfig`], if configured.
    #[inline]
    pub fn volumetric_fog(&self) -> Option<&VolumetricFogConfig> {
        self.volumetric_fog.as_ref()
    }

    /// Mutable access to the active [`VolumetricFogConfig`], if configured.
    #[inline]
    pub fn volumetric_fog_mut(&mut self) -> Option<&mut VolumetricFogConfig> {
        self.volumetric_fog.as_mut()
    }

    /// Appends a local [`FogVolume`] in builder style.
    #[must_use]
    pub fn with_fog_volume(mut self, volume: FogVolume) -> Self {
        self.fog_volumes.push(volume);
        self
    }

    /// Appends a local world-space [`FogVolume`] and returns its index in [`Self::fog_volumes`].
    pub fn add_fog_volume(&mut self, volume: FogVolume) -> usize {
        let idx = self.fog_volumes.len();
        self.fog_volumes.push(volume);
        idx
    }

    /// Registered local world-space [`FogVolume`]s.
    #[inline]
    pub fn fog_volumes(&self) -> &[FogVolume] {
        &self.fog_volumes
    }

    /// Mutable slice of registered local [`FogVolume`]s for zero-allocation per-frame animation.
    #[inline]
    pub fn fog_volumes_mut(&mut self) -> &mut [FogVolume] {
        &mut self.fog_volumes
    }

    /// Clears all registered local [`FogVolume`]s while preserving vector capacity.
    pub fn clear_fog_volumes(&mut self) {
        self.fog_volumes.clear();
    }

    /// Returns `true` when [`Self::volumetric_fog`] is enabled and either global density or at
    /// least one local [`FogVolume`] is active.
    #[inline]
    #[must_use]
    pub fn volumetric_fog_active(&self) -> bool {
        let Some(cfg) = self.volumetric_fog else {
            return false;
        };
        let has_volumes = self.fog_volumes.iter().any(FogVolume::active);
        cfg.active_with_volumes(has_volumes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn volumetric_fog_config_builders_and_sanitization() {
        let cfg = VolumetricFogConfig::default();
        assert!(cfg.enabled);
        assert!(cfg.active());
        assert!(!VolumetricFogConfig::disabled().active());
        assert!(!cfg.with_density(0.0).active());
        assert!(cfg.with_density(0.0).active_with_volumes(true));

        let custom = VolumetricFogConfig::new()
            .with_density(0.04)
            .with_albedo_hex(0xffe8c8)
            .with_anisotropy(0.72)
            .with_height_falloff(0.25)
            .with_base_height(1.2)
            .with_max_distance(96.0)
            .with_temporal_blend(0.90)
            .with_ambient_scatter(0.4)
            .with_light_scatter(1.5)
            .with_sun_scatter(1.2)
            .with_turbulence(0.35)
            .with_turbulence_scale(0.8)
            .with_turbulence_speed(0.45)
            .with_bounds([5.0, 4.0, 6.0], [-5.0, 0.0, -6.0]);
        let clean = custom.sanitized();
        assert!((clean.density - 0.04).abs() < 1e-6);
        assert!((clean.anisotropy - 0.72).abs() < 1e-6);
        assert!((clean.height_falloff - 0.25).abs() < 1e-6);
        assert!((clean.base_height - 1.2).abs() < 1e-6);
        assert!((clean.max_distance - 96.0).abs() < 1e-6);
        assert!((clean.temporal_blend - 0.90).abs() < 1e-6);
        assert!((clean.ambient_scatter - 0.4).abs() < 1e-6);
        assert!((clean.light_scatter - 1.5).abs() < 1e-6);
        assert!((clean.sun_scatter - 1.2).abs() < 1e-6);
        assert!((clean.turbulence - 0.35).abs() < 1e-6);
        assert!((clean.turbulence_scale - 0.8).abs() < 1e-6);
        assert!((clean.turbulence_speed - 0.45).abs() < 1e-6);
        assert_eq!(clean.bounds, Some(([-5.0, 0.0, -6.0], [5.0, 4.0, 6.0])));
        assert_eq!(clean.without_bounds().bounds, None);

        let hostile = VolumetricFogConfig::new()
            .with_density(f32::NAN)
            .with_anisotropy(5.0)
            .with_temporal_blend(-1.0)
            .sanitized();
        assert_eq!(hostile.density, 0.0);
        assert!((hostile.anisotropy - 0.95).abs() < 1e-6);
        assert_eq!(hostile.temporal_blend, 0.0);
    }

    #[test]
    fn fog_volume_shapes_falloff_and_scene_storage() {
        let sphere = FogVolume::sphere(Vec3::new(1.0, 2.0, -3.0), 4.0)
            .with_density(0.35)
            .with_albedo_hex(0x66e0ff)
            .with_edge_falloff(0.5)
            .with_emission_hex(0x22ccff, 2.0);
        assert!(sphere.active());
        assert_eq!(sphere.radius(), Some(4.0));
        assert_eq!(sphere.extents(), None);
        assert!((sphere.evaluate_weight(Vec3::new(1.0, 2.0, -3.0)) - 1.0).abs() < 1e-6);
        assert!(sphere.evaluate_weight(Vec3::new(4.0, 2.0, -3.0)) < 0.6);
        assert_eq!(sphere.evaluate_weight(Vec3::new(5.1, 2.0, -3.0)), 0.0);

        let box_vol = FogVolume::box_volume(Vec3::ZERO, Vec3::new(2.0, 1.0, 3.0))
            .with_density(0.25)
            .with_edge_falloff(0.0);
        assert!(box_vol.active());
        assert_eq!(box_vol.extents(), Some(Vec3::new(2.0, 1.0, 3.0)));
        assert_eq!(box_vol.evaluate_weight(Vec3::new(1.9, 0.9, 2.9)), 1.0);
        assert_eq!(box_vol.evaluate_weight(Vec3::new(2.1, 0.0, 0.0)), 0.0);

        let mut scene =
            Scene::new().with_volumetric_fog(VolumetricFogConfig::new().with_density(0.0));
        assert!(!scene.volumetric_fog_active());
        let idx = scene.add_fog_volume(sphere);
        assert_eq!(idx, 0);
        assert_eq!(scene.fog_volumes().len(), 1);
        assert!(scene.volumetric_fog_active());

        scene.fog_volumes_mut()[0].center.y = 3.5;
        assert!((scene.fog_volumes()[0].center.y - 3.5).abs() < 1e-6);
        scene.clear_fog_volumes();
        assert!(scene.fog_volumes().is_empty());
        assert!(!scene.volumetric_fog_active());
    }
}
