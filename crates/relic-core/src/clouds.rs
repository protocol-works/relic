//! Opt-in volumetric sky cloud configuration ([`VolumetricCloudConfig`]).
//!
//! Configured per [`crate::Scene`] via [`crate::Scene::with_volumetric_clouds`] (or
//! [`crate::Scene::set_volumetric_clouds`]) when the `volumetric-clouds` feature is enabled.
//! `relic-render` evaluates a temporal 1/16th-pixel (`4×4` Bayer checkerboard) half-resolution
//! cloud raymarcher with Beer–Lambert transmittance, powder dark-edge attenuation, and dual-lobe
//! Henyey–Greenstein silver-lining scattering, composited behind scene geometry (sky pixels only).

use glam::Vec2;

/// Minimum raymarch step count per ray through the volumetric cloud shell.
pub const MIN_VOLUMETRIC_CLOUD_STEPS: u32 = 16;

/// Maximum raymarch step count per ray through the volumetric cloud shell.
pub const MAX_VOLUMETRIC_CLOUD_STEPS: u32 = 96;

/// Opt-in procedural volumetric sky cloud settings attached to [`crate::Scene`].
///
/// Requires the `volumetric-clouds` Cargo feature (default OFF so lean default/WASM builds pay
/// zero code size). When disabled (`enabled == false` or `coverage <= 0.0` or `density <= 0.0`),
/// `relic-render` compiles zero pipelines, allocates zero VRAM, and incurs `0.000 ms` GPU cost.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VolumetricCloudConfig {
    /// Whether the volumetric cloud stage executes each frame (default `true`).
    pub enabled: bool,
    /// Sky cloud coverage fraction in `0.0..=1.0` (`0.0` = clear sky, `1.0` = overcast; default
    /// `0.52`).
    pub coverage: f32,
    /// Optical extinction / scattering density multiplier in `0.0..=4.0` (default `0.85`).
    pub density: f32,
    /// Lower altitude of the volumetric cloud shell above sea level in metres (`>= 100.0`,
    /// default `1500.0`).
    pub altitude_bottom: f32,
    /// Upper altitude of the volumetric cloud shell above sea level in metres
    /// (`> altitude_bottom`, default `4200.0`).
    pub altitude_top: f32,
    /// Horizontal wind drift speed in metres per second (`>= 0.0`, default `18.0`).
    pub wind_speed: f32,
    /// Horizontal wind travel direction in the XZ plane (normalized on upload; default
    /// `Vec2::new(0.85, 0.52)`).
    pub wind_direction: Vec2,
    /// Forward Henyey–Greenstein silver-lining scattering intensity in `0.0..=3.0` (default
    /// `0.85`).
    pub silver_lining: f32,
    /// Ambient / sky-hemisphere illumination multiplier on cloud bases and shadowed interiors in
    /// `0.0..=4.0` (default `1.0`).
    pub ambient_scale: f32,
    /// Raymarch step count through the cloud shell, clamped to
    /// [`MIN_VOLUMETRIC_CLOUD_STEPS`]`..=`[`MAX_VOLUMETRIC_CLOUD_STEPS`] (default `24`).
    pub steps: u32,
    /// Sun-space cloud shadow optical depth / contrast in `0.0..=1.0` (`0.0` disables the
    /// `512 × 512` `R16Float` cloud shadow map; default `0.85`).
    pub shadow_strength: f32,
    /// World/sun-space width in metres covered by the `512 × 512` `R16Float` cloud shadow map
    /// around the active camera (`16.0..=8000.0`, default `220.0`).
    pub shadow_extent: f32,
    /// Horizontal frequency multiplier on cloud-deck billows and crepuscular gaps projected into
    /// the sun-space cloud shadow map (`0.25..=64.0`, default `16.0`).
    pub shadow_scale: f32,
    /// Scalar direct-sunlight attenuation strength applied to foreground terrain and architecture
    /// under cloud shadows in `0.0..=1.0` (default `0.42`).
    pub surface_shadow: f32,
}

impl Default for VolumetricCloudConfig {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl VolumetricCloudConfig {
    /// Default golden-hour / cumulus cloud preset (`coverage = 0.52`, `density = 0.85`,
    /// `1500..4200 m`, `24` steps).
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            enabled: true,
            coverage: 0.52,
            density: 0.85,
            altitude_bottom: 1500.0,
            altitude_top: 4200.0,
            wind_speed: 18.0,
            wind_direction: Vec2::new(0.85, 0.52),
            silver_lining: 0.85,
            ambient_scale: 1.0,
            steps: 24,
            shadow_strength: 0.85,
            shadow_extent: 220.0,
            shadow_scale: 16.0,
            surface_shadow: 0.42,
        }
    }

    /// Returns a [`VolumetricCloudConfig`] with clouds disabled (`enabled = false`).
    #[inline]
    #[must_use]
    pub const fn disabled() -> Self {
        Self::new().with_enabled(false)
    }

    /// Enables or disables volumetric clouds.
    #[inline]
    #[must_use]
    pub const fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    /// Sets the sky cloud coverage fraction (`0.0..=1.0`).
    #[inline]
    #[must_use]
    pub const fn with_coverage(mut self, coverage: f32) -> Self {
        self.coverage = coverage;
        self
    }

    /// Sets the cloud extinction / scattering density multiplier (`0.0..=4.0`).
    #[inline]
    #[must_use]
    pub const fn with_density(mut self, density: f32) -> Self {
        self.density = density;
        self
    }

    /// Sets the lower cloud-shell altitude in metres (`>= 100.0`).
    #[inline]
    #[must_use]
    pub const fn with_altitude_bottom(mut self, altitude_bottom: f32) -> Self {
        self.altitude_bottom = altitude_bottom;
        self
    }

    /// Sets the upper cloud-shell altitude in metres (`> altitude_bottom`).
    #[inline]
    #[must_use]
    pub const fn with_altitude_top(mut self, altitude_top: f32) -> Self {
        self.altitude_top = altitude_top;
        self
    }

    /// Sets the horizontal wind drift speed in metres per second (`>= 0.0`).
    #[inline]
    #[must_use]
    pub const fn with_wind_speed(mut self, wind_speed: f32) -> Self {
        self.wind_speed = wind_speed;
        self
    }

    /// Sets the horizontal XZ wind travel direction.
    #[inline]
    #[must_use]
    pub const fn with_wind_direction(mut self, wind_direction: Vec2) -> Self {
        self.wind_direction = wind_direction;
        self
    }

    /// Sets the forward-scattering silver-lining intensity (`0.0..=3.0`).
    #[inline]
    #[must_use]
    pub const fn with_silver_lining(mut self, silver_lining: f32) -> Self {
        self.silver_lining = silver_lining;
        self
    }

    /// Sets the ambient sky-illumination multiplier on cloud interiors (`0.0..=4.0`).
    #[inline]
    #[must_use]
    pub const fn with_ambient_scale(mut self, ambient_scale: f32) -> Self {
        self.ambient_scale = ambient_scale;
        self
    }

    /// Sets the raymarch step count through the cloud shell (clamped to
    /// [`MIN_VOLUMETRIC_CLOUD_STEPS`]`..=`[`MAX_VOLUMETRIC_CLOUD_STEPS`] on upload).
    #[inline]
    #[must_use]
    pub const fn with_steps(mut self, steps: u32) -> Self {
        self.steps = steps;
        self
    }

    /// Sets the sun-space cloud shadow modulation depth in `0.0..=1.0` (`0.0` disables cloud
    /// shadow map rendering and sampling).
    #[inline]
    #[must_use]
    pub const fn with_shadow_strength(mut self, shadow_strength: f32) -> Self {
        self.shadow_strength = shadow_strength;
        self
    }

    /// Sets the world/sun-space square coverage extent in metres of the `512 × 512` `R16Float`
    /// cloud shadow map (`16.0..=8000.0`).
    #[inline]
    #[must_use]
    pub const fn with_shadow_extent(mut self, shadow_extent: f32) -> Self {
        self.shadow_extent = shadow_extent;
        self
    }

    /// Sets the horizontal spatial frequency multiplier of projected cloud-deck shadows
    /// (`0.25..=64.0`).
    #[inline]
    #[must_use]
    pub const fn with_shadow_scale(mut self, shadow_scale: f32) -> Self {
        self.shadow_scale = shadow_scale;
        self
    }

    /// Sets the scalar direct-light cloud shadow attenuation on foreground surfaces (`0.0..=1.0`).
    #[inline]
    #[must_use]
    pub const fn with_surface_shadow(mut self, surface_shadow: f32) -> Self {
        self.surface_shadow = surface_shadow;
        self
    }

    /// Returns a copy with every field clamped to finite, physically valid ranges.
    #[inline]
    #[must_use]
    pub fn sanitized(&self) -> Self {
        let finite_clamp = |v: f32, lo: f32, hi: f32, fallback: f32| {
            if v.is_finite() {
                v.clamp(lo, hi)
            } else {
                fallback
            }
        };
        let bottom = finite_clamp(self.altitude_bottom, 100.0, 20_000.0, 1500.0);
        let top = finite_clamp(self.altitude_top, bottom + 200.0, 40_000.0, bottom + 2700.0);
        let wind_dir = if self.wind_direction.is_finite() {
            self.wind_direction.normalize_or(Vec2::X)
        } else {
            Vec2::X
        };
        Self {
            enabled: self.enabled,
            coverage: finite_clamp(self.coverage, 0.0, 1.0, 0.52),
            density: finite_clamp(self.density, 0.0, 4.0, 0.85),
            altitude_bottom: bottom,
            altitude_top: top,
            wind_speed: finite_clamp(self.wind_speed, 0.0, 500.0, 18.0),
            wind_direction: wind_dir,
            silver_lining: finite_clamp(self.silver_lining, 0.0, 3.0, 0.85),
            ambient_scale: finite_clamp(self.ambient_scale, 0.0, 4.0, 1.0),
            steps: self
                .steps
                .clamp(MIN_VOLUMETRIC_CLOUD_STEPS, MAX_VOLUMETRIC_CLOUD_STEPS),
            shadow_strength: finite_clamp(self.shadow_strength, 0.0, 1.0, 0.85),
            shadow_extent: finite_clamp(self.shadow_extent, 16.0, 8_000.0, 220.0),
            shadow_scale: finite_clamp(self.shadow_scale, 0.25, 64.0, 16.0),
            surface_shadow: finite_clamp(self.surface_shadow, 0.0, 1.0, 0.42),
        }
    }

    /// Whether this configuration renders the `512 × 512` `R16Float` sun-space cloud shadow map.
    #[inline]
    #[must_use]
    pub fn shadow_active(&self) -> bool {
        let s = self.sanitized();
        self.active() && s.shadow_strength > 0.001
    }

    /// Whether this configuration will render visible clouds.
    #[inline]
    #[must_use]
    pub fn active(&self) -> bool {
        let s = self.sanitized();
        s.enabled && s.coverage > 0.001 && s.density > 0.001 && s.altitude_top > s.altitude_bottom
    }
}

impl crate::Scene {
    /// Configures an opt-in procedural volumetric sky cloud layer (`--features volumetric-clouds`).
    #[must_use]
    pub fn with_volumetric_clouds(mut self, clouds: VolumetricCloudConfig) -> Self {
        self.volumetric_clouds = Some(clouds);
        self
    }

    /// Sets or clears (`None`) the scene's procedural [`VolumetricCloudConfig`].
    pub fn set_volumetric_clouds(&mut self, clouds: Option<VolumetricCloudConfig>) {
        self.volumetric_clouds = clouds;
    }

    /// Active procedural [`VolumetricCloudConfig`], if configured.
    #[inline]
    pub fn volumetric_clouds(&self) -> Option<&VolumetricCloudConfig> {
        self.volumetric_clouds.as_ref()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cloud_config_defaults_builders_and_sanitization() {
        let def = VolumetricCloudConfig::default();
        assert!(def.active());
        assert!(!VolumetricCloudConfig::disabled().active());
        assert!(!def.with_coverage(0.0).active());
        assert!(!def.with_density(0.0).active());

        let hostile = VolumetricCloudConfig::new()
            .with_coverage(f32::NAN)
            .with_density(99.0)
            .with_altitude_bottom(5000.0)
            .with_altitude_top(1000.0)
            .with_wind_speed(-5.0)
            .with_wind_direction(Vec2::ZERO)
            .with_silver_lining(10.0)
            .with_ambient_scale(-2.0)
            .with_steps(4);
        let s = hostile.sanitized();
        assert!((s.coverage - 0.52).abs() < 1e-6);
        assert_eq!(s.density, 4.0);
        assert!(s.altitude_top >= s.altitude_bottom + 200.0);
        assert_eq!(s.wind_speed, 0.0);
        assert_eq!(s.wind_direction, Vec2::X);
        assert_eq!(s.silver_lining, 3.0);
        assert_eq!(s.ambient_scale, 0.0);
        assert_eq!(s.steps, MIN_VOLUMETRIC_CLOUD_STEPS);
        assert!(def.shadow_active());
        assert!(!def.with_shadow_strength(0.0).shadow_active());
        let sc = def
            .with_shadow_strength(1.5)
            .with_shadow_extent(2.0)
            .with_shadow_scale(200.0)
            .with_surface_shadow(-1.0)
            .sanitized();
        assert_eq!(sc.shadow_strength, 1.0);
        assert_eq!(sc.shadow_extent, 16.0);
        assert_eq!(sc.shadow_scale, 64.0);
        assert_eq!(sc.surface_shadow, 0.0);
    }
}
