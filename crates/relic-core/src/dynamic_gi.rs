//! Opt-in dynamic world-space irradiance probe global illumination configuration
//! ([`DynamicGiConfig`]).
//!
//! GPU- and UI-free: describes a 3D world-space clipmap / grid of Dynamic Diffuse Global
//! Illumination (DDGI-lite) probes storing octahedral diffuse irradiance (`8 × 8` interior texels
//! with a `1 px` octahedral wrap border) and Chebyshev radial depth moments (`16 × 16` interior
//! texels with a `1 px` border) for leak-free indirect multi-bounce diffuse lighting across thin
//! walls. Attach to a [`crate::Scene`] via [`crate::Scene::with_dynamic_gi`] /
//! [`crate::Scene::set_dynamic_gi`] when the `dynamic-gi` Cargo feature is enabled (default OFF so
//! lean default/WASM builds pay zero code size when unused).

use glam::Vec3;

use crate::world::Scene;

/// Default 3D probe grid dimensions `[nx, ny, nz]` (`8 × 4 × 8 = 256` probes).
pub const DEFAULT_DYNAMIC_GI_GRID_DIMS: [u32; 3] = [8, 4, 8];

/// Minimum probe count along any grid axis.
pub const MIN_DYNAMIC_GI_AXIS: u32 = 2;

/// Maximum probe count along any single grid axis.
pub const MAX_DYNAMIC_GI_AXIS: u32 = 16;

/// Maximum total probes (`nx * ny * nz`) in a [`DynamicGiConfig`] volume.
pub const MAX_DYNAMIC_GI_PROBES: u32 = 1_024;

/// Minimum spherical Fibonacci rays traced per probe per update.
pub const MIN_DYNAMIC_GI_RAYS_PER_PROBE: u32 = 8;

/// Maximum spherical Fibonacci rays traced per probe per update.
pub const MAX_DYNAMIC_GI_RAYS_PER_PROBE: u32 = 128;

/// Interior octahedral texel resolution per probe for diffuse irradiance (`8 × 8`, packed in
/// `10 × 10` tiles with a `1 px` octahedral wrap border).
pub const DYNAMIC_GI_IRRADIANCE_OCT_SIZE: u32 = 8;

/// Interior octahedral texel resolution per probe for Chebyshev `(mean, mean^2)` visibility
/// moments (`16 × 16`, packed in `18 × 18` tiles with a `1 px` octahedral wrap border).
pub const DYNAMIC_GI_MOMENTS_OCT_SIZE: u32 = 16;

/// Configuration for opt-in world-space Dynamic Diffuse Global Illumination (`DynamicGiPass`) on a
/// [`Scene`].
///
/// Requires the `dynamic-gi` Cargo feature (default OFF so lean default/WASM builds pay zero code
/// size when unused).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DynamicGiConfig {
    /// Master enable switch (when `false`, no dynamic-GI pass is allocated or executed).
    pub enabled: bool,
    /// Number of probes `[nx, ny, nz]` along the world X, Y, and Z axes (`>= 2` each, product
    /// `<= MAX_DYNAMIC_GI_PROBES`).
    pub grid_dims: [u32; 3],
    /// World-space distance `[dx, dy, dz]` in metres between adjacent probes along each axis.
    pub probe_spacing: [f32; 3],
    /// World-space center `(x, y, z)` of the probe grid in metres (or anchor offset when
    /// [`Self::follow_camera`] is `true`).
    pub origin: [f32; 3],
    /// When `true`, snaps the probe grid center to integer multiples of [`Self::probe_spacing`]
    /// around the active camera eye so probes remain world-locked without swimming while scrolling
    /// with the viewer.
    pub follow_camera: bool,
    /// Exponential temporal hysteresis weight in `0.0..=0.98` (`0.0` = instant 1-frame update,
    /// `0.88` = smooth temporal multi-bounce convergence).
    pub hysteresis: f32,
    /// Indirect diffuse irradiance multiplier (`0.0` disables indirect composite while still
    /// allowing [`Self::debug_probes`] visualization).
    pub irradiance_intensity: f32,
    /// World-space surface normal offset in metres applied before probe lookup to avoid
    /// self-shadowing against the receiver surface.
    pub normal_bias: f32,
    /// World-space camera view-ray offset in metres applied before probe lookup to avoid
    /// grazing-angle self-occlusion at corners.
    pub view_bias: f32,
    /// Number of spherical Fibonacci rays traced per probe per frame (`8..=128`).
    pub rays_per_probe: u32,
    /// Maximum world-space ray trace distance in metres (`>= 0.5`).
    pub max_ray_distance: f32,
    /// Multiplier for sky / environment miss radiance when a probe ray escapes scene geometry.
    pub sky_intensity: f32,
    /// Energy-conserving multi-bounce feedback multiplier (`0.0..=0.95`) sampling previous-frame
    /// probe irradiance at secondary ray hit points.
    pub bounce_intensity: f32,
    /// Renders hardware-instanced 3D spheres at each probe's world position shaded directly from
    /// its octahedral irradiance map.
    pub debug_probes: bool,
    /// World-space sphere radius in metres when [`Self::debug_probes`] is `true`.
    pub debug_probe_radius: f32,
    /// World-space indirect specular / glossy reflection intensity (`0.0..=4.0`, default `0.0`).
    /// Samples the live DDGI octahedral radiance field along the view reflection vector with
    /// Schlick Fresnel grazing weighting so smooth surfaces reflect off-screen dynamic lighting.
    pub specular_intensity: f32,
    /// Near-field screen-space contact GI bounce & crevice occlusion strength (`0.0..=4.0`,
    /// default `0.0`). Evaluates short-range horizon bounce in the composite pass to bridge
    /// sub-probe contact seams.
    pub contact_gi_intensity: f32,
    /// Maximum world-space search radius in metres for near-field contact GI (`0.15..=8.0`,
    /// default `1.6`).
    pub contact_gi_radius: f32,
}

impl Default for DynamicGiConfig {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl DynamicGiConfig {
    /// Creates an enabled [`DynamicGiConfig`] with balanced architectural room defaults
    /// (`[8, 4, 8]` probes, `1.5 m` spacing, `64` rays/probe, `0.88` temporal hysteresis).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            enabled: true,
            grid_dims: DEFAULT_DYNAMIC_GI_GRID_DIMS,
            probe_spacing: [1.5, 1.5, 1.5],
            origin: [0.0, 2.25, 0.0],
            follow_camera: false,
            hysteresis: 0.88,
            irradiance_intensity: 1.25,
            normal_bias: 0.20,
            view_bias: 0.20,
            rays_per_probe: 64,
            max_ray_distance: 24.0,
            sky_intensity: 1.0,
            bounce_intensity: 0.75,
            debug_probes: false,
            debug_probe_radius: 0.14,
            specular_intensity: 0.0,
            contact_gi_intensity: 0.0,
            contact_gi_radius: 1.6,
        }
    }

    /// Creates a disabled [`DynamicGiConfig`] (`enabled = false`).
    #[must_use]
    pub const fn disabled() -> Self {
        Self {
            enabled: false,
            ..Self::new()
        }
    }

    /// Enables or disables the dynamic world-space GI pass.
    #[inline]
    #[must_use]
    pub const fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    /// Sets the 3D probe grid dimensions `[nx, ny, nz]` (`2..=16` per axis, total
    /// `<= MAX_DYNAMIC_GI_PROBES` on upload).
    #[inline]
    #[must_use]
    pub const fn with_grid_dims(mut self, grid_dims: [u32; 3]) -> Self {
        self.grid_dims = grid_dims;
        self
    }

    /// Sets per-axis world-space probe spacing `[dx, dy, dz]` in metres.
    #[inline]
    #[must_use]
    pub const fn with_probe_spacing(mut self, probe_spacing: [f32; 3]) -> Self {
        self.probe_spacing = probe_spacing;
        self
    }

    /// Sets uniform world-space probe spacing `[spacing; 3]` in metres across all three axes.
    #[inline]
    #[must_use]
    pub const fn with_uniform_probe_spacing(mut self, spacing: f32) -> Self {
        self.probe_spacing = [spacing, spacing, spacing];
        self
    }

    /// Sets the world-space center `(x, y, z)` of the probe grid in metres.
    #[inline]
    #[must_use]
    pub const fn with_origin(mut self, origin: [f32; 3]) -> Self {
        self.origin = origin;
        self
    }

    /// Enables or disables world-locked grid-snapped camera following.
    #[inline]
    #[must_use]
    pub const fn with_follow_camera(mut self, follow_camera: bool) -> Self {
        self.follow_camera = follow_camera;
        self
    }

    /// Sets the temporal exponential hysteresis weight (`0.0..=0.98` on upload).
    #[inline]
    #[must_use]
    pub const fn with_hysteresis(mut self, hysteresis: f32) -> Self {
        self.hysteresis = hysteresis;
        self
    }

    /// Sets the indirect diffuse irradiance multiplier (`>= 0.0` on upload).
    #[inline]
    #[must_use]
    pub const fn with_irradiance_intensity(mut self, irradiance_intensity: f32) -> Self {
        self.irradiance_intensity = irradiance_intensity;
        self
    }

    /// Sets the world-space surface normal bias in metres (`0.0..=2.0` on upload).
    #[inline]
    #[must_use]
    pub const fn with_normal_bias(mut self, normal_bias: f32) -> Self {
        self.normal_bias = normal_bias;
        self
    }

    /// Sets the world-space camera view-ray bias in metres (`0.0..=2.0` on upload).
    #[inline]
    #[must_use]
    pub const fn with_view_bias(mut self, view_bias: f32) -> Self {
        self.view_bias = view_bias;
        self
    }

    /// Sets the number of spherical Fibonacci rays traced per probe per frame (`8..=128` on upload).
    #[inline]
    #[must_use]
    pub const fn with_rays_per_probe(mut self, rays_per_probe: u32) -> Self {
        self.rays_per_probe = rays_per_probe;
        self
    }

    /// Sets the maximum world-space ray trace distance in metres (`0.5..=250.0` on upload).
    #[inline]
    #[must_use]
    pub const fn with_max_ray_distance(mut self, max_ray_distance: f32) -> Self {
        self.max_ray_distance = max_ray_distance;
        self
    }

    /// Sets the sky / ambient miss radiance multiplier (`0.0..=8.0` on upload).
    #[inline]
    #[must_use]
    pub const fn with_sky_intensity(mut self, sky_intensity: f32) -> Self {
        self.sky_intensity = sky_intensity;
        self
    }

    /// Sets the secondary multi-bounce feedback multiplier (`0.0..=0.95` on upload).
    #[inline]
    #[must_use]
    pub const fn with_bounce_intensity(mut self, bounce_intensity: f32) -> Self {
        self.bounce_intensity = bounce_intensity;
        self
    }

    /// Enables or disables instanced 3D debug probe sphere visualization.
    #[inline]
    #[must_use]
    pub const fn with_debug_probes(mut self, debug_probes: bool) -> Self {
        self.debug_probes = debug_probes;
        self
    }

    /// Sets the radius in metres of debug probe spheres (`0.02..=1.5` on upload).
    #[inline]
    #[must_use]
    pub const fn with_debug_probe_radius(mut self, debug_probe_radius: f32) -> Self {
        self.debug_probe_radius = debug_probe_radius;
        self
    }

    /// Sets the world-space indirect specular / glossy reflection intensity (`0.0..=4.0`).
    #[inline]
    #[must_use]
    pub const fn with_specular_intensity(mut self, specular_intensity: f32) -> Self {
        self.specular_intensity = specular_intensity;
        self
    }

    /// Sets the near-field screen-space contact GI & occlusion intensity (`0.0..=4.0`).
    #[inline]
    #[must_use]
    pub const fn with_contact_gi_intensity(mut self, contact_gi_intensity: f32) -> Self {
        self.contact_gi_intensity = contact_gi_intensity;
        self
    }

    /// Sets the near-field screen-space contact GI world-space radius in metres (`0.15..=8.0`).
    #[inline]
    #[must_use]
    pub const fn with_contact_gi_radius(mut self, contact_gi_radius: f32) -> Self {
        self.contact_gi_radius = contact_gi_radius;
        self
    }

    /// Enables balanced "Lumen-lite" hybrid GI: world-space DDGI specular reflection lobe
    /// (`specular_intensity = 0.55`) paired with near-field screen-space contact GI & crevice
    /// grounding (`contact_gi_intensity = 0.85`, `contact_gi_radius = 1.6 m`).
    #[inline]
    #[must_use]
    pub const fn with_lumen_lite(mut self) -> Self {
        self.specular_intensity = 0.55;
        self.contact_gi_intensity = 0.85;
        self.contact_gi_radius = 1.6;
        self
    }

    /// Returns a finite, clamped copy safe for GPU buffer and texture allocation.
    #[must_use]
    pub fn sanitized(self) -> Self {
        let mut dims = [
            self.grid_dims[0].clamp(MIN_DYNAMIC_GI_AXIS, MAX_DYNAMIC_GI_AXIS),
            self.grid_dims[1].clamp(MIN_DYNAMIC_GI_AXIS, MAX_DYNAMIC_GI_AXIS),
            self.grid_dims[2].clamp(MIN_DYNAMIC_GI_AXIS, MAX_DYNAMIC_GI_AXIS),
        ];
        while dims[0] * dims[1] * dims[2] > MAX_DYNAMIC_GI_PROBES {
            if dims[0] >= dims[1] && dims[0] >= dims[2] && dims[0] > MIN_DYNAMIC_GI_AXIS {
                dims[0] -= 1;
            } else if dims[2] >= dims[1] && dims[2] > MIN_DYNAMIC_GI_AXIS {
                dims[2] -= 1;
            } else if dims[1] > MIN_DYNAMIC_GI_AXIS {
                dims[1] -= 1;
            } else {
                break;
            }
        }
        let clamp_fin = |v: f32, lo: f32, hi: f32, fallback: f32| {
            if v.is_finite() {
                v.clamp(lo, hi)
            } else {
                fallback
            }
        };
        let spacing = [
            clamp_fin(self.probe_spacing[0], 0.15, 64.0, 1.5),
            clamp_fin(self.probe_spacing[1], 0.15, 64.0, 1.5),
            clamp_fin(self.probe_spacing[2], 0.15, 64.0, 1.5),
        ];
        let origin = [
            clamp_fin(self.origin[0], -100_000.0, 100_000.0, 0.0),
            clamp_fin(self.origin[1], -100_000.0, 100_000.0, 2.25),
            clamp_fin(self.origin[2], -100_000.0, 100_000.0, 0.0),
        ];
        Self {
            enabled: self.enabled,
            grid_dims: dims,
            probe_spacing: spacing,
            origin,
            follow_camera: self.follow_camera,
            hysteresis: clamp_fin(self.hysteresis, 0.0, 0.98, 0.88),
            irradiance_intensity: clamp_fin(self.irradiance_intensity, 0.0, 16.0, 1.25),
            normal_bias: clamp_fin(self.normal_bias, 0.0, 2.0, 0.20),
            view_bias: clamp_fin(self.view_bias, 0.0, 2.0, 0.20),
            rays_per_probe: self
                .rays_per_probe
                .clamp(MIN_DYNAMIC_GI_RAYS_PER_PROBE, MAX_DYNAMIC_GI_RAYS_PER_PROBE),
            max_ray_distance: clamp_fin(self.max_ray_distance, 0.5, 250.0, 24.0),
            sky_intensity: clamp_fin(self.sky_intensity, 0.0, 8.0, 1.0),
            bounce_intensity: clamp_fin(self.bounce_intensity, 0.0, 0.95, 0.75),
            debug_probes: self.debug_probes,
            debug_probe_radius: clamp_fin(self.debug_probe_radius, 0.02, 1.5, 0.14),
            specular_intensity: clamp_fin(self.specular_intensity, 0.0, 4.0, 0.0),
            contact_gi_intensity: clamp_fin(self.contact_gi_intensity, 0.0, 4.0, 0.0),
            contact_gi_radius: clamp_fin(self.contact_gi_radius, 0.15, 8.0, 1.6),
        }
    }

    /// Total number of probes (`nx * ny * nz`) in the sanitized grid.
    #[inline]
    #[must_use]
    pub fn probe_count(&self) -> u32 {
        let s = self.sanitized();
        s.grid_dims[0] * s.grid_dims[1] * s.grid_dims[2]
    }

    /// Computes the world-space minimum corner `(x0, y0, z0)` of the probe cage for `camera_eye`,
    /// snapping to integer multiples of [`Self::probe_spacing`] when [`Self::follow_camera`] is
    /// `true` so probes remain stationary in world space across sub-cell camera motion.
    #[must_use]
    pub fn resolved_grid_min(&self, camera_eye: Vec3) -> Vec3 {
        let s = self.sanitized();
        let spacing = Vec3::from_array(s.probe_spacing);
        let base_origin = Vec3::from_array(s.origin);
        let center = if s.follow_camera && camera_eye.is_finite() {
            let cells = ((camera_eye - base_origin) / spacing).round();
            base_origin + cells * spacing
        } else {
            base_origin
        };
        let span = Vec3::new(
            (s.grid_dims[0] - 1) as f32,
            (s.grid_dims[1] - 1) as f32,
            (s.grid_dims[2] - 1) as f32,
        ) * spacing;
        center - 0.5 * span
    }

    /// Returns `true` when the dynamic-GI pass should execute this frame.
    #[inline]
    #[must_use]
    pub fn active(&self) -> bool {
        self.enabled
            && ((self.irradiance_intensity.is_finite() && self.irradiance_intensity > 1e-4)
                || self.debug_probes)
    }
}

impl Scene {
    /// Attaches opt-in dynamic world-space irradiance probe global illumination to this scene.
    #[must_use]
    pub fn with_dynamic_gi(mut self, config: DynamicGiConfig) -> Self {
        self.dynamic_gi = Some(config);
        self
    }

    /// Sets or clears opt-in dynamic world-space irradiance probe global illumination on this
    /// scene.
    pub fn set_dynamic_gi(&mut self, config: Option<DynamicGiConfig>) -> &mut Self {
        self.dynamic_gi = config;
        self
    }

    /// Returns the active [`DynamicGiConfig`], if attached.
    #[inline]
    pub fn dynamic_gi(&self) -> Option<&DynamicGiConfig> {
        self.dynamic_gi.as_ref()
    }

    /// Returns a mutable reference to the active [`DynamicGiConfig`], if attached.
    #[inline]
    pub fn dynamic_gi_mut(&mut self) -> Option<&mut DynamicGiConfig> {
        self.dynamic_gi.as_mut()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dynamic_gi_config_builders_sanitization_and_grid_snapping_work() {
        let cfg = DynamicGiConfig::new()
            .with_grid_dims([32, 16, 16])
            .with_uniform_probe_spacing(2.0)
            .with_origin([1.0, 2.0, 3.0])
            .with_follow_camera(true)
            .with_hysteresis(1.5)
            .with_irradiance_intensity(f32::NAN)
            .with_normal_bias(-1.0)
            .with_view_bias(9.0)
            .with_rays_per_probe(500)
            .with_max_ray_distance(0.1)
            .with_sky_intensity(-3.0)
            .with_bounce_intensity(2.0)
            .with_debug_probes(true)
            .with_debug_probe_radius(0.2);

        assert!(
            cfg.active(),
            "debug_probes keeps pass active even with NaN intensity"
        );
        let clean = cfg.sanitized();
        assert!(clean.probe_count() <= MAX_DYNAMIC_GI_PROBES);
        assert_eq!(clean.probe_spacing, [2.0, 2.0, 2.0]);
        assert!((clean.hysteresis - 0.98).abs() < 1e-6);
        assert!((clean.irradiance_intensity - 1.25).abs() < 1e-6);
        assert!((clean.normal_bias - 0.0).abs() < 1e-6);
        assert!((clean.view_bias - 2.0).abs() < 1e-6);
        assert_eq!(clean.rays_per_probe, MAX_DYNAMIC_GI_RAYS_PER_PROBE);
        assert!((clean.max_ray_distance - 0.5).abs() < 1e-6);
        assert!((clean.sky_intensity - 0.0).abs() < 1e-6);
        assert!((clean.bounce_intensity - 0.95).abs() < 1e-6);
        assert!(clean.debug_probes);

        // Sub-cell camera movement keeps world-locked probes stationary; crossing a cell snaps by
        // an exact multiple of probe_spacing (2.0 m).
        let min_a = clean.resolved_grid_min(Vec3::new(1.2, 2.3, 3.4));
        let min_b = clean.resolved_grid_min(Vec3::new(1.8, 2.7, 3.9));
        assert!((min_a - min_b).length() < 1e-5);
        let min_c = clean.resolved_grid_min(Vec3::new(3.2, 2.3, 3.4));
        assert!(((min_c.x - min_a.x) - 2.0).abs() < 1e-5);

        assert!(!DynamicGiConfig::disabled().active());
    }

    #[test]
    fn scene_attaches_and_mutates_dynamic_gi() {
        let mut scene =
            Scene::new().with_dynamic_gi(DynamicGiConfig::new().with_rays_per_probe(32));
        assert_eq!(scene.dynamic_gi().map(|c| c.rays_per_probe), Some(32));
        if let Some(gi) = scene.dynamic_gi_mut() {
            gi.irradiance_intensity = 2.0;
        }
        assert_eq!(
            scene.dynamic_gi().map(|c| c.irradiance_intensity),
            Some(2.0)
        );
        scene.set_dynamic_gi(None);
        assert!(scene.dynamic_gi().is_none());
    }
}
