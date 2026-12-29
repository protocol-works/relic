//! Real-time spectral dispersion caustic configuration ([`CausticConfig`]) and refractive photon
//! emitters ([`CausticEmitter`], [`CausticEmitterShape`]).
//!
//! GPU- and UI-free: describes a light-space photon-differential caustic domain where a dense grid
//! of directional sunlight photons (`256 × 256` = `65,536` photons by default) refracts across
//! three spectral wavelength bands (`R = 650 nm`, `G = 532 nm`, `B = 460 nm`) via Cauchy's
//! dispersion law (`IOR(λ) = A + B / λ²`), evaluates exact 2D Jacobian area-compression intensity
//! (`I = clamp(Area_in / Area_out, 0, max_gain)`), and splats soft energy-conserving Gaussian
//! kernels into an `Rgba16Float` light-space spectral caustic map.
//!
//! Attach to a [`crate::Scene`] via [`crate::Scene::with_caustics`] / [`crate::Scene::set_caustics`]
//! and register refractive glass spheres, biconvex lenses, triangular prisms, or water patches via
//! [`crate::Scene::add_caustic_emitter`] (visible [`crate::Water`] surfaces in the scene also emit
//! animated Gerstner wave caustics automatically when [`CausticConfig::include_scene_water`] is
//! enabled).

use glam::{Quat, Vec2, Vec3};

use crate::color::{hex_rgb, srgb_to_linear};
use crate::scene::Transform;
use crate::world::Scene;

/// Reference optical wavelengths in nanometres (`R = 650 nm`, `G = 532 nm`, `B = 460 nm`) traced
/// by the spectral caustic solver.
pub const CAUSTIC_WAVELENGTH_NM: [f32; 3] = [650.0, 532.0, 460.0];

/// Inverse squared wavelengths `1 / λ²` in `µm⁻²` corresponding to [`CAUSTIC_WAVELENGTH_NM`].
pub const CAUSTIC_INV_LAMBDA_UM2: [f32; 3] = [
    1.0 / (0.650 * 0.650),
    1.0 / (0.532 * 0.532),
    1.0 / (0.460 * 0.460),
];

/// Maximum number of active [`CausticEmitter`]s (including auto-extracted [`crate::Water`]
/// surfaces) evaluated per frame.
pub const MAX_CAUSTIC_EMITTERS: usize = 16;

/// Default photon grid dimension per axis (`256 × 256` = `65,536` photons).
pub const DEFAULT_CAUSTIC_PHOTON_GRID: u32 = 256;

/// Minimum photon grid dimension per axis (`64 × 64` = `4,096` photons).
pub const MIN_CAUSTIC_PHOTON_GRID: u32 = 64;

/// Maximum photon grid dimension per axis (`512 × 512` = `262,144` photons).
pub const MAX_CAUSTIC_PHOTON_GRID: u32 = 512;

/// Default square texel resolution of the `Rgba16Float` light-space spectral caustic map (`512`).
pub const DEFAULT_CAUSTIC_MAP_RESOLUTION: u32 = 512;

/// Minimum square texel resolution of the `Rgba16Float` light-space spectral caustic map (`256`).
pub const MIN_CAUSTIC_MAP_RESOLUTION: u32 = 256;

/// Maximum square texel resolution of the `Rgba16Float` light-space spectral caustic map (`1024`).
pub const MAX_CAUSTIC_MAP_RESOLUTION: u32 = 1024;

/// Evaluates Cauchy's dispersion equation `IOR(λ) = A + B_eff / λ²` at the three spectral bands
/// [`CAUSTIC_WAVELENGTH_NM`] (`[650 nm, 532 nm, 460 nm]`), anchored so `IOR(532 nm) == base_ior`
/// and `B_eff = cauchy_b_um2 * dispersion_scale`.
///
/// When `dispersion_scale` or `cauchy_b_um2` is `0.0`, all three bands return `base_ior`
/// identically; for positive `B_eff`, `IOR(650 nm) < IOR(532 nm) < IOR(460 nm)`.
#[inline]
#[must_use]
pub fn cauchy_ior_rgb(base_ior: f32, cauchy_b_um2: f32, dispersion_scale: f32) -> [f32; 3] {
    let n_g = clamp_finite(base_ior, 1.0, 4.0, 1.333);
    let b_eff =
        clamp_finite(cauchy_b_um2, 0.0, 0.5, 0.0) * clamp_finite(dispersion_scale, 0.0, 16.0, 1.0);
    let a = n_g - b_eff * CAUSTIC_INV_LAMBDA_UM2[1];
    [
        (a + b_eff * CAUSTIC_INV_LAMBDA_UM2[0]).clamp(1.0, 4.5),
        n_g,
        (a + b_eff * CAUSTIC_INV_LAMBDA_UM2[2]).clamp(1.0, 4.5),
    ]
}

/// Real-time spectral dispersion caustic solver configuration stored on a [`Scene`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CausticConfig {
    /// Master enable switch (when `false`, no photon buffers or caustic textures are allocated).
    pub enabled: bool,
    /// Linear HDR radiance multiplier on projected spectral caustics (`>= 0.0`, default `1.35`).
    pub intensity: f32,
    /// Cauchy chromatic dispersion scale (`0.0` = monochromatic, `1.0` = physical emitter `B`,
    /// `> 1.0` = amplified rainbow separation; default `1.0`).
    pub dispersion: f32,
    /// Base refractive index at `532 nm` for auto-extracted [`crate::Water`] surfaces
    /// (`1.0..=3.0`, default `1.333`).
    pub water_ior: f32,
    /// Cauchy dispersion coefficient `B` in `µm²` for auto-extracted [`crate::Water`] surfaces
    /// (`0.0..=0.25`, default `0.0085`).
    pub water_cauchy_b: f32,
    /// Square resolution of the `Rgba16Float` light-space spectral caustic map (`512` or `1024`,
    /// default [`DEFAULT_CAUSTIC_MAP_RESOLUTION`]).
    pub map_resolution: u32,
    /// Photon grid dimension per axis (`256` = `256 × 256` = `65,536` light-space photons,
    /// default [`DEFAULT_CAUSTIC_PHOTON_GRID`]).
    pub photon_grid: u32,
    /// World/light-space square width in metres covered by the photon grid around [`Self::focus`]
    /// (`> 0.0`, default `16.0`).
    pub extent: f32,
    /// World-space center of the light-space photon emission & caustic map domain
    /// (default [`Vec3::ZERO`]).
    pub focus: Vec3,
    /// Upper clamp on Jacobian area-compression gain `Area_in / Area_out` preventing infinite
    /// singular fold/cusp spikes (`1.0..=64.0`, default `14.0`).
    pub max_gain: f32,
    /// Base Gaussian photon kernel radius in caustic-map texels (`0.75..=6.0`, default `2.1`).
    pub splat_radius: f32,
    /// Wave height / normal-slope amplitude multiplier for animated Gerstner water caustics
    /// (`0.0..=4.0`, default `1.0`).
    pub water_wave_amplitude: f32,
    /// Whether visible [`Scene::waters`] surfaces automatically emit refracted Gerstner photons
    /// (default `true`).
    pub include_scene_water: bool,
    /// Beer-Lambert underwater path attenuation rate applied to submerged water caustics
    /// (`0.0..=4.0`, default `0.16`).
    pub absorption_depth_scale: f32,
    /// Energy-conserving refractive penumbra dimming strength (`0.0..=1.0`, default `0.58`) inside
    /// the sun-projected silhouette of solid glass spheres, lenses, and prisms.
    pub refractive_shadow: f32,
    /// Fallback horizontal receiver floor `Y` elevation in metres when a refracted photon does not
    /// intersect any scene mesh AABB (default `-1.5`).
    pub receiver_plane_y: f32,
}

impl Default for CausticConfig {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl CausticConfig {
    /// Creates an enabled [`CausticConfig`] with `256 × 256` spectral photons splatting into a
    /// `512 × 512` `Rgba16Float` light-space caustic map.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            enabled: true,
            intensity: 1.35,
            dispersion: 1.0,
            water_ior: 1.333,
            water_cauchy_b: 0.0085,
            map_resolution: DEFAULT_CAUSTIC_MAP_RESOLUTION,
            photon_grid: DEFAULT_CAUSTIC_PHOTON_GRID,
            extent: 16.0,
            focus: Vec3::ZERO,
            max_gain: 14.0,
            splat_radius: 2.1,
            water_wave_amplitude: 1.0,
            include_scene_water: true,
            absorption_depth_scale: 0.16,
            refractive_shadow: 0.58,
            receiver_plane_y: -1.5,
        }
    }

    /// Creates a disabled [`CausticConfig`] (`enabled = false`).
    #[inline]
    #[must_use]
    pub const fn disabled() -> Self {
        Self::new().with_enabled(false)
    }

    /// Enables or disables spectral caustics.
    #[inline]
    #[must_use]
    pub const fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    /// Sets the linear HDR radiance multiplier on projected caustics (`>= 0.0`).
    #[inline]
    #[must_use]
    pub const fn with_intensity(mut self, intensity: f32) -> Self {
        self.intensity = intensity;
        self
    }

    /// Sets the Cauchy chromatic dispersion multiplier (`0.0` = monochromatic, `1.0` = physical).
    #[inline]
    #[must_use]
    pub const fn with_dispersion(mut self, dispersion: f32) -> Self {
        self.dispersion = dispersion;
        self
    }

    /// Sets the base `532 nm` refractive index for scene water surfaces (`1.0..=3.0`).
    #[inline]
    #[must_use]
    pub const fn with_water_ior(mut self, water_ior: f32) -> Self {
        self.water_ior = water_ior;
        self
    }

    /// Sets the Cauchy `B` coefficient (`µm²`) for scene water surfaces (`0.0..=0.25`).
    #[inline]
    #[must_use]
    pub const fn with_water_cauchy_b(mut self, water_cauchy_b: f32) -> Self {
        self.water_cauchy_b = water_cauchy_b;
        self
    }

    /// Sets the square `Rgba16Float` caustic-map resolution (`256..=1024`, typically `512` or `1024`).
    #[inline]
    #[must_use]
    pub const fn with_map_resolution(mut self, map_resolution: u32) -> Self {
        self.map_resolution = map_resolution;
        self
    }

    /// Sets the photon emission grid size per axis (`64..=512`, default `256` for `65,536` photons).
    #[inline]
    #[must_use]
    pub const fn with_photon_grid(mut self, photon_grid: u32) -> Self {
        self.photon_grid = photon_grid;
        self
    }

    /// Sets the world/light-space square coverage extent in metres (`> 0.0`).
    #[inline]
    #[must_use]
    pub const fn with_extent(mut self, extent: f32) -> Self {
        self.extent = extent;
        self
    }

    /// Sets the world-space center of the light-space photon domain.
    #[inline]
    #[must_use]
    pub const fn with_focus(mut self, focus: Vec3) -> Self {
        self.focus = focus;
        self
    }

    /// Sets the upper clamp on Jacobian area-compression gain (`1.0..=64.0`).
    #[inline]
    #[must_use]
    pub const fn with_max_gain(mut self, max_gain: f32) -> Self {
        self.max_gain = max_gain;
        self
    }

    /// Sets the base soft Gaussian photon kernel radius in caustic-map texels (`0.75..=6.0`).
    #[inline]
    #[must_use]
    pub const fn with_splat_radius(mut self, splat_radius: f32) -> Self {
        self.splat_radius = splat_radius;
        self
    }

    /// Sets the wave amplitude multiplier for animated Gerstner water caustics (`0.0..=4.0`).
    #[inline]
    #[must_use]
    pub const fn with_water_wave_amplitude(mut self, amplitude: f32) -> Self {
        self.water_wave_amplitude = amplitude;
        self
    }

    /// Controls whether [`Scene::waters`] automatically participate in photon caustics.
    #[inline]
    #[must_use]
    pub const fn with_include_scene_water(mut self, include: bool) -> Self {
        self.include_scene_water = include;
        self
    }

    /// Sets the Beer-Lambert underwater attenuation rate for submerged water caustics.
    #[inline]
    #[must_use]
    pub const fn with_absorption_depth_scale(mut self, scale: f32) -> Self {
        self.absorption_depth_scale = scale;
        self
    }

    /// Sets the energy-conserving refractive penumbra dimming under glass lenses/prisms (`0.0..=1.0`).
    #[inline]
    #[must_use]
    pub const fn with_refractive_shadow(mut self, strength: f32) -> Self {
        self.refractive_shadow = strength;
        self
    }

    /// Sets the fallback horizontal receiver floor `Y` elevation in metres.
    #[inline]
    #[must_use]
    pub const fn with_receiver_plane_y(mut self, y: f32) -> Self {
        self.receiver_plane_y = y;
        self
    }

    /// Returns a copy with all fields clamped to finite, valid ranges and `photon_grid` rounded to
    /// a multiple of `16` (`64..=512`) for exact `(16, 16, 1)` compute workgroup tiling.
    #[must_use]
    pub fn sanitized(self) -> Self {
        let focus = if self.focus.is_finite() {
            self.focus
        } else {
            Vec3::ZERO
        };
        let raw_grid = self
            .photon_grid
            .clamp(MIN_CAUSTIC_PHOTON_GRID, MAX_CAUSTIC_PHOTON_GRID);
        let photon_grid =
            ((raw_grid + 8) / 16 * 16).clamp(MIN_CAUSTIC_PHOTON_GRID, MAX_CAUSTIC_PHOTON_GRID);
        let map_resolution = self
            .map_resolution
            .clamp(MIN_CAUSTIC_MAP_RESOLUTION, MAX_CAUSTIC_MAP_RESOLUTION);
        Self {
            enabled: self.enabled,
            intensity: clamp_finite(self.intensity, 0.0, 32.0, 1.35),
            dispersion: clamp_finite(self.dispersion, 0.0, 16.0, 1.0),
            water_ior: clamp_finite(self.water_ior, 1.0, 3.0, 1.333),
            water_cauchy_b: clamp_finite(self.water_cauchy_b, 0.0, 0.25, 0.0085),
            map_resolution,
            photon_grid,
            extent: clamp_finite(self.extent, 0.5, 512.0, 16.0),
            focus,
            max_gain: clamp_finite(self.max_gain, 1.0, 64.0, 14.0),
            splat_radius: clamp_finite(self.splat_radius, 0.75, 6.0, 2.1),
            water_wave_amplitude: clamp_finite(self.water_wave_amplitude, 0.0, 4.0, 1.0),
            include_scene_water: self.include_scene_water,
            absorption_depth_scale: clamp_finite(self.absorption_depth_scale, 0.0, 4.0, 0.16),
            refractive_shadow: clamp_finite(self.refractive_shadow, 0.0, 1.0, 0.58),
            receiver_plane_y: clamp_finite(self.receiver_plane_y, -10_000.0, 10_000.0, -1.5),
        }
    }

    /// Returns `true` when caustics are enabled with positive intensity and at least one emitter
    /// or water surface is present (`has_emitters_or_water`).
    #[inline]
    #[must_use]
    pub fn active_with_sources(&self, has_emitters_or_water: bool) -> bool {
        let s = self.sanitized();
        s.enabled && s.intensity > 1e-4 && s.extent > 0.0 && has_emitters_or_water
    }

    /// Three-band `[R (650 nm), G (532 nm), B (460 nm)]` Cauchy IORs for scene water surfaces.
    #[inline]
    #[must_use]
    pub fn water_ior_rgb(&self) -> [f32; 3] {
        cauchy_ior_rgb(self.water_ior, self.water_cauchy_b, self.dispersion)
    }
}

/// Optical geometry of a refractive [`CausticEmitter`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CausticEmitterShape {
    /// Solid refractive sphere of `radius` metres in local space (two-interface ball lens).
    Sphere {
        /// Sphere radius in metres (`> 0.0`).
        radius: f32,
    },
    /// Symmetric biconvex optical lens oriented with its optical axis along local `+Y`, bounded by
    /// circular aperture `radius`, center `thickness`, and spherical cap `curvature_radius`.
    BiconvexLens {
        /// Circular aperture radius in metres (`> 0.0`).
        radius: f32,
        /// Center thickness along local `Y` in metres (`> 0.0`).
        thickness: f32,
        /// Spherical surface radius of curvature in metres (`>= radius`).
        curvature_radius: f32,
    },
    /// Equilateral / wedge triangular prism with bounding half-extents `(hx, hy, hz)`: triangular
    /// cross-section in local `XY` (apex at `+hy`, base width `2 * hx` at `-hy`) extruded along
    /// local `Z` in `[-hz, +hz]`.
    Prism {
        /// Local `(hx, hy, hz)` half-extents in metres (`> 0.0`).
        half_extents: Vec3,
    },
    /// Animated Gerstner wave water patch on the emitter's local `XZ` plane (`y = 0`).
    GerstnerWater {
        /// Half-width (`X`) and half-depth (`Z`) in metres (`> 0.0`).
        half_extents: Vec2,
        /// Peak wave slope / amplitude multiplier (`>= 0.0`).
        wave_amplitude: f32,
        /// Primary Gerstner wavelength in metres (`> 0.0`).
        wavelength: f32,
    },
}

/// A refractive optical element (glass sphere, biconvex lens, triangular prism, or Gerstner water
/// patch) traced by the GPU spectral caustic photon solver.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CausticEmitter {
    /// Whether this emitter refracts photons this frame (default `true`).
    pub enabled: bool,
    /// Optical shape of the refractor.
    pub shape: CausticEmitterShape,
    /// World transform placing and orienting the refractor.
    pub transform: Transform,
    /// Base refractive index at the `532 nm` green reference band (`1.0..=4.0`).
    pub ior: f32,
    /// Cauchy dispersion coefficient `B` in `µm²` (`IOR(λ) = A + B / λ²`, `0.0..=0.5`).
    pub cauchy_b: f32,
    /// **Linear** RGB optical transmission tint (default `[1.0, 1.0, 1.0]`).
    pub tint: [f32; 3],
    /// Per-emitter caustic radiance multiplier (`>= 0.0`, default `1.0`).
    pub intensity: f32,
}

impl Default for CausticEmitter {
    #[inline]
    fn default() -> Self {
        Self::sphere(Vec3::Y, 0.5)
    }
}

impl CausticEmitter {
    /// Creates a crown/flint glass sphere emitter centered at `center` with `radius` metres
    /// (`ior = 1.56`, `cauchy_b = 0.015 µm²`).
    #[inline]
    #[must_use]
    pub fn sphere(center: Vec3, radius: f32) -> Self {
        Self {
            enabled: true,
            shape: CausticEmitterShape::Sphere { radius },
            transform: Transform::from_translation(center),
            ior: 1.56,
            cauchy_b: 0.015,
            tint: [1.0, 1.0, 1.0],
            intensity: 1.0,
        }
    }

    /// Creates a symmetric biconvex glass lens centered at `center` with aperture `radius`,
    /// center `thickness`, and surface `curvature_radius` (`ior = 1.54`, `cauchy_b = 0.014 µm²`).
    #[inline]
    #[must_use]
    pub fn biconvex_lens(center: Vec3, radius: f32, thickness: f32, curvature_radius: f32) -> Self {
        Self {
            enabled: true,
            shape: CausticEmitterShape::BiconvexLens {
                radius,
                thickness,
                curvature_radius,
            },
            transform: Transform::from_translation(center),
            ior: 1.54,
            cauchy_b: 0.014,
            tint: [1.0, 1.0, 1.0],
            intensity: 1.0,
        }
    }

    /// Creates a dense flint-glass triangular prism centered at `center` with local
    /// `half_extents` (`ior = 1.66`, `cauchy_b = 0.024 µm²` for vivid spectral dispersion).
    #[inline]
    #[must_use]
    pub fn prism(center: Vec3, half_extents: Vec3) -> Self {
        Self {
            enabled: true,
            shape: CausticEmitterShape::Prism { half_extents },
            transform: Transform::from_translation(center),
            ior: 1.66,
            cauchy_b: 0.024,
            tint: [1.0, 1.0, 1.0],
            intensity: 1.0,
        }
    }

    /// Creates an animated Gerstner water patch emitter centered at `center` with `half_extents`
    /// (`ior = 1.333`, `cauchy_b = 0.0085 µm²`).
    #[inline]
    #[must_use]
    pub fn gerstner_water(
        center: Vec3,
        half_extents: Vec2,
        wave_amplitude: f32,
        wavelength: f32,
    ) -> Self {
        Self {
            enabled: true,
            shape: CausticEmitterShape::GerstnerWater {
                half_extents,
                wave_amplitude,
                wavelength,
            },
            transform: Transform::from_translation(center),
            ior: 1.333,
            cauchy_b: 0.0085,
            tint: [1.0, 1.0, 1.0],
            intensity: 1.0,
        }
    }

    /// Enables or disables this emitter.
    #[inline]
    #[must_use]
    pub const fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    /// Replaces the emitter's [`Transform`].
    #[inline]
    #[must_use]
    pub const fn with_transform(mut self, transform: Transform) -> Self {
        self.transform = transform;
        self
    }

    /// Sets the world-space position of the emitter.
    #[inline]
    #[must_use]
    pub const fn with_position(mut self, position: Vec3) -> Self {
        self.transform.position = position;
        self
    }

    /// Sets the world-space orientation of the emitter.
    #[inline]
    #[must_use]
    pub const fn with_rotation(mut self, rotation: Quat) -> Self {
        self.transform.rotation = rotation;
        self
    }

    /// Sets the base refractive index at `532 nm` (`1.0..=4.0`).
    #[inline]
    #[must_use]
    pub const fn with_ior(mut self, ior: f32) -> Self {
        self.ior = ior;
        self
    }

    /// Sets the Cauchy dispersion coefficient `B` in `µm²` (`0.0..=0.5`).
    #[inline]
    #[must_use]
    pub const fn with_cauchy_b(mut self, cauchy_b: f32) -> Self {
        self.cauchy_b = cauchy_b;
        self
    }

    /// Sets the **linear** RGB optical transmission tint.
    #[inline]
    #[must_use]
    pub const fn with_tint(mut self, tint: [f32; 3]) -> Self {
        self.tint = tint;
        self
    }

    /// Sets the optical transmission tint from an sRGB `0xRRGGBB` hex literal.
    #[inline]
    #[must_use]
    pub fn with_tint_hex(mut self, hex_srgb: u32) -> Self {
        self.tint = srgb_to_linear(hex_rgb(hex_srgb));
        self
    }

    /// Sets the per-emitter radiance multiplier (`>= 0.0`).
    #[inline]
    #[must_use]
    pub const fn with_intensity(mut self, intensity: f32) -> Self {
        self.intensity = intensity;
        self
    }

    /// Three-band `[R (650 nm), G (532 nm), B (460 nm)]` Cauchy IORs for `dispersion_scale`.
    #[inline]
    #[must_use]
    pub fn ior_rgb(&self, dispersion_scale: f32) -> [f32; 3] {
        cauchy_ior_rgb(self.ior, self.cauchy_b, dispersion_scale)
    }

    /// Returns a finite, range-clamped copy safe for GPU upload.
    #[must_use]
    pub fn sanitized(self) -> Self {
        let pos = if self.transform.position.is_finite() {
            self.transform.position
        } else {
            Vec3::ZERO
        };
        let rot = if self.transform.rotation.is_finite()
            && self.transform.rotation.length_squared() > 1e-8
        {
            self.transform.rotation.normalize()
        } else {
            Quat::IDENTITY
        };
        let scale = if self.transform.scale.is_finite() {
            Vec3::new(
                self.transform.scale.x.abs().clamp(1e-3, 1e4),
                self.transform.scale.y.abs().clamp(1e-3, 1e4),
                self.transform.scale.z.abs().clamp(1e-3, 1e4),
            )
        } else {
            Vec3::ONE
        };
        let shape = match self.shape {
            CausticEmitterShape::Sphere { radius } => CausticEmitterShape::Sphere {
                radius: clamp_finite(radius, 0.0, 1e4, 0.0),
            },
            CausticEmitterShape::BiconvexLens {
                radius,
                thickness,
                curvature_radius,
            } => {
                let r = clamp_finite(radius, 0.0, 1e4, 0.0);
                let t = clamp_finite(thickness, 1e-3, 1e4, (r * 0.45).max(1e-3));
                let cr = clamp_finite(
                    curvature_radius,
                    r.max(1e-3) * 1.02,
                    1e5,
                    (r * 1.6).max(2e-3),
                );
                CausticEmitterShape::BiconvexLens {
                    radius: r,
                    thickness: t,
                    curvature_radius: cr,
                }
            }
            CausticEmitterShape::Prism { half_extents } => CausticEmitterShape::Prism {
                half_extents: Vec3::new(
                    clamp_finite(half_extents.x, 0.0, 1e4, 0.0),
                    clamp_finite(half_extents.y, 0.0, 1e4, 0.0),
                    clamp_finite(half_extents.z, 0.0, 1e4, 0.0),
                ),
            },
            CausticEmitterShape::GerstnerWater {
                half_extents,
                wave_amplitude,
                wavelength,
            } => CausticEmitterShape::GerstnerWater {
                half_extents: Vec2::new(
                    clamp_finite(half_extents.x, 0.0, 1e4, 0.0),
                    clamp_finite(half_extents.y, 0.0, 1e4, 0.0),
                ),
                wave_amplitude: clamp_finite(wave_amplitude, 0.0, 8.0, 1.0),
                wavelength: clamp_finite(wavelength, 0.05, 1e4, 2.5),
            },
        };
        Self {
            enabled: self.enabled,
            shape,
            transform: Transform {
                position: pos,
                rotation: rot,
                scale,
                visible: self.transform.visible,
            },
            ior: clamp_finite(self.ior, 1.0, 4.0, 1.52),
            cauchy_b: clamp_finite(self.cauchy_b, 0.0, 0.5, 0.014),
            tint: [
                clamp_finite(self.tint[0], 0.0, 4.0, 1.0),
                clamp_finite(self.tint[1], 0.0, 4.0, 1.0),
                clamp_finite(self.tint[2], 0.0, 4.0, 1.0),
            ],
            intensity: clamp_finite(self.intensity, 0.0, 32.0, 1.0),
        }
    }

    /// Returns `true` when this emitter is enabled with positive intensity and non-degenerate
    /// geometry.
    #[must_use]
    pub fn active(&self) -> bool {
        if !self.enabled
            || !self.transform.position.is_finite()
            || !self.intensity.is_finite()
            || self.intensity <= 1e-4
        {
            return false;
        }
        match self.shape {
            CausticEmitterShape::Sphere { radius } => radius.is_finite() && radius > 1e-4,
            CausticEmitterShape::BiconvexLens {
                radius, thickness, ..
            } => radius.is_finite() && radius > 1e-4 && thickness.is_finite() && thickness > 1e-4,
            CausticEmitterShape::Prism { half_extents } => {
                half_extents.is_finite()
                    && half_extents.x > 1e-4
                    && half_extents.y > 1e-4
                    && half_extents.z > 1e-4
            }
            CausticEmitterShape::GerstnerWater { half_extents, .. } => {
                half_extents.is_finite() && half_extents.x > 1e-4 && half_extents.y > 1e-4
            }
        }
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
    /// Attaches real-time spectral dispersion caustics ([`CausticConfig`]) to this scene.
    #[must_use]
    pub fn with_caustics(mut self, config: CausticConfig) -> Self {
        self.caustics = Some(config);
        self
    }

    /// Sets or clears (`None`) the scene's [`CausticConfig`].
    pub fn set_caustics(&mut self, config: Option<CausticConfig>) {
        self.caustics = config;
    }

    /// Active [`CausticConfig`], if configured.
    #[inline]
    pub fn caustics(&self) -> Option<&CausticConfig> {
        self.caustics.as_ref()
    }

    /// Mutable access to the active [`CausticConfig`], if configured.
    #[inline]
    pub fn caustics_mut(&mut self) -> Option<&mut CausticConfig> {
        self.caustics.as_mut()
    }

    /// Appends a refractive [`CausticEmitter`] in builder style.
    #[must_use]
    pub fn with_caustic_emitter(mut self, emitter: CausticEmitter) -> Self {
        self.caustic_emitters.push(emitter);
        self
    }

    /// Appends a refractive [`CausticEmitter`] and returns its index in
    /// [`Self::caustic_emitters`].
    pub fn add_caustic_emitter(&mut self, emitter: CausticEmitter) -> usize {
        let idx = self.caustic_emitters.len();
        self.caustic_emitters.push(emitter);
        idx
    }

    /// Registered refractive [`CausticEmitter`]s.
    #[inline]
    pub fn caustic_emitters(&self) -> &[CausticEmitter] {
        &self.caustic_emitters
    }

    /// Mutable slice of registered [`CausticEmitter`]s for zero-allocation per-frame animation.
    #[inline]
    pub fn caustic_emitters_mut(&mut self) -> &mut [CausticEmitter] {
        &mut self.caustic_emitters
    }

    /// Clears all registered [`CausticEmitter`]s while preserving vector capacity.
    pub fn clear_caustic_emitters(&mut self) {
        self.caustic_emitters.clear();
    }

    /// Returns `true` when [`Self::caustics`] is enabled, the directional key light has positive
    /// intensity, and at least one [`CausticEmitter`] or visible [`crate::Water`] surface is active.
    #[must_use]
    pub fn caustics_active(&self) -> bool {
        let Some(cfg) = self.caustics else {
            return false;
        };
        if !self.directional_light.intensity.is_finite() || self.directional_light.intensity <= 0.0
        {
            return false;
        }
        let has_emitters = self.caustic_emitters.iter().any(CausticEmitter::active);
        let has_water = cfg.include_scene_water && !self.waters().is_empty();
        cfg.active_with_sources(has_emitters || has_water)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::water::Water;

    #[test]
    fn cauchy_dispersion_orders_red_green_blue_and_collapses_at_zero_dispersion() {
        let mono = cauchy_ior_rgb(1.62, 0.020, 0.0);
        assert_eq!(mono, [1.62, 1.62, 1.62]);

        let rgb = cauchy_ior_rgb(1.62, 0.020, 1.5);
        assert!(
            rgb[0] < rgb[1] && rgb[1] < rgb[2],
            "Cauchy dispersion must refract 650nm < 532nm < 460nm, got {rgb:?}"
        );
        assert!((rgb[1] - 1.62).abs() < 1e-6);
        assert!((rgb[2] - rgb[0]) > 0.05);
    }

    #[test]
    fn caustic_config_and_emitters_sanitize_and_track_scene_activity() {
        let cfg = CausticConfig::default();
        assert!(cfg.enabled);
        assert_eq!(cfg.photon_grid, 256);
        assert_eq!(cfg.map_resolution, 512);
        assert!(!CausticConfig::disabled().active_with_sources(true));

        let hostile = CausticConfig::new()
            .with_intensity(f32::NAN)
            .with_dispersion(-4.0)
            .with_photon_grid(73)
            .with_map_resolution(4096)
            .with_max_gain(999.0)
            .with_extent(-10.0)
            .sanitized();
        assert!((hostile.intensity - 1.35).abs() < 1e-6);
        assert_eq!(hostile.dispersion, 0.0);
        assert_eq!(hostile.photon_grid % 16, 0);
        assert_eq!(hostile.map_resolution, MAX_CAUSTIC_MAP_RESOLUTION);
        assert_eq!(hostile.max_gain, 64.0);
        assert_eq!(hostile.extent, 0.5);

        let mut scene = Scene::new().with_caustics(CausticConfig::new());
        assert!(
            !scene.caustics_active(),
            "inactive until at least one emitter or water surface exists"
        );

        scene.add_water(Water::new(6.0, 6.0));
        assert!(
            scene.caustics_active(),
            "scene water activates caustics automatically"
        );

        if let Some(c) = scene.caustics_mut() {
            c.include_scene_water = false;
        }
        assert!(!scene.caustics_active());

        let prism = CausticEmitter::prism(Vec3::new(0.0, 1.2, 0.0), Vec3::new(0.4, 0.35, 0.6))
            .with_rotation(Quat::from_rotation_z(0.25))
            .with_ior(1.68)
            .with_cauchy_b(0.025)
            .with_tint_hex(0xf4fbff)
            .with_intensity(1.4);
        assert!(prism.active());
        let idx = scene.add_caustic_emitter(prism);
        assert_eq!(idx, 0);
        assert!(scene.caustics_active());

        let lens = CausticEmitter::biconvex_lens(Vec3::Y, 0.5, 0.18, 0.9);
        assert!(lens.active());
        scene.add_caustic_emitter(lens);
        assert_eq!(scene.caustic_emitters().len(), 2);

        scene.clear_caustic_emitters();
        assert!(!scene.caustics_active());
    }
}
