//! Analytical Rayleigh + Mie atmospheric scattering ([`AtmosphereConfig`]) for procedural sky-dome
//! rendering, CPU lightmap sky evaluation, and cached GPU PMREM/IBL cubemap synthesis.

use std::f32::consts::PI;

use glam::Vec3;

use crate::color::{hex_rgb, srgb_to_linear};
use crate::math::smoothstep;

/// Sea-level Rayleigh scattering coefficients (`m^-1`) at `[680 nm, 550 nm, 450 nm]`.
pub const ATMOSPHERE_TOTAL_RAYLEIGH: [f32; 3] = [5.804_543e-6, 1.356_291_1e-5, 3.026_590_2e-5];

/// Aerosol Mie scattering scale per unit [`AtmosphereConfig::turbidity`] and
/// [`AtmosphereConfig::mie_coefficient`] (`0.434 * 2e-17 * MieConst`).
pub const ATMOSPHERE_MIE_PER_TURBIDITY: [f32; 3] = [1.597_112_9e-3, 2.412_868_5e-3, 3.540_613_6e-3];

/// Effective optical scale height (metres) of Rayleigh molecular scattering.
pub const ATMOSPHERE_RAYLEIGH_ZENITH_LENGTH: f32 = 8400.0;

/// Effective optical scale height (metres) of Mie aerosol scattering.
pub const ATMOSPHERE_MIE_ZENITH_LENGTH: f32 = 1250.0;

/// Calibration factor mapping Preetham/Hoffman physical scatter units into Relic's linear HDR
/// scene radiance scale so `exposure = 1.0` pairs naturally with `PostProcessConfig::default()`.
pub const ATMOSPHERE_RADIANCE_SCALE: f32 = 2.5;

/// Side length in voxels of the Hillaire 2020 `32 × 32 × 32` `Rgba16Float` aerial-perspective
/// volume LUT (`--features aerial-perspective`).
#[cfg(feature = "aerial-perspective")]
pub const AERIAL_PERSPECTIVE_LUT_SIZE: u32 = 32;

const SUN_CUTOFF_ANGLE: f32 = PI / 1.95;
const SUN_STEEPNESS: f32 = 1.5;

/// Physical Hillaire 2020 Rayleigh + Mie aerial-perspective volume LUT settings paired with
/// [`AtmosphereConfig`] (`--features aerial-perspective`).
///
/// Rebuilds a `32 × 32 × 32` `Rgba16Float` 3D volume texture (`rgb` = integrated in-scattered
/// linear HDR radiance, `a` = scalar Beer–Lambert path transmittance) only when the quantized sun
/// direction or atmosphere/aerial parameters change (`0` ms steady-state cost) and applies it in
/// a single trilinear 3D fetch per fragment.
#[cfg(feature = "aerial-perspective")]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AerialPerspectiveConfig {
    /// Whether aerial-perspective in-scattering and transmittance execute.
    pub enabled: bool,
    /// World-space distance (metres) covered by the 32nd quadratic depth slice of the LUT
    /// (default `2400.0`).
    pub max_distance: f32,
    /// Optical scattering and extinction density multiplier (`1.0` = sea-level Earth air, higher
    /// values compress multi-kilometre atmospheric depth cues into compact vistas; default `1.0`).
    pub density_scale: f32,
    /// Base observer altitude above sea level in metres used for exponential Rayleigh
    /// (`H_R = 8400 m`) and Mie (`H_M = 1250 m`) height stratification (default `50.0`).
    pub observer_altitude: f32,
    /// Isotropic higher-order multi-scattering approximation weight (`0.0..=2.0`, Hillaire 2020;
    /// default `0.35`).
    pub multi_scattering: f32,
}

#[cfg(feature = "aerial-perspective")]
impl Default for AerialPerspectiveConfig {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(feature = "aerial-perspective")]
impl AerialPerspectiveConfig {
    /// Enabled aerial perspective spanning `2400.0` metres with physical sea-level stratification.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            enabled: true,
            max_distance: 2400.0,
            density_scale: 1.0,
            observer_altitude: 50.0,
            multi_scattering: 0.35,
        }
    }

    /// Aerial perspective configuration with [`Self::enabled`] set to `false`.
    #[inline]
    #[must_use]
    pub const fn disabled() -> Self {
        Self::new().with_enabled(false)
    }

    /// Enables or disables aerial perspective.
    #[inline]
    #[must_use]
    pub const fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    /// Sets the world-space distance (metres) spanned by the 32nd LUT depth slice (`>= 10.0`).
    #[inline]
    #[must_use]
    pub const fn with_max_distance(mut self, max_distance: f32) -> Self {
        self.max_distance = max_distance;
        self
    }

    /// Sets the optical scattering and extinction density multiplier (`>= 0.0`).
    #[inline]
    #[must_use]
    pub const fn with_density_scale(mut self, density_scale: f32) -> Self {
        self.density_scale = density_scale;
        self
    }

    /// Sets the base observer altitude above sea level in metres (`0.0..=30_000.0`).
    #[inline]
    #[must_use]
    pub const fn with_observer_altitude(mut self, observer_altitude: f32) -> Self {
        self.observer_altitude = observer_altitude;
        self
    }

    /// Sets the isotropic multi-scattering boost (`0.0..=2.0`).
    #[inline]
    #[must_use]
    pub const fn with_multi_scattering(mut self, multi_scattering: f32) -> Self {
        self.multi_scattering = multi_scattering;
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
        Self {
            enabled: self.enabled,
            max_distance: finite_clamp(self.max_distance, 10.0, 120_000.0, 2400.0),
            density_scale: finite_clamp(self.density_scale, 0.0, 256.0, 1.0),
            observer_altitude: finite_clamp(self.observer_altitude, 0.0, 30_000.0, 50.0),
            multi_scattering: finite_clamp(self.multi_scattering, 0.0, 2.0, 0.35),
        }
    }

    /// Whether aerial perspective is enabled and has non-zero optical density.
    #[inline]
    #[must_use]
    pub fn active(&self) -> bool {
        let s = self.sanitized();
        s.enabled && s.density_scale > 0.0 && s.max_distance > 0.0
    }
}

/// General-purpose analytical Rayleigh + Mie procedural sky and IBL configuration.
///
/// When attached to a [`crate::Scene`] via [`crate::Scene::with_atmosphere`] (and no explicit HDRI
/// [`crate::Scene::environment`] skybox overrides it), `relic-render` draws a crisp per-pixel
/// analytical sky dome driven by [`crate::Scene::directional_light`] and synthesizes a matching
/// prefiltered specular + diffuse irradiance IBL cubemap cached by quantized sun direction and
/// configuration hash.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AtmosphereConfig {
    /// Atmospheric haziness / aerosol optical thickness (`1.0..=20.0`, default `2.5`).
    pub turbidity: f32,
    /// Rayleigh molecular scattering multiplier (default `1.0`).
    pub rayleigh: f32,
    /// Mie aerosol scattering coefficient (default `0.005`).
    pub mie_coefficient: f32,
    /// Henyey–Greenstein Mie forward-scattering asymmetry factor `g` in `-0.995..=0.995`
    /// (default `0.80`).
    pub mie_directional_g: f32,
    /// **Linear** RGB lower-hemisphere ground bounce reflectance (default `[0.12, 0.11, 0.10]`).
    pub ground_albedo: [f32; 3],
    /// Extraterrestrial solar irradiance multiplier (default `22.0`).
    pub sun_intensity: f32,
    /// Linear radiance exposure scale applied to both the sky dome and synthesized IBL
    /// (default `1.0`).
    pub exposure: f32,
    /// Optional Hillaire 2020 `32 × 32 × 32` `Rgba16Float` Rayleigh + Mie aerial-perspective
    /// volume LUT configuration (`None` by default = off; `--features aerial-perspective`).
    #[cfg(feature = "aerial-perspective")]
    pub aerial_perspective: Option<AerialPerspectiveConfig>,
}

impl Default for AtmosphereConfig {
    #[inline]
    fn default() -> Self {
        Self::daylight()
    }
}

impl AtmosphereConfig {
    /// Default clear-sky daylight atmosphere preset ([`Self::daylight`]).
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self::daylight()
    }

    /// Crisp clear-sky daylight preset (`turbidity = 2.5`, `rayleigh = 1.0`,
    /// `mie_coefficient = 0.005`, `mie_directional_g = 0.80`).
    #[inline]
    #[must_use]
    pub const fn daylight() -> Self {
        Self {
            turbidity: 2.5,
            rayleigh: 1.0,
            mie_coefficient: 0.005,
            mie_directional_g: 0.80,
            ground_albedo: [0.12, 0.11, 0.10],
            sun_intensity: 22.0,
            exposure: 1.0,
            #[cfg(feature = "aerial-perspective")]
            aerial_perspective: None,
        }
    }

    /// Warm low-sun golden-hour preset with richer Rayleigh extinction and forward Mie aureole
    /// (`turbidity = 4.5`, `rayleigh = 1.35`, `mie_coefficient = 0.012`, `mie_directional_g = 0.84`).
    #[inline]
    #[must_use]
    pub const fn golden_hour() -> Self {
        Self {
            turbidity: 4.5,
            rayleigh: 1.35,
            mie_coefficient: 0.012,
            mie_directional_g: 0.84,
            ground_albedo: [0.14, 0.10, 0.07],
            sun_intensity: 24.0,
            exposure: 1.0,
            #[cfg(feature = "aerial-perspective")]
            aerial_perspective: None,
        }
    }

    /// Sets atmospheric aerosol turbidity (`>= 0.1`).
    #[inline]
    #[must_use]
    pub const fn with_turbidity(mut self, turbidity: f32) -> Self {
        self.turbidity = turbidity;
        self
    }

    /// Sets the Rayleigh molecular scattering multiplier (`>= 0.0`).
    #[inline]
    #[must_use]
    pub const fn with_rayleigh(mut self, rayleigh: f32) -> Self {
        self.rayleigh = rayleigh;
        self
    }

    /// Sets the Mie aerosol scattering coefficient (`>= 0.0`).
    #[inline]
    #[must_use]
    pub const fn with_mie_coefficient(mut self, mie_coefficient: f32) -> Self {
        self.mie_coefficient = mie_coefficient;
        self
    }

    /// Sets the Henyey–Greenstein Mie directional asymmetry `g` (`-0.995..=0.995`).
    #[inline]
    #[must_use]
    pub const fn with_mie_directional_g(mut self, mie_directional_g: f32) -> Self {
        self.mie_directional_g = mie_directional_g;
        self
    }

    /// Sets the **linear** RGB ground bounce albedo.
    #[inline]
    #[must_use]
    pub const fn with_ground_albedo(mut self, ground_albedo: [f32; 3]) -> Self {
        self.ground_albedo = ground_albedo;
        self
    }

    /// Sets the ground bounce albedo from an sRGB `0xRRGGBB` hex literal.
    #[inline]
    #[must_use]
    pub fn with_ground_albedo_hex(mut self, hex_srgb: u32) -> Self {
        self.ground_albedo = srgb_to_linear(hex_rgb(hex_srgb));
        self
    }

    /// Sets the extraterrestrial solar irradiance multiplier (`>= 0.0`).
    #[inline]
    #[must_use]
    pub const fn with_sun_intensity(mut self, sun_intensity: f32) -> Self {
        self.sun_intensity = sun_intensity;
        self
    }

    /// Sets the linear radiance exposure multiplier (`>= 0.0`).
    #[inline]
    #[must_use]
    pub const fn with_exposure(mut self, exposure: f32) -> Self {
        self.exposure = exposure;
        self
    }

    /// Pairs this atmosphere with a Hillaire 2020 `32 × 32 × 32` `Rgba16Float` Rayleigh + Mie
    /// aerial-perspective volume LUT (`--features aerial-perspective`).
    #[cfg(feature = "aerial-perspective")]
    #[inline]
    #[must_use]
    pub const fn with_aerial_perspective(mut self, aerial: AerialPerspectiveConfig) -> Self {
        self.aerial_perspective = Some(aerial);
        self
    }

    /// Disables aerial perspective (`aerial_perspective = None`; `--features aerial-perspective`).
    #[cfg(feature = "aerial-perspective")]
    #[inline]
    #[must_use]
    pub const fn without_aerial_perspective(mut self) -> Self {
        self.aerial_perspective = None;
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
        Self {
            turbidity: finite_clamp(self.turbidity, 0.1, 32.0, 2.5),
            rayleigh: finite_clamp(self.rayleigh, 0.0, 16.0, 1.0),
            mie_coefficient: finite_clamp(self.mie_coefficient, 0.0, 0.5, 0.005),
            mie_directional_g: finite_clamp(self.mie_directional_g, -0.995, 0.995, 0.80),
            ground_albedo: [
                finite_clamp(self.ground_albedo[0], 0.0, 1.0, 0.12),
                finite_clamp(self.ground_albedo[1], 0.0, 1.0, 0.11),
                finite_clamp(self.ground_albedo[2], 0.0, 1.0, 0.10),
            ],
            sun_intensity: finite_clamp(self.sun_intensity, 0.0, 200.0, 22.0),
            exposure: finite_clamp(self.exposure, 0.0, 64.0, 1.0),
            #[cfg(feature = "aerial-perspective")]
            aerial_perspective: self.aerial_perspective.map(|a| a.sanitized()),
        }
    }

    /// Quantizes `sun_dir` (unit vector *towards* the sun) to `1/1024` steps per axis (`~0.056°`)
    /// so stationary or sub-arcminute sun vectors share one deterministic IBL cache key.
    #[inline]
    #[must_use]
    pub fn quantize_sun_direction(sun_dir: Vec3) -> [i32; 3] {
        let s = sun_dir.normalize_or(Vec3::Y);
        [
            (s.x * 1024.0).round() as i32,
            (s.y * 1024.0).round() as i32,
            (s.z * 1024.0).round() as i32,
        ]
    }

    /// Reconstructs the normalized sun direction corresponding to [`Self::quantize_sun_direction`],
    /// ensuring the baked IBL cubemap is evaluated at the exact quantized sun vector it is keyed by.
    #[inline]
    #[must_use]
    pub fn quantized_sun_vector(sun_dir: Vec3) -> Vec3 {
        let [qx, qy, qz] = Self::quantize_sun_direction(sun_dir);
        Vec3::new(qx as f32, qy as f32, qz as f32).normalize_or(Vec3::Y)
    }

    /// Deterministic 64-bit cache key combining sanitized [`AtmosphereConfig`] parameters and
    /// quantized `sun_dir` (`1/1024` per axis).
    ///
    /// Bit 63 is always set so procedural atmosphere keys never collide with monotonic
    /// [`crate::EnvironmentMap::content_id`]s.
    #[must_use]
    pub fn cache_key(&self, sun_dir: Vec3) -> u64 {
        let cfg = self.sanitized();
        let q_sun = Self::quantize_sun_direction(sun_dir);
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mut mix = |bits: u64| {
            h ^= bits;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        };
        let canon = |f: f32| (f + 0.0).to_bits() as u64;
        mix(canon(cfg.turbidity));
        mix(canon(cfg.rayleigh));
        mix(canon(cfg.mie_coefficient));
        mix(canon(cfg.mie_directional_g));
        mix(canon(cfg.ground_albedo[0]));
        mix(canon(cfg.ground_albedo[1]));
        mix(canon(cfg.ground_albedo[2]));
        mix(canon(cfg.sun_intensity));
        mix(canon(cfg.exposure));
        mix(q_sun[0] as u32 as u64);
        mix(q_sun[1] as u32 as u64);
        mix(q_sun[2] as u32 as u64);
        // Final SplitMix64 avalanche + high-bit tag.
        h ^= h >> 30;
        h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h ^= h >> 27;
        h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
        h ^= h >> 31;
        h | (1_u64 << 63)
    }

    /// Deterministic 64-bit cache key for the `32 × 32 × 32` `Rgba16Float` aerial-perspective
    /// volume LUT combining [`Self::cache_key`] and sanitized [`AerialPerspectiveConfig`] fields,
    /// or `None` when aerial perspective is unset, disabled, or `exposure == 0.0`.
    #[cfg(feature = "aerial-perspective")]
    #[must_use]
    pub fn aerial_cache_key(&self, sun_dir: Vec3) -> Option<u64> {
        let cfg = self.sanitized();
        if cfg.exposure <= 0.0 {
            return None;
        }
        let ap = cfg.aerial_perspective?.sanitized();
        if !ap.active() {
            return None;
        }
        let mut h = cfg.cache_key(sun_dir);
        let mut mix = |bits: u64| {
            h ^= bits;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        };
        let canon = |f: f32| (f + 0.0).to_bits() as u64;
        mix(canon(ap.max_distance));
        mix(canon(ap.density_scale));
        mix(canon(ap.observer_altitude));
        mix(canon(ap.multi_scattering));
        h ^= h >> 30;
        h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h ^= h >> 27;
        h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
        h ^= h >> 31;
        Some(h | (1_u64 << 63))
    }

    /// CPU reference integrator for Hillaire 2020 Rayleigh + Mie aerial perspective along
    /// `ray_dir` over `distance` metres (`0..`), returning `(in_scattered_linear_rgb, transmittance)`.
    ///
    /// Matches the GPU `32 × 32 × 32` volume LUT integration: height-stratified exponential
    /// Rayleigh (`H_R = 8400 m`) and Mie (`H_M = 1250 m`) profiles over spherical Earth curvature,
    /// ozone/aerosol absorption, solar airmass transmittance, and isotropic multi-scattering.
    #[cfg(feature = "aerial-perspective")]
    #[must_use]
    pub fn sample_aerial_perspective(
        &self,
        ray_dir: Vec3,
        distance: f32,
        sun_dir: Vec3,
    ) -> ([f32; 3], f32) {
        let cfg = self.sanitized();
        let Some(ap) = cfg.aerial_perspective.filter(|a| a.active()) else {
            return ([0.0, 0.0, 0.0], 1.0);
        };
        if cfg.exposure <= 0.0 || !distance.is_finite() || distance <= 0.0 {
            return ([0.0, 0.0, 0.0], 1.0);
        }
        let d_end = distance.min(ap.max_distance);
        let dir = ray_dir.normalize_or(Vec3::Z);
        let sun = sun_dir.normalize_or(Vec3::Y);

        let sun_fade = (sun.y.min(0.0) * 5.0).exp();
        let rayleigh_coeff = (cfg.rayleigh - (1.0 - sun_fade)).max(0.0);
        // Scale physical extinction so `density_scale = 1.0` matches multi-kilometre clarity while
        // aerosol turbidity and `density_scale` drive tangible valley/horizon depth cues.
        let beta_r = ATMOSPHERE_TOTAL_RAYLEIGH.map(|c| c * rayleigh_coeff * ap.density_scale);
        let mie_base = [1.8e-5_f32, 2.1e-5, 2.5e-5];
        let mie_factor = cfg.turbidity * (cfg.mie_coefficient / 0.005) * ap.density_scale;
        let beta_m = mie_base.map(|c| c * mie_factor);
        let ozone_abs =
            [6.5e-7_f32, 1.88e-6, 8.5e-8].map(|c| c * rayleigh_coeff * ap.density_scale);

        let sky_raw = self.sample_sky_without_sun_disc(dir, sun);
        let sky_haze = sky_raw.map(|v| v / (1.0 + 0.32 * v.max(0.0)));
        let zenith_sky = self.sample_sky_without_sun_disc(Vec3::Y, sun);

        let sun_cos = sun.y.max(0.0);
        let sun_z_deg = sun_cos.clamp(0.0, 1.0).acos() * (180.0 / PI);
        let sun_airmass =
            1.0 / (sun_cos + 0.15 * (93.885 - sun_z_deg).max(0.5).powf(-1.253)).max(1e-3);

        let earth_r = 6_360_000.0_f32;
        let r0 = earth_r + ap.observer_altitude;
        let steps = 16_u32;
        let dt = d_end / steps as f32;
        let mut t_view = [1.0_f32; 3];
        let mut inscatter = [0.0_f32; 3];

        for step in 0..steps {
            let t = (step as f32 + 0.5) * dt;
            let r_sq = r0 * r0 + t * t + 2.0 * r0 * t * dir.y;
            let h = (r_sq.max(0.0).sqrt() - earth_r).max(0.0);
            let rho_r = (-h / ATMOSPHERE_RAYLEIGH_ZENITH_LENGTH).exp();
            let rho_m = (-h / ATMOSPHERE_MIE_ZENITH_LENGTH).exp();

            for c in 0..3 {
                let sig_sr = beta_r[c] * rho_r;
                let sig_sm = beta_m[c] * rho_m;
                let sig_s = sig_sr + sig_sm;
                let sig_e = sig_sr + 1.11 * sig_sm + ozone_abs[c] * rho_r;
                if sig_e <= 1e-10 {
                    continue;
                }
                let tau_sun = (ATMOSPHERE_TOTAL_RAYLEIGH[c]
                    * rayleigh_coeff
                    * ATMOSPHERE_RAYLEIGH_ZENITH_LENGTH
                    * rho_r
                    + 2.1e-5
                        * (cfg.turbidity * (cfg.mie_coefficient / 0.005))
                        * 1.11
                        * ATMOSPHERE_MIE_ZENITH_LENGTH
                        * rho_m)
                    * sun_airmass;
                let t_sun = (-tau_sun.min(40.0)).exp();
                let ms_term = ap.multi_scattering * zenith_sky[c] * 0.35;
                // Calibrate local source function so infinite horizontal paths asymptotically
                // approach the soft-compressed procedural sky radiance along `dir` while preserving
                // exact wavelength-dependent Rayleigh/Mie extinction and altitude stratification.
                let direct_src = sky_haze[c] * (0.45 + 0.55 * t_sun);
                let src = sig_s * (direct_src + ms_term);
                let t_step = (-sig_e * dt).exp();
                let s_int = src * (1.0 - t_step) / sig_e;
                inscatter[c] += t_view[c] * s_int;
                t_view[c] *= t_step;
            }
        }

        let transmittance =
            (0.2126 * t_view[0] + 0.7152 * t_view[1] + 0.0722 * t_view[2]).clamp(0.0, 1.0);
        (inscatter.map(|v| v.clamp(0.0, 65_000.0)), transmittance)
    }

    /// Evaluates linear HDR sky radiance along `view_dir` for `sun_dir` (vector *towards* the sun),
    /// including Rayleigh + Mie scattering, lower-hemisphere ground bounce, and a crisp solar disc.
    #[must_use]
    pub fn sample_sky(&self, view_dir: Vec3, sun_dir: Vec3) -> [f32; 3] {
        self.eval_sky_internal(view_dir, sun_dir, SunDiscMode::Crisp)
    }

    /// Evaluates linear HDR sky radiance along `view_dir` for `sun_dir` without the direct solar
    /// disc (used by CPU lightmap / irradiance-volume baking where [`crate::DirectionalLight`] is
    /// already traced as a direct lamp).
    #[must_use]
    pub fn sample_sky_without_sun_disc(&self, view_dir: Vec3, sun_dir: Vec3) -> [f32; 3] {
        self.eval_sky_internal(view_dir, sun_dir, SunDiscMode::None)
    }

    /// Evaluates linear HDR sky radiance along `view_dir` for `sun_dir` with a prefilter-friendly
    /// solar disc footprint suited to 64-sample Hammersley GGX cubemap convolution.
    #[must_use]
    pub fn sample_sky_ibl(&self, view_dir: Vec3, sun_dir: Vec3) -> [f32; 3] {
        self.eval_sky_internal(view_dir, sun_dir, SunDiscMode::Ibl)
    }

    fn eval_sky_internal(&self, view_dir: Vec3, sun_dir: Vec3, disc_mode: SunDiscMode) -> [f32; 3] {
        let cfg = self.sanitized();
        if cfg.exposure <= 0.0 {
            return [0.0, 0.0, 0.0];
        }
        let dir = view_dir.normalize_or(Vec3::Y);
        let sun = sun_dir.normalize_or(Vec3::Y);

        let sun_fade = (sun.y.min(0.0) * 5.0).exp();
        let rayleigh_coeff = (cfg.rayleigh - (1.0 - sun_fade)).max(0.0);
        let beta_r = ATMOSPHERE_TOTAL_RAYLEIGH.map(|c| c * rayleigh_coeff);
        let mie_scale = cfg.turbidity * cfg.mie_coefficient;
        let beta_m = ATMOSPHERE_MIE_PER_TURBIDITY.map(|c| c * mie_scale);

        let sun_zenith = sun.y.clamp(-1.0, 1.0).acos();
        let e_sun = cfg.sun_intensity
            * (1.0 - (-((SUN_CUTOFF_ANGLE - sun_zenith) / SUN_STEEPNESS)).exp()).max(0.0);
        let sunset_t = (1.0 - sun.y).clamp(0.0, 1.0).powi(5);

        let eval_upper = |ray: Vec3| -> ([f32; 3], [f32; 3]) {
            let cos_z = ray.y.max(0.0);
            let z_deg = cos_z.clamp(0.0, 1.0).acos() * (180.0 / PI);
            let denom = (cos_z + 0.15 * (93.885 - z_deg).max(0.5).powf(-1.253)).max(1e-4);
            let s_r = ATMOSPHERE_RAYLEIGH_ZENITH_LENGTH / denom;
            let s_m = ATMOSPHERE_MIE_ZENITH_LENGTH / denom;
            let f_ex = [
                (-(beta_r[0] * s_r + beta_m[0] * s_m)).exp(),
                (-(beta_r[1] * s_r + beta_m[1] * s_m)).exp(),
                (-(beta_r[2] * s_r + beta_m[2] * s_m)).exp(),
            ];

            let cos_theta = ray.dot(sun).clamp(-1.0, 1.0);
            let r_phase = (3.0 / (16.0 * PI)) * (1.0 + cos_theta * cos_theta);
            let g = cfg.mie_directional_g;
            let g2 = g * g;
            let m_phase = (1.0 / (4.0 * PI)) * (1.0 - g2)
                / (1.0 - 2.0 * g * cos_theta + g2).max(1e-4).powf(1.5);

            let mut out = [0.0_f32; 3];
            let night_floor = [0.002, 0.0025, 0.004];
            for c in 0..3 {
                let denom_b = beta_r[c] + beta_m[c];
                let scatter = if denom_b > 1e-10 {
                    (beta_r[c] * r_phase + beta_m[c] * m_phase) / denom_b
                } else {
                    0.0
                };
                let base = (e_sun * scatter * (1.0 - f_ex[c])).max(0.0).powf(1.5);
                let sunset_mul =
                    1.0 + sunset_t * ((e_sun * scatter * f_ex[c]).max(0.0).sqrt() - 1.0);
                out[c] = (base * sunset_mul.max(0.0) * ATMOSPHERE_RADIANCE_SCALE + night_floor[c])
                    * cfg.exposure;
            }
            (out, f_ex)
        };

        let mut rgb = if dir.y >= 0.0 {
            let (upper, f_ex) = eval_upper(dir);
            let cos_theta = dir.dot(sun).clamp(-1.0, 1.0);
            let horizon_mask = smoothstep(-0.015, 0.015, dir.y);
            let disc_boost = match disc_mode {
                SunDiscMode::None => 0.0,
                SunDiscMode::Crisp => smoothstep(0.99972, 0.99992, cos_theta) * 3.2,
                SunDiscMode::Ibl => smoothstep(0.9945, 0.9990, cos_theta) * 1.8,
            } * e_sun
                * cfg.exposure
                * horizon_mask;
            [
                upper[0] + f_ex[0] * disc_boost,
                upper[1] + f_ex[1] * disc_boost,
                upper[2] + f_ex[2] * disc_boost,
            ]
        } else {
            let horiz_dir = Vec3::new(dir.x, 0.015, dir.z).normalize_or(Vec3::Y);
            let (horiz_sky, _) = eval_upper(horiz_dir);
            let (zenith_sky, _) = eval_upper(Vec3::Y);
            let (_, sun_fex) =
                eval_upper(Vec3::new(sun.x, sun.y.max(0.02), sun.z).normalize_or(Vec3::Y));
            let sun_up = sun.y.max(0.0);
            let t_ground = smoothstep(0.0, 0.16, -dir.y);
            let mut out = [0.0_f32; 3];
            for c in 0..3 {
                let direct_ground = sun_fex[c] * (e_sun * 0.08 * sun_up * cfg.exposure);
                let ground_lit = cfg.ground_albedo[c]
                    * (horiz_sky[c] * 0.55 + zenith_sky[c] * 0.45 + direct_ground);
                out[c] = horiz_sky[c] + (ground_lit - horiz_sky[c]) * t_ground;
            }
            out
        };

        for c in &mut rgb {
            *c = c.clamp(0.0, 65_000.0);
        }
        rgb
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SunDiscMode {
    None,
    Crisp,
    Ibl,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn daylight_sky_is_blue_at_zenith_and_golden_hour_warms_the_horizon() {
        let noon_sun = Vec3::new(0.2, 0.92, 0.34).normalize();
        let day = AtmosphereConfig::daylight();
        let zenith = day.sample_sky(Vec3::Y, noon_sun);
        assert!(
            zenith[2] > zenith[1] && zenith[1] > zenith[0] && zenith[2] > 0.15,
            "daylight zenith must be sky-blue (B > G > R), got {zenith:?}"
        );

        // Looking straight at the noon sun yields a bright HDR solar disc.
        let at_sun = day.sample_sky(noon_sun, noon_sun);
        let no_disc = day.sample_sky_without_sun_disc(noon_sun, noon_sun);
        assert!(
            at_sun[0] > no_disc[0] + 5.0,
            "solar disc must add strong HDR radiance: disc={at_sun:?}, sky_only={no_disc:?}"
        );

        // Golden-hour low sun produces a warm R > B horizon glow toward the sun.
        let low_sun = Vec3::new(0.0, 0.10, 1.0).normalize();
        let golden = AtmosphereConfig::golden_hour();
        let horizon_toward_sun =
            golden.sample_sky_without_sun_disc(Vec3::new(0.0, 0.04, 1.0).normalize(), low_sun);
        assert!(
            horizon_toward_sun[0] > horizon_toward_sun[2] * 1.5,
            "golden-hour horizon toward low sun must be warm (R >> B), got {horizon_toward_sun:?}"
        );

        // Lower hemisphere reflects ground albedo smoothly without NaNs.
        let nadir = golden.sample_sky(Vec3::NEG_Y, low_sun);
        assert!(
            nadir[0] > 0.0 && nadir[0] > nadir[2],
            "warm ground albedo must tint nadir bounce, got {nadir:?}"
        );
    }

    #[test]
    fn cache_key_is_stable_within_quantization_and_changes_on_sun_or_config_edits() {
        let cfg = AtmosphereConfig::default();
        let sun = Vec3::new(-0.45, 0.80, 0.70).normalize();
        let tiny_jitter = (sun + Vec3::new(1e-5, -1e-5, 1e-5)).normalize();
        let moved_sun = Vec3::new(0.35, 0.25, 0.90).normalize();

        let k0 = cfg.cache_key(sun);
        assert_ne!(k0 & (1_u64 << 63), 0, "high bit tags atmosphere keys");
        assert_eq!(k0, cfg.cache_key(tiny_jitter), "sub-step jitter hits cache");
        assert_ne!(
            k0,
            cfg.cache_key(moved_sun),
            "distinct sun direction misses"
        );
        assert_ne!(
            k0,
            cfg.with_turbidity(6.0).cache_key(sun),
            "turbidity edit misses"
        );
        assert_ne!(
            k0,
            cfg.with_exposure(1.5).cache_key(sun),
            "exposure edit misses"
        );

        // Pathological non-finite inputs sanitize deterministically without NaNs.
        let hostile = AtmosphereConfig::default()
            .with_turbidity(f32::NAN)
            .with_rayleigh(f32::INFINITY)
            .with_mie_directional_g(5.0)
            .with_exposure(-2.0);
        let sample = hostile.sample_sky(Vec3::ZERO, Vec3::ZERO);
        assert_eq!(sample, [0.0, 0.0, 0.0]);
    }

    #[cfg(feature = "aerial-perspective")]
    #[test]
    fn aerial_perspective_exhibits_monotonic_extinction_rayleigh_blue_shift_and_cache_stability() {
        let sun = Vec3::new(0.0, 0.22, -1.0).normalize();
        let ap = AerialPerspectiveConfig::new()
            .with_max_distance(4000.0)
            .with_density_scale(6.0);
        let atmo = AtmosphereConfig::daylight().with_aerial_perspective(ap);

        // Zero distance yields zero in-scatter and unit transmittance.
        let (ins0, t0) = atmo.sample_aerial_perspective(Vec3::NEG_Z, 0.0, sun);
        assert_eq!(ins0, [0.0, 0.0, 0.0]);
        assert!((t0 - 1.0).abs() < 1e-6);

        // Transmittance decreases monotonically with distance while in-scatter grows.
        let away = Vec3::new(0.0, 0.05, 1.0).normalize();
        let (ins_near, t_near) = atmo.sample_aerial_perspective(away, 300.0, sun);
        let (ins_far, t_far) = atmo.sample_aerial_perspective(away, 2800.0, sun);
        assert!(
            t_near < 1.0 && t_far < t_near && t_far > 0.0,
            "transmittance must decay monotonically: near={t_near}, far={t_far}"
        );
        assert!(
            ins_far[2] > ins_near[2] && ins_far[2] > ins_far[0],
            "daylight Rayleigh scatter away from sun must be blue-shifted (B > R): near={ins_near:?}, far={ins_far:?}"
        );

        // Golden-hour forward Mie scattering toward low sun is warmer and brighter than away.
        let low_sun = Vec3::new(0.0, 0.10, -1.0).normalize();
        let golden = AtmosphereConfig::golden_hour()
            .with_turbidity(6.0)
            .with_aerial_perspective(ap);
        let (toward_sun, _) = golden.sample_aerial_perspective(
            Vec3::new(0.0, 0.06, -1.0).normalize(),
            1800.0,
            low_sun,
        );
        let (away_sun, _) = golden.sample_aerial_perspective(
            Vec3::new(0.0, 0.06, 1.0).normalize(),
            1800.0,
            low_sun,
        );
        assert!(
            toward_sun[0] > away_sun[0] * 1.4 && toward_sun[0] > toward_sun[2],
            "golden-hour forward Mie scatter must boost warm red/gold radiance: toward={toward_sun:?}, away={away_sun:?}"
        );
        let (near_sun, near_t) =
            golden.sample_aerial_perspective(Vec3::new(0.0, 0.06, -1.0).normalize(), 8.0, low_sun);
        assert!(
            near_sun[0] < 0.08 && near_t > 0.96,
            "foreground 8 m objects must stay clear without circumsolar glare blowout: near_sun={near_sun:?}, near_t={near_t}"
        );

        // Cache key stability & invalidation.
        let key0 = golden.aerial_cache_key(low_sun).expect("active key");
        assert_eq!(
            Some(key0),
            golden.aerial_cache_key((low_sun + Vec3::splat(1e-5)).normalize()),
            "sub-quantization sun jitter must hit cached LUT"
        );
        assert_ne!(
            Some(key0),
            golden.aerial_cache_key(Vec3::new(0.4, 0.6, -0.7).normalize()),
            "sun move must invalidate LUT key"
        );
        assert_ne!(
            Some(key0),
            golden
                .with_aerial_perspective(ap.with_max_distance(1200.0))
                .aerial_cache_key(low_sun),
            "distance edit must invalidate LUT key"
        );
        assert_eq!(
            golden
                .without_aerial_perspective()
                .aerial_cache_key(low_sun),
            None
        );
    }
}
