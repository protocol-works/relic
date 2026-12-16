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

const SUN_CUTOFF_ANGLE: f32 = PI / 1.95;
const SUN_STEEPNESS: f32 = 1.5;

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
}
