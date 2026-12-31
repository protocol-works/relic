//! Physical evaluation of [`WeatherState`] into [`EvaluatedEnvironment`] and scene application.

use std::f32::consts::{PI, TAU};

#[cfg(feature = "volumetric-clouds")]
use glam::Vec2;
use glam::Vec3;

use crate::atmosphere::AtmosphereConfig;
#[cfg(feature = "volumetric-clouds")]
use crate::clouds::VolumetricCloudConfig;
use crate::color::mix_rgb;
use crate::material::{
    AmbientLight, DirectionalLight, Fog, HemisphereLight, StandardMaterial, SurfaceWeathering,
};
use crate::math::smoothstep;
#[cfg(feature = "weather-rain")]
use crate::rain::RainConfig;
#[cfg(feature = "volumetric-fog")]
use crate::volumetric_fog::VolumetricFogConfig;
#[cfg(feature = "foliage-wind")]
use crate::wind::WindConfig;
use crate::world::Scene;

use super::{LightingPhase, WeatherState, clamp_finite};

/// Second Planck radiation constant `h * c / k_B` in `nm * K`.
const PLANCK_C2_NM_K: f32 = 1.4388e7;

/// Reference D65 white-point temperature (`6500 K`) at which [`kelvin_to_linear_rgb`] normalizes
/// to `[1.0, 1.0, 1.0]`.
const D65_KELVIN: f32 = 6500.0;

/// Primary RGB effective blackbody wavelengths `[R, G, B]` in nanometres.
const RGB_WAVELENGTHS_NM: [f32; 3] = [615.0, 535.0, 455.0];

/// Converts a correlated color temperature `kelvin` (`1000..=40_000 K`) into normalized **linear**
/// RGB along the smooth ($C^\infty$) Planckian blackbody locus anchored to D65 (`6500 K` =
/// `[1.0, 1.0, 1.0]`).
#[must_use]
pub fn kelvin_to_linear_rgb(kelvin: f32) -> [f32; 3] {
    let t = clamp_finite(kelvin, 1000.0, 40_000.0, D65_KELVIN);
    let mut rel = [0.0_f32; 3];
    for (slot, &lambda) in rel.iter_mut().zip(&RGB_WAVELENGTHS_NM) {
        let ref_denom = (PLANCK_C2_NM_K / (lambda * D65_KELVIN)).exp() - 1.0;
        let cur_denom = ((PLANCK_C2_NM_K / (lambda * t)).min(80.0)).exp() - 1.0;
        *slot = if cur_denom > 1e-12 {
            ref_denom / cur_denom
        } else {
            1.0
        };
    }
    let peak = rel[0].max(rel[1]).max(rel[2]).max(1e-12);
    [
        (rel[0] / peak).clamp(0.0, 1.0),
        (rel[1] / peak).clamp(0.0, 1.0),
        (rel[2] / peak).clamp(0.0, 1.0),
    ]
}

/// Deterministically evaluated, physically coupled environment output produced from a
/// [`WeatherState`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EvaluatedEnvironment {
    /// Unit vector pointing *towards* the sun in world space (`+X` East, `+Y` Up, `+Z` South).
    pub sun_direction: Vec3,
    /// Solar elevation angle above the horizon in radians (`-FRAC_PI_2..=FRAC_PI_2`).
    pub solar_elevation_rad: f32,
    /// Solar compass azimuth in radians (`0.0..TAU`: `0` North `-Z`, `π/2` East `+X`, `π` South
    /// `+Z`, `3π/2` West `-X`).
    pub solar_azimuth_rad: f32,
    /// Correlated color temperature of direct sunlight in Kelvin (`1850..=6400 K`).
    pub sun_kelvin: f32,
    /// **Linear** RGB direct solar radiance tint derived from [`Self::sun_kelvin`].
    pub sun_color: [f32; 3],
    /// Direct solar illuminance multiplier (`0.0` at night).
    pub sun_intensity: f32,
    /// Unit vector pointing *towards* the moon in world space.
    pub lunar_direction: Vec3,
    /// **Linear** RGB lunar fill tint (`~8600 K` cool silver-blue).
    pub lunar_color: [f32; 3],
    /// Direct lunar illuminance multiplier (`0.0` during daytime, active at night).
    pub lunar_intensity: f32,
    /// Unified primary shadow-casting [`DirectionalLight`] (sun by day, moon at night, smoothly
    /// passing through `0.0` intensity across civil twilight with zero discontinuity).
    pub directional_light: DirectionalLight,
    /// Coupled uniform ambient fill light.
    pub ambient_light: AmbientLight,
    /// Coupled two-color sky/ground [`HemisphereLight`].
    pub hemisphere_light: HemisphereLight,
    /// Coupled **linear** RGB background clear color.
    pub background: [f32; 3],
    /// Coupled analytical Rayleigh + Mie [`AtmosphereConfig`].
    pub atmosphere: AtmosphereConfig,
    /// Coupled linear distance [`Fog`].
    pub fog: Fog,
    /// Coupled procedural world-space [`SurfaceWeathering`] (mirror-dark rain puddles when wet,
    /// crisp alpine snow accumulation on upward ledges during snow/blizzard).
    pub surface_weathering: SurfaceWeathering,
    /// Surface wetness / puddle saturation in `0.0..=1.0` applied to porous materials.
    pub surface_wetness: f32,
    /// Alpine snow accumulation factor in `0.0..=1.0`.
    pub snow_accumulation: f32,
    /// Effective sky cloud coverage fraction in `0.0..=1.0`.
    pub cloud_coverage: f32,
    /// Effective optical cloud extinction density multiplier (`0.0..=4.0`).
    pub cloud_density: f32,
    /// Falling liquid rain streak & puddle-ripple intensity (`0.0` when dry or snowing).
    pub rain_intensity: f32,
    /// Horizontal wind slant applied to falling rain streaks (`-0.65..=0.65`).
    pub rain_wind_slant: f32,
    /// Horizontal wind speed in metres per second (`>= 0.0`).
    pub wind_speed: f32,
    /// Unit horizontal world-space wind travel direction (`y == 0.0`).
    pub wind_direction: Vec3,
    /// Qualitative solar and weather lighting phase.
    pub lighting_phase: LightingPhase,
    /// Global GPU vertex-shader foliage [`WindConfig`] (`--features foliage-wind`).
    #[cfg(feature = "foliage-wind")]
    pub wind: WindConfig,
    /// Procedural volumetric cloud deck configuration (`--features volumetric-clouds`).
    #[cfg(feature = "volumetric-clouds")]
    pub volumetric_clouds: VolumetricCloudConfig,
    /// 3D froxel volumetric fog configuration (`--features volumetric-fog`).
    #[cfg(feature = "volumetric-fog")]
    pub volumetric_fog: VolumetricFogConfig,
    /// Single-pass HDR rain streaks & dynamic puddle ripples (`--features weather-rain`).
    #[cfg(feature = "weather-rain")]
    pub rain: RainConfig,
}

impl EvaluatedEnvironment {
    /// Evaluates a [`WeatherState`] into a complete [`EvaluatedEnvironment`].
    #[must_use]
    pub fn from_state(raw: &WeatherState) -> Self {
        let s = raw.sanitized();

        // 1. Spherical solar & lunar astronomy at equinox (`H = 0` at 12:00, `-π/2` at 06:00 East,
        //    `+π/2` at 18:00 West).
        let hour_angle = ((s.time_of_day_hours - 12.0) / 12.0) * PI;
        let (sin_h, cos_h) = hour_angle.sin_cos();
        let (sin_lat, cos_lat) = s.latitude_rad.sin_cos();
        let sun_direction =
            Vec3::new(-sin_h, cos_h * cos_lat, cos_h * sin_lat).normalize_or(Vec3::Y);
        let sin_elev = sun_direction.y.clamp(-1.0, 1.0);
        let solar_elevation_rad = sin_elev.asin();
        let solar_azimuth_rad = sun_direction.x.atan2(-sun_direction.z).rem_euclid(TAU);

        let (ms, mc) = 0.38_f32.sin_cos();
        let lunar_direction = Vec3::new(
            -sun_direction.x * mc - sun_direction.z * ms,
            (-sun_direction.y).max(0.24),
            sun_direction.x * ms - sun_direction.z * mc,
        )
        .normalize_or(Vec3::Y);

        // 2. Smooth Planckian solar color temperature & direct sun/moon radiometry.
        let horizon_t = smoothstep(-0.08, 0.58, sin_elev);
        let clear_kelvin = 1850.0 + (5780.0 - 1850.0) * horizon_t;
        let day_vis = smoothstep(-0.06, 0.08, sin_elev);
        let overcast_shift = s.cloud_coverage * 0.42 * day_vis;
        let sun_kelvin = clear_kelvin + (6350.0 - clear_kelvin) * overcast_shift;
        let sun_color = kelvin_to_linear_rgb(sun_kelvin);

        let airmass_transmittance = 0.78 + 0.22 * smoothstep(0.0, 0.50, sin_elev);
        let cloud_transmittance =
            (1.0 - 0.72 * s.cloud_coverage * s.cloud_coverage - 0.14 * s.precipitation)
                .clamp(0.16, 1.0);
        let sun_intensity = 2.65 * day_vis * airmass_transmittance * cloud_transmittance;

        // Civil-twilight deadband (`sin_elev` in `-0.14 .. -0.06`) guarantees both direct sun and
        // direct moon pass smoothly through `0.0` intensity before switching shadow direction.
        let night_factor = smoothstep(-0.14, -0.30, sin_elev);
        let lunar_color = kelvin_to_linear_rgb(8600.0);
        let lunar_intensity = 0.58 * night_factor * (1.0 - 0.65 * s.cloud_coverage);

        let directional_light = if sin_elev >= -0.14 {
            let mut l = DirectionalLight::new(sun_direction, sun_intensity).with_csm(3, 58.0);
            l.color = sun_color;
            l.cast_shadow = sun_intensity > 1e-3;
            l
        } else {
            let mut l = DirectionalLight::new(lunar_direction, lunar_intensity).with_csm(3, 58.0);
            l.color = lunar_color;
            l.cast_shadow = lunar_intensity > 1e-3;
            l
        };

        // 3. Precipitation, wetness, rain streaks, and snowpack SurfaceWeathering.
        let snow_accumulation = s.snow_factor;
        let liquid_fraction = 1.0 - smoothstep(0.15, 0.80, snow_accumulation);
        let liquid_precip = (s.precipitation * liquid_fraction).clamp(0.0, 1.0);
        let mist_dew = smoothstep(0.018, 0.042, s.fog_density) * 0.16 * liquid_fraction;
        let surface_wetness =
            ((liquid_precip * 1.04).max(mist_dew) * liquid_fraction).clamp(0.0, 1.0);

        let rain_intensity = smoothstep(0.08, 0.95, liquid_precip) * 1.25;
        let (wind_sin, wind_cos) = s.wind_direction_rad.sin_cos();
        let wind_direction = Vec3::new(wind_cos, 0.0, wind_sin).normalize_or(Vec3::X);
        let rain_wind_slant = (wind_cos * (s.wind_speed / 28.0)).clamp(-0.65, 0.65);

        let puddle_amount = smoothstep(0.18, 0.95, surface_wetness) * 0.54;
        let total_weather_amount = snow_accumulation.max(puddle_amount);
        let snow_blend = if total_weather_amount > 1e-5 {
            (snow_accumulation / (snow_accumulation + puddle_amount * 0.65)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let surface_weathering = SurfaceWeathering {
            color: mix_rgb([0.042, 0.048, 0.062], [0.92, 0.95, 1.0], snow_blend),
            amount: total_weather_amount,
            roughness: lerp(0.06, 0.82, snow_blend),
            slope_min: lerp(0.70, 0.28, snow_blend),
            slope_sharpness: lerp(0.16, 0.21, snow_blend),
            height_min: 0.0,
            height_fade: 0.0,
            noise_scale: lerp(1.6, 2.2, snow_blend),
            noise_strength: lerp(0.62, 0.42, snow_blend),
            cavity_bias: lerp(0.65, 0.30, snow_blend),
        };

        // 4. Rayleigh + Mie atmosphere, sky/ground hemisphere fill, ambient, and distance fog.
        let day_sky = smoothstep(-0.12, 0.06, sin_elev);
        let low_sun = (1.0 - smoothstep(0.02, 0.46, sin_elev)) * day_sky;
        let storm_weight = (s.cloud_coverage * 0.65 + s.precipitation * 0.35).clamp(0.0, 1.0);
        let blizzard_weight = (storm_weight * snow_accumulation).clamp(0.0, 1.0);
        let storm_dim = (1.0 - 0.72 * s.cloud_coverage * s.cloud_coverage - 0.12 * s.precipitation)
            .clamp(0.18, 1.0);

        let dry_ground = [
            0.13 * (1.0 - 0.45 * surface_wetness),
            0.11 * (1.0 - 0.42 * surface_wetness),
            0.09 * (1.0 - 0.35 * surface_wetness),
        ];
        let ground_albedo = mix_rgb(dry_ground, [0.62, 0.66, 0.74], snow_accumulation);

        let atmosphere = AtmosphereConfig::daylight()
            .with_turbidity(2.2 + 2.4 * low_sun + 5.2 * s.cloud_coverage + 3.8 * s.precipitation)
            .with_rayleigh((1.0 + 0.42 * low_sun - 0.35 * s.cloud_coverage).max(0.25))
            .with_mie_coefficient(
                (0.0042 + 0.0065 * low_sun + 0.22 * s.fog_density).clamp(0.003, 0.036),
            )
            .with_mie_directional_g(
                (0.78 + 0.06 * low_sun - 0.12 * s.cloud_coverage).clamp(0.55, 0.92),
            )
            .with_ground_albedo(ground_albedo)
            .with_sun_intensity(23.0 * day_sky * storm_dim)
            .with_exposure(lerp(1.85, 0.70, day_sky));

        let clear_day_sky = mix_rgb([0.36, 0.56, 0.88], [0.92, 0.52, 0.28], low_sun);
        let storm_day_sky = mix_rgb([0.18, 0.24, 0.34], [0.38, 0.48, 0.64], blizzard_weight);
        let day_hemi_sky = mix_rgb(clear_day_sky, storm_day_sky, storm_weight);
        let night_hemi_sky = [0.08, 0.13, 0.25];
        let hemi_sky = mix_rgb(night_hemi_sky, day_hemi_sky, day_sky);

        let day_ground = mix_rgb(
            mix_rgb([0.20, 0.15, 0.11], [0.08, 0.10, 0.14], surface_wetness),
            [0.52, 0.58, 0.66],
            snow_accumulation,
        );
        let hemi_ground = mix_rgb([0.03, 0.04, 0.07], day_ground, day_sky);
        let hemi_intensity = lerp(
            0.28,
            0.34 + 0.12 * storm_weight + 0.08 * blizzard_weight,
            day_sky,
        );
        let hemisphere_light = HemisphereLight::from_linear(hemi_sky, hemi_ground, hemi_intensity);

        let amb_color = mix_rgb([0.09, 0.14, 0.26], hemi_sky, day_sky);
        let amb_intensity = lerp(
            0.16,
            0.16 + 0.08 * storm_weight + 0.06 * blizzard_weight,
            day_sky,
        );
        let ambient_light = AmbientLight {
            color: amb_color,
            intensity: amb_intensity,
        };

        let clear_fog_tint = mix_rgb([0.48, 0.64, 0.86], [0.94, 0.58, 0.36], low_sun);
        let storm_fog_tint = mix_rgb([0.10, 0.14, 0.21], [0.36, 0.46, 0.60], blizzard_weight);
        let day_fog_color = mix_rgb(clear_fog_tint, storm_fog_tint, storm_weight);
        let fog_color = mix_rgb([0.014, 0.022, 0.042], day_fog_color, day_sky);
        let background = fog_color.map(|c| c * 0.65);

        let eff_fog =
            (s.fog_density + 0.008 * s.precipitation + 0.010 * snow_accumulation * s.precipitation)
                .clamp(0.001, 0.25);
        let fog_far = (2.25 / eff_fog).clamp(44.0, 240.0);
        let fog_near = (fog_far * 0.30).clamp(13.5, 56.0);
        let fog = Fog::from_linear(fog_color, fog_near, fog_far);

        let cloud_coverage = s.cloud_coverage;
        let cloud_density =
            (0.65 + 1.35 * s.cloud_coverage + 0.45 * s.precipitation).clamp(0.0, 4.0);
        let lighting_phase = classify_phase(
            solar_elevation_rad,
            s.time_of_day_hours,
            s.cloud_coverage,
            s.precipitation,
        );

        #[cfg(feature = "foliage-wind")]
        let wind = WindConfig::new()
            .with_direction(wind_direction)
            .with_strength((s.wind_speed * 0.032).clamp(0.0, 0.95))
            .with_gust_speed(1.4 + s.wind_speed * 0.22)
            .with_gust_frequency(0.28 + (s.wind_speed * 0.012).min(0.45))
            .with_turbulence((0.25 + s.wind_speed * 0.045).clamp(0.0, 1.75));

        #[cfg(feature = "volumetric-clouds")]
        let volumetric_clouds = {
            let bottom = 1450.0 - 450.0 * s.precipitation;
            VolumetricCloudConfig::new()
                .with_enabled(cloud_coverage > 0.01)
                .with_coverage(cloud_coverage)
                .with_density(cloud_density)
                .with_altitude_bottom(bottom)
                .with_altitude_top(bottom + 2400.0 + 600.0 * s.precipitation)
                .with_wind_speed(s.wind_speed * 1.4)
                .with_wind_direction(Vec2::new(wind_direction.x, wind_direction.z))
                .with_silver_lining(1.15 * (1.0 - 0.45 * s.precipitation))
                .with_ambient_scale(
                    (1.05 - 0.35 * s.precipitation + 0.25 * snow_accumulation).clamp(0.35, 2.0),
                )
                .with_shadow_strength((cloud_coverage * 0.88 * day_sky).clamp(0.0, 0.92))
                .with_shadow_extent(160.0)
                .with_surface_shadow((cloud_coverage * 0.46 * day_sky).clamp(0.0, 0.55))
        };

        #[cfg(feature = "volumetric-fog")]
        let volumetric_fog = {
            let froxel_density = (s.fog_density * 0.52 + 0.004 * s.precipitation).clamp(0.0, 0.024);
            let day_scatter_albedo = mix_rgb(
                mix_rgb([0.84, 0.90, 0.98], [1.0, 0.82, 0.64], low_sun),
                mix_rgb([0.52, 0.60, 0.72], [0.76, 0.84, 0.96], blizzard_weight),
                storm_weight,
            );
            let froxel_albedo = mix_rgb([0.34, 0.45, 0.68], day_scatter_albedo, day_sky);
            VolumetricFogConfig::new()
                .with_enabled(froxel_density > 0.0012)
                .with_density(froxel_density)
                .with_albedo(froxel_albedo)
                .with_anisotropy((0.60 - 0.22 * s.cloud_coverage).clamp(0.15, 0.75))
                .with_height_falloff(0.22)
                .with_base_height(-0.2)
                .with_max_distance(56.0)
                .with_sun_scatter(1.15 * day_sky + 0.45 * night_factor)
                .with_light_scatter(1.25)
                .with_ambient_scatter(0.14 + 0.14 * blizzard_weight)
        };

        #[cfg(feature = "weather-rain")]
        let rain = RainConfig::new()
            .with_enabled(rain_intensity > 0.01)
            .with_intensity(rain_intensity)
            .with_wind_slant(rain_wind_slant)
            .with_ripple_speed(0.85 + 0.55 * s.precipitation)
            .with_wetness(surface_wetness)
            .with_streak_opacity((0.36 + 0.52 * s.precipitation).clamp(0.0, 1.0));

        Self {
            sun_direction,
            solar_elevation_rad,
            solar_azimuth_rad,
            sun_kelvin,
            sun_color,
            sun_intensity,
            lunar_direction,
            lunar_color,
            lunar_intensity,
            directional_light,
            ambient_light,
            hemisphere_light,
            background,
            atmosphere,
            fog,
            surface_weathering,
            surface_wetness,
            snow_accumulation,
            cloud_coverage,
            cloud_density,
            rain_intensity,
            rain_wind_slant,
            wind_speed: s.wind_speed,
            wind_direction,
            lighting_phase,
            #[cfg(feature = "foliage-wind")]
            wind,
            #[cfg(feature = "volumetric-clouds")]
            volumetric_clouds,
            #[cfg(feature = "volumetric-fog")]
            volumetric_fog,
            #[cfg(feature = "weather-rain")]
            rain,
        }
    }

    /// Applies this evaluated environment to `scene` in place (zero heap allocations): updates
    /// background, sun/moon directional light, ambient & hemisphere lights, Rayleigh/Mie
    /// atmosphere, distance fog, optional foliage wind / volumetric clouds / froxel fog, and
    /// propagates [`Self::surface_wetness`] and [`Self::surface_weathering`] onto opaque
    /// non-emissive PBR materials.
    pub fn apply_to_scene(&self, scene: &mut Scene) {
        scene.background = self.background;
        scene.ambient_light = self.ambient_light;
        scene.hemisphere_light = Some(self.hemisphere_light);
        scene.directional_light = self.directional_light;
        scene.fog = Some(self.fog);
        scene.atmosphere = Some(self.atmosphere);
        scene.studio_fill_intensity = 0.0;

        #[cfg(feature = "foliage-wind")]
        {
            scene.wind = self.wind;
        }
        #[cfg(feature = "volumetric-clouds")]
        {
            scene.set_volumetric_clouds(Some(self.volumetric_clouds));
        }
        #[cfg(feature = "volumetric-fog")]
        {
            scene.set_volumetric_fog(Some(self.volumetric_fog));
        }

        let active_weathering = self
            .surface_weathering
            .is_active()
            .then_some(self.surface_weathering);
        scene.apply_weather_to_materials(self.surface_wetness, active_weathering);
    }

    /// Applies [`Self::surface_wetness`] and [`Self::surface_weathering`] to an opaque,
    /// non-emissive [`StandardMaterial`] (leaving glowing emitters and translucent/refractive
    /// glass untouched).
    pub fn apply_to_material(&self, material: &mut StandardMaterial) {
        if material.emissive > 0.01 || material.is_transparent() || material.is_transmissive() {
            return;
        }
        material.wetness = self.surface_wetness;
        material.weathering = if self.surface_weathering.is_active() {
            Some(self.surface_weathering)
        } else {
            None
        };
    }
}

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

fn classify_phase(
    elevation_rad: f32,
    hours: f32,
    cloud_coverage: f32,
    precipitation: f32,
) -> LightingPhase {
    let deg = elevation_rad.to_degrees();
    if deg < -6.0 {
        LightingPhase::Night
    } else if deg < 0.0 {
        LightingPhase::Twilight
    } else if cloud_coverage >= 0.78 && precipitation >= 0.45 {
        LightingPhase::OvercastStorm
    } else if deg < 14.0 && hours < 12.0 {
        LightingPhase::Dawn
    } else if deg < 16.0 && hours >= 12.0 {
        LightingPhase::GoldenHour
    } else {
        LightingPhase::Daylight
    }
}
