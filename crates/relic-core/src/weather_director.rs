//! Unified, physically-coupled dynamic Time-of-Day & Weather Director
//! ([`WorldEnvironmentDirector`], [`WeatherState`], [`WeatherPreset`], [`EvaluatedEnvironment`]).
//!
//! Evaluates a compact 8-parameter [`WeatherState`] into a coherent, deterministic
//! [`EvaluatedEnvironment`] driving solar/lunar spherical astronomy, Planckian blackbody Kelvin
//! direct lighting, Rayleigh + Mie [`crate::AtmosphereConfig`], distance & froxel volumetric fog,
//! volumetric clouds, rain streaks, world-space [`crate::SurfaceWeathering`] (rain-puddle
//! darkening vs. alpine snow accumulation), and foliage wind — with critically-damped transitions
//! that rest at `is_settled() == true` (`0%` GPU idle) once paused and converged.

use std::f32::consts::{FRAC_PI_2, TAU};

mod eval;
#[cfg(test)]
mod tests;

pub use eval::{EvaluatedEnvironment, kelvin_to_linear_rgb};

/// Default temperate alpine observer latitude in radians (`~35.5° N`).
pub const DEFAULT_WEATHER_LATITUDE_RAD: f32 = 0.62;

/// Default critically-damped transition spring stiffness (`ω = 6 rad/s`, settling in `~1.4 s`).
pub const DEFAULT_WEATHER_STIFFNESS: f32 = 36.0;

const HOURS_PER_DAY: f32 = 24.0;
const MAX_STEP_DT: f32 = 10.0;
const MAX_SUBSTEP_DT: f32 = 1.0 / 240.0;
const SETTLE_EPS: f32 = 1e-4;

/// Curated meteorological and time-of-day presets for [`WeatherState::from_preset`] and
/// [`WorldEnvironmentDirector::from_preset`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum WeatherPreset {
    /// Cool misty alpine sunrise (`06:27`, low rosy-gold sun breaking through valley mist).
    DawnMist,
    /// Warm low-angle golden hour (`17:18`, rich amber sunlight and long colonnade shadows).
    #[default]
    GoldenHour,
    /// Crisp high-sun clear alpine midday (`12:12`, deep Rayleigh-blue sky and sharp shadows).
    ClearNoon,
    /// Heavy overcast monsoon downpour (`14:48`, brooding storm deck, driving rain, wet stone).
    MonsoonStorm,
    /// Freezing alpine whiteout (`15:24`, snow-capped stonework, gale wind, dense ice haze).
    AlpineBlizzard,
    /// Crisp clear midnight under cold silver-blue lunar fill light (`00:30`).
    StarlitNight,
}

impl WeatherPreset {
    /// All six presets in canonical showcase display order.
    pub const ALL: [Self; 6] = [
        Self::DawnMist,
        Self::GoldenHour,
        Self::ClearNoon,
        Self::MonsoonStorm,
        Self::AlpineBlizzard,
        Self::StarlitNight,
    ];

    /// Human-readable display label for menus and readouts.
    #[inline]
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::DawnMist => "Dawn Mist",
            Self::GoldenHour => "Golden Hour",
            Self::ClearNoon => "Clear Noon",
            Self::MonsoonStorm => "Monsoon Storm",
            Self::AlpineBlizzard => "Alpine Blizzard",
            Self::StarlitNight => "Starlit Night",
        }
    }

    /// Position of this preset in [`Self::ALL`] (`0..6`).
    #[inline]
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::DawnMist => 0,
            Self::GoldenHour => 1,
            Self::ClearNoon => 2,
            Self::MonsoonStorm => 3,
            Self::AlpineBlizzard => 4,
            Self::StarlitNight => 5,
        }
    }

    /// Looks up a preset by its index in [`Self::ALL`].
    #[inline]
    #[must_use]
    pub const fn from_index(index: usize) -> Option<Self> {
        match index {
            0 => Some(Self::DawnMist),
            1 => Some(Self::GoldenHour),
            2 => Some(Self::ClearNoon),
            3 => Some(Self::MonsoonStorm),
            4 => Some(Self::AlpineBlizzard),
            5 => Some(Self::StarlitNight),
            _ => None,
        }
    }
}

/// Qualitative solar / meteorological lighting phase reported by [`EvaluatedEnvironment`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LightingPhase {
    /// Sun below civil twilight (`< -6°`), illuminated by lunar and starlight fill.
    Night,
    /// Civil twilight (`-6° .. 0°`), pre-sunrise or post-sunset horizon glow.
    Twilight,
    /// Low morning sun (`0° .. 14°` before solar noon).
    Dawn,
    /// Low evening sun (`0° .. 16°` after solar noon).
    GoldenHour,
    /// High daytime sun with clear to partly cloudy skies.
    Daylight,
    /// Heavy overcast storm or blizzard canopy diffusing daytime sunlight.
    OvercastStorm,
}

impl LightingPhase {
    /// Concise display label for UI readouts.
    #[inline]
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Night => "Starlit Night",
            Self::Twilight => "Civil Twilight",
            Self::Dawn => "Dawn",
            Self::GoldenHour => "Golden Hour",
            Self::Daylight => "Daylight",
            Self::OvercastStorm => "Overcast Storm",
        }
    }
}

/// Compact, GPU-free weather and time-of-day descriptor driving [`WorldEnvironmentDirector`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WeatherState {
    /// Local solar time in hours (`0.0..24.0`; `0.0` = midnight, `6.0` = dawn, `12.0` = noon,
    /// `18.0` = dusk).
    pub time_of_day_hours: f32,
    /// Observer geographic latitude in radians (`-FRAC_PI_2..=FRAC_PI_2`).
    pub latitude_rad: f32,
    /// Sky cloud coverage fraction in `0.0..=1.0` (`0.0` = clear, `1.0` = overcast).
    pub cloud_coverage: f32,
    /// Precipitation rate in `0.0..=1.0` (`0.0` = dry, `1.0` = intense downpour/snowfall).
    pub precipitation: f32,
    /// Frozen precipitation and snowpack accumulation factor in `0.0..=1.0` (`0.0` = liquid rain
    /// & puddles, `1.0` = dry alpine snow accumulation).
    pub snow_factor: f32,
    /// Base participating-medium optical fog density per metre (`0.0..=0.25`).
    pub fog_density: f32,
    /// Horizontal wind speed in metres per second (`>= 0.0`).
    pub wind_speed: f32,
    /// Horizontal wind travel azimuth in radians (`0.0..TAU` in the world `XZ` plane).
    pub wind_direction_rad: f32,
}

impl Default for WeatherState {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl WeatherState {
    /// Default weather state ([`WeatherPreset::GoldenHour`]).
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self::from_preset(WeatherPreset::GoldenHour)
    }

    /// Constructs the canonical [`WeatherState`] for `preset`.
    #[inline]
    #[must_use]
    pub const fn from_preset(preset: WeatherPreset) -> Self {
        match preset {
            WeatherPreset::DawnMist => Self {
                time_of_day_hours: 6.45,
                latitude_rad: DEFAULT_WEATHER_LATITUDE_RAD,
                cloud_coverage: 0.34,
                precipitation: 0.05,
                snow_factor: 0.0,
                fog_density: 0.026,
                wind_speed: 3.2,
                wind_direction_rad: 0.45,
            },
            WeatherPreset::GoldenHour => Self {
                time_of_day_hours: 17.30,
                latitude_rad: DEFAULT_WEATHER_LATITUDE_RAD,
                cloud_coverage: 0.42,
                precipitation: 0.0,
                snow_factor: 0.0,
                fog_density: 0.0045,
                wind_speed: 5.5,
                wind_direction_rad: 0.85,
            },
            WeatherPreset::ClearNoon => Self {
                time_of_day_hours: 12.20,
                latitude_rad: DEFAULT_WEATHER_LATITUDE_RAD,
                cloud_coverage: 0.16,
                precipitation: 0.0,
                snow_factor: 0.0,
                fog_density: 0.002,
                wind_speed: 4.0,
                wind_direction_rad: 0.60,
            },
            WeatherPreset::MonsoonStorm => Self {
                time_of_day_hours: 14.80,
                latitude_rad: DEFAULT_WEATHER_LATITUDE_RAD,
                cloud_coverage: 0.94,
                precipitation: 0.92,
                snow_factor: 0.0,
                fog_density: 0.022,
                wind_speed: 16.5,
                wind_direction_rad: 0.35,
            },
            WeatherPreset::AlpineBlizzard => Self {
                time_of_day_hours: 15.40,
                latitude_rad: DEFAULT_WEATHER_LATITUDE_RAD,
                cloud_coverage: 0.90,
                precipitation: 0.88,
                snow_factor: 0.95,
                fog_density: 0.032,
                wind_speed: 24.0,
                wind_direction_rad: 2.65,
            },
            WeatherPreset::StarlitNight => Self {
                time_of_day_hours: 0.50,
                latitude_rad: DEFAULT_WEATHER_LATITUDE_RAD,
                cloud_coverage: 0.12,
                precipitation: 0.0,
                snow_factor: 0.0,
                fog_density: 0.006,
                wind_speed: 2.2,
                wind_direction_rad: 1.10,
            },
        }
    }

    /// Sets local solar time in hours (`0.0..24.0`, wrapped modulo `24.0` on evaluation).
    #[inline]
    #[must_use]
    pub const fn with_time_of_day_hours(mut self, hours: f32) -> Self {
        self.time_of_day_hours = hours;
        self
    }

    /// Sets observer geographic latitude in radians (`-FRAC_PI_2..=FRAC_PI_2`).
    #[inline]
    #[must_use]
    pub const fn with_latitude_rad(mut self, latitude_rad: f32) -> Self {
        self.latitude_rad = latitude_rad;
        self
    }

    /// Sets observer geographic latitude in degrees (`-90.0..=90.0`).
    #[inline]
    #[must_use]
    pub fn with_latitude_deg(mut self, latitude_deg: f32) -> Self {
        self.latitude_rad = latitude_deg.to_radians();
        self
    }

    /// Sets sky cloud coverage fraction (`0.0..=1.0`).
    #[inline]
    #[must_use]
    pub const fn with_cloud_coverage(mut self, cloud_coverage: f32) -> Self {
        self.cloud_coverage = cloud_coverage;
        self
    }

    /// Sets precipitation intensity (`0.0..=1.0`).
    #[inline]
    #[must_use]
    pub const fn with_precipitation(mut self, precipitation: f32) -> Self {
        self.precipitation = precipitation;
        self
    }

    /// Sets snow accumulation / freezing precipitation factor (`0.0..=1.0`).
    #[inline]
    #[must_use]
    pub const fn with_snow_factor(mut self, snow_factor: f32) -> Self {
        self.snow_factor = snow_factor;
        self
    }

    /// Sets base participating-medium optical fog density (`0.0..=0.25`).
    #[inline]
    #[must_use]
    pub const fn with_fog_density(mut self, fog_density: f32) -> Self {
        self.fog_density = fog_density;
        self
    }

    /// Sets horizontal wind speed in metres per second (`>= 0.0`).
    #[inline]
    #[must_use]
    pub const fn with_wind_speed(mut self, wind_speed: f32) -> Self {
        self.wind_speed = wind_speed;
        self
    }

    /// Sets horizontal wind travel direction in radians (`0.0..TAU`).
    #[inline]
    #[must_use]
    pub const fn with_wind_direction_rad(mut self, wind_direction_rad: f32) -> Self {
        self.wind_direction_rad = wind_direction_rad;
        self
    }

    /// Returns a finite, physically clamped copy with cyclic fields wrapped into `[0, 24)` and
    /// `[0, 2π)`.
    #[inline]
    #[must_use]
    pub fn sanitized(&self) -> Self {
        let time_of_day_hours = if self.time_of_day_hours.is_finite() {
            canonical_zero(self.time_of_day_hours.rem_euclid(HOURS_PER_DAY))
        } else {
            12.0
        };
        let wind_direction_rad = if self.wind_direction_rad.is_finite() {
            canonical_zero(self.wind_direction_rad.rem_euclid(TAU))
        } else {
            0.0
        };
        Self {
            time_of_day_hours,
            latitude_rad: clamp_finite(
                self.latitude_rad,
                -FRAC_PI_2,
                FRAC_PI_2,
                DEFAULT_WEATHER_LATITUDE_RAD,
            ),
            cloud_coverage: clamp_finite(self.cloud_coverage, 0.0, 1.0, 0.35),
            precipitation: clamp_finite(self.precipitation, 0.0, 1.0, 0.0),
            snow_factor: clamp_finite(self.snow_factor, 0.0, 1.0, 0.0),
            fog_density: clamp_finite(self.fog_density, 0.0, 0.25, 0.01),
            wind_speed: clamp_finite(self.wind_speed, 0.0, 80.0, 4.0),
            wind_direction_rad,
        }
    }

    /// Deterministically evaluates all coupled lighting, atmospheric, volumetric, and surface
    /// weathering parameters for this state.
    #[inline]
    #[must_use]
    pub fn evaluate(&self) -> EvaluatedEnvironment {
        EvaluatedEnvironment::from_state(self)
    }

    fn to_channels(self) -> [f32; 8] {
        [
            self.time_of_day_hours,
            self.latitude_rad,
            self.cloud_coverage,
            self.precipitation,
            self.snow_factor,
            self.fog_density,
            self.wind_speed,
            self.wind_direction_rad,
        ]
    }

    fn from_channels(ch: [f32; 8]) -> Self {
        Self {
            time_of_day_hours: ch[0],
            latitude_rad: ch[1],
            cloud_coverage: ch[2],
            precipitation: ch[3],
            snow_factor: ch[4],
            fog_density: ch[5],
            wind_speed: ch[6],
            wind_direction_rad: ch[7],
        }
        .sanitized()
    }
}

/// Deterministic controller that smoothly transitions between target [`WeatherState`]s with
/// critically-damped second-order springs (wrapping cyclic hours and wind azimuths along shortest
/// arcs) and optional live day/night time-of-day cycling.
#[derive(Clone, Debug, PartialEq)]
pub struct WorldEnvironmentDirector {
    current: WeatherState,
    target: WeatherState,
    velocity: [f32; 8],
    stiffness: f32,
    time_scale: f32,
    evaluated: EvaluatedEnvironment,
}

impl Default for WorldEnvironmentDirector {
    #[inline]
    fn default() -> Self {
        Self::from_preset(WeatherPreset::GoldenHour)
    }
}

impl WorldEnvironmentDirector {
    /// Creates a settled director initialized at `initial` with [`DEFAULT_WEATHER_STIFFNESS`] and
    /// `time_scale = 0.0` (paused; [`Self::is_settled`] is immediately `true`).
    #[must_use]
    pub fn new(initial: WeatherState) -> Self {
        let clean = initial.sanitized();
        let evaluated = EvaluatedEnvironment::from_state(&clean);
        Self {
            current: clean,
            target: clean,
            velocity: [0.0; 8],
            stiffness: DEFAULT_WEATHER_STIFFNESS,
            time_scale: 0.0,
            evaluated,
        }
    }

    /// Creates a settled director initialized from `preset`.
    #[inline]
    #[must_use]
    pub fn from_preset(preset: WeatherPreset) -> Self {
        Self::new(WeatherState::from_preset(preset))
    }

    /// Sets the critically-damped transition spring stiffness (`> 0.0`, default
    /// [`DEFAULT_WEATHER_STIFFNESS`]).
    #[inline]
    #[must_use]
    pub fn with_stiffness(mut self, stiffness: f32) -> Self {
        if stiffness.is_finite() && stiffness > 0.05 {
            self.stiffness = stiffness.min(1000.0);
        }
        self
    }

    /// Sets the live day/night cycling rate in solar hours per real second (`0.0` = paused).
    #[inline]
    #[must_use]
    pub fn with_time_scale(mut self, hours_per_second: f32) -> Self {
        self.set_time_scale(hours_per_second);
        self
    }

    /// Updates the live day/night cycling rate in solar hours per real second (`0.0` pauses
    /// automatic cycling so [`Self::is_settled`] can reach `true`).
    #[inline]
    pub fn set_time_scale(&mut self, hours_per_second: f32) {
        self.time_scale = if hours_per_second.is_finite() {
            canonical_zero(hours_per_second.clamp(-24.0, 24.0))
        } else {
            0.0
        };
    }

    /// Current automatic time-of-day rate in solar hours per second (`0.0` when paused).
    #[inline]
    #[must_use]
    pub const fn time_scale(&self) -> f32 {
        self.time_scale
    }

    /// Critically-damped spring stiffness used for [`WeatherState`] transitions.
    #[inline]
    #[must_use]
    pub const fn stiffness(&self) -> f32 {
        self.stiffness
    }

    /// Sets a new target [`WeatherState`] to transition toward smoothly on subsequent
    /// [`Self::step`] calls.
    pub fn set_target(&mut self, target: WeatherState) {
        self.target = target.sanitized();
    }

    /// Transitions smoothly toward `preset` via critically-damped spring integration.
    #[inline]
    pub fn set_preset(&mut self, preset: WeatherPreset) {
        self.set_target(WeatherState::from_preset(preset));
    }

    /// Immediately jumps both `current` and `target` to `state`, zeroes spring velocities, and
    /// refreshes [`Self::evaluated`].
    pub fn snap_to(&mut self, state: WeatherState) {
        let clean = state.sanitized();
        self.current = clean;
        self.target = clean;
        self.velocity = [0.0; 8];
        self.evaluated = EvaluatedEnvironment::from_state(&clean);
    }

    /// Immediately jumps both `current` and `target` to `preset` with zero velocity.
    #[inline]
    pub fn snap_to_preset(&mut self, preset: WeatherPreset) {
        self.snap_to(WeatherState::from_preset(preset));
    }

    /// Instantaneous interpolated [`WeatherState`].
    #[inline]
    #[must_use]
    pub const fn current(&self) -> &WeatherState {
        &self.current
    }

    /// Target [`WeatherState`] toward which the director is transitioning.
    #[inline]
    #[must_use]
    pub const fn target(&self) -> &WeatherState {
        &self.target
    }

    /// Cached [`EvaluatedEnvironment`] for [`Self::current`].
    #[inline]
    #[must_use]
    pub const fn evaluated(&self) -> &EvaluatedEnvironment {
        &self.evaluated
    }

    /// Returns a copy of the evaluated environment for [`Self::current`].
    #[inline]
    #[must_use]
    pub const fn evaluate(&self) -> EvaluatedEnvironment {
        self.evaluated
    }

    /// Returns `true` when automatic day/night cycling is paused (`time_scale == 0.0`) and all
    /// weather transition springs have converged to [`Self::target`], allowing hosts to rest at
    /// `0%` GPU idle.
    #[must_use]
    pub fn is_settled(&self) -> bool {
        self.time_scale.abs() <= f32::EPSILON && self.channels_settled()
    }

    /// Advances time-of-day cycling and critically-damped weather transitions by `dt` seconds
    /// (deterministically sub-stepped at `<= 1/240 s`), returning the updated
    /// [`EvaluatedEnvironment`].
    pub fn step(&mut self, dt: f32) -> &EvaluatedEnvironment {
        if !dt.is_finite() || dt <= 0.0 {
            return &self.evaluated;
        }
        let clamped_dt = dt.min(MAX_STEP_DT);
        let was_spring_settled = self.channels_settled();

        if self.time_scale.abs() > f32::EPSILON {
            let delta_hours = clamped_dt * self.time_scale;
            self.target.time_of_day_hours = canonical_zero(
                (self.target.time_of_day_hours + delta_hours).rem_euclid(HOURS_PER_DAY),
            );
            if was_spring_settled {
                self.current.time_of_day_hours = self.target.time_of_day_hours;
                self.evaluated = EvaluatedEnvironment::from_state(&self.current);
                return &self.evaluated;
            }
        } else if was_spring_settled {
            return &self.evaluated;
        }

        let steps = (clamped_dt / MAX_SUBSTEP_DT).ceil().max(1.0) as u32;
        let h = clamped_dt / steps as f32;
        let stiffness = self.stiffness;
        let damping = 2.0 * stiffness.sqrt();

        let mut cur = self.current.to_channels();
        let tgt = self.target.to_channels();

        for _ in 0..steps {
            for i in 0..8 {
                let err = channel_delta(i, cur[i], tgt[i]);
                let accel = err * stiffness - self.velocity[i] * damping;
                self.velocity[i] += accel * h;
                cur[i] += self.velocity[i] * h;
                if i == 0 {
                    cur[i] = cur[i].rem_euclid(HOURS_PER_DAY);
                } else if i == 7 {
                    cur[i] = cur[i].rem_euclid(TAU);
                }
            }
        }

        self.current = WeatherState::from_channels(cur);
        if self.channels_settled() {
            self.current = self.target;
            self.velocity = [0.0; 8];
        }
        self.evaluated = EvaluatedEnvironment::from_state(&self.current);
        &self.evaluated
    }

    fn channels_settled(&self) -> bool {
        let cur = self.current.to_channels();
        let tgt = self.target.to_channels();
        for i in 0..8 {
            let scale = if i == 0 {
                HOURS_PER_DAY * 0.25
            } else if i == 6 {
                10.0
            } else {
                1.0
            };
            if channel_delta(i, cur[i], tgt[i]).abs() > SETTLE_EPS * scale
                || self.velocity[i].abs() > SETTLE_EPS * scale
            {
                return false;
            }
        }
        true
    }
}

#[inline]
fn channel_delta(index: usize, from: f32, to: f32) -> f32 {
    match index {
        0 => shortest_cyclic_delta(from, to, HOURS_PER_DAY),
        7 => shortest_cyclic_delta(from, to, TAU),
        _ => to - from,
    }
}

#[inline]
fn shortest_cyclic_delta(from: f32, to: f32, period: f32) -> f32 {
    let half = period * 0.5;
    (to - from + half).rem_euclid(period) - half
}

#[inline]
fn clamp_finite(v: f32, lo: f32, hi: f32, fallback: f32) -> f32 {
    if v.is_finite() {
        canonical_zero(v.clamp(lo, hi))
    } else {
        fallback
    }
}

#[inline]
fn canonical_zero(v: f32) -> f32 {
    if v.to_bits() == (-0.0_f32).to_bits() {
        0.0
    } else {
        v
    }
}
