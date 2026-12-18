//! Opt-in GPU vertex-shader foliage wind configuration ([`WindConfig`]).
//!
//! Configured per [`crate::Scene`] via [`crate::Scene::with_wind`] and modulated per material via
//! [`crate::StandardMaterial::with_wind_sway`]. When the `foliage-wind` feature is enabled in
//! `relic-render`, vertices are displaced directly in the vertex shader (trunk sway + leaf flutter
//! + travelling world-space gusts, anchored at `local_pos.y <= 0.0`) with zero CPU animation cost.

use glam::Vec3;

/// Global wind field driving GPU vertex-shader foliage sway on materials with
/// [`crate::StandardMaterial::wind_sway`] `> 0.0`.
///
/// Default [`Self::strength`] is `0.0` (calm) so scenes opt in explicitly with
/// [`Self::with_strength`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WindConfig {
    /// World-space wind travel direction (normalized on GPU upload; default `(1.0, 0.0, 0.35)`).
    pub direction: Vec3,
    /// Overall wind sway amplitude in world units (`>= 0.0`, default `0.0` = calm).
    pub strength: f32,
    /// Speed at which travelling gust waves cross the scene in world units per second
    /// (`>= 0.0`, default `2.5`).
    pub gust_speed: f32,
    /// Spatial frequency of travelling gust waves in radians per world unit
    /// (`>= 0.0`, default `0.35`).
    pub gust_frequency: f32,
    /// High-frequency leaf flutter and cross-wind turbulence multiplier in `0.0..=2.0`
    /// (default `0.4`).
    pub turbulence: f32,
}

impl Default for WindConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl WindConfig {
    /// Creates a calm wind configuration (`strength = 0.0`) with sensible gust defaults.
    #[inline]
    pub const fn new() -> Self {
        Self {
            direction: Vec3::new(1.0, 0.0, 0.35),
            strength: 0.0,
            gust_speed: 2.5,
            gust_frequency: 0.35,
            turbulence: 0.4,
        }
    }

    /// Sets the world-space wind travel direction (falls back to `+X` if zero or non-finite).
    #[inline]
    #[must_use]
    pub fn with_direction(mut self, direction: Vec3) -> Self {
        self.direction = if direction.is_finite() {
            direction.normalize_or(Vec3::X)
        } else {
            Vec3::X
        };
        self
    }

    /// Sets the overall wind sway amplitude in world units (`>= 0.0`).
    #[inline]
    #[must_use]
    pub fn with_strength(mut self, strength: f32) -> Self {
        self.strength = if strength.is_finite() {
            strength.max(0.0)
        } else {
            0.0
        };
        self
    }

    /// Sets the travelling gust wave speed in world units per second (`>= 0.0`).
    #[inline]
    #[must_use]
    pub fn with_gust_speed(mut self, gust_speed: f32) -> Self {
        self.gust_speed = if gust_speed.is_finite() {
            gust_speed.max(0.0)
        } else {
            0.0
        };
        self
    }

    /// Sets the spatial frequency of travelling gust waves (`>= 0.0`).
    #[inline]
    #[must_use]
    pub fn with_gust_frequency(mut self, gust_frequency: f32) -> Self {
        self.gust_frequency = if gust_frequency.is_finite() {
            gust_frequency.max(0.0)
        } else {
            0.0
        };
        self
    }

    /// Sets the high-frequency leaf flutter / turbulence multiplier (`0.0..=2.0`).
    #[inline]
    #[must_use]
    pub fn with_turbulence(mut self, turbulence: f32) -> Self {
        self.turbulence = if turbulence.is_finite() {
            turbulence.clamp(0.0, 2.0)
        } else {
            0.0
        };
        self
    }

    /// Returns a unit horizontal/3D wind direction, falling back to `+X` if degenerate.
    #[inline]
    pub fn normalized_direction(&self) -> Vec3 {
        if self.direction.is_finite() {
            self.direction.normalize_or(Vec3::X)
        } else {
            Vec3::X
        }
    }
}

impl crate::Scene {
    /// Configures the global wind field driving GPU vertex-shader foliage sway.
    #[must_use]
    pub fn with_wind(mut self, wind: WindConfig) -> Self {
        self.wind = wind;
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wind_config_defaults_are_calm_and_builders_clamp() {
        let calm = WindConfig::default();
        assert_eq!(calm.strength, 0.0);
        assert!(calm.gust_speed > 0.0);
        assert!(calm.gust_frequency > 0.0);
        assert!(calm.turbulence > 0.0);

        let w = WindConfig::new()
            .with_direction(Vec3::new(3.0, 0.0, 4.0))
            .with_strength(-1.0)
            .with_gust_speed(f32::NAN)
            .with_gust_frequency(-0.5)
            .with_turbulence(9.0);
        assert!((w.direction.length() - 1.0).abs() < 1e-6);
        assert_eq!(w.strength, 0.0);
        assert_eq!(w.gust_speed, 0.0);
        assert_eq!(w.gust_frequency, 0.0);
        assert_eq!(w.turbulence, 2.0);
    }
}
