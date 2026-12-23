//! Opt-in weather rain streaks and world-space dynamic wetness ripples configuration
//! ([`RainConfig`]).
//!
//! Pure data and builders live in `relic-core` so GPU-free scenes and UI crates can author
//! rain settings without depending on `wgpu`. Enable the `weather-rain` Cargo feature
//! (default OFF) to compile the single-pass HDR GPU stage in `relic-render`.

/// Opt-in weather rain streaks and world-space dynamic wetness ripples configuration
/// (`--features weather-rain`).
///
/// Defaults to disabled ([`Self::disabled`]) so scenes pay zero GPU pipelines, zero VRAM, and
/// `0.000 ms` until explicitly enabled via [`Self::new`] or [`Self::with_enabled`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RainConfig {
    /// Whether the single-pass HDR rain & wetness stage executes each frame (default `false` in
    /// [`Default::default`], `true` in [`Self::new`]).
    pub enabled: bool,
    /// Overall rain intensity multiplier (`0.0..=2.0`, default `0.85`). Scales both falling rain
    /// streaks and world-space puddle ripple activity.
    pub intensity: f32,
    /// Horizontal wind slant applied to falling rain streaks (`-1.0..=1.0`, default `0.22`).
    /// Positive values slant streaks to the right; negative values slant to the left.
    pub wind_slant: f32,
    /// World-space raindrop ripple expansion speed multiplier (`0.2..=3.0`, default `1.0`).
    pub ripple_speed: f32,
    /// Surface wetness strength (`0.0..=1.0`, default `0.78`) driving porous albedo darkening,
    /// expanding concentric ripple rings, and wet sky-sheen specular modulation on upward-facing
    /// geometry.
    pub wetness: f32,
    /// Multi-layer parallax rain streak visibility (`0.0..=1.5`, default `0.65`).
    pub streak_opacity: f32,
    /// Deterministic animation time in seconds, driven explicitly by `dt` (default `0.0`).
    pub time: f32,
}

impl Default for RainConfig {
    #[inline]
    fn default() -> Self {
        Self::disabled()
    }
}

impl RainConfig {
    /// Returns an enabled [`RainConfig`] with moody twilight rainstorm defaults.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            enabled: true,
            intensity: 0.85,
            wind_slant: 0.22,
            ripple_speed: 1.0,
            wetness: 0.78,
            streak_opacity: 0.65,
            time: 0.0,
        }
    }

    /// Returns a [`RainConfig`] with rain and wetness disabled (`enabled = false`).
    #[inline]
    #[must_use]
    pub const fn disabled() -> Self {
        Self {
            enabled: false,
            ..Self::new()
        }
    }

    /// Enables or disables the rain & wetness pass.
    #[inline]
    #[must_use]
    pub const fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    /// Sets the overall rain intensity multiplier (`0.0..=2.0` on upload).
    #[inline]
    #[must_use]
    pub const fn with_intensity(mut self, intensity: f32) -> Self {
        self.intensity = intensity;
        self
    }

    /// Sets the horizontal wind slant applied to falling rain streaks (`-1.0..=1.0` on upload).
    #[inline]
    #[must_use]
    pub const fn with_wind_slant(mut self, wind_slant: f32) -> Self {
        self.wind_slant = wind_slant;
        self
    }

    /// Sets the world-space raindrop ripple expansion speed multiplier (`0.2..=3.0` on upload).
    #[inline]
    #[must_use]
    pub const fn with_ripple_speed(mut self, ripple_speed: f32) -> Self {
        self.ripple_speed = ripple_speed;
        self
    }

    /// Sets the surface wetness strength (`0.0..=1.0` on upload).
    #[inline]
    #[must_use]
    pub const fn with_wetness(mut self, wetness: f32) -> Self {
        self.wetness = wetness;
        self
    }

    /// Sets the parallax rain streak opacity multiplier (`0.0..=1.5` on upload).
    #[inline]
    #[must_use]
    pub const fn with_streak_opacity(mut self, streak_opacity: f32) -> Self {
        self.streak_opacity = streak_opacity;
        self
    }

    /// Sets the deterministic animation time in seconds (driven explicitly by `dt`).
    #[inline]
    #[must_use]
    pub const fn with_time(mut self, time: f32) -> Self {
        self.time = time;
        self
    }

    /// Returns `true` when the rain & wetness pass is enabled and would visibly affect the frame.
    #[inline]
    #[must_use]
    pub fn active(&self) -> bool {
        let has_wetness = self.wetness.is_finite() && self.wetness > 0.0;
        let has_streaks = self.streak_opacity.is_finite() && self.streak_opacity > 0.0;
        self.enabled
            && self.intensity.is_finite()
            && self.intensity > 0.0
            && (has_wetness || has_streaks)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_and_builders_behave_as_documented() {
        assert_eq!(RainConfig::default(), RainConfig::disabled());
        assert!(!RainConfig::default().active());
        assert!(RainConfig::new().active());
        assert!(!RainConfig::new().with_intensity(0.0).active());
        assert!(!RainConfig::new().with_intensity(f32::NAN).active());
        assert!(!RainConfig::new().with_enabled(false).active());
        assert!(
            !RainConfig::new()
                .with_wetness(0.0)
                .with_streak_opacity(0.0)
                .active()
        );
        assert!(
            RainConfig::new()
                .with_wetness(0.5)
                .with_streak_opacity(0.0)
                .active()
        );
        assert!(
            RainConfig::new()
                .with_wetness(0.0)
                .with_streak_opacity(0.5)
                .active()
        );

        let cfg = RainConfig::new()
            .with_intensity(1.2)
            .with_wind_slant(-0.35)
            .with_ripple_speed(1.5)
            .with_wetness(0.9)
            .with_streak_opacity(0.8)
            .with_time(4.25);
        assert!((cfg.intensity - 1.2).abs() < 1e-6);
        assert!((cfg.wind_slant - (-0.35)).abs() < 1e-6);
        assert!((cfg.ripple_speed - 1.5).abs() < 1e-6);
        assert!((cfg.wetness - 0.9).abs() < 1e-6);
        assert!((cfg.streak_opacity - 0.8).abs() < 1e-6);
        assert!((cfg.time - 4.25).abs() < 1e-6);
    }
}
