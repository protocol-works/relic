//! Opt-in separable screen-space subsurface scattering configuration ([`SubsurfaceConfig`]).
//!
//! Pure data and builders live in `relic-core` so GPU-free scenes and UI crates can author
//! subsurface scattering settings without depending on `wgpu`. Enable the `pbr-sss` Cargo feature
//! (default OFF) to compile the separable 2-pass (H + V) Jiménez / Burley screen-space subsurface
//! scattering stage in `relic-render`.

/// Default warm beeswax / skin linear RGB Burley diffusion falloff tint.
pub const DEFAULT_SSS_FALLOFF: [f32; 3] = [1.0, 0.37, 0.22];

/// Translucent emerald jade linear RGB Burley diffusion falloff tint.
pub const JADE_SSS_FALLOFF: [f32; 3] = [0.20, 0.96, 0.48];

/// Cool translucent Carrara marble linear RGB Burley diffusion falloff tint.
pub const MARBLE_SSS_FALLOFF: [f32; 3] = [0.92, 0.86, 0.78];

/// Opt-in separable 2-pass (H + V) Jiménez / Burley screen-space subsurface scattering
/// configuration (`--features pbr-sss`).
///
/// Defaults to disabled ([`Self::disabled`]) so scenes pay zero GPU pipelines, zero VRAM, and
/// `0.000 ms` until explicitly enabled via [`Self::new`] or [`Self::with_enabled`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SubsurfaceConfig {
    /// Whether the separable 2-pass (H + V) screen-space subsurface scattering stage executes
    /// each frame (default `false` in [`Default::default`], `true` in [`Self::new`]).
    pub enabled: bool,
    /// Subsurface scatter blend strength in `0.0..=1.0` (default `0.75`).
    pub strength: f32,
    /// World-space scatter width / radius in meters (`0.001..=0.5`, default `0.045`).
    /// Projected into screen space per pixel via the active camera projection and linear depth.
    pub radius: f32,
    /// **Linear** RGB diffusion falloff tint controlling the per-channel mean free path
    /// (default warm beeswax / skin `[1.0, 0.37, 0.22]`).
    pub falloff: [f32; 3],
    /// Relative linear-depth discontinuity threshold rejecting samples across object silhouettes
    /// (`0.001..=1.0`, default `0.025`). Smaller values keep sharper silhouettes with zero bleed.
    pub depth_threshold: f32,
}

impl Default for SubsurfaceConfig {
    #[inline]
    fn default() -> Self {
        Self::disabled()
    }
}

impl SubsurfaceConfig {
    /// Returns an enabled [`SubsurfaceConfig`] with warm beeswax / skin defaults.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            enabled: true,
            strength: 0.75,
            radius: 0.045,
            falloff: DEFAULT_SSS_FALLOFF,
            depth_threshold: 0.025,
        }
    }

    /// Returns a [`SubsurfaceConfig`] with subsurface scattering disabled (`enabled = false`).
    #[inline]
    #[must_use]
    pub const fn disabled() -> Self {
        Self {
            enabled: false,
            ..Self::new()
        }
    }

    /// Returns an enabled [`SubsurfaceConfig`] tuned for warm beeswax / skin translucency.
    #[inline]
    #[must_use]
    pub const fn warm_wax() -> Self {
        Self::new()
    }

    /// Returns an enabled [`SubsurfaceConfig`] tuned for translucent emerald jade.
    #[inline]
    #[must_use]
    pub const fn jade() -> Self {
        Self {
            falloff: JADE_SSS_FALLOFF,
            ..Self::new()
        }
    }

    /// Returns an enabled [`SubsurfaceConfig`] tuned for cool translucent Carrara marble.
    #[inline]
    #[must_use]
    pub const fn marble() -> Self {
        Self {
            falloff: MARBLE_SSS_FALLOFF,
            ..Self::new()
        }
    }

    /// Enables or disables the screen-space subsurface scattering stage.
    #[inline]
    #[must_use]
    pub const fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    /// Sets the scatter blend strength (`0.0..=1.0`, clamped on upload).
    #[inline]
    #[must_use]
    pub const fn with_strength(mut self, strength: f32) -> Self {
        self.strength = strength;
        self
    }

    /// Sets the world-space scatter width / radius in meters (`0.001..=0.5`, clamped on upload).
    #[inline]
    #[must_use]
    pub const fn with_radius(mut self, radius: f32) -> Self {
        self.radius = radius;
        self
    }

    /// Sets the **linear** RGB Burley diffusion falloff tint (`0.05..=1.0` per channel on upload).
    #[inline]
    #[must_use]
    pub const fn with_falloff(mut self, falloff: [f32; 3]) -> Self {
        self.falloff = falloff;
        self
    }

    /// Sets the relative linear-depth discontinuity threshold (`0.001..=1.0`, clamped on upload).
    #[inline]
    #[must_use]
    pub const fn with_depth_threshold(mut self, depth_threshold: f32) -> Self {
        self.depth_threshold = depth_threshold;
        self
    }

    /// Returns `true` when subsurface scattering is enabled and would visibly scatter light.
    #[inline]
    #[must_use]
    pub fn active(&self) -> bool {
        self.enabled
            && self.strength.is_finite()
            && self.strength > 0.0
            && self.radius.is_finite()
            && self.radius > 0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_presets_and_builders_behave_as_documented() {
        assert_eq!(SubsurfaceConfig::default(), SubsurfaceConfig::disabled());
        assert!(!SubsurfaceConfig::default().active());
        assert!(SubsurfaceConfig::new().active());
        assert!(!SubsurfaceConfig::new().with_strength(0.0).active());
        assert!(!SubsurfaceConfig::new().with_strength(f32::NAN).active());
        assert!(!SubsurfaceConfig::new().with_radius(0.0).active());
        assert!(!SubsurfaceConfig::new().with_radius(-0.02).active());
        assert!(!SubsurfaceConfig::new().with_enabled(false).active());

        let jade = SubsurfaceConfig::jade();
        assert!(jade.active());
        assert_eq!(jade.falloff, JADE_SSS_FALLOFF);
        assert!(jade.falloff[1] > jade.falloff[0]);

        let marble = SubsurfaceConfig::marble();
        assert!(marble.active());
        assert_eq!(marble.falloff, MARBLE_SSS_FALLOFF);

        let custom = SubsurfaceConfig::warm_wax()
            .with_strength(0.6)
            .with_radius(0.08)
            .with_falloff([0.9, 0.4, 0.2])
            .with_depth_threshold(0.015);
        assert_eq!(custom.strength, 0.6);
        assert_eq!(custom.radius, 0.08);
        assert_eq!(custom.falloff, [0.9, 0.4, 0.2]);
        assert_eq!(custom.depth_threshold, 0.015);
    }
}
