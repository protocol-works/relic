//! Opt-in screen-space anamorphic lens flare & chromatic ghosts configuration
//! ([`LensFlareConfig`]).
//!
//! Pure data and builders live in `relic-core` so GPU-free scenes and UI crates can author
//! lens flare settings without depending on `wgpu`. Enable the `lens-flare` Cargo feature
//! (default OFF) to compile the GPU pass in `relic-render`.

/// Maximum number of mirrored chromatic ghosts sampled by [`LensFlareConfig::ghost_count`].
pub const MAX_LENS_FLARE_GHOSTS: u32 = 8;

/// Opt-in screen-space anamorphic lens flare, radial diffraction halo, and chromatic ghosts
/// configuration (`--features lens-flare`).
///
/// Defaults to disabled ([`Self::disabled`]) so scenes pay zero GPU pipelines, zero VRAM, and
/// `0.000 ms` until explicitly enabled via [`Self::new`] or [`Self::with_enabled`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LensFlareConfig {
    /// Whether the screen-space lens flare pass executes each frame (default `false` in
    /// [`Default::default`], `true` in [`Self::new`]).
    pub enabled: bool,
    /// Additive HDR composite intensity multiplier (default `0.40`).
    pub intensity: f32,
    /// Linear HDR luminance threshold above which bright highlights generate flare ghosts,
    /// halo, and anamorphic streaks (default `1.20`).
    pub threshold: f32,
    /// Number of mirrored radial chromatic ghosts across screen center, clamped to
    /// `0..=`[`MAX_LENS_FLARE_GHOSTS`] on upload (default `5`).
    pub ghost_count: u32,
    /// Spacing between successive mirrored ghosts along the screen-center vector, clamped to
    /// `0.05..=1.2` on upload (default `0.38`).
    pub ghost_dispersal: f32,
    /// Normalized radius of the radial diffraction halo ring, clamped to `0.0..=1.0` on upload
    /// (`0.0` disables the halo; default `0.45`).
    pub halo_width: f32,
    /// Strength and horizontal spread of anamorphic cinema lens streaks, clamped to `0.0..=2.0`
    /// on upload (`0.0` disables streaks; default `0.55`).
    pub anamorphic_stretch: f32,
    /// Spectral RGB chromatic dispersal strength applied to ghosts and halo in quarter-res texels,
    /// clamped to `0.0..=12.0` on upload (default `2.5`).
    pub chromatic_distortion: f32,
}

impl Default for LensFlareConfig {
    #[inline]
    fn default() -> Self {
        Self::disabled()
    }
}

impl LensFlareConfig {
    /// Returns an enabled [`LensFlareConfig`] with subtle, cinematic golden-hour defaults.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            enabled: true,
            intensity: 0.30,
            threshold: 1.60,
            ghost_count: 5,
            ghost_dispersal: 0.38,
            halo_width: 0.45,
            anamorphic_stretch: 0.55,
            chromatic_distortion: 2.5,
        }
    }

    /// Returns a [`LensFlareConfig`] with lens flare disabled (`enabled = false`).
    #[inline]
    #[must_use]
    pub const fn disabled() -> Self {
        Self {
            enabled: false,
            ..Self::new()
        }
    }

    /// Enables or disables the lens flare pass.
    #[inline]
    #[must_use]
    pub const fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    /// Sets the additive HDR intensity multiplier (clamped to `>= 0.0` on upload).
    #[inline]
    #[must_use]
    pub const fn with_intensity(mut self, intensity: f32) -> Self {
        self.intensity = intensity;
        self
    }

    /// Sets the linear HDR luminance threshold above which highlights flare (clamped to `>= 0.0`).
    #[inline]
    #[must_use]
    pub const fn with_threshold(mut self, threshold: f32) -> Self {
        self.threshold = threshold;
        self
    }

    /// Sets the number of mirrored chromatic ghosts (`0..=`[`MAX_LENS_FLARE_GHOSTS`]).
    #[inline]
    #[must_use]
    pub const fn with_ghost_count(mut self, ghost_count: u32) -> Self {
        self.ghost_count = ghost_count;
        self
    }

    /// Sets the spacing between successive mirrored ghosts (`0.05..=1.2`).
    #[inline]
    #[must_use]
    pub const fn with_ghost_dispersal(mut self, ghost_dispersal: f32) -> Self {
        self.ghost_dispersal = ghost_dispersal;
        self
    }

    /// Sets the normalized radial diffraction halo width (`0.0..=1.0`, `0.0` disables halo).
    #[inline]
    #[must_use]
    pub const fn with_halo_width(mut self, halo_width: f32) -> Self {
        self.halo_width = halo_width;
        self
    }

    /// Sets the horizontal anamorphic streak strength (`0.0..=2.0`, `0.0` disables streaks).
    #[inline]
    #[must_use]
    pub const fn with_anamorphic_stretch(mut self, anamorphic_stretch: f32) -> Self {
        self.anamorphic_stretch = anamorphic_stretch;
        self
    }

    /// Sets the spectral RGB chromatic dispersal strength (`0.0..=12.0`).
    #[inline]
    #[must_use]
    pub const fn with_chromatic_distortion(mut self, chromatic_distortion: f32) -> Self {
        self.chromatic_distortion = chromatic_distortion;
        self
    }

    /// Returns `true` when the lens flare pass is enabled and would contribute visible light.
    #[inline]
    #[must_use]
    pub fn active(&self) -> bool {
        self.enabled && self.intensity.is_finite() && self.intensity > 0.0
    }

    /// Returns the sanitized ghost count clamped to `0..=`[`MAX_LENS_FLARE_GHOSTS`].
    #[inline]
    #[must_use]
    pub const fn sanitized_ghost_count(&self) -> u32 {
        if self.ghost_count > MAX_LENS_FLARE_GHOSTS {
            MAX_LENS_FLARE_GHOSTS
        } else {
            self.ghost_count
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_and_builders_behave_as_documented() {
        assert_eq!(LensFlareConfig::default(), LensFlareConfig::disabled());
        assert!(!LensFlareConfig::default().active());
        assert!(LensFlareConfig::new().active());
        assert!(!LensFlareConfig::new().with_intensity(0.0).active());
        assert!(!LensFlareConfig::new().with_intensity(f32::NAN).active());
        assert!(!LensFlareConfig::new().with_enabled(false).active());

        let cfg = LensFlareConfig::new()
            .with_intensity(0.65)
            .with_threshold(1.5)
            .with_ghost_count(99)
            .with_ghost_dispersal(0.42)
            .with_halo_width(0.5)
            .with_anamorphic_stretch(0.8)
            .with_chromatic_distortion(3.0);
        assert_eq!(cfg.sanitized_ghost_count(), MAX_LENS_FLARE_GHOSTS);
        assert!((cfg.intensity - 0.65).abs() < 1e-6);
        assert!((cfg.threshold - 1.5).abs() < 1e-6);
        assert!((cfg.ghost_dispersal - 0.42).abs() < 1e-6);
        assert!((cfg.halo_width - 0.5).abs() < 1e-6);
        assert!((cfg.anamorphic_stretch - 0.8).abs() < 1e-6);
        assert!((cfg.chromatic_distortion - 3.0).abs() < 1e-6);
    }
}
