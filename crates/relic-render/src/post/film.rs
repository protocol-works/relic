//! Film grain ([`FilmGrainConfig`]) and vignette ([`VignetteConfig`]): the two finishing
//! effects applied by the tone-mapping composite.
//!
//! Both are off by default and cost nothing while off: the composite skips their branches, so
//! its output is unchanged. Neither needs a render target or a pipeline of its own.
//!
//! Grain is a function of pixel position and [`FilmGrainConfig::seed`] only. The composer never
//! advances the seed, so the grain holds still until the application changes it and the stage
//! never asks for a redraw.
//!
//! Selection outlines are drawn over the finished image, so they carry neither effect.

/// Film grain added to the tone-mapped image by [`super::EffectComposer`].
///
/// The noise is monochrome, triangular-distributed, and added in display-encoded space so it
/// reads evenly from shadows to highlights and dithers banding out of dark gradients. It is
/// added after the anti-aliasing luma is taken, so FXAA and SMAA do not mistake it for edges.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FilmGrainConfig {
    /// Whether grain is added (`false` by default).
    pub enabled: bool,
    /// Peak grain amplitude in display-encoded units, where `1.0` spans black to white
    /// (default `0.04`).
    pub intensity: f32,
    /// Edge length of one grain cell in pixels (default `1.0`, clamped to `>= 1.0` on upload).
    pub size_px: f32,
    /// Frame seed. Equal seeds give equal grain; change it per frame to animate the grain
    /// (default `0`).
    pub seed: u32,
}

impl Default for FilmGrainConfig {
    fn default() -> Self {
        Self::disabled()
    }
}

impl FilmGrainConfig {
    /// Disabled grain with the default look.
    #[inline]
    #[must_use]
    pub const fn disabled() -> Self {
        Self {
            enabled: false,
            intensity: 0.04,
            size_px: 1.0,
            seed: 0,
        }
    }

    /// Enabled grain with the default look.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self::disabled().with_enabled(true)
    }

    /// Enables or disables grain.
    #[inline]
    #[must_use]
    pub const fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    /// Sets the peak grain amplitude in display-encoded units.
    #[inline]
    #[must_use]
    pub const fn with_intensity(mut self, intensity: f32) -> Self {
        self.intensity = intensity;
        self
    }

    /// Sets the edge length of one grain cell in pixels.
    #[inline]
    #[must_use]
    pub const fn with_size_px(mut self, size_px: f32) -> Self {
        self.size_px = size_px;
        self
    }

    /// Sets the frame seed.
    #[inline]
    #[must_use]
    pub const fn with_seed(mut self, seed: u32) -> Self {
        self.seed = seed;
        self
    }

    /// Whether the composite applies this effect.
    pub(super) fn active(self) -> bool {
        self.enabled && self.intensity > 0.0
    }
}

/// Vignette darkening the tone-mapped image toward the frame edges in
/// [`super::EffectComposer`].
///
/// Distance is measured from the frame center and normalized so every corner sits at `1.0`,
/// which makes the falloff follow the frame's aspect ratio.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VignetteConfig {
    /// Whether the vignette is applied (`false` by default).
    pub enabled: bool,
    /// Darkening reached at the end of the falloff, in `0.0..=1.0` where `1.0` is black
    /// (default `0.5`).
    pub intensity: f32,
    /// Distance from the center at which darkening starts (default `0.45`, clamped to
    /// `>= 0.0` on upload).
    pub radius: f32,
    /// Width of the falloff past [`Self::radius`] (default `0.55`, clamped to `>= 1e-4` on
    /// upload).
    pub softness: f32,
}

impl Default for VignetteConfig {
    fn default() -> Self {
        Self::disabled()
    }
}

impl VignetteConfig {
    /// Disabled vignette with the default look.
    #[inline]
    #[must_use]
    pub const fn disabled() -> Self {
        Self {
            enabled: false,
            intensity: 0.5,
            radius: 0.45,
            softness: 0.55,
        }
    }

    /// Enabled vignette with the default look.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self::disabled().with_enabled(true)
    }

    /// Enables or disables the vignette.
    #[inline]
    #[must_use]
    pub const fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    /// Sets the darkening reached at the end of the falloff (clamped to `0.0..=1.0` on upload).
    #[inline]
    #[must_use]
    pub const fn with_intensity(mut self, intensity: f32) -> Self {
        self.intensity = intensity;
        self
    }

    /// Sets the distance from the center at which darkening starts.
    #[inline]
    #[must_use]
    pub const fn with_radius(mut self, radius: f32) -> Self {
        self.radius = radius;
        self
    }

    /// Sets the width of the falloff past [`Self::radius`].
    #[inline]
    #[must_use]
    pub const fn with_softness(mut self, softness: f32) -> Self {
        self.softness = softness;
        self
    }

    /// Whether the composite applies this effect.
    pub(super) fn active(self) -> bool {
        self.enabled && self.intensity > 0.0
    }
}

/// WGSL helpers for the composite fragment shader: the vignette factor and the grain noise.
pub(super) const FILM_WGSL: &str = r#"
// Multiplier in `[1 - intensity, 1]` from the distance to the frame center (corners at 1.0).
fn film_vignette(uv: vec2<f32>, v: vec4<f32>) -> f32 {
    let dist = length((uv - vec2<f32>(0.5)) * 2.0) * 0.70710678;
    return 1.0 - v.x * smoothstep(v.y, v.y + v.z, dist);
}

// PCG output permutation.
fn film_hash(v: u32) -> u32 {
    var x = v * 747796405u + 2891336453u;
    x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
    return (x >> 22u) ^ x;
}

// Triangular noise in `[-1, 1]` from the pixel's grain cell (`size_px >= 1`) and the frame seed.
fn film_grain(pixel: vec2<f32>, size_px: f32, seed: u32) -> f32 {
    let cell = vec2<u32>(floor(pixel / size_px));
    let h = film_hash(cell.x ^ film_hash(cell.y ^ film_hash(seed)));
    return (f32(h & 0xffffu) + f32(h >> 16u)) / 65535.0 - 1.0;
}
"#;
