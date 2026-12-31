//! Temporal Super-Resolution (`TSR`) configuration ([`TsrConfig`]) and render-scale presets
//! ([`TsrPreset`]).
//!
//! Renders the 3D scene, depth prepass, dynamic motion vectors, reactive masks, and pre-resolve
//! HDR screen-space stages at a scaled internal resolution (`render_width × render_height`),
//! jitters the camera projection with a scale-adapted Halton(2, 3) sequence
//! (`ceil(base_phases / scale²)`), and reconstructs crisp native output resolution
//! (`out_width × out_height`) in linear HDR via [`super::TsrStage`] (`3×3` closest-depth velocity
//! dilation, bicubic Catmull-Rom history reprojection, thin-edge-aware YCoCg variance clipping,
//! depth disocclusion rejection, reactive-mask blending, and reversible HDR `RCAS` sharpening).

use super::upscale::{MIN_RENDER_SCALE, sanitize_render_scale, scaled_extent};

/// Minimum internal render scale supported by [`TsrPreset::Custom`] (`0.25×` per axis).
pub const MIN_TSR_RENDER_SCALE: f32 = MIN_RENDER_SCALE;

/// Upper bound on [`TsrConfig`]'s auto-scaled Halton(2, 3) jitter sequence length.
///
/// Matches [`super::MAX_TAA_SAMPLES`] (`64`) so headless convergence loops bounded by
/// [`super::MAX_TAA_SETTLE_FRAMES`] settle every preset completely to rest.
pub const MAX_TSR_JITTER_PHASES: u32 = super::MAX_TAA_SAMPLES;

/// Default base Halton(2, 3) jitter phase count at native `1.0×` scale (`8`, auto-scaled by
/// `(1 / scale)²` like FSR 2 / UE5 TSR: `18` at `Quality 0.67×`, `24` at `Balanced 0.58×`,
/// `32` at `Performance 0.50×`, `50` at `UltraPerformance 0.40×`).
pub const DEFAULT_TSR_BASE_JITTER_PHASES: u32 = 8;

/// Default reversible HDR `RCAS` edge-preserving sharpening strength (`0.35` in `0.0..=1.0`).
pub const DEFAULT_TSR_SHARPNESS: f32 = 0.35;

/// Default YCoCg `3×3` neighborhood variance clamp multiplier in standard deviations (`1.25`).
pub const DEFAULT_TSR_HISTORY_CLAMP_GAMMA: f32 = 1.25;

/// Default depth & parallax disocclusion boost (`1.0` in `0.0..=2.0`), tightening history clipping
/// and dropping stale history on newly disoccluded background silhouettes.
pub const DEFAULT_TSR_DISOCCLUSION_BOOST: f32 = 1.0;

/// Internal render-scale quality preset for Temporal Super-Resolution ([`TsrConfig`]).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum TsrPreset {
    /// Native `100%` output resolution (`1.00×` per axis, temporal anti-aliasing + HDR `RCAS`).
    Native,
    /// Quality super-resolution (`0.67×` per axis, `~44.9%` internal pixels, `~2.23×` pixel rate).
    #[default]
    Quality,
    /// Balanced super-resolution (`0.58×` per axis, `~33.6%` internal pixels, `~2.97×` pixel rate).
    Balanced,
    /// Performance super-resolution (`0.50×` per axis, `25.0%` internal pixels, `4.00×` pixel rate).
    Performance,
    /// Ultra-Performance super-resolution (`0.40×` per axis, `16.0%` internal pixels, `6.25×` pixel rate).
    UltraPerformance,
    /// Arbitrary custom per-axis render scale, clamped to [`MIN_TSR_RENDER_SCALE`]`..=1.0`
    /// (`0.25..=1.0`; non-finite values fall back to `1.0`).
    Custom(f32),
}

impl TsrPreset {
    /// The five standard named TSR presets in descending order of internal render resolution.
    pub const NAMED: [Self; 5] = [
        Self::Native,
        Self::Quality,
        Self::Balanced,
        Self::Performance,
        Self::UltraPerformance,
    ];

    /// Constructs a [`Self::Custom`] preset from an arbitrary per-axis `scale` (clamped on use to
    /// [`MIN_TSR_RENDER_SCALE`]`..=1.0`).
    #[inline]
    #[must_use]
    pub const fn custom(scale: f32) -> Self {
        Self::Custom(scale)
    }

    /// Sanitized per-axis internal render scale in [`MIN_TSR_RENDER_SCALE`]`..=1.0`.
    #[inline]
    #[must_use]
    pub fn render_scale(self) -> f32 {
        match self {
            Self::Native => 1.0,
            Self::Quality => 0.67,
            Self::Balanced => 0.58,
            Self::Performance => 0.50,
            Self::UltraPerformance => 0.40,
            Self::Custom(scale) => sanitize_render_scale(scale),
        }
    }

    /// Whether this preset renders below `1.0×` output resolution.
    #[inline]
    #[must_use]
    pub const fn upscales(self) -> bool {
        match self {
            Self::Native => false,
            Self::Quality | Self::Balanced | Self::Performance | Self::UltraPerformance => true,
            Self::Custom(scale) => scale.is_finite() && scale < 1.0,
        }
    }

    /// Short human-readable label for UI menus and diagnostics.
    #[inline]
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Native => "Native (100%)",
            Self::Quality => "Quality (67%)",
            Self::Balanced => "Balanced (58%)",
            Self::Performance => "Performance (50%)",
            Self::UltraPerformance => "Ultra Perf (40%)",
            Self::Custom(_) => "Custom",
        }
    }

    /// Internal `(render_width, render_height)` in pixels for an output of `(out_width, out_height)`.
    #[inline]
    #[must_use]
    pub fn scaled_dimensions(self, out_width: u32, out_height: u32) -> (u32, u32) {
        let s = self.render_scale();
        (
            scaled_extent(out_width.max(1), s),
            scaled_extent(out_height.max(1), s),
        )
    }

    /// Fraction of shaded pixels saved compared to native output (`0.0` at `Native`, `0.75` at
    /// `Performance 0.50×`, `0.84` at `UltraPerformance 0.40×`).
    #[inline]
    #[must_use]
    pub fn pixel_savings_fraction(self) -> f32 {
        let s = self.render_scale();
        (1.0 - s * s).clamp(0.0, 1.0)
    }
}

/// Temporal Super-Resolution (`TSR` / `FSR 2`-grade motion-vector upscaler) configuration for
/// [`super::EffectComposer`] and [`super::PostProcessConfig::with_tsr`].
///
/// Disabled by default (`enabled = false` via [`Self::disabled`] / [`Self::default`]), adding zero
/// GPU passes and zero target allocations until enabled with [`Self::new`], [`Self::from_preset`],
/// [`Self::quality`], [`Self::balanced`], [`Self::performance`], [`Self::ultra_performance`], or
/// [`Self::custom`]. When enabled, TSR supersedes [`super::TaaConfig`], [`super::SmaaConfig`], and
/// `FXAA`, driving [`super::EffectComposer`]'s internal render resolution directly from
/// [`Self::preset`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TsrConfig {
    /// Whether Temporal Super-Resolution executes each frame (default `false` in
    /// [`super::PostProcessConfig::default`]; `true` in [`Self::new`] and preset constructors).
    pub enabled: bool,
    /// Target internal render-scale preset (default [`TsrPreset::Quality`] = `0.67×`).
    pub preset: TsrPreset,
    /// Edge-preserving reversible HDR `RCAS` sharpening strength in `0.0..=1.0`
    /// (`0.0` skips the `RCAS` finish pass; default [`DEFAULT_TSR_SHARPNESS`] = `0.35`).
    pub sharpness: f32,
    /// Base Halton(2, 3) sub-pixel jitter phase count at `1.0×` native scale (default
    /// [`DEFAULT_TSR_BASE_JITTER_PHASES`] = `8`), automatically scaled by `(1 / scale)²` in
    /// [`Self::effective_jitter_phase_count`] and [`Self::jitter_phases_for_area`] up to
    /// [`MAX_TSR_JITTER_PHASES`] (`64`) so sub-pixel output coverage stays dense across every
    /// upscale factor.
    pub jitter_phase_count: u32,
    /// YCoCg `3×3` neighborhood variance-clipping box size in standard deviations during motion
    /// (default [`DEFAULT_TSR_HISTORY_CLAMP_GAMMA`] = `1.25`, sanitized to `0.25..=4.0`).
    /// Automatically expanded on detected 1-pixel thin edges/gratings and tightened under
    /// disocclusion.
    pub history_clamp_gamma: f32,
    /// Depth & parallax disocclusion sensitivity multiplier in `0.0..=2.0` (default
    /// [`DEFAULT_TSR_DISOCCLUSION_BOOST`] = `1.0`), tightening the history clamp and dropping
    /// stale history weights on newly revealed background pixels.
    pub disocclusion_boost: f32,
}

impl Default for TsrConfig {
    fn default() -> Self {
        Self::disabled()
    }
}

impl TsrConfig {
    /// Enabled TSR with [`TsrPreset::Quality`] (`0.67×`), [`DEFAULT_TSR_SHARPNESS`] (`0.35`),
    /// base `8` Halton phases (`18` effective phases at `0.67×`), `1.25` YCoCg clamp gamma, and
    /// `1.0` disocclusion boost.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self::from_preset(TsrPreset::Quality)
    }

    /// Disabled TSR configuration (`enabled = false`), allocating nothing until enabled.
    #[inline]
    #[must_use]
    pub const fn disabled() -> Self {
        Self::new().with_enabled(false)
    }

    /// Enabled TSR configured for `preset`.
    #[inline]
    #[must_use]
    pub const fn from_preset(preset: TsrPreset) -> Self {
        Self {
            enabled: true,
            preset,
            sharpness: DEFAULT_TSR_SHARPNESS,
            jitter_phase_count: DEFAULT_TSR_BASE_JITTER_PHASES,
            history_clamp_gamma: DEFAULT_TSR_HISTORY_CLAMP_GAMMA,
            disocclusion_boost: DEFAULT_TSR_DISOCCLUSION_BOOST,
        }
    }

    /// Enabled native-resolution (`1.00×`) TSR (`TAA + thin-edge variance clamp + HDR RCAS`).
    #[inline]
    #[must_use]
    pub const fn native() -> Self {
        Self::from_preset(TsrPreset::Native)
    }

    /// Enabled [`TsrPreset::Quality`] (`0.67×` render scale) TSR.
    #[inline]
    #[must_use]
    pub const fn quality() -> Self {
        Self::from_preset(TsrPreset::Quality)
    }

    /// Enabled [`TsrPreset::Balanced`] (`0.58×` render scale) TSR.
    #[inline]
    #[must_use]
    pub const fn balanced() -> Self {
        Self::from_preset(TsrPreset::Balanced)
    }

    /// Enabled [`TsrPreset::Performance`] (`0.50×` render scale) TSR.
    #[inline]
    #[must_use]
    pub const fn performance() -> Self {
        Self::from_preset(TsrPreset::Performance)
    }

    /// Enabled [`TsrPreset::UltraPerformance`] (`0.40×` render scale) TSR.
    #[inline]
    #[must_use]
    pub const fn ultra_performance() -> Self {
        Self::from_preset(TsrPreset::UltraPerformance)
    }

    /// Enabled TSR with a custom per-axis render `scale` (clamped to
    /// [`MIN_TSR_RENDER_SCALE`]`..=1.0`).
    #[inline]
    #[must_use]
    pub const fn custom(scale: f32) -> Self {
        Self::from_preset(TsrPreset::Custom(scale))
    }

    /// Enables or disables TSR.
    #[inline]
    #[must_use]
    pub const fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    /// Sets the [`TsrPreset`].
    #[inline]
    #[must_use]
    pub const fn with_preset(mut self, preset: TsrPreset) -> Self {
        self.preset = preset;
        self
    }

    /// Sets a custom per-axis render `scale` ([`TsrPreset::Custom`], clamped to
    /// [`MIN_TSR_RENDER_SCALE`]`..=1.0`).
    #[inline]
    #[must_use]
    pub const fn with_custom_scale(mut self, scale: f32) -> Self {
        self.preset = TsrPreset::Custom(scale);
        self
    }

    /// Sets the reversible HDR `RCAS` sharpening strength (`0.0..=1.0`, clamped on upload).
    #[inline]
    #[must_use]
    pub const fn with_sharpness(mut self, sharpness: f32) -> Self {
        self.sharpness = sharpness;
        self
    }

    /// Sets the base native-scale Halton(2, 3) jitter phase count (clamped to
    /// `2..=`[`MAX_TSR_JITTER_PHASES`] and auto-scaled by `(1 / scale)²` when upscaling).
    #[inline]
    #[must_use]
    pub const fn with_jitter_phase_count(mut self, phases: u32) -> Self {
        self.jitter_phase_count = phases;
        self
    }

    /// Sets the YCoCg `3×3` neighborhood variance-clipping multiplier in standard deviations
    /// (clamped to `0.25..=4.0` on upload).
    #[inline]
    #[must_use]
    pub const fn with_history_clamp_gamma(mut self, gamma: f32) -> Self {
        self.history_clamp_gamma = gamma;
        self
    }

    /// Sets the depth & parallax disocclusion sensitivity multiplier (clamped to `0.0..=2.0` on
    /// upload).
    #[inline]
    #[must_use]
    pub const fn with_disocclusion_boost(mut self, boost: f32) -> Self {
        self.disocclusion_boost = boost;
        self
    }

    /// Sanitized per-axis internal render scale configured by [`Self::preset`]
    /// (`0.25..=1.0`).
    #[inline]
    #[must_use]
    pub fn render_scale(&self) -> f32 {
        self.preset.render_scale()
    }

    /// Effective per-axis render scale (`self.render_scale()` while [`Self::enabled`], else `1.0`).
    #[inline]
    #[must_use]
    pub fn effective_render_scale(&self) -> f32 {
        if self.enabled {
            self.render_scale()
        } else {
            1.0
        }
    }

    /// Whether TSR is enabled and configured to render below `1.0×` output resolution.
    #[inline]
    #[must_use]
    pub const fn upscales(&self) -> bool {
        self.enabled && self.preset.upscales()
    }

    /// Sanitized `RCAS` sharpening strength in `0.0..=1.0` (non-finite values sanitize to `0.0`).
    #[inline]
    #[must_use]
    pub fn sanitized_sharpness(&self) -> f32 {
        if self.sharpness.is_finite() {
            self.sharpness.clamp(0.0, 1.0)
        } else {
            0.0
        }
    }

    /// Whether the HDR `RCAS` finish pass is active (`sanitized_sharpness() > 0.0`).
    #[inline]
    #[must_use]
    pub fn sharpens(&self) -> bool {
        self.sanitized_sharpness() > 0.0
    }

    /// Sanitized base jitter phase count at `1.0×` scale (`2..=`[`MAX_TSR_JITTER_PHASES`]).
    #[inline]
    #[must_use]
    pub fn sanitized_base_jitter_phases(&self) -> u32 {
        self.jitter_phase_count.clamp(2, MAX_TSR_JITTER_PHASES)
    }

    /// Effective Halton(2, 3) jitter phase count for [`Self::preset`], auto-scaled by
    /// `ceil(base * (1 / scale)²)` up to [`MAX_TSR_JITTER_PHASES`] (`64`).
    #[inline]
    #[must_use]
    pub fn effective_jitter_phase_count(&self) -> u32 {
        let s = self.render_scale();
        self.jitter_phases_for_area(s * s)
    }

    /// Effective Halton(2, 3) jitter phase count when the internal target covers `area` fraction
    /// (`(render_w * render_h) / (out_w * out_h)`) of the output pixel count.
    #[must_use]
    pub fn jitter_phases_for_area(&self, area: f32) -> u32 {
        let base = self.sanitized_base_jitter_phases();
        if !(area.is_finite() && area > 0.0 && area < 1.0) {
            return base;
        }
        let scaled = (base as f32 / area).ceil();
        (scaled.min(MAX_TSR_JITTER_PHASES as f32) as u32).clamp(base, MAX_TSR_JITTER_PHASES)
    }

    /// Sanitized YCoCg variance clamp gamma in `0.25..=4.0`.
    #[inline]
    #[must_use]
    pub fn sanitized_history_clamp_gamma(&self) -> f32 {
        if self.history_clamp_gamma.is_finite() {
            self.history_clamp_gamma.clamp(0.25, 4.0)
        } else {
            DEFAULT_TSR_HISTORY_CLAMP_GAMMA
        }
    }

    /// Sanitized disocclusion boost in `0.0..=2.0`.
    #[inline]
    #[must_use]
    pub fn sanitized_disocclusion_boost(&self) -> f32 {
        if self.disocclusion_boost.is_finite() {
            self.disocclusion_boost.clamp(0.0, 2.0)
        } else {
            DEFAULT_TSR_DISOCCLUSION_BOOST
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presets_report_exact_scales_and_clamp_custom_factors() {
        assert_eq!(TsrPreset::Native.render_scale(), 1.0);
        assert!(!TsrPreset::Native.upscales());
        assert_eq!(TsrPreset::Quality.render_scale(), 0.67);
        assert!(TsrPreset::Quality.upscales());
        assert_eq!(TsrPreset::Balanced.render_scale(), 0.58);
        assert_eq!(TsrPreset::Performance.render_scale(), 0.50);
        assert_eq!(TsrPreset::UltraPerformance.render_scale(), 0.40);

        assert_eq!(TsrPreset::custom(0.75).render_scale(), 0.75);
        assert!(TsrPreset::custom(0.75).upscales());
        assert_eq!(TsrPreset::custom(0.05).render_scale(), MIN_TSR_RENDER_SCALE);
        assert_eq!(TsrPreset::custom(2.5).render_scale(), 1.0);
        assert!(!TsrPreset::custom(1.0).upscales());
        assert_eq!(TsrPreset::custom(f32::NAN).render_scale(), 1.0);
        assert!(!TsrPreset::custom(f32::NAN).upscales());

        assert_eq!(
            TsrPreset::Quality.scaled_dimensions(2560, 1440),
            (1715, 965)
        );
        assert_eq!(
            TsrPreset::Performance.scaled_dimensions(2560, 1440),
            (1280, 720)
        );
        assert!((TsrPreset::Performance.pixel_savings_fraction() - 0.75).abs() < 1e-6);
    }

    #[test]
    fn jitter_phase_count_scales_quadratically_with_inverse_render_scale() {
        let native = TsrConfig::native();
        assert_eq!(native.effective_jitter_phase_count(), 8);

        let quality = TsrConfig::quality();
        // ceil(8 / 0.67^2) = ceil(17.82) = 18
        assert_eq!(quality.effective_jitter_phase_count(), 18);

        let balanced = TsrConfig::balanced();
        // ceil(8 / 0.58^2) = ceil(23.78) = 24
        assert_eq!(balanced.effective_jitter_phase_count(), 24);

        let perf = TsrConfig::performance();
        // ceil(8 / 0.50^2) = 32
        assert_eq!(perf.effective_jitter_phase_count(), 32);

        let ultra_perf = TsrConfig::ultra_performance();
        // ceil(8 / 0.40^2) = 50
        assert_eq!(ultra_perf.effective_jitter_phase_count(), 50);

        let quarter = TsrConfig::custom(0.25);
        // ceil(8 / 0.0625) = 128 -> clamped to MAX_TSR_JITTER_PHASES (64)
        assert_eq!(
            quarter.effective_jitter_phase_count(),
            MAX_TSR_JITTER_PHASES
        );
    }

    #[test]
    fn config_builders_and_sanitizers_guard_non_finite_values() {
        let off = TsrConfig::default();
        assert!(!off.enabled && !off.upscales());
        assert_eq!(off.effective_render_scale(), 1.0);

        let cfg = TsrConfig::new()
            .with_preset(TsrPreset::Balanced)
            .with_sharpness(1.8)
            .with_jitter_phase_count(12)
            .with_history_clamp_gamma(0.05)
            .with_disocclusion_boost(5.0);
        assert!(cfg.enabled && cfg.upscales());
        assert_eq!(cfg.sanitized_sharpness(), 1.0);
        assert_eq!(cfg.sanitized_base_jitter_phases(), 12);
        assert_eq!(cfg.sanitized_history_clamp_gamma(), 0.25);
        assert_eq!(cfg.sanitized_disocclusion_boost(), 2.0);

        let bad = TsrConfig::new()
            .with_sharpness(f32::NAN)
            .with_history_clamp_gamma(f32::INFINITY)
            .with_disocclusion_boost(f32::NEG_INFINITY);
        assert_eq!(bad.sanitized_sharpness(), 0.0);
        assert!(!bad.sharpens());
        assert_eq!(
            bad.sanitized_history_clamp_gamma(),
            DEFAULT_TSR_HISTORY_CLAMP_GAMMA
        );
        assert_eq!(
            bad.sanitized_disocclusion_boost(),
            DEFAULT_TSR_DISOCCLUSION_BOOST
        );
    }
}
