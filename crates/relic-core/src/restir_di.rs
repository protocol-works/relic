//! Spatiotemporal Reservoir Resampling for Direct Illumination ([`RestirDiConfig`]).
//!
//! GPU- and UI-free configuration describing Bitterli et al. (SIGGRAPH 2020) / Lin et al.
//! (SIGGRAPH 2022) **ReSTIR DI** for evaluating up to [`MAX_RESTIR_DI_LIGHTS`] (`2,048`) dynamic
//! point, spot, and emissive-mesh lights in `O(1)` per pixel via compact 16-byte ping-pong
//! reservoir buffers, stratified Vose alias-table initial RIS + visibility reuse, temporal
//! reprojection with unbiased balance-heuristic MIS, 2-pass 5-tap blue-noise disk spatial reuse
//! with unbiased pairwise MIS, and a single fullscreen additive GGX resolve.
//!
//! Attach to a [`crate::Scene`] via [`crate::Scene::with_restir_di`] /
//! [`crate::Scene::set_restir_di`]. On non-compute builds or downlevel adapters lacking compute
//! shader support, `relic-render` falls back gracefully to forward clustered lighting without
//! panicking.

use crate::world::Scene;

/// Maximum dynamic point, spot, and emissive lights evaluated in `O(1)` per pixel by ReSTIR DI.
pub const MAX_RESTIR_DI_LIGHTS: usize = 2_048;

/// Default number of initial power-weighted RIS candidates streamed per pixel (`M = 32`).
pub const DEFAULT_RESTIR_INITIAL_CANDIDATES: u32 = 32;

/// Minimum initial RIS candidates streamed per pixel (`M = 1`).
pub const MIN_RESTIR_INITIAL_CANDIDATES: u32 = 1;

/// Maximum initial RIS candidates streamed per pixel (`M = 64`).
pub const MAX_RESTIR_INITIAL_CANDIDATES: u32 = 64;

/// Default temporal history confidence clamp multiplier (`M_prev <= 20 * M_curr`).
pub const DEFAULT_RESTIR_TEMPORAL_M_CAP: u32 = 20;

/// Default number of blue-noise disk spatial neighbor reuse passes (`2`).
pub const DEFAULT_RESTIR_SPATIAL_PASSES: u32 = 2;

/// Maximum number of spatial neighbor reuse passes (`2`).
pub const MAX_RESTIR_SPATIAL_PASSES: u32 = 2;

/// Default total tap count per spatial reuse pass (`5` = canonical center + `4` disk neighbors).
pub const DEFAULT_RESTIR_SPATIAL_TAPS: u32 = 5;

/// Minimum tap count per spatial reuse pass (`1` = center only).
pub const MIN_RESTIR_SPATIAL_TAPS: u32 = 1;

/// Maximum tap count per spatial reuse pass (`9` = center + `8` disk neighbors).
pub const MAX_RESTIR_SPATIAL_TAPS: u32 = 9;

/// Configuration for Spatiotemporal Reservoir Resampling Direct Illumination (`RestirDiPass`) on
/// a [`Scene`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RestirDiConfig {
    /// Master enable switch (when `false`, no ReSTIR DI resources are allocated or executed).
    pub enabled: bool,
    /// Number of power-weighted initial RIS candidates streamed per pixel in Pass 1 (`1..=64`,
    /// default `32`).
    pub initial_candidates: u32,
    /// Enables Pass 2 temporal reservoir reprojection and unbiased MIS merge across frames
    /// (default `true`).
    pub temporal_reuse: bool,
    /// Clamps temporal history confidence to `M_prev <= temporal_m_cap * max(M_curr, 1)` so
    /// moving lights adapt rapidly without stale ghost trails (`1..=64`, default `20`).
    pub temporal_m_cap: u32,
    /// Number of Pass 3 spatial neighbor reuse iterations (`0..=2`, default `2`).
    pub spatial_passes: u32,
    /// Total taps per spatial reuse pass (`1..=9`, default `5` = center + `4` blue-noise disk
    /// neighbors).
    pub spatial_taps: u32,
    /// Default search disk radius in screen pixels for spatial neighbor reuse (`2.0..=64.0`, default
    /// `12.0`).
    pub spatial_radius_px: f32,
    /// Relative plane/depth similarity threshold guarding temporal and spatial neighbor acceptance
    /// (`0.005..=0.5`, default `0.08`).
    pub depth_threshold: f32,
    /// Minimum world-normal cosine similarity (`dot(n_curr, n_neighbor)`) guarding temporal and
    /// spatial neighbor acceptance (`0.2..=0.999`, default `0.90`).
    pub normal_threshold: f32,
    /// Enables Pass 1 world-proxy BVH + screen-space visibility reuse on the initial RIS winner
    /// prior to temporal/spatial reuse, plus final shadow guard on Pass 4 resolve (default `true`).
    pub visibility_reuse: bool,
    /// Automatically extracts visible emissive scene meshes (`emissive > 0`) as dynamic spherical
    /// / oriented emitters alongside dynamic `PointLight`s and `SpotLight`s up to
    /// [`MAX_RESTIR_DI_LIGHTS`] (default `true`).
    pub include_emissive_meshes: bool,
    /// Direct radiance multiplier applied during Pass 4 additive GGX resolve (`>= 0.0`, default
    /// `1.0`).
    pub intensity: f32,
    /// Per-pixel linear HDR luminance clamp suppressing extreme near-singularity fireflies
    /// (`0.0` disables clamping; default `32.0`).
    pub firefly_clamp: f32,
    /// Allocates `1:1` full-resolution reservoir buffers instead of the default `2×2` subpixel-jittered
    /// reservoir grid with full-resolution G-buffer and unbiased 4-tap bilateral MIS resolve
    /// (default `false`).
    pub full_res_reservoirs: bool,
}

impl Default for RestirDiConfig {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl RestirDiConfig {
    /// Creates an enabled [`RestirDiConfig`] with balanced spatiotemporal defaults (`M = 32`
    /// initial candidates, `20×` temporal cap, `2` passes of `5`-tap spatial reuse, visibility
    /// reuse enabled).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            enabled: true,
            initial_candidates: DEFAULT_RESTIR_INITIAL_CANDIDATES,
            temporal_reuse: true,
            temporal_m_cap: DEFAULT_RESTIR_TEMPORAL_M_CAP,
            spatial_passes: DEFAULT_RESTIR_SPATIAL_PASSES,
            spatial_taps: DEFAULT_RESTIR_SPATIAL_TAPS,
            spatial_radius_px: 12.0,
            depth_threshold: 0.08,
            normal_threshold: 0.90,
            visibility_reuse: true,
            include_emissive_meshes: true,
            intensity: 1.0,
            firefly_clamp: 32.0,
            full_res_reservoirs: false,
        }
    }

    /// Creates a disabled [`RestirDiConfig`] (`enabled = false`).
    #[must_use]
    pub const fn disabled() -> Self {
        Self {
            enabled: false,
            ..Self::new()
        }
    }

    /// Enables or disables the ReSTIR DI pass.
    #[inline]
    #[must_use]
    pub const fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    /// Sets the number of initial power-weighted RIS candidates streamed per pixel (`1..=64`).
    #[inline]
    #[must_use]
    pub const fn with_initial_candidates(mut self, candidates: u32) -> Self {
        self.initial_candidates = candidates;
        self
    }

    /// Enables or disables temporal reservoir reuse across frames.
    #[inline]
    #[must_use]
    pub const fn with_temporal_reuse(mut self, enabled: bool) -> Self {
        self.temporal_reuse = enabled;
        self
    }

    /// Sets the temporal `M` history cap multiplier (`M_prev <= cap * M_curr`, `1..=64`).
    #[inline]
    #[must_use]
    pub const fn with_temporal_m_cap(mut self, cap: u32) -> Self {
        self.temporal_m_cap = cap;
        self
    }

    /// Sets the number of blue-noise disk spatial neighbor reuse passes (`0..=2`).
    #[inline]
    #[must_use]
    pub const fn with_spatial_passes(mut self, passes: u32) -> Self {
        self.spatial_passes = passes;
        self
    }

    /// Sets the total tap count per spatial reuse pass (`1..=9`, where `5` = center + `4`
    /// blue-noise disk neighbors).
    #[inline]
    #[must_use]
    pub const fn with_spatial_taps(mut self, taps: u32) -> Self {
        self.spatial_taps = taps;
        self
    }

    /// Sets the spatial neighbor disk radius in screen pixels (`2.0..=64.0`).
    #[inline]
    #[must_use]
    pub const fn with_spatial_radius_px(mut self, radius_px: f32) -> Self {
        self.spatial_radius_px = radius_px;
        self
    }

    /// Sets the relative plane/depth similarity threshold (`0.005..=0.5`) for neighbor reuse.
    #[inline]
    #[must_use]
    pub const fn with_depth_threshold(mut self, threshold: f32) -> Self {
        self.depth_threshold = threshold;
        self
    }

    /// Sets the minimum world-normal cosine similarity (`0.2..=0.999`) for neighbor reuse.
    #[inline]
    #[must_use]
    pub const fn with_normal_threshold(mut self, threshold: f32) -> Self {
        self.normal_threshold = threshold;
        self
    }

    /// Enables or disables proxy-BVH + screen-space visibility reuse.
    #[inline]
    #[must_use]
    pub const fn with_visibility_reuse(mut self, enabled: bool) -> Self {
        self.visibility_reuse = enabled;
        self
    }

    /// Enables or disables automatic extraction of visible emissive meshes (`emissive > 0`) as
    /// ReSTIR DI emitters.
    #[inline]
    #[must_use]
    pub const fn with_include_emissive_meshes(mut self, include: bool) -> Self {
        self.include_emissive_meshes = include;
        self
    }

    /// Sets the direct radiance multiplier applied during the fullscreen resolve (`>= 0.0`).
    #[inline]
    #[must_use]
    pub const fn with_intensity(mut self, intensity: f32) -> Self {
        self.intensity = intensity;
        self
    }

    /// Sets the per-pixel linear HDR luminance firefly clamp (`0.0` disables clamping).
    #[inline]
    #[must_use]
    pub const fn with_firefly_clamp(mut self, max_luminance: f32) -> Self {
        self.firefly_clamp = max_luminance;
        self
    }

    /// Selects `1:1` full-resolution reservoir storage (`true`) or the default `2×2` jittered
    /// reservoir grid with full-resolution G-buffer and 4-tap bilateral MIS resolve (`false`).
    #[inline]
    #[must_use]
    pub const fn with_full_res_reservoirs(mut self, full_res: bool) -> Self {
        self.full_res_reservoirs = full_res;
        self
    }

    /// Returns a copy with all numeric parameters clamped and sanitized against `NaN` / `Inf`.
    #[must_use]
    pub fn sanitized(self) -> Self {
        let initial_candidates = self
            .initial_candidates
            .clamp(MIN_RESTIR_INITIAL_CANDIDATES, MAX_RESTIR_INITIAL_CANDIDATES);
        let temporal_m_cap = self.temporal_m_cap.clamp(1, 64);
        let spatial_passes = self.spatial_passes.min(MAX_RESTIR_SPATIAL_PASSES);
        let spatial_taps = self
            .spatial_taps
            .clamp(MIN_RESTIR_SPATIAL_TAPS, MAX_RESTIR_SPATIAL_TAPS);
        let spatial_radius_px = if self.spatial_radius_px.is_finite() {
            self.spatial_radius_px.clamp(2.0, 64.0)
        } else {
            12.0
        };
        let depth_threshold = if self.depth_threshold.is_finite() {
            self.depth_threshold.clamp(0.005, 0.5)
        } else {
            0.08
        };
        let normal_threshold = if self.normal_threshold.is_finite() {
            self.normal_threshold.clamp(0.2, 0.999)
        } else {
            0.90
        };
        let intensity = if self.intensity.is_finite() {
            self.intensity.max(0.0)
        } else {
            1.0
        };
        let firefly_clamp = if self.firefly_clamp.is_finite() && self.firefly_clamp > 0.0 {
            self.firefly_clamp.clamp(0.5, 65_504.0)
        } else {
            0.0
        };
        Self {
            enabled: self.enabled,
            initial_candidates,
            temporal_reuse: self.temporal_reuse,
            temporal_m_cap,
            spatial_passes,
            spatial_taps,
            spatial_radius_px,
            depth_threshold,
            normal_threshold,
            visibility_reuse: self.visibility_reuse,
            include_emissive_meshes: self.include_emissive_meshes,
            intensity,
            firefly_clamp,
            full_res_reservoirs: self.full_res_reservoirs,
        }
    }

    /// Whether ReSTIR DI is enabled and contributes non-zero direct radiance.
    #[inline]
    pub fn active(&self) -> bool {
        self.enabled && self.intensity.is_finite() && self.intensity > 1e-5
    }
}

impl Scene {
    /// Attaches a Spatiotemporal Reservoir Resampling Direct Illumination configuration
    /// ([`RestirDiConfig`]).
    #[inline]
    #[must_use]
    pub fn with_restir_di(mut self, config: RestirDiConfig) -> Self {
        self.restir_di = Some(config);
        self
    }

    /// Sets or clears this scene's [`RestirDiConfig`] in place.
    #[inline]
    pub fn set_restir_di(&mut self, config: Option<RestirDiConfig>) -> &mut Self {
        self.restir_di = config;
        self
    }

    /// Active [`RestirDiConfig`] attached to this scene, if any.
    #[inline]
    pub fn restir_di(&self) -> Option<&RestirDiConfig> {
        self.restir_di.as_ref()
    }

    /// Mutable access to this scene's [`RestirDiConfig`], if attached.
    #[inline]
    pub fn restir_di_mut(&mut self) -> Option<&mut RestirDiConfig> {
        self.restir_di.as_mut()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn restir_di_config_builders_and_sanitization_clamp_hostile_inputs() {
        let cfg = RestirDiConfig::new();
        assert!(cfg.active());
        assert_eq!(cfg.initial_candidates, 32);
        assert_eq!(cfg.temporal_m_cap, 20);
        assert_eq!(cfg.spatial_passes, 2);
        assert_eq!(cfg.spatial_taps, 5);
        assert!(cfg.temporal_reuse);
        assert!(cfg.visibility_reuse);
        assert!(cfg.include_emissive_meshes);

        let disabled = RestirDiConfig::disabled();
        assert!(!disabled.active());

        let hostile = RestirDiConfig::new()
            .with_initial_candidates(0)
            .with_temporal_m_cap(999)
            .with_spatial_passes(9)
            .with_spatial_taps(99)
            .with_spatial_radius_px(f32::NAN)
            .with_depth_threshold(-5.0)
            .with_normal_threshold(5.0)
            .with_intensity(-1.0)
            .with_firefly_clamp(f32::INFINITY)
            .sanitized();
        assert_eq!(hostile.initial_candidates, MIN_RESTIR_INITIAL_CANDIDATES);
        assert_eq!(hostile.temporal_m_cap, 64);
        assert_eq!(hostile.spatial_passes, MAX_RESTIR_SPATIAL_PASSES);
        assert_eq!(hostile.spatial_taps, MAX_RESTIR_SPATIAL_TAPS);
        assert_eq!(hostile.spatial_radius_px, 12.0);
        assert_eq!(hostile.depth_threshold, 0.005);
        assert_eq!(hostile.normal_threshold, 0.999);
        assert_eq!(hostile.intensity, 0.0);
        assert_eq!(hostile.firefly_clamp, 0.0);
        assert!(!hostile.active());
    }

    #[test]
    fn scene_attaches_mutates_and_clears_restir_di() {
        let mut scene =
            Scene::new().with_restir_di(RestirDiConfig::new().with_initial_candidates(16));
        assert_eq!(scene.restir_di().map(|c| c.initial_candidates), Some(16));
        if let Some(cfg) = scene.restir_di_mut() {
            *cfg = cfg.with_spatial_passes(1).with_intensity(1.4);
        }
        assert_eq!(scene.restir_di().map(|c| c.spatial_passes), Some(1));
        assert_eq!(scene.restir_di().map(|c| c.intensity), Some(1.4));
        scene.set_restir_di(None);
        assert!(scene.restir_di().is_none());
    }
}
