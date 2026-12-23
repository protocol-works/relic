//! Opt-in illuminated volumetric dust motes configuration ([`DustMotesConfig`]).
//!
//! GPU- and UI-free: describes a deterministic world-space volume of gently drifting airborne
//! dust motes illuminated by directional sunbeams and spotlights with Mie forward-scatter
//! sparkle, shadow-map visibility modulation, and smooth depth-buffer soft-fade. Attach to a
//! [`crate::Scene`] via [`crate::Scene::with_dust_motes`] / [`crate::Scene::set_dust_motes`] when
//! the `dust-motes` Cargo feature is enabled (default OFF so lean default/WASM builds pay zero
//! code size when unused).

use crate::color::{hex_rgb, srgb_to_linear};
use crate::world::Scene;

/// Maximum number of GPU-instanced dust motes allowed per volume.
pub const MAX_DUST_MOTES: u32 = 65_536;

/// Default number of GPU-instanced dust motes in a freshly constructed [`DustMotesConfig`].
pub const DEFAULT_DUST_MOTE_COUNT: u32 = 6_000;

/// Minimum mote billboard radius in metres.
pub const MIN_DUST_MOTE_SIZE: f32 = 0.002;

/// Maximum mote billboard radius in metres.
pub const MAX_DUST_MOTE_SIZE: f32 = 0.25;

/// Default warm sunlit dust tint in sRGB hex (`0xffe9c4`).
pub const DEFAULT_DUST_MOTE_TINT_HEX: u32 = 0xffe9c4;

/// Configuration for opt-in GPU-instanced illuminated volumetric dust motes on a [`Scene`].
///
/// Requires the `dust-motes` Cargo feature (default OFF so lean default/WASM builds pay zero
/// code size when unused).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DustMotesConfig {
    /// Master enable switch (when `false`, no dust-motes pass is allocated or drawn).
    pub enabled: bool,
    /// Minimum corner `(x, y, z)` of the world-space volume AABB in metres.
    pub bounds_min: [f32; 3],
    /// Maximum corner `(x, y, z)` of the world-space volume AABB in metres.
    pub bounds_max: [f32; 3],
    /// Number of procedurally hashed dust motes rendered in one instanced draw call.
    pub count: u32,
    /// Mean billboard radius of each dust mote in metres.
    pub mote_size: f32,
    /// Curl-like organic drift speed multiplier (`0.0` = frozen, `0.35` = calm indoor air).
    pub drift_speed: f32,
    /// Radiance glow multiplier applied to sunlit / Mie-scattered dust motes.
    pub glow_intensity: f32,
    /// Linear RGB tint applied to dust motes (use [`Self::with_tint_hex`] for sRGB hex input).
    pub tint: [f32; 3],
    /// Deterministic animation time in seconds, driven explicitly by `dt` (default `0.0`).
    pub time: f32,
    /// Deterministic hash seed controlling mote scatter and drift phases.
    pub seed: u32,
    /// Depth-buffer soft-fade thickness in metres preventing hard clipping against walls/floors.
    pub soft_fade_distance: f32,
    /// Residual ambient dust visibility inside shadow (`0.0..=1.0`, default `0.05`).
    pub shadow_floor: f32,
}

impl Default for DustMotesConfig {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl DustMotesConfig {
    /// Creates an enabled [`DustMotesConfig`] with warm sunlit atrium defaults.
    #[must_use]
    pub fn new() -> Self {
        Self {
            enabled: true,
            bounds_min: [-6.0, 0.2, -6.0],
            bounds_max: [6.0, 6.0, 6.0],
            count: DEFAULT_DUST_MOTE_COUNT,
            mote_size: 0.028,
            drift_speed: 0.35,
            glow_intensity: 1.45,
            tint: srgb_to_linear(hex_rgb(DEFAULT_DUST_MOTE_TINT_HEX)),
            time: 0.0,
            seed: 0x51a7_d057,
            soft_fade_distance: 0.35,
            shadow_floor: 0.05,
        }
    }

    /// Creates a disabled [`DustMotesConfig`] (`enabled = false`).
    #[must_use]
    pub fn disabled() -> Self {
        Self {
            enabled: false,
            ..Self::new()
        }
    }

    /// Enables or disables the dust-motes pass.
    #[inline]
    #[must_use]
    pub const fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    /// Sets the world-space volume AABB `[bounds_min, bounds_max]` in metres.
    #[inline]
    #[must_use]
    pub const fn with_bounds(mut self, bounds_min: [f32; 3], bounds_max: [f32; 3]) -> Self {
        self.bounds_min = bounds_min;
        self.bounds_max = bounds_max;
        self
    }

    /// Sets the number of instanced dust motes (`0..=MAX_DUST_MOTES` on upload).
    #[inline]
    #[must_use]
    pub const fn with_count(mut self, count: u32) -> Self {
        self.count = count;
        self
    }

    /// Sets the mean billboard radius in metres (`MIN_DUST_MOTE_SIZE..=MAX_DUST_MOTE_SIZE`).
    #[inline]
    #[must_use]
    pub const fn with_mote_size(mut self, mote_size: f32) -> Self {
        self.mote_size = mote_size;
        self
    }

    /// Sets the curl-like organic drift speed multiplier (`0.0..=4.0` on upload).
    #[inline]
    #[must_use]
    pub const fn with_drift_speed(mut self, drift_speed: f32) -> Self {
        self.drift_speed = drift_speed;
        self
    }

    /// Sets the sunlit Mie-scatter glow intensity multiplier (`0.0..=8.0` on upload).
    #[inline]
    #[must_use]
    pub const fn with_glow_intensity(mut self, glow_intensity: f32) -> Self {
        self.glow_intensity = glow_intensity;
        self
    }

    /// Sets the linear RGB mote tint.
    #[inline]
    #[must_use]
    pub const fn with_tint(mut self, tint: [f32; 3]) -> Self {
        self.tint = tint;
        self
    }

    /// Sets the mote tint from an sRGB `0xRRGGBB` hex literal.
    #[inline]
    #[must_use]
    pub fn with_tint_hex(mut self, hex_srgb: u32) -> Self {
        self.tint = srgb_to_linear(hex_rgb(hex_srgb));
        self
    }

    /// Sets the deterministic animation time in seconds (driven explicitly by `dt`).
    #[inline]
    #[must_use]
    pub const fn with_time(mut self, time: f32) -> Self {
        self.time = time;
        self
    }

    /// Sets the deterministic hash seed controlling mote scatter and drift phases.
    #[inline]
    #[must_use]
    pub const fn with_seed(mut self, seed: u32) -> Self {
        self.seed = seed;
        self
    }

    /// Sets the depth-buffer soft-fade thickness in metres (`0.02..=4.0` on upload).
    #[inline]
    #[must_use]
    pub const fn with_soft_fade_distance(mut self, soft_fade_distance: f32) -> Self {
        self.soft_fade_distance = soft_fade_distance;
        self
    }

    /// Sets the residual ambient visibility inside shadow (`0.0..=1.0` on upload).
    #[inline]
    #[must_use]
    pub const fn with_shadow_floor(mut self, shadow_floor: f32) -> Self {
        self.shadow_floor = shadow_floor;
        self
    }

    /// Returns a finite, clamped copy safe for direct GPU uniform upload.
    #[must_use]
    pub fn sanitized(self) -> Self {
        let mut bmin = [0.0_f32; 3];
        let mut bmax = [0.0_f32; 3];
        for i in 0..3 {
            let lo = if self.bounds_min[i].is_finite() {
                self.bounds_min[i]
            } else {
                -6.0
            };
            let hi = if self.bounds_max[i].is_finite() {
                self.bounds_max[i]
            } else {
                6.0
            };
            let a = lo.min(hi);
            let b = lo.max(hi);
            bmin[i] = a;
            bmax[i] = if (b - a) < 0.05 { a + 0.05 } else { b };
        }
        let clamp_fin = |v: f32, lo: f32, hi: f32, fallback: f32| {
            if v.is_finite() {
                v.clamp(lo, hi)
            } else {
                fallback
            }
        };
        let tint = [
            clamp_fin(self.tint[0], 0.0, 8.0, 1.0),
            clamp_fin(self.tint[1], 0.0, 8.0, 0.85),
            clamp_fin(self.tint[2], 0.0, 8.0, 0.60),
        ];
        Self {
            enabled: self.enabled,
            bounds_min: bmin,
            bounds_max: bmax,
            count: self.count.min(MAX_DUST_MOTES),
            mote_size: clamp_fin(
                self.mote_size,
                MIN_DUST_MOTE_SIZE,
                MAX_DUST_MOTE_SIZE,
                0.028,
            ),
            drift_speed: clamp_fin(self.drift_speed, 0.0, 4.0, 0.35),
            glow_intensity: clamp_fin(self.glow_intensity, 0.0, 8.0, 1.45),
            tint,
            time: if self.time.is_finite() {
                self.time
            } else {
                0.0
            },
            seed: self.seed,
            soft_fade_distance: clamp_fin(self.soft_fade_distance, 0.02, 4.0, 0.35),
            shadow_floor: clamp_fin(self.shadow_floor, 0.0, 1.0, 0.05),
        }
    }

    /// Returns `true` when dust motes should be prepared and rendered this frame.
    #[inline]
    #[must_use]
    pub fn active(&self) -> bool {
        self.enabled
            && self.count > 0
            && self.glow_intensity.is_finite()
            && self.glow_intensity > 1e-4
            && self.mote_size.is_finite()
            && self.mote_size > 1e-5
    }
}

impl Scene {
    /// Attaches opt-in illuminated volumetric dust motes to this scene.
    #[must_use]
    pub fn with_dust_motes(mut self, config: DustMotesConfig) -> Self {
        self.dust_motes = Some(config);
        self
    }

    /// Sets or clears opt-in illuminated volumetric dust motes on this scene.
    pub fn set_dust_motes(&mut self, config: Option<DustMotesConfig>) -> &mut Self {
        self.dust_motes = config;
        self
    }

    /// Returns the active [`DustMotesConfig`], if attached.
    #[inline]
    pub fn dust_motes(&self) -> Option<&DustMotesConfig> {
        self.dust_motes.as_ref()
    }

    /// Returns a mutable reference to the active [`DustMotesConfig`], if attached.
    #[inline]
    pub fn dust_motes_mut(&mut self) -> Option<&mut DustMotesConfig> {
        self.dust_motes.as_mut()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dust_motes_config_builders_and_sanitization_work() {
        let cfg = DustMotesConfig::new()
            .with_bounds([4.0, 5.0, 6.0], [-4.0, 0.0, -6.0])
            .with_count(999_999)
            .with_mote_size(f32::NAN)
            .with_drift_speed(10.0)
            .with_glow_intensity(-2.0)
            .with_tint_hex(0xffe9c4)
            .with_time(2.5)
            .with_soft_fade_distance(0.001)
            .with_shadow_floor(1.5);
        assert!(!cfg.active(), "negative glow_intensity must be inactive");

        let clean = cfg.sanitized();
        assert_eq!(clean.bounds_min, [-4.0, 0.0, -6.0]);
        assert_eq!(clean.bounds_max, [4.0, 5.0, 6.0]);
        assert_eq!(clean.count, MAX_DUST_MOTES);
        assert!((clean.mote_size - 0.028).abs() < 1e-6);
        assert!((clean.drift_speed - 4.0).abs() < 1e-6);
        assert!((clean.glow_intensity - 0.0).abs() < 1e-6);
        assert!((clean.time - 2.5).abs() < 1e-6);
        assert!((clean.soft_fade_distance - 0.02).abs() < 1e-6);
        assert!((clean.shadow_floor - 1.0).abs() < 1e-6);

        let disabled = DustMotesConfig::disabled();
        assert!(!disabled.active());
    }

    #[test]
    fn scene_attaches_and_mutates_dust_motes() {
        let mut scene = Scene::new().with_dust_motes(DustMotesConfig::new().with_count(1200));
        assert_eq!(scene.dust_motes().map(|c| c.count), Some(1200));
        if let Some(m) = scene.dust_motes_mut() {
            m.time = 1.75;
        }
        assert_eq!(scene.dust_motes().map(|c| c.time), Some(1.75));
        scene.set_dust_motes(None);
        assert!(scene.dust_motes().is_none());
    }
}
