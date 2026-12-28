//! Opt-in Virtual Shadow Maps (demand-paged clipmap shadows) configuration
//! ([`VirtualShadowConfig`], `--features virtual-shadows`).
//!
//! GPU- and UI-free: configures a multi-level toroidal virtual shadow clipmap backed by a
//! demand-paged physical `128 × 128` tile pool with cross-frame static-page caching and optional
//! debug page visualization. Attach to a [`crate::Scene`] via
//! [`crate::Scene::with_virtual_shadows`] / [`crate::Scene::set_virtual_shadows`] when the
//! `virtual-shadows` Cargo feature is enabled (default OFF so lean default/WASM builds pay zero
//! code size when unused).

use crate::world::Scene;

/// Square texel resolution of every virtual and physical shadow page (`128 × 128`).
pub const VSM_PAGE_TEXELS: u32 = 128;

/// Guard-band border in texels on each side of a physical `128 × 128` page so multi-tap Poisson
/// PCF filters seamlessly across virtual page boundaries with a single page-table lookup.
pub const VSM_PAGE_GUARD_TEXELS: u32 = 4;

/// Inner active virtual texels per page axis (`120 × 120` active + `4`-texel guard band on all
/// four sides = `128 × 128` physical tile).
pub const VSM_PAGE_INNER_TEXELS: u32 = VSM_PAGE_TEXELS - 2 * VSM_PAGE_GUARD_TEXELS;

/// Minimum supported number of virtual shadow clipmap rings.
pub const MIN_VSM_CLIPMAP_LEVELS: u32 = 2;

/// Maximum supported number of virtual shadow clipmap rings.
pub const MAX_VSM_CLIPMAP_LEVELS: u32 = 6;

/// Default number of virtual shadow clipmap rings (`5`, spanning `16×` extent from level `0` to
/// level `4`, e.g. `±7.5 m` close-up out to `±120 m` distant horizon).
pub const DEFAULT_VSM_CLIPMAP_LEVELS: u32 = 5;

/// Minimum virtual page grid dimension per clipmap level (`4 × 4` pages).
pub const MIN_VSM_PAGES_PER_CLIPMAP: u32 = 4;

/// Maximum virtual page grid dimension per clipmap level (`16 × 16` pages = `2048 × 2048` virtual
/// texels per clipmap ring).
pub const MAX_VSM_PAGES_PER_CLIPMAP: u32 = 16;

/// Default virtual page grid dimension per clipmap level (`8 × 8` pages of `128 × 128` texels =
/// `1024 × 1024` virtual shadow resolution per clipmap ring).
pub const DEFAULT_VSM_PAGES_PER_CLIPMAP: u32 = 8;

/// Minimum physical `128 × 128` page capacity in the `Depth32Float` pool atlas.
pub const MIN_VSM_PHYSICAL_POOL_PAGES: u32 = 16;

/// Maximum physical `128 × 128` page capacity in the `Depth32Float` pool atlas (`256` pages =
/// `16 × 16` tiles = `2048 × 2048`, fitting within `wgpu::Limits::downlevel_defaults()`).
pub const MAX_VSM_PHYSICAL_POOL_PAGES: u32 = 256;

/// Default physical `128 × 128` page capacity (`128` pages = `16 × 8` tiles = `2048 × 1024`
/// `Depth32Float`, `8 MiB`).
pub const DEFAULT_VSM_PHYSICAL_POOL_PAGES: u32 = 128;

/// Default world-space half-extent (metres from clipmap centre to border) of clipmap level `0`
/// (`7.5 m` -> `15 m × 15 m` at level `0` for `~1.5 cm` close-up texels, reaching `±120 m` across
/// `5` clipmap levels).
pub const DEFAULT_VSM_FIRST_EXTENT: f32 = 7.5;

/// Default receiver PCF kernel radius in virtual shadow texels.
pub const DEFAULT_VSM_PCF_RADIUS: f32 = 1.35;

/// Default base receiver depth bias in `[0..1]` light-clip depth units.
pub const DEFAULT_VSM_BIAS: f32 = 0.00075;

/// Default world-space surface-normal shadow offset in metres at clipmap level `0` (automatically
/// scaled with clipmap texel size on coarser rings).
pub const DEFAULT_VSM_NORMAL_BIAS: f32 = 0.014;

/// Configuration for opt-in Virtual Shadow Maps (demand-paged toroidal clipmap shadows) on a
/// [`Scene`]'s primary directional sun light.
///
/// Requires the `virtual-shadows` Cargo feature (default OFF so lean default/WASM builds pay zero
/// code size when unused).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VirtualShadowConfig {
    /// Master enable switch (when `false`, directional light falls back to standard shadow maps).
    pub enabled: bool,
    /// Number of concentric `2×`-scaled clipmap levels (`2..=6`, default `5`).
    pub clipmap_levels: u32,
    /// Virtual page grid side length per clipmap level (`4..=16`, default `8` for `8 × 8` virtual
    /// pages of `128 × 128` texels = `1024 × 1024` virtual texels per clipmap ring).
    pub pages_per_clipmap: u32,
    /// Number of physical `128 × 128` tiles allocated in the single `Depth32Float` pool atlas
    /// (`16..=256`, default `128`).
    pub physical_pool_pages: u32,
    /// World-space half-extent (metres from clipmap centre to edge) of clipmap level `0`; level `k`
    /// covers `first_clipmap_extent * 2^k` (default `7.5`).
    pub first_clipmap_extent: f32,
    /// IGN-rotated Poisson PCF filter radius in physical shadow texels (`0.0..=3.2`, default `1.35`).
    pub pcf_radius: f32,
    /// Base receiver depth bias in `[0..1]` light-clip depth units (default `0.00075`).
    pub bias: f32,
    /// Receiver world-space normal offset in metres at clipmap level `0` (default `0.014`).
    pub normal_bias: f32,
    /// Retains clean physical shadow pages across frames so static casters cost `0` shadow draws
    /// and toroidal camera scrolling only rasterizes newly exposed border pages (default `true`).
    pub static_page_cache: bool,
    /// Overlays a color-coded clipmap level, `128 × 128` page grid, and cache-hit vs. dirty-render
    /// diagnostic visualization onto lit surfaces (default `false`).
    pub debug_pages: bool,
}

impl Default for VirtualShadowConfig {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl VirtualShadowConfig {
    /// Creates an enabled [`VirtualShadowConfig`] with balanced architectural/outdoor defaults
    /// (`5` clipmap levels, `8 × 8` pages of `128 × 128` texels per level, `128` physical pool
    /// pages, `7.5 m` first clipmap half-extent reaching `±120 m`, static page cache enabled).
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            enabled: true,
            clipmap_levels: DEFAULT_VSM_CLIPMAP_LEVELS,
            pages_per_clipmap: DEFAULT_VSM_PAGES_PER_CLIPMAP,
            physical_pool_pages: DEFAULT_VSM_PHYSICAL_POOL_PAGES,
            first_clipmap_extent: DEFAULT_VSM_FIRST_EXTENT,
            pcf_radius: DEFAULT_VSM_PCF_RADIUS,
            bias: DEFAULT_VSM_BIAS,
            normal_bias: DEFAULT_VSM_NORMAL_BIAS,
            static_page_cache: true,
            debug_pages: false,
        }
    }

    /// Creates a disabled [`VirtualShadowConfig`] (`enabled = false`).
    #[inline]
    #[must_use]
    pub const fn disabled() -> Self {
        Self::new().with_enabled(false)
    }

    /// Enables or disables Virtual Shadow Maps.
    #[inline]
    #[must_use]
    pub const fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    /// Sets the number of concentric clipmap levels (`2..=6` on sanitization).
    #[inline]
    #[must_use]
    pub const fn with_clipmap_levels(mut self, clipmap_levels: u32) -> Self {
        self.clipmap_levels = clipmap_levels;
        self
    }

    /// Sets the virtual page grid side length per clipmap level (`4..=16` on sanitization).
    #[inline]
    #[must_use]
    pub const fn with_pages_per_clipmap(mut self, pages_per_clipmap: u32) -> Self {
        self.pages_per_clipmap = pages_per_clipmap;
        self
    }

    /// Sets the number of physical `128 × 128` pages in the `Depth32Float` pool (`16..=256` on
    /// sanitization).
    #[inline]
    #[must_use]
    pub const fn with_physical_pool_pages(mut self, physical_pool_pages: u32) -> Self {
        self.physical_pool_pages = physical_pool_pages;
        self
    }

    /// Sets the world-space half-extent (metres) of clipmap level `0` (`0.5..=2048.0` on
    /// sanitization).
    #[inline]
    #[must_use]
    pub const fn with_first_clipmap_extent(mut self, first_clipmap_extent: f32) -> Self {
        self.first_clipmap_extent = first_clipmap_extent;
        self
    }

    /// Sets the IGN-rotated Poisson PCF filter radius in texels (`0.0..=3.2` on sanitization).
    #[inline]
    #[must_use]
    pub const fn with_pcf_radius(mut self, pcf_radius: f32) -> Self {
        self.pcf_radius = pcf_radius;
        self
    }

    /// Sets the base receiver depth bias in `[0..1]` light-clip depth units (`0.0..=0.05` on
    /// sanitization).
    #[inline]
    #[must_use]
    pub const fn with_bias(mut self, bias: f32) -> Self {
        self.bias = bias;
        self
    }

    /// Sets the receiver world-space surface-normal offset in metres at clipmap level `0`
    /// (`0.0..=1.0` on sanitization).
    #[inline]
    #[must_use]
    pub const fn with_normal_bias(mut self, normal_bias: f32) -> Self {
        self.normal_bias = normal_bias;
        self
    }

    /// Enables or disables cross-frame static physical shadow page caching.
    #[inline]
    #[must_use]
    pub const fn with_static_page_cache(mut self, static_page_cache: bool) -> Self {
        self.static_page_cache = static_page_cache;
        self
    }

    /// Enables or disables the color-coded clipmap level & page cache-hit debug overlay.
    #[inline]
    #[must_use]
    pub const fn with_debug_pages(mut self, debug_pages: bool) -> Self {
        self.debug_pages = debug_pages;
        self
    }

    /// Returns a finite, bounds-clamped copy safe for GPU allocation and uniform upload.
    #[must_use]
    pub fn sanitized(self) -> Self {
        let clamp_fin = |v: f32, lo: f32, hi: f32, fallback: f32| {
            if v.is_finite() {
                v.clamp(lo, hi)
            } else {
                fallback
            }
        };
        Self {
            enabled: self.enabled,
            clipmap_levels: self
                .clipmap_levels
                .clamp(MIN_VSM_CLIPMAP_LEVELS, MAX_VSM_CLIPMAP_LEVELS),
            pages_per_clipmap: self
                .pages_per_clipmap
                .clamp(MIN_VSM_PAGES_PER_CLIPMAP, MAX_VSM_PAGES_PER_CLIPMAP),
            physical_pool_pages: self
                .physical_pool_pages
                .clamp(MIN_VSM_PHYSICAL_POOL_PAGES, MAX_VSM_PHYSICAL_POOL_PAGES),
            first_clipmap_extent: clamp_fin(
                self.first_clipmap_extent,
                0.5,
                2048.0,
                DEFAULT_VSM_FIRST_EXTENT,
            ),
            pcf_radius: clamp_fin(self.pcf_radius, 0.0, 3.2, DEFAULT_VSM_PCF_RADIUS),
            bias: clamp_fin(self.bias, 0.0, 0.05, DEFAULT_VSM_BIAS),
            normal_bias: clamp_fin(self.normal_bias, 0.0, 1.0, DEFAULT_VSM_NORMAL_BIAS),
            static_page_cache: self.static_page_cache,
            debug_pages: self.debug_pages,
        }
    }

    /// Returns `true` when Virtual Shadow Maps are enabled and configured with a valid positive
    /// extent.
    #[inline]
    #[must_use]
    pub fn active(&self) -> bool {
        self.enabled && self.first_clipmap_extent.is_finite() && self.first_clipmap_extent > 0.0
    }

    /// Nominal virtual shadow texel resolution per clipmap axis (`pages_per_clipmap * 128`).
    #[inline]
    #[must_use]
    pub fn virtual_resolution(&self) -> u32 {
        self.sanitized().pages_per_clipmap * VSM_PAGE_TEXELS
    }

    /// Total virtual page slots across all active clipmap levels
    /// (`clipmap_levels * pages_per_clipmap²`).
    #[inline]
    #[must_use]
    pub fn total_virtual_pages(&self) -> u32 {
        let s = self.sanitized();
        s.clipmap_levels * s.pages_per_clipmap * s.pages_per_clipmap
    }

    /// World-space half-extent (metres from clipmap centre to border) of `level`.
    #[inline]
    #[must_use]
    pub fn clipmap_half_extent(&self, level: u32) -> f32 {
        let s = self.sanitized();
        let shift = level.min(s.clipmap_levels.saturating_sub(1));
        s.first_clipmap_extent * ((1_u32 << shift) as f32)
    }

    /// World-space maximum half-extent (metres) covered by the outermost clipmap ring.
    #[inline]
    #[must_use]
    pub fn max_clipmap_half_extent(&self) -> f32 {
        let s = self.sanitized();
        self.clipmap_half_extent(s.clipmap_levels.saturating_sub(1))
    }
}

impl Scene {
    /// Attaches opt-in demand-paged Virtual Shadow Maps configuration to this scene.
    #[must_use]
    pub fn with_virtual_shadows(mut self, config: VirtualShadowConfig) -> Self {
        self.virtual_shadows = Some(config);
        self
    }

    /// Sets or clears (`None`) opt-in Virtual Shadow Maps configuration on this scene.
    pub fn set_virtual_shadows(&mut self, config: Option<VirtualShadowConfig>) -> &mut Self {
        self.virtual_shadows = config;
        self
    }

    /// Returns the active [`VirtualShadowConfig`], if attached.
    #[inline]
    pub fn virtual_shadows(&self) -> Option<&VirtualShadowConfig> {
        self.virtual_shadows.as_ref()
    }

    /// Returns a mutable reference to the attached [`VirtualShadowConfig`], if any.
    #[inline]
    pub fn virtual_shadows_mut(&mut self) -> Option<&mut VirtualShadowConfig> {
        self.virtual_shadows.as_mut()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn virtual_shadow_config_builders_and_sanitization_work() {
        let cfg = VirtualShadowConfig::new();
        assert!(cfg.active());
        assert_eq!(cfg.virtual_resolution(), 1024);
        assert_eq!(cfg.total_virtual_pages(), 5 * 64);
        assert!((cfg.clipmap_half_extent(0) - 7.5).abs() < 1e-6);
        assert!((cfg.max_clipmap_half_extent() - 120.0).abs() < 1e-5);

        let wild = VirtualShadowConfig::new()
            .with_clipmap_levels(99)
            .with_pages_per_clipmap(1)
            .with_physical_pool_pages(999)
            .with_first_clipmap_extent(f32::NAN)
            .with_pcf_radius(10.0)
            .with_bias(-1.0)
            .with_normal_bias(5.0)
            .with_static_page_cache(false)
            .with_debug_pages(true);
        assert!(!wild.active(), "NaN extent must report inactive");

        let clean = wild.sanitized();
        assert_eq!(clean.clipmap_levels, MAX_VSM_CLIPMAP_LEVELS);
        assert_eq!(clean.pages_per_clipmap, MIN_VSM_PAGES_PER_CLIPMAP);
        assert_eq!(clean.physical_pool_pages, MAX_VSM_PHYSICAL_POOL_PAGES);
        assert!((clean.first_clipmap_extent - DEFAULT_VSM_FIRST_EXTENT).abs() < 1e-6);
        assert!((clean.pcf_radius - 3.2).abs() < 1e-6);
        assert!((clean.bias - 0.0).abs() < 1e-6);
        assert!((clean.normal_bias - 1.0).abs() < 1e-6);
        assert!(!clean.static_page_cache);
        assert!(clean.debug_pages);

        let off = VirtualShadowConfig::disabled();
        assert!(!off.active());
    }

    #[test]
    fn scene_attaches_and_mutates_virtual_shadows() {
        let mut scene = Scene::new()
            .with_virtual_shadows(VirtualShadowConfig::new().with_physical_pool_pages(64));
        assert_eq!(
            scene.virtual_shadows().map(|c| c.physical_pool_pages),
            Some(64)
        );
        if let Some(vsm) = scene.virtual_shadows_mut() {
            vsm.debug_pages = true;
        }
        assert_eq!(scene.virtual_shadows().map(|c| c.debug_pages), Some(true));
        scene.set_virtual_shadows(None);
        assert!(scene.virtual_shadows().is_none());
    }
}
