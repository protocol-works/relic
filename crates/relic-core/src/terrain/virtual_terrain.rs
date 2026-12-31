//! Clipmap Virtual Terrain and Slope-Adaptive Triplanar Cliff configuration
//! ([`VirtualTerrainConfig`], [`TerrainVtDebugMode`]).
//!
//! Attached to [`super::TerrainConfig`] when the `terrain-clipmaps` feature is enabled.
//! `relic-render` uses these GPU-free descriptors to maintain a camera-centered toroidal clipmap
//! virtual texture stack (with `O(perimeter)` border updates on movement and `0` texel uploads
//! when stationary) and slope-adaptive world-space triplanar stratified cliff projection.

pub use super::decal::{TerrainDecal, TerrainDecalShape, hash_terrain_decals};

/// Minimum number of nested clipmap virtual texture rings.
pub const MIN_TERRAIN_VT_CLIPMAP_LEVELS: u32 = 1;

/// Maximum number of nested clipmap virtual texture rings.
pub const MAX_TERRAIN_VT_CLIPMAP_LEVELS: u32 = 6;

/// Default number of nested clipmap virtual texture rings (`4`, spanning `8×` texel scale).
pub const DEFAULT_TERRAIN_VT_CLIPMAP_LEVELS: u32 = 4;

/// Minimum texel side length of each clipmap virtual texture ring.
pub const MIN_TERRAIN_VT_TILE_RESOLUTION: u32 = 64;

/// Maximum texel side length of each clipmap virtual texture ring (fits within
/// `wgpu::Limits::downlevel_defaults()` `max_texture_dimension_2d = 2048`).
pub const MAX_TERRAIN_VT_TILE_RESOLUTION: u32 = 1024;

/// Default texel side length of each clipmap virtual texture ring (`512 × 512`).
pub const DEFAULT_TERRAIN_VT_TILE_RESOLUTION: u32 = 512;

/// Default world-space texel size in metres for the finest clipmap ring (`0.40 m`).
pub const DEFAULT_TERRAIN_VT_FINEST_TEXEL_M: f32 = 0.40;

/// Default slope threshold (`1.0 - normal.y`) where triplanar cliff projection begins blending in.
pub const DEFAULT_TRIPLANAR_SLOPE_START: f32 = 0.28;

/// Default slope threshold (`1.0 - normal.y`) where triplanar cliff projection reaches `100%`.
pub const DEFAULT_TRIPLANAR_SLOPE_END: f32 = 0.62;

/// Diagnostic visualization mode for Clipmap Virtual Terrain and Slope-Adaptive Triplanar Cliffs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum TerrainVtDebugMode {
    /// Physically-based Cook-Torrance terrain shading using the toroidal clipmap virtual texture
    /// stack and slope-adaptive triplanar cliff projection.
    #[default]
    Shaded,
    /// Overlays color-coded clipmap virtual texture rings, virtual block grids, cross-ring blend
    /// bands, and toroidal wrap axes.
    ClipmapRings,
    /// Visualizes the slope-adaptive triplanar blend factor (cool sapphire/teal planar XZ valley &
    /// plateau surfaces transitioning through warm gold into coral/crimson XY/ZY triplanar cliffs).
    TriplanarBlend,
}

impl TerrainVtDebugMode {
    /// Integer code uploaded to the terrain WGSL uniform block (`0 = Shaded`, `1 = ClipmapRings`,
    /// `2 = TriplanarBlend`).
    #[inline]
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        match self {
            Self::Shaded => 0,
            Self::ClipmapRings => 1,
            Self::TriplanarBlend => 2,
        }
    }
}

/// Configuration for the camera-centered toroidal Clipmap Virtual Texture stack and slope-adaptive
/// triplanar cliff projection on [`super::TerrainConfig`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VirtualTerrainConfig {
    /// Whether the clipmap virtual texture stack and triplanar cliff shader are active (default `true`).
    pub enabled: bool,
    /// Number of nested `2×`-scaled toroidal clipmap rings (`1..=6`, default `4`).
    pub clipmap_levels: u32,
    /// Square texel resolution of each clipmap ring (`64..=1024`, rounded to a multiple of 16,
    /// default `512`).
    pub tile_resolution: u32,
    /// World-space texel width in metres of ring `0` (`0.05..=16.0`, default `0.40`). Ring `L` uses
    /// `finest_texel_size_m * 2^L`.
    pub finest_texel_size_m: f32,
    /// Enables world-space XY/ZY triplanar stratified rock projection on steep slopes so vertical
    /// canyon and mesa walls exhibit zero top-down UV stretching (default `true`).
    pub triplanar_cliffs: bool,
    /// Slope (`1.0 - normal.y`, in `0.02..=0.95`) where triplanar cliff projection begins blending
    /// in (default `0.28`).
    pub triplanar_slope_start: f32,
    /// Slope (`1.0 - normal.y`, `> triplanar_slope_start`) where triplanar cliff projection reaches
    /// full weight (default `0.62`).
    pub triplanar_slope_end: f32,
    /// Shading vs. diagnostic overlay mode (default [`TerrainVtDebugMode::Shaded`]).
    pub debug_mode: TerrainVtDebugMode,
}

impl Default for VirtualTerrainConfig {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl VirtualTerrainConfig {
    /// Creates an enabled [`VirtualTerrainConfig`] with `4` toroidal `512 × 512` clipmap rings,
    /// `0.40 m` finest texel resolution, and slope-adaptive triplanar cliffs enabled.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            enabled: true,
            clipmap_levels: DEFAULT_TERRAIN_VT_CLIPMAP_LEVELS,
            tile_resolution: DEFAULT_TERRAIN_VT_TILE_RESOLUTION,
            finest_texel_size_m: DEFAULT_TERRAIN_VT_FINEST_TEXEL_M,
            triplanar_cliffs: true,
            triplanar_slope_start: DEFAULT_TRIPLANAR_SLOPE_START,
            triplanar_slope_end: DEFAULT_TRIPLANAR_SLOPE_END,
            debug_mode: TerrainVtDebugMode::Shaded,
        }
    }

    /// Creates a disabled [`VirtualTerrainConfig`] (`enabled = false`).
    #[inline]
    #[must_use]
    pub const fn disabled() -> Self {
        Self::new().with_enabled(false)
    }

    /// Enables or disables clipmap virtual terrain rendering.
    #[inline]
    #[must_use]
    pub const fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    /// Sets the number of nested `2×` toroidal clipmap rings (`1..=6`).
    #[inline]
    #[must_use]
    pub const fn with_clipmap_levels(mut self, clipmap_levels: u32) -> Self {
        self.clipmap_levels = clipmap_levels;
        self
    }

    /// Sets the square texel side length of each clipmap ring (`64..=1024`).
    #[inline]
    #[must_use]
    pub const fn with_tile_resolution(mut self, tile_resolution: u32) -> Self {
        self.tile_resolution = tile_resolution;
        self
    }

    /// Sets the world-space texel width in metres for clipmap level `0` (`0.05..=16.0`).
    #[inline]
    #[must_use]
    pub const fn with_finest_texel_size_m(mut self, finest_texel_size_m: f32) -> Self {
        self.finest_texel_size_m = finest_texel_size_m;
        self
    }

    /// Enables or disables world-space triplanar stratified cliff projection on steep slopes.
    #[inline]
    #[must_use]
    pub const fn with_triplanar_cliffs(mut self, triplanar_cliffs: bool) -> Self {
        self.triplanar_cliffs = triplanar_cliffs;
        self
    }

    /// Sets the slope (`1.0 - normal.y`) where triplanar cliff projection begins blending in.
    #[inline]
    #[must_use]
    pub const fn with_triplanar_slope_start(mut self, triplanar_slope_start: f32) -> Self {
        self.triplanar_slope_start = triplanar_slope_start;
        self
    }

    /// Sets the slope (`1.0 - normal.y`) where triplanar cliff projection reaches `100%`.
    #[inline]
    #[must_use]
    pub const fn with_triplanar_slope_end(mut self, triplanar_slope_end: f32) -> Self {
        self.triplanar_slope_end = triplanar_slope_end;
        self
    }

    /// Convenience builder setting both `triplanar_slope_start` and `triplanar_slope_end`.
    #[inline]
    #[must_use]
    pub const fn with_triplanar_slope_range(mut self, start: f32, end: f32) -> Self {
        self.triplanar_slope_start = start;
        self.triplanar_slope_end = end;
        self
    }

    /// Sets the shading or diagnostic debug overlay mode.
    #[inline]
    #[must_use]
    pub const fn with_debug_mode(mut self, debug_mode: TerrainVtDebugMode) -> Self {
        self.debug_mode = debug_mode;
        self
    }

    /// Returns a sanitized copy with clamped integer counts, multiple-of-16 tile resolution, and
    /// finite ordered slope thresholds safe for direct GPU upload.
    #[must_use]
    pub fn sanitized(self) -> Self {
        let clipmap_levels = self
            .clipmap_levels
            .clamp(MIN_TERRAIN_VT_CLIPMAP_LEVELS, MAX_TERRAIN_VT_CLIPMAP_LEVELS);
        let clamped_res = self.tile_resolution.clamp(
            MIN_TERRAIN_VT_TILE_RESOLUTION,
            MAX_TERRAIN_VT_TILE_RESOLUTION,
        );
        let tile_resolution = ((clamped_res + 8) / 16 * 16).clamp(
            MIN_TERRAIN_VT_TILE_RESOLUTION,
            MAX_TERRAIN_VT_TILE_RESOLUTION,
        );
        let finest_texel_size_m = if self.finest_texel_size_m.is_finite() {
            self.finest_texel_size_m.clamp(0.05, 16.0)
        } else {
            DEFAULT_TERRAIN_VT_FINEST_TEXEL_M
        };
        let start = if self.triplanar_slope_start.is_finite() {
            self.triplanar_slope_start.clamp(0.02, 0.94)
        } else {
            DEFAULT_TRIPLANAR_SLOPE_START
        };
        let raw_end = if self.triplanar_slope_end.is_finite() {
            self.triplanar_slope_end.clamp(0.04, 0.99)
        } else {
            DEFAULT_TRIPLANAR_SLOPE_END
        };
        let end = raw_end.max(start + 0.03).min(0.995);
        Self {
            enabled: self.enabled,
            clipmap_levels,
            tile_resolution,
            finest_texel_size_m,
            triplanar_cliffs: self.triplanar_cliffs,
            triplanar_slope_start: start,
            triplanar_slope_end: end,
            debug_mode: self.debug_mode,
        }
    }

    /// World-space width in metres of one virtual texel at clipmap `level` (`0..clipmap_levels`).
    #[inline]
    #[must_use]
    pub fn level_texel_size_m(&self, level: u32) -> f32 {
        let clean = self.sanitized();
        let shift = level.min(MAX_TERRAIN_VT_CLIPMAP_LEVELS);
        clean.finest_texel_size_m * (1_u32 << shift) as f32
    }

    /// Full world-space horizontal span in metres covered by clipmap `level`.
    #[inline]
    #[must_use]
    pub fn level_world_span_m(&self, level: u32) -> f32 {
        let clean = self.sanitized();
        clean.level_texel_size_m(level) * clean.tile_resolution as f32
    }

    /// Computes the camera-centered integer virtual-texel origin `(ox, oz)` of clipmap `level`.
    ///
    /// Ring `level` covers virtual texels `[ox, ox + R) × [oz, oz + R)` where
    /// `R = tile_resolution`.
    #[inline]
    #[must_use]
    pub fn toroidal_origin_for_camera(&self, camera_xz: [f32; 2], level: u32) -> [i32; 2] {
        let clean = self.sanitized();
        let s = clean.level_texel_size_m(level).max(1e-4);
        let half = (clean.tile_resolution / 2) as i32;
        let cx = if camera_xz[0].is_finite() {
            camera_xz[0]
        } else {
            0.0
        };
        let cz = if camera_xz[1].is_finite() {
            camera_xz[1]
        } else {
            0.0
        };
        let gx = (cx / s).floor().clamp(-1.0e8, 1.0e8) as i32;
        let gz = (cz / s).floor().clamp(-1.0e8, 1.0e8) as i32;
        [gx.saturating_sub(half), gz.saturating_sub(half)]
    }
}

/// Exact number of newly exposed texels uploaded for one `R × R` toroidal clipmap ring moving
/// from `old_origin` to `new_origin` (`0` when stationary, `O(R)` for border steps, `R²` on full
/// jump).
#[inline]
#[must_use]
pub fn toroidal_delta_texels(
    old_origin: [i32; 2],
    new_origin: [i32; 2],
    tile_resolution: u32,
) -> u64 {
    let r = u64::from(tile_resolution);
    let dx = i64::from(new_origin[0]) - i64::from(old_origin[0]);
    let dz = i64::from(new_origin[1]) - i64::from(old_origin[1]);
    let adx = dx.unsigned_abs();
    let adz = dz.unsigned_abs();
    if adx == 0 && adz == 0 {
        return 0;
    }
    if adx >= r || adz >= r {
        return r * r;
    }
    adx * r + adz * (r - adx)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn virtual_terrain_config_sanitizes_and_computes_toroidal_origins() {
        let cfg = VirtualTerrainConfig::new()
            .with_clipmap_levels(99)
            .with_tile_resolution(510)
            .with_finest_texel_size_m(f32::NAN)
            .with_triplanar_slope_range(0.75, 0.40)
            .with_debug_mode(TerrainVtDebugMode::TriplanarBlend)
            .sanitized();
        assert_eq!(cfg.clipmap_levels, MAX_TERRAIN_VT_CLIPMAP_LEVELS);
        assert_eq!(cfg.tile_resolution, 512);
        assert!((cfg.finest_texel_size_m - DEFAULT_TERRAIN_VT_FINEST_TEXEL_M).abs() < 1e-6);
        assert!(cfg.triplanar_slope_end > cfg.triplanar_slope_start);
        assert_eq!(cfg.debug_mode.as_u32(), 2);

        let vt = VirtualTerrainConfig::new()
            .with_tile_resolution(512)
            .with_finest_texel_size_m(0.5);
        assert_eq!(vt.toroidal_origin_for_camera([0.1, 0.1], 0), [-256, -256]);
        assert_eq!(vt.toroidal_origin_for_camera([0.2, 0.4], 0), [-256, -256]);
        assert_eq!(
            toroidal_delta_texels([-256, -256], [-256, -256], 512),
            0,
            "stationary camera updates 0 texels"
        );
        assert_eq!(
            toroidal_delta_texels([-256, -256], [-255, -256], 512),
            512,
            "1-texel X step updates exactly 1 border column"
        );
        assert_eq!(
            toroidal_delta_texels([-256, -256], [-255, -254], 512),
            512 + 2 * 511,
            "diagonal step updates disjoint column + row strips without double-counting corner"
        );
    }
}
