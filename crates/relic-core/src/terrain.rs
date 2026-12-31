//! Opt-in GPU Geometry Clipmaps / CDLOD terrain configuration ([`TerrainConfig`], [`HeightField`],
//! and [`TerrainPalette`]).
//!
//! Configured per [`crate::Scene`] via [`crate::Scene::with_terrain`] (or
//! [`crate::Scene::set_terrain`]) when the `terrain-clipmaps` feature is enabled.
//! `relic-render` renders the terrain with static nested morphing grid rings snapped to camera XZ
//! grid steps (zero per-frame CPU vertex rebuilds), vertex-shader 16-bit heightmap bilinear
//! sampling under `wgpu::Features::empty()`, analytic central-difference normals, PBR
//! Cook-Torrance slope/altitude splat shading, directional sun shadow sampling, and distance fog.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use glam::Vec3;

pub mod decal;
pub mod virtual_terrain;

pub use virtual_terrain::{
    DEFAULT_TERRAIN_VT_CLIPMAP_LEVELS, DEFAULT_TERRAIN_VT_FINEST_TEXEL_M,
    DEFAULT_TERRAIN_VT_TILE_RESOLUTION, DEFAULT_TRIPLANAR_SLOPE_END, DEFAULT_TRIPLANAR_SLOPE_START,
    MAX_TERRAIN_VT_CLIPMAP_LEVELS, MAX_TERRAIN_VT_TILE_RESOLUTION, MIN_TERRAIN_VT_CLIPMAP_LEVELS,
    MIN_TERRAIN_VT_TILE_RESOLUTION, TerrainDecal, TerrainDecalShape, TerrainVtDebugMode,
    VirtualTerrainConfig, hash_terrain_decals, toroidal_delta_texels,
};

use crate::color::{Rgb, hex_rgb, srgb_to_linear};
use crate::parallel::{available_threads, parallel_map_on};
use crate::world::Scene;

/// Minimum vertices per side for each clipmap ring grid.
pub const MIN_TERRAIN_GRID_RESOLUTION: u32 = 16;

/// Maximum vertices per side for each clipmap ring grid.
pub const MAX_TERRAIN_GRID_RESOLUTION: u32 = 256;

/// Minimum number of nested clipmap LOD rings.
pub const MIN_TERRAIN_RING_COUNT: u32 = 1;

/// Maximum number of nested clipmap LOD rings.
pub const MAX_TERRAIN_RING_COUNT: u32 = 10;

/// Minimum heightmap side length for [`HeightField::procedural`].
pub const MIN_HEIGHTFIELD_SIZE: u32 = 16;

/// Maximum heightmap side length for [`HeightField::procedural`].
pub const MAX_HEIGHTFIELD_SIZE: u32 = 2048;

/// Samples below which [`HeightField::procedural`] stays on the calling thread: about half a
/// millisecond of work.
const PARALLEL_HEIGHTFIELD_SAMPLES: usize = 64 * 64;

/// Heightfield rows a thread claims at a time.
const HEIGHTFIELD_ROW_BLOCK: usize = 4;

static NEXT_HEIGHTFIELD_ID: AtomicU64 = AtomicU64::new(1);

/// Deterministic 2D integer hash returning a value in `[0.0, 1.0]`.
#[inline]
fn hash_2d(ix: i32, iz: i32, seed: u64) -> f32 {
    let mut x = (ix as u32 as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ (iz as u32 as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9)
        ^ seed.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^= x >> 31;
    ((x >> 40) as f32) * (1.0 / 16_777_215.0)
}

/// Smooth quintic-interpolated 2D value noise in `[0.0, 1.0]`.
#[inline]
fn value_noise_2d(x: f32, z: f32, seed: u64) -> f32 {
    let ix = x.floor() as i32;
    let iz = z.floor() as i32;
    let fx = x - ix as f32;
    let fz = z - iz as f32;
    // Quintic Hermite curve for C2-continuous derivatives (no grid normal seams).
    let ux = fx * fx * fx * (fx * (fx * 6.0 - 15.0) + 10.0);
    let uz = fz * fz * fz * (fz * (fz * 6.0 - 15.0) + 10.0);
    let a = hash_2d(ix, iz, seed);
    let b = hash_2d(ix + 1, iz, seed);
    let c = hash_2d(ix, iz + 1, seed);
    let d = hash_2d(ix + 1, iz + 1, seed);
    let ab = a + (b - a) * ux;
    let cd = c + (d - c) * ux;
    ab + (cd - ab) * uz
}

/// Rotated 2D FBM noise in `[0.0, 1.0]`.
fn fbm_2d(mut x: f32, mut z: f32, octaves: u32, seed: u64) -> f32 {
    let mut sum = 0.0_f32;
    let mut amp = 0.5_f32;
    let mut norm = 0.0_f32;
    for i in 0..octaves {
        sum += amp * value_noise_2d(x, z, seed.wrapping_add(u64::from(i) * 1013));
        norm += amp;
        // 37-degree rotation + lacunarity 2.04 breaks axis-aligned artifacts.
        let nx = (0.8 * x - 0.6 * z) * 2.04 + 17.3;
        let nz = (0.6 * x + 0.8 * z) * 2.04 - 11.7;
        x = nx;
        z = nz;
        amp *= 0.5;
    }
    if norm > 0.0 { sum / norm } else { 0.0 }
}

/// Ridged multifractal noise in `[0.0, 1.0]` for sharp alpine crests and glacial ridges.
fn ridged_multifractal_2d(mut x: f32, mut z: f32, octaves: u32, seed: u64) -> f32 {
    let mut sum = 0.0_f32;
    let mut amp = 0.5_f32;
    let mut weight = 1.0_f32;
    let mut norm = 0.0_f32;
    for i in 0..octaves {
        let n = value_noise_2d(x, z, seed.wrapping_add(u64::from(i) * 2029));
        let ridge = 1.0 - (2.0 * n - 1.0).abs();
        let signal = ridge * ridge * weight;
        weight = (signal * 1.85).clamp(0.15, 1.0);
        sum += signal * amp;
        norm += amp;
        let nx = (0.8 * x + 0.6 * z) * 2.08 - 9.1;
        let nz = (-0.6 * x + 0.8 * z) * 2.08 + 14.7;
        x = nx;
        z = nz;
        amp *= 0.48;
    }
    if norm > 0.0 {
        (sum / norm).clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// 2D normalized heightfield (`[0.0, 1.0]`) shared between CPU queries and GPU clipmap rendering.
#[derive(Clone, Debug, PartialEq)]
pub struct HeightField {
    width: u32,
    height: u32,
    samples: Vec<f32>,
    content_id: u64,
}

impl HeightField {
    /// Creates a heightfield from row-major `samples` (`z * width + x`) in `[0.0, 1.0]`.
    ///
    /// Dimensions below `2` are clamped to `2`, missing samples are padded with `0.0`, and
    /// non-finite values are sanitized to `0.0`.
    pub fn new(width: u32, height: u32, mut samples: Vec<f32>) -> Self {
        let w = width.max(2);
        let h = height.max(2);
        let needed = (w as usize).saturating_mul(h as usize);
        samples.resize(needed, 0.0);
        for s in &mut samples {
            *s = if s.is_finite() {
                s.clamp(0.0, 1.0)
            } else {
                0.0
            };
        }
        Self {
            width: w,
            height: h,
            samples,
            content_id: NEXT_HEIGHTFIELD_ID.fetch_add(1, Ordering::Relaxed),
        }
    }

    /// Deterministically generates a procedural alpine valley and ridged-mountain heightfield
    /// (`size × size`, clamped to [`MIN_HEIGHTFIELD_SIZE`]`..=`[`MAX_HEIGHTFIELD_SIZE`]).
    pub fn procedural(size: u32, seed: u64) -> Self {
        Self::procedural_on(available_threads(), size, seed)
    }

    /// [`Self::procedural`] on at most `threads` threads.
    fn procedural_on(threads: usize, size: u32, seed: u64) -> Self {
        let n = size.clamp(MIN_HEIGHTFIELD_SIZE, MAX_HEIGHTFIELD_SIZE);
        let count = (n as usize).saturating_mul(n as usize);
        let inv = 1.0 / (n.saturating_sub(1).max(1) as f32);

        let row = |iz: usize| -> Vec<f32> {
            let v = iz as f32 * inv;
            let nz = v * 2.0 - 1.0;
            // Gentle winding alpine valley spine running roughly along Z.
            let valley_center_x = 0.14 * (nz * 3.1 + 0.4).sin() + 0.06 * (nz * 6.4).cos();
            let height_at = |ix: u32| {
                let u = ix as f32 * inv;
                let nx = u * 2.0 - 1.0;

                // Domain-warped coordinates for organic glacial ridges.
                let warp_x = (fbm_2d(u * 2.6, v * 2.6, 3, seed.wrapping_add(17)) - 0.5) * 0.35;
                let warp_z =
                    (fbm_2d(u * 2.6 + 5.2, v * 2.6 + 1.3, 3, seed.wrapping_add(53)) - 0.5) * 0.35;
                let wu = u + warp_x;
                let wv = v + warp_z;

                let base_fbm = fbm_2d(wu * 3.8, wv * 3.8, 5, seed);
                let ridges_macro =
                    ridged_multifractal_2d(wu * 4.8, wv * 4.8, 6, seed.wrapping_add(97));
                let ridges_detail =
                    ridged_multifractal_2d(u * 10.5, v * 10.5, 4, seed.wrapping_add(223));
                let micro = fbm_2d(u * 18.0, v * 18.0, 3, seed.wrapping_add(311));

                // Valley profile: rolling alpine meadow floor along the winding spine, rising into
                // sharp multi-ridge peaks on both flanks and a towering distant amphitheater.
                let dist_valley = (nx - valley_center_x).abs();
                let valley_wall = ((dist_valley - 0.04) / 0.46).clamp(0.0, 1.0);
                let valley_smooth = valley_wall * valley_wall * (3.0 - 2.0 * valley_wall);
                let headwall = ((-nz - 0.08) / 0.78).clamp(0.0, 1.0);
                let mountain_mask =
                    (valley_smooth * 0.88 + headwall * headwall * 0.65).clamp(0.0, 1.0);

                let floor_h = 0.03 + 0.07 * base_fbm + 0.035 * ridges_detail + 0.02 * micro;
                let peak_h = 0.10
                    + 0.28 * base_fbm
                    + 0.56 * ridges_macro
                    + 0.16 * ridges_detail
                    + 0.04 * micro;
                floor_h + (peak_h - floor_h) * mountain_mask
            };
            (0..n).map(height_at).collect()
        };
        let threads = if count >= PARALLEL_HEIGHTFIELD_SAMPLES {
            threads
        } else {
            1
        };
        let mut raw = Vec::with_capacity(count);
        for heights in parallel_map_on(threads, n as usize, HEIGHTFIELD_ROW_BLOCK, row) {
            raw.extend(heights);
        }
        let (min_h, max_h) = raw
            .iter()
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), &h| {
                (lo.min(h), hi.max(h))
            });

        let span = (max_h - min_h).max(1e-5);
        for h in &mut raw {
            *h = ((*h - min_h) / span).clamp(0.0, 1.0);
        }

        Self {
            width: n,
            height: n,
            samples: raw,
            content_id: NEXT_HEIGHTFIELD_ID.fetch_add(1, Ordering::Relaxed),
        }
    }

    /// Width in texels.
    #[inline]
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// Height in texels.
    #[inline]
    pub const fn height(&self) -> u32 {
        self.height
    }

    /// Row-major normalized height samples in `[0.0, 1.0]`.
    #[inline]
    pub fn samples(&self) -> &[f32] {
        &self.samples
    }

    /// Monotonic identity token used by `relic-render` to avoid re-uploading unchanged heightmaps.
    #[inline]
    pub const fn content_id(&self) -> u64 {
        self.content_id
    }

    /// Bilinearly samples the normalized height in `[0.0, 1.0]` at UV coordinates `(u, v)`.
    pub fn sample_normalized(&self, u: f32, v: f32) -> f32 {
        let u = if u.is_finite() {
            u.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let v = if v.is_finite() {
            v.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let max_x = self.width.saturating_sub(1);
        let max_z = self.height.saturating_sub(1);
        let gx = u * max_x as f32;
        let gz = v * max_z as f32;
        let x0 = (gx.floor() as u32).min(max_x);
        let z0 = (gz.floor() as u32).min(max_z);
        let x1 = (x0 + 1).min(max_x);
        let z1 = (z0 + 1).min(max_z);
        let fx = gx - x0 as f32;
        let fz = gz - z0 as f32;
        let w = self.width as usize;
        let h00 = self.samples[z0 as usize * w + x0 as usize];
        let h10 = self.samples[z0 as usize * w + x1 as usize];
        let h01 = self.samples[z1 as usize * w + x0 as usize];
        let h11 = self.samples[z1 as usize * w + x1 as usize];
        let top = h00 + (h10 - h00) * fx;
        let bot = h01 + (h11 - h01) * fx;
        top + (bot - top) * fz
    }

    /// Samples world-space height at `(x, z)` for a terrain centered at `(0, 0)` spanning
    /// `[-world_size / 2, +world_size / 2]` with peak elevation `max_height`.
    pub fn sample_height(&self, x: f32, z: f32, world_size: f32, max_height: f32) -> f32 {
        if !world_size.is_finite() || world_size <= 0.0 || !max_height.is_finite() {
            return 0.0;
        }
        let inv = 1.0 / world_size;
        let u = x * inv + 0.5;
        let v = z * inv + 0.5;
        self.sample_normalized(u, v) * max_height
    }

    /// Computes an analytic central-difference surface normal at world-space `(x, z)`.
    pub fn sample_normal(&self, x: f32, z: f32, world_size: f32, max_height: f32) -> Vec3 {
        if !world_size.is_finite() || world_size <= 0.0 {
            return Vec3::Y;
        }
        let eps = (world_size / self.width.max(self.height).max(2) as f32).max(1e-3);
        let hl = self.sample_height(x - eps, z, world_size, max_height);
        let hr = self.sample_height(x + eps, z, world_size, max_height);
        let hd = self.sample_height(x, z - eps, world_size, max_height);
        let hu = self.sample_height(x, z + eps, world_size, max_height);
        Vec3::new(hl - hr, 2.0 * eps, hd - hu).normalize_or(Vec3::Y)
    }
}

/// Slope/altitude splat palette for GPU terrain shading (all colors in linear RGB).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TerrainPalette {
    /// Low-altitude valley/riverbed sand albedo (linear RGB).
    pub sand_color: Rgb,
    /// Mid-altitude alpine meadow grass albedo (linear RGB).
    pub grass_color: Rgb,
    /// Steep cliff and scree rock albedo (linear RGB).
    pub rock_color: Rgb,
    /// High-altitude snow albedo (linear RGB).
    pub snow_color: Rgb,
    /// Normalized elevation `[0.0, 1.0]` below which sand/gravel blends in (default `0.13`).
    pub sandline: f32,
    /// Normalized elevation `[0.0, 1.0]` above which snow accumulates (default `0.58`).
    pub snowline: f32,
    /// Slope threshold (`1.0 - normal.y`, in `0.05..=0.95`) where rock takes over (default `0.34`).
    pub rock_slope: f32,
}

impl Default for TerrainPalette {
    fn default() -> Self {
        Self::new()
    }
}

impl TerrainPalette {
    /// Default sunlit alpine valley palette (warm riverbed gravel, lush alpine grass,
    /// weathered granite cliff rock, bright crisp snow).
    #[must_use]
    pub fn new() -> Self {
        Self {
            sand_color: srgb_to_linear(hex_rgb(0xb29e7e)),
            grass_color: srgb_to_linear(hex_rgb(0x3f6130)),
            rock_color: srgb_to_linear(hex_rgb(0x5a5550)),
            snow_color: srgb_to_linear(hex_rgb(0xf0f5fb)),
            sandline: 0.06,
            snowline: 0.56,
            rock_slope: 0.28,
        }
    }

    /// Sets the sand/gravel albedo from an sRGB `0xRRGGBB` hex literal.
    #[must_use]
    pub fn with_sand_hex(mut self, hex_srgb: u32) -> Self {
        self.sand_color = srgb_to_linear(hex_rgb(hex_srgb));
        self
    }

    /// Sets the alpine grass albedo from an sRGB `0xRRGGBB` hex literal.
    #[must_use]
    pub fn with_grass_hex(mut self, hex_srgb: u32) -> Self {
        self.grass_color = srgb_to_linear(hex_rgb(hex_srgb));
        self
    }

    /// Sets the cliff rock albedo from an sRGB `0xRRGGBB` hex literal.
    #[must_use]
    pub fn with_rock_hex(mut self, hex_srgb: u32) -> Self {
        self.rock_color = srgb_to_linear(hex_rgb(hex_srgb));
        self
    }

    /// Sets the snow albedo from an sRGB `0xRRGGBB` hex literal.
    #[must_use]
    pub fn with_snow_hex(mut self, hex_srgb: u32) -> Self {
        self.snow_color = srgb_to_linear(hex_rgb(hex_srgb));
        self
    }

    /// Sets the normalized sandline elevation (`0.0..=1.0`).
    #[must_use]
    pub const fn with_sandline(mut self, sandline: f32) -> Self {
        self.sandline = sandline;
        self
    }

    /// Sets the normalized snowline elevation (`0.0..=1.0`).
    #[must_use]
    pub const fn with_snowline(mut self, snowline: f32) -> Self {
        self.snowline = snowline;
        self
    }

    /// Sets the slope threshold (`1.0 - normal.y`) where exposed cliff rock dominates.
    #[must_use]
    pub const fn with_rock_slope(mut self, rock_slope: f32) -> Self {
        self.rock_slope = rock_slope;
        self
    }

    /// Returns a sanitized copy with finite clamped thresholds and non-negative colors.
    #[must_use]
    pub fn sanitized(self) -> Self {
        let clean_rgb = |c: Rgb| -> Rgb {
            [
                if c[0].is_finite() { c[0].max(0.0) } else { 0.0 },
                if c[1].is_finite() { c[1].max(0.0) } else { 0.0 },
                if c[2].is_finite() { c[2].max(0.0) } else { 0.0 },
            ]
        };
        Self {
            sand_color: clean_rgb(self.sand_color),
            grass_color: clean_rgb(self.grass_color),
            rock_color: clean_rgb(self.rock_color),
            snow_color: clean_rgb(self.snow_color),
            sandline: if self.sandline.is_finite() {
                self.sandline.clamp(0.0, 1.0)
            } else {
                0.13
            },
            snowline: if self.snowline.is_finite() {
                self.snowline.clamp(0.0, 1.0)
            } else {
                0.58
            },
            rock_slope: if self.rock_slope.is_finite() {
                self.rock_slope.clamp(0.05, 0.95)
            } else {
                0.34
            },
        }
    }
}

/// Opt-in GPU Geometry Clipmaps / CDLOD terrain configuration attached to [`Scene`].
///
/// Requires the `terrain-clipmaps` Cargo feature (default OFF so lean default/WASM builds pay
/// zero code size). When unset or `enabled == false`, `relic-render` compiles zero pipelines,
/// allocates zero VRAM, and incurs `0.000 ms` GPU cost.
#[derive(Clone, Debug, PartialEq)]
pub struct TerrainConfig {
    /// Whether the terrain clipmap pass executes each frame (default `true`).
    pub enabled: bool,
    /// Horizontal world-space span of the terrain in metres (default `2048.0`).
    pub world_size: f32,
    /// Maximum vertical elevation of the heightmap in metres (default `280.0`).
    pub max_height: f32,
    /// Vertices per side of each clipmap ring, rounded to a multiple of 4 in
    /// [`MIN_TERRAIN_GRID_RESOLUTION`]`..=`[`MAX_TERRAIN_GRID_RESOLUTION`] (default `64`).
    pub grid_resolution: u32,
    /// Number of nested clipmap LOD rings in
    /// [`MIN_TERRAIN_RING_COUNT`]`..=`[`MAX_TERRAIN_RING_COUNT`] (default `6`).
    pub ring_count: u32,
    /// Fraction of each ring's outer margin over which vertices smoothly morph onto the coarser
    /// ring grid (`0.05..=0.45`, default `0.25`).
    pub morph_range: f32,
    /// World-space XZ center of the terrain (default `[0.0, 0.0]`).
    pub origin: [f32; 2],
    /// Shared normalized heightmap sampled on both CPU and GPU.
    pub heightmap: Arc<HeightField>,
    /// Slope/altitude PBR splat palette.
    pub palette: TerrainPalette,
    /// Optional camera-centered toroidal clipmap virtual texture stack & slope-adaptive triplanar
    /// cliff projection (`None` by default so basic heightmap terrain allocates zero VT textures).
    pub virtual_terrain: Option<VirtualTerrainConfig>,
    /// World-space road ribbons, volcanic craters, and stone plazas baked directly into the
    /// clipmap virtual texture rings with zero extra per-pixel draw calls.
    pub decals: Vec<TerrainDecal>,
}

impl Default for TerrainConfig {
    fn default() -> Self {
        Self::new(Arc::new(HeightField::procedural(256, 42)))
    }
}

impl TerrainConfig {
    /// Creates an enabled km-scale alpine terrain configuration backed by `heightmap`.
    #[must_use]
    pub fn new(heightmap: Arc<HeightField>) -> Self {
        Self {
            enabled: true,
            world_size: 2048.0,
            max_height: 280.0,
            grid_resolution: 64,
            ring_count: 6,
            morph_range: 0.25,
            origin: [0.0, 0.0],
            heightmap,
            palette: TerrainPalette::default(),
            virtual_terrain: None,
            decals: Vec::new(),
        }
    }

    /// Returns a disabled [`TerrainConfig`] (`enabled = false`).
    #[must_use]
    pub fn disabled() -> Self {
        Self::default().with_enabled(false)
    }

    /// Enables or disables terrain rendering.
    #[must_use]
    pub const fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    /// Sets the horizontal world-space span in metres (`> 0.0`).
    #[must_use]
    pub const fn with_world_size(mut self, world_size: f32) -> Self {
        self.world_size = world_size;
        self
    }

    /// Sets the vertical elevation scale in metres (`>= 0.0`).
    #[must_use]
    pub const fn with_max_height(mut self, max_height: f32) -> Self {
        self.max_height = max_height;
        self
    }

    /// Sets the vertices per side of each clipmap ring (clamped and rounded to a multiple of 4).
    #[must_use]
    pub const fn with_grid_resolution(mut self, grid_resolution: u32) -> Self {
        self.grid_resolution = grid_resolution;
        self
    }

    /// Sets the number of nested clipmap LOD rings (`1..=10`).
    #[must_use]
    pub const fn with_ring_count(mut self, ring_count: u32) -> Self {
        self.ring_count = ring_count;
        self
    }

    /// Sets the ring-boundary morphing fraction (`0.05..=0.45`).
    #[must_use]
    pub const fn with_morph_range(mut self, morph_range: f32) -> Self {
        self.morph_range = morph_range;
        self
    }

    /// Sets the world-space XZ center of the terrain.
    #[must_use]
    pub const fn with_origin(mut self, x: f32, z: f32) -> Self {
        self.origin = [x, z];
        self
    }

    /// Replaces the heightmap backing this terrain.
    #[must_use]
    pub fn with_heightmap(mut self, heightmap: Arc<HeightField>) -> Self {
        self.heightmap = heightmap;
        self
    }

    /// Sets the slope/altitude splat palette.
    #[must_use]
    pub const fn with_palette(mut self, palette: TerrainPalette) -> Self {
        self.palette = palette;
        self
    }

    /// Convenience builder setting [`TerrainPalette::snowline`] (`0.0..=1.0`).
    #[must_use]
    pub const fn with_snowline(mut self, snowline: f32) -> Self {
        self.palette.snowline = snowline;
        self
    }

    /// Attaches a toroidal Clipmap Virtual Terrain & Slope-Adaptive Triplanar Cliff configuration.
    #[must_use]
    pub const fn with_virtual_terrain(mut self, virtual_terrain: VirtualTerrainConfig) -> Self {
        self.virtual_terrain = Some(virtual_terrain);
        self
    }

    /// Sets or clears (`None`) the Clipmap Virtual Terrain configuration.
    pub fn set_virtual_terrain(&mut self, virtual_terrain: Option<VirtualTerrainConfig>) {
        self.virtual_terrain = virtual_terrain;
    }

    /// Appends a world-space [`TerrainDecal`] baked into the clipmap virtual texture rings.
    #[must_use]
    pub fn with_decal(mut self, decal: TerrainDecal) -> Self {
        self.decals.push(decal);
        self
    }

    /// Replaces the world-space [`TerrainDecal`] list baked into the clipmap virtual texture rings.
    #[must_use]
    pub fn with_decals(mut self, decals: impl Into<Vec<TerrainDecal>>) -> Self {
        self.decals = decals.into();
        self
    }

    /// Replaces the world-space [`TerrainDecal`] list in place.
    pub fn set_decals(&mut self, decals: Vec<TerrainDecal>) {
        self.decals = decals;
    }

    /// Whether this configuration will draw anything on the GPU.
    #[inline]
    pub fn active(&self) -> bool {
        self.enabled && self.world_size.is_finite() && self.world_size > 0.0
    }

    /// Samples world-space terrain elevation at `(x, z)` for camera or physics placement.
    pub fn sample_height(&self, x: f32, z: f32) -> f32 {
        let ox = if self.origin[0].is_finite() {
            self.origin[0]
        } else {
            0.0
        };
        let oz = if self.origin[1].is_finite() {
            self.origin[1]
        } else {
            0.0
        };
        let max_h = if self.max_height.is_finite() {
            self.max_height.max(0.0)
        } else {
            0.0
        };
        self.heightmap
            .sample_height(x - ox, z - oz, self.world_size, max_h)
    }

    /// Samples the analytic central-difference terrain normal at world-space `(x, z)`.
    pub fn sample_normal(&self, x: f32, z: f32) -> Vec3 {
        let ox = if self.origin[0].is_finite() {
            self.origin[0]
        } else {
            0.0
        };
        let oz = if self.origin[1].is_finite() {
            self.origin[1]
        } else {
            0.0
        };
        let max_h = if self.max_height.is_finite() {
            self.max_height.max(0.0)
        } else {
            0.0
        };
        self.heightmap
            .sample_normal(x - ox, z - oz, self.world_size, max_h)
    }

    /// Returns a sanitized copy with clamped dimensions, multiple-of-4 grid resolution, and finite
    /// parameters safe for direct GPU upload.
    #[must_use]
    pub fn sanitized(&self) -> Self {
        let clamped_res = self
            .grid_resolution
            .clamp(MIN_TERRAIN_GRID_RESOLUTION, MAX_TERRAIN_GRID_RESOLUTION);
        let grid_resolution = ((clamped_res + 2) / 4 * 4)
            .clamp(MIN_TERRAIN_GRID_RESOLUTION, MAX_TERRAIN_GRID_RESOLUTION);
        Self {
            enabled: self.enabled,
            world_size: if self.world_size.is_finite() {
                self.world_size.max(4.0)
            } else {
                2048.0
            },
            max_height: if self.max_height.is_finite() {
                self.max_height.max(0.0)
            } else {
                280.0
            },
            grid_resolution,
            ring_count: self
                .ring_count
                .clamp(MIN_TERRAIN_RING_COUNT, MAX_TERRAIN_RING_COUNT),
            morph_range: if self.morph_range.is_finite() {
                self.morph_range.clamp(0.05, 0.45)
            } else {
                0.25
            },
            origin: [
                if self.origin[0].is_finite() {
                    self.origin[0]
                } else {
                    0.0
                },
                if self.origin[1].is_finite() {
                    self.origin[1]
                } else {
                    0.0
                },
            ],
            heightmap: Arc::clone(&self.heightmap),
            palette: self.palette.sanitized(),
            virtual_terrain: self.virtual_terrain.map(VirtualTerrainConfig::sanitized),
            decals: self.decals.iter().map(TerrainDecal::sanitized).collect(),
        }
    }
}

impl Scene {
    /// Attaches a GPU Geometry Clipmaps / CDLOD [`TerrainConfig`] to this scene.
    #[must_use]
    pub fn with_terrain(mut self, terrain: TerrainConfig) -> Self {
        self.terrain = Some(terrain);
        self
    }

    /// Sets or clears (`None`) the scene's [`TerrainConfig`].
    pub fn set_terrain(&mut self, terrain: Option<TerrainConfig>) {
        self.terrain = terrain;
    }

    /// Active [`TerrainConfig`], if configured.
    #[inline]
    pub fn terrain(&self) -> Option<&TerrainConfig> {
        self.terrain.as_ref()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn procedural_heightfield_is_deterministic_and_normalized() {
        let a = HeightField::procedural(64, 1337);
        let b = HeightField::procedural(64, 1337);
        assert_eq!(a.width(), 64);
        assert_eq!(a.height(), 64);
        assert_eq!(a.samples(), b.samples());
        assert_ne!(a.content_id(), b.content_id());
        let min = a.samples().iter().copied().fold(f32::INFINITY, f32::min);
        let max = a
            .samples()
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        assert!((min - 0.0).abs() < 1e-4, "min={min}");
        assert!((max - 1.0).abs() < 1e-4, "max={max}");
    }

    #[test]
    fn procedural_heights_do_not_depend_on_the_number_of_threads() {
        for size in [16, 63, 64, 130] {
            let serial = HeightField::procedural_on(1, size, 104_729);
            for threads in [2, 4, 10] {
                let field = HeightField::procedural_on(threads, size, 104_729);
                assert!(
                    serial
                        .samples()
                        .iter()
                        .zip(field.samples())
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "size {size} on {threads} threads"
                );
            }
        }
    }

    #[test]
    fn sample_height_and_normal_are_finite_and_upward() {
        let cfg = TerrainConfig::new(Arc::new(HeightField::procedural(64, 7)))
            .with_world_size(1024.0)
            .with_max_height(200.0);
        let h = cfg.sample_height(120.0, -85.0);
        assert!(h.is_finite() && (0.0..=200.0).contains(&h), "h={h}");
        let n = cfg.sample_normal(120.0, -85.0);
        assert!(n.is_finite() && n.y > 0.0, "n={n:?}");
        assert!((n.length() - 1.0).abs() < 1e-4);
    }

    #[test]
    fn terrain_config_sanitizes_hostile_values() {
        let hostile = TerrainConfig::new(Arc::new(HeightField::procedural(32, 1)))
            .with_world_size(f32::NAN)
            .with_max_height(-10.0)
            .with_grid_resolution(63)
            .with_ring_count(99)
            .with_morph_range(f32::INFINITY)
            .with_snowline(2.0);
        let clean = hostile.sanitized();
        assert_eq!(clean.grid_resolution % 4, 0);
        assert_eq!(clean.ring_count, MAX_TERRAIN_RING_COUNT);
        assert_eq!(clean.max_height, 0.0);
        assert!((clean.morph_range - 0.25).abs() < 1e-6);
        assert!((clean.palette.snowline - 1.0).abs() < 1e-6);
    }

    #[test]
    fn scene_terrain_roundtrip() {
        let mut scene = Scene::new();
        assert!(scene.terrain().is_none());
        let cfg = TerrainConfig::new(Arc::new(HeightField::procedural(32, 9)));
        scene.set_terrain(Some(cfg.clone()));
        assert_eq!(scene.terrain(), Some(&cfg));
        scene.set_terrain(None);
        assert!(scene.terrain().is_none());
    }
}
