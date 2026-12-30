//! CPU-side 2D RGBA8 textures ([`Texture2D`]), arena handles ([`TextureId`]), sampling modes
//! ([`TextureWrap`], [`TextureFilter`]), mip chains ([`full_mip_level_count`], [`mip_extent`]),
//! optional GPU block-compressed payloads ([`CompressedTexture`]), and deterministic procedural
//! texture generators.

use std::f32::consts::TAU;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use crate::color::{linear_channel_to_srgb, srgb_channel_to_linear};

mod compressed;
mod pack;
mod release;
mod streaming;

pub use compressed::{CompressedFamily, CompressedFormat, CompressedTexture};
pub use release::TextureLife;
pub use streaming::{
    DEFAULT_STREAMING_EVICT_AFTER_FRAMES, DEFAULT_STREAMING_MIN_RESIDENT_DIM,
    DEFAULT_STREAMING_UPLOAD_BUDGET_BYTES, DEFAULT_STREAMING_VRAM_BUDGET_BYTES,
    TextureStreamingConfig, TextureStreamingStats, desired_mip_level,
    projected_aabb_instance_footprint_px, projected_texture_footprint_px,
};

/// Largest anisotropic filtering ratio accepted by [`Texture2D::with_anisotropy`].
pub const MAX_ANISOTROPY: u8 = 16;

static NEXT_CONTENT_ID: AtomicU64 = AtomicU64::new(1);

/// A new revision number, in an allocation that the texture and its clones share: once the last of
/// them is dropped, a [`TextureLife`] made from it says so.
#[inline]
fn next_content_id() -> Arc<u64> {
    Arc::new(NEXT_CONTENT_ID.fetch_add(1, Ordering::Relaxed))
}

#[inline]
const fn hex_rgba8(hex: u32, alpha: u8) -> [u8; 4] {
    [
        ((hex >> 16) & 0xff) as u8,
        ((hex >> 8) & 0xff) as u8,
        (hex & 0xff) as u8,
        alpha,
    ]
}

/// Handle to a [`Texture2D`] registered in a [`crate::Scene`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TextureId(u32);

impl TextureId {
    /// Constructs a [`TextureId`] from a zero-based raw arena index.
    #[inline]
    pub const fn from_raw(raw: u32) -> Self {
        Self(raw)
    }

    /// Zero-based `u32` arena index of this texture.
    #[inline]
    pub const fn raw(self) -> u32 {
        self.0
    }

    /// Zero-based `usize` arena index of this texture.
    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// UV address wrapping behavior when sampling outside `0.0..=1.0`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum TextureWrap {
    /// Tile the texture repeatedly across integer UV boundaries.
    #[default]
    Repeat,
    /// Clamp UV coordinates to the `[0.0, 1.0]` edge texels.
    ClampToEdge,
    /// Tile with alternating mirrored copies at integer UV boundaries.
    MirrorRepeat,
}

/// Texel magnification and minification sampling filter.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum TextureFilter {
    /// Bilinear texel interpolation.
    #[default]
    Linear,
    /// Crisp nearest-neighbor point sampling.
    Nearest,
}

/// Number of levels in a full mip chain for a `width × height` image, counting the base level
/// and halving down to `1 × 1` (`1` for a `1 × 1` or zero-sized image).
#[inline]
pub const fn full_mip_level_count(width: u32, height: u32) -> u32 {
    let longest = if width > height { width } else { height };
    if longest == 0 {
        1
    } else {
        u32::BITS - longest.leading_zeros()
    }
}

/// Dimensions of mip `level` of a `width × height` image (`level = 0` is the base image); each
/// level halves both axes, rounding down and clamping to `>= 1`.
#[inline]
pub const fn mip_extent(width: u32, height: u32, level: u32) -> (u32, u32) {
    if level >= u32::BITS {
        return (1, 1);
    }
    let (w, h) = (width >> level, height >> level);
    (if w == 0 { 1 } else { w }, if h == 0 { 1 } else { h })
}

pub(crate) fn srgb_decode_table() -> &'static [f32; 256] {
    static TABLE: OnceLock<[f32; 256]> = OnceLock::new();
    TABLE.get_or_init(|| std::array::from_fn(|i| srgb_channel_to_linear(i as f32 / 255.0)))
}

/// Source texels that destination texel `i` covers along one axis when `src_len` texels are
/// reduced to `dst_len`: the first one, and the share of the destination's footprint that it and
/// the next two take up. Halving covers two texels exactly; an odd source length covers three,
/// the outer ones in part.
fn axis_footprint(i: usize, src_len: usize, dst_len: usize) -> (usize, [f32; 3]) {
    let first = i * src_len / dst_len;
    let weights = std::array::from_fn(|k| {
        let texel = first + k;
        let lo = (i * src_len).max(texel * dst_len);
        let hi = ((i + 1) * src_len).min((texel + 1) * dst_len);
        hi.saturating_sub(lo) as f32 / src_len as f32
    });
    (first, weights)
}

/// Box-filters a tightly packed RGBA8 image from `(sw, sh)` down to its next mip level
/// `(dw, dh)`, weighting every source texel by the area of it the destination texel covers.
/// Color channels are averaged in linear light when `srgb` is set; alpha is always averaged as
/// stored.
fn downsample_rgba8(src: &[u8], (sw, sh): (u32, u32), (dw, dh): (u32, u32), srgb: bool) -> Vec<u8> {
    let table = srgb_decode_table();
    let (sw, sh, dw, dh) = (sw as usize, sh as usize, dw as usize, dh as usize);
    let columns: Vec<_> = (0..dw).map(|x| axis_footprint(x, sw, dw)).collect();
    let mut out = Vec::with_capacity(dw * dh * 4);
    for y in 0..dh {
        let (first_row, row_weights) = axis_footprint(y, sh, dh);
        for &(first_col, col_weights) in &columns {
            let mut sum = [0.0_f32; 4];
            for (sy, wy) in (first_row..).zip(row_weights) {
                for (sx, wx) in (first_col..).zip(col_weights) {
                    let weight = wx * wy;
                    if weight <= 0.0 {
                        continue;
                    }
                    let px = &src[(sy * sw + sx) * 4..][..4];
                    for c in 0..3 {
                        sum[c] += weight
                            * if srgb {
                                table[px[c] as usize]
                            } else {
                                f32::from(px[c]) / 255.0
                            };
                    }
                    sum[3] += weight * f32::from(px[3]) / 255.0;
                }
            }
            for (c, mean) in sum.into_iter().enumerate() {
                let encoded = if srgb && c < 3 {
                    linear_channel_to_srgb(mean)
                } else {
                    mean
                };
                out.push((encoded.clamp(0.0, 1.0) * 255.0).round() as u8);
            }
        }
    }
    out
}

/// Immutable, cheaply cloneable (`Arc`-backed) 8-bit RGBA 2D image with sampling metadata.
///
/// Each newly created or modified [`Texture2D`] receives a monotonically increasing
/// [`Texture2D::content_id`] so GPU renderers can detect [`crate::Scene::replace_texture`] updates
/// in `O(1)` without hashing pixel buffers every frame.
///
/// # Mipmaps and anisotropy
///
/// [`TextureFilter::Linear`] textures are minified through a mip chain. By default
/// ([`Self::generate_mipmaps`] is `true`) the renderer builds the chain on upload; a chain
/// supplied with [`Self::with_mip_levels`] or built on the CPU with [`Self::with_cpu_mipmaps`] is
/// uploaded as-is instead. [`TextureFilter::Nearest`] textures always sample the base level.
/// Anisotropic filtering is opt-in per texture via [`Self::with_anisotropy`].
///
/// A chain adds about a third to the GPU memory of a square texture, and up to as much again as
/// the base level for a one-texel-wide strip. A texture that is replaced every frame has its chain rebuilt
/// every frame; opt out with [`Self::with_generate_mipmaps`] for such textures.
///
/// Color and alpha are averaged separately (straight alpha). Where transparent texels border
/// opaque ones, the color stored under the transparent texels blends into the lower levels, and
/// the opaque area of an alpha cutout shrinks with distance.
///
/// # Memory
///
/// A texture holds its pixels in main memory for as long as it lives, next to the renderer's copy
/// on the GPU. A host that is short of main memory (a browser) can have the renderer keep that copy
/// and let go of the pixels: see [`Self::release_pixels`].
///
/// The renderer samples all of a material's maps with the sampler of the first map it has
/// (albedo, then normal, roughness, emissive, occlusion), so that map's wrap mode, filter and
/// anisotropy apply to the others.
#[derive(Clone, Debug)]
pub struct Texture2D {
    width: u32,
    height: u32,
    rgba: Arc<[u8]>,
    /// Precomputed mip levels `1..`, each tightly packed RGBA8 at [`mip_extent`] of that level.
    mips: Arc<[Arc<[u8]>]>,
    /// The same image as GPU block-compressed levels, when the source provided them.
    compressed: Option<CompressedTexture>,
    /// Whether `mips` came from [`Self::with_cpu_mipmaps`] and so follows the transfer flag.
    mips_from_cpu_filter: bool,
    generate_mipmaps: bool,
    anisotropy: u8,
    srgb: bool,
    wrap: TextureWrap,
    filter: TextureFilter,
    content_id: Arc<u64>,
}

impl PartialEq for Texture2D {
    fn eq(&self, other: &Self) -> bool {
        self.width == other.width
            && self.height == other.height
            && self.srgb == other.srgb
            && self.wrap == other.wrap
            && self.filter == other.filter
            && self.generate_mipmaps == other.generate_mipmaps
            && self.mips_from_cpu_filter == other.mips_from_cpu_filter
            && self.anisotropy == other.anisotropy
            && (self.content_id == other.content_id
                || (self.has_pixels()
                    && other.has_pixels()
                    && (Arc::ptr_eq(&self.rgba, &other.rgba) || self.rgba[..] == other.rgba[..])
                    && (Arc::ptr_eq(&self.mips, &other.mips) || self.mips[..] == other.mips[..])
                    && match (&self.compressed, &other.compressed) {
                        (Some(a), Some(b)) => a.same_content(b),
                        (None, None) => true,
                        _ => false,
                    }))
    }
}

impl Eq for Texture2D {}

pub(crate) struct CookedTextureParts {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) rgba: Vec<u8>,
    pub(crate) mips: Vec<Vec<u8>>,
    pub(crate) compressed: Option<CompressedTexture>,
    pub(crate) mips_from_cpu_filter: bool,
    pub(crate) generate_mipmaps: bool,
    pub(crate) anisotropy: u8,
    pub(crate) srgb: bool,
    pub(crate) wrap: TextureWrap,
    pub(crate) filter: TextureFilter,
}

impl Texture2D {
    pub(crate) fn from_cooked_parts(parts: CookedTextureParts) -> Option<Self> {
        if parts.width == 0 || parts.height == 0 {
            return None;
        }
        let expected_base = (parts.width as usize)
            .checked_mul(parts.height as usize)?
            .checked_mul(4)?;
        if parts.rgba.len() != expected_base {
            return None;
        }
        let max_extra = (full_mip_level_count(parts.width, parts.height) - 1) as usize;
        if parts.mips.len() > max_extra {
            return None;
        }
        let mut stored_mips: Vec<Arc<[u8]>> = Vec::with_capacity(parts.mips.len());
        for (idx, level_bytes) in parts.mips.into_iter().enumerate() {
            let (mw, mh) = mip_extent(parts.width, parts.height, (idx + 1) as u32);
            let expected_mip = (mw as usize).checked_mul(mh as usize)?.checked_mul(4)?;
            if level_bytes.len() != expected_mip {
                return None;
            }
            stored_mips.push(Arc::from(level_bytes));
        }
        if let Some(comp) = &parts.compressed
            && (comp.width() != parts.width || comp.height() != parts.height)
        {
            return None;
        }
        Some(Self {
            width: parts.width,
            height: parts.height,
            rgba: Arc::from(parts.rgba),
            mips_from_cpu_filter: parts.mips_from_cpu_filter && !stored_mips.is_empty(),
            mips: Arc::from(stored_mips),
            compressed: parts.compressed,
            generate_mipmaps: parts.generate_mipmaps,
            anisotropy: parts.anisotropy.clamp(1, MAX_ANISOTROPY),
            srgb: parts.srgb,
            wrap: parts.wrap,
            filter: parts.filter,
            content_id: next_content_id(),
        })
    }

    /// Creates an sRGB RGBA8 texture when `width > 0`, `height > 0`, and `rgba` contains exactly
    /// `width * height * 4` bytes.
    pub fn try_from_rgba8(width: u32, height: u32, rgba: impl Into<Vec<u8>>) -> Option<Self> {
        if width == 0 || height == 0 {
            return None;
        }
        let expected = (width as usize)
            .checked_mul(height as usize)?
            .checked_mul(4)?;
        let bytes = rgba.into();
        if bytes.len() != expected {
            return None;
        }
        Some(Self {
            width,
            height,
            rgba: Arc::from(bytes),
            mips: Arc::from([]),
            compressed: None,
            mips_from_cpu_filter: false,
            generate_mipmaps: true,
            anisotropy: 1,
            srgb: true,
            wrap: TextureWrap::Repeat,
            filter: TextureFilter::Linear,
            content_id: next_content_id(),
        })
    }

    /// Creates an sRGB RGBA8 texture, falling back to a `1 × 1` opaque white texture if the
    /// dimensions are zero or `rgba` does not contain `width * height * 4` bytes.
    pub fn from_rgba8(width: u32, height: u32, rgba: impl Into<Vec<u8>>) -> Self {
        Self::try_from_rgba8(width, height, rgba)
            .unwrap_or_else(|| Self::solid_rgba8([255, 255, 255, 255], true))
    }

    /// Creates a linear-data RGBA8 texture (`srgb = false`, suitable for normal or roughness maps),
    /// falling back to a `1 × 1` opaque white linear texture if the input dimensions or byte count
    /// are invalid.
    pub fn from_linear_rgba8(width: u32, height: u32, rgba: impl Into<Vec<u8>>) -> Self {
        Self::try_from_rgba8(width, height, rgba)
            .map(|mut t| {
                t.srgb = false;
                t
            })
            .unwrap_or_else(|| Self::solid_rgba8([255, 255, 255, 255], false))
    }

    /// Creates a `1 × 1` single-pixel RGBA8 texture.
    pub fn solid_rgba8(rgba: [u8; 4], srgb: bool) -> Self {
        Self {
            width: 1,
            height: 1,
            rgba: Arc::from(rgba.as_slice()),
            mips: Arc::from([]),
            compressed: None,
            mips_from_cpu_filter: false,
            generate_mipmaps: true,
            anisotropy: 1,
            srgb,
            wrap: TextureWrap::Repeat,
            filter: TextureFilter::Linear,
            content_id: next_content_id(),
        }
    }

    /// Generates a deterministic `size × size` two-tone sRGB checkerboard (`srgb = true`) with
    /// `cells × cells` tiles colored by `0xRRGGBB` literals `hex_a` and `hex_b`.
    pub fn checkerboard(size: u32, cells: u32, hex_a: u32, hex_b: u32) -> Self {
        let size = size.max(1);
        let cells = cells.max(1);
        let a = hex_rgba8(hex_a, 255);
        let b = hex_rgba8(hex_b, 255);
        let mut bytes = Vec::with_capacity((size as usize) * (size as usize) * 4);
        for y in 0..size {
            let cy = (u64::from(y) * u64::from(cells)) / u64::from(size);
            for x in 0..size {
                let cx = (u64::from(x) * u64::from(cells)) / u64::from(size);
                let px = if (cx + cy) & 1 == 0 { a } else { b };
                bytes.extend_from_slice(&px);
            }
        }
        Self::from_rgba8(size, size, bytes)
    }

    /// Generates a deterministic `size × size` sRGB UV debug grid (`srgb = true`) with `cells`
    /// subdivisions and `line_px`-pixel grid lines in `line_hex` over `bg_hex`.
    pub fn uv_grid(size: u32, cells: u32, line_px: u32, line_hex: u32, bg_hex: u32) -> Self {
        let size = size.max(1);
        let cells = cells.max(1);
        let line = hex_rgba8(line_hex, 255);
        let bg = hex_rgba8(bg_hex, 255);
        let half_lo = u64::from(line_px.div_ceil(2));
        let half_hi = u64::from(line_px / 2);
        let size64 = u64::from(size);
        let cells64 = u64::from(cells);

        let is_grid_line = |coord: u32| -> bool {
            if line_px == 0 {
                return false;
            }
            let c = u64::from(coord);
            let cell = (c * cells64) / size64;
            let start = (cell * size64).div_ceil(cells64);
            let end = ((cell + 1) * size64).div_ceil(cells64);
            c < start.saturating_add(half_lo) || c.saturating_add(half_hi) >= end
        };

        let mut bytes = Vec::with_capacity((size as usize) * (size as usize) * 4);
        for y in 0..size {
            let y_line = is_grid_line(y);
            for x in 0..size {
                let px = if y_line || is_grid_line(x) { line } else { bg };
                bytes.extend_from_slice(&px);
            }
        }
        Self::from_rgba8(size, size, bytes)
    }

    /// Generates a deterministic `size × size` sRGB radial glow sprite texture (`srgb = true`)
    /// tinted with `hex_srgb` whose alpha smoothly falls to `0` at all outer edges.
    pub fn radial_glow(size: u32, hex_srgb: u32, falloff: f32) -> Self {
        let size = size.max(1);
        let falloff = falloff.max(0.05);
        let [r, g, b, _] = hex_rgba8(hex_srgb, 255);
        if size == 1 {
            return Self::solid_rgba8([r, g, b, 255], true);
        }
        let denom = (size - 1) as f32;
        let mut bytes = Vec::with_capacity((size as usize) * (size as usize) * 4);
        for y in 0..size {
            let ny = (y as f32 / denom) * 2.0 - 1.0;
            for x in 0..size {
                let nx = (x as f32 / denom) * 2.0 - 1.0;
                let r2 = (nx * nx + ny * ny).min(1.0);
                let alpha = ((1.0 - r2).powf(falloff).clamp(0.0, 1.0) * 255.0).round() as u8;
                bytes.extend_from_slice(&[r, g, b, alpha]);
            }
        }
        Self::from_rgba8(size, size, bytes)
    }

    /// Generates a deterministic `size × size` tangent-space wave normal map (`srgb = false`)
    /// with unit-length `+Z` normals encoded as `(nx * 0.5 + 0.5, ny * 0.5 + 0.5, nz * 0.5 + 0.5, 1.0)`.
    pub fn normal_wave(size: u32, cycles: f32, strength: f32) -> Self {
        let size = size.max(1);
        let inv = 1.0 / size as f32;
        let mut bytes = Vec::with_capacity((size as usize) * (size as usize) * 4);
        for y in 0..size {
            let v = (y as f32 + 0.5) * inv;
            let dy = -strength * (TAU * cycles * v).cos();
            for x in 0..size {
                let u = (x as f32 + 0.5) * inv;
                let dx = -strength * (TAU * cycles * u).cos();
                let len = (dx * dx + dy * dy + 1.0).sqrt();
                let nx = dx / len;
                let ny = dy / len;
                let nz = 1.0 / len;
                let r = ((nx * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
                let g = ((ny * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
                let b = ((nz * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
                bytes.extend_from_slice(&[r, g, b, 255]);
            }
        }
        Self::from_linear_rgba8(size, size, bytes)
    }

    /// Generates a deterministic `size × size` linear grayscale roughness checkerboard
    /// (`srgb = false`) alternating perceptual roughness values `rough_a` and `rough_b` (`0.0..=1.0`).
    pub fn roughness_checker(size: u32, cells: u32, rough_a: f32, rough_b: f32) -> Self {
        let size = size.max(1);
        let cells = cells.max(1);
        let va = (rough_a.clamp(0.0, 1.0) * 255.0).round() as u8;
        let vb = (rough_b.clamp(0.0, 1.0) * 255.0).round() as u8;
        let a = [va, va, va, 255];
        let b = [vb, vb, vb, 255];
        let mut bytes = Vec::with_capacity((size as usize) * (size as usize) * 4);
        for y in 0..size {
            let cy = (u64::from(y) * u64::from(cells)) / u64::from(size);
            for x in 0..size {
                let cx = (u64::from(x) * u64::from(cells)) / u64::from(size);
                let px = if (cx + cy) & 1 == 0 { a } else { b };
                bytes.extend_from_slice(&px);
            }
        }
        Self::from_linear_rgba8(size, size, bytes)
    }

    /// Replaces the UV wrapping mode and refreshes [`Self::content_id`].
    #[must_use]
    pub fn with_wrap(mut self, wrap: TextureWrap) -> Self {
        self.wrap = wrap;
        self.content_id = next_content_id();
        self
    }

    /// Replaces the magnification/minification filter and refreshes [`Self::content_id`].
    #[must_use]
    pub fn with_filter(mut self, filter: TextureFilter) -> Self {
        self.filter = filter;
        self.content_id = next_content_id();
        self
    }

    /// Whether the smaller levels were made by [`Self::with_cpu_mipmaps`], so that they follow the
    /// sRGB flag. Still known after [`Self::release_pixels`].
    #[inline]
    pub const fn has_cpu_mipmaps(&self) -> bool {
        self.mips_from_cpu_filter
    }

    /// Replaces the sRGB transfer flag and refreshes [`Self::content_id`].
    ///
    /// A chain built by [`Self::with_cpu_mipmaps`] is rebuilt for the new flag, because it decides
    /// how colors are averaged. Levels supplied with [`Self::with_mip_levels`] are kept as they
    /// are.
    ///
    /// Block-compressed levels ([`Self::compressed`]) are kept, except when such a rebuild
    /// happens under a compressed chain of more than one level: its smaller levels hold the old
    /// chain, so it is dropped like in [`Self::with_cpu_mipmaps`].
    #[must_use]
    pub fn with_srgb(mut self, srgb: bool) -> Self {
        let rebuild = self.mips_from_cpu_filter && self.srgb != srgb;
        self.srgb = srgb;
        self.content_id = next_content_id();
        if rebuild {
            // A single compressed level does not depend on the flag and survives the rebuild.
            // Further levels hold the chain being replaced, so a longer payload is dropped.
            let compressed = self
                .compressed
                .take()
                .filter(|compressed| compressed.level_count() == 1);
            let mut rebuilt = self.with_cpu_mipmaps();
            rebuilt.compressed = compressed;
            rebuilt
        } else {
            self
        }
    }

    /// Supplies precomputed mip levels `1..` (each a tightly packed RGBA8 image sized
    /// [`mip_extent`] of its level) and refreshes [`Self::content_id`].
    ///
    /// Returns `None` when a level has the wrong byte count or more levels are supplied than a
    /// full chain down to `1 × 1` holds. A shorter chain is valid: the renderer then samples no
    /// level beyond the last one supplied. An empty iterator removes any stored chain.
    ///
    /// Any block-compressed levels ([`Self::compressed`]) are dropped, because they hold the
    /// previous mip chain and a renderer would prefer them over the levels supplied here.
    /// Attach them again afterwards with [`Self::try_with_compressed`] if they match.
    pub fn try_with_mip_levels<I, L>(mut self, levels: I) -> Option<Self>
    where
        I: IntoIterator<Item = L>,
        L: Into<Vec<u8>>,
    {
        let max_extra = full_mip_level_count(self.width, self.height) - 1;
        let mut stored: Vec<Arc<[u8]>> = Vec::new();
        for (level, bytes) in (1_u32..).zip(levels) {
            if level > max_extra {
                return None;
            }
            let (w, h) = mip_extent(self.width, self.height, level);
            let bytes: Vec<u8> = bytes.into();
            if bytes.len() != (w as usize) * (h as usize) * 4 {
                return None;
            }
            stored.push(Arc::from(bytes));
        }
        self.mips = Arc::from(stored);
        self.mips_from_cpu_filter = false;
        self.compressed = None;
        self.content_id = next_content_id();
        Some(self)
    }

    /// Supplies precomputed mip levels like [`Self::try_with_mip_levels`] (dropping any
    /// block-compressed levels), keeping the texture unchanged (apart from a fresh
    /// [`Self::content_id`]) when the levels are invalid.
    #[must_use]
    pub fn with_mip_levels<I, L>(self, levels: I) -> Self
    where
        I: IntoIterator<Item = L>,
        L: Into<Vec<u8>>,
    {
        let fallback = self.clone();
        self.try_with_mip_levels(levels).unwrap_or_else(|| {
            let mut tex = fallback;
            tex.content_id = next_content_id();
            tex
        })
    }

    /// Attaches GPU block-compressed levels (level `0` first) holding the same image as the
    /// RGBA8 pixels, and refreshes [`Self::content_id`].
    ///
    /// A renderer whose device supports `format` uploads these blocks as they are, which keeps
    /// the texture compressed in GPU memory; every other renderer uses the RGBA8 pixels. The
    /// caller is responsible for both representations showing the same image and for supplying
    /// as many compressed levels as the RGBA8 mip chain has. Call this after the mip builders:
    /// [`Self::with_mip_levels`] and [`Self::with_cpu_mipmaps`] drop the blocks again.
    ///
    /// Returns `None` when the levels do not fit the texture (see [`CompressedTexture::try_new`]).
    pub fn try_with_compressed<I, L>(mut self, format: CompressedFormat, levels: I) -> Option<Self>
    where
        I: IntoIterator<Item = L>,
        L: Into<Vec<u8>>,
    {
        self.compressed = Some(CompressedTexture::try_new(
            format,
            self.width,
            self.height,
            levels,
        )?);
        self.content_id = next_content_id();
        Some(self)
    }

    /// Drops any block-compressed levels, keeping only the RGBA8 pixels, and refreshes
    /// [`Self::content_id`]. Use it to save CPU memory when the texture will never be uploaded
    /// compressed: next to RGBA8 the blocks add a quarter for BC3 / BC7 and an eighth for BC1.
    #[must_use]
    pub fn without_compressed(mut self) -> Self {
        self.compressed = None;
        self.content_id = next_content_id();
        self
    }

    /// Builds the full mip chain down to `1 × 1` on the CPU with an area-weighted box filter
    /// (averaging color in linear light for sRGB textures), stores it as the precomputed chain,
    /// and refreshes [`Self::content_id`].
    ///
    /// The result does not depend on the GPU or its driver; use it where reproducible mips
    /// matter or to avoid GPU mip generation on upload. The renderer's own generator applies the
    /// same filter and agrees to within rounding.
    ///
    /// Any block-compressed levels ([`Self::compressed`]) are dropped, because they hold a
    /// different mip chain that a renderer would prefer over this one.
    #[must_use]
    pub fn with_cpu_mipmaps(mut self) -> Self {
        if !self.has_pixels() {
            return self;
        }
        let count = full_mip_level_count(self.width, self.height);
        let mut levels: Vec<Arc<[u8]>> = Vec::with_capacity(count as usize - 1);
        let mut size = (self.width, self.height);
        for level in 1..count {
            let next = mip_extent(self.width, self.height, level);
            let src: &[u8] = levels.last().map_or(&self.rgba, |prev| prev);
            let bytes = downsample_rgba8(src, size, next, self.srgb);
            levels.push(Arc::from(bytes));
            size = next;
        }
        self.mips = Arc::from(levels);
        self.mips_from_cpu_filter = true;
        self.compressed = None;
        self.content_id = next_content_id();
        self
    }

    /// Sets whether the renderer builds missing mip levels on upload (default `true`) and
    /// refreshes [`Self::content_id`]. Ignored when a precomputed chain is stored.
    #[must_use]
    pub fn with_generate_mipmaps(mut self, generate: bool) -> Self {
        self.generate_mipmaps = generate;
        self.content_id = next_content_id();
        self
    }

    /// Sets the maximum anisotropic filtering ratio, clamped to `1..=`[`MAX_ANISOTROPY`]
    /// (default `1`, which disables it), and refreshes [`Self::content_id`].
    ///
    /// Applies to [`TextureFilter::Linear`] textures only, and is limited to what the GPU
    /// supports. Higher ratios keep surfaces sharp at grazing angles at a higher sampling cost.
    /// Within a material it takes effect through the first map the material has (see the type
    /// docs).
    #[must_use]
    pub fn with_anisotropy(mut self, anisotropy: u8) -> Self {
        self.anisotropy = anisotropy.clamp(1, MAX_ANISOTROPY);
        self.content_id = next_content_id();
        self
    }

    /// Monotonically assigned revision identifier for GPU upload caching.
    #[inline]
    pub fn content_id(&self) -> u64 {
        *self.content_id
    }

    /// Texture width in texels (`>= 1`).
    #[inline]
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Texture height in texels (`>= 1`).
    #[inline]
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Address and size of every allocation the pixels are kept in.
    pub(crate) fn allocations(&self) -> impl Iterator<Item = (*const u8, usize)> + '_ {
        std::iter::once(&self.rgba)
            .chain(self.mips.iter())
            .chain(self.compressed.iter().flat_map(CompressedTexture::levels))
            .filter(|bytes| !bytes.is_empty())
            .map(|bytes| (bytes.as_ptr(), bytes.len()))
    }

    /// Raw tightly-packed `width * height * 4` RGBA8 pixel bytes; empty once
    /// [`Self::release_pixels`] has dropped them.
    #[inline]
    pub fn rgba(&self) -> &[u8] {
        &self.rgba
    }

    /// The image as GPU block-compressed levels, when attached with
    /// [`Self::try_with_compressed`].
    #[inline]
    pub fn compressed(&self) -> Option<&CompressedTexture> {
        self.compressed.as_ref()
    }

    /// Number of stored levels: `1` for the base image plus any precomputed mip levels.
    #[inline]
    pub fn mip_level_count(&self) -> u32 {
        1 + self.mips.len() as u32
    }

    /// Tightly packed RGBA8 bytes of stored mip `level` (`0` is [`Self::rgba`]), or `None` past
    /// [`Self::mip_level_count`].
    #[inline]
    pub fn mip_level(&self, level: u32) -> Option<&[u8]> {
        match level.checked_sub(1) {
            None => Some(&self.rgba),
            Some(i) => self.mips.get(i as usize).map(|bytes| &bytes[..]),
        }
    }

    /// Dimensions of mip `level` (see [`mip_extent`]).
    #[inline]
    pub fn mip_size(&self, level: u32) -> (u32, u32) {
        mip_extent(self.width, self.height, level)
    }

    /// Whether the renderer builds missing mip levels on upload.
    #[inline]
    pub fn generate_mipmaps(&self) -> bool {
        self.generate_mipmaps
    }

    /// Maximum anisotropic filtering ratio (`1..=`[`MAX_ANISOTROPY`]; `1` disables it).
    #[inline]
    pub fn anisotropy(&self) -> u8 {
        self.anisotropy
    }

    /// Whether RGB channels are sRGB-encoded (`true` for albedo/emissive, `false` for linear data maps).
    #[inline]
    pub fn srgb(&self) -> bool {
        self.srgb
    }

    /// UV address wrapping mode.
    #[inline]
    pub fn wrap(&self) -> TextureWrap {
        self.wrap
    }

    /// Sampling interpolation filter.
    #[inline]
    pub fn filter(&self) -> TextureFilter {
        self.filter
    }
}

#[cfg(test)]
mod tests {
    use glam::Vec3;

    use super::*;

    #[test]
    fn texture_validation_and_fallback_never_panic() {
        assert!(Texture2D::try_from_rgba8(0, 4, vec![]).is_none());
        assert!(Texture2D::try_from_rgba8(2, 2, vec![0; 15]).is_none());

        let fallback = Texture2D::from_rgba8(4, 4, vec![1, 2, 3]);
        assert_eq!((fallback.width(), fallback.height()), (1, 1));
        assert_eq!(fallback.rgba(), &[255, 255, 255, 255]);
        assert!(fallback.srgb());

        let lin = Texture2D::from_linear_rgba8(1, 1, vec![10, 20, 30, 255]);
        assert!(!lin.srgb());
        assert_eq!(lin.rgba(), &[10, 20, 30, 255]);
    }

    #[test]
    fn procedural_generators_produce_valid_deterministic_maps() {
        let checker = Texture2D::checkerboard(8, 2, 0xff0000, 0x00ff00)
            .with_filter(TextureFilter::Nearest)
            .with_wrap(TextureWrap::MirrorRepeat);
        assert!(checker.srgb());
        assert_eq!(checker.filter(), TextureFilter::Nearest);
        assert_eq!(checker.wrap(), TextureWrap::MirrorRepeat);
        assert_eq!(&checker.rgba()[0..4], &[255, 0, 0, 255]);
        assert_eq!(&checker.rgba()[4 * 4..4 * 4 + 4], &[0, 255, 0, 255]);

        let grid = Texture2D::uv_grid(16, 4, 1, 0xffffff, 0x000000);
        assert_eq!(&grid.rgba()[0..4], &[255, 255, 255, 255]);
        assert_eq!(
            &grid.rgba()[(2 * 16 + 2) * 4..(2 * 16 + 2) * 4 + 4],
            &[0, 0, 0, 255]
        );

        let glow = Texture2D::radial_glow(33, 0xff8800, 2.0);
        assert!(glow.srgb());
        // Center texel (16, 16) is full alpha; perimeter texels decay to 0.
        let center_idx = (16 * 33 + 16) * 4;
        assert_eq!(glow.rgba()[center_idx + 3], 255);
        for i in 0..33 {
            assert_eq!(glow.rgba()[i * 4 + 3], 0);
            assert_eq!(glow.rgba()[((32 * 33 + i) * 4) + 3], 0);
            assert_eq!(glow.rgba()[(i * 33) * 4 + 3], 0);
            assert_eq!(glow.rgba()[(i * 33 + 32) * 4 + 3], 0);
        }

        let normals = Texture2D::normal_wave(16, 2.0, 0.6);
        assert!(!normals.srgb());
        for px in normals.rgba().as_chunks::<4>().0 {
            let n = Vec3::new(
                px[0] as f32 / 255.0 * 2.0 - 1.0,
                px[1] as f32 / 255.0 * 2.0 - 1.0,
                px[2] as f32 / 255.0 * 2.0 - 1.0,
            );
            assert!(n.z > 0.5, "tangent normal must remain +Z: {n}");
            assert!((n.length() - 1.0).abs() < 0.03, "unit normal expected: {n}");
            assert_eq!(px[3], 255);
        }

        let rough = Texture2D::roughness_checker(8, 2, 0.1, 0.9);
        assert!(!rough.srgb());
        assert_eq!(rough.rgba()[0], 26);
        assert_eq!(rough.rgba()[4 * 4], 230);
    }

    #[test]
    fn mip_chain_dimensions_halve_down_to_one_texel() {
        assert_eq!(full_mip_level_count(1, 1), 1);
        assert_eq!(full_mip_level_count(256, 256), 9);
        assert_eq!(full_mip_level_count(300, 20), 9);
        assert_eq!(full_mip_level_count(0, 0), 1);
        assert_eq!(mip_extent(300, 20, 0), (300, 20));
        assert_eq!(mip_extent(300, 20, 3), (37, 2));
        assert_eq!(mip_extent(300, 20, 8), (1, 1));
        assert_eq!(mip_extent(300, 20, 40), (1, 1));
    }

    #[test]
    fn mipmaps_default_on_and_anisotropy_is_opt_in_and_clamped() {
        let tex = Texture2D::checkerboard(8, 2, 0xffffff, 0x000000);
        assert!(tex.generate_mipmaps());
        assert_eq!(tex.anisotropy(), 1);
        assert_eq!(tex.mip_level_count(), 1);

        let id = tex.content_id();
        let off = tex.clone().with_generate_mipmaps(false);
        assert!(!off.generate_mipmaps());
        assert_ne!(off.content_id(), id, "sampling changes must re-upload");
        assert_ne!(off, tex);

        assert_eq!(tex.clone().with_anisotropy(0).anisotropy(), 1);
        assert_eq!(tex.clone().with_anisotropy(8).anisotropy(), 8);
        assert_eq!(
            tex.clone().with_anisotropy(200).anisotropy(),
            MAX_ANISOTROPY
        );
        assert_ne!(tex.clone().with_anisotropy(16), tex);

        // Every change the GPU copy depends on must re-upload.
        for changed in [
            tex.clone().with_anisotropy(16),
            tex.clone().with_cpu_mipmaps(),
            tex.clone().with_mip_levels([vec![
                0_u8;
                (tex.width() / 2 * (tex.height() / 2) * 4) as usize
            ]]),
            tex.clone().with_srgb(false),
        ] {
            assert_ne!(changed.content_id(), id);
        }
    }

    #[test]
    fn cpu_mipmaps_weight_odd_sized_levels_by_covered_area() {
        let strip = |lit: usize| {
            let mut bytes = vec![0_u8; 5 * 4];
            bytes[lit * 4..lit * 4 + 4].fill(255);
            let tex = Texture2D::from_linear_rgba8(5, 1, bytes).with_cpu_mipmaps();
            let level = tex.mip_level(1).expect("level 1");
            [level[0], level[4]]
        };
        // Five texels become two: each covers two whole texels and half of the middle one, so a
        // lit texel contributes 2/5 where it is whole and 1/5 to each side where it is shared.
        assert_eq!(strip(0), [102, 0]);
        assert_eq!(strip(1), [102, 0]);
        assert_eq!(strip(2), [51, 51]);
        assert_eq!(strip(3), [0, 102]);
        assert_eq!(strip(4), [0, 102]);

        // Three by three becomes one texel: the plain mean of all nine.
        let bytes: Vec<u8> = (0..9_u8).flat_map(|i| [i * 10, 0, 0, 255]).collect();
        let tex = Texture2D::from_linear_rgba8(3, 3, bytes).with_cpu_mipmaps();
        assert_eq!(tex.mip_level(1), Some(&[40, 0, 0, 255][..]));

        // A wide odd strip keeps a lone bright texel's energy instead of tripling it.
        let mut bytes = vec![0_u8; 255 * 4];
        bytes[127 * 4..128 * 4].fill(255);
        let tex = Texture2D::from_linear_rgba8(255, 1, bytes).with_cpu_mipmaps();
        let level = tex.mip_level(1).expect("level 1");
        let total: u32 = level
            .as_chunks::<4>()
            .0
            .iter()
            .map(|px| u32::from(px[0]))
            .sum();
        assert!(
            total.abs_diff(127) <= 2,
            "half the lit texel's 255, got {total}"
        );
    }

    #[test]
    fn changing_the_transfer_flag_rebuilds_a_cpu_chain_and_keeps_supplied_levels() {
        // Averaged as sRGB the checker's top level is 188; as linear data it is 128.
        let checker = Texture2D::checkerboard(2, 2, 0xffffff, 0x000000).with_cpu_mipmaps();
        assert_eq!(checker.mip_level(1), Some(&[188, 188, 188, 255][..]));
        let linear = checker.clone().with_srgb(false);
        assert_eq!(linear.mip_level(1), Some(&[128, 128, 128, 255][..]));
        assert_eq!(
            linear,
            Texture2D::checkerboard(2, 2, 0xffffff, 0x000000)
                .with_srgb(false)
                .with_cpu_mipmaps()
        );

        let supplied = checker.with_mip_levels([vec![7_u8; 4]]).with_srgb(false);
        assert_eq!(supplied.mip_level(1), Some(&[7_u8; 4][..]));
    }

    #[test]
    fn precomputed_mip_levels_are_validated_per_level() {
        let base = Texture2D::from_rgba8(4, 2, vec![9; 4 * 2 * 4]);
        // 4×2 → 2×1 → 1×1.
        let ok = base
            .clone()
            .try_with_mip_levels([vec![1_u8; 2 * 4], vec![2_u8; 4]])
            .expect("valid chain");
        assert_eq!(ok.mip_level_count(), 3);
        assert_eq!(ok.mip_size(1), (2, 1));
        assert_eq!(ok.mip_level(0), Some(base.rgba()));
        assert_eq!(ok.mip_level(1), Some(&[1_u8; 8][..]));
        assert_eq!(ok.mip_level(2), Some(&[2_u8; 4][..]));
        assert_eq!(ok.mip_level(3), None);
        assert_ne!(ok, base);

        // A shorter chain is allowed; wrong sizes and extra levels are not.
        assert!(base.clone().try_with_mip_levels([vec![1_u8; 8]]).is_some());
        assert!(base.clone().try_with_mip_levels([vec![1_u8; 7]]).is_none());
        assert!(
            base.clone()
                .try_with_mip_levels([vec![1_u8; 8], vec![2_u8; 4], vec![3_u8; 4]])
                .is_none()
        );

        let kept = ok.clone().with_mip_levels([vec![0_u8; 3]]);
        assert_eq!(kept.mip_level_count(), 3, "invalid levels keep the texture");
        let cleared = ok.with_mip_levels(Vec::<Vec<u8>>::new());
        assert_eq!(cleared.mip_level_count(), 1);
    }

    #[test]
    fn cpu_mipmaps_average_srgb_color_in_linear_light() {
        // A 50/50 black-and-white checker averages to linear 0.5, which is sRGB 188, not 128.
        let srgb = Texture2D::checkerboard(4, 4, 0xffffff, 0x000000).with_cpu_mipmaps();
        assert_eq!(srgb.mip_level_count(), 3);
        assert_eq!(srgb.mip_level(1).map(<[u8]>::len), Some(2 * 2 * 4));
        assert_eq!(srgb.mip_level(2), Some(&[188, 188, 188, 255][..]));

        // Linear data maps average the stored bytes directly.
        let data = Texture2D::roughness_checker(4, 4, 0.0, 1.0).with_cpu_mipmaps();
        assert_eq!(data.mip_level(2), Some(&[128, 128, 128, 255][..]));

        // Non-power-of-two sizes round down and still reach 1×1 without panicking.
        let odd = Texture2D::from_rgba8(5, 3, vec![200; 5 * 3 * 4]).with_cpu_mipmaps();
        assert_eq!(odd.mip_level_count(), 3);
        assert_eq!(odd.mip_size(1), (2, 1));
        assert_eq!(odd.mip_level(2), Some(&[200, 200, 200, 200][..]));

        let solid = Texture2D::solid_rgba8([1, 2, 3, 4], true).with_cpu_mipmaps();
        assert_eq!(solid.mip_level_count(), 1);
    }

    #[test]
    fn replacing_the_mip_chain_drops_blocks_that_no_longer_match_it() {
        // A renderer prefers the blocks, so blocks left over from an older chain would hide the
        // new levels on exactly the devices that support them.
        let levels = [vec![1_u8; 32], vec![2; 16], vec![3; 16], vec![4; 16]];
        let tex = Texture2D::from_rgba8(8, 4, vec![9; 8 * 4 * 4])
            .try_with_compressed(CompressedFormat::Bc3, levels)
            .expect("valid chain");
        assert!(tex.compressed().is_some());
        assert!(tex.clone().with_cpu_mipmaps().compressed().is_none());
        assert!(
            tex.clone()
                .with_mip_levels([vec![0_u8; 4 * 2 * 4]])
                .compressed()
                .is_none()
        );
        // An invalid chain leaves the texture, blocks included, as it was.
        assert!(
            tex.clone()
                .with_mip_levels([vec![0_u8; 3]])
                .compressed()
                .is_some()
        );
        // Flags that do not touch the pixels keep the blocks, also when the sRGB flag rebuilds a
        // CPU-filtered chain underneath them.
        assert!(tex.clone().with_srgb(false).compressed().is_some());
        assert!(tex.clone().with_anisotropy(8).compressed().is_some());
        let cpu_chain = Texture2D::from_rgba8(8, 4, vec![9; 8 * 4 * 4]).with_cpu_mipmaps();
        let one_level = cpu_chain
            .clone()
            .try_with_compressed(CompressedFormat::Bc3, [vec![1_u8; 32]])
            .expect("valid chain");
        assert!(one_level.clone().with_srgb(false).compressed().is_some());
        // Setting the flag it already has rebuilds nothing.
        assert!(one_level.with_srgb(true).compressed().is_some());
        // Smaller compressed levels hold the chain that the rebuild replaces.
        let two_levels = cpu_chain
            .try_with_compressed(CompressedFormat::Bc3, [vec![1_u8; 32], vec![2; 16]])
            .expect("valid chain");
        assert!(two_levels.clone().with_srgb(true).compressed().is_some());
        assert!(two_levels.with_srgb(false).compressed().is_none());
    }

    #[test]
    fn compressed_levels_reject_sizes_and_footprints_no_gpu_format_has() {
        // Sizes that overflow the byte count saturate instead of wrapping to a small number.
        assert_eq!(
            CompressedFormat::Bc3.level_byte_len(u32::MAX, u32::MAX),
            usize::MAX
        );
        let none = |format, width, height| {
            CompressedTexture::try_new(format, width, height, [Vec::<u8>::new()]).is_none()
        };
        assert!(none(CompressedFormat::Bc3, u32::MAX, u32::MAX));
        // An empty image has an empty level 0, which must not pass for a valid one.
        assert!(none(CompressedFormat::Bc3, 0, 4));
        assert!(none(CompressedFormat::Bc3, 4, 0));
        // Mip extents clamp to one texel, so one block would otherwise fit a zero-sized image.
        assert!(
            CompressedTexture::try_new(CompressedFormat::Bc3, 0, 4, [vec![0_u8; 16]]).is_none()
        );
        assert!(
            CompressedTexture::try_new(CompressedFormat::Bc3, 4, 0, [vec![0_u8; 16]]).is_none()
        );

        // The variant's fields are public, so footprints `astc` refuses can still be written.
        let zero = CompressedFormat::Astc {
            block_width: 0,
            block_height: 0,
        };
        let odd = CompressedFormat::Astc {
            block_width: 7,
            block_height: 7,
        };
        assert!(!zero.is_valid() && !odd.is_valid());
        assert!(CompressedFormat::Bc1.is_valid());
        assert!(CompressedFormat::astc(12, 12).is_some_and(CompressedFormat::is_valid));
        assert_eq!(zero.level_byte_len(4, 4), 0);
        assert!(none(zero, 4, 4));
        assert!(CompressedTexture::try_new(odd, 7, 7, [vec![0_u8; 16]]).is_none());

        // The image size and the format are part of the payload's identity.
        let levels = [vec![7_u8; 32]];
        let wide = CompressedTexture::try_new(CompressedFormat::Bc3, 8, 4, levels.clone());
        let tall = CompressedTexture::try_new(CompressedFormat::Bc3, 4, 8, levels.clone());
        let bc7 = CompressedTexture::try_new(CompressedFormat::Bc7, 8, 4, levels.clone());
        let wide = wide.expect("8 x 4");
        assert_eq!((wide.width(), wide.height()), (8, 4));
        assert_ne!(Some(&wide), tall.as_ref());
        assert_ne!(Some(&wide), bc7.as_ref());
        let base = Texture2D::from_rgba8(8, 4, vec![9; 8 * 4 * 4]);
        assert_ne!(
            base.clone()
                .try_with_compressed(CompressedFormat::Bc3, levels.clone()),
            base.clone()
                .try_with_compressed(CompressedFormat::Bc7, levels.clone()),
            "the same bytes mean different pixels in another format"
        );
    }

    #[test]
    fn compressed_levels_attach_only_when_they_fit_the_texture() {
        assert_eq!(CompressedFormat::Bc1.level_byte_len(22, 14), 6 * 4 * 8);
        assert_eq!(CompressedFormat::Bc7.level_byte_len(1, 1), 16);
        let astc = CompressedFormat::astc(10, 6).expect("standard footprint");
        assert_eq!(astc.block_dimensions(), (10, 6));
        assert_eq!(astc.level_byte_len(21, 6), 3 * 16);
        assert_eq!(astc.family(), CompressedFamily::Astc);
        assert_eq!(CompressedFormat::Bc5.family(), CompressedFamily::Bc);
        assert_eq!(CompressedFormat::astc(7, 7), None);
        assert_eq!(CompressedFormat::astc(4, 12), None);

        // An 8 x 4 BC3 image: 2 blocks, then 1 block for each of the 4x2, 2x1, and 1x1 levels.
        let base = Texture2D::from_rgba8(8, 4, vec![9; 8 * 4 * 4]);
        assert!(base.compressed().is_none());
        let levels = [vec![1_u8; 32], vec![2; 16], vec![3; 16], vec![4; 16]];
        let tex = base
            .clone()
            .try_with_compressed(CompressedFormat::Bc3, levels.clone())
            .expect("valid chain");
        let compressed = tex.compressed().expect("attached");
        assert_eq!(compressed.format(), CompressedFormat::Bc3);
        assert_eq!(compressed.level_count(), 4);
        assert_eq!(compressed.level(1), Some(&[2_u8; 16][..]));
        assert_eq!(compressed.level(4), None);
        assert_eq!(compressed.byte_len(), 80);
        assert_ne!(tex.content_id(), base.content_id());
        assert_ne!(
            tex, base,
            "the compressed payload is part of the texture's content"
        );
        assert_eq!(
            tex,
            base.clone()
                .try_with_compressed(CompressedFormat::Bc3, levels.clone())
                .expect("valid chain")
        );
        assert_eq!(tex.clone().without_compressed(), base);

        // A shorter chain is fine; a wrong byte count, no levels, or too many levels are not.
        let attach = |levels: Vec<Vec<u8>>| {
            base.clone()
                .try_with_compressed(CompressedFormat::Bc3, levels)
        };
        assert!(attach(vec![vec![0; 32]]).is_some());
        assert!(attach(vec![vec![0; 31]]).is_none());
        assert!(attach(vec![vec![0; 32], vec![0; 32]]).is_none());
        assert!(attach(Vec::new()).is_none());
        assert!(
            attach(vec![
                vec![0; 32],
                vec![0; 16],
                vec![0; 16],
                vec![0; 16],
                vec![0; 16]
            ])
            .is_none()
        );
    }
}
