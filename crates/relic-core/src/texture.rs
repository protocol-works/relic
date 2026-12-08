//! CPU-side 2D RGBA8 textures ([`Texture2D`]), arena handles ([`TextureId`]), sampling modes
//! ([`TextureWrap`], [`TextureFilter`]), and deterministic procedural texture generators.

use std::f32::consts::TAU;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_CONTENT_ID: AtomicU64 = AtomicU64::new(1);

#[inline]
fn next_content_id() -> u64 {
    NEXT_CONTENT_ID.fetch_add(1, Ordering::Relaxed)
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

/// Immutable, cheaply cloneable (`Arc`-backed) 8-bit RGBA 2D image with sampling metadata.
///
/// Each newly created or modified [`Texture2D`] receives a monotonically increasing
/// [`Texture2D::content_id`] so GPU renderers can detect [`crate::Scene::replace_texture`] updates
/// in `O(1)` without hashing pixel buffers every frame.
#[derive(Clone, Debug)]
pub struct Texture2D {
    width: u32,
    height: u32,
    rgba: Arc<[u8]>,
    srgb: bool,
    wrap: TextureWrap,
    filter: TextureFilter,
    content_id: u64,
}

impl PartialEq for Texture2D {
    fn eq(&self, other: &Self) -> bool {
        self.width == other.width
            && self.height == other.height
            && self.srgb == other.srgb
            && self.wrap == other.wrap
            && self.filter == other.filter
            && (self.content_id == other.content_id
                || Arc::ptr_eq(&self.rgba, &other.rgba)
                || self.rgba[..] == other.rgba[..])
    }
}

impl Eq for Texture2D {}

impl Texture2D {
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

    /// Replaces the sRGB transfer flag and refreshes [`Self::content_id`].
    #[must_use]
    pub fn with_srgb(mut self, srgb: bool) -> Self {
        self.srgb = srgb;
        self.content_id = next_content_id();
        self
    }

    /// Monotonically assigned revision identifier for GPU upload caching.
    #[inline]
    pub fn content_id(&self) -> u64 {
        self.content_id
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

    /// Raw tightly-packed `width * height * 4` RGBA8 pixel bytes.
    #[inline]
    pub fn rgba(&self) -> &[u8] {
        &self.rgba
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
}
