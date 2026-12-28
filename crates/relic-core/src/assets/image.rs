//! Built-in image decoding helpers and glTF load options.

use crate::texture::Texture2D;

/// Function pointer decoding encoded image bytes `(raw_bytes, mime_type)` into a [`Texture2D`].
pub type ImageDecoder = fn(&[u8], Option<&str>) -> Option<Texture2D>;

/// Options customizing glTF 2.0 / GLB loading behavior.
#[derive(Clone, Copy, Debug)]
pub struct GltfLoadOptions {
    /// Optional external image decoder (for compressed formats such as PNG or JPEG).
    pub image_decoder: Option<ImageDecoder>,
    /// When `true` (default), undecoded compressed images fall back to a `1 × 1` opaque white
    /// [`Texture2D`] so material texture bindings remain usable without an external image crate.
    pub fallback_white_texture: bool,
    /// Pixels the built-in PNG decoder may produce across all images of one asset (default
    /// [`Self::DEFAULT_MAX_IMAGE_PIXELS`]). A PNG larger than what is left of this budget is not
    /// decoded and is handled like any other undecodable image.
    pub max_image_pixels: usize,
}

impl Default for GltfLoadOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl GltfLoadOptions {
    /// Default [`Self::max_image_pixels`]: `2^27` pixels, 512 MiB of decoded RGBA8 kept (for
    /// example thirty-two `2048 × 2048` textures); loading peaks above that while decoding.
    pub const DEFAULT_MAX_IMAGE_PIXELS: usize = 1 << 27;

    /// Default options (`image_decoder = None`, `fallback_white_texture = true`,
    /// `max_image_pixels = DEFAULT_MAX_IMAGE_PIXELS`).
    #[inline]
    pub const fn new() -> Self {
        Self {
            image_decoder: None,
            fallback_white_texture: true,
            max_image_pixels: Self::DEFAULT_MAX_IMAGE_PIXELS,
        }
    }

    /// Sets [`Self::max_image_pixels`], which limits PNG decoding only: lower it for untrusted
    /// files, raise it for assets with more embedded PNG pixels than the default allows.
    #[inline]
    #[must_use]
    pub const fn with_max_image_pixels(mut self, pixels: usize) -> Self {
        self.max_image_pixels = pixels;
        self
    }

    /// Supplies a custom [`ImageDecoder`] callback for compressed PNG/JPEG textures.
    #[inline]
    #[must_use]
    pub const fn with_image_decoder(mut self, decoder: ImageDecoder) -> Self {
        self.image_decoder = Some(decoder);
        self
    }

    /// Controls whether undecoded compressed images produce a `1 × 1` white fallback [`Texture2D`].
    #[inline]
    #[must_use]
    pub const fn with_fallback_white_texture(mut self, enabled: bool) -> Self {
        self.fallback_white_texture = enabled;
        self
    }
}

#[inline]
pub(super) fn read_u16_le(bytes: &[u8], offset: usize) -> Option<u16> {
    let s = bytes.get(offset..offset + 2)?;
    Some(u16::from_le_bytes([s[0], s[1]]))
}

#[inline]
pub(super) fn read_u32_le(bytes: &[u8], offset: usize) -> Option<u32> {
    let s = bytes.get(offset..offset + 4)?;
    Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

#[inline]
pub(super) fn read_i32_le(bytes: &[u8], offset: usize) -> Option<i32> {
    let s = bytes.get(offset..offset + 4)?;
    Some(i32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

pub(crate) fn decode_raw_rgba8(bytes: &[u8]) -> Option<Texture2D> {
    // Format A: "RGBA" + u32 width_le + u32 height_le + width * height * 4 bytes.
    if bytes.len() >= 12 && bytes.get(0..4) == Some(b"RGBA") {
        let w = read_u32_le(bytes, 4)?;
        let h = read_u32_le(bytes, 8)?;
        let payload = bytes.get(12..)?;
        if let Some(tex) = Texture2D::try_from_rgba8(w, h, payload.to_vec()) {
            return Some(tex);
        }
    }
    // Format B: u32 width_le + u32 height_le + width * height * 4 bytes.
    if bytes.len() >= 12 {
        let w = read_u32_le(bytes, 0)?;
        let h = read_u32_le(bytes, 4)?;
        let payload = bytes.get(8..)?;
        if let Some(tex) = Texture2D::try_from_rgba8(w, h, payload.to_vec()) {
            return Some(tex);
        }
    }
    // Format C: headerless square RGBA8 buffer (`side * side * 4 == bytes.len()`).
    if bytes.len() >= 4 && bytes.len().is_multiple_of(4) {
        let pixels = bytes.len() / 4;
        let side = (pixels as f64).sqrt().round() as usize;
        if side > 0 && side * side == pixels && side <= u32::MAX as usize {
            return Texture2D::try_from_rgba8(side as u32, side as u32, bytes.to_vec());
        }
    }
    None
}

pub(crate) fn decode_uncompressed_bmp(bytes: &[u8]) -> Option<Texture2D> {
    if bytes.len() < 54 || bytes.get(0..2) != Some(b"BM") {
        return None;
    }
    let data_offset = read_u32_le(bytes, 10)? as usize;
    let dib_size = read_u32_le(bytes, 14)?;
    if dib_size < 40 {
        return None;
    }
    let width_i = read_i32_le(bytes, 18)?;
    let height_i = read_i32_le(bytes, 22)?;
    if width_i <= 0 || height_i == 0 || height_i == i32::MIN {
        return None;
    }
    let top_down = height_i < 0;
    let width = width_i as u32;
    let height = height_i.unsigned_abs();
    let bpp = read_u16_le(bytes, 28)?;
    let compression = read_u32_le(bytes, 30)?;
    if !matches!((bpp, compression), (24, 0) | (32, 0)) {
        return None;
    }
    let bytes_per_px = (bpp / 8) as usize;
    let row_stride = ((width as usize).checked_mul(bytes_per_px)?).div_ceil(4) * 4;
    let total_needed = data_offset.checked_add(row_stride.checked_mul(height as usize)?)?;
    if bytes.len() < total_needed {
        return None;
    }

    let mut rgba = Vec::with_capacity(
        (width as usize)
            .checked_mul(height as usize)?
            .checked_mul(4)?,
    );
    for out_y in 0..height {
        let src_y = if top_down { out_y } else { height - 1 - out_y } as usize;
        let row_start = data_offset + src_y * row_stride;
        for x in 0..(width as usize) {
            let px = row_start + x * bytes_per_px;
            let b = *bytes.get(px)?;
            let g = *bytes.get(px + 1)?;
            let r = *bytes.get(px + 2)?;
            let a = if bytes_per_px == 4 {
                *bytes.get(px + 3)?
            } else {
                255
            };
            rgba.extend_from_slice(&[r, g, b, a]);
        }
    }
    Texture2D::try_from_rgba8(width, height, rgba)
}

pub(crate) fn decode_uncompressed_tga(bytes: &[u8]) -> Option<Texture2D> {
    if bytes.len() < 18 {
        return None;
    }
    let id_len = bytes[0] as usize;
    let color_map_type = bytes[1];
    let image_type = bytes[2];
    if color_map_type != 0 || image_type != 2 {
        return None;
    }
    let width = u32::from(read_u16_le(bytes, 12)?);
    let height = u32::from(read_u16_le(bytes, 14)?);
    let bpp = bytes[16];
    let descriptor = bytes[17];
    if width == 0 || height == 0 || !matches!(bpp, 24 | 32) {
        return None;
    }
    let top_origin = (descriptor & 0x20) != 0;
    let bytes_per_px = (bpp / 8) as usize;
    let data_offset = 18usize.checked_add(id_len)?;
    let row_bytes = (width as usize).checked_mul(bytes_per_px)?;
    let total_needed = data_offset.checked_add(row_bytes.checked_mul(height as usize)?)?;
    if bytes.len() < total_needed {
        return None;
    }

    let mut rgba = Vec::with_capacity(
        (width as usize)
            .checked_mul(height as usize)?
            .checked_mul(4)?,
    );
    for out_y in 0..height {
        let src_y = if top_origin {
            out_y as usize
        } else {
            (height - 1 - out_y) as usize
        };
        let row_start = data_offset + src_y * row_bytes;
        for x in 0..(width as usize) {
            let px = row_start + x * bytes_per_px;
            let b = *bytes.get(px)?;
            let g = *bytes.get(px + 1)?;
            let r = *bytes.get(px + 2)?;
            let a = if bytes_per_px == 4 {
                *bytes.get(px + 3)?
            } else {
                255
            };
            rgba.extend_from_slice(&[r, g, b, a]);
        }
    }
    Texture2D::try_from_rgba8(width, height, rgba)
}

pub(super) fn encode_raw_rgba8_image(tex: &Texture2D) -> Vec<u8> {
    if !tex.has_pixels() {
        return encode_raw_rgba8_image(&Texture2D::solid_rgba8([0; 4], tex.srgb()));
    }
    let mut out = Vec::with_capacity(12 + tex.rgba().len());
    out.extend_from_slice(b"RGBA");
    out.extend_from_slice(&tex.width().to_le_bytes());
    out.extend_from_slice(&tex.height().to_le_bytes());
    out.extend_from_slice(tex.rgba());
    out
}
