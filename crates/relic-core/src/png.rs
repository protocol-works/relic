//! Zero-dependency, zero-`unsafe` PNG codec for [`Texture2D`] pixel data.
//!
//! [`encode_png`] writes a standards-compliant 8-bit truecolor PNG (adaptive scanline filters over
//! fixed-Huffman DEFLATE) that browsers, Blender, and Three.js read directly; it backs the embedded
//! textures emitted by [`crate::GltfExporter`]. [`decode_png`] reads non-interlaced PNGs of every
//! color type and bit depth, which is what the glTF loader uses for `image/png` sources.
//!
//! ```
//! use relic_core::{Texture2D, decode_png, encode_png};
//!
//! let texture = Texture2D::checkerboard(16, 4, 0xffcc33, 0x202428);
//! let decoded = decode_png(&encode_png(&texture)).expect("valid PNG");
//! assert_eq!(decoded.rgba(), texture.rgba());
//! ```

use crate::texture::Texture2D;

mod zlib;

#[cfg(test)]
mod tests;

const SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];

/// Largest pixel count [`decode_png`] accepts for one image (`2^26`, e.g. `8192 × 8192`).
///
/// This bounds a single call. The result is at most 256 MiB of RGBA8, but the call peaks higher:
/// a scratch buffer of up to eight bytes per pixel (16-bit RGBA) lives until it returns, and the
/// output is briefly held twice while it moves into the [`Texture2D`]. One `8192 × 8192` 16-bit
/// RGBA image was measured at about 1 GiB. It does not bound a caller decoding many images; the
/// glTF loader adds a per-asset budget for that ([`crate::GltfLoadOptions::max_image_pixels`]).
pub const MAX_PNG_PIXELS: usize = 1 << 26;

/// Pixel count a PNG's header declares, without validating or decoding anything else.
pub(crate) fn png_pixel_count(bytes: &[u8]) -> Option<usize> {
    let header = bytes.strip_prefix(&SIGNATURE)?.get(4..16)?;
    let [b'I', b'H', b'D', b'R', w0, w1, w2, w3, h0, h1, h2, h3] = *header else {
        return None;
    };
    let width = u32::from_be_bytes([w0, w1, w2, w3]) as usize;
    width.checked_mul(u32::from_be_bytes([h0, h1, h2, h3]) as usize)
}

const CRC_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut n = 0;
    while n < 256 {
        let mut c = n as u32;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 {
                0xEDB8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
            k += 1;
        }
        table[n] = c;
        n += 1;
    }
    table
};

fn crc32(parts: &[&[u8]]) -> u32 {
    let mut crc = u32::MAX;
    for part in parts {
        for &byte in *part {
            crc = CRC_TABLE[usize::from((crc as u8) ^ byte)] ^ (crc >> 8);
        }
    }
    !crc
}

fn push_chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(data);
    out.extend_from_slice(&crc32(&[kind, data]).to_be_bytes());
}

#[inline]
fn paeth(a: u8, b: u8, c: u8) -> u8 {
    let (pa, pb, pc) = (
        (i16::from(b) - i16::from(c)).abs(),
        (i16::from(a) - i16::from(c)).abs(),
        (i16::from(a) + i16::from(b) - 2 * i16::from(c)).abs(),
    );
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

/// PNG filter predictor for byte `i` of `row` given the reconstructed `prev` scanline.
#[inline]
fn predict(filter: u8, row: &[u8], prev: Option<&[u8]>, i: usize, bpp: usize) -> u8 {
    let left = if i >= bpp { row[i - bpp] } else { 0 };
    let up = prev.map_or(0, |p| p[i]);
    match filter {
        1 => left,
        2 => up,
        3 => ((u16::from(left) + u16::from(up)) / 2) as u8,
        4 => {
            let up_left = if i >= bpp {
                prev.map_or(0, |p| p[i - bpp])
            } else {
                0
            };
            paeth(left, up, up_left)
        }
        _ => 0,
    }
}

/// Encodes `texture` as an 8-bit PNG: RGB when every pixel is opaque, RGBA otherwise.
///
/// Each scanline picks the PNG filter minimizing the sum of absolute residuals. An `sRGB` chunk is
/// written for textures flagged [`Texture2D::srgb`]; wrap and filter modes are sampler state and
/// are not part of the image. A texture whose pixels have been released
/// ([`Texture2D::release_pixels`]) is encoded as a single transparent pixel, not as the image.
pub fn encode_png(texture: &Texture2D) -> Vec<u8> {
    if !texture.has_pixels() {
        return encode_png(&Texture2D::solid_rgba8([0; 4], texture.srgb()));
    }
    let (width, height) = (texture.width() as usize, texture.height() as usize);
    let pixels = texture.rgba().as_chunks::<4>().0;
    let opaque = pixels.iter().all(|p| p[3] == u8::MAX);
    let channels = if opaque { 3 } else { 4 };
    let stride = width * channels;

    let mut raw = Vec::with_capacity(stride * height);
    for pixel in pixels {
        raw.extend_from_slice(&pixel[..channels]);
    }

    let mut filtered = Vec::with_capacity((stride + 1) * height);
    let mut candidate = vec![0u8; stride];
    let mut best = vec![0u8; stride];
    for y in 0..height {
        let row = &raw[y * stride..(y + 1) * stride];
        let prev = (y > 0).then(|| &raw[(y - 1) * stride..y * stride]);
        let (mut best_filter, mut best_cost) = (0u8, u64::MAX);
        for filter in 0..5u8 {
            let mut cost = 0u64;
            for (i, slot) in candidate.iter_mut().enumerate() {
                *slot = row[i].wrapping_sub(predict(filter, row, prev, i, channels));
                cost += u64::from((*slot as i8).unsigned_abs());
            }
            if cost < best_cost {
                best_cost = cost;
                best_filter = filter;
                std::mem::swap(&mut best, &mut candidate);
            }
        }
        filtered.push(best_filter);
        filtered.extend_from_slice(&best);
    }

    let mut header = [0u8; 13];
    header[0..4].copy_from_slice(&texture.width().to_be_bytes());
    header[4..8].copy_from_slice(&texture.height().to_be_bytes());
    header[8] = 8; // bit depth
    header[9] = if opaque { 2 } else { 6 }; // truecolor / truecolor + alpha

    let compressed = zlib::compress(&filtered);
    let mut out = Vec::with_capacity(compressed.len() + 96);
    out.extend_from_slice(&SIGNATURE);
    push_chunk(&mut out, b"IHDR", &header);
    if texture.srgb() {
        push_chunk(&mut out, b"sRGB", &[0]);
    }
    push_chunk(&mut out, b"IDAT", &compressed);
    push_chunk(&mut out, b"IEND", &[]);
    out
}

/// Parsed `IHDR` fields plus the ancillary chunks needed to expand pixels to RGBA8.
struct PngImage<'a> {
    width: usize,
    height: usize,
    depth: u8,
    color_type: u8,
    palette: &'a [u8],
    transparency: &'a [u8],
    data: Vec<u8>,
}

fn read_chunks(bytes: &[u8], max_pixels: usize) -> Option<PngImage<'_>> {
    let mut rest = bytes.strip_prefix(&SIGNATURE)?;
    let mut image: Option<PngImage<'_>> = None;
    loop {
        let (len, after_len) = rest.split_first_chunk::<4>()?;
        let (kind, after_kind) = after_len.split_first_chunk::<4>()?;
        let len = u32::from_be_bytes(*len) as usize;
        let data = after_kind.get(..len)?;
        rest = after_kind.get(len.checked_add(4)?..)?; // skip the (unverified) CRC

        match (kind, &mut image) {
            (b"IHDR", None) => {
                let [w0, w1, w2, w3, h0, h1, h2, h3, depth, color_type, 0, 0, 0] = *data else {
                    return None; // wrong length, unknown compression/filter, or interlaced
                };
                let width = u32::from_be_bytes([w0, w1, w2, w3]) as usize;
                let height = u32::from_be_bytes([h0, h1, h2, h3]) as usize;
                let depth_ok = match color_type {
                    0 => matches!(depth, 1 | 2 | 4 | 8 | 16),
                    3 => matches!(depth, 1 | 2 | 4 | 8),
                    2 | 4 | 6 => matches!(depth, 8 | 16),
                    _ => false,
                };
                if !depth_ok || width == 0 || height == 0 || width.checked_mul(height)? > max_pixels
                {
                    return None;
                }
                image = Some(PngImage {
                    width,
                    height,
                    depth,
                    color_type,
                    palette: &[],
                    transparency: &[],
                    data: Vec::new(),
                });
            }
            (_, None) => return None, // IHDR must come first
            (b"PLTE", Some(img)) => img.palette = data,
            (b"tRNS", Some(img)) => img.transparency = data,
            (b"IDAT", Some(img)) => img.data.extend_from_slice(data),
            (b"IEND", Some(_)) => return image,
            _ => {}
        }
    }
}

/// Reads sample `index` of a scanline at its native bit depth.
#[inline]
fn sample(row: &[u8], index: usize, depth: u8) -> u16 {
    match depth {
        8 => u16::from(row[index]),
        16 => u16::from_be_bytes([row[2 * index], row[2 * index + 1]]),
        _ => {
            let bit = index * usize::from(depth);
            let shift = 8 - usize::from(depth) - bit % 8;
            u16::from((row[bit / 8] >> shift) & ((1u8 << depth) - 1))
        }
    }
}

/// Rescales a native-depth sample to 8 bits.
#[inline]
fn to_u8(value: u16, depth: u8) -> u8 {
    match depth {
        8 => value as u8,
        16 => (value >> 8) as u8,
        _ => (u32::from(value) * 255 / ((1u32 << depth) - 1)) as u8,
    }
}

/// Decodes a non-interlaced PNG into an sRGB-flagged RGBA8 [`Texture2D`].
///
/// Supports grayscale, truecolor, indexed, and alpha color types at every legal bit depth
/// (16-bit samples keep their high byte) plus `tRNS` palette alpha and color keys. Returns `None`
/// for malformed, truncated, Adam7-interlaced, or oversized (more than [`MAX_PNG_PIXELS`] pixels)
/// input. Chunk CRCs and the zlib Adler-32 are not verified.
pub fn decode_png(bytes: &[u8]) -> Option<Texture2D> {
    decode_png_within(bytes, MAX_PNG_PIXELS)
}

/// [`decode_png`] that also refuses images of more than `max_pixels` pixels, before anything is
/// decompressed. Limits above [`MAX_PNG_PIXELS`] are capped to it.
pub(crate) fn decode_png_within(bytes: &[u8], max_pixels: usize) -> Option<Texture2D> {
    let image = read_chunks(bytes, max_pixels.min(MAX_PNG_PIXELS))?;
    let (width, height, depth) = (image.width, image.height, image.depth);
    let channels: usize = match image.color_type {
        0 | 3 => 1,
        4 => 2,
        2 => 3,
        _ => 4,
    };
    let bits_per_pixel = channels * usize::from(depth);
    let stride = width.checked_mul(bits_per_pixel)?.div_ceil(8);
    let bpp = bits_per_pixel.div_ceil(8);
    let expected = (stride + 1).checked_mul(height)?;
    let mut data = zlib::decompress(&image.data, expected)?;
    if data.len() != expected {
        return None;
    }

    for y in 0..height {
        let (done, rest) = data.split_at_mut(y * (stride + 1));
        let filter = rest[0];
        if filter > 4 {
            return None;
        }
        let row = &mut rest[1..=stride];
        let prev = (y > 0).then(|| &done[done.len() - stride..]);
        for i in 0..stride {
            row[i] = row[i].wrapping_add(predict(filter, row, prev, i, bpp));
        }
    }

    // `tRNS` color key for grayscale / truecolor images: one big-endian `u16` per color channel.
    let color_channels = if image.color_type == 2 { 3 } else { 1 };
    let color_key: Option<Vec<u16>> = (matches!(image.color_type, 0 | 2)
        && image.transparency.len() == 2 * color_channels)
        .then(|| {
            image
                .transparency
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&pair| u16::from_be_bytes(pair))
                .collect()
        });

    let mut rgba = Vec::with_capacity(width * height * 4);
    let mut samples = [0u16; 4];
    for y in 0..height {
        let row = &data[y * (stride + 1) + 1..(y + 1) * (stride + 1)];
        for x in 0..width {
            for (c, slot) in samples.iter_mut().take(channels).enumerate() {
                *slot = sample(row, x * channels + c, depth);
            }
            let keyed_out = color_key
                .as_deref()
                .is_some_and(|key| key == &samples[..color_channels]);
            let key_alpha = if keyed_out { 0 } else { u8::MAX };
            let scaled = samples.map(|s| to_u8(s, depth));
            rgba.extend_from_slice(&match image.color_type {
                0 => [scaled[0], scaled[0], scaled[0], key_alpha],
                2 => [scaled[0], scaled[1], scaled[2], key_alpha],
                3 => {
                    let index = usize::from(samples[0]);
                    let [r, g, b] = *image.palette.get(index * 3..index * 3 + 3)? else {
                        return None;
                    };
                    let alpha = image.transparency.get(index).copied();
                    [r, g, b, alpha.unwrap_or(u8::MAX)]
                }
                4 => [scaled[0], scaled[0], scaled[0], scaled[1]],
                _ => scaled,
            });
        }
    }
    Texture2D::try_from_rgba8(width as u32, height as u32, rgba)
}
