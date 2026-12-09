//! PNG decoding via the `png` crate.

use std::io::Cursor;

use png::{BitDepth, ColorType, Decoder, Limits, Transformations};
use relic_core::Texture2D;

use crate::{DecodeLimits, ImageError, texture_from_rgba8};

/// Decoder working memory allowed on top of the output buffer (zlib window, scanline buffers).
const WORKING_BYTES: u64 = 16 << 20;

fn err(e: impl ToString) -> ImageError {
    ImageError::Png(e.to_string())
}

pub(crate) fn decode(bytes: &[u8], limits: DecodeLimits) -> Result<Texture2D, ImageError> {
    let mut decoder = Decoder::new(Cursor::new(bytes));
    // Expand palettes, sub-byte depths, and `tRNS` chunks, and narrow 16-bit samples to 8 bits.
    decoder.set_transformations(Transformations::EXPAND | Transformations::STRIP_16);

    let header = decoder.read_header_info().map_err(err)?;
    let (width, height) = (header.width, header.height);
    limits.check(width, height)?;
    let pixels = u64::from(width) * u64::from(height);
    // Bound the crate's own allocations by the accepted image size.
    let budget = pixels.saturating_mul(8).saturating_add(WORKING_BYTES);
    decoder.set_limits(Limits {
        bytes: usize::try_from(budget).unwrap_or(usize::MAX),
    });

    let mut reader = decoder.read_info().map_err(err)?;
    let size = reader
        .output_buffer_size()
        .ok_or_else(|| err("image dimensions overflow"))?;
    let mut buf = vec![0_u8; size];
    let frame = reader.next_frame(&mut buf).map_err(err)?;
    if frame.bit_depth != BitDepth::Eight || (frame.width, frame.height) != (width, height) {
        return Err(err("unsupported output layout"));
    }
    buf.truncate(frame.buffer_size());

    let rgba = match frame.color_type {
        ColorType::Rgba => buf,
        ColorType::Rgb => expand(&buf, 3, |p| [p[0], p[1], p[2], 255]),
        ColorType::GrayscaleAlpha => expand(&buf, 2, |p| [p[0], p[0], p[0], p[1]]),
        ColorType::Grayscale => expand(&buf, 1, |p| [p[0], p[0], p[0], 255]),
        ColorType::Indexed => return Err(err("palette was not expanded")),
    };
    texture_from_rgba8(width, height, rgba, ImageError::Png)
}

fn expand(src: &[u8], channels: usize, to_rgba: impl Fn(&[u8]) -> [u8; 4]) -> Vec<u8> {
    let mut out = Vec::with_capacity(src.len() / channels * 4);
    for px in src.chunks_exact(channels) {
        out.extend_from_slice(&to_rgba(px));
    }
    out
}
