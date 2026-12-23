//! PNG decoding via the `png` crate.

use std::io::Cursor;

use png::{BitDepth, ColorType, Decoder, Limits, Transformations};
use relic_core::Texture2D;

use crate::{
    DecodeLimits, ImageError, expand_gray_alpha_to_rgba, expand_gray_to_rgba, expand_rgb_to_rgba,
    texture_from_rgba8,
};

/// Decoder working memory allowed on top of the output buffer (zlib window, scanline buffers).
const WORKING_BYTES: u64 = 16 << 20;

/// Most bytes one compressed byte can inflate to (the deflate format's limit is just under this).
const MAX_INFLATE_RATIO: u64 = 1032;

fn err(e: impl ToString) -> ImageError {
    ImageError::Png(e.to_string())
}

pub(crate) fn decode(bytes: &[u8], limits: DecodeLimits) -> Result<Texture2D, ImageError> {
    let mut decoder = Decoder::new(Cursor::new(bytes));
    let header = decoder.read_header_info().map_err(err)?;
    let (width, height) = (header.width, header.height);
    let indexed = header.color_type == ColorType::Indexed;
    let stored_bytes = (u64::from(width) * header.bits_per_pixel() as u64)
        .div_ceil(8)
        .saturating_mul(u64::from(height));
    limits.check(width, height)?;
    // A file too short to inflate to its declared size is truncated or forged; reject it before
    // allocating that size.
    if (bytes.len() as u64).saturating_mul(MAX_INFLATE_RATIO) < stored_bytes {
        return Err(err("file is too short for its declared size"));
    }
    // Expand sub-byte depths and `tRNS` color keys and narrow 16-bit samples to 8 bits. Palette
    // images are expanded below instead: the `png` crate's own palette expansion panics on a
    // `PLTE` or `tRNS` chunk of an unexpected length.
    decoder.set_transformations(if indexed {
        Transformations::IDENTITY
    } else {
        Transformations::EXPAND | Transformations::STRIP_16
    });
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
    if (frame.width, frame.height) != (width, height) {
        return Err(err("unsupported output layout"));
    }
    buf.truncate(frame.buffer_size());

    let rgba = match (frame.color_type, frame.bit_depth) {
        (ColorType::Indexed, depth) => {
            let info = reader.info();
            let palette = info
                .palette
                .as_deref()
                .ok_or_else(|| err("missing palette"))?;
            let alpha = info.trns.as_deref().unwrap_or(&[]);
            expand_indexed(&buf, width, frame.line_size, depth as usize, palette, alpha)
                .ok_or_else(|| err("unsupported output layout"))?
        }
        (ColorType::Rgba, BitDepth::Eight) => buf,
        (ColorType::Rgb, BitDepth::Eight) => {
            expand_rgb_to_rgba(&buf).ok_or_else(|| err("image dimensions overflow"))?
        }
        (ColorType::GrayscaleAlpha, BitDepth::Eight) => {
            expand_gray_alpha_to_rgba(&buf).ok_or_else(|| err("image dimensions overflow"))?
        }
        (ColorType::Grayscale, BitDepth::Eight) => {
            expand_gray_to_rgba(&buf).ok_or_else(|| err("image dimensions overflow"))?
        }
        _ => return Err(err("unsupported output layout")),
    };
    texture_from_rgba8(width, height, rgba, ImageError::Png)
}

/// Looks up rows of packed `depth`-bit palette indices. An index past the end of the palette is
/// opaque black, and an entry without a `tRNS` alpha is opaque. Returns `None` when the rows do
/// not hold `width` indices each.
fn expand_indexed(
    rows: &[u8],
    width: u32,
    line_size: usize,
    depth: usize,
    palette: &[u8],
    alpha: &[u8],
) -> Option<Vec<u8>> {
    let width = width as usize;
    if !matches!(depth, 1 | 2 | 4 | 8) || line_size == 0 || line_size * 8 < width * depth {
        return None;
    }
    let mut table = [[0_u8, 0, 0, 255]; 256];
    for ((entry, rgb), index) in table.iter_mut().zip(palette.as_chunks::<3>().0).zip(0..) {
        let a = alpha.get(index).copied().unwrap_or(255);
        *entry = [rgb[0], rgb[1], rgb[2], a];
    }
    let row_count = rows.len() / line_size;
    let row_bytes = width.checked_mul(4)?;
    let mut out = vec![0_u8; row_count.checked_mul(row_bytes)?];
    if depth == 8 {
        for (dst_row, src_row) in out
            .chunks_exact_mut(row_bytes)
            .zip(rows.chunks_exact(line_size))
        {
            for (dst, &idx) in dst_row
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(&src_row[..width])
            {
                *dst = table[usize::from(idx)];
            }
        }
    } else {
        let mask = (1_u8 << depth) - 1;
        let per_byte = 8 / depth;
        for (dst_row, src_row) in out
            .chunks_exact_mut(row_bytes)
            .zip(rows.chunks_exact(line_size))
        {
            let dst_pixels = dst_row.as_chunks_mut::<4>().0;
            let mut x = 0;
            for &byte in src_row {
                let mut shift = 8 - depth;
                for _ in 0..per_byte {
                    if x >= width {
                        break;
                    }
                    dst_pixels[x] = table[usize::from((byte >> shift) & mask)];
                    x += 1;
                    shift = shift.saturating_sub(depth);
                }
                if x >= width {
                    break;
                }
            }
        }
    }
    Some(out)
}
