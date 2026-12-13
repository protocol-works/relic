//! WebP decoding via `image-webp` (`webp` feature).
//!
//! The RIFF container is walked here first, so that a file is refused before the decoder
//! allocates anything its declared canvas does not account for.

use std::io::Cursor;

use image_webp::WebPDecoder;
use relic_core::Texture2D;

use crate::{DecodeLimits, ImageError, texture_from_rgba8};

/// Byte length of the RIFF header: `RIFF`, the payload size, and `WEBP`.
const RIFF_HEADER_LEN: usize = 12;
/// Byte length of a chunk header: its four-character code and payload size.
const CHUNK_HEADER_LEN: usize = 8;
/// `VP8X` flag bit set when the file is an animation.
const FLAG_ANIMATION: u8 = 0x02;

fn err(e: impl ToString) -> ImageError {
    ImageError::WebP(e.to_string())
}

pub(crate) fn decode(bytes: &[u8], limits: DecodeLimits) -> Result<Texture2D, ImageError> {
    let bytes = check_structure(bytes, limits)?;
    let mut decoder = WebPDecoder::new(Cursor::new(bytes)).map_err(err)?;
    let (width, height) = decoder.dimensions();
    if width == 0 || height == 0 {
        return Err(ImageError::EmptyImage);
    }
    // Checked again on the size the decoder itself reports, before the output is allocated.
    limits.check(width, height)?;

    let len = decoder
        .output_buffer_size()
        .ok_or_else(|| err("image size overflows"))?;
    let mut pixels = vec![0; len];
    decoder.read_image(&mut pixels).map_err(err)?;
    let rgba = if decoder.has_alpha() {
        pixels
    } else {
        let mut rgba = Vec::with_capacity(pixels.len() / 3 * 4);
        for &[r, g, b] in pixels.as_chunks::<3>().0 {
            rgba.extend_from_slice(&[r, g, b, 255]);
        }
        rgba
    };
    texture_from_rgba8(width, height, rgba, ImageError::WebP)
}

/// Refuses files the decoder would mishandle or over-allocate for:
///
/// * A file shorter than its RIFF header declares, or holding a chunk that runs past its end,
///   which is how a truncated file looks.
/// * An animation.
/// * A bitstream whose own frame size is over `limits`, or differs from the canvas an extended
///   (`VP8X`) file declares. The lossy decoder sizes its planes from the bitstream's frame header
///   before comparing it with the canvas, so the canvas alone does not bound its memory.
///
/// Every bitstream chunk is checked, not only the one the decoder will pick.
///
/// Returns the part of `bytes` the RIFF header covers. The decoder is given that and nothing
/// after it, so both read the same chunks and bytes that follow the file do not count.
fn check_structure(bytes: &[u8], limits: DecodeLimits) -> Result<&[u8], ImageError> {
    let header = bytes
        .get(..RIFF_HEADER_LEN)
        .ok_or_else(|| err("file ends inside the RIFF header"))?;
    if &header[..4] != b"RIFF" || &header[8..] != b"WEBP" {
        return Err(err("not a RIFF WebP file"));
    }
    let declared = le_u32(&header[4..8]) as usize;
    if declared < 4 {
        return Err(err("RIFF header declares no content"));
    }
    // Checked: on a 32-bit target the declared size can be within 8 of `usize::MAX`.
    let bytes = declared
        .checked_add(8)
        .and_then(|end| bytes.get(..end))
        .ok_or_else(|| err("truncated file: shorter than its RIFF header declares"))?;

    let mut canvas = None;
    let mut bitstreams = 0;
    let mut at = RIFF_HEADER_LEN;
    while let Some(chunk_header) = bytes.get(at..at + CHUNK_HEADER_LEN) {
        let size = le_u32(&chunk_header[4..]) as usize;
        let start = at + CHUNK_HEADER_LEN;
        // The lossy decoder reads a bitstream that ends a few bytes early as if it were whole, so
        // a chunk the file does not hold in full is refused here.
        let payload = start
            .checked_add(size)
            .and_then(|end| bytes.get(start..end))
            .ok_or_else(|| err("truncated file: a chunk runs past the end of the file"))?;
        let first = at == RIFF_HEADER_LEN;
        match &chunk_header[..4] {
            b"VP8X" if first => {
                let fields = payload
                    .get(..10)
                    .ok_or_else(|| err("file ends inside the VP8X header"))?;
                if fields[0] & FLAG_ANIMATION != 0 {
                    return Err(ImageError::Unsupported(String::from("animated WebP")));
                }
                let size = (le_u24(&fields[4..7]) + 1, le_u24(&fields[7..10]) + 1);
                limits.check(size.0, size.1)?;
                canvas = Some(size);
            }
            b"ANIM" | b"ANMF" => {
                return Err(ImageError::Unsupported(String::from("animated WebP")));
            }
            kind @ (b"VP8 " | b"VP8L") => {
                let size = if kind == b"VP8L" {
                    lossless_size(payload)
                } else {
                    lossy_size(payload)
                }
                .ok_or_else(|| err("file ends inside the bitstream header"))?;
                if size.0 == 0 || size.1 == 0 {
                    return Err(ImageError::EmptyImage);
                }
                limits.check(size.0, size.1)?;
                if canvas.is_some_and(|canvas| canvas != size) {
                    return Err(err("bitstream size differs from the canvas size"));
                }
                bitstreams += 1;
            }
            _ if first => return Err(err("unexpected first chunk")),
            _ => {}
        }
        // Chunks are padded to an even length.
        at = start.saturating_add(size).saturating_add(size & 1);
    }
    if bitstreams == 0 {
        return Err(err("no image data"));
    }
    Ok(bytes)
}

/// Frame size from a lossy (`VP8 `) bitstream: a 3-byte frame tag, a 3-byte start code, then
/// 14-bit width and height, each with a 2-bit scale above it.
fn lossy_size(payload: &[u8]) -> Option<(u32, u32)> {
    let size = payload.get(6..10)?;
    Some((
        u32::from(u16::from_le_bytes([size[0], size[1]]) & 0x3fff),
        u32::from(u16::from_le_bytes([size[2], size[3]]) & 0x3fff),
    ))
}

/// Image size from a lossless (`VP8L`) bitstream: a signature byte, then 14-bit width and height,
/// each stored minus one.
fn lossless_size(payload: &[u8]) -> Option<(u32, u32)> {
    let bits = le_u32(payload.get(1..5)?);
    Some(((bits & 0x3fff) + 1, ((bits >> 14) & 0x3fff) + 1))
}

fn le_u32(bytes: &[u8]) -> u32 {
    u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

fn le_u24(bytes: &[u8]) -> u32 {
    u32::from_le_bytes([bytes[0], bytes[1], bytes[2], 0])
}
