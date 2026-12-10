//! JPEG decoding via `zune-jpeg` (built without its `unsafe` SIMD features).

use relic_core::Texture2D;
use zune_jpeg::JpegDecoder;
use zune_jpeg::zune_core::bytestream::ZCursor;
use zune_jpeg::zune_core::colorspace::ColorSpace;
use zune_jpeg::zune_core::options::DecoderOptions;

use crate::{DecodeLimits, ImageError, texture_from_rgba8};

fn err(e: impl ToString) -> ImageError {
    ImageError::Jpeg(e.to_string().trim_matches('"').to_owned())
}

pub(crate) fn decode(bytes: &[u8], limits: DecodeLimits) -> Result<Texture2D, ImageError> {
    check_structure(bytes)?;
    // Always decode to RGB: four-channel sources (CMYK / YCCK) carry ink, not alpha, in their
    // fourth channel, so asking the decoder for RGBA would leak it into the alpha channel.
    // The decoder's own per-side cap is lifted to the format's maximum so that `limits` alone
    // decides what is too large.
    let options = DecoderOptions::default()
        .set_use_unsafe(false)
        .set_max_width(usize::from(u16::MAX))
        .set_max_height(usize::from(u16::MAX))
        .jpeg_set_out_colorspace(ColorSpace::RGB);
    let mut decoder = JpegDecoder::new_with_options(ZCursor::new(bytes), options);
    decoder.decode_headers().map_err(err)?;
    let info = decoder.info().ok_or_else(|| err("missing frame header"))?;
    let (width, height) = (u32::from(info.width), u32::from(info.height));
    // Checked after the headers and before `decode` allocates the output buffer.
    limits.check(width, height)?;

    let rgb = decoder.decode().map_err(err)?;
    let mut rgba = Vec::with_capacity(rgb.len() / 3 * 4);
    for &[r, g, b] in rgb.as_chunks::<3>().0 {
        rgba.extend_from_slice(&[r, g, b, 255]);
    }
    texture_from_rgba8(width, height, rgba, ImageError::Jpeg)
}

/// Rejects two kinds of file the decoder would otherwise accept:
///
/// * A frame whose first component is sampled more coarsely than a later one. Encoders do not
///   write such files, and the decoder returns wrong pixels for them or panics.
/// * A file with no end-of-image marker after its first scan, which is how a truncated file
///   looks. The decoder would fill the missing part with gray.
fn check_structure(bytes: &[u8]) -> Result<(), ImageError> {
    let mut at = 2;
    loop {
        // Segments start with `0xff` and a marker byte; skip anything else between them.
        while *bytes.get(at).ok_or_else(truncated)? != 0xff {
            at += 1;
        }
        let marker = *bytes.get(at + 1).ok_or_else(truncated)?;
        at += 2;
        match marker {
            // Fill bytes, stuffed zeros, the temporary marker, restart markers and a repeated
            // start-of-image marker carry no length.
            0x00 | 0x01 | 0xff | 0xd0..=0xd8 => {
                if marker == 0xff {
                    at -= 1;
                }
                continue;
            }
            0xd9 => return Err(err("no image data before the end-of-image marker")),
            _ => {}
        }
        let length = bytes.get(at..at + 2).ok_or_else(truncated)?;
        let length = usize::from(u16::from_be_bytes([length[0], length[1]]));
        let segment = bytes.get(at..at + length.max(2)).ok_or_else(truncated)?;
        // Start-of-frame markers, apart from the Huffman table, arithmetic conditioning and
        // JPEG-extension markers that share their range.
        if matches!(marker, 0xc0..=0xcf) && !matches!(marker, 0xc4 | 0xc8 | 0xcc) {
            // Length (2), precision (1), height (2), width (2), component count (1), then three
            // bytes per component: id, sampling factors (horizontal in the high nibble), table.
            let components = segment.get(8..).unwrap_or(&[]).as_chunks::<3>().0;
            let mut factors = components.iter().map(|c| c[1]);
            if let Some(first) = factors.next() {
                let coarser = |f: u8| f >> 4 > first >> 4 || f & 0x0f > first & 0x0f;
                if factors.any(coarser) {
                    return Err(err(
                        "unsupported sampling: the first component is coarser than another",
                    ));
                }
            }
        }
        at += segment.len();
        if marker == 0xda {
            break;
        }
    }
    // Inside scan data `0xff` is only ever followed by a zero or a restart marker, so this pair
    // is the end-of-image marker.
    if bytes[at..].windows(2).any(|pair| pair == [0xff, 0xd9]) {
        Ok(())
    } else {
        Err(truncated())
    }
}

fn truncated() -> ImageError {
    err("truncated file: no end-of-image marker")
}
