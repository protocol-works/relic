//! JPEG decoding via `zune-jpeg` (built without its `unsafe` SIMD features).

use relic_core::Texture2D;
use zune_jpeg::JpegDecoder;
use zune_jpeg::zune_core::bytestream::ZCursor;
use zune_jpeg::zune_core::colorspace::ColorSpace;
use zune_jpeg::zune_core::options::DecoderOptions;

use crate::{DecodeLimits, ImageError, expand_rgb_to_rgba, texture_from_rgba8};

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
    let rgba = expand_rgb_to_rgba(&rgb).ok_or_else(|| err("image dimensions overflow"))?;
    texture_from_rgba8(width, height, rgba, ImageError::Jpeg)
}

/// Rejects three kinds of file the decoder would otherwise accept:
///
/// * A frame whose first component is sampled more coarsely, across or down, than a later one.
///   Encoders do not write such files by default. The decoder returns wrong pixels for most of
///   them and can panic; some where only the vertical factor is coarser do decode correctly, but
///   not all, so the whole class is refused.
/// * A baseline frame stored one component per scan with vertically subsampled components, for
///   which the decoder returns wrong pixels.
/// * A file whose scans are not followed by an end-of-image marker, which is how a truncated file
///   looks. The decoder would fill the missing part with gray.
///
/// Segments are walked the way the decoder walks them, so that both see the same frame header:
/// every marker before the first scan carries a length, apart from fill bytes.
fn check_structure(bytes: &[u8]) -> Result<(), ImageError> {
    let mut at = 2;
    // Whether the frame is baseline or extended sequential, its component count, and whether any
    // component is subsampled vertically.
    let mut frame = (false, 0, false);
    loop {
        let (marker, segment) = next_segment(bytes, &mut at, false)?;
        match marker {
            0xd9 => return Err(err("no image data before the end-of-image marker")),
            // Start-of-frame markers, apart from the Huffman table, arithmetic conditioning and
            // JPEG-extension markers that share their range.
            0xc0..=0xcf if !matches!(marker, 0xc4 | 0xc8 | 0xcc) => {
                // Length (2), precision (1), height (2), width (2), component count (1), then
                // three bytes per component: id, sampling factors (across in the high nibble,
                // down in the low one), quantization table.
                let components = segment.get(8..).unwrap_or(&[]).as_chunks::<3>().0;
                let across = |c: &[u8; 3]| c[1] >> 4;
                let down = |c: &[u8; 3]| c[1] & 0x0f;
                if let Some(first) = components.first()
                    && components
                        .iter()
                        .any(|c| across(c) > across(first) || down(c) > down(first))
                {
                    return Err(err(
                        "unsupported sampling: the first component is coarser than another",
                    ));
                }
                frame = (
                    marker <= 0xc1,
                    components.len(),
                    components.iter().any(|c| down(c) > 1),
                );
            }
            0xda => {
                let (sequential, components, subsampled_down) = frame;
                let in_scan = usize::from(segment.get(2).copied().unwrap_or(0));
                if sequential && subsampled_down && in_scan < components {
                    return Err(err(
                        "unsupported layout: a baseline frame with vertical subsampling stored \
                         one component per scan",
                    ));
                }
                break;
            }
            _ => {}
        }
    }
    // After the first scan: entropy-coded data, in which `0xff` is only followed by a zero or a
    // restart marker, then further tables and scans, then the end-of-image marker. Segment
    // payloads are skipped, not searched, so marker-like bytes inside them do not count.
    loop {
        let (marker, _) = next_segment(bytes, &mut at, true)?;
        if marker == 0xd9 {
            return Ok(());
        }
    }
}

/// Finds the next marker at or after `at` and returns it with its segment (the length field and
/// payload), leaving `at` behind the segment. Fill bytes and stuffed zeros are passed over, and
/// so are restart markers once `in_scans` (before the first scan the decoder reads a length after
/// them, like after any other marker); the end-of-image marker has no segment.
fn next_segment<'a>(
    bytes: &'a [u8],
    at: &mut usize,
    in_scans: bool,
) -> Result<(u8, &'a [u8]), ImageError> {
    let marker = loop {
        *at = find_ff(bytes, *at).ok_or_else(truncated)?;
        let marker = *bytes.get(*at + 1).ok_or_else(truncated)?;
        match marker {
            0xff => *at += 1,
            0x00 => *at += 2,
            0xd0..=0xd7 if in_scans => *at += 2,
            _ => break marker,
        }
    };
    *at += 2;
    if marker == 0xd9 {
        return Ok((marker, &[]));
    }
    let length = bytes.get(*at..*at + 2).ok_or_else(truncated)?;
    let length = usize::from(u16::from_be_bytes([length[0], length[1]])).max(2);
    let segment = bytes.get(*at..*at + length).ok_or_else(truncated)?;
    *at += length;
    Ok((marker, segment))
}

/// Scans `bytes[start..]` for the next `0xff` byte 8 bytes at a time using safe SWAR.
fn find_ff(bytes: &[u8], start: usize) -> Option<usize> {
    let rest = bytes.get(start..)?;
    let (chunks, tail) = rest.as_chunks::<8>();
    for (ci, chunk) in chunks.iter().enumerate() {
        // `!word` has a zero byte at every position where `word` held `0xff`.
        let z = !u64::from_ne_bytes(*chunk);
        if (z.wrapping_sub(0x0101_0101_0101_0101) & !z & 0x8080_8080_8080_8080) != 0 {
            let off = chunk.iter().position(|&b| b == 0xff)?;
            return Some(start + ci * 8 + off);
        }
    }
    let tail_off = tail.iter().position(|&b| b == 0xff)?;
    Some(start + chunks.len() * 8 + tail_off)
}

fn truncated() -> ImageError {
    err("truncated file: no end-of-image marker")
}

#[cfg(test)]
mod tests {
    use super::find_ff;

    #[test]
    fn find_ff_matches_linear_scan_across_swar_chunk_and_tail_boundaries() {
        for len in 0..=32 {
            let mut buf = vec![0x42_u8; len];
            assert_eq!(find_ff(&buf, 0), None);
            for pos in 0..len {
                buf[pos] = 0xff;
                for start in 0..=len {
                    let expected = buf[start..]
                        .iter()
                        .position(|&b| b == 0xff)
                        .map(|o| start + o);
                    assert_eq!(
                        find_ff(&buf, start),
                        expected,
                        "len={len} pos={pos} start={start}"
                    );
                }
                buf[pos] = 0x42;
            }
        }
        // High-bit bytes (`0x80..=0xfe`) and `0x00` must never false-positive as `0xff`.
        let non_ff: Vec<u8> = (0_u8..=0xfe).collect();
        assert_eq!(find_ff(&non_ff, 0), None);
    }
}
