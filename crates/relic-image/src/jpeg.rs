//! JPEG decoding via `zune-jpeg` (built without its `unsafe` SIMD features).

use relic_core::Texture2D;
use zune_jpeg::JpegDecoder;
use zune_jpeg::zune_core::bytestream::ZCursor;
use zune_jpeg::zune_core::colorspace::ColorSpace;
use zune_jpeg::zune_core::options::DecoderOptions;

use crate::{DecodeLimits, ImageError, texture_from_rgba8};

fn err(e: impl ToString) -> ImageError {
    ImageError::Jpeg(e.to_string())
}

pub(crate) fn decode(bytes: &[u8], limits: DecodeLimits) -> Result<Texture2D, ImageError> {
    // Always decode to RGB: four-channel sources (CMYK / YCCK) carry ink, not alpha, in their
    // fourth channel, so asking the decoder for RGBA would leak it into the alpha channel.
    let options = DecoderOptions::default()
        .set_use_unsafe(false)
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
