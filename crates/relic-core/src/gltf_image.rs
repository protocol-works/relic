//! Decoding of images embedded in or referenced by glTF assets.

use crate::assets::{
    GltfLoadOptions, decode_raw_rgba8, decode_uncompressed_bmp, decode_uncompressed_tga,
};
use crate::png::decode_png_within;
use crate::texture::Texture2D;

/// Decodes one glTF image, trying the caller's decoder first and then the built-in formats.
///
/// `pixel_budget` is what is left of [`GltfLoadOptions::max_image_pixels`] for the asset being
/// loaded. Only PNG draws on it: it is the one built-in format whose decoded size is not bounded
/// by the size of its input.
pub(crate) fn decode_image_bytes(
    bytes: &[u8],
    mime_type: Option<&str>,
    options: GltfLoadOptions,
    pixel_budget: &mut usize,
) -> Option<Texture2D> {
    if let Some(decoder) = options.image_decoder
        && let Some(tex) = decoder(bytes, mime_type)
    {
        return Some(tex);
    }
    if (matches!(mime_type, Some("image/x-rgba8" | "application/x-rgba8"))
        || bytes.get(0..4) == Some(b"RGBA"))
        && let Some(tex) = decode_raw_rgba8(bytes)
    {
        return Some(tex);
    }
    if let Some(tex) = decode_png_within(bytes, *pixel_budget) {
        *pixel_budget -= tex.width() as usize * tex.height() as usize;
        return Some(tex);
    }
    if let Some(tex) = decode_uncompressed_bmp(bytes) {
        return Some(tex);
    }
    if (matches!(mime_type, Some("image/tga" | "image/x-tga")) || mime_type.is_none())
        && let Some(tex) = decode_uncompressed_tga(bytes)
    {
        return Some(tex);
    }
    if options.fallback_white_texture && !bytes.is_empty() {
        Some(Texture2D::solid_rgba8([255, 255, 255, 255], true))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use crate::assets::{GlbBuilder, GltfLoadOptions, parse_glb_with_options};
    use crate::png::encode_png;
    use crate::texture::{Texture2D, TextureFilter, TextureWrap};

    /// A `.glb` embedding the same `4 × 4` PNG three times (16 pixels each).
    fn three_small_pngs() -> Vec<u8> {
        let png = encode_png(&Texture2D::checkerboard(4, 2, 0xff0000, 0x0000ff));
        let mut builder = GlbBuilder::new();
        for name in ["a", "b", "c"] {
            builder.add_raw_texture(
                name,
                "image/png",
                png.clone(),
                TextureWrap::Repeat,
                TextureFilter::Linear,
            );
        }
        builder.build()
    }

    fn decoded_sizes(options: GltfLoadOptions) -> Vec<Option<(u32, u32)>> {
        parse_glb_with_options(&three_small_pngs(), options)
            .expect("glb parses")
            .images
            .iter()
            .map(|image| image.texture.as_ref().map(|t| (t.width(), t.height())))
            .collect()
    }

    #[test]
    fn png_decoding_stops_at_the_assets_pixel_budget() {
        // A PNG can inflate to thousands of times its size, and a file can list the same bytes as
        // many images, so the loader must not decode without a total.
        let full = Some((4, 4));
        let options = GltfLoadOptions::new();
        assert_eq!(decoded_sizes(options), [full, full, full]);

        // 40 pixels cover two 16-pixel images; the third is handled like an undecodable image.
        let tight = options.with_max_image_pixels(40);
        assert_eq!(decoded_sizes(tight), [full, full, Some((1, 1))]);
        let strict = tight.with_fallback_white_texture(false);
        assert_eq!(decoded_sizes(strict), [full, full, None]);

        // The budget is exact, and nothing is decoded without one.
        assert_eq!(decoded_sizes(options.with_max_image_pixels(48)), [full; 3]);
        assert_eq!(
            decoded_sizes(options.with_max_image_pixels(0)),
            [Some((1, 1)); 3]
        );
    }
}
