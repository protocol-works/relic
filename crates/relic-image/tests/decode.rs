//! End-to-end decoding tests: PNG files encoded in-test across color types and bit depths, JPEG
//! fixtures written by an independent encoder, malformed input, decode limits, and the glTF loader
//! hook.

use std::io::Cursor;

use png::{BitDepth, ColorType};
use relic_core::{
    GlbBuilder, GltfLoadOptions, ImportedMaterial, ImportedNode, MeshData, Texture2D,
    TextureFilter, TextureWrap, Transform, parse_glb_with_options,
};
use relic_image::{
    DEFAULT_MAX_PIXELS, DecodeLimits, ImageError, ImageFormat, Texture2DImageExt, decode_image,
    decode_image_with_limits, decode_jpeg, decode_jpeg_with_limits, decode_png,
    decode_png_with_limits, image_decoder,
};

fn encode_png(
    (width, height): (u32, u32),
    color: ColorType,
    depth: BitDepth,
    data: &[u8],
    palette: Option<(&[u8], &[u8])>,
) -> Vec<u8> {
    let mut out = Vec::new();
    {
        let mut encoder = png::Encoder::new(Cursor::new(&mut out), width, height);
        encoder.set_color(color);
        encoder.set_depth(depth);
        if let Some((rgb, alpha)) = palette {
            encoder.set_palette(rgb.to_vec());
            encoder.set_trns(alpha.to_vec());
        }
        let mut writer = encoder.write_header().expect("png header");
        writer.write_image_data(data).expect("png data");
    }
    out
}

/// The `16 × 16` gradient the JPEG fixtures were encoded from.
fn gradient_pixel(x: u32, y: u32) -> [u8; 3] {
    [(x * 16 + 8) as u8, (y * 16 + 8) as u8, 128]
}

fn pixel(tex: &Texture2D, x: u32, y: u32) -> [u8; 4] {
    let i = ((y * tex.width() + x) * 4) as usize;
    let p = &tex.rgba()[i..i + 4];
    [p[0], p[1], p[2], p[3]]
}

/// An `8 × 8` Adam7-interlaced RGB PNG whose pixel `(x, y)` is `(32x + 16, 32y + 16, 16(x + y))`.
const INTERLACED_PNG: &[u8] = &[
    0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52,
    0x00, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00, 0x08, 0x08, 0x02, 0x00, 0x00, 0x01, 0x3c, 0x6a, 0x19,
    0x4a, 0x00, 0x00, 0x00, 0x8d, 0x49, 0x44, 0x41, 0x54, 0x78, 0xda, 0x0d, 0xcd, 0xc1, 0x00, 0x05,
    0x41, 0x0c, 0x04, 0xd1, 0x20, 0x04, 0x61, 0x11, 0x82, 0x30, 0x08, 0x8d, 0x30, 0x08, 0x8d, 0x30,
    0x08, 0x8d, 0xb0, 0x08, 0x41, 0x58, 0x84, 0x46, 0xf8, 0x08, 0x41, 0xf8, 0x73, 0x7d, 0x87, 0xaa,
    0xc8, 0x8c, 0x50, 0xae, 0x48, 0x2d, 0xe9, 0x04, 0xf2, 0x71, 0xee, 0x80, 0xb6, 0xf5, 0x46, 0xe2,
    0x01, 0x96, 0xb0, 0x8d, 0x13, 0xe9, 0x0d, 0x1f, 0xf9, 0xb5, 0xbf, 0xa8, 0x4c, 0x66, 0x75, 0x62,
    0x92, 0x51, 0x28, 0x02, 0x0d, 0x0e, 0x14, 0x25, 0x50, 0x6c, 0x69, 0xd4, 0x51, 0x26, 0xad, 0x76,
    0x8f, 0x1d, 0x59, 0x59, 0xf5, 0xa0, 0x8a, 0xb5, 0x54, 0xe8, 0xda, 0x2e, 0x4e, 0xdd, 0x32, 0xaf,
    0x2d, 0x10, 0xe4, 0x16, 0xd9, 0x3c, 0xa6, 0x86, 0xf7, 0xdf, 0xa8, 0xde, 0xe8, 0x6b, 0x47, 0xad,
    0xee, 0xd7, 0xdd, 0xd3, 0x5f, 0xe4, 0xb0, 0xe6, 0x60, 0xc4, 0x79, 0x35, 0xd7, 0x3e, 0x8f, 0x67,
    0x7e, 0x7f, 0x2e, 0x8f, 0x5c, 0x01, 0x09, 0xd5, 0xc7, 0xb8, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45,
    0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
];

#[test]
fn png_color_types_and_bit_depths_decode_to_rgba8() {
    // RGBA passes through untouched.
    let rgba = [10, 20, 30, 40, 50, 60, 70, 80];
    let tex = decode_png(&encode_png(
        (2, 1),
        ColorType::Rgba,
        BitDepth::Eight,
        &rgba,
        None,
    ))
    .expect("rgba8");
    assert_eq!((tex.width(), tex.height()), (2, 1));
    assert_eq!(tex.rgba(), &rgba);
    assert!(tex.srgb(), "decoded images default to sRGB color");
    assert_eq!(tex.filter(), TextureFilter::Linear);

    // RGB gains opaque alpha.
    let tex = decode_png(&encode_png(
        (2, 1),
        ColorType::Rgb,
        BitDepth::Eight,
        &[1, 2, 3, 4, 5, 6],
        None,
    ))
    .expect("rgb8");
    assert_eq!(tex.rgba(), &[1, 2, 3, 255, 4, 5, 6, 255]);

    // Grayscale and grayscale + alpha replicate luma into RGB.
    let tex = decode_png(&encode_png(
        (2, 1),
        ColorType::Grayscale,
        BitDepth::Eight,
        &[7, 200],
        None,
    ))
    .expect("gray8");
    assert_eq!(tex.rgba(), &[7, 7, 7, 255, 200, 200, 200, 255]);
    let tex = decode_png(&encode_png(
        (1, 1),
        ColorType::GrayscaleAlpha,
        BitDepth::Eight,
        &[90, 33],
        None,
    ))
    .expect("gray+alpha8");
    assert_eq!(tex.rgba(), &[90, 90, 90, 33]);

    // 1-bit grayscale expands to 0 / 255 (one packed byte: 1010_0000 for four pixels).
    let tex = decode_png(&encode_png(
        (4, 1),
        ColorType::Grayscale,
        BitDepth::One,
        &[0b1010_0000],
        None,
    ))
    .expect("gray1");
    assert_eq!(
        tex.rgba(),
        &[
            255, 255, 255, 255, 0, 0, 0, 255, 255, 255, 255, 255, 0, 0, 0, 255
        ]
    );

    // 16-bit samples keep their most significant byte.
    let tex = decode_png(&encode_png(
        (1, 1),
        ColorType::Rgb,
        BitDepth::Sixteen,
        &[0x12, 0x34, 0xab, 0xcd, 0xff, 0x00],
        None,
    ))
    .expect("rgb16");
    assert_eq!(tex.rgba(), &[0x12, 0xab, 0xff, 255]);

    // Palette entries expand through `PLTE` and `tRNS`.
    let tex = decode_png(&encode_png(
        (3, 1),
        ColorType::Indexed,
        BitDepth::Eight,
        &[2, 0, 1],
        Some((&[255, 0, 0, 0, 255, 0, 0, 0, 255], &[255, 128])),
    ))
    .expect("palette");
    assert_eq!(
        tex.rgba(),
        &[0, 0, 255, 255, 255, 0, 0, 255, 0, 255, 0, 128]
    );
}

#[test]
fn adam7_interlaced_png_decodes_every_pixel_in_place() {
    let tex = Texture2D::from_png_bytes(INTERLACED_PNG).expect("interlaced png");
    assert_eq!((tex.width(), tex.height()), (8, 8));
    for y in 0..8 {
        for x in 0..8 {
            let expected = [
                (x * 32 + 16) as u8,
                (y * 32 + 16) as u8,
                ((x + y) * 16) as u8,
                255,
            ];
            assert_eq!(pixel(&tex, x, y), expected, "pixel ({x}, {y})");
        }
    }
}

#[test]
fn jpeg_baseline_progressive_subsampled_gray_and_cmyk_decode_to_opaque_rgba8() {
    let color_fixtures: [(&str, &[u8], i32); 4] = [
        (
            "baseline",
            include_bytes!("fixtures/gradient-baseline.jpg"),
            6,
        ),
        (
            "progressive",
            include_bytes!("fixtures/gradient-progressive.jpg"),
            6,
        ),
        // 4:2:0 chroma subsampling blurs the red/green ramps slightly more.
        ("4:2:0", include_bytes!("fixtures/gradient-420.jpg"), 14),
        ("cmyk", include_bytes!("fixtures/gradient-cmyk.jpg"), 14),
    ];
    for (name, bytes, tolerance) in color_fixtures {
        let tex = decode_jpeg(bytes).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!((tex.width(), tex.height()), (16, 16), "{name}");
        assert!(tex.srgb());
        for y in 0..16 {
            for x in 0..16 {
                let got = pixel(&tex, x, y);
                let want = gradient_pixel(x, y);
                for c in 0..3 {
                    assert!(
                        (i32::from(got[c]) - i32::from(want[c])).abs() <= tolerance,
                        "{name} pixel ({x}, {y}) channel {c}: got {got:?}, want {want:?}"
                    );
                }
                assert_eq!(got[3], 255, "{name}: JPEG is always opaque");
            }
        }
    }

    // A photo-sized progressive 4:2:0 file decodes at its declared size with real detail.
    let poster = decode_jpeg(include_bytes!("fixtures/poster-progressive.jpg")).expect("poster");
    assert_eq!((poster.width(), poster.height()), (640, 360));
    let lumas: Vec<u32> = poster
        .rgba()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|p| u32::from(p[0]) + u32::from(p[1]) + u32::from(p[2]))
        .collect();
    let (darkest, brightest) = (lumas.iter().min(), lumas.iter().max());
    assert!(
        brightest > darkest.map(|d| d + 300).as_ref(),
        "poster should span dark and bright pixels ({darkest:?}..{brightest:?})"
    );

    // Grayscale replicates luma (Rec. 601 weights of the gradient) into RGB.
    let gray = decode_jpeg(include_bytes!("fixtures/gradient-gray.jpg")).expect("gray");
    for (x, y) in [(0, 0), (5, 9), (15, 15)] {
        let [r, g, b] = gradient_pixel(x, y).map(f32::from);
        let luma = (0.299 * r + 0.587 * g + 0.114 * b).round() as i32;
        let got = pixel(&gray, x, y);
        assert!(got[0] == got[1] && got[1] == got[2], "gray pixel {got:?}");
        assert!(
            (i32::from(got[0]) - luma).abs() <= 5,
            "gray ({x}, {y}): {got:?} vs {luma}"
        );
    }
}

#[test]
fn format_is_sniffed_from_magic_bytes_and_unknown_data_is_rejected() {
    let png = encode_png(
        (1, 1),
        ColorType::Rgba,
        BitDepth::Eight,
        &[1, 2, 3, 4],
        None,
    );
    let jpeg: &[u8] = include_bytes!("fixtures/gradient-baseline.jpg");
    assert_eq!(ImageFormat::sniff(&png), Some(ImageFormat::Png));
    assert_eq!(ImageFormat::sniff(jpeg), Some(ImageFormat::Jpeg));
    assert_eq!(ImageFormat::sniff(b"BM-not-an-image"), None);
    assert_eq!(
        ImageFormat::from_mime(" Image/JPEG "),
        Some(ImageFormat::Jpeg)
    );
    assert_eq!(ImageFormat::from_mime("image/webp"), None);
    assert_eq!(ImageFormat::Png.mime(), "image/png");

    assert_eq!(decode_image(&png).expect("png").rgba(), &[1, 2, 3, 4]);
    assert_eq!(Texture2D::from_image_bytes(jpeg).expect("jpeg").width(), 16);
    assert_eq!(Texture2D::from_jpeg_bytes(jpeg).expect("jpeg").height(), 16);
    assert_eq!(decode_image(b"GIF89a"), Err(ImageError::UnknownFormat));
    assert_eq!(decode_image(&[]), Err(ImageError::UnknownFormat));

    // The wrong decoder for the data reports an error instead of guessing.
    assert!(matches!(decode_png(jpeg), Err(ImageError::Png(_))));
    assert!(matches!(decode_jpeg(&png), Err(ImageError::Jpeg(_))));
}

#[test]
fn truncated_and_corrupt_files_return_errors_without_panicking() {
    let png = encode_png(
        (8, 8),
        ColorType::Rgba,
        BitDepth::Eight,
        &[77; 8 * 8 * 4],
        None,
    );
    let jpeg: &[u8] = include_bytes!("fixtures/gradient-progressive.jpg");

    // Every prefix of a valid file is either rejected or, once all pixel data is present, decoded
    // in full (JPEG also tolerates a missing tail); none may panic.
    for len in 0..png.len() {
        if let Ok(tex) = decode_png(&png[..len]) {
            assert_eq!(tex.rgba(), &[77; 8 * 8 * 4], "png prefix {len}");
        }
    }
    assert!(decode_png(&png[..png.len() / 2]).is_err());
    for len in 0..jpeg.len() {
        if let Ok(tex) = decode_jpeg(&jpeg[..len]) {
            assert_eq!((tex.width(), tex.height()), (16, 16), "jpeg prefix {len}");
        }
    }
    assert!(decode_jpeg(&jpeg[..40]).is_err());

    // Flipping bytes anywhere in the file must not panic either.
    for file in [png.as_slice(), jpeg, INTERLACED_PNG] {
        for i in 0..file.len() {
            let mut corrupt = file.to_vec();
            corrupt[i] ^= 0xa5;
            if let Ok(tex) = decode_image(&corrupt) {
                assert_eq!(tex.rgba().len(), (tex.width() * tex.height() * 4) as usize);
            }
        }
    }
}

#[test]
fn decode_limits_reject_oversized_images_before_decoding() {
    let png = encode_png(
        (8, 4),
        ColorType::Rgba,
        BitDepth::Eight,
        &[0; 8 * 4 * 4],
        None,
    );
    let jpeg: &[u8] = include_bytes!("fixtures/gradient-baseline.jpg");
    assert_eq!(DecodeLimits::default().max_pixels, DEFAULT_MAX_PIXELS);

    let tight = DecodeLimits::new().with_max_pixels(31);
    assert_eq!(
        decode_png_with_limits(&png, tight),
        Err(ImageError::TooLarge {
            width: 8,
            height: 4,
            max_pixels: 31
        })
    );
    assert!(decode_png_with_limits(&png, tight.with_max_pixels(32)).is_ok());
    assert!(matches!(
        decode_jpeg_with_limits(jpeg, tight),
        Err(ImageError::TooLarge {
            width: 16,
            height: 16,
            ..
        })
    ));
    assert!(matches!(
        decode_image_with_limits(jpeg, tight),
        Err(ImageError::TooLarge { .. })
    ));

    // A header that claims a huge image is refused without allocating its pixels.
    let mut huge = png.clone();
    huge[16..20].copy_from_slice(&60_000_u32.to_be_bytes());
    huge[20..24].copy_from_slice(&60_000_u32.to_be_bytes());
    assert!(decode_png(&huge).is_err());

    let message = decode_png_with_limits(&png, tight)
        .expect_err("limit")
        .to_string();
    assert!(
        message.contains("8x4") && message.contains("31"),
        "{message}"
    );
}

#[test]
fn image_decoder_plugs_into_the_gltf_loader_for_embedded_png_and_jpeg() {
    let png = encode_png(
        (2, 2),
        ColorType::Rgb,
        BitDepth::Eight,
        &[255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 0],
        None,
    );
    let jpeg: &[u8] = include_bytes!("fixtures/gradient-baseline.jpg");

    let mut builder = GlbBuilder::new();
    let png_tex = builder.add_raw_texture(
        "Albedo",
        "image/png",
        png,
        TextureWrap::ClampToEdge,
        TextureFilter::Nearest,
    );
    // Exporters mislabel images often enough that the magic bytes must win over the MIME type.
    let jpeg_tex = builder.add_raw_texture(
        "Emissive",
        "image/png",
        jpeg.to_vec(),
        TextureWrap::Repeat,
        TextureFilter::Linear,
    );
    let material = builder.add_material(
        ImportedMaterial::new("Textured")
            .with_base_color_texture(png_tex)
            .with_emissive([1.0, 1.0, 1.0], Some(jpeg_tex)),
    );
    let mesh = builder.add_mesh("Quad", MeshData::unit_plane(), Some(material));
    builder.add_node(ImportedNode::new("QuadNode", Transform::IDENTITY).with_mesh(mesh));
    let glb = builder.build();

    // Without a decoder the loader substitutes a 1×1 white placeholder.
    let plain = parse_glb_with_options(&glb, GltfLoadOptions::new()).expect("glb");
    let placeholder = plain.textures[0].texture.as_ref().expect("placeholder");
    assert_eq!((placeholder.width(), placeholder.height()), (1, 1));

    let options = GltfLoadOptions::new().with_image_decoder(image_decoder);
    let asset = parse_glb_with_options(&glb, options).expect("glb with decoder");
    let albedo = asset.textures[0].texture.as_ref().expect("png texture");
    assert_eq!((albedo.width(), albedo.height()), (2, 2));
    assert_eq!(pixel(albedo, 1, 0), [0, 255, 0, 255]);
    assert_eq!(pixel(albedo, 1, 1), [255, 255, 0, 255]);
    assert_eq!(albedo.wrap(), TextureWrap::ClampToEdge);
    assert_eq!(albedo.filter(), TextureFilter::Nearest);
    let emissive = asset.textures[1].texture.as_ref().expect("jpeg texture");
    assert_eq!((emissive.width(), emissive.height()), (16, 16));

    // Anything else is declined so the loader's built-in formats still get their turn.
    assert!(image_decoder(b"RGBA....", Some("image/x-rgba8")).is_none());
    assert!(image_decoder(b"not a png", Some("image/png")).is_none());
}

#[cfg(not(feature = "ktx2"))]
#[test]
fn ktx2_files_are_recognized_but_need_the_ktx2_feature() {
    let mut file = vec![
        0xab, b'K', b'T', b'X', b' ', b'2', b'0', 0xbb, 0x0d, 0x0a, 0x1a, 0x0a,
    ];
    file.extend_from_slice(&[0; 68]);
    assert_eq!(ImageFormat::sniff(&file), Some(ImageFormat::Ktx2));
    match decode_image(&file) {
        Err(ImageError::Unsupported(message)) => assert!(message.contains("ktx2"), "{message}"),
        other => panic!("expected an unsupported error, got {other:?}"),
    }
    assert!(image_decoder(&file, Some("image/ktx2")).is_none());
}
