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

/// CRC-32 of a PNG chunk's type and data.
fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = u32::MAX;
    for &byte in bytes {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xedb8_8320 & 0_u32.wrapping_sub(crc & 1));
        }
    }
    !crc
}

/// Rewrites every chunk CRC of a PNG, so that a deliberately damaged chunk still reaches the
/// decoder's parsing code instead of being dropped at the checksum.
fn repair_png_crcs(png: &mut [u8]) {
    let mut at = 8;
    while let Some(length) = png.get(at..at + 4) {
        let length = u32::from_be_bytes([length[0], length[1], length[2], length[3]]) as usize;
        let end = at + 8 + length;
        if end + 4 > png.len() {
            break;
        }
        let crc = crc32(&png[at + 4..end]);
        png[end..end + 4].copy_from_slice(&crc.to_be_bytes());
        at = end + 4;
    }
}

/// A PNG assembled from raw chunks, for layouts no encoder writes.
fn png_from_chunks(chunks: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
    let mut out = vec![0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];
    for (kind, data) in chunks {
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        out.extend_from_slice(*kind);
        out.extend_from_slice(data);
        out.extend_from_slice(&[0; 4]);
    }
    repair_png_crcs(&mut out);
    out
}

/// Every JPEG fixture. They were written by Pillow 11 (libjpeg-turbo) from the `16 × 16` gradient
/// of [`gradient_pixel`] with `quality=95`: `baseline` and `progressive` with `subsampling=0`,
/// `420` with `subsampling=2`, `gray` from the luma channel, and `cmyk` from the image converted
/// to CMYK. `poster-progressive` is `demo/relic-poster.png` resized to `640 × 360`.
///
/// `422-three-scans` was written by libjpeg-turbo's `cjpeg -quality 95 -sample 2x1` with a scan
/// script of `0; 1; 2;` (one component per scan). The two fixtures outside this list were written
/// the same way: `gradient-420-three-scans.jpg` with `-sample 2x2` and that script, and
/// `gradient-chroma-taller.jpg` with `-sample 1x1,1x1,1x2` and no script. `420-progressive` is
/// `cjpeg -quality 95 -sample 2x2` with a progressive script of one component per scan (DC scans
/// `0: 0 0 0 0;` for each component, then AC scans `0: 1 63 0 0;` for each).
const JPEG_FIXTURES: [(&str, &[u8]); 8] = [
    (
        "420-progressive",
        include_bytes!("fixtures/gradient-420-progressive.jpg"),
    ),
    (
        "422-three-scans",
        include_bytes!("fixtures/gradient-422-three-scans.jpg"),
    ),
    ("baseline", include_bytes!("fixtures/gradient-baseline.jpg")),
    (
        "progressive",
        include_bytes!("fixtures/gradient-progressive.jpg"),
    ),
    ("420", include_bytes!("fixtures/gradient-420.jpg")),
    ("gray", include_bytes!("fixtures/gradient-gray.jpg")),
    ("cmyk", include_bytes!("fixtures/gradient-cmyk.jpg")),
    ("poster", include_bytes!("fixtures/poster-progressive.jpg")),
];

/// Offset of the first start-of-frame segment of a JPEG.
fn frame_header(jpeg: &[u8]) -> usize {
    jpeg.windows(2)
        .position(|pair| pair[0] == 0xff && matches!(pair[1], 0xc0 | 0xc2))
        .expect("frame header")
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
    assert_eq!(ImageFormat::from_mime("IMAGE/Png"), Some(ImageFormat::Png));
    assert_eq!(ImageFormat::from_mime("image/gif"), None);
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
fn truncated_files_are_rejected() {
    let png = encode_png(
        (8, 8),
        ColorType::Rgba,
        BitDepth::Eight,
        &[77; 8 * 8 * 4],
        None,
    );
    // A PNG is only complete once its last data chunk is in; from there on it decodes in full.
    for len in 0..png.len() {
        if let Ok(tex) = decode_png(&png[..len]) {
            assert_eq!(tex.rgba(), &[77; 8 * 8 * 4], "png prefix {len}");
            assert!(len >= png.len() - 12, "png prefix {len} lacks pixel data");
        }
    }
    for len in 0..INTERLACED_PNG.len() - 12 {
        assert!(decode_png(&INTERLACED_PNG[..len]).is_err(), "prefix {len}");
    }

    // A JPEG cut anywhere would decode with gray in place of the missing part; it is refused.
    for (name, jpeg) in JPEG_FIXTURES {
        let step = if jpeg.len() > 2000 { 499 } else { 1 };
        for len in (0..jpeg.len()).step_by(step) {
            assert!(
                matches!(
                    decode_image(&jpeg[..len]),
                    Err(ImageError::Jpeg(_) | ImageError::UnknownFormat)
                ),
                "{name} prefix {len} of {}",
                jpeg.len()
            );
        }
        decode_jpeg(jpeg).unwrap_or_else(|e| panic!("{name}: {e}"));
    }
}

#[test]
fn corrupt_files_never_panic_or_return_a_misshapen_texture() {
    let palette_png = encode_png(
        (5, 3),
        ColorType::Indexed,
        BitDepth::Two,
        &[0b0001_1011, 0b0100_0000, 0b1110_0100, 0b1100_0000, 0, 0],
        Some((&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], &[9, 8])),
    );
    let rgba_png = encode_png(
        (8, 8),
        ColorType::Rgba,
        BitDepth::Eight,
        &[77; 8 * 8 * 4],
        None,
    );
    let check = |bytes: &[u8]| {
        if let Ok(tex) = decode_image(bytes) {
            assert_eq!(tex.rgba().len(), (tex.width() * tex.height() * 4) as usize);
        }
    };
    // PNG chunks carry checksums, so damage is tried both as it is (caught by the checksum) and
    // with the checksums repaired (reaching the chunk parsers).
    for png in [palette_png.as_slice(), &rgba_png, INTERLACED_PNG] {
        for i in 0..png.len() {
            for flip in [0x01, 0x80, 0xa5, 0xff] {
                let mut corrupt = png.to_vec();
                corrupt[i] ^= flip;
                check(&corrupt);
                repair_png_crcs(&mut corrupt);
                check(&corrupt);
            }
        }
    }
    for (_, jpeg) in JPEG_FIXTURES {
        let step = if jpeg.len() > 2000 { 499 } else { 1 };
        for i in (0..jpeg.len()).step_by(step) {
            for flip in [0x01, 0x80, 0xa5, 0xff] {
                let mut corrupt = jpeg.to_vec();
                corrupt[i] ^= flip;
                check(&corrupt);
            }
        }
    }
}

#[test]
fn palette_and_transparency_chunks_of_unexpected_length_decode_without_panicking() {
    // 2 × 1, 8-bit palette indices 0 and 1, stored uncompressed.
    let header = [0, 0, 0, 2, 0, 0, 0, 1, 8, 3, 0, 0, 0];
    let data = [
        0x78, 0x01, 0x01, 0x03, 0x00, 0xfc, 0xff, 0x00, 0x00, 0x01, 0x00, 0x04, 0x00, 0x02,
    ];
    let decode = |palette: &[u8], alpha: Option<&[u8]>| {
        let mut chunks: Vec<(&[u8; 4], &[u8])> = vec![(b"IHDR", &header), (b"PLTE", palette)];
        if let Some(alpha) = alpha {
            chunks.push((b"tRNS", alpha));
        }
        chunks.push((b"IDAT", &data));
        chunks.push((b"IEND", &[]));
        decode_png(&png_from_chunks(&chunks))
    };
    let pixels = |tex: Texture2D| [pixel(&tex, 0, 0), pixel(&tex, 1, 0)];

    let whole = decode(&[10, 20, 30, 40, 50, 60], Some(&[7])).expect("valid palette");
    assert_eq!(pixels(whole), [[10, 20, 30, 7], [40, 50, 60, 255]]);

    // A stray byte after the last whole entry is ignored; index 1 then has no entry and is
    // opaque black. The `png` crate's own palette expansion panics on this file.
    let stray = decode(&[10, 20, 30, 40], None).expect("stray palette byte");
    assert_eq!(pixels(stray), [[10, 20, 30, 255], [0, 0, 0, 255]]);
    // More alpha values than palette entries: the extra ones are ignored.
    let long_alpha = decode(&[10, 20, 30], Some(&[1, 2, 3, 4])).expect("long tRNS");
    assert_eq!(pixels(long_alpha), [[10, 20, 30, 1], [0, 0, 0, 255]]);

    // The same stray byte in an Adam7-interlaced file, where each pixel is its own pass row.
    let mut interlaced_header = header;
    interlaced_header[12] = 1;
    let interlaced_data = [
        0x78, 0x01, 0x01, 0x04, 0x00, 0xfb, 0xff, 0x00, 0x00, 0x00, 0x01, 0x00, 0x05, 0x00, 0x02,
    ];
    let interlaced = decode_png(&png_from_chunks(&[
        (b"IHDR", &interlaced_header),
        (b"PLTE", &[10, 20, 30, 40]),
        (b"IDAT", &interlaced_data),
        (b"IEND", &[]),
    ]))
    .expect("interlaced palette png");
    assert_eq!(pixels(interlaced), [[10, 20, 30, 255], [0, 0, 0, 255]]);
    #[expect(
        clippy::let_underscore_must_use,
        reason = "fuzz matrix checks decode never panics on mismatched palette/alpha lengths"
    )]
    for palette_len in [0, 1, 2, 5, 767, 768, 769, 771, 1024] {
        for alpha_len in [0, 1, 255, 256, 257, 600] {
            let _ = decode(&vec![9; palette_len], Some(&vec![5; alpha_len]));
        }
    }
}

#[test]
fn packed_palette_indices_are_read_from_the_high_bits_first() {
    // Four palette entries whose red channel is ten times their index.
    let palette = [0, 0, 0, 10, 0, 0, 20, 0, 0, 30, 0, 0];
    let reds = |depth: BitDepth, width: u32, rows: &[u8]| -> Vec<u8> {
        let height = 2;
        let png = encode_png(
            (width, height),
            ColorType::Indexed,
            depth,
            rows,
            Some((&palette, &[])),
        );
        let tex = decode_png(&png).expect("palette png");
        assert_eq!((tex.width(), tex.height()), (width, height));
        tex.rgba()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|px| px[0])
            .collect()
    };
    // The leftmost pixel sits in the most significant bits, and each row starts a new byte.
    assert_eq!(
        reds(
            BitDepth::One,
            9,
            &[0b0110_0001, 0b1000_0000, 0b1000_0000, 0b0000_0000]
        ),
        [0, 10, 10, 0, 0, 0, 0, 10, 10, 10, 0, 0, 0, 0, 0, 0, 0, 0]
    );
    assert_eq!(
        reds(
            BitDepth::Two,
            5,
            &[0b0001_1011, 0b0100_0000, 0b1110_0100, 0b1100_0000]
        ),
        [0, 10, 20, 30, 10, 30, 20, 10, 0, 30]
    );
    assert_eq!(
        reds(BitDepth::Four, 3, &[0x01, 0x20, 0x32, 0x10]),
        [0, 10, 20, 30, 20, 10]
    );
}

#[test]
fn a_jpeg_whose_first_component_is_sampled_more_coarsely_is_rejected() {
    // Encoders give luma the finest sampling. The decoder behind this crate returns wrong pixels
    // for the reverse and can panic on it, so such a frame is refused up front.
    let rejected = |jpeg: &[u8], what: &str| {
        let error = decode_jpeg(jpeg).expect_err(what);
        assert!(error.to_string().contains("sampling"), "{what}: {error}");
        assert!(image_decoder(jpeg, None).is_none(), "{what}");
    };
    for (name, jpeg) in [
        (
            "baseline",
            &include_bytes!("fixtures/gradient-baseline.jpg")[..],
        ),
        (
            "progressive",
            include_bytes!("fixtures/gradient-progressive.jpg"),
        ),
    ] {
        let at = frame_header(jpeg);
        // Three bytes per component from offset 10: id, sampling factors, quantization table.
        assert_eq!(jpeg[at + 11], 0x11, "luma is 1x1 in the {name} fixture");
        for (component, factors) in [(1, 0x21), (1, 0x12), (2, 0x21), (2, 0x12), (2, 0x22)] {
            let mut reversed = jpeg.to_vec();
            reversed[at + 11 + component * 3] = factors;
            rejected(
                &reversed,
                &format!("{name}, component {component} at {factors:#x}"),
            );

            // Fill bytes before the frame header's marker do not hide it either.
            let mut filled = reversed[..at].to_vec();
            filled.push(0xff);
            filled.extend_from_slice(&reversed[at..]);
            rejected(&filled, &format!("{name} after a fill byte"));

            // A marker before the frame header that the decoder skips by its length must not
            // hide the header from the check. Read as a bare marker, each of these would be
            // followed by a made-up segment that swallows the rest of the headers.
            for marker in [0x01, 0xd0, 0xd7, 0xd8] {
                let mut hidden = reversed[..2].to_vec();
                hidden.extend_from_slice(&[0xff, marker, 0x00, 0x06, 0xff, 0xe0, 0x7f, 0xff]);
                hidden.extend_from_slice(&reversed[2..]);
                rejected(&hidden, &format!("{name} behind marker {marker:#x}"));
            }
        }
    }
    // A real file of this kind, with the last component twice as tall as luma.
    rejected(
        include_bytes!("fixtures/gradient-chroma-taller.jpg"),
        "taller chroma",
    );

    // Finer or equal luma is the normal case and still decodes.
    decode_jpeg(include_bytes!("fixtures/gradient-420.jpg")).expect("4:2:0");
}

#[test]
fn a_baseline_jpeg_stored_one_component_per_scan_decodes_unless_subsampled_down() {
    // One component per scan with 4:2:2 sampling is decoded correctly.
    let tex = decode_jpeg(include_bytes!("fixtures/gradient-422-three-scans.jpg")).expect("4:2:2");
    for y in 0..16 {
        for x in 0..16 {
            let (got, want) = (pixel(&tex, x, y), gradient_pixel(x, y));
            for c in 0..3 {
                assert!(
                    (i32::from(got[c]) - i32::from(want[c])).abs() <= 14,
                    "({x}, {y}): {got:?} vs {want:?}"
                );
            }
        }
    }
    // With 4:2:0 sampling the decoder returns wrong pixels for that layout, so it is refused.
    let error = decode_jpeg(include_bytes!("fixtures/gradient-420-three-scans.jpg"))
        .expect_err("4:2:0 in three scans");
    assert!(error.to_string().contains("layout"), "{error}");
}

#[test]
fn end_of_image_bytes_inside_a_segment_do_not_make_a_truncated_jpeg_complete() {
    let jpeg: &[u8] = include_bytes!("fixtures/gradient-progressive.jpg");
    let scans: Vec<usize> = jpeg
        .windows(2)
        .enumerate()
        .filter(|(_, pair)| *pair == [0xff, 0xda])
        .map(|(i, _)| i)
        .collect();
    assert!(scans.len() > 2, "the progressive fixture has several scans");
    // A comment holding the end-of-image marker's bytes, before the first scan or between scans.
    for at in [scans[0], scans[1], scans[2]] {
        let mut with_comment = jpeg[..at].to_vec();
        with_comment.extend_from_slice(&[0xff, 0xfe, 0x00, 0x04, 0xff, 0xd9]);
        with_comment.extend_from_slice(&jpeg[at..]);
        decode_jpeg(&with_comment).expect("a comment does not invalidate the file");
        for cut in [at + 6, at + 20, with_comment.len() - 2] {
            assert!(
                decode_jpeg(&with_comment[..cut]).is_err(),
                "comment at {at}, cut at {cut}"
            );
        }
    }
}

#[test]
fn ycck_jpeg_decodes_like_the_reference_decoder() {
    // The CMYK fixture with its Adobe transform flag switched from 0 (CMYK) to 2 (YCCK), which
    // makes a decoder read the same data as luma, chroma and black. Expected values are Pillow's.
    let mut ycck = include_bytes!("fixtures/gradient-cmyk.jpg").to_vec();
    let adobe = ycck
        .windows(5)
        .position(|w| w == b"Adobe")
        .expect("Adobe segment");
    assert_eq!(ycck[adobe + 11], 0);
    ycck[adobe + 11] = 2;
    let tex = decode_jpeg(&ycck).expect("ycck");
    for ((x, y), want) in [
        ((0, 0), [247, 206, 255]),
        ((15, 0), [7, 0, 220]),
        ((0, 15), [247, 255, 34]),
        ((15, 15), [7, 48, 0]),
        ((8, 8), [119, 122, 105]),
    ] {
        let got = pixel(&tex, x, y);
        for c in 0..3 {
            assert!(
                (i32::from(got[c]) - want[c]).abs() <= 6,
                "({x}, {y}): {got:?} vs {want:?}"
            );
        }
        assert_eq!(got[3], 255);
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
    assert_eq!(DecodeLimits::default().max_pixels, 8192 * 8192);
    assert_eq!(DEFAULT_MAX_PIXELS, 67_108_864);

    let tight = DecodeLimits::new().with_max_pixels(31);
    assert_eq!(
        decode_png_with_limits(&png, tight),
        Err(ImageError::TooLarge {
            width: 8,
            height: 4,
            max_pixels: 31
        })
    );
    let _tex = decode_png_with_limits(&png, tight.with_max_pixels(32)).unwrap();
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

    // A header that claims more pixels than the limit is refused by the limit, and one that
    // claims more than the file could possibly inflate to is refused as too short; neither
    // allocates the claimed size.
    let resized = |side: u32| {
        let mut forged = png.clone();
        forged[16..20].copy_from_slice(&side.to_be_bytes());
        forged[20..24].copy_from_slice(&side.to_be_bytes());
        repair_png_crcs(&mut forged);
        decode_png(&forged)
    };
    assert_eq!(
        resized(60_000),
        Err(ImageError::TooLarge {
            width: 60_000,
            height: 60_000,
            max_pixels: DEFAULT_MAX_PIXELS
        })
    );
    let too_short = resized(8192).expect_err("forged size").to_string();
    assert!(too_short.contains("too short"), "{too_short}");
    // A blank image is as compressible as a PNG gets, and it is not mistaken for a forged one.
    let blank = encode_png(
        (1024, 1024),
        ColorType::Rgba,
        BitDepth::Sixteen,
        &vec![0; 1024 * 1024 * 8],
        None,
    );
    assert!(blank.len() < 1024 * 1024 * 8 / 256, "{} bytes", blank.len());
    assert_eq!(
        decode_png(&blank).expect("blank png").rgba().len(),
        1024 * 1024 * 4
    );
    // Dimensions whose stored size overflows 64 bits are refused by the limit like any other.
    let enormous = png_from_chunks(&[
        (
            b"IHDR",
            &[
                0x7f, 0xff, 0xff, 0xff, 0x7f, 0xff, 0xff, 0xff, 16, 6, 0, 0, 0,
            ],
        ),
        (b"IDAT", &[]),
        (b"IEND", &[]),
    ]);
    assert!(matches!(
        decode_png(&enormous),
        Err(ImageError::TooLarge { .. })
    ));

    // The pixel limit is the only size limit: a JPEG wider than the decoder's own default cap
    // of 16384 is judged by its pixel count.
    let mut wide = jpeg.to_vec();
    let at = frame_header(&wide);
    wide[at + 7..at + 9].copy_from_slice(&17_000_u16.to_be_bytes());
    assert_eq!(
        decode_jpeg_with_limits(&wide, DecodeLimits::new().with_max_pixels(17_000 * 16 - 1)),
        Err(ImageError::TooLarge {
            width: 17_000,
            height: 16,
            max_pixels: 17_000 * 16 - 1
        })
    );
    assert!(!matches!(
        decode_jpeg(&wide),
        Err(ImageError::TooLarge { .. })
    ));
    let mut tall = jpeg.to_vec();
    tall[at + 5..at + 7].copy_from_slice(&17_000_u16.to_be_bytes());
    assert_eq!(
        decode_jpeg_with_limits(&tall, DecodeLimits::new().with_max_pixels(1000)),
        Err(ImageError::TooLarge {
            width: 16,
            height: 17_000,
            max_pixels: 1000
        })
    );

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
    let normal_tex = builder.add_raw_texture(
        "Normal",
        "image/png",
        encode_png(
            (1, 1),
            ColorType::Rgb,
            BitDepth::Eight,
            &[128, 128, 255],
            None,
        ),
        TextureWrap::Repeat,
        TextureFilter::Linear,
    );
    let material = builder.add_material(
        ImportedMaterial::new("Textured")
            .with_base_color_texture(png_tex)
            .with_normal_texture(normal_tex, 1.0)
            .with_emissive([1.0, 1.0, 1.0], Some(jpeg_tex)),
    );
    let mesh = builder.add_mesh("Quad", MeshData::unit_plane(), Some(material));
    builder.add_node(ImportedNode::new("QuadNode", Transform::IDENTITY).with_mesh(mesh));
    let glb = builder.build();

    // Without a decoder the loader reads the PNG with its own small decoder, and substitutes a
    // 1×1 white placeholder for the JPEG.
    let plain = parse_glb_with_options(&glb, GltfLoadOptions::new()).expect("glb");
    let builtin = plain.textures[0].texture.as_ref().expect("built-in png");
    assert_eq!((builtin.width(), builtin.height()), (2, 2));
    let placeholder = plain.textures[1].texture.as_ref().expect("placeholder");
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
    // Decoded images start out as sRGB color; the loader marks data maps as linear.
    assert!(albedo.srgb() && emissive.srgb());
    let normal = asset.textures[2].texture.as_ref().expect("normal map");
    assert!(!normal.srgb(), "a normal map must not be gamma-decoded");
    assert_eq!(pixel(normal, 0, 0), [128, 128, 255, 255]);

    // Anything else is declined so the loader's built-in formats still get their turn; the
    // declared MIME type never makes non-image bytes decode.
    assert!(image_decoder(b"RGBA....", Some("image/x-rgba8")).is_none());
    assert!(image_decoder(b"not a png", Some("image/png")).is_none());
    assert!(image_decoder(jpeg, Some("text/plain")).is_some());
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

#[cfg(not(feature = "webp"))]
#[test]
fn webp_files_are_recognized_but_need_the_webp_feature() {
    let file: &[u8] = include_bytes!("fixtures/gradient-lossless.webp");
    assert_eq!(ImageFormat::sniff(file), Some(ImageFormat::WebP));
    assert_eq!(
        ImageFormat::from_mime("image/webp"),
        Some(ImageFormat::WebP)
    );
    match decode_image(file) {
        Err(ImageError::Unsupported(message)) => assert!(message.contains("webp"), "{message}"),
        other => panic!("expected an unsupported error, got {other:?}"),
    }
    assert!(image_decoder(file, Some("image/webp")).is_none());
}
