use super::*;
use crate::math::hash;

fn noise_texture(width: u32, height: u32, with_alpha: bool) -> Texture2D {
    let mut rgba = Vec::with_capacity((width * height * 4) as usize);
    for i in 0..(width * height) as i32 {
        for channel in 0..4 {
            let value = (hash(i, channel) * 255.0) as u8;
            rgba.push(if channel == 3 && !with_alpha {
                255
            } else {
                value
            });
        }
    }
    Texture2D::from_rgba8(width, height, rgba)
}

fn round_trip(texture: &Texture2D) -> Texture2D {
    decode_png(&encode_png(texture)).expect("encoder output decodes")
}

/// Wraps `filtered` scanline bytes into a PNG whose zlib stream is one *stored* DEFLATE block.
fn png_with_stored_idat(
    width: u32,
    height: u32,
    depth: u8,
    color_type: u8,
    extra: &[(&[u8; 4], &[u8])],
    filtered: &[u8],
) -> Vec<u8> {
    let mut header = Vec::new();
    header.extend_from_slice(&width.to_be_bytes());
    header.extend_from_slice(&height.to_be_bytes());
    header.extend_from_slice(&[depth, color_type, 0, 0, 0]);

    // Stored blocks hold at most 65 535 bytes each; the last one carries the final-block flag.
    let mut stream = vec![0x78, 0x01];
    let blocks: Vec<&[u8]> = if filtered.is_empty() {
        vec![filtered]
    } else {
        filtered.chunks(usize::from(u16::MAX)).collect()
    };
    for (index, block) in blocks.iter().enumerate() {
        stream.push(u8::from(index + 1 == blocks.len()));
        stream.extend_from_slice(&(block.len() as u16).to_le_bytes());
        stream.extend_from_slice(&(!(block.len() as u16)).to_le_bytes());
        stream.extend_from_slice(block);
    }
    stream.extend_from_slice(&zlib::adler32(filtered).to_be_bytes());

    let mut out = SIGNATURE.to_vec();
    push_chunk(&mut out, b"IHDR", &header);
    for (kind, data) in extra {
        push_chunk(&mut out, kind, data);
    }
    push_chunk(&mut out, b"IDAT", &stream);
    push_chunk(&mut out, b"IEND", &[]);
    out
}

#[test]
fn checksums_match_reference_vectors() {
    // Reference values from the zlib / PNG specifications' "123456789" and "Wikipedia" vectors.
    assert_eq!(crc32(&[b"123456789"]), 0xCBF4_3926);
    assert_eq!(crc32(&[b"1234", b"56789"]), 0xCBF4_3926);
    assert_eq!(zlib::adler32(b"Wikipedia"), 0x11E6_0398);
}

#[test]
fn encoder_round_trips_procedural_and_noisy_textures_losslessly() {
    let textures = [
        Texture2D::checkerboard(32, 4, 0xffcc33, 0x202428),
        Texture2D::uv_grid(64, 8, 2, 0xffffff, 0x101418),
        Texture2D::radial_glow(48, 0x66ccff, 2.0),
        Texture2D::normal_wave(40, 3.0, 0.6),
        Texture2D::solid_rgba8([12, 200, 99, 255], true),
        noise_texture(37, 19, false),
        noise_texture(23, 41, true),
    ];
    for texture in &textures {
        let decoded = round_trip(texture);
        assert_eq!(
            (decoded.width(), decoded.height()),
            (texture.width(), texture.height())
        );
        assert_eq!(decoded.rgba(), texture.rgba());
    }
}

#[test]
fn encoder_writes_a_well_formed_chunk_stream() {
    let png = encode_png(&Texture2D::checkerboard(8, 2, 0xff0000, 0x0000ff));
    assert_eq!(&png[..8], &SIGNATURE);

    let mut kinds = Vec::new();
    let mut rest = &png[8..];
    while !rest.is_empty() {
        let len = u32::from_be_bytes(rest[..4].try_into().unwrap()) as usize;
        let kind = &rest[4..8];
        let data = &rest[8..8 + len];
        let crc = u32::from_be_bytes(rest[8 + len..12 + len].try_into().unwrap());
        assert_eq!(crc, crc32(&[kind, data]), "chunk CRC covers type + data");
        kinds.push(String::from_utf8_lossy(kind).into_owned());
        rest = &rest[12 + len..];
    }
    assert_eq!(kinds, ["IHDR", "sRGB", "IDAT", "IEND"]);
    // Opaque input is stored as 8-bit truecolor without an alpha channel.
    assert_eq!(&png[24..26], &[8, 2]);
}

#[test]
fn encoder_keeps_alpha_and_omits_srgb_chunk_for_linear_data() {
    let texture = noise_texture(9, 7, true).with_srgb(false);
    let png = encode_png(&texture);
    assert_eq!(&png[24..26], &[8, 6]);
    assert!(!png.windows(4).any(|w| w == b"sRGB"));
    assert_eq!(round_trip(&texture).rgba(), texture.rgba());
}

#[test]
fn repetitive_images_compress_far_below_their_raw_size() {
    let texture = Texture2D::checkerboard(256, 8, 0xffffff, 0x000000);
    let png = encode_png(&texture);
    assert!(
        png.len() < texture.rgba().len() / 20,
        "{} bytes for {} raw",
        png.len(),
        texture.rgba().len()
    );
}

#[test]
fn zlib_round_trips_edge_case_payloads() {
    let long_run = vec![7u8; 100_000];
    // A 40 000-byte block of noise repeated once: the only match for the second copy lies
    // 40 000 bytes back, beyond the 32 KiB window DEFLATE can reference.
    let block: Vec<u8> = (0..40_000).map(|i| (hash(i, 4) * 255.0) as u8).collect();
    let far_repeat = [block.as_slice(), block.as_slice()].concat();
    let noise: Vec<u8> = (0..5000).map(|i| (hash(i, 9) * 255.0) as u8).collect();
    let payloads: [&[u8]; 6] = [&[], &[42], &[1, 2], &long_run, &far_repeat, &noise];
    for payload in payloads {
        let packed = zlib::compress(payload);
        assert_eq!(
            zlib::decompress(&packed, payload.len()).as_deref(),
            Some(payload)
        );
        // The stream trailer is the Adler-32 of the uncompressed bytes.
        assert_eq!(
            &packed[packed.len() - 4..],
            &zlib::adler32(payload).to_be_bytes()
        );
    }
}

#[test]
fn decoder_reads_dynamic_huffman_streams_from_a_reference_encoder() {
    // 8×8 RGBA gradient written by CPython's `zlib.compress(level=9)` (dynamic Huffman block).
    let png = REFERENCE_DYNAMIC_PNG;
    let texture = decode_png(png).expect("reference PNG decodes");
    assert_eq!((texture.width(), texture.height()), (8, 8));
    for y in 0..8u32 {
        for x in 0..8u32 {
            let i = ((y * 8 + x) * 4) as usize;
            let expected = [
                (x * 32) as u8,
                (y * 32) as u8,
                ((x + y) * 16) as u8,
                (255 - x * 8) as u8,
            ];
            assert_eq!(&texture.rgba()[i..i + 4], &expected, "pixel ({x}, {y})");
        }
    }
}

#[test]
fn decoder_expands_palette_grayscale_and_sixteen_bit_images() {
    // 4×1 indexed image at 2 bits per pixel: indices 0, 1, 2, 3 packed into one byte.
    let palette = [255, 0, 0, 0, 255, 0, 0, 0, 255, 9, 8, 7];
    let indexed = png_with_stored_idat(
        4,
        1,
        2,
        3,
        &[(b"PLTE", &palette), (b"tRNS", &[255, 128])],
        &[0, 0b0001_1011],
    );
    assert_eq!(
        decode_png(&indexed).expect("indexed").rgba(),
        &[255, 0, 0, 255, 0, 255, 0, 128, 0, 0, 255, 255, 9, 8, 7, 255]
    );

    // 8×1 bilevel grayscale with white (sample 1) keyed out as transparent.
    let bilevel = png_with_stored_idat(8, 1, 1, 0, &[(b"tRNS", &[0, 1])], &[0, 0b1010_0000]);
    assert_eq!(
        &decode_png(&bilevel).expect("bilevel").rgba()[..12],
        &[255, 255, 255, 0, 0, 0, 0, 255, 255, 255, 255, 0]
    );

    // 1×1 16-bit gray + alpha keeps the high byte of every sample.
    let deep = png_with_stored_idat(1, 1, 16, 4, &[], &[0, 0x80, 0x12, 0x40, 0xFF]);
    assert_eq!(
        decode_png(&deep).expect("16-bit").rgba(),
        &[0x80, 0x80, 0x80, 0x40]
    );
}

#[test]
fn decoder_reverses_every_scanline_filter() {
    // 3×9 grayscale image. The filtered bytes are literals worked out from the PNG specification
    // (and checked against Pillow), not produced by this module's own predictor, so a predictor
    // that is wrong the same way in both directions cannot pass.
    #[rustfmt::skip]
    let pixels: [[u8; 3]; 9] = [
        [10, 20, 200],
        [30, 45, 7],
        [50, 60, 250],
        [71, 80, 3],
        [90, 100, 110],
        [60, 95, 105],
        [61, 94, 200],
        [20, 25, 90],
        [10, 77, 91],
    ];
    #[rustfmt::skip]
    let filtered: [[u8; 4]; 9] = [
        [0, 10, 20, 200], // None
        [1, 30, 15, 218], // Sub
        [2, 20, 15, 243], // Up
        [3, 46, 15, 94], // Average; 71 + 60 is odd and rounds down
        [4, 19, 10, 107], // Paeth
        [4, 226, 35, 251], // Paeth; last byte ties up and up-left and takes up
        [3, 31, 16, 101], // Average; 94 + 105 is odd
        [2, 215, 187, 146], // Up
        [4, 246, 67, 1], // Paeth; middle byte ties left and up-left and takes left
    ];
    let png = png_with_stored_idat(3, 9, 8, 0, &[], filtered.as_flattened());
    let gray: Vec<u8> = decode_png(&png)
        .expect("filtered")
        .rgba()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|p| p[0])
        .collect();
    assert_eq!(gray, pixels.as_flattened());
}

#[test]
fn decoder_rejects_malformed_truncated_and_oversized_input() {
    let valid = encode_png(&noise_texture(6, 5, true));
    assert!(decode_png(&valid).is_some());

    assert!(decode_png(&[]).is_none());
    assert!(decode_png(b"not a png at all").is_none());
    for cut in [8, 20, 33, valid.len() / 2, valid.len() - 13] {
        assert!(decode_png(&valid[..cut]).is_none(), "truncated at {cut}");
    }

    // Interlaced, zero-sized, bad bit depth, and absurdly large headers are refused up front.
    let mut interlaced = png_with_stored_idat(1, 1, 8, 0, &[], &[0, 7]);
    assert!(decode_png(&interlaced).is_some());
    interlaced[28] = 1;
    assert!(decode_png(&interlaced).is_none());
    assert!(decode_png(&png_with_stored_idat(0, 1, 8, 0, &[], &[0])).is_none());
    assert!(decode_png(&png_with_stored_idat(1, 1, 3, 0, &[], &[0, 7])).is_none());
    assert!(decode_png(&png_with_stored_idat(1, 1, 8, 5, &[], &[0, 7])).is_none());
    assert!(decode_png(&png_with_stored_idat(60_000, 60_000, 8, 6, &[], &[0, 7])).is_none());
    // The stream must fill the image exactly: three bytes where a 2×2 image needs six.
    assert!(decode_png(&png_with_stored_idat(2, 2, 8, 0, &[], &[0, 1, 2])).is_none());

    // Unknown filter byte, palette index past the table, and a back-reference before the start.
    assert!(decode_png(&png_with_stored_idat(1, 1, 8, 0, &[], &[9, 7])).is_none());
    let short_palette = png_with_stored_idat(1, 1, 8, 3, &[(b"PLTE", &[1, 2, 3])], &[0, 4]);
    assert!(decode_png(&short_palette).is_none());
    assert!(zlib::decompress(&[0x78, 0x9C, 0x03, 0x02], 16).is_none());
    assert!(zlib::decompress(&[0x78, 0x9C, 0x07], 16).is_none());

    // Flipping any single byte must never panic, whatever it decodes to.
    for i in 0..valid.len() {
        let mut corrupt = valid.clone();
        corrupt[i] ^= 0x5A;
        let _ = decode_png(&corrupt);
    }
}

#[test]
fn decoder_refuses_output_larger_than_the_header_declares() {
    // A 1×1 header fronting a stream that inflates to 100 000 bytes is cut off, not buffered.
    let bomb = zlib::compress(&vec![0u8; 100_000]);
    assert!(zlib::decompress(&bomb, 2).is_none());
    assert_eq!(
        zlib::decompress(&bomb, 100_000).map(|v| v.len()),
        Some(100_000)
    );
}

#[test]
fn decoder_refuses_images_over_the_pixel_limit_before_inflating_them() {
    // A complete, valid 1-bit image one pixel over the cap: only the cap can refuse it.
    let width = MAX_PNG_PIXELS as u32 + 1;
    let filtered = vec![0u8; 1 + (width as usize).div_ceil(8)];
    let over_cap = png_with_stored_idat(width, 1, 1, 0, &[], &filtered);
    assert!(decode_png(&over_cap).is_none());

    // A caller's own limit is exact, and cannot raise the cap.
    let small = encode_png(&noise_texture(4, 4, true));
    assert!(decode_png_within(&small, 16).is_some());
    assert!(decode_png_within(&small, 15).is_none());
    assert!(decode_png_within(&over_cap, usize::MAX).is_none());
}

#[test]
fn encoder_picks_the_filter_that_flattens_each_scanline() {
    // Every row is the same horizontal ramp: Sub turns the first row into a constant, and Up turns
    // each later row into zeros. Stored unfiltered, the image would not compress at all.
    let rgba: Vec<u8> = (0..16 * 16)
        .flat_map(|i| {
            let x = (i % 16) as u8;
            [x * 16, x * 7, 255 - x * 3, 255]
        })
        .collect();
    let png = encode_png(&Texture2D::from_rgba8(16, 16, rgba));
    let idat = png
        .windows(4)
        .position(|w| w == b"IDAT")
        .expect("IDAT chunk");
    let len = u32::from_be_bytes([png[idat - 4], png[idat - 3], png[idat - 2], png[idat - 1]]);
    let stream = &png[idat + 4..idat + 4 + len as usize];
    let scanlines = zlib::decompress(stream, 16 * (16 * 3 + 1)).expect("inflates");
    let filters: Vec<u8> = scanlines.chunks(16 * 3 + 1).map(|row| row[0]).collect();
    assert_eq!(filters[0], 1, "first row: Sub");
    assert!(
        filters[1..].iter().all(|&f| f == 2),
        "later rows: Up, got {filters:?}"
    );
}

#[rustfmt::skip]
const REFERENCE_DYNAMIC_PNG: &[u8] = &[
    0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D, 0x49, 0x48, 0x44, 0x52,
    0x00, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00, 0x08, 0x08, 0x06, 0x00, 0x00, 0x00, 0xC4, 0x0F, 0xBE,
    0x8B, 0x00, 0x00, 0x00, 0xBB, 0x49, 0x44, 0x41, 0x54, 0x78, 0xDA, 0x0D, 0xCA, 0x31, 0x01, 0x04,
    0x21, 0x0C, 0x04, 0xC0, 0x48, 0x78, 0x09, 0x91, 0x70, 0x12, 0x22, 0xE1, 0x24, 0xAC, 0x04, 0x24,
    0xAC, 0x04, 0x24, 0x44, 0xC2, 0x49, 0x48, 0xF7, 0x25, 0xDF, 0x51, 0x92, 0x8E, 0x92, 0x92, 0x92,
    0xBF, 0xA9, 0x47, 0x44, 0xE4, 0xA8, 0x7C, 0xB6, 0x89, 0x2E, 0xC8, 0x35, 0x29, 0x36, 0x5C, 0xEE,
    0x1E, 0x82, 0x96, 0x52, 0xBE, 0x22, 0xFA, 0x39, 0xAA, 0xBA, 0x4D, 0xAF, 0x05, 0xB5, 0x49, 0xBD,
    0x87, 0x2B, 0x7A, 0x68, 0x69, 0xA9, 0x7C, 0x83, 0xE9, 0x51, 0xBB, 0xB6, 0x99, 0x2D, 0xD8, 0x3D,
    0x69, 0x18, 0x6E, 0xA5, 0x87, 0xB1, 0xA5, 0xD5, 0x37, 0xE0, 0x3A, 0x0A, 0xDB, 0x86, 0x7B, 0x01,
    0x98, 0x44, 0x19, 0x0E, 0xF6, 0x40, 0x6D, 0x09, 0x7F, 0x03, 0xED, 0x28, 0xEF, 0x6D, 0xC4, 0x02,
    0xCB, 0x24, 0x39, 0x9C, 0xB5, 0x07, 0xBD, 0x25, 0x9F, 0x37, 0xF8, 0x7D, 0xD4, 0xB1, 0xCD, 0xCB,
    0x82, 0x73, 0xD2, 0xEB, 0x70, 0xF7, 0x1E, 0xFE, 0xB4, 0xF4, 0x78, 0x43, 0xE0, 0x68, 0x94, 0x6D,
    0xC1, 0x85, 0xA8, 0x93, 0xE1, 0xC3, 0xE3, 0xE9, 0x11, 0xD1, 0x32, 0x7E, 0x6F, 0xC8, 0x72, 0x34,
    0xB9, 0x2D, 0xEB, 0x42, 0xFA, 0x64, 0x3E, 0xC3, 0x33, 0x7A, 0xE4, 0xAF, 0x65, 0xE6, 0xF7, 0x0F,
    0x7B, 0x99, 0x8C, 0xC1, 0x76, 0xF8, 0x27, 0x0A, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4E, 0x44,
    0xAE, 0x42, 0x60, 0x82,
];
