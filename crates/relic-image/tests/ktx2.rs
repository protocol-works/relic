//! KTX2 decoding tests (`ktx2` feature): containers are assembled here and cross-checked with the
//! independent `ktx2` reader crate; block payloads and their expected pixels come from
//! `fixtures/generate.py` (encoded and decoded by tools other than the decoders under test).

#![cfg(feature = "ktx2")]

use relic_core::{Texture2D, full_mip_level_count, mip_extent};
use relic_image::{
    DecodeLimits, ImageError, ImageFormat, Texture2DImageExt, decode_image, decode_ktx2,
    decode_ktx2_with_limits, image_decoder,
};

const VK_RGB8_UNORM: u32 = 23;
const VK_RGBA8_UNORM: u32 = 37;
const VK_RGBA8_SRGB: u32 = 43;
const VK_BC1_RGB_SRGB: u32 = 132;
const VK_BC1_RGBA_SRGB: u32 = 134;
const VK_BC3_SRGB: u32 = 138;
const VK_BC4_UNORM: u32 = 139;
const VK_BC5_UNORM: u32 = 141;
const VK_BC6H_UFLOAT: u32 = 143;
const VK_BC7_SRGB: u32 = 146;
const VK_ASTC_4X4_UNORM: u32 = 157;

const SCHEME_NONE: u32 = 0;
const SCHEME_BASIS_LZ: u32 = 1;
const SCHEME_ZSTD: u32 = 2;
const SCHEME_ZLIB: u32 = 3;

/// Header byte offsets patched by the malformed-input tests.
const OFFSET_VK_FORMAT: usize = 12;
const OFFSET_WIDTH: usize = 20;
const OFFSET_HEIGHT: usize = 24;
const OFFSET_DEPTH: usize = 28;
const OFFSET_LAYERS: usize = 32;
const OFFSET_FACES: usize = 36;
const OFFSET_LEVELS: usize = 40;
const OFFSET_SCHEME: usize = 44;
const OFFSET_LEVEL_INDEX: usize = 80;

const BC3_SIZE: (u32, u32) = (22, 14);
const BC3_BLOCKS: &[u8] = include_bytes!("fixtures/bc3-22x14-mips.blocks");
const BC3_RGBA: &[u8] = include_bytes!("fixtures/bc3-22x14-mips.rgba");

/// One stored mip level: its bytes as written to the file and its uncompressed length.
struct Level {
    stored: Vec<u8>,
    uncompressed_len: usize,
}

impl Level {
    fn raw(data: &[u8]) -> Self {
        Self {
            stored: data.to_vec(),
            uncompressed_len: data.len(),
        }
    }
}

/// Writes a single-image KTX2 file. Levels are listed largest first and, as the specification
/// requires, stored smallest first.
fn ktx2_file(
    vk_format: u32,
    (width, height): (u32, u32),
    declared_levels: u32,
    scheme: u32,
    levels: &[Level],
) -> Vec<u8> {
    // A basic data format descriptor with one sample; enough for readers to accept the file.
    let mut dfd = Vec::new();
    dfd.extend_from_slice(&44_u32.to_le_bytes()); // dfdTotalSize
    dfd.extend_from_slice(&0_u32.to_le_bytes()); // vendorId | descriptorType
    dfd.extend_from_slice(&2_u16.to_le_bytes()); // versionNumber
    dfd.extend_from_slice(&40_u16.to_le_bytes()); // descriptorBlockSize
    dfd.extend_from_slice(&[1, 1, 2, 0]); // colorModel, primaries, transfer, flags
    dfd.extend_from_slice(&[0; 4]); // texelBlockDimension
    dfd.extend_from_slice(&[4, 0, 0, 0, 0, 0, 0, 0]); // bytesPlane
    dfd.extend_from_slice(&0_u16.to_le_bytes()); // bitOffset
    dfd.extend_from_slice(&[31, 0]); // bitLength - 1, channelType
    dfd.extend_from_slice(&[0; 4]); // samplePosition
    dfd.extend_from_slice(&0_u32.to_le_bytes()); // sampleLower
    dfd.extend_from_slice(&u32::MAX.to_le_bytes()); // sampleUpper
    assert_eq!(dfd.len(), 44);

    let dfd_offset = OFFSET_LEVEL_INDEX + levels.len() * 24;
    let mut offsets = vec![0_usize; levels.len()];
    let mut cursor = dfd_offset + dfd.len();
    for (i, level) in levels.iter().enumerate().rev() {
        offsets[i] = cursor;
        cursor += level.stored.len();
    }

    let mut out = vec![
        0xab, b'K', b'T', b'X', b' ', b'2', b'0', 0xbb, 0x0d, 0x0a, 0x1a, 0x0a,
    ];
    for field in [
        vk_format,
        1,
        width,
        height,
        0,
        0,
        1,
        declared_levels,
        scheme,
    ] {
        out.extend_from_slice(&field.to_le_bytes());
    }
    out.extend_from_slice(&(dfd_offset as u32).to_le_bytes());
    out.extend_from_slice(&(dfd.len() as u32).to_le_bytes());
    out.extend_from_slice(&[0; 8]); // key/value data offset and length
    out.extend_from_slice(&[0; 16]); // supercompression global data offset and length
    assert_eq!(out.len(), OFFSET_LEVEL_INDEX);
    for (level, offset) in levels.iter().zip(&offsets) {
        out.extend_from_slice(&(*offset as u64).to_le_bytes());
        out.extend_from_slice(&(level.stored.len() as u64).to_le_bytes());
        out.extend_from_slice(&(level.uncompressed_len as u64).to_le_bytes());
    }
    out.extend_from_slice(&dfd);
    for level in levels.iter().rev() {
        out.extend_from_slice(&level.stored);
    }
    out
}

/// Splits concatenated level data (largest first) into one slice per level of `size`'s mip chain.
fn split_levels(
    data: &[u8],
    size: (u32, u32),
    level_len: impl Fn(u32, u32) -> usize,
) -> Vec<&[u8]> {
    let mut out = Vec::new();
    let mut rest = data;
    for level in 0..full_mip_level_count(size.0, size.1) {
        if rest.is_empty() {
            break;
        }
        let (w, h) = mip_extent(size.0, size.1, level);
        let (head, tail) = rest.split_at(level_len(w, h));
        out.push(head);
        rest = tail;
    }
    assert!(rest.is_empty(), "fixture has trailing bytes");
    out
}

fn bc_len(block_bytes: usize) -> impl Fn(u32, u32) -> usize {
    move |w, h| w.div_ceil(4) as usize * h.div_ceil(4) as usize * block_bytes
}

fn rgba_len(w: u32, h: u32) -> usize {
    (w * h * 4) as usize
}

fn bc3_levels() -> Vec<Level> {
    split_levels(BC3_BLOCKS, BC3_SIZE, bc_len(16))
        .into_iter()
        .map(Level::raw)
        .collect()
}

fn bc3_file() -> Vec<u8> {
    let levels = bc3_levels();
    ktx2_file(
        VK_BC3_SRGB,
        BC3_SIZE,
        levels.len() as u32,
        SCHEME_NONE,
        &levels,
    )
}

fn patch_u32(file: &[u8], offset: usize, value: u32) -> Vec<u8> {
    let mut out = file.to_vec();
    out[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    out
}

fn max_difference(a: &[u8], b: &[u8]) -> u8 {
    assert_eq!(a.len(), b.len(), "pixel buffers differ in size");
    a.iter()
        .zip(b)
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(0)
}

fn assert_levels_match(tex: &Texture2D, expected: &[&[u8]], tolerance: u8, what: &str) {
    assert_eq!(tex.mip_level_count() as usize, expected.len(), "{what}");
    for (level, want) in expected.iter().enumerate() {
        let got = tex.mip_level(level as u32).expect("stored level");
        let worst = max_difference(got, want);
        assert!(
            worst <= tolerance,
            "{what} level {level}: off by {worst} (tolerance {tolerance})"
        );
    }
}

#[test]
fn test_files_are_accepted_by_an_independent_ktx2_reader() {
    let levels = bc3_levels();
    let file = bc3_file();
    let reader = ktx2::Reader::new(&file).expect("independent reader accepts the test file");
    let header = reader.header();
    assert_eq!(header.format.map(|f| f.value()), Some(VK_BC3_SRGB));
    assert_eq!((header.pixel_width, header.pixel_height), BC3_SIZE);
    assert_eq!(header.level_count as usize, levels.len());
    assert_eq!(header.supercompression_scheme, None);
    for (theirs, ours) in reader.levels().zip(&levels) {
        assert_eq!(theirs.data, ours.stored.as_slice());
        assert_eq!(
            theirs.uncompressed_byte_length as usize,
            ours.uncompressed_len
        );
    }
}

#[test]
fn a_complete_ktx2_file_written_by_another_tool_decodes_with_its_mip_chain() {
    // Written end to end by `fixtures/generate.py`: BC3 blocks from Pillow, every level compressed
    // by the reference zstd implementation, and a container this crate had no part in.
    let file: &[u8] = include_bytes!("fixtures/poster-bc3-mips-zstd.ktx2");
    let reader = ktx2::Reader::new(file).expect("independent reader accepts the fixture");
    assert_eq!(reader.header().level_count, 9);

    let tex = decode_ktx2(file).expect("poster");
    assert_eq!((tex.width(), tex.height()), (320, 180));
    assert!(tex.srgb());
    assert_eq!(tex.mip_level_count(), 9);
    assert_eq!(tex.mip_size(8), (1, 1));

    // It shows the same picture as the JPEG poster fixture at twice the resolution.
    let jpeg = relic_image::decode_jpeg(include_bytes!("fixtures/poster-progressive.jpg"))
        .expect("jpeg poster");
    assert_eq!((jpeg.width(), jpeg.height()), (640, 360));
    let mut total_error = 0_u64;
    for y in 0..180_usize {
        for x in 0..320_usize {
            for c in 0..3 {
                let big = |dx: usize, dy: usize| {
                    u32::from(jpeg.rgba()[((y * 2 + dy) * 640 + x * 2 + dx) * 4 + c])
                };
                let average = (big(0, 0) + big(1, 0) + big(0, 1) + big(1, 1) + 2) / 4;
                let got = u32::from(tex.rgba()[(y * 320 + x) * 4 + c]);
                total_error += u64::from(average.abs_diff(got));
            }
        }
    }
    let mean_error = total_error as f64 / (320.0 * 180.0 * 3.0);
    assert!(mean_error < 6.0, "mean channel error {mean_error:.2}");
}

#[test]
fn uncompressed_rgba8_and_rgb8_pass_through_with_the_files_color_space() {
    let rgba: Vec<u8> = (0..5 * 3 * 4).map(|i| (i * 4) as u8).collect();
    // `levelCount = 0` stores one level and asks the application to generate the rest.
    let file = ktx2_file(VK_RGBA8_SRGB, (5, 3), 0, SCHEME_NONE, &[Level::raw(&rgba)]);
    let tex = decode_ktx2(&file).expect("rgba8");
    assert_eq!((tex.width(), tex.height()), (5, 3));
    assert_eq!(tex.rgba(), rgba.as_slice());
    assert!(tex.srgb());
    assert_eq!(tex.mip_level_count(), 1);
    assert!(
        tex.generate_mipmaps(),
        "levelCount 0 requests generated mips"
    );

    let linear = decode_ktx2(&patch_u32(&file, OFFSET_VK_FORMAT, VK_RGBA8_UNORM)).expect("unorm");
    assert!(!linear.srgb(), "UNORM formats are linear data");

    // One stored level is a complete chain: nothing is generated.
    let rgb: Vec<u8> = (0..6 * 4 * 3).map(|i| (i * 3) as u8).collect();
    let file = ktx2_file(VK_RGB8_UNORM, (6, 4), 1, SCHEME_NONE, &[Level::raw(&rgb)]);
    let tex = decode_ktx2(&file).expect("rgb8");
    assert!(!tex.generate_mipmaps());
    assert_eq!(tex.rgba().len(), 6 * 4 * 4);
    for (got, want) in tex
        .rgba()
        .as_chunks::<4>()
        .0
        .iter()
        .zip(rgb.as_chunks::<3>().0)
    {
        assert_eq!(got, &[want[0], want[1], want[2], 255]);
    }
}

/// One single-level block-compressed fixture and the pixels an independent decoder produced.
struct BcCase {
    name: &'static str,
    vk_format: u32,
    size: (u32, u32),
    blocks: &'static [u8],
    rgba: &'static [u8],
    /// Largest accepted per-channel difference (decoders round interpolated colors differently).
    tolerance: u8,
}

#[test]
fn bc_blocks_decode_to_the_pixels_an_independent_decoder_produces() {
    // BC3 with a full mip chain on a size that is not a multiple of the block size.
    let tex = decode_ktx2(&bc3_file()).expect("bc3");
    assert_eq!((tex.width(), tex.height()), BC3_SIZE);
    assert!(tex.srgb());
    assert!(!tex.generate_mipmaps(), "the stored chain is used as-is");
    assert_eq!(tex.mip_level_count(), 5);
    assert_eq!(tex.mip_size(1), (11, 7));
    assert_eq!(tex.mip_size(4), (1, 1));
    let expected = split_levels(BC3_RGBA, BC3_SIZE, rgba_len);
    assert_levels_match(&tex, &expected, 1, "bc3");
    let alphas = tex.rgba().as_chunks::<4>().0.iter().map(|p| p[3]);
    assert!(alphas.clone().min() < alphas.max(), "BC3 alpha varies");

    // A file may stop its chain early; only the stored levels are kept.
    let levels = bc3_levels();
    let partial = ktx2_file(VK_BC3_SRGB, BC3_SIZE, 2, SCHEME_NONE, &levels[..2]);
    assert_eq!(
        decode_ktx2(&partial)
            .expect("partial chain")
            .mip_level_count(),
        2
    );

    let single_level = [
        BcCase {
            name: "bc1",
            vk_format: VK_BC1_RGB_SRGB,
            size: (22, 14),
            blocks: include_bytes!("fixtures/bc1-22x14.blocks"),
            rgba: include_bytes!("fixtures/bc1-22x14.rgba"),
            tolerance: 1,
        },
        BcCase {
            name: "bc5",
            vk_format: VK_BC5_UNORM,
            size: (16, 8),
            blocks: include_bytes!("fixtures/bc5-16x8.blocks"),
            rgba: include_bytes!("fixtures/bc5-16x8.rgba"),
            tolerance: 1,
        },
        BcCase {
            name: "bc7",
            vk_format: VK_BC7_SRGB,
            size: (16, 16),
            blocks: include_bytes!("fixtures/bc7-16x16.blocks"),
            rgba: include_bytes!("fixtures/bc7-16x16.rgba"),
            tolerance: 0,
        },
    ];
    for case in single_level {
        let BcCase {
            name,
            vk_format,
            size,
            blocks,
            rgba,
            tolerance,
        } = case;
        let file = ktx2_file(vk_format, size, 1, SCHEME_NONE, &[Level::raw(blocks)]);
        let tex = decode_ktx2(&file).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!((tex.width(), tex.height()), size, "{name}");
        assert_levels_match(&tex, &[rgba], tolerance, name);
    }

    // BC1 with color0 <= color1 has a fourth palette entry that is transparent black in the
    // RGBA variants and opaque black in the RGB ones. All 16 texels here select that entry.
    let punch_through = [0x00, 0x00, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff];
    for (vk_format, expected) in [
        (131, [0, 0, 0, 255]),
        (132, [0, 0, 0, 255]),
        (133, [0, 0, 0, 0]),
        (134, [0, 0, 0, 0]),
    ] {
        let file = ktx2_file(
            vk_format,
            (4, 4),
            1,
            SCHEME_NONE,
            &[Level::raw(&punch_through)],
        );
        let tex = decode_ktx2(&file).unwrap_or_else(|e| panic!("bc1 format {vk_format}: {e}"));
        assert_eq!(tex.rgba(), expected.repeat(16), "bc1 format {vk_format}");
    }

    // BC4 is the first (red) half of each BC5 block; it decodes to `(r, 0, 0, 255)`.
    let bc5_blocks: &[u8] = include_bytes!("fixtures/bc5-16x8.blocks");
    let bc5_rgba: &[u8] = include_bytes!("fixtures/bc5-16x8.rgba");
    let bc4_blocks: Vec<u8> = bc5_blocks
        .as_chunks::<16>()
        .0
        .iter()
        .flat_map(|block| block[..8].to_vec())
        .collect();
    let bc4_rgba: Vec<u8> = bc5_rgba
        .as_chunks::<4>()
        .0
        .iter()
        .flat_map(|p| [p[0], 0, 0, 255])
        .collect();
    let file = ktx2_file(
        VK_BC4_UNORM,
        (16, 8),
        1,
        SCHEME_NONE,
        &[Level::raw(&bc4_blocks)],
    );
    let tex = decode_ktx2(&file).expect("bc4");
    assert!(!tex.srgb());
    assert_levels_match(&tex, &[&bc4_rgba], 1, "bc4");
}

#[test]
fn every_supported_format_is_flagged_with_its_own_color_space() {
    // A renderer samples an sRGB-flagged texture through a decoding view, so a wrong flag shows
    // as washed-out color or as a darkened normal or roughness map. One 4 × 4 level per format;
    // the pixels are covered elsewhere.
    let formats: [(u32, usize, bool); 14] = [
        (VK_RGB8_UNORM, 48, false),
        (29, 48, true),
        (VK_RGBA8_UNORM, 64, false),
        (VK_RGBA8_SRGB, 64, true),
        (131, 8, false),
        (VK_BC1_RGB_SRGB, 8, true),
        (133, 8, false),
        (134, 8, true),
        (137, 16, false),
        (VK_BC3_SRGB, 16, true),
        (VK_BC4_UNORM, 8, false),
        (VK_BC5_UNORM, 16, false),
        (145, 16, false),
        (VK_BC7_SRGB, 16, true),
    ];
    let astc = (0..28).map(|i| (VK_ASTC_4X4_UNORM + i, 16, i % 2 == 1));
    for (vk_format, level_bytes, srgb) in formats.into_iter().chain(astc) {
        let data = vec![0x5a_u8; level_bytes];
        let file = ktx2_file(vk_format, (4, 4), 1, SCHEME_NONE, &[Level::raw(&data)]);
        let tex = decode_ktx2(&file).unwrap_or_else(|e| panic!("format {vk_format}: {e}"));
        assert_eq!(tex.srgb(), srgb, "format {vk_format}");
        assert_eq!(tex.rgba().len(), 64, "format {vk_format}");
    }
}

#[test]
fn a_level_too_large_to_allocate_is_an_error_under_a_raised_limit() {
    // With the pixel limit lifted, the header alone decides how much a zstd level reserves.
    let frame = ruzstd::encoding::compress_to_vec(
        [0_u8; 8].as_slice(),
        ruzstd::encoding::CompressionLevel::Fastest,
    );
    let file = ktx2_file(
        131,
        (4, 4),
        1,
        SCHEME_ZSTD,
        &[Level {
            stored: frame,
            uncompressed_len: 8,
        }],
    );
    let file = patch_u32(
        &patch_u32(&file, OFFSET_WIDTH, u32::MAX),
        OFFSET_HEIGHT,
        u32::MAX,
    );
    let limits = DecodeLimits::new().with_max_pixels(u64::MAX);
    assert!(matches!(
        decode_ktx2_with_limits(&file, limits),
        Err(ImageError::Ktx2(_))
    ));
}

#[test]
fn zstd_and_zlib_supercompressed_levels_decode_like_uncompressed_ones() {
    let reference = decode_ktx2(&bc3_file()).expect("uncompressed");
    let raw = bc3_levels();

    // Level 0 was compressed by the reference zstd implementation; the smaller levels are
    // compressed here. (Its content checksum is not verified: `ruzstd` is built without `hash`.)
    let mut zstd: Vec<Level> = raw
        .iter()
        .map(|level| Level {
            stored: ruzstd::encoding::compress_to_vec(
                level.stored.as_slice(),
                ruzstd::encoding::CompressionLevel::Fastest,
            ),
            uncompressed_len: level.uncompressed_len,
        })
        .collect();
    zstd[0].stored = include_bytes!("fixtures/bc3-22x14-level0.zst").to_vec();
    let file = ktx2_file(VK_BC3_SRGB, BC3_SIZE, zstd.len() as u32, SCHEME_ZSTD, &zstd);
    assert!(
        file.len() < bc3_file().len(),
        "supercompression shrinks the file"
    );
    let tex = decode_ktx2(&file).expect("zstd");
    for level in 0..reference.mip_level_count() {
        assert_eq!(
            tex.mip_level(level),
            reference.mip_level(level),
            "zstd level {level}"
        );
    }

    let zlib: Vec<Level> = raw
        .iter()
        .map(|level| Level {
            stored: miniz_oxide::deflate::compress_to_vec_zlib(&level.stored, 6),
            uncompressed_len: level.uncompressed_len,
        })
        .collect();
    let file = ktx2_file(VK_BC3_SRGB, BC3_SIZE, zlib.len() as u32, SCHEME_ZLIB, &zlib);
    let tex = decode_ktx2(&file).expect("zlib");
    for level in 0..reference.mip_level_count() {
        assert_eq!(
            tex.mip_level(level),
            reference.mip_level(level),
            "zlib level {level}"
        );
    }

    // A stream that inflates to more than its level holds is rejected.
    let mut bomb = zstd;
    bomb[0].stored = ruzstd::encoding::compress_to_vec(
        vec![0_u8; 4 << 20].as_slice(),
        ruzstd::encoding::CompressionLevel::Fastest,
    );
    let file = ktx2_file(VK_BC3_SRGB, BC3_SIZE, bomb.len() as u32, SCHEME_ZSTD, &bomb);
    assert!(matches!(decode_ktx2(&file), Err(ImageError::Ktx2(_))));
    let mut bomb = zlib;
    bomb[0].stored = miniz_oxide::deflate::compress_to_vec_zlib(&vec![0_u8; 4 << 20], 6);
    let file = ktx2_file(VK_BC3_SRGB, BC3_SIZE, bomb.len() as u32, SCHEME_ZLIB, &bomb);
    assert!(matches!(decode_ktx2(&file), Err(ImageError::Ktx2(_))));
}

/// A void-extent (solid color) ASTC block.
fn astc_solid_block(rgba: [u8; 4]) -> [u8; 16] {
    let mut block = [0xff_u8; 16];
    block[0] = 0xfc;
    block[1] = 0xfd;
    for (channel, value) in rgba.into_iter().enumerate() {
        let wide = u16::from(value) * 257;
        block[8 + channel * 2..10 + channel * 2].copy_from_slice(&wide.to_le_bytes());
    }
    block
}

#[test]
fn astc_blocks_decode_for_every_footprint_and_clip_at_the_image_edge() {
    // Real two-endpoint blocks with per-texel weights, checked against the specification's
    // interpolation formula.
    let blocks: &[u8] = include_bytes!("fixtures/astc4x4-8x8.blocks");
    let rgba: &[u8] = include_bytes!("fixtures/astc4x4-8x8.rgba");
    let file = ktx2_file(
        VK_ASTC_4X4_UNORM,
        (8, 8),
        1,
        SCHEME_NONE,
        &[Level::raw(blocks)],
    );
    let tex = decode_ktx2(&file).expect("astc 4x4");
    assert!(!tex.srgb());
    assert_levels_match(&tex, &[rgba], 1, "astc 4x4 gradient");

    // Every footprint, on an image one texel larger than a whole number of blocks.
    let footprints: [(u32, u32); 14] = [
        (4, 4),
        (5, 4),
        (5, 5),
        (6, 5),
        (6, 6),
        (8, 5),
        (8, 6),
        (8, 8),
        (10, 5),
        (10, 6),
        (10, 8),
        (10, 10),
        (12, 10),
        (12, 12),
    ];
    for (index, (bw, bh)) in footprints.into_iter().enumerate() {
        let (width, height) = (bw * 2 + 1, bh + 1);
        let color = |bx: u32, by: u32| [(bx * 90 + 40) as u8, (by * 200 + 20) as u8, bw as u8, 255];
        let mut data = Vec::new();
        for by in 0..2 {
            for bx in 0..3 {
                data.extend_from_slice(&astc_solid_block(color(bx, by)));
            }
        }
        for srgb in [false, true] {
            let vk_format = VK_ASTC_4X4_UNORM + index as u32 * 2 + u32::from(srgb);
            let file = ktx2_file(
                vk_format,
                (width, height),
                1,
                SCHEME_NONE,
                &[Level::raw(&data)],
            );
            let tex = decode_ktx2(&file).unwrap_or_else(|e| panic!("astc {bw}x{bh}: {e}"));
            assert_eq!(tex.srgb(), srgb);
            for y in 0..height {
                for x in 0..width {
                    let i = ((y * width + x) * 4) as usize;
                    assert_eq!(
                        tex.rgba()[i..i + 4],
                        color(x / bw, y / bh),
                        "astc {bw}x{bh} texel ({x}, {y})"
                    );
                }
            }
        }
    }

    // A block with an illegal encoding decodes to the specification's magenta error color.
    let file = ktx2_file(
        VK_ASTC_4X4_UNORM,
        (4, 4),
        1,
        SCHEME_NONE,
        &[Level::raw(&[0; 16])],
    );
    let tex = decode_ktx2(&file).expect("illegal block");
    assert!(
        tex.rgba()
            .as_chunks::<4>()
            .0
            .iter()
            .all(|p| *p == [255, 0, 255, 255])
    );
}

#[test]
fn block_compressed_files_keep_their_blocks_for_gpu_upload() {
    use relic_core::CompressedFormat;

    // Every level's original blocks ride along with the decoded pixels.
    let tex = decode_ktx2(&bc3_file()).expect("bc3");
    let compressed = tex.compressed().expect("BC3 blocks are kept");
    assert_eq!(compressed.format(), CompressedFormat::Bc3);
    assert_eq!(compressed.level_count(), tex.mip_level_count());
    assert_eq!(compressed.byte_len(), BC3_BLOCKS.len());
    assert_eq!(compressed.level(0), Some(&BC3_BLOCKS[..384]));
    assert!(tex.clone().without_compressed().compressed().is_none());

    // Supercompressed files keep the inflated blocks.
    let zlib: Vec<Level> = bc3_levels()
        .iter()
        .map(|level| Level {
            stored: miniz_oxide::deflate::compress_to_vec_zlib(&level.stored, 6),
            uncompressed_len: level.uncompressed_len,
        })
        .collect();
    let file = ktx2_file(VK_BC3_SRGB, BC3_SIZE, 5, SCHEME_ZLIB, &zlib);
    assert_eq!(
        decode_ktx2(&file).expect("zlib").compressed(),
        tex.compressed()
    );

    let kept = |vk_format: u32, size: (u32, u32), data: &[u8]| {
        let file = ktx2_file(vk_format, size, 1, SCHEME_NONE, &[Level::raw(data)]);
        let tex = decode_ktx2(&file).expect("decodes");
        (
            tex.compressed().map(|c| c.format()),
            tex.rgba()[..4].to_vec(),
        )
    };
    let bc7: &[u8] = include_bytes!("fixtures/bc7-16x16.blocks");
    assert_eq!(
        kept(VK_BC7_SRGB, (16, 16), bc7).0,
        Some(CompressedFormat::Bc7)
    );
    let bc5: &[u8] = include_bytes!("fixtures/bc5-16x8.blocks");
    assert_eq!(
        kept(VK_BC5_UNORM, (16, 8), bc5).0,
        Some(CompressedFormat::Bc5)
    );
    let astc = astc_solid_block([1, 2, 3, 255]);
    assert_eq!(
        kept(VK_ASTC_4X4_UNORM + 12, (8, 6), &astc).0,
        CompressedFormat::astc(8, 6)
    );
    // Uncompressed payloads have nothing to keep.
    assert_eq!(kept(VK_RGBA8_UNORM, (1, 1), &[1, 2, 3, 4]).0, None);

    // BC1's three-color mode has a fourth index that GPUs sample as transparent black. An opaque
    // `BC1_RGB` file using it is decoded to opaque black here, so its blocks are not kept.
    let three_color = [0x00, 0x00, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff];
    assert_eq!(
        kept(VK_BC1_RGB_SRGB, (4, 4), &three_color),
        (None, vec![0, 0, 0, 255])
    );
    assert_eq!(
        kept(VK_BC1_RGBA_SRGB, (4, 4), &three_color),
        (Some(CompressedFormat::Bc1), vec![0, 0, 0, 0])
    );
    // Equal endpoints are three-color mode too, and one texel using the index is enough.
    let equal_endpoints = [0x10, 0x00, 0x10, 0x00, 0xff, 0xff, 0xff, 0xff];
    assert_eq!(
        kept(VK_BC1_RGB_SRGB, (4, 4), &equal_endpoints),
        (None, vec![0, 0, 0, 255])
    );
    let last_texel_only = [0x00, 0x00, 0xff, 0xff, 0x00, 0x00, 0x00, 0xc0];
    assert_eq!(
        kept(VK_BC1_RGB_SRGB, (4, 4), &last_texel_only),
        (None, vec![0, 0, 0, 255])
    );
    // Four-color blocks decode the same everywhere and are kept.
    let four_color = [0xff, 0xff, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00];
    assert_eq!(
        kept(VK_BC1_RGB_SRGB, (4, 4), &four_color),
        (Some(CompressedFormat::Bc1), vec![255, 255, 255, 255])
    );
}

#[test]
fn an_illegal_astc_block_decodes_to_the_error_color_not_to_its_neighbour() {
    // Block mode bits of zero are reserved, so an all-zero block is illegal. The specification
    // gives such a block the error color; it must not show the block decoded before it.
    let mut blocks = astc_solid_block([255, 0, 0, 255]).to_vec();
    blocks.extend_from_slice(&[0_u8; 16]);
    let file = ktx2_file(
        VK_ASTC_4X4_UNORM,
        (8, 4),
        1,
        SCHEME_NONE,
        &[Level::raw(&blocks)],
    );
    let tex = decode_ktx2(&file).expect("astc");
    for (i, texel) in tex.rgba().as_chunks::<4>().0.iter().enumerate() {
        let expected = if i % 8 < 4 {
            [255, 0, 0, 255]
        } else {
            [255, 0, 255, 255]
        };
        assert_eq!(*texel, expected, "texel {i}");
    }
}

#[test]
fn unsupported_layouts_formats_and_schemes_are_reported_as_unsupported() {
    let file = bc3_file();
    let unsupported = |file: &[u8], what: &str| match decode_ktx2(file) {
        Err(ImageError::Unsupported(message)) => {
            assert!(
                message.contains(what),
                "{message:?} should mention {what:?}"
            );
        }
        other => panic!("expected unsupported {what}, got {other:?}"),
    };
    unsupported(&patch_u32(&file, OFFSET_HEIGHT, 0), "1D");
    unsupported(&patch_u32(&file, OFFSET_DEPTH, 4), "3D");
    unsupported(&patch_u32(&file, OFFSET_LAYERS, 2), "arrays");
    unsupported(&patch_u32(&file, OFFSET_FACES, 6), "cube");
    unsupported(&patch_u32(&file, OFFSET_VK_FORMAT, 0), "Basis");
    unsupported(
        &patch_u32(&file, OFFSET_VK_FORMAT, VK_BC6H_UFLOAT),
        "vkFormat 143",
    );
    unsupported(&patch_u32(&file, OFFSET_SCHEME, SCHEME_BASIS_LZ), "BasisLZ");
    unsupported(&patch_u32(&file, OFFSET_SCHEME, 9), "scheme 9");

    assert_eq!(
        decode_ktx2(&patch_u32(&file, OFFSET_WIDTH, 0)),
        Err(ImageError::EmptyImage)
    );
    assert!(matches!(
        decode_ktx2(&patch_u32(&file, OFFSET_FACES, 3)),
        Err(ImageError::Ktx2(_))
    ));
    let message = ImageError::Unsupported(String::from("KTX2 cube maps")).to_string();
    assert_eq!(message, "unsupported: KTX2 cube maps");
}

#[test]
fn malformed_containers_return_errors_without_panicking() {
    let file = bc3_file();

    // Size limits are enforced from the header, before any level is touched.
    let tight = DecodeLimits::new().with_max_pixels(22 * 14 - 1);
    assert_eq!(
        decode_ktx2_with_limits(&file, tight),
        Err(ImageError::TooLarge {
            width: 22,
            height: 14,
            max_pixels: 22 * 14 - 1
        })
    );
    let huge = patch_u32(
        &patch_u32(&file, OFFSET_WIDTH, 1 << 20),
        OFFSET_HEIGHT,
        1 << 20,
    );
    assert!(matches!(
        decode_ktx2(&huge),
        Err(ImageError::TooLarge { .. })
    ));

    // More levels than the image can have, level data outside the file, and a level whose byte
    // count does not match its size.
    let ktx2_error = |file: &[u8], what: &str| match decode_ktx2(file) {
        Err(ImageError::Ktx2(message)) => {
            assert!(
                message.contains(what),
                "{message:?} should mention {what:?}"
            );
        }
        other => panic!(
            "expected a KTX2 error about {what}, got {:?}",
            other.map(|_| ())
        ),
    };
    ktx2_error(&patch_u32(&file, OFFSET_LEVELS, 6), "mip levels");
    ktx2_error(&patch_u32(&file, OFFSET_LEVELS, u32::MAX), "mip levels");
    ktx2_error(
        &patch_u32(&file, OFFSET_LEVEL_INDEX, 1 << 30),
        "outside the file",
    );
    ktx2_error(
        &patch_u32(&file, OFFSET_LEVEL_INDEX + 4, 1),
        "outside the file",
    );
    ktx2_error(
        &patch_u32(&file, OFFSET_LEVEL_INDEX + 12, u32::MAX),
        "outside the file",
    );
    ktx2_error(
        &patch_u32(&file, OFFSET_LEVEL_INDEX + 8, 368),
        "does not hold",
    );
    ktx2_error(&patch_u32(&file, OFFSET_WIDTH, 25), "does not hold");
    ktx2_error(&patch_u32(&file, OFFSET_SCHEME, SCHEME_ZSTD), "level 0");
    ktx2_error(&patch_u32(&file, OFFSET_SCHEME, SCHEME_ZLIB), "level 0");

    // Every prefix is rejected, and no single corrupted byte causes a panic or a texture whose
    // buffers disagree with its size.
    for len in 0..file.len() {
        assert!(decode_ktx2(&file[..len]).is_err(), "prefix {len}");
    }
    let zstd_levels: Vec<Level> = bc3_levels()
        .iter()
        .map(|level| Level {
            stored: ruzstd::encoding::compress_to_vec(
                level.stored.as_slice(),
                ruzstd::encoding::CompressionLevel::Fastest,
            ),
            uncompressed_len: level.uncompressed_len,
        })
        .collect();
    let zstd_file = ktx2_file(VK_BC3_SRGB, BC3_SIZE, 5, SCHEME_ZSTD, &zstd_levels);
    for source in [&file, &zstd_file] {
        for i in 0..source.len() {
            for flip in [0x01, 0x80, 0xff] {
                let mut corrupt = source.clone();
                corrupt[i] ^= flip;
                if let Ok(tex) = decode_image(&corrupt) {
                    for level in 0..tex.mip_level_count() {
                        let (w, h) = tex.mip_size(level);
                        assert_eq!(
                            tex.mip_level(level).map(<[u8]>::len),
                            Some((w * h * 4) as usize)
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn ktx2_is_recognized_by_magic_bytes_mime_type_and_the_gltf_decoder_hook() {
    let file = bc3_file();
    assert_eq!(ImageFormat::sniff(&file), Some(ImageFormat::Ktx2));
    assert_eq!(
        ImageFormat::from_mime("image/ktx2"),
        Some(ImageFormat::Ktx2)
    );
    assert_eq!(ImageFormat::Ktx2.mime(), "image/ktx2");

    let direct = decode_ktx2(&file).expect("decode_ktx2");
    for tex in [
        decode_image(&file).expect("decode_image"),
        Texture2D::from_ktx2_bytes(&file).expect("from_ktx2_bytes"),
        Texture2D::from_image_bytes(&file).expect("from_image_bytes"),
        image_decoder(&file, Some("image/ktx2")).expect("image_decoder"),
        image_decoder(&file, None).expect("image_decoder without a MIME type"),
    ] {
        assert_eq!(tex.rgba(), direct.rgba());
        assert_eq!(tex.mip_level_count(), 5);
    }
    assert!(image_decoder(b"not a ktx2 file", Some("image/ktx2")).is_none());
}
