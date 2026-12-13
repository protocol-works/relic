//! WebP decoding tests (`webp` feature): fixtures written by libwebp through Pillow, checked
//! against their source pixels and against the pixels libwebp decodes them to.
//!
//! The fixtures were written by `fixtures/generate.py` with Pillow 11 (libwebp):
//!
//! * `gradient-lossy.webp`: the `16 × 16` gradient of [`gradient_pixel`], `quality=95, method=6`.
//! * `gradient-lossless.webp`: the same image, `lossless=True`.
//! * `gradient-alpha-lossy.webp`: the `22 × 14` gradient of [`alpha_gradient_pixel`],
//!   `quality=95, method=6` (an extended file: a `VP8X` header, an `ALPH` chunk, and a lossy
//!   bitstream).
//! * `gradient-alpha-lossless.webp`: the same image, `lossless=True, exact=True`.
//! * `gradient-animated.webp`: the opaque gradient followed by a red frame, `save_all=True`.
//!
//! Each lossy file's `.rgba` holds the RGBA8 pixels Pillow decodes it to.

#![cfg(feature = "webp")]

use relic_core::Texture2D;
use relic_image::{
    DecodeLimits, ImageError, ImageFormat, Texture2DImageExt, decode_image,
    decode_image_with_limits, decode_png, decode_webp, decode_webp_with_limits, image_decoder,
};

const LOSSY: &[u8] = include_bytes!("fixtures/gradient-lossy.webp");
const LOSSLESS: &[u8] = include_bytes!("fixtures/gradient-lossless.webp");
const ALPHA_LOSSY: &[u8] = include_bytes!("fixtures/gradient-alpha-lossy.webp");
const ALPHA_LOSSLESS: &[u8] = include_bytes!("fixtures/gradient-alpha-lossless.webp");
const ANIMATED: &[u8] = include_bytes!("fixtures/gradient-animated.webp");

/// Every still fixture with its size.
const STILLS: [(&str, &[u8], (u32, u32)); 4] = [
    ("lossy", LOSSY, (16, 16)),
    ("lossless", LOSSLESS, (16, 16)),
    ("alpha-lossy", ALPHA_LOSSY, (22, 14)),
    ("alpha-lossless", ALPHA_LOSSLESS, (22, 14)),
];

/// Offset of the chunk list, behind the RIFF header.
const FIRST_CHUNK: usize = 12;
/// Offsets of the canvas width and height (24 bits each, stored minus one) in an extended file.
const VP8X_WIDTH: usize = FIRST_CHUNK + 8 + 4;
const VP8X_HEIGHT: usize = VP8X_WIDTH + 3;
/// Offset of the flags byte in an extended file, and its animation bit.
const VP8X_FLAGS: usize = FIRST_CHUNK + 8;
const FLAG_ANIMATION: u8 = 0x02;
/// Offset of the frame width (16 bits, then the height) in a file that starts with a lossy
/// bitstream.
const VP8_WIDTH: usize = FIRST_CHUNK + 8 + 6;

/// The `16 × 16` gradient the opaque fixtures were encoded from.
fn gradient_pixel(x: u32, y: u32) -> [u8; 4] {
    [(x * 16 + 8) as u8, (y * 16 + 8) as u8, 128, 255]
}

/// The `22 × 14` gradient the alpha fixtures were encoded from.
fn alpha_gradient_pixel(x: u32, y: u32) -> [u8; 4] {
    [
        (x * 255 / 21) as u8,
        (y * 255 / 13) as u8,
        96,
        (255 - x * 200 / 21) as u8,
    ]
}

fn pixel(tex: &Texture2D, x: u32, y: u32) -> [u8; 4] {
    let i = ((y * tex.width() + x) * 4) as usize;
    let p = &tex.rgba()[i..i + 4];
    [p[0], p[1], p[2], p[3]]
}

/// Asserts every pixel of `tex` is within `tolerance` per channel of `want`.
fn assert_pixels(name: &str, tex: &Texture2D, tolerance: i32, want: impl Fn(u32, u32) -> [u8; 4]) {
    for y in 0..tex.height() {
        for x in 0..tex.width() {
            let (got, want) = (pixel(tex, x, y), want(x, y));
            for c in 0..4 {
                assert!(
                    (i32::from(got[c]) - i32::from(want[c])).abs() <= tolerance,
                    "{name} pixel ({x}, {y}) channel {c}: got {got:?}, want {want:?}"
                );
            }
        }
    }
}

/// Position of the first chunk named `kind`.
fn chunk(file: &[u8], kind: &[u8; 4]) -> usize {
    file.windows(4)
        .position(|window| window == kind)
        .unwrap_or_else(|| panic!("no {} chunk", String::from_utf8_lossy(kind)))
}

#[test]
fn lossless_files_decode_to_their_exact_source_pixels() {
    let opaque = decode_webp(LOSSLESS).expect("lossless");
    assert_eq!((opaque.width(), opaque.height()), (16, 16));
    assert!(opaque.srgb());
    assert_pixels("lossless", &opaque, 0, gradient_pixel);

    let alpha = Texture2D::from_webp_bytes(ALPHA_LOSSLESS).expect("alpha lossless");
    assert_eq!((alpha.width(), alpha.height()), (22, 14));
    assert_pixels("alpha-lossless", &alpha, 0, alpha_gradient_pixel);
}

#[test]
fn lossy_files_decode_like_the_reference_decoder() {
    let reference = |rgba: &'static [u8], width: u32| {
        move |x: u32, y: u32| {
            let i = ((y * width + x) * 4) as usize;
            [rgba[i], rgba[i + 1], rgba[i + 2], rgba[i + 3]]
        }
    };

    let opaque = decode_webp(LOSSY).expect("lossy");
    assert_eq!((opaque.width(), opaque.height()), (16, 16));
    assert!(opaque.srgb());
    assert_pixels(
        "lossy vs libwebp",
        &opaque,
        REFERENCE_TOLERANCE,
        reference(include_bytes!("fixtures/gradient-lossy.rgba"), 16),
    );
    assert_pixels("lossy vs source", &opaque, SOURCE_TOLERANCE, gradient_pixel);
    assert!(
        opaque.rgba().as_chunks::<4>().0.iter().all(|p| p[3] == 255),
        "a file without alpha is opaque"
    );

    // An extended file: color from the lossy bitstream, alpha from its own lossless chunk.
    let alpha = decode_webp(ALPHA_LOSSY).expect("alpha lossy");
    assert_eq!((alpha.width(), alpha.height()), (22, 14));
    assert_pixels(
        "alpha-lossy vs libwebp",
        &alpha,
        REFERENCE_TOLERANCE,
        reference(include_bytes!("fixtures/gradient-alpha-lossy.rgba"), 22),
    );
    for y in 0..14 {
        for x in 0..22 {
            assert_eq!(
                pixel(&alpha, x, y)[3],
                alpha_gradient_pixel(x, y)[3],
                "alpha is stored losslessly ({x}, {y})"
            );
        }
    }
}

/// Largest per-channel difference allowed between this decoder and libwebp on a lossy file.
const REFERENCE_TOLERANCE: i32 = 0;
/// Largest per-channel difference allowed between a lossy file and the image it was encoded from.
const SOURCE_TOLERANCE: i32 = 14;

#[test]
fn webp_is_sniffed_and_reached_through_every_entry_point() {
    for (name, file, size) in STILLS {
        assert_eq!(ImageFormat::sniff(file), Some(ImageFormat::WebP), "{name}");
        let direct = decode_webp(file).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!((direct.width(), direct.height()), size, "{name}");
        assert_eq!(decode_image(file).as_ref(), Ok(&direct), "{name}");
        assert_eq!(
            Texture2D::from_image_bytes(file).as_ref(),
            Ok(&direct),
            "{name}"
        );
        // The glTF loader hook goes by the bytes, whatever MIME type the file claims.
        assert_eq!(
            image_decoder(file, Some("image/png")),
            Some(direct),
            "{name}"
        );
    }
    assert_eq!(
        ImageFormat::from_mime(" Image/WebP "),
        Some(ImageFormat::WebP)
    );
    assert_eq!(ImageFormat::WebP.mime(), "image/webp");

    // A RIFF file of another kind is not WebP, and the wrong decoder reports an error.
    assert_eq!(ImageFormat::sniff(b"RIFF\x24\0\0\0WAVEfmt "), None);
    assert!(matches!(
        decode_webp(b"RIFF\x24\0\0\0WAVEfmt "),
        Err(ImageError::WebP(_))
    ));
    assert!(matches!(decode_webp(&[]), Err(ImageError::WebP(_))));
    assert!(matches!(decode_png(LOSSY), Err(ImageError::Png(_))));
}

#[test]
fn truncated_files_are_rejected() {
    for (name, file, _) in STILLS.into_iter().chain([("animated", ANIMATED, (16, 16))]) {
        for len in 0..file.len() {
            assert!(
                matches!(
                    decode_image(&file[..len]),
                    Err(ImageError::WebP(_) | ImageError::UnknownFormat)
                ),
                "{name} prefix {len} of {}",
                file.len()
            );
        }
    }

    // The largest size a RIFF header can declare is refused the same way (and must not overflow
    // where `usize` is 32 bits wide).
    for declared in [u32::MAX, u32::MAX - 7, u32::MAX - 8] {
        let mut file = LOSSY.to_vec();
        file[4..8].copy_from_slice(&declared.to_le_bytes());
        assert!(
            matches!(decode_webp(&file), Err(ImageError::WebP(_))),
            "RIFF size {declared}"
        );
        assert!(matches!(
            decode_webp(&file[..FIRST_CHUNK]),
            Err(ImageError::WebP(_))
        ));
    }

    // Rewriting the RIFF size to match a cut file does not make it whole: its last chunk still
    // runs past the end. The lossy decoder alone would accept a bitstream a few bytes short.
    for (name, file, _) in STILLS {
        for len in FIRST_CHUNK..file.len() {
            let mut cut = file[..len].to_vec();
            cut[4..8].copy_from_slice(&(len as u32 - 8).to_le_bytes());
            assert!(
                matches!(decode_webp(&cut), Err(ImageError::WebP(_))),
                "{name} prefix {len} of {}",
                file.len()
            );
        }
    }
}

#[test]
fn bytes_after_the_file_are_ignored() {
    // What follows the extent the RIFF header declares is not part of the file, however much of
    // it there is and whatever it looks like: junk, text, or a chunk that would be refused.
    let mut oversized_frame = b"VP8 \x0a\0\0\0\0\0\0\x9d\x01\x2a".to_vec();
    oversized_frame.extend_from_slice(&[0xff, 0x3f, 0xff, 0x3f]);
    let tails: [&[u8]; 5] = [
        &[0],
        &[0xff; 3],
        &[0xff; 16],
        b"trailing text data here.",
        &oversized_frame,
    ];
    for (name, file, _) in STILLS {
        let whole = decode_webp(file).expect(name);
        for tail in tails {
            let mut padded = file.to_vec();
            padded.extend_from_slice(tail);
            assert_eq!(
                decode_webp(&padded).as_ref(),
                Ok(&whole),
                "{name} followed by {} bytes",
                tail.len()
            );
        }
    }
}

#[test]
fn corrupt_files_never_panic_or_return_a_misshapen_texture() {
    for (_, file, _) in STILLS.into_iter().chain([("animated", ANIMATED, (16, 16))]) {
        for i in 0..file.len() {
            for flip in [0x01, 0x80, 0xa5, 0xff] {
                let mut corrupt = file.to_vec();
                corrupt[i] ^= flip;
                // A small cap keeps a damaged size field from allocating much.
                let limits = DecodeLimits::new().with_max_pixels(64 * 64);
                if let Ok(tex) = decode_image_with_limits(&corrupt, limits) {
                    assert_eq!(tex.rgba().len(), (tex.width() * tex.height() * 4) as usize);
                    assert!(u64::from(tex.width()) * u64::from(tex.height()) <= 64 * 64);
                }
            }
        }
    }
}

#[test]
fn animations_are_unsupported() {
    assert_eq!(ImageFormat::sniff(ANIMATED), Some(ImageFormat::WebP));
    assert_eq!(
        decode_webp(ANIMATED),
        Err(ImageError::Unsupported(String::from("animated WebP")))
    );
    assert!(image_decoder(ANIMATED, Some("image/webp")).is_none());

    // Frames without the header's animation flag are refused as well.
    let mut unflagged = ANIMATED.to_vec();
    unflagged[VP8X_FLAGS] &= !FLAG_ANIMATION;
    assert!(matches!(
        decode_webp(&unflagged),
        Err(ImageError::Unsupported(_))
    ));
}

#[test]
fn decode_limits_reject_oversized_images_before_decoding() {
    for (name, file, (width, height)) in STILLS {
        let pixels = u64::from(width * height);
        assert_eq!(
            decode_webp_with_limits(file, DecodeLimits::new().with_max_pixels(pixels - 1)),
            Err(ImageError::TooLarge {
                width,
                height,
                max_pixels: pixels - 1
            }),
            "{name}"
        );
        assert!(
            decode_webp_with_limits(file, DecodeLimits::new().with_max_pixels(pixels)).is_ok(),
            "{name}"
        );
    }

    // Headers that claim the largest size each layout can express are refused by the limit, not
    // by running out of memory: a lossy frame, a lossless image, and an extended canvas.
    let mut lossy = LOSSY.to_vec();
    lossy[VP8_WIDTH..VP8_WIDTH + 4].copy_from_slice(&[0xff, 0x3f, 0xff, 0x3f]);
    assert_eq!(
        decode_webp(&lossy),
        Err(ImageError::TooLarge {
            width: 16_383,
            height: 16_383,
            max_pixels: relic_image::DEFAULT_MAX_PIXELS
        })
    );
    let mut lossless = LOSSLESS.to_vec();
    let size = FIRST_CHUNK + 8 + 1;
    lossless[size..size + 4].copy_from_slice(&[0xff, 0xff, 0xff, 0x0f]);
    assert!(matches!(
        decode_webp(&lossless),
        Err(ImageError::TooLarge {
            width: 16_384,
            height: 16_384,
            ..
        })
    ));
    let mut canvas = ALPHA_LOSSY.to_vec();
    canvas[VP8X_WIDTH..VP8X_HEIGHT + 3].copy_from_slice(&[0xff; 6]);
    assert!(matches!(
        decode_webp(&canvas),
        Err(ImageError::TooLarge {
            width: 0x100_0000,
            height: 0x100_0000,
            ..
        })
    ));
}

#[test]
fn a_bitstream_larger_than_its_canvas_is_rejected_before_it_is_decoded() {
    // The lossy decoder sizes its planes from the bitstream's own header. A small canvas in
    // front of a huge frame must not get that far, whether or not the frame fits the limit.
    let frame = chunk(ALPHA_LOSSY, b"VP8 ") + 8 + 6;
    let mut huge = ALPHA_LOSSY.to_vec();
    huge[frame..frame + 4].copy_from_slice(&[0xff, 0x3f, 0xff, 0x3f]);
    assert!(matches!(
        decode_webp(&huge),
        Err(ImageError::TooLarge {
            width: 16_383,
            height: 16_383,
            ..
        })
    ));

    let mut mismatched = ALPHA_LOSSY.to_vec();
    mismatched[frame..frame + 4].copy_from_slice(&[64, 0, 64, 0]);
    assert_eq!(
        decode_webp(&mismatched),
        Err(ImageError::WebP(String::from(
            "bitstream size differs from the canvas size"
        )))
    );

    // The same holds for a canvas that is smaller than an otherwise valid bitstream.
    let mut small_canvas = ALPHA_LOSSY.to_vec();
    small_canvas[VP8X_WIDTH..VP8X_HEIGHT + 3].copy_from_slice(&[0; 6]);
    assert!(matches!(
        decode_webp(&small_canvas),
        Err(ImageError::WebP(_))
    ));

    // A zero-sized lossy frame is an empty image.
    let mut empty = LOSSY.to_vec();
    empty[VP8_WIDTH..VP8_WIDTH + 2].copy_from_slice(&[0, 0]);
    assert_eq!(decode_webp(&empty), Err(ImageError::EmptyImage));
}
