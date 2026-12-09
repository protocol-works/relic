//! # relic-image
//!
//! GPU-free image decoding for [Relic](https://github.com/protocol-works/relic): turns encoded
//! **PNG** and **JPEG** files into [`relic_core::Texture2D`] values.
//!
//! `relic-core` depends only on `glam` and leaves compressed image formats to a caller-supplied
//! [`relic_core::ImageDecoder`]. This crate is that decoder:
//!
//! ```
//! use relic_core::{GltfLoadOptions, Texture2D};
//! use relic_image::Texture2DImageExt;
//!
//! // Plug into the glTF / GLB loaders so embedded and external PNG/JPEG textures decode.
//! let options = GltfLoadOptions::new().with_image_decoder(relic_image::image_decoder);
//! # let _ = options;
//!
//! // Or decode a standalone file's bytes.
//! # fn load(bytes: &[u8]) -> Result<Texture2D, relic_image::ImageError> {
//! let albedo = Texture2D::from_png_bytes(bytes)?;
//! let normal = Texture2D::from_image_bytes(bytes)?.with_srgb(false);
//! # let _ = normal;
//! # Ok(albedo)
//! # }
//! ```
//!
//! Every decoder returns tightly packed 8-bit RGBA flagged as sRGB color; call
//! [`relic_core::Texture2D::with_srgb`]`(false)` for data maps such as normals or roughness.
//!
//! ## Safety and untrusted input
//!
//! * `#![forbid(unsafe_code)]`, like every Relic crate. PNG uses the `png` crate and JPEG uses
//!   `zune-jpeg` with its SIMD features disabled, the configuration in which both crates forbid
//!   `unsafe` in their own code.
//! * Malformed, truncated, or unsupported files return [`ImageError`]; decoding never panics.
//! * [`DecodeLimits`] caps the decoded size before any pixel buffer is allocated
//!   ([`DEFAULT_MAX_PIXELS`] by default), so a small file cannot demand an enormous allocation.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use std::fmt;

use relic_core::Texture2D;

mod jpeg;
mod png;

/// Default [`DecodeLimits::max_pixels`]: `67,108,864` pixels (an `8192 × 8192` image, `256 MiB` of
/// RGBA8).
pub const DEFAULT_MAX_PIXELS: u64 = 8192 * 8192;

/// Encoded image container formats this crate decodes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ImageFormat {
    /// Portable Network Graphics (`image/png`).
    Png,
    /// JPEG / JFIF (`image/jpeg`), baseline or progressive.
    Jpeg,
}

impl ImageFormat {
    /// Identifies the format from the file's leading magic bytes.
    pub fn sniff(bytes: &[u8]) -> Option<Self> {
        if bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a]) {
            Some(Self::Png)
        } else if bytes.starts_with(&[0xff, 0xd8, 0xff]) {
            Some(Self::Jpeg)
        } else {
            None
        }
    }

    /// Identifies the format from a MIME type such as `"image/png"` (case-insensitive).
    pub fn from_mime(mime: &str) -> Option<Self> {
        let mime = mime.trim();
        if mime.eq_ignore_ascii_case("image/png") {
            Some(Self::Png)
        } else if mime.eq_ignore_ascii_case("image/jpeg") || mime.eq_ignore_ascii_case("image/jpg")
        {
            Some(Self::Jpeg)
        } else {
            None
        }
    }

    /// Canonical MIME type of the format.
    pub const fn mime(self) -> &'static str {
        match self {
            Self::Png => "image/png",
            Self::Jpeg => "image/jpeg",
        }
    }
}

/// Resource limits applied before a decoder allocates its output.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DecodeLimits {
    /// Largest accepted `width * height`, in pixels.
    pub max_pixels: u64,
}

impl Default for DecodeLimits {
    fn default() -> Self {
        Self::new()
    }
}

impl DecodeLimits {
    /// Default limits ([`DEFAULT_MAX_PIXELS`]).
    #[inline]
    pub const fn new() -> Self {
        Self {
            max_pixels: DEFAULT_MAX_PIXELS,
        }
    }

    /// Sets the largest accepted `width * height`, in pixels.
    #[inline]
    #[must_use]
    pub const fn with_max_pixels(mut self, max_pixels: u64) -> Self {
        self.max_pixels = max_pixels;
        self
    }

    /// Checks `width × height` against the limit before a decoder allocates its output.
    pub(crate) fn check(self, width: u32, height: u32) -> Result<(), ImageError> {
        if width == 0 || height == 0 {
            return Err(ImageError::EmptyImage);
        }
        if u64::from(width) * u64::from(height) > self.max_pixels {
            return Err(ImageError::TooLarge {
                width,
                height,
                max_pixels: self.max_pixels,
            });
        }
        Ok(())
    }
}

/// Why an image could not be decoded.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ImageError {
    /// The bytes are not a PNG or JPEG file (unrecognized magic bytes).
    UnknownFormat,
    /// The PNG stream is malformed, truncated, or uses an unsupported feature.
    Png(String),
    /// The JPEG stream is malformed, truncated, or uses an unsupported feature.
    Jpeg(String),
    /// The image declares a zero width or height.
    EmptyImage,
    /// The image has more pixels than [`DecodeLimits::max_pixels`] allows.
    TooLarge {
        /// Declared width in pixels.
        width: u32,
        /// Declared height in pixels.
        height: u32,
        /// The limit that was exceeded.
        max_pixels: u64,
    },
}

impl fmt::Display for ImageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownFormat => write!(f, "unrecognized image format (expected PNG or JPEG)"),
            Self::Png(e) => write!(f, "invalid PNG: {e}"),
            Self::Jpeg(e) => write!(f, "invalid JPEG: {e}"),
            Self::EmptyImage => write!(f, "image has zero width or height"),
            Self::TooLarge {
                width,
                height,
                max_pixels,
            } => write!(
                f,
                "{width}x{height} image exceeds the {max_pixels}-pixel decode limit"
            ),
        }
    }
}

impl std::error::Error for ImageError {}

/// Decodes a PNG file into an sRGB RGBA8 [`Texture2D`] with [`DecodeLimits::default`].
///
/// Supports every color type and bit depth (palette, grayscale, 16-bit, `tRNS` transparency) and
/// Adam7 interlacing; 16-bit samples keep their most significant byte. Animated PNGs decode their
/// first frame.
pub fn decode_png(bytes: &[u8]) -> Result<Texture2D, ImageError> {
    decode_png_with_limits(bytes, DecodeLimits::default())
}

/// Decodes a PNG file like [`decode_png`] under explicit [`DecodeLimits`].
pub fn decode_png_with_limits(bytes: &[u8], limits: DecodeLimits) -> Result<Texture2D, ImageError> {
    png::decode(bytes, limits)
}

/// Decodes a baseline or progressive JPEG file into an opaque sRGB RGBA8 [`Texture2D`] with
/// [`DecodeLimits::default`].
///
/// Grayscale, YCbCr, and CMYK / YCCK sources are converted to RGB; alpha is always `255`.
pub fn decode_jpeg(bytes: &[u8]) -> Result<Texture2D, ImageError> {
    decode_jpeg_with_limits(bytes, DecodeLimits::default())
}

/// Decodes a JPEG file like [`decode_jpeg`] under explicit [`DecodeLimits`].
pub fn decode_jpeg_with_limits(
    bytes: &[u8],
    limits: DecodeLimits,
) -> Result<Texture2D, ImageError> {
    jpeg::decode(bytes, limits)
}

/// Decodes a PNG or JPEG file, identified by its magic bytes, with [`DecodeLimits::default`].
pub fn decode_image(bytes: &[u8]) -> Result<Texture2D, ImageError> {
    decode_image_with_limits(bytes, DecodeLimits::default())
}

/// Decodes a PNG or JPEG file like [`decode_image`] under explicit [`DecodeLimits`].
pub fn decode_image_with_limits(
    bytes: &[u8],
    limits: DecodeLimits,
) -> Result<Texture2D, ImageError> {
    match ImageFormat::sniff(bytes) {
        Some(ImageFormat::Png) => png::decode(bytes, limits),
        Some(ImageFormat::Jpeg) => jpeg::decode(bytes, limits),
        None => Err(ImageError::UnknownFormat),
    }
}

/// [`relic_core::ImageDecoder`] callback for the glTF / GLB loaders
/// ([`relic_core::GltfLoadOptions::with_image_decoder`]).
///
/// The format is taken from the file's magic bytes; `mime_type` is only a fallback hint, since
/// exporters frequently mislabel images. Returns `None` for anything that is not a decodable PNG
/// or JPEG so the loader can fall back to its built-in formats.
pub fn image_decoder(bytes: &[u8], mime_type: Option<&str>) -> Option<Texture2D> {
    let format =
        ImageFormat::sniff(bytes).or_else(|| mime_type.and_then(ImageFormat::from_mime))?;
    let limits = DecodeLimits::default();
    match format {
        ImageFormat::Png => png::decode(bytes, limits),
        ImageFormat::Jpeg => jpeg::decode(bytes, limits),
    }
    .ok()
}

/// Adds encoded-image constructors to [`Texture2D`].
pub trait Texture2DImageExt: Sized {
    /// Decodes a PNG file (see [`decode_png`]).
    fn from_png_bytes(bytes: &[u8]) -> Result<Self, ImageError>;

    /// Decodes a JPEG file (see [`decode_jpeg`]).
    fn from_jpeg_bytes(bytes: &[u8]) -> Result<Self, ImageError>;

    /// Decodes a PNG or JPEG file identified by its magic bytes (see [`decode_image`]).
    fn from_image_bytes(bytes: &[u8]) -> Result<Self, ImageError>;
}

impl Texture2DImageExt for Texture2D {
    fn from_png_bytes(bytes: &[u8]) -> Result<Self, ImageError> {
        decode_png(bytes)
    }

    fn from_jpeg_bytes(bytes: &[u8]) -> Result<Self, ImageError> {
        decode_jpeg(bytes)
    }

    fn from_image_bytes(bytes: &[u8]) -> Result<Self, ImageError> {
        decode_image(bytes)
    }
}

/// Wraps decoded pixels, mapping a size mismatch (a decoder bug, not bad input) to `error`.
pub(crate) fn texture_from_rgba8(
    width: u32,
    height: u32,
    rgba: Vec<u8>,
    error: impl FnOnce(String) -> ImageError,
) -> Result<Texture2D, ImageError> {
    Texture2D::try_from_rgba8(width, height, rgba)
        .ok_or_else(|| error(String::from("decoder produced an unexpected pixel count")))
}
