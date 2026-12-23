//! # relic-image
//!
//! GPU-free image decoding for [Relic](https://github.com/protocol-works/relic): turns encoded
//! **PNG** and **JPEG** files, and with the `ktx2` and `webp` features **KTX2** texture containers
//! and **WebP** files, into [`relic_core::Texture2D`] values.
//!
//! `relic-core` depends only on `glam`. It reads non-interlaced PNGs itself and leaves every
//! other compressed image format to a caller-supplied [`relic_core::ImageDecoder`]. This crate is
//! that decoder, for JPEG and for all of PNG (interlaced files, checksums verified):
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
//! PNG and JPEG decode to tightly packed 8-bit RGBA flagged as sRGB color; call
//! [`relic_core::Texture2D::with_srgb`]`(false)` for data maps such as normals or roughness (the
//! glTF loaders do this for the maps that need it).
//!
//! Color-management and orientation metadata is ignored: PNG `gAMA`, `sRGB`, `cHRM` and `iCCP`
//! chunks, embedded ICC profiles, and the EXIF orientation of a JPEG. Pixels come out as stored,
//! in file order.
//!
//! ## KTX2 (`ktx2` feature)
//!
//! `decode_ktx2` reads 2D KTX2 files holding `R8G8B8(A8)`, BC1, BC3, BC4, BC5, BC7, or ASTC LDR
//! (every 2D block footprint) data, with optional Zstandard or zlib level supercompression. Blocks
//! are decoded to RGBA8 in software, so the result works on every GPU, and the original blocks
//! are kept alongside so a GPU that supports the format can use them directly. The file's mip
//! levels become the texture's precomputed mip chain, and its `VkFormat` decides whether the
//! texture is sRGB.
//! Cube maps, arrays, 3D textures, HDR formats, and Basis Universal payloads return
//! [`ImageError::Unsupported`].
//!
//! ## WebP (`webp` feature)
//!
//! `decode_webp` reads lossy and lossless WebP files, with or without alpha, into RGBA8 flagged as
//! sRGB color like PNG and JPEG. Animations return [`ImageError::Unsupported`], and an embedded
//! ICC profile or EXIF orientation is ignored.
//!
//! ## Safety and untrusted input
//!
//! * `#![forbid(unsafe_code)]`, like every Relic crate. PNG uses the `png` crate and JPEG uses
//!   `zune-jpeg` with its SIMD features disabled, the configuration in which both crates forbid
//!   `unsafe` in their own code.
//!   The KTX2 container is parsed by this crate; its block and stream decoders (`bcdec_rs`,
//!   `astc-decode`, `miniz_oxide`, `ruzstd`) are safe Rust except for `ruzstd`'s output buffers.
//!   WebP uses `image-webp`, which forbids `unsafe` in its own code.
//! * Malformed, truncated, or unsupported files return [`ImageError`]. A JPEG counts as
//!   truncated when its scans are not followed by an end-of-image marker; a PNG when its data
//!   ends early; a WebP when it is shorter than its RIFF header declares.
//! * Decoding is meant never to panic, and fuzzing tens of millions of damaged files found no
//!   input that does. The two panics found inside the underlying crates are avoided: PNG
//!   palettes are expanded here, and the JPEG layouts that `zune-jpeg` mishandles are refused
//!   before it runs (see [`decode_jpeg`]). That guard reads the file's segments itself, so a
//!   future difference between its reading and the decoder's could reopen one.
//! * [`DecodeLimits`] caps the decoded size before any pixel buffer is allocated
//!   ([`DEFAULT_MAX_PIXELS`] by default). Within the cap, memory follows the size a file
//!   declares, not the size of the file: a few kilobytes of PNG or JPEG can validly describe an
//!   `8192 × 8192` image. Peak memory while decoding is about two to three times the decoded
//!   RGBA8 size (the decoder's buffer, the RGBA8 copy, and the texture's own storage), so up to
//!   about `700 MiB` at the default cap. Lower the cap for untrusted files. A WebP is refused
//!   when its bitstream's own frame size is over the cap or differs from the canvas size the file
//!   declares, because the decoder sizes its working memory from the bitstream.

#![forbid(unsafe_code)]
#![warn(missing_docs)]
#![warn(clippy::expect_used, clippy::panic)]

use std::fmt;

use relic_core::Texture2D;

mod jpeg;
#[cfg(feature = "ktx2")]
mod ktx2;
mod png;
#[cfg(feature = "webp")]
mod webp;

/// Default [`DecodeLimits::max_pixels`]: `67,108,864` pixels (an `8192 × 8192` image, `256 MiB` of
/// decoded RGBA8; see the crate docs for the peak while decoding).
pub const DEFAULT_MAX_PIXELS: u64 = 8192 * 8192;

/// The KTX2 file identifier, recognized by [`ImageFormat::sniff`] whether or not the `ktx2`
/// feature is enabled.
const KTX2_MAGIC: [u8; 12] = [
    0xab, b'K', b'T', b'X', b' ', b'2', b'0', 0xbb, 0x0d, 0x0a, 0x1a, 0x0a,
];

/// Encoded image container formats this crate recognizes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ImageFormat {
    /// Portable Network Graphics (`image/png`).
    Png,
    /// JPEG / JFIF (`image/jpeg`), baseline or progressive.
    Jpeg,
    /// Khronos KTX 2.0 texture container (`image/ktx2`). Decoding requires the `ktx2` feature.
    Ktx2,
    /// WebP (`image/webp`), lossy or lossless. Decoding requires the `webp` feature.
    WebP,
}

impl ImageFormat {
    /// Identifies the format from the file's leading magic bytes.
    pub fn sniff(bytes: &[u8]) -> Option<Self> {
        if bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a]) {
            Some(Self::Png)
        } else if bytes.starts_with(&[0xff, 0xd8, 0xff]) {
            Some(Self::Jpeg)
        } else if bytes.starts_with(&KTX2_MAGIC) {
            Some(Self::Ktx2)
        } else if bytes.starts_with(b"RIFF") && bytes.get(8..12) == Some(b"WEBP") {
            Some(Self::WebP)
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
        } else if mime.eq_ignore_ascii_case("image/ktx2") {
            Some(Self::Ktx2)
        } else if mime.eq_ignore_ascii_case("image/webp") {
            Some(Self::WebP)
        } else {
            None
        }
    }

    /// Canonical MIME type of the format.
    pub const fn mime(self) -> &'static str {
        match self {
            Self::Png => "image/png",
            Self::Jpeg => "image/jpeg",
            Self::Ktx2 => "image/ktx2",
            Self::WebP => "image/webp",
        }
    }
}

/// Resource limits applied before a decoder allocates its output.
///
/// Build one with [`Self::new`] and the `with_*` methods; more limits may be added.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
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
#[non_exhaustive]
pub enum ImageError {
    /// The bytes are not in a format this crate decodes (unrecognized magic bytes).
    UnknownFormat,
    /// The PNG stream is malformed, truncated, or uses an unsupported feature.
    Png(String),
    /// The JPEG stream is malformed, truncated, or uses an unsupported feature.
    Jpeg(String),
    /// The KTX2 container is malformed or truncated.
    Ktx2(String),
    /// The WebP file is malformed or truncated.
    WebP(String),
    /// The file is well-formed but uses something this build does not decode: a KTX2 layout or
    /// pixel format outside the supported set, an animated WebP, or a format whose cargo feature
    /// is disabled. The string names what was unsupported.
    Unsupported(String),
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
            Self::UnknownFormat => write!(f, "unrecognized image format"),
            Self::Png(e) => write!(f, "invalid PNG: {e}"),
            Self::Jpeg(e) => write!(f, "invalid JPEG: {e}"),
            Self::Ktx2(e) => write!(f, "invalid KTX2: {e}"),
            Self::WebP(e) => write!(f, "invalid WebP: {e}"),
            Self::Unsupported(what) => write!(f, "unsupported: {what}"),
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
/// default image. A palette index past the end of the palette is opaque black. Gamma and color
/// profile chunks are ignored.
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
/// Grayscale, YCbCr, and CMYK / YCCK sources are converted to RGB; alpha is always `255`. The
/// EXIF orientation and any ICC profile are ignored.
///
/// Rejected with [`ImageError::Jpeg`]:
///
/// * 12-bit, lossless and arithmetic-coded files.
/// * Files whose scans are not followed by an end-of-image marker (truncated files).
/// * Frames whose first component is sampled more coarsely, across or down, than a later one.
/// * Baseline frames stored one component per scan with vertically subsampled components.
///
/// Encoders do not write the last two layouts by default; the underlying decoder returns wrong
/// pixels for them, or for enough of them that the whole class is refused.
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

/// Decodes a KTX2 texture container into a [`Texture2D`] with [`DecodeLimits::default`].
///
/// Accepts 2D textures holding `R8G8B8(A8)`, BC1, BC3, BC4, BC5, BC7, or ASTC LDR data, optionally
/// supercompressed per level with Zstandard or zlib. Block-compressed data is decoded to RGBA8 in
/// software. The result differs from the PNG / JPEG decoders in two ways:
///
/// * **Mip levels** stored in the file become the texture's precomputed chain
///   ([`Texture2D::mip_level_count`]) and nothing further is generated. A file with
///   `levelCount = 0` asks for generated mipmaps and keeps [`Texture2D::generate_mipmaps`] on.
/// * **Color space** follows the file's `VkFormat`: `*_SRGB` formats are flagged sRGB, `*_UNORM`
///   formats linear.
///
/// BC4 decodes to `(r, 0, 0, 255)` and BC5 to `(r, g, 0, 255)`, matching what a GPU returns when
/// sampling those formats.
///
/// Block-compressed files also keep their original blocks ([`Texture2D::compressed`]), so a
/// renderer whose device supports the format uploads them without decoding and every other
/// renderer uses the RGBA8 pixels. Call [`Texture2D::without_compressed`] to drop the blocks when
/// only the pixels are needed. Opaque `BC1_RGB` files that use BC1's three-color mode keep no
/// blocks, because GPUs would sample those texels as transparent.
#[cfg(feature = "ktx2")]
pub fn decode_ktx2(bytes: &[u8]) -> Result<Texture2D, ImageError> {
    decode_ktx2_with_limits(bytes, DecodeLimits::default())
}

/// Decodes a KTX2 file like [`decode_ktx2`] under explicit [`DecodeLimits`], which apply to the
/// base level.
#[cfg(feature = "ktx2")]
pub fn decode_ktx2_with_limits(
    bytes: &[u8],
    limits: DecodeLimits,
) -> Result<Texture2D, ImageError> {
    ktx2::decode(bytes, limits)
}

/// Decodes a lossy or lossless WebP file into an sRGB RGBA8 [`Texture2D`] with
/// [`DecodeLimits::default`].
///
/// Files without an alpha channel decode with alpha `255`. An embedded ICC profile and the EXIF
/// orientation are ignored, and so are bytes after the end its RIFF header declares.
///
/// Rejected:
///
/// * Animations, with [`ImageError::Unsupported`].
/// * Files shorter than their RIFF header declares (truncated files), with [`ImageError::WebP`].
/// * Files whose bitstream declares a different size than their canvas, with
///   [`ImageError::WebP`].
#[cfg(feature = "webp")]
pub fn decode_webp(bytes: &[u8]) -> Result<Texture2D, ImageError> {
    decode_webp_with_limits(bytes, DecodeLimits::default())
}

/// Decodes a WebP file like [`decode_webp`] under explicit [`DecodeLimits`].
#[cfg(feature = "webp")]
pub fn decode_webp_with_limits(
    bytes: &[u8],
    limits: DecodeLimits,
) -> Result<Texture2D, ImageError> {
    webp::decode(bytes, limits)
}

/// Decodes `bytes` as `format`.
fn decode_as(
    format: ImageFormat,
    bytes: &[u8],
    limits: DecodeLimits,
) -> Result<Texture2D, ImageError> {
    match format {
        ImageFormat::Png => png::decode(bytes, limits),
        ImageFormat::Jpeg => jpeg::decode(bytes, limits),
        #[cfg(feature = "ktx2")]
        ImageFormat::Ktx2 => ktx2::decode(bytes, limits),
        #[cfg(not(feature = "ktx2"))]
        ImageFormat::Ktx2 => Err(ImageError::Unsupported(String::from(
            "KTX2 decoding (enable the `ktx2` cargo feature of relic-image)",
        ))),
        #[cfg(feature = "webp")]
        ImageFormat::WebP => webp::decode(bytes, limits),
        #[cfg(not(feature = "webp"))]
        ImageFormat::WebP => Err(ImageError::Unsupported(String::from(
            "WebP decoding (enable the `webp` cargo feature of relic-image)",
        ))),
    }
}

/// Decodes a PNG, JPEG, (with the `ktx2` feature) KTX2, or (with the `webp` feature) WebP file,
/// identified by its magic bytes, with [`DecodeLimits::default`].
pub fn decode_image(bytes: &[u8]) -> Result<Texture2D, ImageError> {
    decode_image_with_limits(bytes, DecodeLimits::default())
}

/// Decodes an image file like [`decode_image`] under explicit [`DecodeLimits`].
pub fn decode_image_with_limits(
    bytes: &[u8],
    limits: DecodeLimits,
) -> Result<Texture2D, ImageError> {
    let format = ImageFormat::sniff(bytes).ok_or(ImageError::UnknownFormat)?;
    decode_as(format, bytes, limits)
}

/// [`relic_core::ImageDecoder`] callback for the glTF / GLB loaders
/// ([`relic_core::GltfLoadOptions::with_image_decoder`]).
///
/// The format is taken from the file's magic bytes and `mime_type` is ignored, since exporters
/// frequently mislabel images. Returns `None` for anything this crate cannot decode so the loader
/// can fall back to its built-in formats. A corrupt or over-limit file is `None` too:
/// the loader then tries its own decoders (which include a small non-interlaced PNG decoder with
/// its own pixel budget, [`relic_core::GltfLoadOptions::with_max_image_pixels`]) and otherwise
/// substitutes its placeholder texture without reporting an error.
///
/// This callback uses [`DecodeLimits::default`] for each image and does not bound the total
/// across the images of one file. The loader takes a plain function, so to use other limits pass
/// your own:
///
/// ```
/// use relic_core::{GltfLoadOptions, Texture2D};
/// use relic_image::{DecodeLimits, decode_image_with_limits};
///
/// fn small_images_only(bytes: &[u8], _mime: Option<&str>) -> Option<Texture2D> {
///     let limits = DecodeLimits::new().with_max_pixels(2048 * 2048);
///     decode_image_with_limits(bytes, limits).ok()
/// }
/// let options = GltfLoadOptions::new().with_image_decoder(small_images_only);
/// # let _ = options;
/// ```
pub fn image_decoder(bytes: &[u8], mime_type: Option<&str>) -> Option<Texture2D> {
    let _ = mime_type;
    decode_image(bytes).ok()
}

/// Adds encoded-image constructors to [`Texture2D`].
pub trait Texture2DImageExt: Sized {
    /// Decodes a PNG file (see [`decode_png`]).
    fn from_png_bytes(bytes: &[u8]) -> Result<Self, ImageError>;

    /// Decodes a JPEG file (see [`decode_jpeg`]).
    fn from_jpeg_bytes(bytes: &[u8]) -> Result<Self, ImageError>;

    /// Decodes a KTX2 texture container (see [`decode_ktx2`]).
    #[cfg(feature = "ktx2")]
    fn from_ktx2_bytes(bytes: &[u8]) -> Result<Self, ImageError>;

    /// Decodes a WebP file (see [`decode_webp`]).
    #[cfg(feature = "webp")]
    fn from_webp_bytes(bytes: &[u8]) -> Result<Self, ImageError>;

    /// Decodes an image file identified by its magic bytes (see [`decode_image`]).
    fn from_image_bytes(bytes: &[u8]) -> Result<Self, ImageError>;
}

impl Texture2DImageExt for Texture2D {
    fn from_png_bytes(bytes: &[u8]) -> Result<Self, ImageError> {
        decode_png(bytes)
    }

    fn from_jpeg_bytes(bytes: &[u8]) -> Result<Self, ImageError> {
        decode_jpeg(bytes)
    }

    #[cfg(feature = "ktx2")]
    fn from_ktx2_bytes(bytes: &[u8]) -> Result<Self, ImageError> {
        decode_ktx2(bytes)
    }

    #[cfg(feature = "webp")]
    fn from_webp_bytes(bytes: &[u8]) -> Result<Self, ImageError> {
        decode_webp(bytes)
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

/// Expands tightly packed 8-bit RGB (`3` bytes/pixel) into opaque RGBA8 (`4` bytes/pixel) in an
/// auto-vectorizable loop without per-pixel `Vec` length/capacity checks.
pub(crate) fn expand_rgb_to_rgba(rgb: &[u8]) -> Option<Vec<u8>> {
    let pixels = rgb.len() / 3;
    let mut out = vec![0_u8; pixels.checked_mul(4)?];
    for (dst, &[r, g, b]) in out
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(rgb.as_chunks::<3>().0)
    {
        *dst = [r, g, b, 255];
    }
    Some(out)
}

/// Expands tightly packed 8-bit grayscale (`1` byte/pixel) into opaque RGBA8 (`4` bytes/pixel).
pub(crate) fn expand_gray_to_rgba(gray: &[u8]) -> Option<Vec<u8>> {
    let mut out = vec![0_u8; gray.len().checked_mul(4)?];
    for (dst, &v) in out.as_chunks_mut::<4>().0.iter_mut().zip(gray) {
        *dst = [v, v, v, 255];
    }
    Some(out)
}

/// Expands tightly packed 8-bit grayscale+alpha (`2` bytes/pixel) into RGBA8 (`4` bytes/pixel).
pub(crate) fn expand_gray_alpha_to_rgba(ga: &[u8]) -> Option<Vec<u8>> {
    let pixels = ga.len() / 2;
    let mut out = vec![0_u8; pixels.checked_mul(4)?];
    for (dst, &[v, a]) in out
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(ga.as_chunks::<2>().0)
    {
        *dst = [v, v, v, a];
    }
    Some(out)
}
