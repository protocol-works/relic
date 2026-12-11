//! KTX2 container parsing and software decoding of its payloads to RGBA8 (`ktx2` feature).
//!
//! The container is parsed here with explicit bounds checks; block payloads are decoded by
//! `bcdec_rs` (BC1/3/4/5/7) and `astc-decode` (ASTC LDR), and supercompressed levels are inflated
//! by `ruzstd` (Zstandard) or `miniz_oxide` (zlib).

use std::borrow::Cow;
use std::io::Read;

use relic_core::{CompressedFormat, Texture2D, full_mip_level_count, mip_extent};

use crate::{DecodeLimits, ImageError, KTX2_MAGIC as MAGIC};

/// Byte length of the fixed header (identifier, format fields, and section index).
const HEADER_LEN: usize = 80;
/// Byte length of one level-index entry (`byteOffset`, `byteLength`, `uncompressedByteLength`).
const LEVEL_ENTRY_LEN: usize = 24;

/// `supercompressionScheme` values.
const SCHEME_NONE: u32 = 0;
const SCHEME_BASIS_LZ: u32 = 1;
const SCHEME_ZSTD: u32 = 2;
const SCHEME_ZLIB: u32 = 3;

/// Color written for ASTC blocks with an illegal encoding (the specification's error color).
const ASTC_ERROR_COLOR: [u8; 4] = [255, 0, 255, 255];

fn err(message: impl Into<String>) -> ImageError {
    ImageError::Ktx2(message.into())
}

fn unsupported(message: impl Into<String>) -> ImageError {
    ImageError::Unsupported(message.into())
}

fn u32_at(bytes: &[u8], offset: usize) -> Result<u32, ImageError> {
    bytes
        .get(offset..offset + 4)
        .and_then(|b| <[u8; 4]>::try_from(b).ok())
        .map(u32::from_le_bytes)
        .ok_or_else(|| err("file ends inside the header"))
}

fn u64_at(bytes: &[u8], offset: usize) -> Result<u64, ImageError> {
    bytes
        .get(offset..offset + 8)
        .and_then(|b| <[u8; 8]>::try_from(b).ok())
        .map(u64::from_le_bytes)
        .ok_or_else(|| err("file ends inside the level index"))
}

/// How one mip level's bytes map to pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Codec {
    /// Tightly packed `R8G8B8A8`.
    Rgba8,
    /// Tightly packed `R8G8B8`.
    Rgb8,
    /// BC1 / DXT1; `alpha` selects the punch-through (`RGBA`) variant.
    Bc1 { alpha: bool },
    /// BC3 / DXT5.
    Bc3,
    /// BC4 (one unsigned channel, decoded to red).
    Bc4,
    /// BC5 (two unsigned channels, decoded to red and green).
    Bc5,
    /// BC7.
    Bc7,
    /// ASTC LDR with a `width × height` block footprint.
    Astc { width: u8, height: u8 },
}

/// ASTC 2D block footprints in `VkFormat` order (`ASTC_4x4` … `ASTC_12x12`).
const ASTC_FOOTPRINTS: [(u8, u8); 14] = [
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

impl Codec {
    /// Maps a `VkFormat` value to a codec and whether its color channels are sRGB-encoded.
    fn from_vk_format(vk_format: u32) -> Result<(Self, bool), ImageError> {
        Ok(match vk_format {
            0 => {
                return Err(unsupported(
                    "Basis Universal KTX2 payloads (VK_FORMAT_UNDEFINED)",
                ));
            }
            23 => (Self::Rgb8, false),
            29 => (Self::Rgb8, true),
            37 => (Self::Rgba8, false),
            43 => (Self::Rgba8, true),
            131 => (Self::Bc1 { alpha: false }, false),
            132 => (Self::Bc1 { alpha: false }, true),
            133 => (Self::Bc1 { alpha: true }, false),
            134 => (Self::Bc1 { alpha: true }, true),
            137 => (Self::Bc3, false),
            138 => (Self::Bc3, true),
            139 => (Self::Bc4, false),
            141 => (Self::Bc5, false),
            145 => (Self::Bc7, false),
            146 => (Self::Bc7, true),
            157..=184 => {
                let index = (vk_format - 157) as usize;
                let (width, height) = ASTC_FOOTPRINTS[index / 2];
                (Self::Astc { width, height }, index % 2 == 1)
            }
            other => return Err(unsupported(format!("KTX2 vkFormat {other}"))),
        })
    }

    /// `(block width, block height, bytes per block)`.
    const fn block(self) -> (u32, u32, usize) {
        match self {
            Self::Rgba8 => (1, 1, 4),
            Self::Rgb8 => (1, 1, 3),
            Self::Bc1 { .. } | Self::Bc4 => (4, 4, 8),
            Self::Bc3 | Self::Bc5 | Self::Bc7 => (4, 4, 16),
            Self::Astc { width, height } => (width as u32, height as u32, 16),
        }
    }

    /// The GPU block format a renderer can upload these levels as, or `None` when the payload is
    /// not block-compressed or a GPU would decode it differently from [`decode_level`].
    fn compressed_format(self, levels: &[Cow<'_, [u8]>]) -> Option<CompressedFormat> {
        match self {
            Self::Rgba8 | Self::Rgb8 => None,
            // GPUs only have the punch-through BC1 format, which returns transparent black where
            // the RGB variant means opaque black. Keep the blocks only when no texel does that.
            Self::Bc1 { alpha: false } => {
                let punch_through = levels
                    .iter()
                    .flat_map(|level| level.as_chunks::<8>().0)
                    .any(|block| {
                        let c0 = u16::from_le_bytes([block[0], block[1]]);
                        let c1 = u16::from_le_bytes([block[2], block[3]]);
                        let indices = u32::from_le_bytes([block[4], block[5], block[6], block[7]]);
                        c0 <= c1 && (0..16).any(|texel| (indices >> (texel * 2)) & 3 == 3)
                    });
                (!punch_through).then_some(CompressedFormat::Bc1)
            }
            Self::Bc1 { alpha: true } => Some(CompressedFormat::Bc1),
            Self::Bc3 => Some(CompressedFormat::Bc3),
            Self::Bc4 => Some(CompressedFormat::Bc4),
            Self::Bc5 => Some(CompressedFormat::Bc5),
            Self::Bc7 => Some(CompressedFormat::Bc7),
            Self::Astc { width, height } => CompressedFormat::astc(width, height),
        }
    }

    /// Byte length of an uncompressed `width × height` level.
    fn level_len(self, width: u32, height: u32) -> Option<usize> {
        let (bw, bh, bytes) = self.block();
        (width.div_ceil(bw) as usize)
            .checked_mul(height.div_ceil(bh) as usize)?
            .checked_mul(bytes)
    }
}

/// A validated view of a KTX2 file holding one 2D image.
struct Container<'a> {
    codec: Codec,
    srgb: bool,
    width: u32,
    height: u32,
    /// The header's `levelCount`: `0` asks the application to generate mipmaps.
    declared_levels: u32,
    scheme: u32,
    /// Stored (possibly supercompressed) level data, largest level first.
    levels: Vec<&'a [u8]>,
}

impl<'a> Container<'a> {
    fn parse(bytes: &'a [u8], limits: DecodeLimits) -> Result<Self, ImageError> {
        if !bytes.starts_with(&MAGIC) {
            return Err(err("missing KTX2 file identifier"));
        }
        if bytes.len() < HEADER_LEN {
            return Err(err("file ends inside the header"));
        }
        let vk_format = u32_at(bytes, 12)?;
        let (width, height, depth) = (u32_at(bytes, 20)?, u32_at(bytes, 24)?, u32_at(bytes, 28)?);
        let (layers, faces) = (u32_at(bytes, 32)?, u32_at(bytes, 36)?);
        let declared_levels = u32_at(bytes, 40)?;
        let scheme = u32_at(bytes, 44)?;

        if width == 0 {
            return Err(ImageError::EmptyImage);
        }
        if height == 0 {
            return Err(unsupported("1D KTX2 textures"));
        }
        if depth != 0 {
            return Err(unsupported("3D KTX2 textures"));
        }
        if layers != 0 {
            return Err(unsupported("KTX2 texture arrays"));
        }
        match faces {
            1 => {}
            6 => return Err(unsupported("KTX2 cube maps")),
            other => return Err(err(format!("invalid face count {other}"))),
        }
        limits.check(width, height)?;
        let (codec, srgb) = Codec::from_vk_format(vk_format)?;

        let stored = declared_levels.max(1);
        if stored > full_mip_level_count(width, height) {
            return Err(err(format!(
                "{declared_levels} mip levels exceed the full chain of a {width}x{height} image"
            )));
        }
        let mut levels = Vec::with_capacity(stored as usize);
        for level in 0..stored as usize {
            let entry = HEADER_LEN + level * LEVEL_ENTRY_LEN;
            let offset = usize::try_from(u64_at(bytes, entry)?).ok();
            let len = usize::try_from(u64_at(bytes, entry + 8)?).ok();
            let data = offset
                .zip(len)
                .and_then(|(offset, len)| bytes.get(offset..offset.checked_add(len)?))
                .ok_or_else(|| err(format!("level {level} data lies outside the file")))?;
            levels.push(data);
        }
        Ok(Self {
            codec,
            srgb,
            width,
            height,
            declared_levels,
            scheme,
            levels,
        })
    }

    /// Returns level `level`'s payload with any supercompression removed; exactly `expected`
    /// bytes.
    fn inflate(&self, level: usize, expected: usize) -> Result<Cow<'a, [u8]>, ImageError> {
        let data = self.levels[level];
        let wrong_size = || err(format!("level {level} does not hold {expected} bytes"));
        let inflated = match self.scheme {
            SCHEME_NONE => Cow::Borrowed(data),
            SCHEME_ZSTD => {
                let decoder = ruzstd::decoding::StreamingDecoder::new(data)
                    .map_err(|e| err(format!("level {level}: {e}")))?;
                // Reserved without panicking: under a raised limit `expected` is only what the
                // header claims, and may be more than can be allocated.
                let mut out = Vec::new();
                out.try_reserve_exact(expected)
                    .map_err(|_| err(format!("level {level} is too large to allocate")))?;
                // One byte past `expected` is enough to notice an oversized stream without
                // letting it grow the buffer further.
                decoder
                    .take(expected as u64 + 1)
                    .read_to_end(&mut out)
                    .map_err(|e| err(format!("level {level}: {e}")))?;
                Cow::Owned(out)
            }
            SCHEME_ZLIB => Cow::Owned(
                miniz_oxide::inflate::decompress_to_vec_zlib_with_limit(data, expected)
                    .map_err(|e| err(format!("level {level}: {e}")))?,
            ),
            SCHEME_BASIS_LZ => return Err(unsupported("BasisLZ supercompression")),
            other => {
                return Err(unsupported(format!("KTX2 supercompression scheme {other}")));
            }
        };
        if inflated.len() == expected {
            Ok(inflated)
        } else {
            Err(wrong_size())
        }
    }
}

pub(crate) fn decode(bytes: &[u8], limits: DecodeLimits) -> Result<Texture2D, ImageError> {
    let container = Container::parse(bytes, limits)?;
    let (width, height) = (container.width, container.height);

    let mut decoded = Vec::with_capacity(container.levels.len());
    let mut blocks = Vec::with_capacity(container.levels.len());
    for level in 0..container.levels.len() {
        let (w, h) = mip_extent(width, height, level as u32);
        let expected = container
            .codec
            .level_len(w, h)
            .ok_or_else(|| err("level size overflows"))?;
        let data = container.inflate(level, expected)?;
        // Block-compressed levels are kept for GPU upload, so they are decoded from a borrow;
        // an uncompressed level is consumed and, for RGBA8, becomes the pixel buffer itself.
        let rgba = if matches!(container.codec, Codec::Rgba8 | Codec::Rgb8) {
            decode_level(container.codec, data, w, h)
        } else {
            let rgba = decode_level(container.codec, Cow::Borrowed(&data), w, h);
            blocks.push(data);
            rgba
        };
        decoded.push(rgba.ok_or_else(|| err("level size overflows"))?);
    }

    let mut decoded = decoded.into_iter();
    let invalid = || err("decoder produced an unexpected pixel count");
    let texture = Texture2D::try_from_rgba8(width, height, decoded.next().ok_or_else(invalid)?)
        .ok_or_else(invalid)?
        .with_srgb(container.srgb)
        // `levelCount == 0` asks for generated mipmaps; any other count is the complete chain.
        .with_generate_mipmaps(container.declared_levels == 0);
    let texture = texture.try_with_mip_levels(decoded).ok_or_else(invalid)?;

    // Keep the original blocks next to the decoded pixels so a renderer whose GPU supports the
    // format can upload them as they are.
    match container.codec.compressed_format(&blocks) {
        Some(format) => Ok(texture
            .clone()
            .try_with_compressed(format, blocks.into_iter().map(Cow::into_owned))
            .unwrap_or(texture)),
        None => Ok(texture),
    }
}

/// Decodes one uncompressed level (`data.len() == codec.level_len(width, height)`) to RGBA8.
/// `None` when the RGBA8 size does not fit in `usize`.
fn decode_level(codec: Codec, data: Cow<'_, [u8]>, width: u32, height: u32) -> Option<Vec<u8>> {
    let data = match codec {
        // An inflated level is already the pixel buffer; only a borrowed one is copied.
        Codec::Rgba8 => return Some(data.into_owned()),
        _ => &*data,
    };
    match codec {
        Codec::Rgba8 => None,
        Codec::Rgb8 => {
            let mut rgba = Vec::with_capacity((data.len() / 3).checked_mul(4)?);
            for &[r, g, b] in data.as_chunks::<3>().0 {
                rgba.extend_from_slice(&[r, g, b, 255]);
            }
            Some(rgba)
        }
        Codec::Astc {
            width: bw,
            height: bh,
        } => decode_blocks(data, width, height, codec.block(), |block, out| {
            let footprint = astc_decode::Footprint::new(u32::from(bw), u32::from(bh));
            let legal = <&[u8; 16]>::try_from(block).is_ok_and(|block| {
                astc_decode::astc_decode_block(block, footprint, |x, y, color| {
                    if let Some(texel) = out.get_mut((y * u32::from(bw) + x) as usize) {
                        *texel = color;
                    }
                })
            });
            if !legal {
                out.fill(ASTC_ERROR_COLOR);
            }
        }),
        bc => decode_blocks(data, width, height, codec.block(), |block, out| {
            let mut rgba = [0_u8; 64];
            match bc {
                Codec::Bc1 { alpha } => {
                    bcdec_rs::bc1(block, &mut rgba, 16);
                    if !alpha {
                        // The RGB variants have no transparent texels.
                        for texel in rgba.as_chunks_mut::<4>().0 {
                            texel[3] = 255;
                        }
                    }
                }
                Codec::Bc3 => bcdec_rs::bc3(block, &mut rgba, 16),
                Codec::Bc7 => bcdec_rs::bc7(block, &mut rgba, 16),
                Codec::Bc4 => {
                    let mut red = [0_u8; 16];
                    bcdec_rs::bc4(block, &mut red, 4, false);
                    for (texel, r) in rgba.as_chunks_mut::<4>().0.iter_mut().zip(red) {
                        *texel = [r, 0, 0, 255];
                    }
                }
                Codec::Bc5 => {
                    let mut rg = [0_u8; 32];
                    bcdec_rs::bc5(block, &mut rg, 8, false);
                    let texels = rgba.as_chunks_mut::<4>().0.iter_mut();
                    for (texel, &[r, g]) in texels.zip(rg.as_chunks::<2>().0) {
                        *texel = [r, g, 0, 255];
                    }
                }
                Codec::Rgba8 | Codec::Rgb8 | Codec::Astc { .. } => {}
            }
            for (texel, src) in out.iter_mut().zip(rgba.as_chunks::<4>().0) {
                *texel = *src;
            }
        }),
    }
}

/// Decodes a grid of fixed-size blocks into a `width × height` RGBA8 image, clipping blocks that
/// overhang the right and bottom edges. `block` is [`Codec::block`]; `decode_block` fills
/// `block width * block height` texels in row order.
fn decode_blocks(
    data: &[u8],
    width: u32,
    height: u32,
    (block_w, block_h, block_bytes): (u32, u32, usize),
    mut decode_block: impl FnMut(&[u8], &mut [[u8; 4]]),
) -> Option<Vec<u8>> {
    let blocks_x = width.div_ceil(block_w) as usize;
    let (width, height) = (width as usize, height as usize);
    let (block_w, block_h) = (block_w as usize, block_h as usize);

    let mut out = vec![0_u8; width.checked_mul(height)?.checked_mul(4)?];
    let mut texels = vec![[0_u8; 4]; block_w * block_h];
    for (index, block) in data.chunks_exact(block_bytes).enumerate() {
        decode_block(block, &mut texels);
        let (x0, y0) = ((index % blocks_x) * block_w, (index / blocks_x) * block_h);
        for (row, src) in texels.chunks_exact(block_w).enumerate() {
            let y = y0 + row;
            if y >= height {
                break;
            }
            let visible = block_w.min(width - x0);
            let start = (y * width + x0) * 4;
            for (dst, texel) in out[start..start + visible * 4]
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(src)
            {
                *dst = *texel;
            }
        }
    }
    Some(out)
}
