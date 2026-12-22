//! GPU block-compressed texture payloads ([`CompressedFormat`], [`CompressedTexture`]) that a
//! [`Texture2D`](super::Texture2D) can carry next to its RGBA8 pixels.

use std::sync::Arc;

use super::{full_mip_level_count, mip_extent};

/// A GPU block-compression format.
///
/// Whether the color channels are sRGB-encoded is not part of the format; it follows
/// [`Texture2D::srgb`](super::Texture2D::srgb).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum CompressedFormat {
    /// BC1 / DXT1: RGB with 1-bit punch-through alpha, `4 × 4` texels in 8 bytes.
    Bc1,
    /// BC3 / DXT5: RGBA with interpolated alpha, `4 × 4` texels in 16 bytes.
    Bc3,
    /// BC4: one unsigned channel (sampled as red), `4 × 4` texels in 8 bytes.
    Bc4,
    /// BC5: two unsigned channels (sampled as red and green), `4 × 4` texels in 16 bytes.
    Bc5,
    /// BC7: high-quality RGBA, `4 × 4` texels in 16 bytes.
    Bc7,
    /// ASTC LDR with a `block_width × block_height` footprint in 16 bytes. Build it with
    /// [`CompressedFormat::astc`], which only accepts the fourteen standard 2D footprints. A
    /// value built directly with another footprint is rejected by
    /// [`CompressedTexture::try_new`].
    Astc {
        /// Block width in texels.
        block_width: u8,
        /// Block height in texels.
        block_height: u8,
    },
}

/// Which GPU capability a [`CompressedFormat`] needs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CompressedFamily {
    /// The BC / DXT / S3TC family (desktop GPUs).
    Bc,
    /// The ASTC family (mobile GPUs and Apple silicon).
    Astc,
}

/// The fourteen 2D ASTC block footprints.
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

impl CompressedFormat {
    /// The ASTC format with a `block_width × block_height` footprint, or `None` when that is not
    /// one of the fourteen standard 2D footprints (`4 × 4` up to `12 × 12`).
    pub const fn astc(block_width: u8, block_height: u8) -> Option<Self> {
        let mut i = 0;
        while i < ASTC_FOOTPRINTS.len() {
            if ASTC_FOOTPRINTS[i].0 == block_width && ASTC_FOOTPRINTS[i].1 == block_height {
                return Some(Self::Astc {
                    block_width,
                    block_height,
                });
            }
            i += 1;
        }
        None
    }

    /// The capability family the format belongs to.
    #[inline]
    pub const fn family(self) -> CompressedFamily {
        match self {
            Self::Bc1 | Self::Bc3 | Self::Bc4 | Self::Bc5 | Self::Bc7 => CompressedFamily::Bc,
            Self::Astc { .. } => CompressedFamily::Astc,
        }
    }

    /// Whether the format can describe a texture: always, except for an [`Self::Astc`] value
    /// built directly with a footprint that is not one of the fourteen standard ones.
    #[inline]
    pub const fn is_valid(self) -> bool {
        match self {
            Self::Astc {
                block_width,
                block_height,
            } => Self::astc(block_width, block_height).is_some(),
            Self::Bc1 | Self::Bc3 | Self::Bc4 | Self::Bc5 | Self::Bc7 => true,
        }
    }

    /// Block footprint `(width, height)` in texels.
    #[inline]
    pub const fn block_dimensions(self) -> (u32, u32) {
        match self {
            Self::Astc {
                block_width,
                block_height,
            } => (block_width as u32, block_height as u32),
            Self::Bc1 | Self::Bc3 | Self::Bc4 | Self::Bc5 | Self::Bc7 => (4, 4),
        }
    }

    /// Bytes per compressed block.
    #[inline]
    pub const fn block_bytes(self) -> usize {
        match self {
            Self::Bc1 | Self::Bc4 => 8,
            Self::Bc3 | Self::Bc5 | Self::Bc7 | Self::Astc { .. } => 16,
        }
    }

    /// Byte length of a `width × height` image in this format (partial blocks at the right and
    /// bottom edges are stored whole). Saturates at `usize::MAX` for sizes no buffer can hold,
    /// and is `0` for an [`Self::Astc`] value built with a zero block size.
    #[inline]
    pub const fn level_byte_len(self, width: u32, height: u32) -> usize {
        let (bw, bh) = self.block_dimensions();
        if bw == 0 || bh == 0 {
            return 0;
        }
        (width.div_ceil(bw) as usize)
            .saturating_mul(height.div_ceil(bh) as usize)
            .saturating_mul(self.block_bytes())
    }
}

/// Block-compressed mip levels of one 2D image, largest level first.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompressedTexture {
    format: CompressedFormat,
    width: u32,
    height: u32,
    levels: Arc<[Arc<[u8]>]>,
}

impl CompressedTexture {
    /// Wraps the compressed levels of a `width × height` image, level `0` first.
    ///
    /// Returns `None` when the image is empty, `format` is not [`CompressedFormat::is_valid`], no
    /// level is supplied, more levels are supplied than a full chain down to `1 × 1` holds, or a
    /// level's byte count is not [`CompressedFormat::level_byte_len`] of its [`mip_extent`].
    pub fn try_new<I, L>(
        format: CompressedFormat,
        width: u32,
        height: u32,
        levels: I,
    ) -> Option<Self>
    where
        I: IntoIterator<Item = L>,
        L: Into<Vec<u8>>,
    {
        if width == 0 || height == 0 || !format.is_valid() {
            return None;
        }
        let max_levels = full_mip_level_count(width, height);
        let mut stored: Vec<Arc<[u8]>> = Vec::new();
        for (level, bytes) in (0_u32..).zip(levels) {
            if level >= max_levels {
                return None;
            }
            let (w, h) = mip_extent(width, height, level);
            let bytes: Vec<u8> = bytes.into();
            if bytes.len() != format.level_byte_len(w, h) {
                return None;
            }
            stored.push(Arc::from(bytes));
        }
        if stored.is_empty() {
            return None;
        }
        Some(Self {
            format,
            width,
            height,
            levels: Arc::from(stored),
        })
    }

    /// The block format of every level.
    #[inline]
    pub fn format(&self) -> CompressedFormat {
        self.format
    }

    /// The stored levels, level `0` first.
    pub(super) fn levels(&self) -> impl Iterator<Item = &Arc<[u8]>> {
        self.levels.iter()
    }

    /// Width in texels of the image the levels were built for.
    #[inline]
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Height in texels of the image the levels were built for.
    #[inline]
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Number of stored levels (`>= 1`).
    #[inline]
    pub fn level_count(&self) -> u32 {
        self.levels.len() as u32
    }

    /// Compressed blocks of mip `level` (`0` is the base level), or `None` past the stored chain.
    #[inline]
    pub fn level(&self, level: u32) -> Option<&[u8]> {
        self.levels.get(level as usize).map(|bytes| &bytes[..])
    }

    /// Total compressed bytes across every stored level.
    pub fn byte_len(&self) -> usize {
        self.levels.iter().map(|level| level.len()).sum()
    }

    /// Whether `self` and `other` share storage or hold equal bytes.
    pub(super) fn same_content(&self, other: &Self) -> bool {
        self.format == other.format
            && (self.width, self.height) == (other.width, other.height)
            && (Arc::ptr_eq(&self.levels, &other.levels) || self.levels[..] == other.levels[..])
    }
}
