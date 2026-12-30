//! Deterministic, endian-safe binary asset bundle container (`.relicpack`) for offline asset
//! cooking and sub-second runtime loading ([`AssetBundle`], [`BundleWriter`], [`BundleReader`]).
//!
//! A `.relicpack` file packs named, typed asset sections into a single 8-byte-aligned little-endian
//! binary container validated by IEEE CRC-32 header, TOC, and per-entry payload checksums alongside
//! a 64-bit FNV-1a whole-payload digest:
//!
//! - **Meshes ([`MeshData`](crate::MeshData)):** either bit-exact IEEE-754 `f32` vertices
//!   ([`MeshEncoding::ExactF32`]) or 16-byte quantized AABB + octahedral `snorm16` vertices
//!   ([`MeshEncoding::Quantized16`]), `u16` triangle indices, optional `lightmap_uvs`, and a
//!   precomputed local-space [`Aabb`](crate::Aabb) hydrated in `O(1)`.
//! - **Textures ([`Texture2D`](crate::Texture2D)):** verbatim RGBA8 base pixels, precomputed RGBA8
//!   mip chains, and optional GPU block-compressed BC1–BC7 / ASTC mip chains
//!   ([`CompressedTexture`](crate::CompressedTexture)).
//! - **Materials ([`StandardMaterial`](crate::StandardMaterial)):** full PBR, clearcoat,
//!   transmission, volume absorption, sheen, anisotropy, iridescence, detail map, parallax, and
//!   weathering parameters.
//! - **Pre-baked BVHs ([`CookedBvh`]):** flat pre-order 12-bin SAH hierarchy and leaf face ordering
//!   so [`MeshData::bvh`](crate::MeshData::bvh) (and `relic_physics::TriMeshBvh::from_cooked`)
//!   hydrate in a single linear pass without runtime SAH construction.
//! - **Scene Hierarchy ([`BundleScene`]):** cycle-free parent/child node transforms and multi-mesh
//!   primitive bindings ready for [`AssetBundle::instantiate_into`].
//! - **Pre-baked `MeshletDag`** (`--features meshlets`): full QEM continuous
//!   simplification cluster DAG so runtime skips offline spatial clustering and quadric edge
//!   collapse.
//!
//! ```
//! use relic_core::{
//!     AssetBundle, BundleReader, BundleWriter, SphereGeometry, StandardMaterial, Texture2D,
//! };
//!
//! let sphere = SphereGeometry::new(1.0, 24).to_mesh_data();
//! let tex = Texture2D::checkerboard(16, 4, 0xffcc33, 0x181c24).with_cpu_mipmaps();
//! let mat = StandardMaterial::gold();
//!
//! let mut writer = BundleWriter::new();
//! writer.add_mesh("orb", &sphere);
//! writer.add_texture("checker", &tex);
//! writer.add_material("gold", &mat);
//! let bytes = writer.finish().expect("valid bundle");
//!
//! let reader = BundleReader::new(&bytes).expect("valid header & TOC");
//! assert_eq!(reader.entries().len(), 3);
//! assert_eq!(reader.read_mesh_by_name("orb").expect("orb mesh"), sphere);
//!
//! let bundle = AssetBundle::from_bytes(&bytes).expect("decoded bundle");
//! assert_eq!(bundle.meshes().len(), 1);
//! assert_eq!(bundle.textures()[0].1, tex);
//! ```

mod asset_bundle;
mod bvh_scene;
mod container;
mod cook;
mod mesh;
mod meshlet;
mod texture_mat;
mod wire;

#[cfg(test)]
mod tests;

use std::fmt;

pub use asset_bundle::{AssetBundle, BundleSceneInstance};
pub use bvh_scene::{BundleNode, BundlePrimitive, BundleScene, CookedBvh, CookedBvhNode};
pub use container::{BundleReader, BundleWriter};
pub use mesh::MeshSectionInfo;
pub use meshlet::MeshletSummary;
pub use texture_mat::TextureSectionInfo;
pub use wire::{crc32_checksum, fnv1a_64};

/// 8-byte file signature at offset `0` of every `.relicpack` binary container.
pub const BUNDLE_MAGIC: [u8; 8] = *b"RELICPK\0";

/// Current `.relicpack` binary container format version (`1`).
pub const BUNDLE_VERSION: u32 = 1;

/// Bundle header flag indicating one or more [`BundleEntryKind::MeshletDag`] sections are present.
pub const BUNDLE_FLAG_HAS_MESHLETS: u32 = 1 << 0;

/// Maximum UTF-8 byte length of a single [`BundleEntry`] name (`1024` bytes).
pub const MAX_BUNDLE_NAME_LEN: usize = 1024;

/// Maximum number of TOC entries permitted in a single `.relicpack` container (`65,536`).
pub const MAX_BUNDLE_ENTRIES: usize = 65_536;

/// Typed section tag stored in each [`BundleEntry`] of a `.relicpack` table of contents.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum BundleEntryKind {
    /// Indexed triangle [`MeshData`](crate::MeshData) (`ExactF32` or `Quantized16`) + precomputed AABB.
    Mesh = 1,
    /// 2D texture [`Texture2D`](crate::Texture2D) with RGBA8 mips and/or BC/ASTC compressed blocks.
    Texture = 2,
    /// Physically-based [`StandardMaterial`](crate::StandardMaterial) descriptor.
    Material = 3,
    /// Pre-baked 12-bin SAH triangle-mesh [`CookedBvh`] hierarchy.
    Bvh = 4,
    /// Scene-graph transform hierarchy and mesh/material bindings ([`BundleScene`]).
    Scene = 5,
    /// Pre-baked multi-resolution `MeshletDag` (`--features meshlets`).
    MeshletDag = 6,
}

impl BundleEntryKind {
    pub(crate) const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            1 => Some(Self::Mesh),
            2 => Some(Self::Texture),
            3 => Some(Self::Material),
            4 => Some(Self::Bvh),
            5 => Some(Self::Scene),
            6 => Some(Self::MeshletDag),
            _ => None,
        }
    }

    /// Human-readable section type label used in diagnostics and CLI inspection output.
    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Mesh => "Mesh",
            Self::Texture => "Texture",
            Self::Material => "Material",
            Self::Bvh => "Bvh",
            Self::Scene => "Scene",
            Self::MeshletDag => "MeshletDag",
        }
    }
}

impl fmt::Display for BundleEntryKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// Vertex buffer encoding used for a [`BundleEntryKind::Mesh`] payload.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum MeshEncoding {
    /// Lossless IEEE-754 little-endian `f32` positions, normals, and UVs (`32` bytes/vertex).
    #[default]
    ExactF32 = 0,
    /// Compact `16`-byte quantized vertex format (`3 × u16` AABB-normalized position, `2 × i16`
    /// octahedral `snorm16` normal, `2 × u16` UV-box-normalized texture coordinates, `2`-byte pad).
    Quantized16 = 1,
}

impl MeshEncoding {
    pub(crate) const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::ExactF32),
            1 => Some(Self::Quantized16),
            _ => None,
        }
    }
}

/// One named Table-of-Contents (TOC) record in a `.relicpack` container.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BundleEntry {
    /// Unique UTF-8 identifier within its [`BundleEntryKind`] namespace.
    pub name: String,
    /// Typed section tag.
    pub kind: BundleEntryKind,
    /// Section-specific encoding flags (such as [`MeshEncoding`] for meshes).
    pub flags: u8,
    /// Byte offset of the entry's payload from the start of the `.relicpack` file (`8`-byte aligned).
    pub offset: u64,
    /// Exact unpadded byte length of the entry's payload.
    pub byte_len: u64,
    /// IEEE CRC-32 checksum over the entry's raw payload slice (`bytes[offset..offset + byte_len]`).
    pub crc32: u32,
}

/// Offline cooking configuration passed to [`AssetBundle::cook_obj`] and [`AssetBundle::cook_gltf`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BundleCookOptions {
    /// Vertex encoding mode for cooked [`MeshData`](crate::MeshData) payloads.
    pub mesh_encoding: MeshEncoding,
    /// Pre-bakes a [`CookedBvh`] per non-empty mesh so runtime skips 12-bin SAH construction.
    pub bake_bvh: bool,
    /// Runs Forsyth linear-speed post-transform vertex-cache index reordering before cooking.
    pub optimize_vertex_cache: bool,
    /// Pre-bakes a continuous-LOD `MeshletDag` per mesh (honored when `feature = "meshlets"` is active).
    pub bake_meshlets: bool,
}

impl Default for BundleCookOptions {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl BundleCookOptions {
    /// Default lossless cooker configuration (`ExactF32` vertices, pre-baked BVHs enabled,
    /// original index order preserved, `bake_meshlets = false`).
    #[inline]
    pub const fn new() -> Self {
        Self {
            mesh_encoding: MeshEncoding::ExactF32,
            bake_bvh: true,
            optimize_vertex_cache: false,
            bake_meshlets: false,
        }
    }

    /// Selects lossless `ExactF32` or compact `Quantized16` vertex encoding.
    #[inline]
    #[must_use]
    pub const fn with_mesh_encoding(mut self, encoding: MeshEncoding) -> Self {
        self.mesh_encoding = encoding;
        self
    }

    /// Enables or disables offline 12-bin SAH [`CookedBvh`] pre-baking.
    #[inline]
    #[must_use]
    pub const fn with_bake_bvh(mut self, bake_bvh: bool) -> Self {
        self.bake_bvh = bake_bvh;
        self
    }

    /// Enables or disables Forsyth vertex-cache index reordering during cooking.
    #[inline]
    #[must_use]
    pub const fn with_optimize_vertex_cache(mut self, optimize: bool) -> Self {
        self.optimize_vertex_cache = optimize;
        self
    }

    /// Enables or disables offline `MeshletDag` cooking (`--features meshlets`).
    #[inline]
    #[must_use]
    pub const fn with_bake_meshlets(mut self, bake_meshlets: bool) -> Self {
        self.bake_meshlets = bake_meshlets;
        self
    }
}

/// Structured error returned when writing, reading, or validating a `.relicpack` bundle fails.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BundleError {
    /// Filesystem read or write failure.
    Io(String),
    /// Container does not begin with [`BUNDLE_MAGIC`] (`b"RELICPK\0"`).
    InvalidMagic,
    /// Container declares an unsupported format version (`!= BUNDLE_VERSION`).
    UnsupportedVersion(u32),
    /// Input buffer ended prematurely before the declared header, TOC, or section payload finished.
    UnexpectedEof,
    /// Header IEEE CRC-32 checksum did not match the 52-byte header prefix.
    HeaderChecksumMismatch {
        /// Checksum stored in the header.
        expected: u32,
        /// Checksum computed over the header bytes.
        actual: u32,
    },
    /// Table-of-Contents IEEE CRC-32 checksum did not match the TOC slice.
    TocChecksumMismatch {
        /// Checksum stored in the header.
        expected: u32,
        /// Checksum computed over the TOC bytes.
        actual: u32,
    },
    /// Whole-payload 64-bit FNV-1a digest did not match the payload arena.
    PayloadChecksumMismatch {
        /// Digest stored in the header.
        expected: u64,
        /// Digest computed across the payload bytes.
        actual: u64,
    },
    /// Individual TOC entry payload IEEE CRC-32 checksum failed validation.
    EntryChecksumMismatch {
        /// Name of the corrupted entry.
        name: String,
        /// Checksum recorded in the TOC entry.
        expected: u32,
        /// Checksum computed over the entry payload bytes.
        actual: u32,
    },
    /// TOC layout, entry count, name length, UTF-8 name, or section byte range is invalid.
    InvalidToc(String),
    /// Requested TOC entry index or name does not exist.
    EntryNotFound(String),
    /// Entry exists, but its [`BundleEntryKind`] does not match the requested decoder.
    KindMismatch {
        /// Requested entry name or index label.
        entry: String,
        /// Expected section kind.
        expected: BundleEntryKind,
        /// Actual section kind stored in the TOC.
        actual: BundleEntryKind,
    },
    /// Duplicate `(kind, name)` entry submitted to [`BundleWriter`].
    DuplicateEntry {
        /// Kind of the duplicate entry.
        kind: BundleEntryKind,
        /// Duplicate name.
        name: String,
    },
    /// Section payload bytes failed bounds, invariant, or structural validation.
    CorruptPayload {
        /// Section kind being decoded.
        kind: BundleEntryKind,
        /// Human-readable reason for rejection.
        detail: String,
    },
    /// Cannot serialize a [`Texture2D`](crate::Texture2D) whose CPU pixels were released, or an
    /// entry exceeding container limits.
    InvalidInput(String),
}

impl fmt::Display for BundleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(msg) => write!(f, "bundle I/O error: {msg}"),
            Self::InvalidMagic => write!(f, "invalid .relicpack magic header"),
            Self::UnsupportedVersion(v) => {
                write!(
                    f,
                    "unsupported .relicpack version {v} (expected {BUNDLE_VERSION})"
                )
            }
            Self::UnexpectedEof => write!(f, "unexpected end of .relicpack buffer"),
            Self::HeaderChecksumMismatch { expected, actual } => write!(
                f,
                "bundle header CRC32 mismatch (expected {expected:#010x}, got {actual:#010x})"
            ),
            Self::TocChecksumMismatch { expected, actual } => write!(
                f,
                "bundle TOC CRC32 mismatch (expected {expected:#010x}, got {actual:#010x})"
            ),
            Self::PayloadChecksumMismatch { expected, actual } => write!(
                f,
                "bundle payload FNV-1a mismatch (expected {expected:#018x}, got {actual:#018x})"
            ),
            Self::EntryChecksumMismatch {
                name,
                expected,
                actual,
            } => write!(
                f,
                "bundle entry '{name}' CRC32 mismatch (expected {expected:#010x}, got {actual:#010x})"
            ),
            Self::InvalidToc(msg) => write!(f, "invalid bundle table of contents: {msg}"),
            Self::EntryNotFound(name) => write!(f, "bundle entry not found: '{name}'"),
            Self::KindMismatch {
                entry,
                expected,
                actual,
            } => write!(
                f,
                "bundle entry '{entry}' has kind {actual}, expected {expected}"
            ),
            Self::DuplicateEntry { kind, name } => {
                write!(f, "duplicate {kind} bundle entry '{name}'")
            }
            Self::CorruptPayload { kind, detail } => {
                write!(f, "corrupt {kind} payload: {detail}")
            }
            Self::InvalidInput(msg) => write!(f, "invalid bundle input: {msg}"),
        }
    }
}

impl std::error::Error for BundleError {}
