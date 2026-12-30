//! Streaming `.relicpack` container writer and borrowed zero-copy reader ([`BundleWriter`],
//! [`BundleReader`]).

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;

use super::bvh_scene::{
    BundleScene, CookedBvh, decode_bvh, decode_scene, encode_bvh, encode_scene,
};
use super::mesh::{MeshSectionInfo, decode_mesh, encode_mesh, inspect_mesh_header};
use super::meshlet::{MeshletSummary, inspect_meshlet_summary};
use super::texture_mat::{
    TextureSectionInfo, decode_material, decode_texture, encode_material, encode_texture,
    inspect_texture_header,
};
use super::wire::{
    HEADER_LEN, ParsedHeader, align_up_8, crc32_checksum, decode_header, decode_toc, encode_header,
    encode_toc, fnv1a_64,
};
use super::{
    BUNDLE_FLAG_HAS_MESHLETS, BundleEntry, BundleEntryKind, BundleError, MAX_BUNDLE_ENTRIES,
    MAX_BUNDLE_NAME_LEN, MeshEncoding,
};
use crate::geometry::MeshData;
use crate::material::StandardMaterial;
use crate::texture::Texture2D;

#[cfg(feature = "meshlets")]
use super::meshlet::{decode_meshlet_dag, encode_meshlet_dag};
#[cfg(feature = "meshlets")]
use crate::meshlet::MeshletDag;

struct PendingEntry {
    name: String,
    kind: BundleEntryKind,
    flags: u8,
    payload: Result<Vec<u8>, BundleError>,
}

/// Streaming `.relicpack` binary bundle builder.
///
/// Accumulates named meshes, textures, materials, pre-baked [`CookedBvh`]s, [`BundleScene`]
/// hierarchies, and (under `--features meshlets`) pre-baked `MeshletDag`s, emitting an
/// 8-byte-aligned little-endian `.relicpack` archive with header, TOC, and per-entry CRC-32 +
/// FNV-1a integrity digests.
#[derive(Default)]
pub struct BundleWriter {
    entries: Vec<PendingEntry>,
    mesh_count: u32,
    texture_count: u32,
    material_count: u32,
    bvh_count: u32,
    scene_count: u32,
    #[cfg(feature = "meshlets")]
    meshlet_count: u32,
}

impl BundleWriter {
    /// Creates an empty [`BundleWriter`].
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of entries queued so far across all section kinds.
    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether zero entries have been queued.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Appends a lossless [`MeshEncoding::ExactF32`] mesh section and returns its zero-based mesh
    /// ordinal.
    pub fn add_mesh(&mut self, name: impl Into<String>, mesh: &MeshData) -> u32 {
        self.add_mesh_encoded(name, mesh, MeshEncoding::ExactF32)
    }

    /// Appends a [`MeshData`] encoded with `encoding` (`ExactF32` or `Quantized16`) and returns
    /// its zero-based mesh ordinal.
    pub fn add_mesh_encoded(
        &mut self,
        name: impl Into<String>,
        mesh: &MeshData,
        encoding: MeshEncoding,
    ) -> u32 {
        let ord = self.mesh_count;
        self.mesh_count = self.mesh_count.saturating_add(1);
        self.entries.push(PendingEntry {
            name: name.into(),
            kind: BundleEntryKind::Mesh,
            flags: encoding as u8,
            payload: encode_mesh(mesh, encoding),
        });
        ord
    }

    /// Appends a [`Texture2D`] (preserving RGBA8 pixels, mip levels, and any BC/ASTC compressed
    /// blocks verbatim) and returns its zero-based texture ordinal.
    pub fn add_texture(&mut self, name: impl Into<String>, texture: &Texture2D) -> u32 {
        let ord = self.texture_count;
        self.texture_count = self.texture_count.saturating_add(1);
        self.entries.push(PendingEntry {
            name: name.into(),
            kind: BundleEntryKind::Texture,
            flags: 0,
            payload: encode_texture(texture),
        });
        ord
    }

    /// Appends a [`StandardMaterial`] and returns its zero-based material ordinal.
    pub fn add_material(&mut self, name: impl Into<String>, material: &StandardMaterial) -> u32 {
        let ord = self.material_count;
        self.material_count = self.material_count.saturating_add(1);
        self.entries.push(PendingEntry {
            name: name.into(),
            kind: BundleEntryKind::Material,
            flags: 0,
            payload: Ok(encode_material(material)),
        });
        ord
    }

    /// Appends a pre-baked [`CookedBvh`] and returns its zero-based BVH ordinal.
    pub fn add_bvh(&mut self, name: impl Into<String>, bvh: &CookedBvh) -> u32 {
        let ord = self.bvh_count;
        self.bvh_count = self.bvh_count.saturating_add(1);
        self.entries.push(PendingEntry {
            name: name.into(),
            kind: BundleEntryKind::Bvh,
            flags: 0,
            payload: Ok(encode_bvh(bvh)),
        });
        ord
    }

    /// Appends a [`BundleScene`] hierarchy descriptor and returns its zero-based scene ordinal.
    pub fn add_scene(&mut self, name: impl Into<String>, scene: &BundleScene) -> u32 {
        let ord = self.scene_count;
        self.scene_count = self.scene_count.saturating_add(1);
        self.entries.push(PendingEntry {
            name: name.into(),
            kind: BundleEntryKind::Scene,
            flags: 0,
            payload: encode_scene(scene),
        });
        ord
    }

    /// Appends a pre-baked [`MeshletDag`] (`--features meshlets`) and returns its zero-based
    /// meshlet DAG ordinal.
    #[cfg(feature = "meshlets")]
    pub fn add_meshlet_dag(&mut self, name: impl Into<String>, dag: &MeshletDag) -> u32 {
        let ord = self.meshlet_count;
        self.meshlet_count = self.meshlet_count.saturating_add(1);
        self.entries.push(PendingEntry {
            name: name.into(),
            kind: BundleEntryKind::MeshletDag,
            flags: 0,
            payload: encode_meshlet_dag(dag),
        });
        ord
    }

    /// Finalizes all queued sections into a deterministic `.relicpack` byte buffer.
    pub fn finish(self) -> Result<Vec<u8>, BundleError> {
        if self.entries.len() > MAX_BUNDLE_ENTRIES {
            return Err(BundleError::InvalidInput(format!(
                "entry count {} exceeds limit {MAX_BUNDLE_ENTRIES}",
                self.entries.len()
            )));
        }

        let mut seen: HashSet<(BundleEntryKind, String)> =
            HashSet::with_capacity(self.entries.len());
        let mut total_payload_cap = HEADER_LEN;
        let mut resolved: Vec<(String, BundleEntryKind, u8, Vec<u8>)> =
            Vec::with_capacity(self.entries.len());
        let mut header_flags = 0_u32;

        for item in self.entries {
            if item.name.len() > MAX_BUNDLE_NAME_LEN {
                return Err(BundleError::InvalidInput(format!(
                    "entry name '{}' exceeds {MAX_BUNDLE_NAME_LEN} bytes",
                    item.name
                )));
            }
            if !seen.insert((item.kind, item.name.clone())) {
                return Err(BundleError::DuplicateEntry {
                    kind: item.kind,
                    name: item.name,
                });
            }
            if item.kind == BundleEntryKind::MeshletDag {
                header_flags |= BUNDLE_FLAG_HAS_MESHLETS;
            }
            let bytes = item.payload?;
            let Some(next_cap) = total_payload_cap
                .checked_add(bytes.len())
                .and_then(align_up_8)
            else {
                return Err(BundleError::InvalidInput(
                    "bundle payload size overflow".into(),
                ));
            };
            total_payload_cap = next_cap;
            resolved.push((item.name, item.kind, item.flags, bytes));
        }

        let mut out = vec![0_u8; HEADER_LEN];
        out.reserve(total_payload_cap.saturating_sub(HEADER_LEN) + resolved.len() * 40);

        let mut toc_entries = Vec::with_capacity(resolved.len());
        for (name, kind, flags, bytes) in resolved {
            let Some(aligned_pos) = align_up_8(out.len()) else {
                return Err(BundleError::InvalidInput(
                    "bundle alignment overflow".into(),
                ));
            };
            out.resize(aligned_pos, 0);
            let offset = out.len() as u64;
            let byte_len = bytes.len() as u64;
            let crc32 = crc32_checksum(&bytes);
            out.extend_from_slice(&bytes);
            toc_entries.push(BundleEntry {
                name,
                kind,
                flags,
                offset,
                byte_len,
                crc32,
            });
        }

        let Some(toc_pos) = align_up_8(out.len()) else {
            return Err(BundleError::InvalidInput(
                "bundle TOC alignment overflow".into(),
            ));
        };
        out.resize(toc_pos, 0);

        let payload_fnv1a = fnv1a_64(&out[HEADER_LEN..toc_pos]);
        let toc_bytes = encode_toc(&toc_entries)?;
        let toc_crc32 = crc32_checksum(&toc_bytes);
        let toc_offset = toc_pos as u64;
        let toc_byte_len = toc_bytes.len() as u64;
        out.extend_from_slice(&toc_bytes);

        let hdr = encode_header(&ParsedHeader {
            flags: header_flags,
            entry_count: toc_entries.len() as u32,
            total_bytes: out.len() as u64,
            toc_offset,
            toc_byte_len,
            toc_crc32,
            header_crc32: 0,
            payload_fnv1a,
        });
        out[..HEADER_LEN].copy_from_slice(&hdr);
        Ok(out)
    }

    /// Finalizes the bundle and writes it atomically to `path`, returning the written byte count.
    pub fn write_to_path(self, path: impl AsRef<Path>) -> Result<usize, BundleError> {
        let bytes = self.finish()?;
        let len = bytes.len();
        fs::write(path.as_ref(), bytes).map_err(|e| BundleError::Io(e.to_string()))?;
        Ok(len)
    }
}

/// Borrowed, bounds-checked `.relicpack` container reader over a byte slice.
///
/// Validates the 64-byte magic header (`header_crc32`) and Table of Contents (`toc_crc32`) on
/// construction, then verifies each entry's `crc32` lazily on read (or the entire archive at once
/// via [`Self::verify_integrity`]).
#[derive(Clone, Debug)]
pub struct BundleReader<'a> {
    pub(super) bytes: &'a [u8],
    pub(super) header: ParsedHeader,
    entries: Vec<BundleEntry>,
    by_kind_name: HashMap<(BundleEntryKind, String), usize>,
}

impl<'a> BundleReader<'a> {
    /// Parses and validates the `.relicpack` header and Table of Contents from `bytes`.
    pub fn new(bytes: &'a [u8]) -> Result<Self, BundleError> {
        let header = decode_header(bytes)?;
        let toc_start = header.toc_offset as usize;
        let toc_end = toc_start + header.toc_byte_len as usize;
        let Some(toc_slice) = bytes.get(toc_start..toc_end) else {
            return Err(BundleError::UnexpectedEof);
        };
        let actual_toc_crc = crc32_checksum(toc_slice);
        if header.toc_crc32 != actual_toc_crc {
            return Err(BundleError::TocChecksumMismatch {
                expected: header.toc_crc32,
                actual: actual_toc_crc,
            });
        }
        let entries = decode_toc(toc_slice, header.entry_count, header.toc_offset)?;
        let mut by_kind_name = HashMap::with_capacity(entries.len());
        for (i, e) in entries.iter().enumerate() {
            if by_kind_name.insert((e.kind, e.name.clone()), i).is_some() {
                return Err(BundleError::DuplicateEntry {
                    kind: e.kind,
                    name: e.name.clone(),
                });
            }
        }
        Ok(Self {
            bytes,
            header,
            entries,
            by_kind_name,
        })
    }

    /// Bundle format version (`BUNDLE_VERSION`).
    #[inline]
    pub const fn version(&self) -> u32 {
        super::BUNDLE_VERSION
    }

    /// Bundle-level header flags (such as [`BUNDLE_FLAG_HAS_MESHLETS`]).
    #[inline]
    pub const fn flags(&self) -> u32 {
        self.header.flags
    }

    /// Total container size in bytes.
    #[inline]
    pub const fn total_bytes(&self) -> u64 {
        self.header.total_bytes
    }

    /// Header IEEE CRC-32 checksum.
    #[inline]
    pub const fn header_crc32(&self) -> u32 {
        self.header.header_crc32
    }

    /// Table-of-Contents IEEE CRC-32 checksum.
    #[inline]
    pub const fn toc_crc32(&self) -> u32 {
        self.header.toc_crc32
    }

    /// Whole-payload 64-bit FNV-1a digest stored in the header.
    #[inline]
    pub const fn payload_fnv1a(&self) -> u64 {
        self.header.payload_fnv1a
    }

    /// Ordered Table-of-Contents entries.
    #[inline]
    pub fn entries(&self) -> &[BundleEntry] {
        &self.entries
    }

    /// Looks up TOC entry `index`.
    #[inline]
    pub fn entry(&self, index: usize) -> Option<&BundleEntry> {
        self.entries.get(index)
    }

    /// Looks up the first TOC entry with `name` (across any [`BundleEntryKind`]).
    pub fn entry_by_name(&self, name: &str) -> Option<&BundleEntry> {
        self.entries.iter().find(|e| e.name == name)
    }

    /// Looks up the TOC entry index and metadata for an exact `(kind, name)` pair in `O(1)`.
    pub fn find_entry(&self, kind: BundleEntryKind, name: &str) -> Option<(usize, &BundleEntry)> {
        let &idx = self.by_kind_name.get(&(kind, name.to_owned()))?;
        self.entries.get(idx).map(|e| (idx, e))
    }

    /// Validates the whole-payload 64-bit FNV-1a digest and every individual entry's IEEE CRC-32.
    pub fn verify_integrity(&self) -> Result<(), BundleError> {
        let toc_pos = self.header.toc_offset as usize;
        let Some(payload_arena) = self.bytes.get(HEADER_LEN..toc_pos) else {
            return Err(BundleError::UnexpectedEof);
        };
        let actual_fnv = fnv1a_64(payload_arena);
        if actual_fnv != self.header.payload_fnv1a {
            return Err(BundleError::PayloadChecksumMismatch {
                expected: self.header.payload_fnv1a,
                actual: actual_fnv,
            });
        }
        for i in 0..self.entries.len() {
            let _ = self.verified_payload(i, None)?;
        }
        Ok(())
    }

    fn verified_payload(
        &self,
        index: usize,
        expected_kind: Option<BundleEntryKind>,
    ) -> Result<(&BundleEntry, &'a [u8]), BundleError> {
        let Some(entry) = self.entries.get(index) else {
            return Err(BundleError::EntryNotFound(format!("#{index}")));
        };
        if let Some(expected) = expected_kind
            && entry.kind != expected
        {
            return Err(BundleError::KindMismatch {
                entry: entry.name.clone(),
                expected,
                actual: entry.kind,
            });
        }
        let start = entry.offset as usize;
        let end = start + entry.byte_len as usize;
        let Some(slice) = self.bytes.get(start..end) else {
            return Err(BundleError::UnexpectedEof);
        };
        let actual_crc = crc32_checksum(slice);
        if actual_crc != entry.crc32 {
            return Err(BundleError::EntryChecksumMismatch {
                name: entry.name.clone(),
                expected: entry.crc32,
                actual: actual_crc,
            });
        }
        Ok((entry, slice))
    }

    fn index_for(&self, kind: BundleEntryKind, name: &str) -> Result<usize, BundleError> {
        if let Some(&idx) = self.by_kind_name.get(&(kind, name.to_owned())) {
            return Ok(idx);
        }
        if let Some(other) = self.entry_by_name(name) {
            return Err(BundleError::KindMismatch {
                entry: name.to_owned(),
                expected: kind,
                actual: other.kind,
            });
        }
        Err(BundleError::EntryNotFound(name.to_owned()))
    }

    /// Reads and validates a [`MeshData`] at TOC `index` (pre-populating its local-space AABB).
    pub fn read_mesh(&self, index: usize) -> Result<MeshData, BundleError> {
        let (_, slice) = self.verified_payload(index, Some(BundleEntryKind::Mesh))?;
        decode_mesh(slice)
    }

    /// Reads and validates a named [`MeshData`].
    pub fn read_mesh_by_name(&self, name: &str) -> Result<MeshData, BundleError> {
        self.read_mesh(self.index_for(BundleEntryKind::Mesh, name)?)
    }

    /// Reads lightweight mesh header metadata at TOC `index` without decoding vertex arrays.
    pub fn inspect_mesh(&self, index: usize) -> Result<MeshSectionInfo, BundleError> {
        let (_, slice) = self.verified_payload(index, Some(BundleEntryKind::Mesh))?;
        inspect_mesh_header(slice)
    }

    /// Reads and validates a [`Texture2D`] at TOC `index`.
    pub fn read_texture(&self, index: usize) -> Result<Texture2D, BundleError> {
        let (_, slice) = self.verified_payload(index, Some(BundleEntryKind::Texture))?;
        decode_texture(slice)
    }

    /// Reads and validates a named [`Texture2D`].
    pub fn read_texture_by_name(&self, name: &str) -> Result<Texture2D, BundleError> {
        self.read_texture(self.index_for(BundleEntryKind::Texture, name)?)
    }

    /// Reads lightweight texture header metadata at TOC `index`.
    pub fn inspect_texture(&self, index: usize) -> Result<TextureSectionInfo, BundleError> {
        let (_, slice) = self.verified_payload(index, Some(BundleEntryKind::Texture))?;
        inspect_texture_header(slice)
    }

    /// Reads and validates a [`StandardMaterial`] at TOC `index`.
    pub fn read_material(&self, index: usize) -> Result<StandardMaterial, BundleError> {
        let (_, slice) = self.verified_payload(index, Some(BundleEntryKind::Material))?;
        decode_material(slice)
    }

    /// Reads and validates a named [`StandardMaterial`].
    pub fn read_material_by_name(&self, name: &str) -> Result<StandardMaterial, BundleError> {
        self.read_material(self.index_for(BundleEntryKind::Material, name)?)
    }

    /// Reads and validates a pre-baked [`CookedBvh`] at TOC `index`.
    pub fn read_bvh(&self, index: usize) -> Result<CookedBvh, BundleError> {
        let (_, slice) = self.verified_payload(index, Some(BundleEntryKind::Bvh))?;
        decode_bvh(slice)
    }

    /// Reads and validates a named pre-baked [`CookedBvh`].
    pub fn read_bvh_by_name(&self, name: &str) -> Result<CookedBvh, BundleError> {
        self.read_bvh(self.index_for(BundleEntryKind::Bvh, name)?)
    }

    /// Reads and validates a [`BundleScene`] hierarchy at TOC `index`.
    pub fn read_scene(&self, index: usize) -> Result<BundleScene, BundleError> {
        let (_, slice) = self.verified_payload(index, Some(BundleEntryKind::Scene))?;
        decode_scene(slice)
    }

    /// Reads and validates a named [`BundleScene`] hierarchy.
    pub fn read_scene_by_name(&self, name: &str) -> Result<BundleScene, BundleError> {
        self.read_scene(self.index_for(BundleEntryKind::Scene, name)?)
    }

    /// Reads feature-independent [`MeshletSummary`] metadata from a `MeshletDag` entry at `index`.
    pub fn inspect_meshlet_dag(&self, index: usize) -> Result<MeshletSummary, BundleError> {
        let (_, slice) = self.verified_payload(index, Some(BundleEntryKind::MeshletDag))?;
        inspect_meshlet_summary(slice)
    }

    /// Reads and validates a pre-baked [`MeshletDag`] at TOC `index` (`--features meshlets`).
    #[cfg(feature = "meshlets")]
    pub fn read_meshlet_dag(&self, index: usize) -> Result<MeshletDag, BundleError> {
        let (_, slice) = self.verified_payload(index, Some(BundleEntryKind::MeshletDag))?;
        decode_meshlet_dag(slice)
    }

    /// Reads and validates a named pre-baked [`MeshletDag`] (`--features meshlets`).
    #[cfg(feature = "meshlets")]
    pub fn read_meshlet_dag_by_name(&self, name: &str) -> Result<MeshletDag, BundleError> {
        self.read_meshlet_dag(self.index_for(BundleEntryKind::MeshletDag, name)?)
    }
}
