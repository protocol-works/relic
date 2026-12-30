//! Endian-safe little-endian binary reader/writer primitives, IEEE CRC-32 & 64-bit FNV-1a
//! integrity checksums, and `.relicpack` header / TOC wire serialization.

use super::{
    BUNDLE_MAGIC, BUNDLE_VERSION, BundleEntry, BundleEntryKind, BundleError, MAX_BUNDLE_ENTRIES,
    MAX_BUNDLE_NAME_LEN,
};

/// Fixed byte size of the `.relicpack` file header (`64` bytes, cache-line aligned).
pub(super) const HEADER_LEN: usize = 64;

/// Byte offset inside the 64-byte header where `header_crc32` is stored (`[0..52]` is hashed).
const HEADER_CRC_OFFSET: usize = 52;

const FNV1A_64_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV1A_64_PRIME: u64 = 0x0000_0100_0000_01b3;

const CRC32_TABLE: [u32; 256] = {
    let mut table = [0_u32; 256];
    let mut n = 0;
    while n < 256 {
        let mut c = n as u32;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 {
                0xEDB8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
            k += 1;
        }
        table[n] = c;
        n += 1;
    }
    table
};

/// Computes the deterministic IEEE 802.3 CRC-32 checksum of `bytes`.
#[inline]
#[must_use]
pub fn crc32_checksum(bytes: &[u8]) -> u32 {
    let mut crc = u32::MAX;
    for &b in bytes {
        crc = CRC32_TABLE[usize::from((crc as u8) ^ b)] ^ (crc >> 8);
    }
    !crc
}

/// Computes the deterministic 64-bit FNV-1a hash of `bytes`.
#[inline]
#[must_use]
pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h = FNV1A_64_OFFSET;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(FNV1A_64_PRIME);
    }
    h
}

#[inline]
pub(super) const fn align_up_8(n: usize) -> Option<usize> {
    match n.checked_add(7) {
        Some(v) => Some(v & !7),
        None => None,
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct ParsedHeader {
    pub(super) flags: u32,
    pub(super) entry_count: u32,
    pub(super) total_bytes: u64,
    pub(super) toc_offset: u64,
    pub(super) toc_byte_len: u64,
    pub(super) toc_crc32: u32,
    pub(super) header_crc32: u32,
    pub(super) payload_fnv1a: u64,
}

pub(super) fn encode_header(h: &ParsedHeader) -> [u8; HEADER_LEN] {
    let mut out = [0_u8; HEADER_LEN];
    out[0..8].copy_from_slice(&BUNDLE_MAGIC);
    out[8..12].copy_from_slice(&BUNDLE_VERSION.to_le_bytes());
    out[12..16].copy_from_slice(&h.flags.to_le_bytes());
    out[16..20].copy_from_slice(&h.entry_count.to_le_bytes());
    out[20..24].copy_from_slice(&0_u32.to_le_bytes());
    out[24..32].copy_from_slice(&h.total_bytes.to_le_bytes());
    out[32..40].copy_from_slice(&h.toc_offset.to_le_bytes());
    out[40..48].copy_from_slice(&h.toc_byte_len.to_le_bytes());
    out[48..52].copy_from_slice(&h.toc_crc32.to_le_bytes());
    let header_crc = crc32_checksum(&out[..HEADER_CRC_OFFSET]);
    out[52..56].copy_from_slice(&header_crc.to_le_bytes());
    out[56..64].copy_from_slice(&h.payload_fnv1a.to_le_bytes());
    out
}

pub(super) fn decode_header(bytes: &[u8]) -> Result<ParsedHeader, BundleError> {
    let Some(hdr) = bytes.get(..HEADER_LEN) else {
        if let Some(prefix) = bytes.get(..BUNDLE_MAGIC.len())
            && prefix != BUNDLE_MAGIC
        {
            return Err(BundleError::InvalidMagic);
        }
        return Err(BundleError::UnexpectedEof);
    };
    if hdr[0..8] != BUNDLE_MAGIC {
        return Err(BundleError::InvalidMagic);
    }
    let mut r = ByteReader::new(hdr, BundleEntryKind::Scene);
    let _magic = r.read_exact(8)?;
    let version = r.read_u32()?;
    if version != BUNDLE_VERSION {
        return Err(BundleError::UnsupportedVersion(version));
    }
    let flags = r.read_u32()?;
    let entry_count = r.read_u32()?;
    let reserved = r.read_u32()?;
    let total_bytes = r.read_u64()?;
    let toc_offset = r.read_u64()?;
    let toc_byte_len = r.read_u64()?;
    let toc_crc32 = r.read_u32()?;
    let header_crc32 = r.read_u32()?;
    let payload_fnv1a = r.read_u64()?;

    let actual_header_crc = crc32_checksum(&hdr[..HEADER_CRC_OFFSET]);
    if header_crc32 != actual_header_crc {
        return Err(BundleError::HeaderChecksumMismatch {
            expected: header_crc32,
            actual: actual_header_crc,
        });
    }
    if reserved != 0 {
        return Err(BundleError::InvalidToc(format!(
            "non-zero reserved header field ({reserved:#x})"
        )));
    }
    if (entry_count as usize) > MAX_BUNDLE_ENTRIES {
        return Err(BundleError::InvalidToc(format!(
            "entry_count {entry_count} exceeds limit {MAX_BUNDLE_ENTRIES}"
        )));
    }
    if total_bytes != bytes.len() as u64 {
        if (bytes.len() as u64) < total_bytes {
            return Err(BundleError::UnexpectedEof);
        }
        return Err(BundleError::InvalidToc(format!(
            "buffer length {} does not match header total_bytes {total_bytes}",
            bytes.len()
        )));
    }
    if toc_offset < HEADER_LEN as u64 {
        return Err(BundleError::InvalidToc(format!(
            "toc_offset {toc_offset} overlaps 64-byte header"
        )));
    }
    let Some(toc_end) = toc_offset.checked_add(toc_byte_len) else {
        return Err(BundleError::InvalidToc("toc range overflow".into()));
    };
    if toc_end != total_bytes {
        return Err(BundleError::InvalidToc(format!(
            "toc range {toc_offset}..{toc_end} must end at total_bytes {total_bytes}"
        )));
    }

    Ok(ParsedHeader {
        flags,
        entry_count,
        total_bytes,
        toc_offset,
        toc_byte_len,
        toc_crc32,
        header_crc32,
        payload_fnv1a,
    })
}

pub(super) fn encode_toc(entries: &[BundleEntry]) -> Result<Vec<u8>, BundleError> {
    if entries.len() > MAX_BUNDLE_ENTRIES {
        return Err(BundleError::InvalidInput(format!(
            "entry count {} exceeds limit {MAX_BUNDLE_ENTRIES}",
            entries.len()
        )));
    }
    let mut w = ByteWriter::with_capacity(entries.len() * 36);
    for e in entries {
        if e.name.len() > MAX_BUNDLE_NAME_LEN {
            return Err(BundleError::InvalidInput(format!(
                "entry name '{}' length {} exceeds {MAX_BUNDLE_NAME_LEN} bytes",
                e.name,
                e.name.len()
            )));
        }
        w.write_u8(e.kind as u8);
        w.write_u8(e.flags);
        w.write_u16(e.name.len() as u16);
        w.write_u32(e.crc32);
        w.write_u64(e.offset);
        w.write_u64(e.byte_len);
        w.write_bytes(e.name.as_bytes());
    }
    Ok(w.into_inner())
}

pub(super) fn decode_toc(
    toc_bytes: &[u8],
    entry_count: u32,
    payload_end: u64,
) -> Result<Vec<BundleEntry>, BundleError> {
    let count = entry_count as usize;
    // Minimum TOC record size is 24 bytes (empty name).
    let Some(min_bytes) = count.checked_mul(24) else {
        return Err(BundleError::InvalidToc("entry_count overflow".into()));
    };
    if toc_bytes.len() < min_bytes {
        return Err(BundleError::InvalidToc(
            "TOC slice smaller than minimum entry records".into(),
        ));
    }

    let mut entries = Vec::with_capacity(count);
    let mut cursor = 0_usize;
    for idx in 0..count {
        let Some(fixed) = toc_bytes.get(cursor..cursor + 24) else {
            return Err(BundleError::InvalidToc(format!(
                "truncated TOC fixed record at entry {idx}"
            )));
        };
        cursor += 24;
        let Some(kind) = BundleEntryKind::from_u8(fixed[0]) else {
            return Err(BundleError::InvalidToc(format!(
                "unknown entry kind tag {} at entry {idx}",
                fixed[0]
            )));
        };
        let flags = fixed[1];
        let name_len = u16::from_le_bytes([fixed[2], fixed[3]]) as usize;
        if name_len > MAX_BUNDLE_NAME_LEN {
            return Err(BundleError::InvalidToc(format!(
                "entry {idx} name length {name_len} exceeds {MAX_BUNDLE_NAME_LEN}"
            )));
        }
        let crc32 = u32::from_le_bytes([fixed[4], fixed[5], fixed[6], fixed[7]]);
        let offset = u64::from_le_bytes([
            fixed[8], fixed[9], fixed[10], fixed[11], fixed[12], fixed[13], fixed[14], fixed[15],
        ]);
        let byte_len = u64::from_le_bytes([
            fixed[16], fixed[17], fixed[18], fixed[19], fixed[20], fixed[21], fixed[22], fixed[23],
        ]);
        let Some(name_slice) = toc_bytes.get(cursor..cursor + name_len) else {
            return Err(BundleError::InvalidToc(format!(
                "truncated TOC entry name at entry {idx}"
            )));
        };
        cursor += name_len;
        let Ok(name_str) = std::str::from_utf8(name_slice) else {
            return Err(BundleError::InvalidToc(format!(
                "non-UTF-8 entry name at entry {idx}"
            )));
        };
        if offset < HEADER_LEN as u64 || !offset.is_multiple_of(8) {
            return Err(BundleError::InvalidToc(format!(
                "entry '{name_str}' offset {offset} is invalid or unaligned"
            )));
        }
        let Some(end) = offset.checked_add(byte_len) else {
            return Err(BundleError::InvalidToc(format!(
                "entry '{name_str}' payload range overflow"
            )));
        };
        if end > payload_end {
            return Err(BundleError::InvalidToc(format!(
                "entry '{name_str}' range {offset}..{end} exceeds payload end {payload_end}"
            )));
        }
        entries.push(BundleEntry {
            name: name_str.to_owned(),
            kind,
            flags,
            offset,
            byte_len,
            crc32,
        });
    }
    if cursor != toc_bytes.len() {
        return Err(BundleError::InvalidToc(format!(
            "TOC trailing bytes ({} unread)",
            toc_bytes.len() - cursor
        )));
    }
    Ok(entries)
}

/// Little-endian byte buffer builder.
pub(super) struct ByteWriter {
    buf: Vec<u8>,
}

impl ByteWriter {
    #[inline]
    pub(super) fn with_capacity(cap: usize) -> Self {
        Self {
            buf: Vec::with_capacity(cap),
        }
    }

    #[inline]
    pub(super) fn into_inner(self) -> Vec<u8> {
        self.buf
    }

    #[inline]
    pub(super) fn write_u8(&mut self, v: u8) {
        self.buf.push(v);
    }

    #[inline]
    pub(super) fn write_bool(&mut self, v: bool) {
        self.buf.push(u8::from(v));
    }

    #[inline]
    pub(super) fn write_u16(&mut self, v: u16) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    pub(super) fn write_i16(&mut self, v: i16) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    pub(super) fn write_u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    pub(super) fn write_u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    pub(super) fn write_f32(&mut self, v: f32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    pub(super) fn write_f32_2(&mut self, v: [f32; 2]) {
        self.write_f32(v[0]);
        self.write_f32(v[1]);
    }

    #[inline]
    pub(super) fn write_f32_3(&mut self, v: [f32; 3]) {
        self.write_f32(v[0]);
        self.write_f32(v[1]);
        self.write_f32(v[2]);
    }

    #[inline]
    pub(super) fn write_f32_4(&mut self, v: [f32; 4]) {
        self.write_f32(v[0]);
        self.write_f32(v[1]);
        self.write_f32(v[2]);
        self.write_f32(v[3]);
    }

    #[inline]
    pub(super) fn write_opt_u32(&mut self, v: Option<u32>) {
        self.write_u32(v.unwrap_or(u32::MAX));
    }

    #[inline]
    pub(super) fn write_bytes(&mut self, bytes: &[u8]) {
        self.buf.extend_from_slice(bytes);
    }

    pub(super) fn write_str(&mut self, s: &str) -> Result<(), BundleError> {
        if s.len() > MAX_BUNDLE_NAME_LEN {
            return Err(BundleError::InvalidInput(format!(
                "string length {} exceeds {MAX_BUNDLE_NAME_LEN}",
                s.len()
            )));
        }
        self.write_u16(s.len() as u16);
        self.write_bytes(s.as_bytes());
        Ok(())
    }
}

/// Bounds-checked, panic-free little-endian cursor over a section payload slice.
pub(super) struct ByteReader<'a> {
    buf: &'a [u8],
    pos: usize,
    kind: BundleEntryKind,
}

impl<'a> ByteReader<'a> {
    #[inline]
    pub(super) const fn new(buf: &'a [u8], kind: BundleEntryKind) -> Self {
        Self { buf, pos: 0, kind }
    }

    #[inline]
    pub(super) const fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    pub(super) fn corrupt(&self, detail: impl Into<String>) -> BundleError {
        BundleError::CorruptPayload {
            kind: self.kind,
            detail: detail.into(),
        }
    }

    /// Ensures at least `count * item_wire_bytes` remain before allocating `Vec::with_capacity`,
    /// defeating OOM bombs from corrupt element-count headers.
    #[inline]
    pub(super) fn ensure_items(
        &self,
        count: usize,
        item_wire_bytes: usize,
    ) -> Result<(), BundleError> {
        let Some(needed) = count.checked_mul(item_wire_bytes) else {
            return Err(self.corrupt("item byte count overflow"));
        };
        if self.remaining() < needed {
            return Err(BundleError::UnexpectedEof);
        }
        Ok(())
    }

    #[inline]
    pub(super) fn finish(&self) -> Result<(), BundleError> {
        if self.pos != self.buf.len() {
            return Err(self.corrupt(format!("{} trailing unread bytes", self.remaining())));
        }
        Ok(())
    }

    #[inline]
    pub(super) fn read_exact(&mut self, len: usize) -> Result<&'a [u8], BundleError> {
        let Some(end) = self.pos.checked_add(len) else {
            return Err(BundleError::UnexpectedEof);
        };
        let Some(slice) = self.buf.get(self.pos..end) else {
            return Err(BundleError::UnexpectedEof);
        };
        self.pos = end;
        Ok(slice)
    }

    #[inline]
    pub(super) fn read_u8(&mut self) -> Result<u8, BundleError> {
        let b = self.read_exact(1)?;
        Ok(b[0])
    }

    #[inline]
    pub(super) fn read_bool(&mut self) -> Result<bool, BundleError> {
        match self.read_u8()? {
            0 => Ok(false),
            1 => Ok(true),
            other => Err(self.corrupt(format!("invalid boolean byte {other}"))),
        }
    }

    #[inline]
    pub(super) fn read_u16(&mut self) -> Result<u16, BundleError> {
        let b = self.read_exact(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    #[inline]
    pub(super) fn read_i16(&mut self) -> Result<i16, BundleError> {
        let b = self.read_exact(2)?;
        Ok(i16::from_le_bytes([b[0], b[1]]))
    }

    #[inline]
    pub(super) fn read_u32(&mut self) -> Result<u32, BundleError> {
        let b = self.read_exact(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    #[inline]
    pub(super) fn read_opt_u32(&mut self) -> Result<Option<u32>, BundleError> {
        let raw = self.read_u32()?;
        Ok((raw != u32::MAX).then_some(raw))
    }

    #[inline]
    pub(super) fn read_u64(&mut self) -> Result<u64, BundleError> {
        let b = self.read_exact(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    #[inline]
    pub(super) fn read_f32(&mut self) -> Result<f32, BundleError> {
        let b = self.read_exact(4)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    #[inline]
    pub(super) fn read_finite_f32(&mut self) -> Result<f32, BundleError> {
        let v = self.read_f32()?;
        if !v.is_finite() {
            return Err(self.corrupt("expected finite f32"));
        }
        Ok(v)
    }

    #[inline]
    pub(super) fn read_f32_2(&mut self) -> Result<[f32; 2], BundleError> {
        Ok([self.read_f32()?, self.read_f32()?])
    }

    #[inline]
    pub(super) fn read_f32_3(&mut self) -> Result<[f32; 3], BundleError> {
        Ok([self.read_f32()?, self.read_f32()?, self.read_f32()?])
    }

    #[inline]
    pub(super) fn read_f32_4(&mut self) -> Result<[f32; 4], BundleError> {
        Ok([
            self.read_f32()?,
            self.read_f32()?,
            self.read_f32()?,
            self.read_f32()?,
        ])
    }

    pub(super) fn read_str(&mut self) -> Result<String, BundleError> {
        let len = self.read_u16()? as usize;
        if len > MAX_BUNDLE_NAME_LEN {
            return Err(self.corrupt(format!("string length {len} exceeds {MAX_BUNDLE_NAME_LEN}")));
        }
        let raw = self.read_exact(len)?;
        std::str::from_utf8(raw)
            .map(str::to_owned)
            .map_err(|_| self.corrupt("invalid UTF-8 string"))
    }
}
