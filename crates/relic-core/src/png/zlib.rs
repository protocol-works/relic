//! Zero-dependency zlib (RFC 1950) / DEFLATE (RFC 1951) codec backing the PNG encoder and decoder.
//!
//! [`compress`] emits one fixed-Huffman block with greedy hash-chain LZ77 matching; [`decompress`]
//! inflates stored, fixed-Huffman, and dynamic-Huffman blocks with every read and back-reference
//! bounds-checked, so hostile input yields `None` rather than a panic or an unbounded allocation.

/// Base match lengths for DEFLATE length symbols `257..=285`.
const LENGTH_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
/// Extra bits following DEFLATE length symbols `257..=285`.
const LENGTH_EXTRA: [u32; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
/// Base match distances for DEFLATE distance symbols `0..=29`.
const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
/// Extra bits following DEFLATE distance symbols `0..=29`.
const DIST_EXTRA: [u32; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];

const WINDOW: usize = 1 << 15;
const WINDOW_MASK: usize = WINDOW - 1;
const HASH_SIZE: usize = 1 << 15;
const MIN_MATCH: usize = 3;
const MAX_MATCH: usize = 258;
/// Longest hash chain walked per position before settling for the best match found so far.
const MAX_CHAIN: usize = 48;
const NO_POSITION: usize = usize::MAX;

/// Adler-32 checksum (RFC 1950 §8.2) of `bytes`.
pub(super) fn adler32(bytes: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    // 5552 is the largest run whose sums cannot overflow `u32` before the modulo.
    for chunk in bytes.chunks(5552) {
        for &byte in chunk {
            a += u32::from(byte);
            b += a;
        }
        a %= 65521;
        b %= 65521;
    }
    (b << 16) | a
}

// ---------------------------------------------------------------------------
// Compression
// ---------------------------------------------------------------------------

struct BitWriter {
    out: Vec<u8>,
    acc: u64,
    bits: u32,
}

impl BitWriter {
    /// Appends the low `count` bits of `value`, least-significant bit first.
    fn put(&mut self, value: u32, count: u32) {
        self.acc |= u64::from(value) << self.bits;
        self.bits += count;
        while self.bits >= 8 {
            self.out.push(self.acc as u8);
            self.acc >>= 8;
            self.bits -= 8;
        }
    }

    /// Appends a `len`-bit Huffman `code`, most-significant bit first.
    fn put_code(&mut self, code: u32, len: u32) {
        self.put(code.reverse_bits() >> (32 - len), len);
    }

    /// Appends literal/length symbol `sym` using the fixed Huffman table (RFC 1951 §3.2.6).
    fn put_fixed_symbol(&mut self, sym: u32) {
        match sym {
            0..=143 => self.put_code(0x30 + sym, 8),
            144..=255 => self.put_code(0x190 + (sym - 144), 9),
            256..=279 => self.put_code(sym - 256, 7),
            _ => self.put_code(0xC0 + (sym - 280), 8),
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.bits > 0 {
            self.out.push(self.acc as u8);
        }
        self.out
    }
}

#[inline]
fn hash3(bytes: &[u8]) -> usize {
    ((usize::from(bytes[0]) << 10) ^ (usize::from(bytes[1]) << 5) ^ usize::from(bytes[2]))
        & (HASH_SIZE - 1)
}

#[inline]
fn match_length(data: &[u8], earlier: usize, current: usize, limit: usize) -> usize {
    data[earlier..]
        .iter()
        .zip(&data[current..current + limit])
        .take_while(|(a, b)| a == b)
        .count()
}

/// Most recent position per 3-byte hash plus per-position links to earlier same-hash positions.
struct HashChains {
    head: Vec<usize>,
    prev: Vec<usize>,
}

impl HashChains {
    fn insert(&mut self, data: &[u8], pos: usize) {
        if pos + MIN_MATCH <= data.len() {
            let slot = hash3(&data[pos..]);
            self.prev[pos & WINDOW_MASK] = self.head[slot];
            self.head[slot] = pos;
        }
    }
}

/// Compresses `data` into a zlib stream (32 KiB window, one fixed-Huffman DEFLATE block).
pub(super) fn compress(data: &[u8]) -> Vec<u8> {
    let mut writer = BitWriter {
        out: Vec::with_capacity(data.len() / 2 + 16),
        acc: 0,
        bits: 0,
    };
    writer.out.extend_from_slice(&[0x78, 0x9C]);
    writer.put(1, 1); // BFINAL
    writer.put(1, 2); // BTYPE = fixed Huffman

    let mut chains = HashChains {
        head: vec![NO_POSITION; HASH_SIZE],
        prev: vec![NO_POSITION; WINDOW],
    };

    let mut pos = 0;
    while pos < data.len() {
        let limit = (data.len() - pos).min(MAX_MATCH);
        let (mut best_len, mut best_dist) = (0, 0);
        if limit >= MIN_MATCH {
            let mut candidate = chains.head[hash3(&data[pos..])];
            let mut chain = MAX_CHAIN;
            while candidate != NO_POSITION && pos - candidate <= WINDOW && chain > 0 {
                let len = match_length(data, candidate, pos, limit);
                if len > best_len {
                    best_len = len;
                    best_dist = pos - candidate;
                    if len == limit {
                        break;
                    }
                }
                candidate = chains.prev[candidate & WINDOW_MASK];
                chain -= 1;
            }
        }
        chains.insert(data, pos);
        if best_len >= MIN_MATCH {
            let len_idx = LENGTH_BASE.partition_point(|&b| usize::from(b) <= best_len) - 1;
            writer.put_fixed_symbol(257 + len_idx as u32);
            writer.put(
                (best_len - usize::from(LENGTH_BASE[len_idx])) as u32,
                LENGTH_EXTRA[len_idx],
            );
            let dist_idx = DIST_BASE.partition_point(|&b| usize::from(b) <= best_dist) - 1;
            writer.put_code(dist_idx as u32, 5);
            writer.put(
                (best_dist - usize::from(DIST_BASE[dist_idx])) as u32,
                DIST_EXTRA[dist_idx],
            );
            for skipped in pos + 1..pos + best_len {
                chains.insert(data, skipped);
            }
            pos += best_len;
        } else {
            writer.put_fixed_symbol(u32::from(data[pos]));
            pos += 1;
        }
    }
    writer.put_fixed_symbol(256);

    let mut out = writer.finish();
    out.extend_from_slice(&adler32(data).to_be_bytes());
    out
}

// ---------------------------------------------------------------------------
// Decompression
// ---------------------------------------------------------------------------

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    acc: u32,
    bits: u32,
}

impl BitReader<'_> {
    /// Reads `count <= 16` bits, least-significant bit first.
    fn bits(&mut self, count: u32) -> Option<u32> {
        while self.bits < count {
            let byte = *self.data.get(self.pos)?;
            self.pos += 1;
            self.acc |= u32::from(byte) << self.bits;
            self.bits += 8;
        }
        let value = self.acc & ((1u32 << count) - 1);
        self.acc >>= count;
        self.bits -= count;
        Some(value)
    }

    /// Discards the remaining bits of the current byte and returns the next `len` whole bytes.
    fn aligned_bytes(&mut self, len: usize) -> Option<&[u8]> {
        self.acc = 0;
        self.bits = 0;
        let bytes = self.data.get(self.pos..self.pos.checked_add(len)?)?;
        self.pos += len;
        Some(bytes)
    }
}

/// Canonical Huffman decoding table: per-length code counts plus symbols sorted by code.
struct Huffman {
    counts: [u16; 16],
    symbols: Vec<u16>,
}

impl Huffman {
    /// Builds a table from per-symbol code lengths (`<= 15`), rejecting over-subscribed codes.
    fn new(lengths: &[u8]) -> Option<Self> {
        let mut counts = [0u16; 16];
        for &len in lengths {
            *counts.get_mut(usize::from(len))? += 1;
        }
        counts[0] = 0;
        let mut remaining = 1i32;
        for &count in &counts[1..] {
            remaining = (remaining << 1) - i32::from(count);
            if remaining < 0 {
                return None;
            }
        }
        let mut offsets = [0u16; 16];
        for len in 1..15 {
            offsets[len + 1] = offsets[len] + counts[len];
        }
        let mut symbols = vec![0u16; lengths.len()];
        for (symbol, &len) in lengths.iter().enumerate() {
            if len != 0 {
                let slot = &mut offsets[usize::from(len)];
                symbols[usize::from(*slot)] = symbol as u16;
                *slot += 1;
            }
        }
        Some(Self { counts, symbols })
    }

    fn decode(&self, reader: &mut BitReader<'_>) -> Option<u16> {
        let (mut code, mut first, mut index) = (0i32, 0i32, 0i32);
        for &count in &self.counts[1..] {
            code |= reader.bits(1)? as i32;
            let count = i32::from(count);
            if code - count < first {
                return self.symbols.get((index + code - first) as usize).copied();
            }
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        None
    }
}

fn fixed_tables() -> Option<(Huffman, Huffman)> {
    let mut lengths = [8u8; 288];
    lengths[144..256].fill(9);
    lengths[256..280].fill(7);
    Some((Huffman::new(&lengths)?, Huffman::new(&[5u8; 30])?))
}

fn dynamic_tables(reader: &mut BitReader<'_>) -> Option<(Huffman, Huffman)> {
    const ORDER: [usize; 19] = [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ];
    let literal_count = reader.bits(5)? as usize + 257;
    let distance_count = reader.bits(5)? as usize + 1;
    let code_length_count = reader.bits(4)? as usize + 4;
    if literal_count > 286 || distance_count > 30 {
        return None;
    }
    let mut code_lengths = [0u8; 19];
    for &slot in &ORDER[..code_length_count] {
        code_lengths[slot] = reader.bits(3)? as u8;
    }
    let code_length_table = Huffman::new(&code_lengths)?;

    let total = literal_count + distance_count;
    let mut lengths = [0u8; 286 + 30];
    let mut filled = 0;
    while filled < total {
        let symbol = code_length_table.decode(reader)?;
        let (value, repeat) = match symbol {
            0..=15 => (symbol as u8, 1),
            16 => (
                *lengths.get(filled.checked_sub(1)?)?,
                3 + reader.bits(2)? as usize,
            ),
            17 => (0, 3 + reader.bits(3)? as usize),
            _ => (0, 11 + reader.bits(7)? as usize),
        };
        lengths.get_mut(filled..filled + repeat)?.fill(value);
        filled += repeat;
    }
    if filled != total || lengths[256] == 0 {
        return None;
    }
    Some((
        Huffman::new(&lengths[..literal_count])?,
        Huffman::new(&lengths[literal_count..total])?,
    ))
}

fn inflate_block(
    reader: &mut BitReader<'_>,
    out: &mut Vec<u8>,
    literals: &Huffman,
    distances: &Huffman,
    max_len: usize,
) -> Option<()> {
    loop {
        let symbol = literals.decode(reader)?;
        match symbol {
            0..=255 => out.push(symbol as u8),
            256 => return Some(()),
            _ => {
                let len_idx = usize::from(symbol - 257);
                let len = usize::from(*LENGTH_BASE.get(len_idx)?)
                    + reader.bits(*LENGTH_EXTRA.get(len_idx)?)? as usize;
                let dist_idx = usize::from(distances.decode(reader)?);
                let dist = usize::from(*DIST_BASE.get(dist_idx)?)
                    + reader.bits(*DIST_EXTRA.get(dist_idx)?)? as usize;
                let start = out.len().checked_sub(dist)?;
                if out.len() + len > max_len {
                    return None;
                }
                for offset in 0..len {
                    out.push(out[start + offset]);
                }
            }
        }
        if out.len() > max_len {
            return None;
        }
    }
}

/// Inflates a zlib stream, returning `None` for malformed input or output beyond `max_len` bytes.
///
/// The trailing Adler-32 checksum is not verified.
pub(super) fn decompress(zlib: &[u8], max_len: usize) -> Option<Vec<u8>> {
    let [cmf, flags, body @ ..] = zlib else {
        return None;
    };
    let header = (u16::from(*cmf) << 8) | u16::from(*flags);
    if cmf & 0x0F != 8 || !header.is_multiple_of(31) || flags & 0x20 != 0 {
        return None;
    }
    let mut reader = BitReader {
        data: body,
        pos: 0,
        acc: 0,
        bits: 0,
    };
    let mut out = Vec::with_capacity(max_len.min(1 << 24));
    loop {
        let is_final = reader.bits(1)? == 1;
        match reader.bits(2)? {
            0 => {
                let [l0, l1, n0, n1] = *reader.aligned_bytes(4)? else {
                    return None;
                };
                let len = u16::from_le_bytes([l0, l1]);
                if len != !u16::from_le_bytes([n0, n1]) || out.len() + usize::from(len) > max_len {
                    return None;
                }
                out.extend_from_slice(reader.aligned_bytes(usize::from(len))?);
            }
            1 => {
                let (literals, distances) = fixed_tables()?;
                inflate_block(&mut reader, &mut out, &literals, &distances, max_len)?;
            }
            2 => {
                let (literals, distances) = dynamic_tables(&mut reader)?;
                inflate_block(&mut reader, &mut out, &literals, &distances, max_len)?;
            }
            _ => return None,
        }
        if is_final {
            return Some(out);
        }
    }
}
