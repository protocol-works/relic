//! Character map (`cmap`), horizontal metrics (`hmtx`), and legacy pair kerning (`kern`) tables.

use super::FontError;
use super::reader::{Reader, offset};

/// Upper bound on enumerated character mappings: every Unicode code point at most once.
const MAX_MAPPINGS: usize = 0x11_0000;

/// Upper bound on kerning pairs read across all subtables.
const MAX_KERNING_PAIRS: usize = 1 << 20;

struct CmapCollector {
    map: Vec<(u32, u16)>,
    glyph_count: u32,
    code_limit: u32,
    visits: usize,
}

impl CmapCollector {
    fn new(glyph_count: u16, mac_roman: bool) -> Self {
        Self {
            map: Vec::new(),
            glyph_count: u32::from(glyph_count),
            // Mac Roman agrees with Unicode only across ASCII.
            code_limit: if mac_roman { 0x80 } else { u32::MAX },
            // Well-formed tables visit each code point at most once; the budget stops hostile
            // ones (thousands of overlapping full-range segments) from spinning.
            visits: MAX_MAPPINGS,
        }
    }

    #[inline]
    fn push(&mut self, code: u32, glyph: u32) -> bool {
        if glyph != 0
            && glyph < self.glyph_count
            && code < self.code_limit
            && char::from_u32(code).is_some()
        {
            self.map.push((code, glyph as u16));
        }
        self.visits = self.visits.saturating_sub(1);
        self.visits > 0
    }
}

fn select_cmap_subtable(r: Reader<'_>, table: usize) -> Result<(usize, bool), FontError> {
    let subtables = r.u16(offset(table, 2)?)?;
    // Prefer full-repertoire Unicode tables over BMP-only ones, and any Unicode table over a
    // legacy Mac Roman one.
    let mut best: Option<(u8, usize, bool)> = None;
    for i in 0..usize::from(subtables) {
        let record = offset(table, 4 + i * 8)?;
        let platform = r.u16(record)?;
        let encoding = r.u16(record + 2)?;
        let subtable = offset(table, r.u32(record + 4)? as usize)?;
        let format = r.u16(subtable)?;
        let rank = match (platform, encoding, format) {
            (3, 10, 12) | (0, _, 12) => 4,
            (3, 1, 4) | (0, _, 4) => 3,
            (0, _, 6) | (3, 1, 6) => 2,
            (1, 0, 0 | 6) => 1,
            _ => 0,
        };
        if rank > 0 && best.is_none_or(|(r, _, _)| rank > r) {
            best = Some((rank, subtable, platform == 1));
        }
    }
    let (_, subtable, mac_roman) =
        best.ok_or(FontError::MissingTable("cmap (Unicode subtable)"))?;
    Ok((subtable, mac_roman))
}

fn parse_cmap_format0(
    r: Reader<'_>,
    subtable: usize,
    out: &mut CmapCollector,
) -> Result<(), FontError> {
    for code in 0..256_u32 {
        out.push(code, u32::from(r.u8(subtable + 6 + code as usize)?));
    }
    Ok(())
}

fn parse_cmap_format4(
    r: Reader<'_>,
    subtable: usize,
    out: &mut CmapCollector,
) -> Result<(), FontError> {
    let seg_count = usize::from(r.u16(subtable + 6)? / 2);
    let ends = subtable + 14;
    let starts = ends + seg_count * 2 + 2;
    let deltas = starts + seg_count * 2;
    let range_offsets = deltas + seg_count * 2;
    for seg in 0..seg_count {
        let end = r.u16(ends + seg * 2)?;
        let start = r.u16(starts + seg * 2)?;
        let delta = r.u16(deltas + seg * 2)?;
        let range_offset_at = range_offsets + seg * 2;
        let range_offset = usize::from(r.u16(range_offset_at)?);
        if start > end {
            continue;
        }
        for code in start..=end {
            if code == 0xFFFF {
                break;
            }
            let glyph = if range_offset == 0 {
                code.wrapping_add(delta)
            } else {
                let at = range_offset_at + range_offset + usize::from(code - start) * 2;
                match r.u16(at)? {
                    0 => 0,
                    raw => raw.wrapping_add(delta),
                }
            };
            if !out.push(u32::from(code), u32::from(glyph)) {
                return Ok(());
            }
        }
    }
    Ok(())
}

fn parse_cmap_format6(
    r: Reader<'_>,
    subtable: usize,
    out: &mut CmapCollector,
) -> Result<(), FontError> {
    let first = u32::from(r.u16(subtable + 6)?);
    let count = u32::from(r.u16(subtable + 8)?);
    for i in 0..count {
        out.push(first + i, u32::from(r.u16(subtable + 10 + i as usize * 2)?));
    }
    Ok(())
}

fn parse_cmap_format12(
    r: Reader<'_>,
    subtable: usize,
    out: &mut CmapCollector,
) -> Result<(), FontError> {
    let groups = r.u32(subtable + 12)? as usize;
    for group in 0..groups {
        let record = offset(subtable, 16 + group.saturating_mul(12))?;
        let start = r.u32(record)?;
        let end = r.u32(record + 4)?.min(0x10_FFFF);
        let first_glyph = r.u32(record + 8)?;
        if start > end {
            continue;
        }
        for code in start..=end {
            if !out.push(code, first_glyph.saturating_add(code - start)) {
                return Ok(());
            }
        }
    }
    Ok(())
}

/// Parses the best Unicode `cmap` subtable (or, failing that, the ASCII half of a Mac Roman one)
/// into `(code point, glyph id)` pairs sorted by code point. Mappings to glyph `0` (`.notdef`) or beyond `glyph_count` are dropped.
pub(super) fn parse_cmap(
    r: Reader<'_>,
    table: usize,
    glyph_count: u16,
) -> Result<Vec<(u32, u16)>, FontError> {
    let (subtable, mac_roman) = select_cmap_subtable(r, table)?;
    let mut out = CmapCollector::new(glyph_count, mac_roman);

    match r.u16(subtable)? {
        0 => parse_cmap_format0(r, subtable, &mut out)?,
        4 => parse_cmap_format4(r, subtable, &mut out)?,
        6 => parse_cmap_format6(r, subtable, &mut out)?,
        12 => parse_cmap_format12(r, subtable, &mut out)?,
        _ => return Err(FontError::MissingTable("cmap (Unicode subtable)")),
    }

    // Stable, so a code point mapped twice keeps its first mapping in table order.
    out.map.sort_by_key(|&(code, _)| code);
    out.map.dedup_by_key(|&mut (code, _)| code);
    Ok(out.map)
}

/// Parses `hmtx` into one advance width (font units) per glyph.
pub(super) fn parse_advances(
    r: Reader<'_>,
    table: usize,
    metric_count: u16,
    glyph_count: u16,
) -> Result<Vec<u16>, FontError> {
    if metric_count == 0 {
        return Err(FontError::Malformed("hhea declares no horizontal metrics"));
    }
    let mut advances = Vec::with_capacity(usize::from(glyph_count));
    let mut last = 0;
    for glyph in 0..glyph_count {
        if glyph < metric_count {
            last = r.u16(offset(table, usize::from(glyph) * 4)?)?;
        }
        // Glyphs past the last full record are monospaced at its advance.
        advances.push(last);
    }
    Ok(advances)
}

/// Parses every horizontal format-0 subtable of a version-0 `kern` table into
/// `(left << 16 | right, adjustment)` pairs sorted by key, summing the adjustments of a pair
/// that several subtables list. Unsupported subtables are skipped.
pub(super) fn parse_kerning(r: Reader<'_>, table: usize) -> Result<Vec<(u32, i16)>, FontError> {
    let mut pairs = Vec::new();
    if r.u16(table)? != 0 {
        // Apple's `kern` 1.0 layout is not supported.
        return Ok(pairs);
    }
    let subtables = r.u16(table + 2)?;
    let mut at = offset(table, 4)?;
    for _ in 0..subtables {
        let length = usize::from(r.u16(at + 2)?);
        let coverage = r.u16(at + 4)?;
        let format = coverage >> 8;
        let horizontal = coverage & 0x1 != 0;
        let special = coverage & 0x6 != 0; // minimum or cross-stream values
        if format == 0 && horizontal && !special {
            let count = usize::from(r.u16(at + 6)?).min(MAX_KERNING_PAIRS - pairs.len());
            for i in 0..count {
                let pair = offset(at, 14 + i * 6)?;
                let key = (u32::from(r.u16(pair)?) << 16) | u32::from(r.u16(pair + 2)?);
                pairs.push((key, r.i16(pair + 4)?));
            }
        }
        if length == 0 || pairs.len() >= MAX_KERNING_PAIRS {
            break;
        }
        at = offset(at, length)?;
        if at >= r.len() {
            break;
        }
    }
    // A pair listed by several subtables kerns by the sum of their adjustments.
    pairs.sort_by_key(|&(key, _)| key);
    pairs.dedup_by(|next, kept| {
        let same = next.0 == kept.0;
        if same {
            kept.1 = kept.1.saturating_add(next.1);
        }
        same
    });
    Ok(pairs)
}
