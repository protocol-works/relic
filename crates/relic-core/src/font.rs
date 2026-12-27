//! Dependency-free TrueType outline fonts ([`Font`], [`GlyphOutline`]): the vector source for
//! extruded 3D text ([`crate::TextGeometry`]) and signed-distance-field labels
//! ([`crate::SdfFontAtlas`]).
//!
//! The parser reads `.ttf` files (and the first face of a `.ttc` collection) with quadratic
//! `glyf` outlines — simple and composite glyphs, Unicode `cmap` formats 0, 4, 6 and 12,
//! horizontal metrics, and legacy `kern` pair kerning. OpenType fonts with PostScript (`CFF`)
//! outlines and compressed `WOFF` containers are reported as
//! [`FontError::UnsupportedOutlines`]. Hinting, variable-font axes, and `GSUB` / `GPOS` shaping
//! are out of scope: glyphs map one-to-one from `char`s. A composite component placed by point
//! matching sits at its parent's origin, and the "scaled component offset" flag is ignored.
//!
//! # Untrusted fonts
//!
//! Every read is bounds-checked and every table loop is budgeted, so truncated or hostile bytes
//! return a [`FontError`] (or decode to an empty glyph) rather than panicking or spinning. One
//! glyph is limited to 8 192 points, 1 024 contours, and 512 components, twice to four times
//! what the largest glyphs of common typefaces need; a glyph beyond that is rejected
//! ([`Font::try_outline`]) and draws nothing.
//!
//! Those limits bound what is decoded, not how long a decoded glyph takes to mesh: the
//! triangulator does not bound its work on an outline that crosses or touches itself (see
//! [`triangulate_polygon`](crate::shape::triangulate_polygon)). In a release build at default
//! options, a glyph at the limits whose contours cross at random meshes in about half a second
//! and one drawn as a tightly wound spiral in about five (up to two minutes when its points
//! are curve controls and it is meshed flat). One made of 2 048 squares joined corner to
//! corner takes half a minute, and a zig-zag that crosses itself along its whole length about
//! six minutes. Build text from fonts you do not control off the frame loop, and under a time
//! limit of your own if they may be hostile.
//!
//! All metrics and outline coordinates are normalized to the em square (`1.0` = one em), with
//! `+Y` up and the baseline at `y = 0`.
//!
//! ```no_run
//! use relic_core::{Font, load_font_from_path};
//!
//! let font: Font = load_font_from_path("assets/fonts/Display-Bold.ttf")?;
//! let glyph = font.glyph_id('R');
//! let shapes = font.outline(glyph).shapes(1.0);
//! println!("'R' advances {} em and has {} solid region(s)", font.advance(glyph), shapes.len());
//! # Ok::<(), relic_core::FontError>(())
//! ```

mod glyf;
mod reader;
mod tables;

use std::fmt;
use std::path::Path;
use std::sync::Arc;

use glam::Vec2;

use crate::shape::{FillRule, Path2D, Shape2D};
use reader::{Reader, offset};

/// Index of a glyph within one [`Font`] (see [`Font::glyph_id`]).
///
/// Ids are private to their font: the same id names an unrelated glyph in any other font.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GlyphId(pub u16);

impl GlyphId {
    /// The font's "missing glyph" box, which every unmapped character falls back to.
    pub const NOTDEF: Self = Self(0);

    /// The id as a table index.
    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

impl From<u16> for GlyphId {
    fn from(id: u16) -> Self {
        Self(id)
    }
}

/// Errors raised while loading or parsing a font.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FontError {
    /// File read failure.
    Io(String),
    /// The data ends before a table or record it declares.
    Truncated,
    /// Not an `sfnt` font container (unknown leading tag).
    InvalidMagic,
    /// A valid font container whose outlines are not TrueType `glyf` quadratics (for example
    /// OpenType `CFF` or compressed `WOFF`); the payload names what was found.
    UnsupportedOutlines(&'static str),
    /// A table required for outline text is absent.
    MissingTable(&'static str),
    /// A table violates the format in a way that prevents parsing.
    Malformed(&'static str),
}

impl fmt::Display for FontError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "font I/O error: {err}"),
            Self::Truncated => write!(f, "font data is truncated"),
            Self::InvalidMagic => write!(f, "not a TrueType font (unrecognized header)"),
            Self::UnsupportedOutlines(kind) => {
                write!(
                    f,
                    "unsupported font outlines: {kind} (TrueType glyf required)"
                )
            }
            Self::MissingTable(table) => write!(f, "font is missing the required {table} table"),
            Self::Malformed(reason) => write!(f, "malformed font: {reason}"),
        }
    }
}

impl std::error::Error for FontError {}

/// One control point of a quadratic TrueType contour, in em units.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GlyphPoint {
    /// Position relative to the glyph origin on the baseline.
    pub point: Vec2,
    /// `true` for a point on the outline, `false` for a quadratic Bézier control point.
    pub on_curve: bool,
}

/// The closed quadratic contours of one glyph, in em units.
///
/// Contours follow the TrueType convention: consecutive off-curve points imply an on-curve point
/// at their midpoint, and every contour closes back to its start.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GlyphOutline {
    contours: Vec<Vec<GlyphPoint>>,
}

impl GlyphOutline {
    /// Wraps raw contours (each a closed loop of on- and off-curve points).
    pub fn new(contours: Vec<Vec<GlyphPoint>>) -> Self {
        Self { contours }
    }

    /// The raw contours.
    #[inline]
    pub fn contours(&self) -> &[Vec<GlyphPoint>] {
        &self.contours
    }

    /// Whether the glyph draws nothing (a space, or a glyph missing from the font).
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.contours.is_empty()
    }

    /// Axis-aligned `(min, max)` corners of the control polygon (`None` when empty).
    pub fn bounds(&self) -> Option<(Vec2, Vec2)> {
        let mut points = self.contours.iter().flatten().map(|p| p.point);
        let first = points.next()?;
        Some(points.fold((first, first), |(lo, hi), p| (lo.min(p), hi.max(p))))
    }

    /// Converts every contour into a closed [`Path2D`] of lines and quadratic Béziers, scaled by
    /// `scale` (the glyph height in world units for a one-em-tall font).
    pub fn paths(&self, scale: f32) -> Vec<Path2D> {
        self.contours
            .iter()
            .filter_map(|contour| contour_path(contour, scale))
            .collect()
    }

    /// Groups the contours into filled [`Shape2D`]s — outer outlines with their counters as
    /// holes — scaled by `scale`.
    ///
    /// Contours are grouped by winding direction ([`FillRule::NonZero`]), so separate strokes
    /// that overlap, as in many variable fonts, each stay solid. A single contour that crosses
    /// itself is not resolved and may triangulate with small defects at the crossing.
    pub fn shapes(&self, scale: f32) -> Vec<Shape2D> {
        Shape2D::from_contours(self.paths(scale), FillRule::NonZero)
    }
}

/// Converts one TrueType contour into a closed path, inserting the implied on-curve midpoints.
fn contour_path(contour: &[GlyphPoint], scale: f32) -> Option<Path2D> {
    let (&first, &last) = (contour.first()?, contour.last()?);
    if contour.len() < 2 {
        return None;
    }
    // Start on a real on-curve point when one exists, else on an implied midpoint.
    let (start, skip_first) = if first.on_curve {
        (first.point, true)
    } else if last.on_curve {
        (last.point, false)
    } else {
        ((first.point + last.point) * 0.5, false)
    };
    let mut path = Path2D::new().move_to(start * scale);
    let mut control: Option<Vec2> = None;
    for p in contour.iter().skip(usize::from(skip_first)) {
        match (p.on_curve, control) {
            (true, Some(c)) => {
                path = path.quadratic_to(c * scale, p.point * scale);
                control = None;
            }
            (true, None) => path = path.line_to(p.point * scale),
            (false, Some(c)) => {
                path = path.quadratic_to(c * scale, (c + p.point) * 0.5 * scale);
                control = Some(p.point);
            }
            (false, None) => control = Some(p.point),
        }
    }
    path = match control {
        Some(c) => path.quadratic_to(c * scale, start * scale),
        None => path.close(),
    };
    Some(path)
}

/// A parsed TrueType font face.
///
/// Cloning is cheap: the font bytes and parsed tables are shared. Two fonts are equal when they
/// were parsed from the same bytes.
#[derive(Clone)]
pub struct Font {
    data: Arc<[u8]>,
    glyf: usize,
    /// `glyph_count + 1` byte offsets into `glyf`.
    loca: Arc<[u32]>,
    units_per_em: u16,
    ascent: f32,
    descent: f32,
    line_gap: f32,
    advances: Arc<[u16]>,
    cmap: Arc<[(u32, u16)]>,
    kerning: Arc<[(u32, i16)]>,
}

impl PartialEq for Font {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.data, &other.data) || self.data == other.data
    }
}

impl fmt::Debug for Font {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Font")
            .field("bytes", &self.data.len())
            .field("glyphs", &self.glyph_count())
            .field("units_per_em", &self.units_per_em)
            .field("mapped_chars", &self.cmap.len())
            .field("kerning_pairs", &self.kerning.len())
            .finish()
    }
}

fn resolve_sfnt_directory(r: Reader<'_>) -> Result<usize, FontError> {
    match &r.tag(0)? {
        [0, 1, 0, 0] | b"true" => Ok(0),
        b"ttcf" => {
            if r.u32(8)? == 0 {
                return Err(FontError::Malformed("font collection contains no faces"));
            }
            let face = r.u32(12)? as usize;
            match &r.tag(face)? {
                [0, 1, 0, 0] | b"true" => Ok(face),
                b"OTTO" => Err(FontError::UnsupportedOutlines("OpenType CFF")),
                _ => Err(FontError::InvalidMagic),
            }
        }
        b"OTTO" => Err(FontError::UnsupportedOutlines("OpenType CFF")),
        b"wOFF" | b"wOF2" => Err(FontError::UnsupportedOutlines("compressed WOFF")),
        _ => Err(FontError::InvalidMagic),
    }
}

struct SfntDirectory<'a> {
    r: Reader<'a>,
    offset: usize,
}

impl<'a> SfntDirectory<'a> {
    fn find(&self, tag: &[u8; 4]) -> Result<Option<usize>, FontError> {
        let tables = usize::from(self.r.u16(offset(self.offset, 4)?)?);
        for i in 0..tables {
            let record = offset(self.offset, 12 + i * 16)?;
            if &self.r.tag(record)? == tag {
                let start = self.r.u32(record + 8)? as usize;
                return if start < self.r.len() {
                    Ok(Some(start))
                } else {
                    Err(FontError::Truncated)
                };
            }
        }
        Ok(None)
    }

    fn require(&self, tag: &[u8; 4], name: &'static str) -> Result<usize, FontError> {
        self.find(tag)?.ok_or(FontError::MissingTable(name))
    }
}

fn parse_head_table(r: Reader<'_>, head: usize) -> Result<(u16, bool), FontError> {
    let units_per_em = r.u16(head + 18)?;
    if units_per_em == 0 {
        return Err(FontError::Malformed("head declares zero units per em"));
    }
    let long_loca = match r.i16(head + 50)? {
        0 => false,
        1 => true,
        _ => return Err(FontError::Malformed("head declares an unknown loca format")),
    };
    Ok((units_per_em, long_loca))
}

fn parse_loca_table(
    r: Reader<'_>,
    loca_table: usize,
    glyph_count: u16,
    long_loca: bool,
) -> Result<Vec<u32>, FontError> {
    let entries = usize::from(glyph_count) + 1;
    let mut loca = Vec::with_capacity(entries);
    for i in 0..entries {
        loca.push(if long_loca {
            r.u32(offset(loca_table, i * 4)?)?
        } else {
            u32::from(r.u16(offset(loca_table, i * 2)?)?) * 2
        });
    }
    Ok(loca)
}

impl Font {
    /// Parses a TrueType font (or the first face of a TrueType collection) from memory.
    pub fn from_bytes(data: impl Into<Arc<[u8]>>) -> Result<Self, FontError> {
        let data: Arc<[u8]> = data.into();
        let r = Reader::new(&data);
        let dir = SfntDirectory {
            r,
            offset: resolve_sfnt_directory(r)?,
        };

        let (units_per_em, long_loca) = parse_head_table(r, dir.require(b"head", "head")?)?;
        let glyph_count = r.u16(dir.require(b"maxp", "maxp")? + 4)?;
        if glyph_count == 0 {
            return Err(FontError::Malformed("maxp declares no glyphs"));
        }

        let hhea = dir.require(b"hhea", "hhea")?;
        let em = f32::from(units_per_em);
        let ascent = f32::from(r.i16(hhea + 4)?) / em;
        let descent = f32::from(r.i16(hhea + 6)?) / em;
        let line_gap = f32::from(r.i16(hhea + 8)?) / em;
        let metric_count = r.u16(hhea + 34)?;
        let advances =
            tables::parse_advances(r, dir.require(b"hmtx", "hmtx")?, metric_count, glyph_count)?;

        let Some(glyf) = dir.find(b"glyf")? else {
            return Err(
                if dir.find(b"CFF ")?.is_some() || dir.find(b"CFF2")?.is_some() {
                    FontError::UnsupportedOutlines("OpenType CFF")
                } else {
                    FontError::MissingTable("glyf")
                },
            );
        };
        let loca = parse_loca_table(r, dir.require(b"loca", "loca")?, glyph_count, long_loca)?;
        let cmap = tables::parse_cmap(r, dir.require(b"cmap", "cmap")?, glyph_count)?;
        // Kerning is optional polish: a missing, misplaced, or damaged table degrades to
        // "no kerning" instead of rejecting the font.
        let kerning = dir
            .find(b"kern")
            .ok()
            .flatten()
            .and_then(|kern| tables::parse_kerning(r, kern).ok())
            .unwrap_or_default();

        Ok(Self {
            data,
            glyf,
            loca: loca.into(),
            units_per_em,
            ascent,
            descent,
            line_gap,
            advances: advances.into(),
            cmap: cmap.into(),
            kerning: kerning.into(),
        })
    }

    /// Design units per em square (typically `1000` or `2048`).
    #[inline]
    pub fn units_per_em(&self) -> u16 {
        self.units_per_em
    }

    /// Number of glyphs in the font.
    #[inline]
    pub fn glyph_count(&self) -> usize {
        self.advances.len()
    }

    /// Distance from the baseline to the top of the line, in em units (positive).
    #[inline]
    pub fn ascent(&self) -> f32 {
        self.ascent
    }

    /// Distance from the baseline to the bottom of the line, in em units (negative).
    #[inline]
    pub fn descent(&self) -> f32 {
        self.descent
    }

    /// Extra spacing the font requests between lines, in em units.
    #[inline]
    pub fn line_gap(&self) -> f32 {
        self.line_gap
    }

    /// Baseline-to-baseline distance in em units (`ascent - descent + line_gap`).
    #[inline]
    pub fn line_height(&self) -> f32 {
        self.ascent - self.descent + self.line_gap
    }

    /// The glyph for `ch`, or [`GlyphId::NOTDEF`] (the font's "missing glyph" box) when it is
    /// not mapped.
    pub fn glyph_id(&self, ch: char) -> GlyphId {
        self.cmap
            .binary_search_by_key(&u32::from(ch), |&(code, _)| code)
            .map_or(GlyphId::NOTDEF, |i| GlyphId(self.cmap[i].1))
    }

    /// Whether the font maps `ch` to a glyph of its own.
    pub fn has_glyph(&self, ch: char) -> bool {
        self.glyph_id(ch) != GlyphId::NOTDEF
    }

    /// Every character the font maps, in ascending code-point order.
    pub fn chars(&self) -> impl Iterator<Item = char> + '_ {
        self.cmap
            .iter()
            .filter_map(|&(code, _)| char::from_u32(code))
    }

    /// Horizontal advance of `glyph` in em units (`0.0` for an out-of-range id).
    pub fn advance(&self, glyph: GlyphId) -> f32 {
        self.advances.get(glyph.index()).map_or(0.0, |&units| {
            f32::from(units) / f32::from(self.units_per_em)
        })
    }

    /// Kerning adjustment to add between `left` and `right`, in em units (usually negative;
    /// `0.0` when the font has no legacy `kern` pair for them).
    pub fn kerning(&self, left: GlyphId, right: GlyphId) -> f32 {
        let key = (u32::from(left.0) << 16) | u32::from(right.0);
        self.kerning
            .binary_search_by_key(&key, |&(pair, _)| pair)
            .map_or(0.0, |i| {
                f32::from(self.kerning[i].1) / f32::from(self.units_per_em)
            })
    }

    /// The outline of `glyph` in em units.
    ///
    /// Empty for whitespace, out-of-range ids, and glyphs the font cannot supply — one damaged
    /// glyph never prevents the rest of a string from rendering. Use [`Self::try_outline`] to
    /// tell a blank glyph from a rejected one.
    pub fn outline(&self, glyph: GlyphId) -> GlyphOutline {
        self.try_outline(glyph).unwrap_or_default()
    }

    /// The outline of `glyph` in em units, or why the font cannot supply it: its record fails
    /// validation or exceeds the per-glyph limits (see the module docs). Whitespace and
    /// out-of-range ids are `Ok` and empty.
    pub fn try_outline(&self, glyph: GlyphId) -> Result<GlyphOutline, FontError> {
        let mut contours = Vec::new();
        let mut budget = glyf::Budget::default();
        let transform = glyf::Transform::scale(1.0 / f32::from(self.units_per_em));
        glyf::append_glyph(self, glyph.0, transform, 0, &mut budget, &mut contours)?;
        Ok(GlyphOutline::new(contours))
    }

    /// Byte range of `glyph` inside the font data (`None` when empty or out of range).
    fn glyph_range(&self, glyph: u16) -> Option<(usize, usize)> {
        let index = usize::from(glyph);
        let start = *self.loca.get(index)? as usize;
        let end = *self.loca.get(index + 1)? as usize;
        (end > start).then_some((self.glyf.checked_add(start)?, self.glyf.checked_add(end)?))
    }
}

/// Reads and parses a TrueType font from disk.
pub fn load_font_from_path(path: impl AsRef<Path>) -> Result<Font, FontError> {
    let bytes = std::fs::read(path.as_ref()).map_err(|err| FontError::Io(err.to_string()))?;
    Font::from_bytes(bytes)
}

#[cfg(test)]
pub(crate) mod fixture_tests;
#[cfg(test)]
mod tests;
