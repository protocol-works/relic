//! 3D typography: [`TextLayout`] positions the glyphs of a [`Font`] along baselines,
//! [`TextGeometry`] / [`text_mesh`] extrude their vector outlines into beveled solid lettering
//! (`THREE.TextGeometry` parity), and [`SdfFontAtlas`] / [`sdf_text_mesh`] bake
//! signed-distance-field label quads that stay crisp at any magnification.
//!
//! Text is laid out in the `XY` plane: the first line's baseline runs along `+X` from the
//! origin, later lines stack toward `-Y`, and extruded letters rise from `z = 0` toward `+Z`.
//!
//! ```no_run
//! use relic_core::{
//!     Bevel, Mesh, StandardMaterial, TextAlign, TextGeometry, TextOptions, load_font_from_path,
//! };
//!
//! let font = load_font_from_path("assets/fonts/Display-Bold.ttf")?;
//! let options = TextOptions::default()
//!     .with_size(0.8)
//!     .with_depth(0.25)
//!     .with_bevel(Bevel::new(0.02, 0.02))
//!     .with_align(TextAlign::Center);
//! let title = Mesh::new(
//!     TextGeometry::new("RELIC", &font, &options),
//!     StandardMaterial::gold(),
//! );
//! # let _ = title;
//! # Ok::<(), relic_core::FontError>(())
//! ```

mod sdf;

use std::collections::BTreeMap;
use std::sync::Arc;

use glam::Vec2;

use crate::extrude::{Bevel, ExtrudeOptions, extrude_mesh};
use crate::font::{Font, GlyphId};
use crate::geometry::{Geometry, MeshData, Vertex};
use crate::shape::{MAX_MESH_VERTICES, Shape2D, finish_mesh, shape_mesh};

pub use sdf::{SdfAtlasConfig, SdfFontAtlas, SdfGlyph, SdfTextGeometry, sdf_text_mesh};

/// Default chords per quadratic glyph curve: font outlines are already finely segmented, so they
/// need fewer than general shapes.
pub const DEFAULT_TEXT_CURVE_SEGMENTS: u32 = 6;

/// Width of a tab, in space advances.
const TAB_SPACES: f32 = 4.0;

/// Most points one glyph outline is flattened into before meshing. Glyphs with more than a
/// sixth of this many outline points (rare, densely drawn ones) get fewer chords per curve, so
/// the number of points a glyph hands to the triangulator is bounded whatever the font declares.
const MAX_GLYPH_CURVE_POINTS: usize = 1 << 14;

/// Horizontal placement of each line relative to the text origin.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum TextAlign {
    /// Lines start at `x = 0`.
    #[default]
    Left,
    /// Lines are centered on `x = 0`.
    Center,
    /// Lines end at `x = 0`.
    Right,
}

/// Layout and extrusion parameters for [`TextLayout`], [`TextGeometry`], and [`sdf_text_mesh`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TextOptions {
    /// Height of the font's em square in world units.
    pub size: f32,
    /// Extra space added after every glyph, in ems (negative tightens).
    pub letter_spacing: f32,
    /// Multiplier on the font's natural baseline-to-baseline distance.
    pub line_height: f32,
    /// Horizontal alignment of each line.
    pub align: TextAlign,
    /// Whether to apply the font's pair kerning.
    pub kerning: bool,
    /// Extrusion of the glyph outlines, in world units (ignored by SDF text). A `depth` of
    /// exactly `0.0` without a bevel produces flat, single-sided lettering facing `+Z`.
    pub extrude: ExtrudeOptions,
}

impl Default for TextOptions {
    /// One-unit-tall, left-aligned, kerned text extruded `0.2` units without a bevel.
    fn default() -> Self {
        Self {
            size: 1.0,
            letter_spacing: 0.0,
            line_height: 1.0,
            align: TextAlign::Left,
            kerning: true,
            extrude: ExtrudeOptions::default()
                .with_depth(0.2)
                .with_curve_segments(DEFAULT_TEXT_CURVE_SEGMENTS),
        }
    }
}

impl TextOptions {
    /// Sets the em height in world units.
    #[must_use]
    pub const fn with_size(mut self, size: f32) -> Self {
        self.size = size;
        self
    }

    /// Sets the extra per-glyph spacing in ems.
    #[must_use]
    pub const fn with_letter_spacing(mut self, letter_spacing: f32) -> Self {
        self.letter_spacing = letter_spacing;
        self
    }

    /// Sets the line-height multiplier.
    #[must_use]
    pub const fn with_line_height(mut self, line_height: f32) -> Self {
        self.line_height = line_height;
        self
    }

    /// Sets the horizontal alignment.
    #[must_use]
    pub const fn with_align(mut self, align: TextAlign) -> Self {
        self.align = align;
        self
    }

    /// Enables or disables pair kerning.
    #[must_use]
    pub const fn with_kerning(mut self, kerning: bool) -> Self {
        self.kerning = kerning;
        self
    }

    /// Sets the extrusion depth in world units (`0.0` for flat lettering).
    #[must_use]
    pub const fn with_depth(mut self, depth: f32) -> Self {
        self.extrude.depth = depth;
        self
    }

    /// Adds a beveled rim to every letter.
    #[must_use]
    pub const fn with_bevel(mut self, bevel: Bevel) -> Self {
        self.extrude.bevel = Some(bevel);
        self
    }

    /// Sets the chords per glyph curve.
    #[must_use]
    pub const fn with_curve_segments(mut self, curve_segments: u32) -> Self {
        self.extrude.curve_segments = curve_segments;
        self
    }

    /// Replaces every extrusion parameter at once.
    #[must_use]
    pub const fn with_extrude(mut self, extrude: ExtrudeOptions) -> Self {
        self.extrude = extrude;
        self
    }

    /// The em height actually used: positive and finite.
    fn em(&self) -> f32 {
        if self.size.is_finite() && self.size > 0.0 {
            self.size
        } else {
            1.0
        }
    }
}

/// One positioned glyph of a [`TextLayout`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LayoutGlyph {
    /// The source character.
    pub ch: char,
    /// Its glyph in the font ([`GlyphId::NOTDEF`] when the font does not map `ch`).
    pub glyph: GlyphId,
    /// Glyph origin on its baseline, in world units relative to the text origin.
    pub origin: Vec2,
    /// Zero-based line index.
    pub line: u32,
}

/// Glyph positions for a string, split into lines at `'\n'`: one entry per character, spaces
/// included. A tab advances the pen by four spaces without producing a glyph, and other control
/// characters (such as `'\r'`) are ignored.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TextLayout {
    glyphs: Vec<LayoutGlyph>,
    line_count: u32,
    min: Vec2,
    max: Vec2,
}

impl TextLayout {
    /// Lays out `text` with `font` metrics.
    pub fn new(text: &str, font: &Font, options: &TextOptions) -> Self {
        let size = options.em();
        // Non-finite spacing would poison every position after the first glyph.
        let finite_or =
            |value: f32, fallback: f32| if value.is_finite() { value } else { fallback };
        let line_advance = font.line_height() * size * finite_or(options.line_height, 1.0);
        let spacing = finite_or(options.letter_spacing, 0.0) * size;

        let mut glyphs = Vec::with_capacity(text.len());
        let mut line_count = 0_u32;
        let (mut min_x, mut max_x) = (f32::INFINITY, f32::NEG_INFINITY);
        for (line, content) in text.split('\n').enumerate() {
            let line = line as u32;
            line_count = line + 1;
            let first = glyphs.len();
            let baseline = -(line as f32) * line_advance;
            let mut pen = 0.0_f32;
            let mut width = 0.0_f32;
            let mut previous: Option<GlyphId> = None;
            for ch in content.chars() {
                if ch == '\t' {
                    pen += font.advance(font.glyph_id(' ')) * size * TAB_SPACES + spacing;
                    previous = None;
                    continue;
                }
                if ch.is_control() {
                    continue;
                }
                let glyph = font.glyph_id(ch);
                if let Some(left) = previous.filter(|_| options.kerning) {
                    pen += font.kerning(left, glyph) * size;
                }
                glyphs.push(LayoutGlyph {
                    ch,
                    glyph,
                    origin: Vec2::new(pen, baseline),
                    line,
                });
                pen += font.advance(glyph) * size;
                // Letter spacing separates glyphs; it does not pad the end of the line.
                width = pen;
                pen += spacing;
                previous = Some(glyph);
            }
            let shift = match options.align {
                TextAlign::Left => 0.0,
                TextAlign::Center => -width * 0.5,
                TextAlign::Right => -width,
            };
            for glyph in &mut glyphs[first..] {
                glyph.origin.x += shift;
            }
            min_x = min_x.min(shift);
            max_x = max_x.max(shift + width);
        }

        let bottom = -(line_count.saturating_sub(1) as f32) * line_advance + font.descent() * size;
        Self {
            glyphs,
            line_count,
            min: Vec2::new(min_x.min(max_x), bottom),
            max: Vec2::new(max_x.max(min_x), font.ascent() * size),
        }
    }

    /// Every positioned glyph in reading order.
    #[inline]
    pub fn glyphs(&self) -> &[LayoutGlyph] {
        &self.glyphs
    }

    /// Number of lines (at least `1`, even for empty text).
    #[inline]
    pub fn line_count(&self) -> u32 {
        self.line_count
    }

    /// `(min, max)` corners of the typographic box: the widest line horizontally, and the first
    /// line's ascent down to the last line's descent vertically.
    #[inline]
    pub fn bounds(&self) -> (Vec2, Vec2) {
        (self.min, self.max)
    }

    /// Width of the widest line in world units.
    #[inline]
    pub fn width(&self) -> f32 {
        self.max.x - self.min.x
    }

    /// Height from the first line's ascent to the last line's descent in world units.
    #[inline]
    pub fn height(&self) -> f32 {
        self.max.y - self.min.y
    }

    /// Center of [`Self::bounds`]; subtract it from a mesh's position to center the text.
    #[inline]
    pub fn center(&self) -> Vec2 {
        (self.min + self.max) * 0.5
    }
}

/// One letter of a string as its own geometry, for per-letter transforms and animation.
#[derive(Clone, Debug)]
pub struct TextGlyph {
    /// The source character.
    pub ch: char,
    /// Where to place the geometry, in world units relative to the text origin.
    pub origin: Vec2,
    /// The letter's mesh, modeled around its own glyph origin. Repeated letters share one mesh.
    pub geometry: Geometry,
}

/// A text mesh together with how much of the text it could not hold.
#[derive(Clone, Debug, PartialEq)]
pub struct TextMesh {
    /// The lettering.
    pub mesh: MeshData,
    /// Visible letters left out of [`Self::mesh`]: they did not fit its `u16` index budget,
    /// the font could not supply their glyph (see [`Font::try_outline`]), or, for SDF text,
    /// they are not in the atlas. `0` means the whole text is there.
    pub omitted: usize,
}

/// Three.js-style extruded text builder.
#[derive(Clone, Copy, Debug)]
pub struct TextGeometry;

impl TextGeometry {
    /// Extruded lettering for `text` merged into a single geometry (see [`text_mesh`], which
    /// also reports how many letters had to be left out).
    #[expect(
        clippy::new_ret_no_self,
        reason = "Three.js-style geometry constructor returning the unified Geometry enum"
    )]
    pub fn new(text: &str, font: &Font, options: &TextOptions) -> Geometry {
        Geometry::custom(text_mesh(text, font, options).mesh)
    }

    /// One geometry per visible letter, each modeled around its own glyph origin so letters can
    /// be transformed independently. Whitespace is skipped, as are letters whose glyph the font
    /// cannot supply, and repeated letters share a mesh.
    ///
    /// A letter too detailed for one mesh at the requested resolution loses bevel, wall, and
    /// curve resolution until it fits; the other letters keep theirs.
    pub fn glyphs(text: &str, font: &Font, options: &TextOptions) -> Vec<TextGlyph> {
        let layout = TextLayout::new(text, font, options);
        let mut cache: BTreeMap<GlyphId, Option<Arc<MeshData>>> = BTreeMap::new();
        layout
            .glyphs()
            .iter()
            .filter_map(|placed| {
                let mesh = cache
                    .entry(placed.glyph)
                    .or_insert_with(|| {
                        let shapes = GlyphShapes::new(font, placed.glyph, options.em());
                        let mut extrude = options.extrude;
                        loop {
                            let (vertices, indices) = glyph_mesh(&shapes, &extrude);
                            if vertices.len() <= MAX_MESH_VERTICES {
                                break (!indices.is_empty())
                                    .then(|| Arc::new(finish_mesh(vertices, &indices)));
                            }
                            if !reduce_detail(&mut extrude) {
                                break None;
                            }
                        }
                    })
                    .clone()?;
                Some(TextGlyph {
                    ch: placed.ch,
                    origin: placed.origin,
                    geometry: Geometry::from_shared(mesh),
                })
            })
            .collect()
    }
}

/// Builds extruded lettering for `text` as one mesh.
///
/// Each glyph outline becomes a closed solid from `z = 0` to `z = options.extrude.depth` (plus
/// any bevel), with counters such as the bowl of an `o` cut through as holes. Characters the
/// font does not map render as its "missing glyph" box.
///
/// [`MeshData`] indexes vertices with `u16`, so long or highly detailed strings are fitted to
/// that budget: bevel, wall, and curve resolution are reduced first, and letters that still do
/// not fit are left out and counted in [`TextMesh::omitted`]. Use [`TextGeometry::glyphs`] or
/// one mesh per line for text beyond a few hundred letters.
pub fn text_mesh(text: &str, font: &Font, options: &TextOptions) -> TextMesh {
    let layout = TextLayout::new(text, font, options);
    let size = options.em();
    // Decode and group every distinct glyph once; only the extrusion detail changes below.
    let mut shapes: BTreeMap<GlyphId, GlyphShapes> = BTreeMap::new();
    for placed in layout.glyphs() {
        shapes
            .entry(placed.glyph)
            .or_insert_with(|| GlyphShapes::new(font, placed.glyph, size));
    }

    let mut extrude = options.extrude;
    let meshes = loop {
        let meshes: BTreeMap<GlyphId, GlyphMesh> = shapes
            .iter()
            .map(|(&glyph, shapes)| (glyph, glyph_mesh(shapes, &extrude)))
            .collect();
        let total: usize = layout
            .glyphs()
            .iter()
            .filter_map(|placed| meshes.get(&placed.glyph))
            .map(|(vertices, _)| vertices.len())
            .sum();
        if total <= MAX_MESH_VERTICES || !reduce_detail(&mut extrude) {
            break meshes;
        }
    };

    let mut vertices: Vec<Vertex> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();
    let mut omitted = 0_usize;
    for placed in layout.glyphs() {
        let Some((glyph_vertices, glyph_indices)) = meshes.get(&placed.glyph) else {
            continue;
        };
        if glyph_vertices.is_empty() {
            let rejected = shapes
                .get(&placed.glyph)
                .is_some_and(|glyph| glyph.rejected);
            omitted += usize::from(rejected);
            continue;
        }
        if vertices.len() + glyph_vertices.len() > MAX_MESH_VERTICES {
            // Skip only this letter: a smaller one later in the text may still fit.
            omitted += 1;
            continue;
        }
        let base = vertices.len() as u32;
        vertices.extend(glyph_vertices.iter().map(|v| {
            let mut v = *v;
            v.pos[0] += placed.origin.x;
            v.pos[1] += placed.origin.y;
            v
        }));
        indices.extend(glyph_indices.iter().map(|&i| base + i));
    }
    TextMesh {
        mesh: finish_mesh(vertices, &indices),
        omitted,
    }
}

/// Vertices and `u32` triangle indices of one glyph modeled around its origin.
type GlyphMesh = (Vec<Vertex>, Vec<u32>);

/// The solid regions of one glyph, scaled to the text size.
struct GlyphShapes {
    shapes: Vec<Shape2D>,
    /// Outline points the glyph was decoded from; each can become one curve.
    points: usize,
    /// Whether the font could not supply the glyph (as opposed to the glyph being blank).
    rejected: bool,
}

impl GlyphShapes {
    fn new(font: &Font, glyph: GlyphId, size: f32) -> Self {
        let outline = font.try_outline(glyph);
        let rejected = outline.is_err();
        let outline = outline.unwrap_or_default();
        Self {
            shapes: outline.shapes(size),
            points: outline.contours().iter().map(Vec::len).sum(),
            rejected,
        }
    }
}

/// Extrudes (or, at zero depth, flat-fills) every solid region of one glyph.
fn glyph_mesh(glyph: &GlyphShapes, extrude: &ExtrudeOptions) -> GlyphMesh {
    let flat = extrude.depth == 0.0 && extrude.bevel.is_none();
    let chords = (MAX_GLYPH_CURVE_POINTS / glyph.points.max(1)).max(1) as u32;
    let extrude = extrude.with_curve_segments(extrude.curve_segments.min(chords));
    let mut vertices: Vec<Vertex> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();
    for shape in &glyph.shapes {
        let part = if flat {
            shape_mesh(shape, extrude.curve_segments)
        } else {
            extrude_mesh(shape, &extrude)
        };
        let base = vertices.len() as u32;
        vertices.extend_from_slice(&part.vertices);
        indices.extend(part.indices.iter().map(|&i| base + u32::from(i)));
    }
    (vertices, indices)
}

/// Lowers one resolution knob of `extrude`, returning `false` once nothing is left to trade.
fn reduce_detail(extrude: &mut ExtrudeOptions) -> bool {
    if let Some(bevel) = extrude.bevel.filter(|bevel| bevel.segments > 1) {
        extrude.bevel = Some(bevel.with_segments(bevel.segments / 2));
    } else if extrude.steps > 1 {
        extrude.steps /= 2;
    } else if extrude.curve_segments > 1 {
        extrude.curve_segments /= 2;
    } else if extrude.bevel.is_some() {
        extrude.bevel = None;
    } else {
        return false;
    }
    true
}

#[cfg(test)]
mod tests;
