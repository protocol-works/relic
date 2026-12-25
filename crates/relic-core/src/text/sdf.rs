//! Signed-distance-field text: a baked glyph atlas plus one textured quad per letter.

use std::collections::BTreeMap;

use glam::Vec2;

use super::{TextLayout, TextMesh, TextOptions};
use crate::font::{Font, GlyphId};
use crate::geometry::{Geometry, Vertex};
use crate::material::StandardMaterial;
use crate::parallel::{available_threads, parallel_map_on};
use crate::shape::{MAX_MESH_VERTICES, Path2D, finish_mesh};
use crate::texture::{Texture2D, TextureId, TextureWrap};

/// Chords per glyph curve when rasterizing distance fields.
const SDF_CURVE_SEGMENTS: u32 = 8;

/// Most edges one glyph is rasterized from. Only the most densely drawn display glyphs flatten
/// into more (their curves are tiny, so they lose nothing visible at fewer chords each), and a
/// glyph of on-curve points alone can never exceed it.
pub(super) const MAX_SDF_GLYPH_EDGES: usize = 1 << 14;

/// Edges kept from measuring glyphs for rasterizing them, over the whole character set (one
/// megabyte). Glyphs measured past it are flattened a second time.
const MAX_KEPT_EDGES: usize = 1 << 16;

/// Atlas texels below which glyphs are rasterized on the calling thread: a fraction of a
/// millisecond of work.
const PARALLEL_ATLAS_TEXELS: u64 = 4096;

/// Glyph cells rasterized before they are copied into the atlas.
const RASTER_BATCH: usize = 256;

/// Resolution and extent of a [`SdfFontAtlas`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SdfAtlasConfig {
    /// Texels per em. Distance fields magnify well, so `32`–`64` suits most typefaces; raise it
    /// for hairline serifs.
    pub em_px: u32,
    /// Distance range around each outline, in texels. Wider spreads allow thicker outline or
    /// glow effects at the cost of atlas space.
    pub spread_px: u32,
    /// Largest atlas edge in texels; characters that do not fit are left out.
    pub max_size: u32,
}

impl Default for SdfAtlasConfig {
    /// `48` texels per em, a `6`-texel spread, and atlases up to `2048²`.
    fn default() -> Self {
        Self {
            em_px: 48,
            spread_px: 6,
            max_size: 2048,
        }
    }
}

impl SdfAtlasConfig {
    /// Sets the texels per em (clamped to `8..=256` when baking).
    #[must_use]
    pub const fn with_em_px(mut self, em_px: u32) -> Self {
        self.em_px = em_px;
        self
    }

    /// Sets the distance range in texels (clamped to `1..=32` when baking).
    #[must_use]
    pub const fn with_spread_px(mut self, spread_px: u32) -> Self {
        self.spread_px = spread_px;
        self
    }

    /// Sets the largest atlas edge in texels (clamped to `64..=8192` when baking).
    #[must_use]
    pub const fn with_max_size(mut self, max_size: u32) -> Self {
        self.max_size = max_size;
        self
    }
}

/// Where one glyph lives in a [`SdfFontAtlas`] and how large its quad is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SdfGlyph {
    /// Atlas UV of the quad's top-left corner.
    pub uv_min: Vec2,
    /// Atlas UV of the quad's bottom-right corner.
    pub uv_max: Vec2,
    /// Bottom-left corner of the quad relative to the glyph origin, in ems (includes the spread
    /// margin around the outline).
    pub plane_min: Vec2,
    /// Top-right corner of the quad relative to the glyph origin, in ems.
    pub plane_max: Vec2,
}

/// A baked signed-distance-field glyph atlas for crisp, resolution-independent labels.
///
/// The atlas is a white RGBA image whose alpha channel stores distance to the nearest glyph
/// edge: `0.5` on the outline, rising inside and falling outside across
/// [`SdfAtlasConfig::spread_px`] texels. Sampled with bilinear filtering and alpha-tested at
/// `0.5` (see [`Self::material`]), edges stay sharp however far the text is magnified.
///
/// Baking is CPU work proportional to the atlas area times the complexity of its glyphs: build
/// an atlas once at load time (or memoize it through `Cx3d::texture_with`), never per frame.
/// Only glyphs that found room are rasterized, each from at most `16 384` edges, so
/// rasterizing costs at most every texel measured against that many edges, whatever character
/// set is requested. Sizing the cells does follow the character set: every requested glyph is
/// decoded once, which takes microseconds for a real glyph and several milliseconds for one
/// built to reach the per-glyph limits.
///
/// For real fonts an ASCII atlas bakes in tens of milliseconds, and in a second or two for the
/// most densely drawn display faces. A font built to reach the limits takes about a minute (in
/// a release build) to fill the default `2048`-texel atlas, growing with the atlas area, plus
/// several minutes if tens of thousands of its glyphs are requested, however small the atlas.
/// Bake untrusted fonts off the main thread and limit the character set you pass. Memory peaks
/// at twice the atlas image, while it is copied into the texture.
///
/// The atlas keeps a handle to its font, because glyph ids only mean something within the font
/// they came from.
///
/// ```no_run
/// use relic_core::{
///     Mesh, Scene, SdfAtlasConfig, SdfFontAtlas, SdfTextGeometry, TextOptions,
///     load_font_from_path,
/// };
///
/// let font = load_font_from_path("assets/fonts/Label-Regular.ttf")?;
/// let atlas = SdfFontAtlas::ascii(&font, &SdfAtlasConfig::default());
///
/// let mut scene = Scene::new();
/// let texture = scene.add_texture(atlas.texture().clone());
/// let options = TextOptions::default().with_size(0.3);
/// scene.add_mesh(Mesh::new(
///     SdfTextGeometry::new("Altitude 1,204 m", &atlas, &options),
///     SdfFontAtlas::material(texture, 0xffffff),
/// ));
/// # Ok::<(), relic_core::FontError>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct SdfFontAtlas {
    font: Font,
    texture: Texture2D,
    /// `(glyph id, placement)` sorted by glyph id.
    glyphs: Vec<(GlyphId, SdfGlyph)>,
    spread_em: f32,
    omitted: usize,
}

/// What measuring one glyph for the atlas found.
enum Measured {
    /// Nothing to draw (whitespace).
    Blank,
    /// A glyph the font could not supply, or one whose cell is larger than the atlas.
    Unfit,
    Cell(Cell),
}

/// One measured glyph cell awaiting packing.
struct Cell {
    glyph: GlyphId,
    width: u32,
    height: u32,
    /// Corners of the outline's bounding box, in ems.
    min: Vec2,
    max: Vec2,
    /// The outline, unless [`MAX_KEPT_EDGES`] was reached.
    edges: Option<Vec<(Vec2, Vec2)>>,
}

impl SdfFontAtlas {
    /// Bakes distance fields for every character of `chars`. Duplicates and blank characters
    /// (such as spaces) take no atlas space, and all characters the font does not map share
    /// its single "missing glyph" box.
    ///
    /// Glyphs that do not fit are left out and counted by [`Self::omitted`]: check it after
    /// baking a large character set, and raise [`SdfAtlasConfig::max_size`] or lower
    /// [`SdfAtlasConfig::em_px`] if it is not zero.
    pub fn build(
        font: &Font,
        chars: impl IntoIterator<Item = char>,
        config: &SdfAtlasConfig,
    ) -> Self {
        Self::build_on(available_threads(), font, chars, config)
    }

    /// [`Self::build`] on at most `threads` threads.
    pub(super) fn build_on(
        threads: usize,
        font: &Font,
        chars: impl IntoIterator<Item = char>,
        config: &SdfAtlasConfig,
    ) -> Self {
        let em_px = config.em_px.clamp(8, 256);
        let spread = config.spread_px.clamp(1, 32);
        let max_size = config.max_size.clamp(64, 8192);

        let mut ids: Vec<GlyphId> = chars.into_iter().map(|ch| font.glyph_id(ch)).collect();
        ids.sort_unstable();
        ids.dedup();
        // Measure every glyph first and rasterize only the ones that found room: rasterizing
        // follows the atlas, while measuring still decodes every glyph asked for.
        let mut omitted = 0_usize;
        let mut cells: Vec<Cell> = Vec::with_capacity(ids.len());
        let mut kept_edges = 0_usize;
        for glyph in ids {
            match measure(font, glyph, em_px, spread, max_size) {
                Measured::Cell(mut cell) => {
                    let edges = cell.edges.as_ref().map_or(0, Vec::len);
                    if kept_edges + edges <= MAX_KEPT_EDGES {
                        kept_edges += edges;
                    } else {
                        cell.edges = None;
                    }
                    cells.push(cell);
                }
                Measured::Unfit => omitted += 1,
                Measured::Blank => {}
            }
        }
        // Tallest first keeps shelves tight.
        cells.sort_by(|a, b| b.height.cmp(&a.height).then(a.glyph.cmp(&b.glyph)));

        let area: u64 = cells
            .iter()
            .map(|cell| u64::from(cell.width + 1) * u64::from(cell.height + 1))
            .sum();
        let widest = cells.iter().map(|cell| cell.width).max().unwrap_or(1);
        let side = ((area as f64) * 1.15).sqrt().ceil() as u32;
        let atlas_width = side.max(widest).next_power_of_two().clamp(1, max_size);

        // Shelf packing: fill rows left to right, opening a new row when one is full.
        let mut placed: Vec<(usize, u32, u32)> = Vec::with_capacity(cells.len());
        let (mut x, mut y, mut shelf) = (0_u32, 0_u32, 0_u32);
        for (index, cell) in cells.iter().enumerate() {
            if x + cell.width > atlas_width {
                y += shelf + 1;
                x = 0;
                shelf = 0;
            }
            if y + cell.height > max_size {
                // Out of rows for a cell this tall; a shorter one may still fit.
                omitted += 1;
                continue;
            }
            placed.push((index, x, y));
            x += cell.width + 1;
            shelf = shelf.max(cell.height);
        }
        let atlas_height = placed
            .iter()
            .map(|&(index, _, y)| y + cells[index].height)
            .max()
            .unwrap_or(1);

        let mut rgba = vec![0_u8; atlas_width as usize * atlas_height as usize * 4];
        for pixel in rgba.as_chunks_mut::<4>().0 {
            pixel[..3].fill(255);
        }
        let (scale, margin) = (em_px as f32, spread as f32);
        let extent = Vec2::new(atlas_width as f32, atlas_height as f32);
        let mut glyphs = Vec::with_capacity(placed.len());
        let threads = if area >= PARALLEL_ATLAS_TEXELS {
            threads
        } else {
            1
        };
        let mut place = |&(index, x, y): &(usize, u32, u32), alpha: &[u8]| {
            let cell = &cells[index];
            for (row, values) in alpha.chunks_exact(cell.width as usize).enumerate() {
                let start = ((y as usize + row) * atlas_width as usize + x as usize) * 4;
                let texels = rgba[start..start + values.len() * 4].as_chunks_mut::<4>().0;
                for (texel, value) in texels.iter_mut().zip(values) {
                    texel[3] = *value;
                }
            }
            // Cell sizes were rounded up to whole texels, so the quad is sized from the cell,
            // not the outline: its top-left texel corner sits `margin` texels outside the
            // outline's top-left.
            let top_left = Vec2::new(cell.min.x - margin / scale, cell.max.y + margin / scale);
            let size = Vec2::new(cell.width as f32, cell.height as f32);
            let corner = Vec2::new(x as f32, y as f32);
            glyphs.push((
                cell.glyph,
                SdfGlyph {
                    uv_min: corner / extent,
                    uv_max: (corner + size) / extent,
                    plane_min: Vec2::new(top_left.x, top_left.y - size.y / scale),
                    plane_max: Vec2::new(top_left.x + size.x / scale, top_left.y),
                },
            ));
        };
        // One batch at a time, so the cells waiting to be copied stay small beside the atlas.
        for batch in placed.chunks(RASTER_BATCH) {
            let alphas = parallel_map_on(threads, batch.len(), 1, |slot| {
                rasterize_cell(font, &cells[batch[slot].0], scale, margin)
            });
            for (placement, alpha) in batch.iter().zip(&alphas) {
                place(placement, alpha);
            }
        }
        glyphs.sort_unstable_by_key(|&(glyph, _)| glyph);

        Self {
            font: font.clone(),
            // Distance lives in alpha, which is never gamma-encoded.
            // A mip chain would average distances across neighboring glyphs and thin the
            // outlines; the distance field is already smooth when minified.
            texture: Texture2D::from_linear_rgba8(atlas_width, atlas_height, rgba)
                .with_wrap(TextureWrap::ClampToEdge)
                .with_generate_mipmaps(false),
            glyphs,
            spread_em: spread as f32 / em_px as f32,
            omitted,
        }
    }

    /// The font this atlas was baked from, and that text set with it is laid out in.
    #[inline]
    pub fn font(&self) -> &Font {
        &self.font
    }

    /// Number of requested glyphs that should draw something but were left out: the atlas was
    /// full, the glyph's cell alone exceeded [`SdfAtlasConfig::max_size`], or the font could
    /// not supply the glyph (see [`Font::try_outline`]).
    #[inline]
    pub fn omitted(&self) -> usize {
        self.omitted
    }

    /// Bakes the printable ASCII range (`'!'..='~'`).
    pub fn ascii(font: &Font, config: &SdfAtlasConfig) -> Self {
        Self::build(font, '!'..='~', config)
    }

    /// The atlas image: register it with `Scene::add_texture` and bind it as an albedo map.
    #[inline]
    pub fn texture(&self) -> &Texture2D {
        &self.texture
    }

    /// Placement of `glyph` (a [`Font::glyph_id`] of [`Self::font`]), or `None` when it was not
    /// baked.
    pub fn glyph(&self, glyph: GlyphId) -> Option<&SdfGlyph> {
        self.glyphs
            .binary_search_by_key(&glyph, |&(id, _)| id)
            .ok()
            .map(|index| &self.glyphs[index].1)
    }

    /// Number of baked glyphs.
    #[inline]
    pub fn len(&self) -> usize {
        self.glyphs.len()
    }

    /// Whether no glyph was baked.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.glyphs.is_empty()
    }

    /// Distance range around each outline in ems (the margin by which quads exceed their glyph).
    #[inline]
    pub fn spread_em(&self) -> f32 {
        self.spread_em
    }

    /// A double-sided, alpha-tested material for text quads sampling this atlas through
    /// `texture`, tinted with the sRGB `hex_srgb` color.
    ///
    /// The text is cut out at the outline (alpha `0.5`), writes depth, and casts shadows like
    /// any opaque surface. Lower [`StandardMaterial::alpha_cutoff`] to embolden the glyphs.
    /// Raising it thins them, with one limit: distance is measured to every contour edge, so in
    /// typefaces drawn with overlapping strokes the seams between strokes open up as the cutoff
    /// rises.
    pub fn material(texture: TextureId, hex_srgb: u32) -> StandardMaterial {
        StandardMaterial::from_hex(hex_srgb)
            .with_albedo_map(texture)
            .with_alpha_cutoff(0.5)
            .with_double_sided(true)
    }
}

/// Flattens closed `paths` into their straight edges with `chords` chords per curve.
fn outline_edges(paths: &[Path2D], chords: u32) -> Vec<(Vec2, Vec2)> {
    let mut edges: Vec<(Vec2, Vec2)> = Vec::new();
    for path in paths {
        let points = path.flatten(chords);
        let Some(&last) = points.last() else {
            continue;
        };
        let mut previous = last;
        for &point in &points {
            if point != previous {
                edges.push((previous, point));
            }
            previous = point;
        }
    }
    edges
}

/// The edges `glyph` is rasterized from, in ems: its outline flattened with
/// [`SDF_CURVE_SEGMENTS`] chords per curve, or fewer for the rare glyph that would otherwise
/// exceed [`MAX_SDF_GLYPH_EDGES`]. Empty for blank glyphs, `None` when the font could not supply
/// the glyph.
pub(super) fn glyph_edges(font: &Font, glyph: GlyphId) -> Option<Vec<(Vec2, Vec2)>> {
    let paths = font.try_outline(glyph).ok()?.paths(1.0);
    let mut chords = SDF_CURVE_SEGMENTS;
    let mut edges = outline_edges(&paths, chords);
    while edges.len() > MAX_SDF_GLYPH_EDGES && chords > 1 {
        chords /= 2;
        edges = outline_edges(&paths, chords);
    }
    Some(edges)
}

/// Sizes the atlas cell of `glyph` without rasterizing it.
fn measure(font: &Font, glyph: GlyphId, em_px: u32, spread: u32, max_size: u32) -> Measured {
    let Some(edges) = glyph_edges(font, glyph) else {
        return Measured::Unfit;
    };
    let Some(&(first, _)) = edges.first() else {
        return Measured::Blank;
    };
    let (min, max) = edges
        .iter()
        .fold((first, first), |(lo, hi), &(a, _)| (lo.min(a), hi.max(a)));
    // Whole texels covering the outline plus the spread margin, compared before the cast so an
    // absurd extent cannot wrap around the limit. The tolerance keeps float noise on an exact
    // fit from adding a row or column.
    let texels = |extent: f32| -> Option<u32> {
        let size = (extent * em_px as f32 - 1e-3).ceil().max(1.0) + (spread * 2) as f32;
        (size <= max_size as f32).then_some(size as u32)
    };
    match (texels(max.x - min.x), texels(max.y - min.y)) {
        (Some(width), Some(height)) => Measured::Cell(Cell {
            glyph,
            width,
            height,
            min,
            max,
            edges: Some(edges),
        }),
        _ => Measured::Unfit,
    }
}

/// One outline edge from `a` along `ab`.
struct Edge {
    a: Vec2,
    ab: Vec2,
    length_squared: f32,
    /// `y` of the end point; `a.y + ab.y` could round differently.
    end_y: f32,
}

/// The alpha of every texel of `cell`, row by row from the top of the glyph: the distance to the
/// nearest edge, positive inside the outline (non-zero winding, as TrueType fills) and negative
/// outside.
///
/// Works a row at a time: every edge lowers the distances of the whole row, and only the edges
/// that cross the row's height decide what lies inside.
fn rasterize_cell(font: &Font, cell: &Cell, scale: f32, margin: f32) -> Vec<u8> {
    let decoded;
    let segments = match &cell.edges {
        Some(edges) => edges,
        None => {
            decoded = glyph_edges(font, cell.glyph).unwrap_or_default();
            &decoded
        }
    };
    let edges: Vec<Edge> = segments
        .iter()
        .map(|&(a, b)| Edge {
            a,
            ab: b - a,
            length_squared: (b - a).length_squared(),
            end_y: b.y,
        })
        .collect();
    let columns: Vec<f32> = (0..cell.width)
        .map(|column| cell.min.x + (column as f32 + 0.5 - margin) / scale)
        .collect();
    let mut nearest = vec![0.0_f32; columns.len()];
    let mut winding = vec![0_i32; columns.len()];
    let mut alpha = Vec::with_capacity(columns.len() * cell.height as usize);
    for row in 0..cell.height {
        // Row 0 is the top of the glyph.
        let py = cell.max.y - (row as f32 + 0.5 - margin) / scale;
        nearest.fill(f32::INFINITY);
        winding.fill(0);
        for edge in &edges {
            lower_distances(edge, py, &columns, &mut nearest);
            let rises = edge.a.y <= py;
            if rises != (edge.end_y > py) {
                continue;
            }
            for (&px, winding) in columns.iter().zip(&mut winding) {
                let side = edge.ab.perp_dot(Vec2::new(px, py) - edge.a);
                if rises {
                    *winding += i32::from(side > 0.0);
                } else {
                    *winding -= i32::from(side < 0.0);
                }
            }
        }
        for (&nearest, &winding) in nearest.iter().zip(&winding) {
            let distance = nearest.sqrt();
            let signed = if winding != 0 { distance } else { -distance } * scale;
            let value = (0.5 + signed / (2.0 * margin)).clamp(0.0, 1.0);
            alpha.push((value * 255.0).round() as u8);
        }
    }
    alpha
}

/// Lowers each of `nearest` to the squared distance between `edge` and the point at the same
/// place of `columns` and height `py`. Free of branches, so it compiles to SIMD.
fn lower_distances(edge: &Edge, py: f32, columns: &[f32], nearest: &mut [f32]) {
    for (&px, nearest) in columns.iter().zip(nearest) {
        let p = Vec2::new(px, py);
        let t = ((p - edge.a).dot(edge.ab) / edge.length_squared).clamp(0.0, 1.0);
        *nearest = nearest.min((edge.a + edge.ab * t).distance_squared(p));
    }
}

/// Builds one textured quad per visible letter of `text`, facing `+Z` in the `XY` plane, laid
/// out with the atlas' own font and with UVs into `atlas`. Pair the mesh with
/// [`SdfFontAtlas::material`].
///
/// [`TextOptions::extrude`] is ignored. Letters missing from the atlas (never baked, left out
/// of it, or not supplied by the font) keep their advance but draw nothing, and a mesh holds at
/// most `16 383` letters; both are counted in [`TextMesh::omitted`].
pub fn sdf_text_mesh(text: &str, atlas: &SdfFontAtlas, options: &TextOptions) -> TextMesh {
    let font = atlas.font();
    let layout = TextLayout::new(text, font, options);
    let size = options.em();
    let mut vertices: Vec<Vertex> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();
    let mut omitted = 0_usize;
    let mut blank: BTreeMap<GlyphId, bool> = BTreeMap::new();
    for placed in layout.glyphs() {
        let Some(glyph) = atlas.glyph(placed.glyph) else {
            // Spaces and other blank glyphs have no cell and are not missing.
            let is_blank = *blank.entry(placed.glyph).or_insert_with(|| {
                glyph_edges(font, placed.glyph).is_some_and(|edges| edges.is_empty())
            });
            omitted += usize::from(!is_blank);
            continue;
        };
        if vertices.len() + 4 > MAX_MESH_VERTICES {
            omitted += 1;
            continue;
        }
        let min = placed.origin + glyph.plane_min * size;
        let max = placed.origin + glyph.plane_max * size;
        let base = vertices.len() as u32;
        let normal = [0.0, 0.0, 1.0];
        vertices.extend([
            Vertex::new(
                [min.x, min.y, 0.0],
                normal,
                [glyph.uv_min.x, glyph.uv_max.y],
            ),
            Vertex::new(
                [max.x, min.y, 0.0],
                normal,
                [glyph.uv_max.x, glyph.uv_max.y],
            ),
            Vertex::new(
                [max.x, max.y, 0.0],
                normal,
                [glyph.uv_max.x, glyph.uv_min.y],
            ),
            Vertex::new(
                [min.x, max.y, 0.0],
                normal,
                [glyph.uv_min.x, glyph.uv_min.y],
            ),
        ]);
        indices.extend([base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    TextMesh {
        mesh: finish_mesh(vertices, &indices),
        omitted,
    }
}

/// Three.js-style builder for signed-distance-field text quads.
#[derive(Clone, Copy, Debug)]
pub struct SdfTextGeometry;

impl SdfTextGeometry {
    /// Textured letter quads for `text` (see [`sdf_text_mesh`], which also reports how many
    /// letters had to be left out).
    #[expect(
        clippy::new_ret_no_self,
        reason = "Three.js-style geometry constructor returning the unified Geometry enum"
    )]
    pub fn new(text: &str, atlas: &SdfFontAtlas, options: &TextOptions) -> Geometry {
        Geometry::custom(sdf_text_mesh(text, atlas, options).mesh)
    }
}
