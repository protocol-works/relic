//! Signed-distance-field text: a baked glyph atlas plus one textured quad per letter.

use glam::Vec2;

use super::{TextLayout, TextOptions};
use crate::font::Font;
use crate::geometry::{Geometry, MeshData, Vertex};
use crate::material::StandardMaterial;
use crate::shape::{MAX_MESH_VERTICES, finish_mesh};
use crate::texture::{Texture2D, TextureId, TextureWrap};

/// Chords per glyph curve when rasterizing distance fields.
const SDF_CURVE_SEGMENTS: u32 = 8;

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
/// Baking is CPU work proportional to the atlas area: build an atlas once at load time (or
/// memoize it through `Cx3d::texture_with`), never per frame.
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
///     SdfTextGeometry::new("Altitude 1,204 m", &font, &atlas, &options),
///     SdfFontAtlas::material(texture, 0xffffff),
/// ));
/// # Ok::<(), relic_core::FontError>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct SdfFontAtlas {
    texture: Texture2D,
    /// `(glyph id, placement)` sorted by glyph id.
    glyphs: Vec<(u16, SdfGlyph)>,
    spread_em: f32,
}

/// One rasterized glyph cell awaiting packing.
struct Cell {
    glyph: u16,
    width: u32,
    height: u32,
    alpha: Vec<u8>,
    plane_min: Vec2,
    plane_max: Vec2,
}

impl SdfFontAtlas {
    /// Bakes distance fields for every character of `chars`. Duplicates and blank characters
    /// (such as spaces) take no atlas space, and all characters the font does not map share
    /// its single "missing glyph" box.
    pub fn build(
        font: &Font,
        chars: impl IntoIterator<Item = char>,
        config: &SdfAtlasConfig,
    ) -> Self {
        let em_px = config.em_px.clamp(8, 256);
        let spread = config.spread_px.clamp(1, 32);
        let max_size = config.max_size.clamp(64, 8192);

        let mut ids: Vec<u16> = chars.into_iter().map(|ch| font.glyph_id(ch)).collect();
        ids.sort_unstable();
        ids.dedup();
        let mut cells: Vec<Cell> = ids
            .into_iter()
            .filter_map(|glyph| rasterize(font, glyph, em_px, spread, max_size))
            .collect();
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
                break;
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
        let extent = Vec2::new(atlas_width as f32, atlas_height as f32);
        let mut glyphs = Vec::with_capacity(placed.len());
        for &(index, x, y) in &placed {
            let cell = &cells[index];
            for row in 0..cell.height {
                let source = (row * cell.width) as usize;
                let target = ((y + row) * atlas_width + x) as usize;
                for column in 0..cell.width as usize {
                    rgba[(target + column) * 4 + 3] = cell.alpha[source + column];
                }
            }
            let corner = Vec2::new(x as f32, y as f32);
            glyphs.push((
                cell.glyph,
                SdfGlyph {
                    uv_min: corner / extent,
                    uv_max: (corner + Vec2::new(cell.width as f32, cell.height as f32)) / extent,
                    plane_min: cell.plane_min,
                    plane_max: cell.plane_max,
                },
            ));
        }
        glyphs.sort_unstable_by_key(|&(glyph, _)| glyph);

        Self {
            // Distance lives in alpha, which is never gamma-encoded.
            texture: Texture2D::from_linear_rgba8(atlas_width, atlas_height, rgba)
                .with_wrap(TextureWrap::ClampToEdge),
            glyphs,
            spread_em: spread as f32 / em_px as f32,
        }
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

    /// Placement of `glyph` (a [`Font::glyph_id`]), or `None` when it was not baked.
    pub fn glyph(&self, glyph: u16) -> Option<&SdfGlyph> {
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
    /// any opaque surface. Lower [`StandardMaterial::alpha_cutoff`] to embolden the glyphs or
    /// raise it to thin them.
    pub fn material(texture: TextureId, hex_srgb: u32) -> StandardMaterial {
        StandardMaterial::from_hex(hex_srgb)
            .with_albedo_map(texture)
            .with_alpha_cutoff(0.5)
            .with_double_sided(true)
    }
}

/// Rasterizes the signed distance field of `glyph` (`None` for blank glyphs and for glyphs whose
/// cell would exceed `max_size` texels on either axis).
fn rasterize(font: &Font, glyph: u16, em_px: u32, spread: u32, max_size: u32) -> Option<Cell> {
    let mut segments: Vec<(Vec2, Vec2)> = Vec::new();
    for path in font.outline(glyph).paths(1.0) {
        let points = path.flatten(SDF_CURVE_SEGMENTS);
        let Some(&last) = points.last() else {
            continue;
        };
        let mut previous = last;
        for &point in &points {
            if point != previous {
                segments.push((previous, point));
            }
            previous = point;
        }
    }
    let &(first, _) = segments.first()?;
    let (min, max) = segments
        .iter()
        .fold((first, first), |(lo, hi), &(a, _)| (lo.min(a), hi.max(a)));
    if !(min.is_finite() && max.is_finite()) {
        return None;
    }

    let scale = em_px as f32;
    let margin = spread as f32;
    // Whole texels covering the outline; the tolerance keeps float noise on an exact fit from
    // adding a row or column.
    let texels = |extent: f32| ((extent * scale - 1e-3).ceil().max(1.0)) as u32 + spread * 2;
    let (width, height) = (texels(max.x - min.x), texels(max.y - min.y));
    if width > max_size || height > max_size {
        return None;
    }
    let mut alpha = Vec::with_capacity(width as usize * height as usize);
    for row in 0..height {
        // Row 0 is the top of the glyph.
        let y = max.y - (row as f32 + 0.5 - margin) / scale;
        for column in 0..width {
            let p = Vec2::new(min.x + (column as f32 + 0.5 - margin) / scale, y);
            let signed = signed_distance(&segments, p) * scale;
            let value = (0.5 + signed / (2.0 * margin)).clamp(0.0, 1.0);
            alpha.push((value * 255.0).round() as u8);
        }
    }
    // Cell sizes were rounded up to whole texels, so the quad is sized from the cell, not the
    // outline: its top-left texel corner sits `margin` texels outside the outline's top-left.
    let top_left = Vec2::new(min.x - margin / scale, max.y + margin / scale);
    Some(Cell {
        glyph,
        width,
        height,
        alpha,
        plane_min: Vec2::new(top_left.x, top_left.y - height as f32 / scale),
        plane_max: Vec2::new(top_left.x + width as f32 / scale, top_left.y),
    })
}

/// Distance from `p` to the nearest segment: positive inside the outline (non-zero winding, as
/// TrueType fills), negative outside.
fn signed_distance(segments: &[(Vec2, Vec2)], p: Vec2) -> f32 {
    let mut nearest = f32::INFINITY;
    let mut winding = 0_i32;
    for &(a, b) in segments {
        let ab = b - a;
        let t = ((p - a).dot(ab) / ab.length_squared()).clamp(0.0, 1.0);
        nearest = nearest.min((a + ab * t).distance_squared(p));
        let side = ab.perp_dot(p - a);
        if a.y <= p.y {
            if b.y > p.y && side > 0.0 {
                winding += 1;
            }
        } else if b.y <= p.y && side < 0.0 {
            winding -= 1;
        }
    }
    let distance = nearest.sqrt();
    if winding != 0 { distance } else { -distance }
}

/// Builds one textured quad per visible letter of `text`, facing `+Z` in the `XY` plane, with
/// UVs into `atlas`. Pair the mesh with [`SdfFontAtlas::material`].
///
/// Letters missing from the atlas are skipped (their advance is kept), and
/// [`TextOptions::extrude`] is ignored. A mesh holds at most `16 383` letters; the rest are
/// dropped.
pub fn sdf_text_mesh(
    text: &str,
    font: &Font,
    atlas: &SdfFontAtlas,
    options: &TextOptions,
) -> MeshData {
    let layout = TextLayout::new(text, font, options);
    let size = options.em();
    let mut vertices: Vec<Vertex> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();
    for placed in layout.glyphs() {
        let Some(glyph) = atlas.glyph(placed.glyph) else {
            continue;
        };
        if vertices.len() + 4 > MAX_MESH_VERTICES {
            break;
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
    finish_mesh(vertices, &indices)
}

/// Three.js-style builder for signed-distance-field text quads.
#[derive(Clone, Copy, Debug)]
pub struct SdfTextGeometry;

impl SdfTextGeometry {
    /// Textured letter quads for `text` (see [`sdf_text_mesh`]).
    #[expect(
        clippy::new_ret_no_self,
        reason = "Three.js-style geometry constructor returning the unified Geometry enum"
    )]
    pub fn new(text: &str, font: &Font, atlas: &SdfFontAtlas, options: &TextOptions) -> Geometry {
        Geometry::custom(sdf_text_mesh(text, font, atlas, options))
    }
}
