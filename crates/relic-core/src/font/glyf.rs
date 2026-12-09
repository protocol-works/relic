//! `glyf` outline decoding: simple glyphs (packed flags and delta coordinates) and composite
//! glyphs (affine-transformed references to other glyphs).

use glam::Vec2;

use super::reader::{Reader, offset};
use super::{Font, FontError, GlyphPoint};

/// Deepest composite nesting followed before a glyph is rejected.
const MAX_COMPONENT_DEPTH: u32 = 8;

/// Most components one top-level glyph may reference, across all nesting levels.
pub(super) const MAX_GLYPH_COMPONENTS: u32 = 512;

/// Most outline points one top-level glyph may decode to. The largest glyphs of common typefaces
/// have about 4 000; the limit keeps the cost of meshing a hostile glyph bounded.
pub(super) const MAX_GLYPH_POINTS: u32 = 1 << 13;

/// Most contours one top-level glyph may decode to (common typefaces stay below 250). Grouping
/// contours into shapes is quadratic in their number.
pub(super) const MAX_GLYPH_CONTOURS: u32 = 1 << 10;

/// Work limits for one top-level glyph, so hostile outlines and composite graphs cannot explode.
#[derive(Clone, Copy, Debug)]
pub(super) struct Budget {
    components: u32,
    points: u32,
    contours: u32,
}

impl Default for Budget {
    fn default() -> Self {
        Self {
            components: MAX_GLYPH_COMPONENTS,
            points: MAX_GLYPH_POINTS,
            contours: MAX_GLYPH_CONTOURS,
        }
    }
}

/// A 2D affine map applied to component glyphs: `p' = (xx·x + yx·y, xy·x + yy·y) + offset`.
#[derive(Clone, Copy, Debug)]
pub(super) struct Transform {
    xx: f32,
    xy: f32,
    yx: f32,
    yy: f32,
    offset: Vec2,
}

impl Transform {
    pub(super) fn scale(factor: f32) -> Self {
        Self {
            xx: factor,
            xy: 0.0,
            yx: 0.0,
            yy: factor,
            offset: Vec2::ZERO,
        }
    }

    fn apply(&self, p: Vec2) -> Vec2 {
        Vec2::new(self.xx * p.x + self.yx * p.y, self.xy * p.x + self.yy * p.y) + self.offset
    }

    /// Whether the map mirrors, reversing the winding direction of everything it transforms.
    fn mirrors(&self) -> bool {
        self.xx * self.yy - self.xy * self.yx < 0.0
    }

    /// The map that applies `inner` first, then `self`.
    fn then_inner(&self, inner: &Self) -> Self {
        Self {
            xx: self.xx * inner.xx + self.yx * inner.xy,
            xy: self.xy * inner.xx + self.yy * inner.xy,
            yx: self.xx * inner.yx + self.yx * inner.yy,
            yy: self.xy * inner.yx + self.yy * inner.yy,
            offset: self.apply(inner.offset),
        }
    }
}

/// Appends the transformed contours of `glyph` (recursing through composites) to `out`.
pub(super) fn append_glyph(
    font: &Font,
    glyph: u16,
    transform: Transform,
    depth: u32,
    budget: &mut Budget,
    out: &mut Vec<Vec<GlyphPoint>>,
) -> Result<(), FontError> {
    let Some((start, end)) = font.glyph_range(glyph) else {
        return Ok(());
    };
    let data = font.data.get(..end).ok_or(FontError::Truncated)?;
    let r = Reader::new(data);
    let contour_count = r.i16(start)?;
    let body = offset(start, 10)?;
    if contour_count >= 0 {
        append_simple(r, body, contour_count as usize, transform, budget, out)
    } else {
        append_composite(font, r, body, transform, depth, budget, out)
    }
}

fn append_simple(
    r: Reader<'_>,
    body: usize,
    contour_count: usize,
    transform: Transform,
    budget: &mut Budget,
    out: &mut Vec<Vec<GlyphPoint>>,
) -> Result<(), FontError> {
    if contour_count == 0 {
        return Ok(());
    }
    budget.contours = budget
        .contours
        .checked_sub(contour_count as u32)
        .ok_or(FontError::Malformed("glyph has too many contours"))?;
    let mut ends = Vec::with_capacity(contour_count);
    for i in 0..contour_count {
        ends.push(usize::from(r.u16(body + i * 2)?));
    }
    if ends.windows(2).any(|pair| pair[1] <= pair[0]) {
        return Err(FontError::Malformed(
            "glyph contour end points are not increasing",
        ));
    }
    let point_count = ends.last().map_or(0, |&last| last + 1);
    budget.points = budget
        .points
        .checked_sub(point_count as u32)
        .ok_or(FontError::Malformed("glyph has too many points"))?;

    let instructions = usize::from(r.u16(body + contour_count * 2)?);
    let mut at = offset(body + contour_count * 2 + 2, instructions)?;

    const ON_CURVE: u8 = 0x01;
    const X_SHORT: u8 = 0x02;
    const Y_SHORT: u8 = 0x04;
    const REPEAT: u8 = 0x08;
    const X_SAME_OR_POSITIVE: u8 = 0x10;
    const Y_SAME_OR_POSITIVE: u8 = 0x20;

    let mut flags = Vec::with_capacity(point_count);
    while flags.len() < point_count {
        let flag = r.u8(at)?;
        at += 1;
        let mut run = 1;
        if flag & REPEAT != 0 {
            run += usize::from(r.u8(at)?);
            at += 1;
        }
        for _ in 0..run.min(point_count - flags.len()) {
            flags.push(flag);
        }
    }

    let mut read_axis = |short: u8, same_or_positive: u8| -> Result<Vec<i32>, FontError> {
        let mut values = Vec::with_capacity(point_count);
        let mut value = 0_i32;
        for &flag in &flags {
            if flag & short != 0 {
                let delta = i32::from(r.u8(at)?);
                at += 1;
                value += if flag & same_or_positive != 0 {
                    delta
                } else {
                    -delta
                };
            } else if flag & same_or_positive == 0 {
                value += i32::from(r.i16(at)?);
                at += 2;
            }
            values.push(value);
        }
        Ok(values)
    };
    let xs = read_axis(X_SHORT, X_SAME_OR_POSITIVE)?;
    let ys = read_axis(Y_SHORT, Y_SAME_OR_POSITIVE)?;

    let mut first = 0;
    for &end in &ends {
        let mut contour: Vec<GlyphPoint> = (first..=end)
            .map(|i| GlyphPoint {
                point: transform.apply(Vec2::new(xs[i] as f32, ys[i] as f32)),
                on_curve: flags[i] & ON_CURVE != 0,
            })
            .collect();
        if transform.mirrors() {
            // Keep solids and counters wound consistently with unmirrored components.
            contour.reverse();
        }
        // A one-point contour is an anchor for hinting, not an outline.
        if contour.len() >= 2 {
            out.push(contour);
        }
        first = end + 1;
    }
    Ok(())
}

fn append_composite(
    font: &Font,
    r: Reader<'_>,
    body: usize,
    transform: Transform,
    depth: u32,
    budget: &mut Budget,
    out: &mut Vec<Vec<GlyphPoint>>,
) -> Result<(), FontError> {
    if depth >= MAX_COMPONENT_DEPTH {
        return Err(FontError::Malformed("composite glyph nests too deeply"));
    }
    const ARGS_ARE_WORDS: u16 = 0x0001;
    const ARGS_ARE_XY_VALUES: u16 = 0x0002;
    const HAS_SCALE: u16 = 0x0008;
    const MORE_COMPONENTS: u16 = 0x0020;
    const HAS_XY_SCALE: u16 = 0x0040;
    const HAS_TWO_BY_TWO: u16 = 0x0080;

    let mut at = body;
    loop {
        budget.components = budget
            .components
            .checked_sub(1)
            .ok_or(FontError::Malformed(
                "composite glyph has too many components",
            ))?;
        let flags = r.u16(at)?;
        let component = r.u16(at + 2)?;
        at += 4;

        let (dx, dy) = if flags & ARGS_ARE_WORDS != 0 {
            let args = (r.i16(at)?, r.i16(at + 2)?);
            at += 4;
            (f32::from(args.0), f32::from(args.1))
        } else {
            let args = (r.i8(at)?, r.i8(at + 1)?);
            at += 2;
            (f32::from(args.0), f32::from(args.1))
        };
        // Point-matched placement (anchoring one outline point onto another) is rare and
        // needs the hinted outline; such components are placed at the parent origin.
        let component_offset = if flags & ARGS_ARE_XY_VALUES != 0 {
            Vec2::new(dx, dy)
        } else {
            Vec2::ZERO
        };

        let mut local = Transform::scale(1.0);
        if flags & HAS_SCALE != 0 {
            local = Transform::scale(r.f2dot14(at)?);
            at += 2;
        } else if flags & HAS_XY_SCALE != 0 {
            local.xx = r.f2dot14(at)?;
            local.yy = r.f2dot14(at + 2)?;
            at += 4;
        } else if flags & HAS_TWO_BY_TWO != 0 {
            local.xx = r.f2dot14(at)?;
            local.xy = r.f2dot14(at + 2)?;
            local.yx = r.f2dot14(at + 4)?;
            local.yy = r.f2dot14(at + 6)?;
            at += 8;
        }
        local.offset = component_offset;

        append_glyph(
            font,
            component,
            transform.then_inner(&local),
            depth + 1,
            budget,
            out,
        )?;
        if flags & MORE_COMPONENTS == 0 {
            return Ok(());
        }
    }
}
