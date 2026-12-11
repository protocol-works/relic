//! Grouping of loose closed contours into solid shapes with holes.

use glam::Vec2;

use super::{DEFAULT_CURVE_SEGMENTS, Path2D, Shape2D, ring_signed_area};

/// How [`Shape2D::from_contours`] decides which contours are solid and which are holes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum FillRule {
    /// Nesting depth decides, and winding direction is ignored: a contour inside an odd number
    /// of others is a hole of the contour directly enclosing it, and every other contour starts
    /// a shape of its own (so an island inside a hole is a separate solid). Overlapping
    /// contours are not supported.
    #[default]
    EvenOdd,
    /// Winding direction decides, as in TrueType glyphs: contours wound like the largest contour
    /// are solid, and contours wound the other way are holes of the smallest solid enclosing
    /// them. Solid contours may overlap each other — each becomes its own shape, and together
    /// they cover the union.
    ///
    /// This matches the non-zero winding rule for outlines drawn the way font tools emit them
    /// (every hole wound against the solid around it). It is not a general non-zero fill: a
    /// reverse-wound contour nested inside another reverse-wound contour stays a hole, where
    /// strict winding arithmetic would fill it.
    NonZero,
}

/// One flattened contour awaiting classification.
struct Ring {
    path: Path2D,
    points: Vec<Vec2>,
    /// Absolute enclosed area.
    area: f64,
    counter_clockwise: bool,
    min: Vec2,
    max: Vec2,
}

/// Groups `contours` into shapes under `rule`, largest outline first.
pub(super) fn group_contours(
    contours: impl IntoIterator<Item = Path2D>,
    rule: FillRule,
) -> Vec<Shape2D> {
    let mut rings: Vec<Ring> = contours
        .into_iter()
        .filter_map(|path| {
            let points = path.flatten(DEFAULT_CURVE_SEGMENTS);
            let signed = ring_signed_area(&points);
            let area = signed.abs();
            let first = *points.first()?;
            let (min, max) = points
                .iter()
                .fold((first, first), |(lo, hi), &p| (lo.min(p), hi.max(p)));
            (points.len() >= 3 && area > 0.0 && min.is_finite() && max.is_finite()).then_some(
                Ring {
                    path,
                    points,
                    area,
                    counter_clockwise: signed > 0.0,
                    min,
                    max,
                },
            )
        })
        .collect();
    // Largest first, so every possible parent precedes its children.
    rings.sort_by(|a, b| b.area.total_cmp(&a.area));

    // For each ring: its nesting depth, and the shape it starts or is a hole of.
    let mut depth: Vec<u32> = Vec::with_capacity(rings.len());
    let mut shape_of: Vec<usize> = Vec::with_capacity(rings.len());
    let mut shapes: Vec<Shape2D> = Vec::new();
    let solid_winding = rings.first().is_some_and(|ring| ring.counter_clockwise);
    for (i, ring) in rings.iter().enumerate() {
        // The host of a hole is the smallest earlier (larger) ring that contains it and may
        // carry holes.
        let (host, level) = match rule {
            FillRule::EvenOdd => {
                let parent = (0..i).rev().find(|&j| encloses(&rings[j], ring));
                let level = parent.map_or(0, |j| depth[j] + 1);
                (parent.filter(|_| level % 2 == 1), level)
            }
            FillRule::NonZero if ring.counter_clockwise == solid_winding => (None, 0),
            FillRule::NonZero => (
                (0..i)
                    .rev()
                    .find(|&j| depth[j] == 0 && encloses(&rings[j], ring)),
                1,
            ),
        };
        match host {
            Some(j) => {
                shapes[shape_of[j]].add_hole(ring.path.clone());
                shape_of.push(shape_of[j]);
                depth.push(level);
            }
            None => {
                shape_of.push(shapes.len());
                shapes.push(Shape2D::new(ring.path.clone()));
                // A stray reverse-wound contour with no host is filled like any other solid.
                depth.push(if rule == FillRule::NonZero { 0 } else { level });
            }
        }
    }
    shapes
}

/// Whether `inner` lies inside `outer`, judged by a majority of sampled vertices so contours
/// that touch at a point are still classified correctly.
fn encloses(outer: &Ring, inner: &Ring) -> bool {
    if inner.min.cmplt(outer.min).any() || inner.max.cmpgt(outer.max).any() {
        return false;
    }
    let samples = inner.points.len().min(5);
    let step = (inner.points.len() / samples).max(1);
    let inside = (0..samples)
        .filter(|&k| contains_point(&outer.points, inner.points[k * step]))
        .count();
    inside * 2 > samples
}

/// Even-odd point-in-polygon test.
fn contains_point(ring: &[Vec2], p: Vec2) -> bool {
    let Some(mut prev) = ring.last().copied() else {
        return false;
    };
    let mut inside = false;
    for &cur in ring {
        if (cur.y > p.y) != (prev.y > p.y) {
            let t = (p.y - cur.y) / (prev.y - cur.y);
            if p.x < cur.x + t * (prev.x - cur.x) {
                inside = !inside;
            }
        }
        prev = cur;
    }
    inside
}
