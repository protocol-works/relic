//! Crease-aware vertex columns along a 2D polyline: the shared normal/UV layout behind extruded
//! side walls and lathe profiles.

use glam::Vec2;

/// One run of vertices sharing a polyline point, a unit normal, and a UV coordinate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Column {
    /// Index of the source point in the polyline.
    pub(crate) point: usize,
    /// Unit normal on the right-hand side of the direction of travel.
    pub(crate) normal: Vec2,
    /// Normalized arc length along the polyline (`0.0..=1.0`).
    pub(crate) u: f32,
}

/// A polyline split into normal-continuous [`Column`]s.
///
/// Corners turning less than the crease angle share one column with an averaged normal (smooth
/// shading); sharper corners get one column per adjacent edge (a hard edge). A closed ring always
/// splits at its first point so `u` can run `0.0..=1.0` without wrapping.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Columns {
    /// Every column, in order of travel.
    pub(crate) columns: Vec<Column>,
    /// `[start, end]` column indices of each polyline edge.
    pub(crate) edges: Vec<[u32; 2]>,
}

/// Right-hand unit normal of the edge `a → b`: outward for a counter-clockwise ring, and away
/// from the axis for a bottom-to-top lathe profile.
#[inline]
pub(crate) fn edge_normal(a: Vec2, b: Vec2) -> Vec2 {
    let d = b - a;
    Vec2::new(d.y, -d.x).normalize_or_zero()
}

/// Lays out the columns of `points` (a closed ring when `closed`, otherwise an open polyline).
/// `crease_cos` is the cosine of the largest corner angle that is still shaded smoothly.
pub(crate) fn polyline_columns(points: &[Vec2], closed: bool, crease_cos: f32) -> Columns {
    let n = points.len();
    let edge_count = if closed { n } else { n.saturating_sub(1) };
    if n < 2 || edge_count == 0 {
        return Columns::default();
    }

    let end_of = |edge: usize| (edge + 1) % n;
    let normals: Vec<Vec2> = (0..edge_count)
        .map(|k| edge_normal(points[k], points[end_of(k)]))
        .collect();
    let mut cumulative = Vec::with_capacity(edge_count + 1);
    cumulative.push(0.0_f32);
    for k in 0..edge_count {
        let prev = cumulative[k];
        cumulative.push(prev + points[k].distance(points[end_of(k)]));
    }
    let total = cumulative[edge_count].max(1e-12);

    // Normal shared by edges `a` and `b` at their common corner, if that corner is smooth.
    let smooth = |a: usize, b: usize| -> Option<Vec2> {
        (normals[a].dot(normals[b]) >= crease_cos)
            .then(|| (normals[a] + normals[b]).normalize_or(normals[a]))
    };

    let mut columns = Vec::with_capacity(edge_count * 2);
    let mut edges = Vec::with_capacity(edge_count);
    for k in 0..edge_count {
        let incoming = if k > 0 {
            Some(k - 1)
        } else if closed {
            Some(edge_count - 1)
        } else {
            None
        };
        let start_smooth = incoming.and_then(|p| smooth(p, k));
        let start = match (k, start_smooth) {
            // A smooth interior corner continues the previous edge's end column.
            (1.., Some(_)) => columns.len() as u32 - 1,
            _ => {
                columns.push(Column {
                    point: k,
                    normal: start_smooth.unwrap_or(normals[k]),
                    u: cumulative[k] / total,
                });
                columns.len() as u32 - 1
            }
        };

        let outgoing = if k + 1 < edge_count {
            Some(k + 1)
        } else if closed {
            Some(0)
        } else {
            None
        };
        columns.push(Column {
            point: end_of(k),
            normal: outgoing.and_then(|q| smooth(k, q)).unwrap_or(normals[k]),
            u: cumulative[k + 1] / total,
        });
        edges.push([start, columns.len() as u32 - 1]);
    }
    Columns { columns, edges }
}

/// Miter direction at every corner of a closed ring: offsetting point `i` by `miter[i] * d`
/// moves both adjacent edges outward by `d` (clamped to `√2 · d` at sharp spikes).
pub(crate) fn ring_miters(points: &[Vec2]) -> Vec<Vec2> {
    let n = points.len();
    (0..n)
        .map(|i| {
            let prev = edge_normal(points[(i + n - 1) % n], points[i]);
            let next = edge_normal(points[i], points[(i + 1) % n]);
            let denom = 1.0 + prev.dot(next);
            if denom <= 1e-6 {
                return prev;
            }
            let miter = (prev + next) / denom;
            let len_sq = miter.length_squared();
            if len_sq > 2.0 {
                miter * (2.0 / len_sq).sqrt()
            } else {
                miter
            }
        })
        .collect()
}
