//! Composite [`CurvePath`]: an ordered chain of curves evaluated as one arc-length-proportional
//! curve.

use std::sync::Arc;

use glam::{Vec2, Vec3};

use super::{ArcLengthTable, Curve, CurvePoint, DEFAULT_ARC_DIVISIONS, LineCurve, nearly_equal};

/// An ordered chain of connected curves evaluated as a single [`Curve`] (`THREE.CurvePath`).
///
/// The path parameter `t ∈ 0.0..=1.0` is proportional to distance along the whole chain, so a
/// long segment receives proportionally more of the parameter range than a short one. Segment
/// lengths and arc-length tables are cached as curves are pushed.
#[derive(Clone, Debug)]
pub struct CurvePath<V: CurvePoint> {
    curves: Vec<Arc<dyn Curve<V>>>,
    tables: Vec<ArcLengthTable>,
    /// Distance from the start of the path to the end of each curve.
    cumulative: Vec<f32>,
}

impl<V: CurvePoint> Default for CurvePath<V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<V: CurvePoint> CurvePath<V> {
    /// An empty path.
    pub fn new() -> Self {
        Self {
            curves: Vec::new(),
            tables: Vec::new(),
            cumulative: Vec::new(),
        }
    }

    /// Appends `curve` to the end of the path.
    pub fn push(&mut self, curve: impl Curve<V> + 'static) {
        self.push_shared(Arc::new(curve));
    }

    /// Appends an already reference-counted curve to the end of the path.
    pub fn push_shared(&mut self, curve: Arc<dyn Curve<V>>) {
        let table = curve.arc_lengths(DEFAULT_ARC_DIVISIONS);
        let end = self.total_length() + curve.length().max(0.0);
        self.curves.push(curve);
        self.tables.push(table);
        self.cumulative.push(end);
    }

    /// Builder form of [`Self::push`].
    #[must_use]
    pub fn with(mut self, curve: impl Curve<V> + 'static) -> Self {
        self.push(curve);
        self
    }

    /// Appends a straight segment from the path's end back to its start unless they already
    /// coincide (`THREE.CurvePath.closePath`).
    pub fn close(&mut self) {
        let (Some(first), Some(last)) = (self.curves.first(), self.curves.last()) else {
            return;
        };
        let start = first.point(0.0);
        let end = last.point(1.0);
        if !nearly_equal(start, end) {
            self.push(LineCurve::new(end, start));
        }
    }

    /// The chained curves in order.
    #[inline]
    pub fn curves(&self) -> &[Arc<dyn Curve<V>>] {
        &self.curves
    }

    /// Number of chained curves.
    #[inline]
    pub fn len(&self) -> usize {
        self.curves.len()
    }

    /// Whether the path has no curves.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.curves.is_empty()
    }

    /// Cached total length of every chained curve.
    #[inline]
    pub fn total_length(&self) -> f32 {
        self.cumulative.last().copied().unwrap_or(0.0)
    }

    /// First point of the path (`None` when empty).
    pub fn start(&self) -> Option<V> {
        self.curves.first().map(|c| c.point(0.0))
    }

    /// Last point of the path (`None` when empty).
    pub fn end(&self) -> Option<V> {
        self.curves.last().map(|c| c.point(1.0))
    }

    /// Whether the path's end coincides with its start.
    pub fn is_closed(&self) -> bool {
        match (self.start(), self.end()) {
            (Some(start), Some(end)) => nearly_equal(start, end),
            _ => false,
        }
    }

    /// Index of the curve holding path parameter `t` and the native parameter within it.
    fn locate(&self, t: f32) -> Option<(usize, f32)> {
        let last = self.curves.len().checked_sub(1)?;
        let total = self.total_length();
        if total <= 0.0 {
            return Some((0, 0.0));
        }
        let distance = t.clamp(0.0, 1.0) * total;
        let index = self
            .cumulative
            .partition_point(|&end| end < distance)
            .min(last);
        let begin = if index == 0 {
            0.0
        } else {
            self.cumulative[index - 1]
        };
        let span = self.cumulative[index] - begin;
        let u = if span > 0.0 {
            ((distance - begin) / span).clamp(0.0, 1.0)
        } else {
            0.0
        };
        Some((index, self.tables[index].t_at(u)))
    }
}

impl<V: CurvePoint> Curve<V> for CurvePath<V> {
    fn point(&self, t: f32) -> V {
        match self.locate(t) {
            Some((index, local)) => self.curves[index].point(local),
            None => V::ZERO,
        }
    }

    fn tangent(&self, t: f32) -> V {
        match self.locate(t) {
            Some((index, local)) => self.curves[index].tangent(local),
            None => V::ZERO,
        }
    }

    fn resolution(&self, divisions: u32) -> u32 {
        self.curves
            .iter()
            .map(|c| c.resolution(divisions))
            .fold(0_u32, u32::saturating_add)
            .max(1)
    }

    /// Flattens every chained curve at its own [`Curve::resolution`] for `divisions` (straight
    /// lines contribute only their endpoints) and drops the duplicate joint between neighbors.
    fn points(&self, divisions: u32) -> Vec<V> {
        let mut out: Vec<V> = Vec::new();
        for curve in &self.curves {
            for p in curve.points(curve.resolution(divisions)) {
                if out.last().is_none_or(|&last| !nearly_equal(last, p)) {
                    out.push(p);
                }
            }
        }
        out
    }

    #[inline]
    fn length(&self) -> f32 {
        self.total_length()
    }

    // The path parameter is already arc-length-proportional across and within segments.
    #[inline]
    fn point_at(&self, u: f32) -> V {
        self.point(u)
    }

    #[inline]
    fn tangent_at(&self, u: f32) -> V {
        self.tangent(u)
    }

    fn spaced_points(&self, divisions: u32) -> Vec<V> {
        let divisions = divisions.max(1);
        (0..=divisions)
            .map(|i| self.point(i as f32 / divisions as f32))
            .collect()
    }
}

/// Planar [`CurvePath`].
pub type CurvePath2 = CurvePath<Vec2>;
/// Spatial [`CurvePath`].
pub type CurvePath3 = CurvePath<Vec3>;
