//! [`Stroke`]s laid out for evaluation: segments in lanes of four, and an index over the plane
//! that a brush direction looks at, which finds the few strokes that touch a point.

use glam::Vec3;
use relic_core::Aabb;
use relic_core::math::smoothstep;

use super::relief::{FADE, Stroke, StrokePoint};

const LANES: usize = 4;
type Lane = [f32; LANES];

/// Segments this close to the closest one, in squared widths, share the result.
const SHARE: f32 = 0.12;
/// Squared widths at which a stroke has faded to nothing.
const FADE2: f32 = FADE * FADE;
/// Cells of the index along its longer side.
const CELLS: usize = 64;

/// Up to four segments of a stroke, by component.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Segments {
    from: [Lane; 3],
    /// Way to the end of the segment as the brush sees it, and its squared length.
    across: [Lane; 3],
    length2: Lane,
    width: Lane,
    widening: Lane,
}

/// What a segment adds that only matters where the stroke has not faded.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Rise {
    from: Vec3,
    way: Vec3,
    height: f32,
    growth: f32,
}

/// One stroke, ready to evaluate.
#[derive(Clone, Debug, PartialEq)]
struct Brush {
    direction: Vec3,
    bounds: Aabb,
    power: f32,
    half_power: f32,
    /// Height of the bell where it is cut off.
    floor: f32,
    reach: f32,
    /// Position along the direction behind which the stroke leaves everything alone.
    behind: f32,
    segments: Vec<Segments>,
    rises: Vec<Rise>,
}

impl Brush {
    fn new(stroke: &Stroke) -> Self {
        let direction = stroke.direction;
        let points = stroke.points.as_slice();
        // A single point is a segment without length.
        let single = [points, points].concat();
        let pairs = if points.len() == 1 { &single } else { points };
        let mut segments = vec![Segments::default(); pairs.len().saturating_sub(1).div_ceil(LANES)];
        let mut rises = Vec::with_capacity(pairs.len());
        for (i, pair) in pairs.windows(2).enumerate() {
            let (a, b): (&StrokePoint, &StrokePoint) = (&pair[0], &pair[1]);
            let way = b.position - a.position;
            let across = way - direction * way.dot(direction);
            let (group, lane) = (&mut segments[i / LANES], i % LANES);
            for axis in 0..3 {
                group.from[axis][lane] = a.position[axis];
                group.across[axis][lane] = across[axis];
            }
            group.length2[lane] = across.length_squared().max(1e-12);
            group.width[lane] = a.width;
            group.widening[lane] = b.width - a.width;
            rises.push(Rise {
                from: a.position,
                way,
                height: a.height,
                growth: b.height - a.height,
            });
        }
        let nearest = points
            .iter()
            .fold(f32::INFINITY, |m, p| m.min(p.position.dot(direction)));
        let half_power = 0.5 * stroke.power;
        Self {
            direction,
            bounds: stroke.bounds,
            power: stroke.power,
            half_power,
            floor: (-FADE2.powf(half_power)).exp(),
            reach: stroke.reach,
            // Slightly farther back than needed, which absorbs rounding.
            behind: nearest - 2.001 * stroke.reach - 1e-6 * nearest.abs(),
            segments,
            rises,
        }
    }

    /// Height added at `p` and its gradient.
    #[inline]
    fn eval(&self, p: Vec3) -> (f32, Vec3) {
        const NONE: (f32, Vec3) = (0.0, Vec3::ZERO);
        if !self.bounds.contains(p) {
            return NONE;
        }
        // The closest segments share the result. Taking only the closest one would tear the
        // surface open where a curved stroke is equally far on two sides.
        let mut weight = 0.0_f32;
        let mut raised = 0.0_f32;
        let mut slope = Vec3::ZERO;
        let mut nearest = f32::INFINITY;
        let mut touched = false;
        for (group, rises) in self.segments.iter().zip(self.rises.chunks(LANES)) {
            let near = group.measure(p, self.direction);
            for (lane, rise) in rises.iter().enumerate() {
                let q2 = near.q2[lane];
                if q2 > nearest + 12.0 * SHARE {
                    continue;
                }
                // Shares are relative to the closest segment so far, which keeps them
                // representable.
                let mut share = 1.0;
                if q2 < nearest {
                    let fade = (q2 - nearest) / SHARE;
                    if touched {
                        let fade = fade.exp();
                        (weight, raised, slope) = (weight * fade, raised * fade, slope * fade);
                    } else if fade > -40.0 {
                        weight *= fade.exp();
                    } else {
                        // Too little to change a sum that starts over at one.
                        weight = 0.0;
                    }
                    nearest = q2;
                } else if q2 > nearest {
                    share = ((nearest - q2) / SHARE).exp();
                }
                weight += share;
                if q2 >= FADE2 {
                    continue;
                }
                touched = true;
                let (t, width) = (near.t[lane], near.width[lane]);
                let depth = (p - rise.from - rise.way * t).dot(self.direction);
                let height = (rise.height + rise.growth * t)
                    * smoothstep(-2.0 * self.reach, -self.reach, depth);
                // A bell needs no power, which is by far the most common stroke.
                let q = if self.half_power.to_bits() == 1.0_f32.to_bits() {
                    q2
                } else {
                    q2.powf(self.half_power)
                };
                let bell = (-q).exp();
                raised += share * height * (bell - self.floor).max(0.0);
                if q2 > 1e-10 {
                    let steepness = -height * bell * self.power * q / (q2 * width * width);
                    let away =
                        Vec3::new(near.away[0][lane], near.away[1][lane], near.away[2][lane]);
                    slope += away * (share * steepness);
                }
            }
        }
        if !touched {
            return NONE;
        }
        let inv = 1.0 / weight.max(1e-20);
        (raised * inv, slope * inv)
    }
}

/// Where a point lies relative to four segments.
struct Near {
    t: Lane,
    away: [Lane; 3],
    width: Lane,
    /// Squared distance across the brush direction, in widths.
    q2: Lane,
}

impl Segments {
    /// Plain arithmetic on four lanes at once, which compiles to vector instructions.
    #[inline]
    fn measure(&self, p: Vec3, direction: Vec3) -> Near {
        let mut near = Near {
            t: [0.0; LANES],
            away: [[0.0; LANES]; 3],
            width: [0.0; LANES],
            q2: [0.0; LANES],
        };
        let [bx, by, bz] = &self.across;
        for i in 0..LANES {
            let rx = p.x - self.from[0][i];
            let ry = p.y - self.from[1][i];
            let rz = p.z - self.from[2][i];
            let along = rx * direction.x + ry * direction.y + rz * direction.z;
            let ax = rx - direction.x * along;
            let ay = ry - direction.y * along;
            let az = rz - direction.z * along;
            let t = ((ax * bx[i] + ay * by[i] + az * bz[i]) / self.length2[i]).clamp(0.0, 1.0);
            let ax = ax - bx[i] * t;
            let ay = ay - by[i] * t;
            let az = az - bz[i] * t;
            let width = (self.width[i] + self.widening[i] * t).max(1e-5);
            near.t[i] = t;
            near.away[0][i] = ax;
            near.away[1][i] = ay;
            near.away[2][i] = az;
            near.width[i] = width;
            near.q2[i] = (ax * ax + ay * ay + az * az) / (width * width);
        }
        near
    }
}

/// Strokes that follow one another and share a direction, indexed over the plane across it.
#[derive(Clone, Debug, PartialEq)]
struct Layer {
    direction: Vec3,
    axes: [Vec3; 2],
    /// Lowest corner of the index in the plane.
    lo: [f32; 2],
    inv_cell: f32,
    size: [usize; 2],
    /// Where the strokes of each cell start in `members`.
    first: Vec<u32>,
    /// Strokes that may touch the cells, ascending within each.
    members: Vec<u32>,
    brushes: Vec<Brush>,
}

impl Layer {
    fn new(direction: Vec3, strokes: &[&Stroke]) -> Self {
        let u = direction.any_orthonormal_vector();
        let axes = [u, direction.cross(u)];
        // What each segment covers: a capsule in the plane, seen as its ends and its radius.
        let flat = |p: Vec3| axes.map(|axis| p.dot(axis));
        let mut lo = [f32::INFINITY; 2];
        let mut hi = [f32::NEG_INFINITY; 2];
        for p in strokes.iter().flat_map(|s| &s.points) {
            let at = flat(p.position);
            let radius = FADE * p.width.max(1e-5);
            for k in 0..2 {
                lo[k] = lo[k].min(at[k] - radius);
                hi[k] = hi[k].max(at[k] + radius);
            }
        }
        let brushes: Vec<Brush> = strokes.iter().map(|s| Brush::new(s)).collect();
        if !(lo[0] <= hi[0] && lo[1] <= hi[1]) {
            (lo, hi) = ([0.0; 2], [0.0; 2]);
        }
        let largest = (0..2).fold(0.0_f32, |m, k| m.max(lo[k].abs()).max(hi[k].abs()));
        let cell = ((hi[0] - lo[0]).max(hi[1] - lo[1]) / CELLS as f32).max(1e-5);
        // Absorbs the rounding of every step between a point and its cell.
        let slack = 0.01 * cell + 4e-6 * largest;
        let lo = lo.map(|x| x - slack);
        let size = [0, 1].map(|k| ((hi[k] + slack - lo[k]) / cell) as usize + 1);

        let mut touched = vec![Vec::<u32>::new(); size[0] * size[1]];
        for (id, stroke) in (0_u32..).zip(strokes) {
            let points = &stroke.points;
            for i in 0..points.len().saturating_sub(1).max(points.len().min(1)) {
                let (a, b) = (points[i], points[(i + 1).min(points.len() - 1)]);
                let (from, to) = (flat(a.position), flat(b.position));
                let radius = FADE * a.width.max(b.width).max(1e-5) + slack;
                let range = |k: usize| {
                    let at = |x: f32| (((x - lo[k]) / cell).max(0.0) as usize).min(size[k] - 1);
                    at(from[k].min(to[k]) - radius)..=at(from[k].max(to[k]) + radius)
                };
                let way = [to[0] - from[0], to[1] - from[1]];
                let length2 = (way[0] * way[0] + way[1] * way[1]).max(1e-12);
                let within = radius + cell * std::f32::consts::FRAC_1_SQRT_2;
                for y in range(1) {
                    for x in range(0) {
                        let rel = [
                            lo[0] + (x as f32 + 0.5) * cell - from[0],
                            lo[1] + (y as f32 + 0.5) * cell - from[1],
                        ];
                        let t = ((rel[0] * way[0] + rel[1] * way[1]) / length2).clamp(0.0, 1.0);
                        let away = [rel[0] - way[0] * t, rel[1] - way[1] * t];
                        let members = &mut touched[y * size[0] + x];
                        if away[0] * away[0] + away[1] * away[1] <= within * within
                            && members.last() != Some(&id)
                        {
                            members.push(id);
                        }
                    }
                }
            }
        }
        let mut first = Vec::with_capacity(touched.len() + 1);
        first.push(0);
        let mut members = Vec::new();
        for cell in &touched {
            members.extend_from_slice(cell);
            first.push(members.len() as u32);
        }
        Self {
            direction,
            axes,
            lo,
            inv_cell: 1.0 / cell,
            size,
            first,
            members,
            brushes,
        }
    }

    /// Strokes that may touch `p`, in their order.
    #[inline]
    fn near(&self, p: Vec3) -> &[u32] {
        let x = (p.dot(self.axes[0]) - self.lo[0]) * self.inv_cell;
        let y = (p.dot(self.axes[1]) - self.lo[1]) * self.inv_cell;
        if !(x >= 0.0 && y >= 0.0) {
            return &[];
        }
        let (x, y) = (x as usize, y as usize);
        if x >= self.size[0] || y >= self.size[1] {
            return &[];
        }
        let cell = y * self.size[0] + x;
        &self.members[self.first[cell] as usize..self.first[cell + 1] as usize]
    }
}

/// All strokes of a relief.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct StrokeSet {
    layers: Vec<Layer>,
}

impl StrokeSet {
    pub(super) fn new(strokes: &[Stroke]) -> Self {
        let used: Vec<&Stroke> = strokes
            .iter()
            .filter(|s| s.points.iter().any(|p| p.height != 0.0))
            .collect();
        Self {
            layers: used
                .chunk_by(|a, b| a.direction == b.direction)
                .map(|run| Layer::new(run[0].direction, run))
                .collect(),
        }
    }

    /// Raises the surface of a volume with the distance `d` and gradient `g` at `p`.
    #[inline]
    pub(super) fn raise(&self, p: Vec3, (mut d, mut g): (f32, Vec3)) -> (f32, Vec3) {
        let facing = g;
        for layer in &self.layers {
            // A tool only bites where the surface faces it; on a flank it would smear.
            let share = smoothstep(0.05, 0.50, facing.dot(layer.direction));
            if share <= 0.0 {
                continue;
            }
            let depth = p.dot(layer.direction);
            for &id in layer.near(p) {
                let brush = &layer.brushes[id as usize];
                if depth < brush.behind {
                    continue;
                }
                let (height, slope) = brush.eval(p);
                d -= height * share;
                g -= slope * share;
            }
        }
        (d, g)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use relic_core::math::hash;

    /// Height of `stroke` at `p` and its gradient, one segment after the other and without any
    /// shortcut.
    fn reference(stroke: &Stroke, p: Vec3) -> (f32, Vec3) {
        if !stroke.bounds.contains(p) {
            return (0.0, Vec3::ZERO);
        }
        let across = |v: Vec3| v - stroke.direction * v.dot(stroke.direction);
        let half = 0.5 * stroke.power;
        let floor = (-(FADE * FADE).powf(half)).exp();
        let mut sum = (0.0_f32, 0.0_f32, Vec3::ZERO);
        let mut nearest = f32::INFINITY;
        let mut add = |a: &StrokePoint, b: &StrokePoint| {
            let rel = p - a.position;
            let (ap, ab) = (across(rel), across(b.position - a.position));
            let t = (ap.dot(ab) / ab.length_squared().max(1e-12)).clamp(0.0, 1.0);
            let away = ap - ab * t;
            let width = (a.width + (b.width - a.width) * t).max(1e-5);
            let q2 = away.length_squared() / (width * width);
            if q2 > nearest + 12.0 * SHARE {
                return;
            }
            if q2 < nearest {
                if nearest.is_finite() {
                    let fade = ((q2 - nearest) / SHARE).exp();
                    sum = (sum.0 * fade, sum.1 * fade, sum.2 * fade);
                }
                nearest = q2;
            }
            let share = ((nearest - q2) / SHARE).exp();
            sum.0 += share;
            if q2 >= FADE * FADE {
                return;
            }
            let depth = (rel - (b.position - a.position) * t).dot(stroke.direction);
            let height = (a.height + (b.height - a.height) * t)
                * smoothstep(-2.0 * stroke.reach, -stroke.reach, depth);
            let q = q2.powf(half);
            let bell = (-q).exp();
            sum.1 += share * height * (bell - floor).max(0.0);
            if q2 > 1e-10 {
                let slope = -height * bell * stroke.power * q / (q2 * width * width);
                sum.2 += away * (share * slope);
            }
        };
        match stroke.points.as_slice() {
            [] => return (0.0, Vec3::ZERO),
            [only] => add(only, only),
            points => points.windows(2).for_each(|pair| add(&pair[0], &pair[1])),
        }
        let inv = 1.0 / sum.0.max(1e-20);
        (sum.1 * inv, sum.2 * inv)
    }

    /// Strokes of one to seven points around the origin, most of them seen along `+Z`.
    fn scribble(count: i32) -> Vec<Stroke> {
        let h = |i: i32, k: i32| hash(i, k) - 0.5;
        (0..count)
            .map(|i| {
                let points = (0..1 + i % 7)
                    .map(|k| {
                        let at = |axis: i32| 0.1 * h(i, 5 * k + axis) + 0.02 * k as f32;
                        StrokePoint::new(
                            Vec3::new(at(0), at(1), 0.2 * at(2)),
                            0.002 + 0.02 * hash(i, 5 * k + 3),
                            0.02 * h(i, 5 * k + 4),
                        )
                    })
                    .collect();
                let direction = match i % 9 {
                    3 | 4 => Vec3::new(0.6, 0.2, 0.7),
                    _ => Vec3::Z,
                };
                Stroke::new(points, direction, 0.01).with_power(2.0 + 0.5 * (i % 3) as f32)
            })
            .collect()
    }

    /// The index may only leave out what adds nothing: not one bit may change, or characters
    /// would depend on how their strokes are looked up.
    #[test]
    fn looking_strokes_up_changes_nothing() {
        let strokes = scribble(50);
        let set = StrokeSet::new(&strokes);
        let mut touched = 0;
        for i in 0..20_000 {
            let r = |k: i32| hash(i, 1000 + k) - 0.5;
            let p = Vec3::new(r(0), r(1), 0.3 * r(2)) * 0.25;
            let facing = Vec3::new(r(3), r(4), r(5) + 0.4).normalize_or(Vec3::Z);
            let (mut d, mut g) = (r(6), facing);
            for stroke in &strokes {
                let share = smoothstep(0.05, 0.50, facing.dot(stroke.direction));
                if share > 0.0 {
                    let (height, slope) = reference(stroke, p);
                    d -= height * share;
                    g -= slope * share;
                }
            }
            assert_eq!(set.raise(p, (r(6), facing)), (d, g), "at {p}");
            touched += u32::from(g != facing);
        }
        assert!(touched > 5_000, "only {touched} points were near a stroke");
    }

    #[test]
    fn a_point_meets_only_the_strokes_around_it() {
        let dots: Vec<Stroke> = (0..100)
            .map(|i| {
                let at = Vec3::new((i % 10) as f32, (i / 10) as f32, 0.0) * 0.1;
                Stroke::new(vec![StrokePoint::new(at, 0.01, 0.01)], Vec3::Z, 0.05)
            })
            .collect();
        let set = StrokeSet::new(&dots);
        assert_eq!(set.layers.len(), 1);
        for (i, dot) in dots.iter().enumerate() {
            assert_eq!(set.layers[0].near(dot.points[0].position), [i as u32]);
        }
        assert!(set.layers[0].near(Vec3::splat(0.05)).is_empty());
        assert!(set.layers[0].near(Vec3::splat(-50.0)).is_empty());
    }

    #[test]
    fn strokes_without_points_or_height_do_nothing() {
        let flat = vec![StrokePoint::new(Vec3::ZERO, 0.01, 0.0)];
        let set = StrokeSet::new(&[
            Stroke::new(Vec::new(), Vec3::Z, 0.05),
            Stroke::new(flat, Vec3::Z, 0.05),
        ]);
        assert_eq!(set.raise(Vec3::ZERO, (0.5, Vec3::Z)), (0.5, Vec3::Z));
    }
}
