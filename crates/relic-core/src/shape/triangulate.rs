//! Ear-clipping polygon triangulation with hole bridging.
//!
//! A port of the well-known "earcut" algorithm: holes are stitched into the outer ring through
//! mutually visible bridge vertices (leftmost hole first), then convex ears are clipped off the
//! resulting simple polygon. Degenerate input (collinear runs, duplicate points, touching or
//! locally self-intersecting rings) is handled by progressively more tolerant fallback passes
//! rather than by failing, so the result is always a best-effort triangulation.
//!
//! Cost: compact outlines clip in close to linear time, and every hole adds one pass over the
//! outer ring for its bridge. Outlines that wind around themselves cost more the tighter they
//! are wound, because few of their corners are ears at any one time: in a release build a
//! spiral band of 20 000 points takes well under a second with up to 50 turns but over half a
//! minute with 200. Triangulate outlines like that off the frame loop.
//!
//! The last fallback ([`split`]) handles a ring no ear can be clipped from. Outlines and holes
//! that keep clear of each other do not get there: a plate with thousands of separate holes is
//! clipped by ears alone. A ring that touches itself at vertices without crossing (shapes joined
//! corner to corner) is separated at those vertices in `O(n log n)`. Anything else (holes that
//! touch the outline or each other in ways the separation cannot settle, forced points and
//! edges in awkward places, self-crossing rings) needs a hunt for a diagonal to split along,
//! which would be cubic, so it runs on a work budget linear in the point count
//! ([`split_work_limit`]). A ring that still cannot be resolved when the budget runs out is left
//! partly untriangulated; that takes input of that kind with well over a thousand points. The
//! budget covers the hunt only. The ear-clipping passes before it stay quadratic on input that
//! has no ears, so a self-crossing zig-zag of 20 000 points still takes about a second and one
//! of 100 000 points half a minute.
//!
//! Unlike the reference algorithm, collinear boundary points are kept as triangle corners: every
//! input edge then appears as exactly one triangle edge, so extruded walls weld to their caps
//! without T-junctions.
//!
//! All predicates run in `f64` over a doubly linked ring of nodes stored in one arena `Vec`.

mod grid;
mod split;

use glam::Vec2;

use grid::Grid;

#[derive(Clone, Copy, Debug)]
struct Node {
    /// Index of the source vertex in the caller's flattened `contour ++ holes` point list.
    index: u32,
    x: f64,
    y: f64,
    prev: usize,
    next: usize,
    /// Marks a degenerate single-point hole that must survive collinear filtering.
    steiner: bool,
    /// Morton code of the node's quantized position (valid while a [`Grid`] is active).
    z: u32,
    /// Neighbors in Morton order within the ring currently being clipped.
    prev_z: Option<usize>,
    next_z: Option<usize>,
}

/// Rings with more points than this are clipped through a Morton-order spatial index, turning
/// the per-ear containment scan from linear in the ring size into a short local walk.
const SPATIAL_INDEX_THRESHOLD: usize = 80;

/// Smallest sine of a corner's turning angle for it to be clipped as an ear on the first pass.
/// Flatter corners are floating-point noise around a collinear point: clipping them would emit
/// zero-area slivers and orphan the point from the boundary edge it sits on.
const MIN_EAR_SINE: f64 = 1e-5;

/// Ring-node visits the splitting fallback may always spend: enough to search a ring of some
/// 150 points exhaustively, and about 20 ms of work, so that an outline made of many hostile
/// rings stays cheap as well.
const SPLIT_WORK_BASE: u64 = 1 << 22;

/// Additional ring-node visits granted to the splitting fallback per input point.
const SPLIT_WORK_PER_POINT: u64 = 4096;

/// Ring-node visits [`Earcut::split_and_clip`] may spend on a polygon of `point_count` points
/// before it stops looking for further diagonals.
pub(super) fn split_work_limit(point_count: usize) -> u64 {
    SPLIT_WORK_BASE.saturating_add((point_count as u64).saturating_mul(SPLIT_WORK_PER_POINT))
}

/// Triangulates the polygon bounded by `contour` minus the regions enclosed by `holes`.
///
/// Returns counter-clockwise triangles (in a `+Y`-up plane) indexing the flattened point list
/// `contour ++ holes[0] ++ holes[1] ++ …`. Ring winding is detected automatically, so rings may
/// be supplied in either orientation. A contour with fewer than three points yields nothing; a
/// one-point hole is kept as a forced interior vertex and a two-point hole as a forced edge.
///
/// Rings are expected not to cross themselves or each other. Such input is still triangulated
/// best-effort, but without a guarantee that every part is covered or that triangles do not
/// overlap.
///
/// Compact outlines take close to linear time. Tightly wound ones take far longer (a spiral
/// band of 20 000 points and 200 turns needs over half a minute in a release build), and so
/// does self-crossing input, which is quadratic: about a second for a zig-zag of 20 000 points.
/// Triangulate outlines like those off the frame loop.
pub fn triangulate_polygon(contour: &[Vec2], holes: &[Vec<Vec2>]) -> Vec<[u32; 3]> {
    let point_count = contour.len() + holes.iter().map(Vec::len).sum::<usize>();
    triangulate_within(contour, holes, split_work_limit(point_count)).0
}

/// [`triangulate_polygon`] with an explicit budget for the splitting fallback (see
/// [`split_work_limit`]); also reports the ring-node visits the fallback spent.
pub(super) fn triangulate_within(
    contour: &[Vec2],
    holes: &[Vec<Vec2>],
    split_work_limit: u64,
) -> (Vec<[u32; 3]>, u64) {
    let point_count = contour.len() + holes.iter().map(Vec::len).sum::<usize>();
    let mut earcut = Earcut {
        nodes: Vec::with_capacity(point_count + holes.len() * 2),
        triangles: Vec::with_capacity(point_count.saturating_sub(2) + holes.len() * 2),
        lenient: false,
        grid: (point_count > SPATIAL_INDEX_THRESHOLD)
            .then(|| {
                Grid::covering(std::iter::once(contour).chain(holes.iter().map(Vec::as_slice)))
            })
            .flatten(),
        order: Vec::new(),
        split_work: 0,
        split_work_limit,
        separated: false,
        forced_points: Vec::new(),
    };

    let Some(mut outer) = earcut.linked_ring(contour, 0, true) else {
        return (Vec::new(), 0);
    };
    if earcut.nodes[outer].next == earcut.nodes[outer].prev {
        return (Vec::new(), 0);
    }
    if !holes.is_empty() {
        outer = earcut.eliminate_holes(holes, contour.len() as u32, outer);
    }
    earcut.clip(Some(outer), Pass::Strict);
    (earcut.triangles, earcut.split_work)
}

/// Escalating tolerance of the ear-clipping loop when no further ear can be found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pass {
    /// Clip only strictly valid ears.
    Strict,
    /// Retry after removing collinear and duplicate points.
    Filtered,
    /// Retry after cutting off small local self-intersections.
    Cured,
}

struct Earcut {
    nodes: Vec<Node>,
    triangles: Vec<[u32; 3]>,
    /// When set, [`Earcut::filter_points`] also drops collinear points lying *between* their
    /// neighbors. Off by default so every input vertex stays a triangle corner and boundary
    /// edges match adjoining geometry exactly (no T-junctions); only enabled as a last resort
    /// for rings that cannot be triangulated otherwise.
    lenient: bool,
    /// Spatial index quantization, present only for large polygons.
    grid: Option<Grid>,
    /// Scratch buffer for sorting a ring into Morton order.
    order: Vec<usize>,
    /// Ring-node visits spent so far by [`Self::split_and_clip`].
    split_work: u64,
    /// Budget for [`Self::split_work`]; see [`split_work_limit`].
    split_work_limit: u64,
    /// Set while clipping rings that were separated at the points they pass more than once, so
    /// that no ring goes through that separation twice.
    separated: bool,
    /// Source indices of the one-point holes, ascending.
    forced_points: Vec<u32>,
}

/// Exact floating-point equality, intended: bridge and ring logic depends on coincident points.
#[inline]
fn exactly_eq(a: f64, b: f64) -> bool {
    a == b
}

/// Twice the signed area of the ring (positive when counter-clockwise in a `+Y`-up plane).
fn signed_area(points: &[Vec2]) -> f64 {
    let mut sum = 0.0_f64;
    let Some(mut prev) = points.last().copied() else {
        return 0.0;
    };
    for &p in points {
        sum += (f64::from(prev.x) - f64::from(p.x)) * (f64::from(p.y) + f64::from(prev.y));
        prev = p;
    }
    sum
}

/// Whether point `(px, py)` lies inside or on the boundary of the clockwise triangle `a, b, c`.
#[inline]
fn point_in_triangle(
    ax: f64,
    ay: f64,
    bx: f64,
    by: f64,
    cx: f64,
    cy: f64,
    px: f64,
    py: f64,
) -> bool {
    (cx - px) * (ay - py) >= (ax - px) * (cy - py)
        && (ax - px) * (by - py) >= (bx - px) * (ay - py)
        && (bx - px) * (cy - py) >= (cx - px) * (by - py)
}

#[inline]
fn sign(value: f64) -> i8 {
    if value > 0.0 {
        1
    } else if value < 0.0 {
        -1
    } else {
        0
    }
}

impl Earcut {
    #[inline]
    fn xy(&self, n: usize) -> (f64, f64) {
        (self.nodes[n].x, self.nodes[n].y)
    }

    #[inline]
    fn prev(&self, n: usize) -> usize {
        self.nodes[n].prev
    }

    #[inline]
    fn next(&self, n: usize) -> usize {
        self.nodes[n].next
    }

    /// Signed area of the corner `p → q → r` (negative for a convex, counter-clockwise turn).
    #[inline]
    fn area(&self, p: usize, q: usize, r: usize) -> f64 {
        let (px, py) = self.xy(p);
        let (qx, qy) = self.xy(q);
        let (rx, ry) = self.xy(r);
        (qy - py) * (rx - qx) - (qx - px) * (ry - qy)
    }

    #[inline]
    fn same_position(&self, a: usize, b: usize) -> bool {
        exactly_eq(self.nodes[a].x, self.nodes[b].x) && exactly_eq(self.nodes[a].y, self.nodes[b].y)
    }

    /// Links a new node for source vertex `index` after `last` (or as a one-node ring).
    fn insert_node(&mut self, index: u32, point: Vec2, last: Option<usize>) -> usize {
        let id = self.nodes.len();
        let mut node = Node {
            index,
            x: f64::from(point.x),
            y: f64::from(point.y),
            prev: id,
            next: id,
            steiner: false,
            z: 0,
            prev_z: None,
            next_z: None,
        };
        if let Some(last) = last {
            let after = self.nodes[last].next;
            node.next = after;
            node.prev = last;
            self.nodes.push(node);
            self.nodes[after].prev = id;
            self.nodes[last].next = id;
        } else {
            self.nodes.push(node);
        }
        id
    }

    #[inline]
    fn remove_node(&mut self, n: usize) {
        let Node {
            prev,
            next,
            prev_z,
            next_z,
            ..
        } = self.nodes[n];
        self.nodes[next].prev = prev;
        self.nodes[prev].next = next;
        if let Some(before) = prev_z {
            self.nodes[before].next_z = next_z;
        }
        if let Some(after) = next_z {
            self.nodes[after].prev_z = prev_z;
        }
    }

    /// Threads the ring containing `start` into Morton order for [`Self::is_ear`]'s local scan.
    fn index_ring(&mut self, start: usize) {
        let Some(grid) = self.grid else {
            return;
        };
        let mut order = std::mem::take(&mut self.order);
        order.clear();
        let mut p = start;
        loop {
            let (x, y) = self.xy(p);
            self.nodes[p].z = grid.z_order(x, y);
            order.push(p);
            p = self.next(p);
            if p == start {
                break;
            }
        }
        order.sort_by_key(|&n| self.nodes[n].z);
        for (i, &n) in order.iter().enumerate() {
            self.nodes[n].prev_z = i.checked_sub(1).map(|j| order[j]);
            self.nodes[n].next_z = order.get(i + 1).copied();
        }
        self.order = order;
    }

    /// Builds a circular doubly linked ring from `points` in the requested winding
    /// (`outer = true` yields a counter-clockwise ring, `false` a clockwise hole).
    fn linked_ring(&mut self, points: &[Vec2], offset: u32, outer: bool) -> Option<usize> {
        let mut last = None;
        if outer == (signed_area(points) > 0.0) {
            for (i, &p) in points.iter().enumerate() {
                last = Some(self.insert_node(offset + i as u32, p, last));
            }
        } else {
            for (i, &p) in points.iter().enumerate().rev() {
                last = Some(self.insert_node(offset + i as u32, p, last));
            }
        }
        let mut last = last?;
        let next = self.next(last);
        if next != last && self.same_position(last, next) {
            self.remove_node(last);
            last = next;
        }
        Some(last)
    }

    /// Whether `p` contributes no area: a repeat of its successor, the tip of a zero-width spike
    /// doubling back on itself, or (in [`Self::lenient`] mode) any collinear point.
    fn is_redundant(&self, p: usize) -> bool {
        let (prev, next) = (self.prev(p), self.next(p));
        if self.same_position(p, next) {
            return true;
        }
        if self.area(prev, p, next) != 0.0 {
            return false;
        }
        let (ax, ay) = self.xy(prev);
        let (bx, by) = self.xy(p);
        let (cx, cy) = self.xy(next);
        self.lenient || (bx - ax) * (cx - bx) + (by - ay) * (cy - by) < 0.0
    }

    /// Removes redundant nodes (see [`Self::is_redundant`]) between `start` and `end`.
    fn filter_points(&mut self, start: usize, end: Option<usize>) -> usize {
        let mut end = end.unwrap_or(start);
        let mut p = start;
        loop {
            let mut again = false;
            let (prev, next) = (self.prev(p), self.next(p));
            if !self.nodes[p].steiner && self.is_redundant(p) {
                self.remove_node(p);
                p = prev;
                end = prev;
                if p == self.next(p) {
                    break;
                }
                again = true;
            } else {
                p = next;
            }
            if !again && p == end {
                break;
            }
        }
        end
    }

    /// Clips ears off the ring containing `ear` until it is fully triangulated.
    fn clip(&mut self, ear: Option<usize>, pass: Pass) {
        let Some(mut ear) = ear else {
            return;
        };
        if pass == Pass::Strict {
            self.index_ring(ear);
        }
        let mut stop = ear;
        while self.prev(ear) != self.next(ear) {
            let prev = self.prev(ear);
            let next = self.next(ear);
            if self.is_ear(ear, pass == Pass::Strict) {
                self.triangles.push([
                    self.nodes[prev].index,
                    self.nodes[ear].index,
                    self.nodes[next].index,
                ]);
                self.remove_node(ear);
                // Skipping the next vertex leaves fewer sliver triangles.
                ear = self.next(next);
                stop = ear;
                continue;
            }
            ear = next;
            if ear == stop {
                match pass {
                    Pass::Strict => {
                        let filtered = self.filter_points(ear, None);
                        self.clip(Some(filtered), Pass::Filtered);
                    }
                    Pass::Filtered => {
                        let filtered = self.filter_points(ear, None);
                        let cured = self.cure_local_intersections(filtered);
                        self.clip(Some(cured), Pass::Cured);
                    }
                    Pass::Cured => {
                        if !self.split_and_clip(ear) && !self.lenient {
                            // Nothing conforming is left to try: give up exact boundary
                            // conformity for this ring and drop its collinear points.
                            self.lenient = true;
                            let filtered = self.filter_points(ear, None);
                            self.clip(Some(filtered), Pass::Strict);
                            self.lenient = false;
                        }
                    }
                }
                break;
            }
        }
    }

    /// Whether `ear` is a convex corner with no other ring vertex inside its triangle.
    ///
    /// With `reject_slivers`, corners flatter than [`MIN_EAR_SINE`] are left for a later pass.
    fn is_ear(&self, ear: usize, reject_slivers: bool) -> bool {
        let a = self.prev(ear);
        let c = self.next(ear);
        let area = self.area(a, ear, c);
        if area >= 0.0 {
            return false;
        }
        let (ax, ay) = self.xy(a);
        let (bx, by) = self.xy(ear);
        let (cx, cy) = self.xy(c);
        if reject_slivers
            && -area < MIN_EAR_SINE * (bx - ax).hypot(by - ay) * (cx - bx).hypot(cy - by)
        {
            return false;
        }
        let (x0, x1) = (ax.min(bx).min(cx), ax.max(bx).max(cx));
        let (y0, y1) = (ay.min(by).min(cy), ay.max(by).max(cy));

        // A reflex vertex inside (or on) the candidate triangle blocks the ear. The exception is
        // another copy of one of the triangle's own corners: the far side of a cut through that
        // vertex (a hole bridge, or a split). It blocks only if the ring enters the triangle
        // from there (see `enters_corner`); if it blocked always, a plate with many holes would
        // run out of ears and fall back on the far slower search for a diagonal. One-point
        // holes are left out of the exception: their two copies sit next to each other in the
        // ring, with no edge between them to judge by.
        let inside = |p: usize| -> bool {
            let (px, py) = self.xy(p);
            p != a
                && p != c
                && px >= x0
                && px <= x1
                && py >= y0
                && py <= y1
                && point_in_triangle(ax, ay, bx, by, cx, cy, px, py)
        };

        let Some(grid) = self.grid else {
            let mut p = self.next(c);
            while p != a {
                if inside(p) && self.blocks_ear(p, a, ear, c) {
                    return false;
                }
                p = self.next(p);
            }
            return true;
        };

        // Only nodes whose Morton code falls within the triangle's bounding box can be inside it.
        let (min_z, max_z) = (grid.z_order(x0, y0), grid.z_order(x1, y1));
        let mut cursor = self.nodes[ear].prev_z;
        while let Some(p) = cursor.filter(|&p| self.nodes[p].z >= min_z) {
            if inside(p) && self.blocks_ear(p, a, ear, c) {
                return false;
            }
            cursor = self.nodes[p].prev_z;
        }
        let mut cursor = self.nodes[ear].next_z;
        while let Some(p) = cursor.filter(|&p| self.nodes[p].z <= max_z) {
            if inside(p) && self.blocks_ear(p, a, ear, c) {
                return false;
            }
            cursor = self.nodes[p].next_z;
        }
        true
    }

    /// Whether `p`, a point inside or on the triangle `a`, `ear`, `c`, rules that ear out (see
    /// [`Self::is_ear`]). Kept out of line: the test before it runs for every point near every
    /// candidate ear, and this one only for the few that lie in the triangle.
    #[inline(never)]
    fn blocks_ear(&self, p: usize, a: usize, ear: usize, c: usize) -> bool {
        let index = self.nodes[p].index;
        let copy_of = [(a, ear, c), (ear, c, a), (c, a, ear)]
            .into_iter()
            .find(|&(at, _, _)| self.nodes[at].index == index && self.same_position(at, p))
            .filter(|_| self.forced_points.binary_search(&index).is_err());
        match copy_of {
            Some((at, from, to)) => self.enters_corner(p, at, from, to),
            None => self.area(self.prev(p), p, self.next(p)) >= 0.0,
        }
    }

    /// Whether the ring's pass through `p` blocks an ear whose triangle has a corner `at` at the
    /// same position, with `from` and `to` the triangle's other corners in ring order.
    ///
    /// It does if one of the edges at `p` points strictly into the triangle. It also does if
    /// the two edges run along the triangle's two sides: the triangle then fills everything the
    /// pass leaves out, which is what the ear of a zero-area leftover (a path walked there and
    /// back) looks like. An edge along one side only is the other face of a cut, such as a hole
    /// bridge, and leaves the ear alone.
    fn enters_corner(&self, p: usize, at: usize, from: usize, to: usize) -> bool {
        let (x, y) = self.xy(at);
        let along = |side: usize, towards: usize| -> bool {
            let ((sx, sy), (tx, ty)) = (self.xy(side), self.xy(towards));
            self.area(at, side, towards) == 0.0 && (sx - x) * (tx - x) + (sy - y) * (ty - y) > 0.0
        };
        let inside = |towards: usize| -> bool {
            self.area(at, from, towards) < 0.0 && self.area(at, towards, to) < 0.0
        };
        let on_a_side = |towards: usize| along(from, towards) || along(to, towards);
        let (prev, next) = (self.prev(p), self.next(p));
        inside(prev) || inside(next) || (on_a_side(prev) && on_a_side(next))
    }

    /// Cuts off small local self-intersections by emitting the triangle across them.
    fn cure_local_intersections(&mut self, start: usize) -> usize {
        let mut start = start;
        let mut p = start;
        loop {
            let a = self.prev(p);
            let p_next = self.next(p);
            let b = self.next(p_next);
            if !self.same_position(a, b)
                && self.intersects(a, p, p_next, b)
                && self.locally_inside(a, b)
                && self.locally_inside(b, a)
            {
                self.triangles.push([
                    self.nodes[a].index,
                    self.nodes[p].index,
                    self.nodes[b].index,
                ]);
                self.remove_node(p);
                self.remove_node(p_next);
                p = b;
                start = b;
            }
            p = self.next(p);
            if p == start {
                break;
            }
        }
        self.filter_points(p, None)
    }

    /// Stitches every hole into the outer ring, leftmost hole first.
    fn eliminate_holes(&mut self, holes: &[Vec<Vec2>], first_offset: u32, outer: usize) -> usize {
        let mut queue = Vec::with_capacity(holes.len());
        let mut offset = first_offset;
        for hole in holes {
            if let Some(list) = self.linked_ring(hole, offset, false) {
                if list == self.next(list) {
                    self.nodes[list].steiner = true;
                    self.forced_points.push(offset);
                }
                queue.push(self.leftmost(list));
            }
            offset += hole.len() as u32;
        }
        queue.sort_by(|&a, &b| self.nodes[a].x.total_cmp(&self.nodes[b].x));

        let mut outer = outer;
        for hole in queue {
            outer = self.eliminate_hole(hole, outer);
        }
        outer
    }

    fn eliminate_hole(&mut self, hole: usize, outer: usize) -> usize {
        let Some(bridge) = self.find_hole_bridge(hole, outer) else {
            return outer;
        };
        let bridge_reverse = self.split_polygon(bridge, hole);
        self.filter_points(bridge_reverse, Some(self.next(bridge_reverse)));
        self.filter_points(bridge, Some(self.next(bridge)))
    }

    /// Finds an outer-ring vertex visible from the hole's leftmost vertex (David Eberly's bridge).
    fn find_hole_bridge(&self, hole: usize, outer: usize) -> Option<usize> {
        let (hx, hy) = self.xy(hole);
        let mut qx = f64::NEG_INFINITY;
        let mut bridge: Option<usize> = None;

        // Cast a ray to the left of the hole vertex; the hit segment's leftmost endpoint is the
        // first candidate.
        let mut p = outer;
        loop {
            let next = self.next(p);
            let (px, py) = self.xy(p);
            let (nx, ny) = self.xy(next);
            if hy <= py && hy >= ny && !exactly_eq(ny, py) {
                let x = px + (hy - py) * (nx - px) / (ny - py);
                if x <= hx && x > qx {
                    qx = x;
                    let candidate = if px < nx { p } else { next };
                    if exactly_eq(x, hx) {
                        // The hole touches the outer segment.
                        return Some(candidate);
                    }
                    bridge = Some(candidate);
                }
            }
            p = next;
            if p == outer {
                break;
            }
        }
        let mut bridge = bridge?;

        // Any outer vertex inside the triangle (hole vertex, ray hit, candidate) blocks the view;
        // among those pick the one making the smallest angle with the ray.
        let stop = bridge;
        let (mx, my) = self.xy(bridge);
        let mut tan_min = f64::INFINITY;
        let mut p = bridge;
        loop {
            let (px, py) = self.xy(p);
            let (t0, t1) = if hy < my { (hx, qx) } else { (qx, hx) };
            if hx >= px
                && px >= mx
                && !exactly_eq(hx, px)
                && point_in_triangle(t0, hy, mx, my, t1, hy, px, py)
            {
                let tan = (hy - py).abs() / (hx - px);
                let (bx, _) = self.xy(bridge);
                if self.locally_inside(p, hole)
                    && (tan < tan_min
                        || (exactly_eq(tan, tan_min)
                            && (px > bx
                                || (exactly_eq(px, bx) && self.sector_contains(bridge, p)))))
                {
                    bridge = p;
                    tan_min = tan;
                }
            }
            p = self.next(p);
            if p == stop {
                break;
            }
        }
        Some(bridge)
    }

    /// Whether the sector at vertex `m` contains the sector at coincident vertex `p`.
    fn sector_contains(&self, m: usize, p: usize) -> bool {
        self.area(self.prev(m), m, self.prev(p)) < 0.0
            && self.area(self.next(p), m, self.next(m)) < 0.0
    }

    fn leftmost(&self, start: usize) -> usize {
        let mut p = start;
        let mut leftmost = start;
        loop {
            let (px, py) = self.xy(p);
            let (lx, ly) = self.xy(leftmost);
            if px < lx || (exactly_eq(px, lx) && py < ly) {
                leftmost = p;
            }
            p = self.next(p);
            if p == start {
                break;
            }
        }
        leftmost
    }

    /// Whether segments `p1 → q1` and `p2 → q2` intersect (including collinear overlap).
    fn intersects(&self, p1: usize, q1: usize, p2: usize, q2: usize) -> bool {
        let o1 = sign(self.area(p1, q1, p2));
        let o2 = sign(self.area(p1, q1, q2));
        let o3 = sign(self.area(p2, q2, p1));
        let o4 = sign(self.area(p2, q2, q1));
        (o1 != o2 && o3 != o4)
            || (o1 == 0 && self.on_segment(p1, p2, q1))
            || (o2 == 0 && self.on_segment(p1, q2, q1))
            || (o3 == 0 && self.on_segment(p2, p1, q2))
            || (o4 == 0 && self.on_segment(p2, q1, q2))
    }

    /// For collinear `p, q, r`: whether `q` lies on segment `p → r`.
    fn on_segment(&self, p: usize, q: usize, r: usize) -> bool {
        let (px, py) = self.xy(p);
        let (qx, qy) = self.xy(q);
        let (rx, ry) = self.xy(r);
        qx <= px.max(rx) && qx >= px.min(rx) && qy <= py.max(ry) && qy >= py.min(ry)
    }

    /// Whether the diagonal `a → b` starts out inside the polygon at vertex `a`.
    fn locally_inside(&self, a: usize, b: usize) -> bool {
        let (prev, next) = (self.prev(a), self.next(a));
        if self.area(prev, a, next) < 0.0 {
            self.area(a, b, next) >= 0.0 && self.area(a, prev, b) >= 0.0
        } else {
            self.area(a, b, prev) < 0.0 || self.area(a, next, b) < 0.0
        }
    }

    /// Links `a → b` with a pair of bridge edges, splitting one ring in two or merging a hole
    /// into its outer ring. Returns the duplicate of `b` that starts the second ring.
    fn split_polygon(&mut self, a: usize, b: usize) -> usize {
        let a2 = self.nodes.len();
        let b2 = a2 + 1;
        let a_next = self.next(a);
        let b_prev = self.prev(b);

        self.nodes.push(Node {
            prev: b2,
            next: a_next,
            steiner: false,
            prev_z: None,
            next_z: None,
            ..self.nodes[a]
        });
        self.nodes.push(Node {
            prev: b_prev,
            next: a2,
            steiner: false,
            prev_z: None,
            next_z: None,
            ..self.nodes[b]
        });

        self.nodes[a].next = b;
        self.nodes[b].prev = a;
        self.nodes[a_next].prev = a2;
        self.nodes[b_prev].next = b2;
        b2
    }
}
