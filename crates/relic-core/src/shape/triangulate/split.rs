//! The triangulator's last resort for a ring no ear can be clipped from: cut it apart where it
//! touches itself or along a diagonal, on a work budget.

use super::{Earcut, Pass, exactly_eq};

/// An edge of the ring as seen from one of its end points.
struct Spoke {
    /// Direction of the edge from the point, for sorting counter-clockwise.
    angle: f64,
    dx: f64,
    dy: f64,
    /// The ring node at the point that this edge belongs to.
    node: usize,
    /// Whether the ring leaves the point along this edge (it arrives along it otherwise).
    leaving: bool,
}

impl Spoke {
    /// Whether both edges run from the point in exactly the same direction.
    fn overlaps(&self, other: &Self) -> bool {
        exactly_eq(self.dx * other.dy, self.dy * other.dx)
            && self.dx * other.dx + self.dy * other.dy > 0.0
    }
}

impl Earcut {
    /// Separates the ring containing `start` wherever it passes through one point more than
    /// once, and clips the pieces. Returns `false` if nothing could be separated.
    ///
    /// Seen from such a point, every pass has an edge entering it and an edge leaving it, and
    /// the interior lies counter-clockwise of a leaving edge, up to the entering edge that
    /// closes it. Rejoining each leaving edge with that entering edge (see
    /// [`Self::corner_links`]) gives every corner of the interior a pass of its own without
    /// moving a point: shapes joined corner to corner come apart, the two sides of a hole
    /// bridge stay together, and a loop that is a hole stays attached to its outline. Costs
    /// `O(n log n)`.
    fn split_at_pinches(&mut self, start: usize) -> bool {
        let mut ring = Vec::new();
        let mut p = start;
        loop {
            ring.push(p);
            p = self.next(p);
            if p == start {
                break;
            }
        }
        self.split_work += ring.len() as u64;

        // Stable, so the passes through one position stay in ring order. Adding zero turns
        // `-0.0` into `0.0`: the two are one position, but `total_cmp` tells them apart.
        ring.sort_by(|&a, &b| {
            let ((ax, ay), (bx, by)) = (self.xy(a), self.xy(b));
            (ax + 0.0)
                .total_cmp(&(bx + 0.0))
                .then((ay + 0.0).total_cmp(&(by + 0.0)))
        });
        let mut relinked = false;
        let mut spokes = Vec::new();
        let mut links = Vec::new();
        let mut from = 0;
        while from < ring.len() {
            let mut to = from + 1;
            while to < ring.len() && self.same_position(ring[from], ring[to]) {
                to += 1;
            }
            if to - from > 1 {
                self.corner_links(&ring[from..to], &mut spokes, &mut links);
                for &(node, next) in &links {
                    self.nodes[node].next = next;
                    self.nodes[next].prev = node;
                }
                relinked |= !links.is_empty();
            }
            from = to;
        }
        if !relinked {
            return false;
        }

        // On input that runs along its own edges the pairing is not unique, and separating the
        // pieces again could undo it. The flag rules that out: whatever part of them still
        // cannot be clipped goes on to the diagonal search.
        let before = std::mem::replace(&mut self.separated, true);
        // The pieces are made of the ring's own nodes; walk each once to find where it starts.
        ring.sort_unstable();
        let mut seen = vec![false; ring.len()];
        let mut pieces = Vec::new();
        for (i, &node) in ring.iter().enumerate() {
            if seen[i] {
                continue;
            }
            pieces.push(node);
            let mut p = node;
            loop {
                if let Ok(at) = ring.binary_search(&p) {
                    seen[at] = true;
                }
                p = self.next(p);
                if p == node {
                    break;
                }
            }
        }
        for piece in pieces {
            let piece = self.filter_points(piece, None);
            self.clip(Some(piece), Pass::Strict);
        }
        self.separated = before;
        true
    }

    /// Works out how to rejoin the ring's passes through one point (`passes`, all at the same
    /// position): fills `links` with a `(node, new next)` pair for every pass that changes.
    /// The ring has been filtered by now, so every edge has a direction.
    ///
    /// Going counter-clockwise around the point, leaving and entering edges pair up like
    /// opening and closing brackets. Where the ring only touches itself they simply alternate;
    /// where it crosses itself they nest, and pairing them this way uncrosses it.
    fn corner_links(
        &self,
        passes: &[usize],
        spokes: &mut Vec<Spoke>,
        links: &mut Vec<(usize, usize)>,
    ) {
        spokes.clear();
        links.clear();
        let (x, y) = self.xy(passes[0]);
        for &node in passes {
            for (other, leaving) in [(self.prev(node), false), (self.next(node), true)] {
                let (ox, oy) = self.xy(other);
                // Adding zero turns `-0.0` into `0.0`, which `atan2` tells apart.
                let (dx, dy) = (ox - x + 0.0, oy - y + 0.0);
                spokes.push(Spoke {
                    angle: dy.atan2(dx),
                    dx,
                    dy,
                    node,
                    leaving,
                });
            }
        }
        spokes.sort_by(|a, b| a.angle.total_cmp(&b.angle));

        // Edges running along the same line have no order of their own. Two of them are the two
        // sides of a cut (a hole bridge) or of two regions sharing an edge: either way the
        // interior ends at the entering one and begins again at the leaving one. With three or
        // more on one line (a hole bridged along an edge of the outline) nothing here says which
        // belong together, so the point is left as it is for the diagonal search.
        let count = spokes.len();
        let mut from = 0;
        while from < count {
            let mut to = from + 1;
            while to < count && spokes[to - 1].overlaps(&spokes[to]) {
                to += 1;
            }
            if to - from > 2 {
                return;
            }
            spokes[from..to].sort_by_key(|spoke| spoke.leaving);
            from = to;
        }

        // Start where no corner is open, so that the brackets match up in one sweep.
        let (mut open, mut lowest, mut start) = (0_i32, 0_i32, 0);
        for (i, spoke) in spokes.iter().enumerate() {
            open += if spoke.leaving { 1 } else { -1 };
            if open <= lowest {
                (lowest, start) = (open, i + 1);
            }
        }
        let mut leaving = Vec::with_capacity(passes.len());
        for i in 0..count {
            let spoke = &spokes[(start + i) % count];
            if spoke.leaving {
                leaving.push(spoke.node);
            } else if let Some(out) = leaving.pop()
                && out != spoke.node
            {
                links.push((spoke.node, self.next(out)));
            }
        }
    }

    /// Splits the remaining ring at its pinches or, failing that, along a valid diagonal, and
    /// clips the pieces. Returns `false` when neither exists or the work budget is spent.
    pub(super) fn split_and_clip(&mut self, start: usize) -> bool {
        if !self.separated && self.split_at_pinches(start) {
            return true;
        }
        let mut a = start;
        loop {
            let mut b = self.next(self.next(a));
            while b != self.prev(a) {
                if self.split_work >= self.split_work_limit {
                    return false;
                }
                self.split_work += 1;
                if self.nodes[a].index != self.nodes[b].index && self.is_valid_diagonal(a, b) {
                    let c = self.split_polygon(a, b);
                    let a = self.filter_points(a, Some(self.next(a)));
                    let c = self.filter_points(c, Some(self.next(c)));
                    self.clip(Some(a), Pass::Strict);
                    self.clip(Some(c), Pass::Strict);
                    return true;
                }
                b = self.next(b);
            }
            a = self.next(a);
            if a == start {
                break;
            }
        }
        false
    }

    /// Whether the diagonal `a → b` lies inside the polygon without crossing any edge. Charges
    /// the ring nodes it visits to [`Self::split_work`].
    fn is_valid_diagonal(&mut self, a: usize, b: usize) -> bool {
        let (a_prev, a_next) = (self.prev(a), self.next(a));
        let (b_prev, b_next) = (self.prev(b), self.next(b));
        if self.nodes[a_next].index == self.nodes[b].index
            || self.nodes[a_prev].index == self.nodes[b].index
            || self.intersects_polygon(a, b)
        {
            return false;
        }
        let visible = self.locally_inside(a, b)
            && self.locally_inside(b, a)
            && self.middle_inside(a, b)
            && (self.area(a_prev, a, b_prev) != 0.0 || self.area(a, b_prev, b) != 0.0);
        let zero_length = self.same_position(a, b)
            && self.area(a_prev, a, a_next) > 0.0
            && self.area(b_prev, b, b_next) > 0.0;
        visible || zero_length
    }

    /// Whether the diagonal `a → b` crosses any edge of the ring containing `a`.
    fn intersects_polygon(&mut self, a: usize, b: usize) -> bool {
        let (ai, bi) = (self.nodes[a].index, self.nodes[b].index);
        let mut p = a;
        loop {
            self.split_work += 1;
            let next = self.next(p);
            let (pi, ni) = (self.nodes[p].index, self.nodes[next].index);
            if pi != ai && ni != ai && pi != bi && ni != bi && self.intersects(p, next, a, b) {
                return true;
            }
            p = next;
            if p == a {
                break;
            }
        }
        false
    }

    /// Whether the midpoint of the diagonal `a → b` lies inside the polygon (even-odd rule).
    fn middle_inside(&mut self, a: usize, b: usize) -> bool {
        let (ax, ay) = self.xy(a);
        let (bx, by) = self.xy(b);
        let (mx, my) = ((ax + bx) * 0.5, (ay + by) * 0.5);
        let mut inside = false;
        let mut p = a;
        loop {
            self.split_work += 1;
            let next = self.next(p);
            let (px, py) = self.xy(p);
            let (nx, ny) = self.xy(next);
            if (py > my) != (ny > my)
                && !exactly_eq(ny, py)
                && mx < (nx - px) * (my - py) / (ny - py) + px
            {
                inside = !inside;
            }
            p = next;
            if p == a {
                break;
            }
        }
        inside
    }
}
