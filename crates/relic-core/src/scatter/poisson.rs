//! Deterministic Bridson fast 2D Poisson-disk blue-noise sampler ([`PoissonDisk2D`]) backed by an
//! `O(N)` open-addressed spatial hash grid, inter-layer footprint spatial grid, and seedable
//! [`crate::math::hash`] pseudo-random stream.

use std::f32::consts::{FRAC_1_SQRT_2, TAU};

use glam::Vec2;

use crate::math::{fract, hash};

/// Default Bridson candidate attempts (`k`) around each active point before retirement.
pub const DEFAULT_POISSON_ATTEMPTS: u32 = 30;
/// Minimum clamped Bridson candidate attempts (`k`).
pub const MIN_POISSON_ATTEMPTS: u32 = 4;
/// Maximum clamped Bridson candidate attempts (`k`).
pub const MAX_POISSON_ATTEMPTS: u32 = 128;
/// Default upper bound on generated points for a single [`PoissonDisk2D::generate`] call.
pub const DEFAULT_MAX_POISSON_POINTS: usize = 250_000;

/// Deterministic, zero-global-state RNG seeded by `u64` and evaluated via [`crate::math::hash`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ScatterRng {
    state: u64,
}

impl ScatterRng {
    /// Creates a deterministic stream from `seed` and `stream` salt.
    #[inline]
    pub(crate) const fn new(seed: u64, stream: u64) -> Self {
        let mixed = seed
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            .wrapping_add(stream.wrapping_mul(0xbf58_476d_1ce4_e5b9))
            ^ 0x94d0_49bb_1331_11eb;
        Self { state: mixed }
    }

    /// Advances the stream and returns a raw mixed 64-bit integer.
    #[inline]
    pub(crate) fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Advances the stream and returns a deterministic `u32`.
    #[inline]
    pub(crate) fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }

    /// Returns a deterministic uniform float in `[0.0, 1.0)` combining [`crate::math::hash`] on
    /// bounded small integers with 24-bit Weyl-mixed mantissa precision.
    #[inline]
    pub(crate) fn next_f32(&mut self) -> f32 {
        let z = self.next_u64();
        let a = ((z & 0x7ff) as i32) - 1024;
        let b = (((z >> 11) & 0x7ff) as i32) - 1024;
        let base = hash(a, b);
        let fine = ((z >> 40) as f32) * (1.0 / 16_777_216.0);
        fract(base + fine)
    }

    /// Returns a deterministic uniform float in `[lo, hi]`.
    #[inline]
    pub(crate) fn range_f32(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.next_f32()
    }

    /// Returns a deterministic index in `0..len` (returns `0` when `len <= 1`).
    #[inline]
    pub(crate) fn index(&mut self, len: usize) -> usize {
        if len <= 1 {
            0
        } else {
            (self.next_u64() % (len as u64)) as usize
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct HashSlot {
    cx: i32,
    cz: i32,
    point_index: u32,
}

const EMPTY_POINT: u32 = u32::MAX;

/// Open-addressed 2D spatial hash grid storing at most one Poisson-disk sample per `r / √2` cell.
struct SpatialHashGrid2D {
    slots: Vec<HashSlot>,
    mask: usize,
    len: usize,
    origin: Vec2,
    inv_cell_size: f32,
}

impl SpatialHashGrid2D {
    fn with_capacity(min: Vec2, cell_size: f32, expected_points: usize) -> Self {
        let cap = (expected_points.saturating_mul(2))
            .next_power_of_two()
            .max(64);
        Self {
            slots: vec![
                HashSlot {
                    cx: 0,
                    cz: 0,
                    point_index: EMPTY_POINT,
                };
                cap
            ],
            mask: cap - 1,
            len: 0,
            origin: min,
            inv_cell_size: 1.0 / cell_size.max(1e-6),
        }
    }

    #[inline]
    fn cell_coords(&self, p: Vec2) -> (i32, i32) {
        let rel = (p - self.origin) * self.inv_cell_size;
        (rel.x.floor() as i32, rel.y.floor() as i32)
    }

    #[inline]
    fn hash_coords(cx: i32, cz: i32) -> usize {
        let ux = (cx as u32 as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let uz = (cz as u32 as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let mut h = ux ^ uz;
        h ^= h >> 29;
        h as usize
    }

    fn grow(&mut self) {
        let new_cap = (self.slots.len().saturating_mul(2)).max(64);
        let new_mask = new_cap - 1;
        let mut next = vec![
            HashSlot {
                cx: 0,
                cz: 0,
                point_index: EMPTY_POINT,
            };
            new_cap
        ];
        for slot in &self.slots {
            if slot.point_index == EMPTY_POINT {
                continue;
            }
            let mut idx = Self::hash_coords(slot.cx, slot.cz) & new_mask;
            while next[idx].point_index != EMPTY_POINT {
                idx = (idx + 1) & new_mask;
            }
            next[idx] = *slot;
        }
        self.slots = next;
        self.mask = new_mask;
    }

    fn insert(&mut self, p: Vec2, point_index: u32) {
        if (self.len + 1) * 2 >= self.slots.len() {
            self.grow();
        }
        let (cx, cz) = self.cell_coords(p);
        let mut idx = Self::hash_coords(cx, cz) & self.mask;
        while self.slots[idx].point_index != EMPTY_POINT {
            if self.slots[idx].cx == cx && self.slots[idx].cz == cz {
                self.slots[idx].point_index = point_index;
                return;
            }
            idx = (idx + 1) & self.mask;
        }
        self.slots[idx] = HashSlot {
            cx,
            cz,
            point_index,
        };
        self.len += 1;
    }

    #[inline]
    fn get_cell(&self, cx: i32, cz: i32) -> Option<u32> {
        let mut idx = Self::hash_coords(cx, cz) & self.mask;
        loop {
            let slot = self.slots[idx];
            if slot.point_index == EMPTY_POINT {
                return None;
            }
            if slot.cx == cx && slot.cz == cz {
                return Some(slot.point_index);
            }
            idx = (idx + 1) & self.mask;
        }
    }

    /// Returns `true` when `candidate` sits at least `min_dist_sq.sqrt()` from every stored point.
    fn is_far_enough(&self, candidate: Vec2, points: &[Vec2], min_dist_sq: f32) -> bool {
        let (cx, cz) = self.cell_coords(candidate);
        for dz in -2..=2 {
            for dx in -2..=2 {
                if let Some(p_idx) = self.get_cell(cx + dx, cz + dz)
                    && let Some(&existing) = points.get(p_idx as usize)
                    && candidate.distance_squared(existing) < min_dist_sq
                {
                    return false;
                }
            }
        }
        true
    }
}

/// 2D spatial bucket grid tracking variable-radius physical trunk/rock footprints across layers.
pub(crate) struct FootprintGrid2D {
    origin: Vec2,
    inv_cell_size: f32,
    cols: i32,
    rows: i32,
    buckets: Vec<Vec<(Vec2, f32)>>,
    max_radius: f32,
}

impl FootprintGrid2D {
    pub(crate) fn new(min: Vec2, max: Vec2, cell_size: f32) -> Self {
        let cs = cell_size.max(0.5);
        let span = (max - min).max(Vec2::splat(cs));
        let cols = ((span.x / cs).ceil() as i32).clamp(1, 256);
        let rows = ((span.y / cs).ceil() as i32).clamp(1, 256);
        let eff_cs = (span.x / cols as f32).max(span.y / rows as f32).max(0.5);
        let final_cols = ((span.x / eff_cs).ceil() as i32 + 1).max(1);
        let final_rows = ((span.y / eff_cs).ceil() as i32 + 1).max(1);
        Self {
            origin: min,
            inv_cell_size: 1.0 / eff_cs,
            cols: final_cols,
            rows: final_rows,
            buckets: vec![Vec::new(); (final_cols * final_rows) as usize],
            max_radius: 0.0,
        }
    }

    #[inline]
    fn cell_of(&self, p: Vec2) -> (i32, i32) {
        let rel = (p - self.origin) * self.inv_cell_size;
        (
            (rel.x.floor() as i32).clamp(0, self.cols - 1),
            (rel.y.floor() as i32).clamp(0, self.rows - 1),
        )
    }

    pub(crate) fn insert(&mut self, xz: Vec2, radius: f32) {
        if radius <= 0.0 || !xz.is_finite() {
            return;
        }
        self.max_radius = self.max_radius.max(radius);
        let (cx, cz) = self.cell_of(xz);
        self.buckets[(cz * self.cols + cx) as usize].push((xz, radius));
    }

    pub(crate) fn overlaps(&self, xz: Vec2, extra_margin: f32) -> bool {
        if self.max_radius <= 0.0 {
            return false;
        }
        let reach = self.max_radius + extra_margin.max(0.0);
        let (cx0, cz0) = self.cell_of(xz - Vec2::splat(reach));
        let (cx1, cz1) = self.cell_of(xz + Vec2::splat(reach));
        for cz in cz0..=cz1 {
            let row = cz * self.cols;
            for cx in cx0..=cx1 {
                for &(obs_pos, obs_r) in &self.buckets[(row + cx) as usize] {
                    let min_sep = obs_r + extra_margin;
                    if xz.distance_squared(obs_pos) < min_sep * min_sep {
                        return true;
                    }
                }
            }
        }
        false
    }
}

/// Deterministic 2D Bridson fast Poisson-disk blue-noise sampler (`O(N)`).
///
/// Generates evenly distributed, organic 2D `(x, z)` sample positions inside `[min, max]` such
/// that no two points ever lie closer than [`Self::min_distance`]. Backed by an `O(N)` spatial
/// hash grid with cell width `min_distance / √2` and a seedable deterministic RNG free of clocks
/// or global state.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PoissonDisk2D {
    /// Minimum 2D corner `(min_x, min_z)` of the scatter domain.
    pub min: Vec2,
    /// Maximum 2D corner `(max_x, max_z)` of the scatter domain.
    pub max: Vec2,
    /// Minimum Euclidean distance (`> 0.0`) enforced between every pair of generated points.
    pub min_distance: f32,
    /// Candidate annulus attempts (`k`, default `30`) around each active sample.
    pub max_attempts: u32,
    /// Deterministic 64-bit generation seed.
    pub seed: u64,
    /// Hard upper bound on emitted points (default [`DEFAULT_MAX_POISSON_POINTS`]).
    pub max_points: usize,
}

impl Default for PoissonDisk2D {
    #[inline]
    fn default() -> Self {
        Self::centered(Vec2::splat(100.0), 4.0)
    }
}

impl PoissonDisk2D {
    /// Creates a 2D Poisson-disk sampler over `[min, max]` with minimum spacing `min_distance`.
    #[inline]
    #[must_use]
    pub fn new(min: Vec2, max: Vec2, min_distance: f32) -> Self {
        let a = sanitize_vec2(min, Vec2::splat(-50.0));
        let b = sanitize_vec2(max, Vec2::splat(50.0));
        Self {
            min: a.min(b),
            max: a.max(b),
            min_distance: sanitize_positive(min_distance, 1.0),
            max_attempts: DEFAULT_POISSON_ATTEMPTS,
            seed: 1,
            max_points: DEFAULT_MAX_POISSON_POINTS,
        }
    }

    /// Creates a 2D Poisson-disk sampler centered at `(0, 0)` spanning `[-extent/2, +extent/2]`.
    #[inline]
    #[must_use]
    pub fn centered(extent: Vec2, min_distance: f32) -> Self {
        let half = 0.5 * sanitize_vec2(extent, Vec2::splat(100.0)).abs();
        Self::new(-half, half, min_distance)
    }

    /// Sets the deterministic 64-bit generation seed.
    #[inline]
    #[must_use]
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Sets Bridson's per-point candidate attempts (`k`, clamped to `4..=128`).
    #[inline]
    #[must_use]
    pub fn with_max_attempts(mut self, attempts: u32) -> Self {
        self.max_attempts = attempts.clamp(MIN_POISSON_ATTEMPTS, MAX_POISSON_ATTEMPTS);
        self
    }

    /// Sets the maximum number of points emitted by [`Self::generate`].
    #[inline]
    #[must_use]
    pub const fn with_max_points(mut self, max_points: usize) -> Self {
        self.max_points = max_points;
        self
    }

    /// Runs Bridson's `O(N)` fast Poisson-disk algorithm and returns the generated 2D points.
    #[must_use]
    pub fn generate(&self) -> Vec<Vec2> {
        let a = sanitize_vec2(self.min, Vec2::ZERO);
        let b = sanitize_vec2(self.max, Vec2::ZERO);
        let lo = a.min(b);
        let hi = a.max(b);
        let span = hi - lo;
        let r = sanitize_positive(self.min_distance, 1.0);
        if self.max_points == 0 || (span.x <= 0.0 && span.y <= 0.0) {
            return Vec::new();
        }

        let k = self
            .max_attempts
            .clamp(MIN_POISSON_ATTEMPTS, MAX_POISSON_ATTEMPTS);
        let cell_size = (r * FRAC_1_SQRT_2).max(1e-5);
        let area = span.x.max(r) * span.y.max(r);
        let est = ((area / (r * r * 0.85)) as usize)
            .clamp(16, self.max_points.min(DEFAULT_MAX_POISSON_POINTS));

        let mut rng = ScatterRng::new(self.seed, 0x504f_4953_534f_4e32);
        let mut grid = SpatialHashGrid2D::with_capacity(lo, cell_size, est);
        let mut points = Vec::with_capacity(est);
        let mut active = Vec::with_capacity((est / 4).max(16));

        let first = Vec2::new(rng.range_f32(lo.x, hi.x), rng.range_f32(lo.y, hi.y));
        grid.insert(first, 0);
        points.push(first);
        active.push(0_u32);

        let r_inner = r * (1.0 + 1e-4);
        let r_outer = 2.0 * r;
        let r_inner_sq = r_inner * r_inner;
        let r_span_sq = r_outer * r_outer - r_inner_sq;
        let min_dist_sq = r * r;

        while !active.is_empty() && points.len() < self.max_points {
            let active_slot = rng.index(active.len());
            let parent = points[active[active_slot] as usize];
            let mut accepted = false;

            for _ in 0..k {
                let angle = rng.next_f32() * TAU;
                let radius = (r_inner_sq + rng.next_f32() * r_span_sq).sqrt();
                let (sin_a, cos_a) = angle.sin_cos();
                let cand = parent + Vec2::new(cos_a * radius, sin_a * radius);
                if cand.x < lo.x || cand.x > hi.x || cand.y < lo.y || cand.y > hi.y {
                    continue;
                }
                if grid.is_far_enough(cand, &points, min_dist_sq) {
                    let idx = points.len() as u32;
                    points.push(cand);
                    grid.insert(cand, idx);
                    active.push(idx);
                    accepted = true;
                    break;
                }
            }

            if !accepted {
                active.swap_remove(active_slot);
            }
        }

        points
    }
}

#[inline]
pub(crate) fn sanitize_vec2(v: Vec2, fallback: Vec2) -> Vec2 {
    if v.is_finite() { v } else { fallback }
}

#[inline]
pub(crate) fn sanitize_positive(v: f32, fallback: f32) -> f32 {
    if v.is_finite() && v > 1e-5 {
        v
    } else {
        fallback
    }
}
