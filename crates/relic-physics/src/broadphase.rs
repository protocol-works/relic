//! Deterministic adaptive-axis sweep-and-prune broadphase: which pairs of bodies are close enough
//! to hand to the narrowphase in [`crate::collide`].

use pulp::{Arch, Simd, WithSimd};
use relic_core::Aabb;

use crate::body::{BodyType, RigidBodyId};

/// Speculative broadphase AABB padding so resting contacts remain tracked cleanly across substeps.
pub(crate) const BROADPHASE_AABB_MARGIN: f32 = 1e-3;

/// Lightweight broadphase proxy for deterministic sweep-and-prune.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BroadphaseProxy {
    pub(crate) id: RigidBodyId,
    pub(crate) body_type: BodyType,
    pub(crate) sleeping: bool,
    pub(crate) aabb: Aabb,
}

/// Reusable Structure-of-Arrays AABB scratch buffers for variable-width SIMD sweep-and-prune.
#[derive(Default)]
pub(crate) struct BroadphaseSoa {
    s_min: Vec<f32>,
    s_max: Vec<f32>,
    o1_min: Vec<f32>,
    o1_max: Vec<f32>,
    o2_min: Vec<f32>,
    o2_max: Vec<f32>,
    prefix_max_s: Vec<f32>,
}

/// Returns `true` for bodies that can initiate contacts with other bodies (`Dynamic && !sleeping`,
/// or `Kinematic`). Passive bodies (`Static` or `Sleeping Dynamic`) never collide with each other.
#[inline]
fn is_active_proxy(p: &BroadphaseProxy) -> bool {
    match p.body_type {
        BodyType::Dynamic => !p.sleeping,
        BodyType::Kinematic => true,
        BodyType::Static => false,
    }
}

/// Selects the coordinate axis `(0 = X, 1 = Y, 2 = Z)` with largest center-position variance so
/// vertical stacks (`+Y`) and Z-corridors (`+Z`) avoid worst-case `O(N²)` overlap projection.
#[inline]
fn select_sweep_axis(proxies: &[BroadphaseProxy]) -> usize {
    let inv_n = 1.0 / (proxies.len() as f32);
    let mut sum = [0.0_f32; 3];
    for p in proxies {
        let c = p.aabb.min + p.aabb.max;
        sum[0] += c.x;
        sum[1] += c.y;
        sum[2] += c.z;
    }
    let mean = [sum[0] * inv_n, sum[1] * inv_n, sum[2] * inv_n];
    let mut var = [0.0_f32; 3];
    for p in proxies {
        let c = p.aabb.min + p.aabb.max;
        let dx = c.x - mean[0];
        let dy = c.y - mean[1];
        let dz = c.z - mean[2];
        var[0] += dx * dx;
        var[1] += dy * dy;
        var[2] += dz * dz;
    }
    if var[1] > var[0] && var[1] >= var[2] {
        1
    } else if var[2] > var[0] && var[2] > var[1] {
        2
    } else {
        0
    }
}

#[inline]
fn axis_bounds(aabb: &Aabb, axis: usize) -> (f32, f32, f32, f32, f32, f32) {
    match axis {
        1 => (
            aabb.min.y, aabb.max.y, aabb.min.x, aabb.max.x, aabb.min.z, aabb.max.z,
        ),
        2 => (
            aabb.min.z, aabb.max.z, aabb.min.x, aabb.max.x, aabb.min.y, aabb.max.y,
        ),
        _ => (
            aabb.min.x, aabb.max.x, aabb.min.y, aabb.max.y, aabb.min.z, aabb.max.z,
        ),
    }
}

#[inline]
fn pack_soa(proxies: &[BroadphaseProxy], axis: usize, soa: &mut BroadphaseSoa, with_s_max: bool) {
    let n = proxies.len();
    soa.s_min.clear();
    soa.o1_min.clear();
    soa.o1_max.clear();
    soa.o2_min.clear();
    soa.o2_max.clear();
    soa.s_min.reserve(n);
    soa.o1_min.reserve(n);
    soa.o1_max.reserve(n);
    soa.o2_min.reserve(n);
    soa.o2_max.reserve(n);
    if with_s_max {
        soa.s_max.clear();
        soa.s_max.reserve(n);
        soa.prefix_max_s.clear();
        soa.prefix_max_s.reserve(n);
        let mut running_max = f32::NEG_INFINITY;
        for p in proxies {
            let (s_min, s_max, o1_min, o1_max, o2_min, o2_max) = axis_bounds(&p.aabb, axis);
            soa.s_min.push(s_min);
            soa.s_max.push(s_max);
            soa.o1_min.push(o1_min);
            soa.o1_max.push(o1_max);
            soa.o2_min.push(o2_min);
            soa.o2_max.push(o2_max);
            running_max = running_max.max(s_max);
            soa.prefix_max_s.push(running_max);
        }
    } else {
        for p in proxies {
            let (s_min, _s_max, o1_min, o1_max, o2_min, o2_max) = axis_bounds(&p.aabb, axis);
            soa.s_min.push(s_min);
            soa.o1_min.push(o1_min);
            soa.o1_max.push(o1_max);
            soa.o2_min.push(o2_min);
            soa.o2_max.push(o2_max);
        }
    }
}

/// Deterministic adaptive-axis sweep-and-prune broadphase returning canonical `(min_id, max_id)`
/// candidate pairs sorted in lexicographical [`RigidBodyId`] order.
///
/// Partitions proxies in place into active (`Dynamic && !sleeping` or `Kinematic`) and passive
/// (`Static` or `Sleeping Dynamic`) sets so `Static–Static`, `Sleeping–Sleeping`, and
/// `Sleeping–Static` pairs are never compared. Picks the maximum-variance axis (`X`, `Y`, or `Z`)
/// to avoid `O(N²)` vertical-stack or corridor projection, and uses runtime-dispatched
/// [`pulp::Arch`] SoA SIMD overlap tests with zero steady-state allocations.
pub(crate) fn sweep_and_prune(
    proxies: &mut [BroadphaseProxy],
    soa: &mut BroadphaseSoa,
    out_pairs: &mut Vec<(RigidBodyId, RigidBodyId)>,
) {
    out_pairs.clear();
    let n = proxies.len();
    if n < 2 {
        return;
    }

    // Partition in place into `active = [..active_len]` and `passive = [active_len..]`.
    let mut active_len = 0_usize;
    for i in 0..n {
        if is_active_proxy(&proxies[i]) {
            proxies.swap(active_len, i);
            active_len += 1;
        }
    }
    if active_len == 0 {
        return;
    }

    let axis = select_sweep_axis(proxies);
    let (active, passive) = proxies.split_at_mut(active_len);

    active.sort_unstable_by(|a, b| {
        a.aabb.min[axis]
            .total_cmp(&b.aabb.min[axis])
            .then_with(|| a.id.cmp(&b.id))
    });

    // 1. Active vs Active self-sweep.
    if active.len() >= 2 {
        pack_soa(active, axis, soa, false);

        struct ActiveSelfDispatch<'a> {
            proxies: &'a [BroadphaseProxy],
            axis: usize,
            s_min: &'a [f32],
            o1_min: &'a [f32],
            o1_max: &'a [f32],
            o2_min: &'a [f32],
            o2_max: &'a [f32],
            out_pairs: &'a mut Vec<(RigidBodyId, RigidBodyId)>,
        }

        impl WithSimd for ActiveSelfDispatch<'_> {
            type Output = ();

            #[inline(always)]
            fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
                let n = self.proxies.len();
                let lane_width = core::mem::size_of::<S::f32s>() / core::mem::size_of::<f32>();
                let one_u32 = simd.splat_u32s(1);
                let zero_u32 = simd.splat_u32s(0);
                let mut hit_buf = [0_u32; 16];

                for i in 0..n {
                    let a = self.proxies[i];
                    let (_, max_s, a_o1_min_s, a_o1_max_s, a_o2_min_s, a_o2_max_s) =
                        axis_bounds(&a.aabb, self.axis);
                    let a_max_s = simd.splat_f32s(max_s);
                    let a_o1_min = simd.splat_f32s(a_o1_min_s);
                    let a_o1_max = simd.splat_f32s(a_o1_max_s);
                    let a_o2_min = simd.splat_f32s(a_o2_min_s);
                    let a_o2_max = simd.splat_f32s(a_o2_max_s);

                    let tail_start = i + 1;
                    let (s_min_v, _) = S::as_simd_f32s(&self.s_min[tail_start..n]);
                    let (o1_min_v, _) = S::as_simd_f32s(&self.o1_min[tail_start..n]);
                    let (o1_max_v, _) = S::as_simd_f32s(&self.o1_max[tail_start..n]);
                    let (o2_min_v, _) = S::as_simd_f32s(&self.o2_min[tail_start..n]);
                    let (o2_max_v, _) = S::as_simd_f32s(&self.o2_max[tail_start..n]);

                    let mut hit_end = false;
                    for c in 0..s_min_v.len() {
                        let j = tail_start + c * lane_width;
                        if self.s_min[j] > max_s {
                            hit_end = true;
                            break;
                        }
                        let s_ok = simd.less_than_or_equal_f32s(s_min_v[c], a_max_s);
                        let o1_ok = simd.and_m32s(
                            simd.less_than_or_equal_f32s(a_o1_min, o1_max_v[c]),
                            simd.greater_than_or_equal_f32s(a_o1_max, o1_min_v[c]),
                        );
                        let o2_ok = simd.and_m32s(
                            simd.less_than_or_equal_f32s(a_o2_min, o2_max_v[c]),
                            simd.greater_than_or_equal_f32s(a_o2_max, o2_min_v[c]),
                        );
                        let hit = simd.and_m32s(s_ok, simd.and_m32s(o1_ok, o2_ok));

                        if simd.first_true_m32s(hit) < lane_width {
                            let hit_u32 = simd.select_u32s(hit, one_u32, zero_u32);
                            let (buf_v, _) = S::as_mut_simd_u32s(&mut hit_buf[..lane_width]);
                            buf_v[0] = hit_u32;

                            for (lane, &is_hit) in hit_buf.iter().enumerate().take(lane_width) {
                                if is_hit != 0 {
                                    let b = self.proxies[j + lane];
                                    if should_collide_pair(
                                        a.body_type,
                                        a.sleeping,
                                        b.body_type,
                                        b.sleeping,
                                    ) {
                                        let pair = if a.id < b.id {
                                            (a.id, b.id)
                                        } else {
                                            (b.id, a.id)
                                        };
                                        self.out_pairs.push(pair);
                                    }
                                }
                            }
                        }

                        if self.s_min[j + lane_width - 1] > max_s {
                            hit_end = true;
                            break;
                        }
                    }

                    if !hit_end {
                        let rem_start = tail_start + s_min_v.len() * lane_width;
                        for b in &self.proxies[rem_start..n] {
                            let (b_s_min, _, b_o1_min, b_o1_max, b_o2_min, b_o2_max) =
                                axis_bounds(&b.aabb, self.axis);
                            if b_s_min > max_s {
                                break;
                            }
                            let overlaps = (a_o1_min_s <= b_o1_max)
                                & (a_o1_max_s >= b_o1_min)
                                & (a_o2_min_s <= b_o2_max)
                                & (a_o2_max_s >= b_o2_min);
                            if !overlaps {
                                continue;
                            }
                            if !should_collide_pair(
                                a.body_type,
                                a.sleeping,
                                b.body_type,
                                b.sleeping,
                            ) {
                                continue;
                            }
                            let pair = if a.id < b.id {
                                (a.id, b.id)
                            } else {
                                (b.id, a.id)
                            };
                            self.out_pairs.push(pair);
                        }
                    }
                }
            }
        }

        Arch::new().dispatch(ActiveSelfDispatch {
            proxies: active,
            axis,
            s_min: soa.s_min.as_slice(),
            o1_min: soa.o1_min.as_slice(),
            o1_max: soa.o1_max.as_slice(),
            o2_min: soa.o2_min.as_slice(),
            o2_max: soa.o2_max.as_slice(),
            out_pairs,
        });
    }

    // 2. Active vs Passive cross-sweep (zero passive-vs-passive comparisons).
    if !passive.is_empty() {
        passive.sort_unstable_by(|a, b| {
            a.aabb.min[axis]
                .total_cmp(&b.aabb.min[axis])
                .then_with(|| a.id.cmp(&b.id))
        });
        pack_soa(passive, axis, soa, true);

        struct ActivePassiveDispatch<'a> {
            active: &'a [BroadphaseProxy],
            passive: &'a [BroadphaseProxy],
            axis: usize,
            s_min: &'a [f32],
            s_max: &'a [f32],
            o1_min: &'a [f32],
            o1_max: &'a [f32],
            o2_min: &'a [f32],
            o2_max: &'a [f32],
            prefix_max_s: &'a [f32],
            out_pairs: &'a mut Vec<(RigidBodyId, RigidBodyId)>,
        }

        impl WithSimd for ActivePassiveDispatch<'_> {
            type Output = ();

            #[inline(always)]
            fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
                let m = self.passive.len();
                let lane_width = core::mem::size_of::<S::f32s>() / core::mem::size_of::<f32>();
                let one_u32 = simd.splat_u32s(1);
                let zero_u32 = simd.splat_u32s(0);
                let mut hit_buf = [0_u32; 16];
                let mut p_first = 0_usize;

                for &a in self.active {
                    let (min_s, max_s, a_o1_min_s, a_o1_max_s, a_o2_min_s, a_o2_max_s) =
                        axis_bounds(&a.aabb, self.axis);
                    // Advance lower cursor past passive proxies whose entire prefix ends before `min_s`.
                    while p_first < m && self.prefix_max_s[p_first] < min_s {
                        p_first += 1;
                    }
                    if p_first >= m {
                        break;
                    }

                    let a_min_s = simd.splat_f32s(min_s);
                    let a_max_s = simd.splat_f32s(max_s);
                    let a_o1_min = simd.splat_f32s(a_o1_min_s);
                    let a_o1_max = simd.splat_f32s(a_o1_max_s);
                    let a_o2_min = simd.splat_f32s(a_o2_min_s);
                    let a_o2_max = simd.splat_f32s(a_o2_max_s);

                    let (s_min_v, _) = S::as_simd_f32s(&self.s_min[p_first..m]);
                    let (s_max_v, _) = S::as_simd_f32s(&self.s_max[p_first..m]);
                    let (o1_min_v, _) = S::as_simd_f32s(&self.o1_min[p_first..m]);
                    let (o1_max_v, _) = S::as_simd_f32s(&self.o1_max[p_first..m]);
                    let (o2_min_v, _) = S::as_simd_f32s(&self.o2_min[p_first..m]);
                    let (o2_max_v, _) = S::as_simd_f32s(&self.o2_max[p_first..m]);

                    let mut hit_end = false;
                    for c in 0..s_min_v.len() {
                        let j = p_first + c * lane_width;
                        if self.s_min[j] > max_s {
                            hit_end = true;
                            break;
                        }
                        let s_ok = simd.and_m32s(
                            simd.less_than_or_equal_f32s(s_min_v[c], a_max_s),
                            simd.greater_than_or_equal_f32s(s_max_v[c], a_min_s),
                        );
                        let o1_ok = simd.and_m32s(
                            simd.less_than_or_equal_f32s(a_o1_min, o1_max_v[c]),
                            simd.greater_than_or_equal_f32s(a_o1_max, o1_min_v[c]),
                        );
                        let o2_ok = simd.and_m32s(
                            simd.less_than_or_equal_f32s(a_o2_min, o2_max_v[c]),
                            simd.greater_than_or_equal_f32s(a_o2_max, o2_min_v[c]),
                        );
                        let hit = simd.and_m32s(s_ok, simd.and_m32s(o1_ok, o2_ok));

                        if simd.first_true_m32s(hit) < lane_width {
                            let hit_u32 = simd.select_u32s(hit, one_u32, zero_u32);
                            let (buf_v, _) = S::as_mut_simd_u32s(&mut hit_buf[..lane_width]);
                            buf_v[0] = hit_u32;

                            for (lane, &is_hit) in hit_buf.iter().enumerate().take(lane_width) {
                                if is_hit != 0 {
                                    let b = self.passive[j + lane];
                                    if should_collide_pair(
                                        a.body_type,
                                        a.sleeping,
                                        b.body_type,
                                        b.sleeping,
                                    ) {
                                        let pair = if a.id < b.id {
                                            (a.id, b.id)
                                        } else {
                                            (b.id, a.id)
                                        };
                                        self.out_pairs.push(pair);
                                    }
                                }
                            }
                        }

                        if self.s_min[j + lane_width - 1] > max_s {
                            hit_end = true;
                            break;
                        }
                    }

                    if !hit_end {
                        let rem_start = p_first + s_min_v.len() * lane_width;
                        for b in &self.passive[rem_start..m] {
                            let (b_s_min, b_s_max, b_o1_min, b_o1_max, b_o2_min, b_o2_max) =
                                axis_bounds(&b.aabb, self.axis);
                            if b_s_min > max_s {
                                break;
                            }
                            let overlaps = (b_s_max >= min_s)
                                & (a_o1_min_s <= b_o1_max)
                                & (a_o1_max_s >= b_o1_min)
                                & (a_o2_min_s <= b_o2_max)
                                & (a_o2_max_s >= b_o2_min);
                            if !overlaps {
                                continue;
                            }
                            if !should_collide_pair(
                                a.body_type,
                                a.sleeping,
                                b.body_type,
                                b.sleeping,
                            ) {
                                continue;
                            }
                            let pair = if a.id < b.id {
                                (a.id, b.id)
                            } else {
                                (b.id, a.id)
                            };
                            self.out_pairs.push(pair);
                        }
                    }
                }
            }
        }

        Arch::new().dispatch(ActivePassiveDispatch {
            active,
            passive,
            axis,
            s_min: soa.s_min.as_slice(),
            s_max: soa.s_max.as_slice(),
            o1_min: soa.o1_min.as_slice(),
            o1_max: soa.o1_max.as_slice(),
            o2_min: soa.o2_min.as_slice(),
            o2_max: soa.o2_max.as_slice(),
            prefix_max_s: soa.prefix_max_s.as_slice(),
            out_pairs,
        });
    }

    // Live bodies have unique slot indices, so ordering by the packed index pair is the same as
    // ordering by the full ids, with one integer comparison instead of four.
    out_pairs.sort_unstable_by_key(|(a, b)| (u64::from(a.raw()) << 32) | u64::from(b.raw()));
}

#[inline]
fn should_collide_pair(type_a: BodyType, sleep_a: bool, type_b: BodyType, sleep_b: bool) -> bool {
    // At least one body must be Dynamic for contact forces to have an effect.
    if type_a != BodyType::Dynamic && type_b != BodyType::Dynamic {
        return false;
    }
    if sleep_a && sleep_b {
        return false;
    }
    if (sleep_a && type_b == BodyType::Static) || (sleep_b && type_a == BodyType::Static) {
        return false;
    }
    true
}

#[cfg(test)]
mod tests {
    use glam::Vec3;

    use super::*;

    fn reference_pairs(proxies: &[BroadphaseProxy]) -> Vec<(RigidBodyId, RigidBodyId)> {
        let mut expected = Vec::new();
        for i in 0..proxies.len() {
            for j in (i + 1)..proxies.len() {
                let a = proxies[i];
                let b = proxies[j];
                let overlap = a.aabb.min.x <= b.aabb.max.x
                    && a.aabb.max.x >= b.aabb.min.x
                    && a.aabb.min.y <= b.aabb.max.y
                    && a.aabb.max.y >= b.aabb.min.y
                    && a.aabb.min.z <= b.aabb.max.z
                    && a.aabb.max.z >= b.aabb.min.z;
                if overlap && should_collide_pair(a.body_type, a.sleeping, b.body_type, b.sleeping)
                {
                    let pair = if a.id < b.id {
                        (a.id, b.id)
                    } else {
                        (b.id, a.id)
                    };
                    expected.push(pair);
                }
            }
        }
        expected.sort_unstable_by_key(|(a, b)| (u64::from(a.raw()) << 32) | u64::from(b.raw()));
        expected
    }

    #[test]
    fn simd_sweep_and_prune_matches_reference_across_counts_and_states() {
        let mut soa = BroadphaseSoa::default();
        let mut got = Vec::new();

        for count in [0_usize, 1, 2, 3, 4, 5, 7, 13, 37, 64] {
            let mut proxies: Vec<BroadphaseProxy> = (0..count)
                .map(|i| {
                    let f = i as f32;
                    let center = Vec3::new(
                        (f * 3.17).sin() * 4.0,
                        (f * 2.31).cos() * 3.0,
                        (f * 1.73).sin() * 4.0,
                    );
                    let half = Vec3::new(
                        0.4 + (i % 4) as f32 * 0.35,
                        0.4 + (i % 3) as f32 * 0.35,
                        0.4 + (i % 5) as f32 * 0.25,
                    );
                    let body_type = match i % 5 {
                        0 => BodyType::Static,
                        1 => BodyType::Kinematic,
                        _ => BodyType::Dynamic,
                    };
                    let sleeping = body_type == BodyType::Dynamic && (i % 4 == 3);
                    BroadphaseProxy {
                        id: RigidBodyId::from_parts(i as u32, 0),
                        body_type,
                        sleeping,
                        aabb: Aabb::from_center_half(center, half),
                    }
                })
                .collect();

            let expected = reference_pairs(&proxies);
            sweep_and_prune(&mut proxies, &mut soa, &mut got);
            assert_eq!(got, expected, "mismatch for count={count}");
        }
    }

    #[test]
    fn adaptive_axis_handles_vertical_stacks_z_corridors_and_all_passive_worlds() {
        let mut soa = BroadphaseSoa::default();
        let mut got = Vec::new();

        // Tall vertical Y stack (all bodies share X=0, Z=0).
        let mut y_stack: Vec<BroadphaseProxy> = (0..40)
            .map(|i| BroadphaseProxy {
                id: RigidBodyId::from_parts(i, 0),
                body_type: if i == 0 {
                    BodyType::Static
                } else {
                    BodyType::Dynamic
                },
                sleeping: i > 0 && i % 3 == 0,
                aabb: Aabb::from_center_half(
                    Vec3::new(0.0, i as f32 * 0.95, 0.0),
                    Vec3::splat(0.5),
                ),
            })
            .collect();
        assert_eq!(select_sweep_axis(&y_stack), 1);
        let expected_y = reference_pairs(&y_stack);
        sweep_and_prune(&mut y_stack, &mut soa, &mut got);
        assert_eq!(got, expected_y);

        // Z-corridor with a giant floor and mixed active/kinematic/sleeping bodies.
        let mut z_corridor: Vec<BroadphaseProxy> = (0..50)
            .map(|i| BroadphaseProxy {
                id: RigidBodyId::from_parts(i, 0),
                body_type: match i {
                    0 => BodyType::Static,
                    k if k % 7 == 0 => BodyType::Kinematic,
                    _ => BodyType::Dynamic,
                },
                sleeping: i > 0 && i % 4 == 0,
                aabb: if i == 0 {
                    Aabb::from_center_half(Vec3::new(0.0, -0.5, 25.0), Vec3::new(5.0, 0.5, 40.0))
                } else {
                    Aabb::from_center_half(Vec3::new(0.0, 0.4, i as f32 * 0.9), Vec3::splat(0.5))
                },
            })
            .collect();
        assert_eq!(select_sweep_axis(&z_corridor), 2);
        let expected_z = reference_pairs(&z_corridor);
        sweep_and_prune(&mut z_corridor, &mut soa, &mut got);
        assert_eq!(got, expected_z);

        // All-passive world (static + sleeping) emits zero pairs immediately.
        let mut passive_only: Vec<BroadphaseProxy> = (0..20)
            .map(|i| BroadphaseProxy {
                id: RigidBodyId::from_parts(i, 0),
                body_type: if i % 2 == 0 {
                    BodyType::Static
                } else {
                    BodyType::Dynamic
                },
                sleeping: i % 2 == 1,
                aabb: Aabb::from_center_half(Vec3::ZERO, Vec3::splat(2.0)),
            })
            .collect();
        sweep_and_prune(&mut passive_only, &mut soa, &mut got);
        assert!(got.is_empty());
    }
}
