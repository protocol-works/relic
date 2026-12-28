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

/// Compact 8-byte per-proxy metadata aligned with [`BroadphaseSoa`] lanes.
#[derive(Clone, Copy)]
struct ProxyMeta {
    id: RigidBodyId,
    is_dynamic: bool,
}

/// Pre-sorted, SoA-packed passive proxy table ready for vectorized active-vs-passive sweeps.
#[derive(Default)]
struct PackedPassiveSoa {
    s_min: Vec<f32>,
    s_max: Vec<f32>,
    o1_min: Vec<f32>,
    o1_max: Vec<f32>,
    o2_min: Vec<f32>,
    o2_max: Vec<f32>,
    prefix_max_s: Vec<f32>,
    meta: Vec<ProxyMeta>,
}

impl PackedPassiveSoa {
    #[inline]
    fn clear(&mut self) {
        self.s_min.clear();
        self.s_max.clear();
        self.o1_min.clear();
        self.o1_max.clear();
        self.o2_min.clear();
        self.o2_max.clear();
        self.prefix_max_s.clear();
        self.meta.clear();
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.meta.is_empty()
    }

    fn pack(&mut self, proxies: &[BroadphaseProxy], axis: usize, keys: &[(u32, u32)]) {
        let n = keys.len();
        self.clear();
        self.s_min.reserve(n);
        self.s_max.reserve(n);
        self.o1_min.reserve(n);
        self.o1_max.reserve(n);
        self.o2_min.reserve(n);
        self.o2_max.reserve(n);
        self.prefix_max_s.reserve(n);
        self.meta.reserve(n);
        let mut running_max = f32::NEG_INFINITY;
        for &(_, idx) in keys {
            let p = &proxies[idx as usize];
            let (s_min, s_max, o1_min, o1_max, o2_min, o2_max) = axis_bounds(&p.aabb, axis);
            self.s_min.push(s_min);
            self.s_max.push(s_max);
            self.o1_min.push(o1_min);
            self.o1_max.push(o1_max);
            self.o2_min.push(o2_min);
            self.o2_max.push(o2_max);
            self.meta.push(ProxyMeta {
                id: p.id,
                is_dynamic: p.body_type == BodyType::Dynamic,
            });
            running_max = running_max.max(s_max);
            self.prefix_max_s.push(running_max);
        }
    }
}

/// Cached static-body broadphase proxies and their sorted, wide-split SoA tables.
///
/// Rebuilt only when static bodies are added, removed, or mutated; steady-state substeps sweep
/// active dynamic/kinematic bodies directly against `regular` and `wide` in `O(active)` setup time.
#[derive(Default)]
pub(crate) struct StaticBroadphaseCache {
    proxies: Vec<BroadphaseProxy>,
    max_raw: u32,
    center_sum: [f64; 3],
    center_sq_sum: [f64; 3],
    cached_axis: Option<usize>,
    regular: PackedPassiveSoa,
    wide: PackedPassiveSoa,
    keys: Vec<(u32, u32)>,
    wide_keys: Vec<(u32, u32)>,
    extents: Vec<f32>,
}

impl StaticBroadphaseCache {
    pub(crate) fn clear(&mut self) {
        self.proxies.clear();
        self.max_raw = 0;
        self.center_sum = [0.0; 3];
        self.center_sq_sum = [0.0; 3];
        self.cached_axis = None;
        self.regular.clear();
        self.wide.clear();
    }

    #[inline]
    pub(crate) fn push(&mut self, proxy: BroadphaseProxy) {
        self.max_raw = self.max_raw.max(proxy.id.raw());
        let c = proxy.aabb.min + proxy.aabb.max;
        let cx = f64::from(c.x);
        let cy = f64::from(c.y);
        let cz = f64::from(c.z);
        self.center_sum[0] += cx;
        self.center_sum[1] += cy;
        self.center_sum[2] += cz;
        self.center_sq_sum[0] += cx * cx;
        self.center_sq_sum[1] += cy * cy;
        self.center_sq_sum[2] += cz * cz;
        self.proxies.push(proxy);
    }

    fn ensure_packed(&mut self, axis: usize) {
        if self.cached_axis == Some(axis) {
            return;
        }
        self.keys.clear();
        self.keys.reserve(self.proxies.len());
        for (i, p) in self.proxies.iter().enumerate() {
            self.keys
                .push((f32_to_sortable_u32(p.aabb.min[axis]), i as u32));
        }
        self.wide_keys.clear();
        if self.keys.len() >= MIN_PASSIVES_TO_SPLIT {
            let extent = |&(_, idx): &(u32, u32)| {
                let aabb = &self.proxies[idx as usize].aabb;
                aabb.max[axis] - aabb.min[axis]
            };
            self.extents.clear();
            self.extents.extend(self.keys.iter().map(extent));
            let middle = self.extents.len() / 2;
            let (_, median, _) = self.extents.select_nth_unstable_by(middle, f32::total_cmp);
            let limit = *median * WIDE_PASSIVE_FACTOR;
            let wide = &mut self.wide_keys;
            self.keys.retain(|key| {
                let is_wide = extent(key) > limit;
                if is_wide {
                    wide.push(*key);
                }
                !is_wide
            });
        }
        sort_sweep_keys(&self.proxies, &mut self.keys);
        self.regular.pack(&self.proxies, axis, &self.keys);
        if self.wide_keys.is_empty() {
            self.wide.clear();
        } else {
            sort_sweep_keys(&self.proxies, &mut self.wide_keys);
            self.wide.pack(&self.proxies, axis, &self.wide_keys);
        }
        self.cached_axis = Some(axis);
    }
}

/// Reusable Structure-of-Arrays AABB and counting-sort scratch buffers for SIMD sweep-and-prune.
#[derive(Default)]
pub(crate) struct BroadphaseSoa {
    s_min: Vec<f32>,
    s_max: Vec<f32>,
    o1_min: Vec<f32>,
    o1_max: Vec<f32>,
    o2_min: Vec<f32>,
    o2_max: Vec<f32>,
    prefix_max_s: Vec<f32>,
    meta: Vec<ProxyMeta>,
    active_keys: Vec<(u32, u32)>,
    passive_keys: Vec<(u32, u32)>,
    /// Passive proxies far wider than the rest along the sweep axis, swept on their own.
    wide_passive_keys: Vec<(u32, u32)>,
    extents: Vec<f32>,
    counts: Vec<u32>,
    pair_scratch: Vec<(RigidBodyId, RigidBodyId)>,
    /// Sweeps all passive proxies as one list.
    #[cfg(test)]
    single_passive_list: bool,
    /// Box tests the last active-against-passive sweep ran, counting every SIMD lane.
    #[cfg(test)]
    passive_tests: u64,
}

/// Passive proxies are swept as one list below this count.
const MIN_PASSIVES_TO_SPLIT: usize = 64;
/// How many times wider than the median passive proxy one must be to be swept separately.
const WIDE_PASSIVE_FACTOR: f32 = 8.0;

/// Maps an IEEE-754 `f32` to a `u32` whose unsigned integer ordering matches [`f32::total_cmp`].
#[inline]
fn f32_to_sortable_u32(v: f32) -> u32 {
    let bits = v.to_bits();
    if (bits & 0x8000_0000) != 0 {
        !bits
    } else {
        bits ^ 0x8000_0000
    }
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
#[cfg(test)]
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
fn pack_sorted_soa(
    proxies: &[BroadphaseProxy],
    axis: usize,
    keys: &[(u32, u32)],
    soa: &mut BroadphaseSoa,
    with_prefix_max: bool,
) {
    let n = keys.len();
    soa.s_min.clear();
    soa.s_max.clear();
    soa.o1_min.clear();
    soa.o1_max.clear();
    soa.o2_min.clear();
    soa.o2_max.clear();
    soa.meta.clear();
    soa.s_min.reserve(n);
    soa.s_max.reserve(n);
    soa.o1_min.reserve(n);
    soa.o1_max.reserve(n);
    soa.o2_min.reserve(n);
    soa.o2_max.reserve(n);
    soa.meta.reserve(n);
    if with_prefix_max {
        soa.prefix_max_s.clear();
        soa.prefix_max_s.reserve(n);
        let mut running_max = f32::NEG_INFINITY;
        for &(_, idx) in keys {
            let p = &proxies[idx as usize];
            let (s_min, s_max, o1_min, o1_max, o2_min, o2_max) = axis_bounds(&p.aabb, axis);
            soa.s_min.push(s_min);
            soa.s_max.push(s_max);
            soa.o1_min.push(o1_min);
            soa.o1_max.push(o1_max);
            soa.o2_min.push(o2_min);
            soa.o2_max.push(o2_max);
            soa.meta.push(ProxyMeta {
                id: p.id,
                is_dynamic: p.body_type == BodyType::Dynamic,
            });
            running_max = running_max.max(s_max);
            soa.prefix_max_s.push(running_max);
        }
    } else {
        for &(_, idx) in keys {
            let p = &proxies[idx as usize];
            let (s_min, s_max, o1_min, o1_max, o2_min, o2_max) = axis_bounds(&p.aabb, axis);
            soa.s_min.push(s_min);
            soa.s_max.push(s_max);
            soa.o1_min.push(o1_min);
            soa.o1_max.push(o1_max);
            soa.o2_min.push(o2_min);
            soa.o2_max.push(o2_max);
            soa.meta.push(ProxyMeta {
                id: p.id,
                is_dynamic: p.body_type == BodyType::Dynamic,
            });
        }
    }
}

#[inline]
fn sort_pairs_by_slot_indices(
    out_pairs: &mut [(RigidBodyId, RigidBodyId)],
    max_raw: u32,
    counts: &mut Vec<u32>,
    scratch: &mut Vec<(RigidBodyId, RigidBodyId)>,
) {
    let pair_count = out_pairs.len();
    if pair_count <= 1 {
        return;
    }
    let bucket_len = (max_raw as usize).saturating_add(1);
    if pair_count < 32 || bucket_len > 16_384 {
        out_pairs.sort_unstable_by_key(|(a, b)| (u64::from(a.raw()) << 32) | u64::from(b.raw()));
        return;
    }

    // Two-pass stable counting sort: pass 1 orders by `b.raw()`, pass 2 orders by `a.raw()`.
    counts.clear();
    counts.resize(bucket_len, 0);
    for &(_, b) in out_pairs.iter() {
        counts[b.raw() as usize] += 1;
    }
    let mut sum = 0_u32;
    for c in &mut counts[..bucket_len] {
        let cur = *c;
        *c = sum;
        sum += cur;
    }
    scratch.resize(pair_count, (RigidBodyId::SENTINEL, RigidBodyId::SENTINEL));
    for &pair in out_pairs.iter() {
        let pos = &mut counts[pair.1.raw() as usize];
        scratch[*pos as usize] = pair;
        *pos += 1;
    }

    counts[..bucket_len].fill(0);
    for &(a, _) in scratch.iter() {
        counts[a.raw() as usize] += 1;
    }
    sum = 0;
    for c in &mut counts[..bucket_len] {
        let cur = *c;
        *c = sum;
        sum += cur;
    }
    for &pair in scratch.iter() {
        let pos = &mut counts[pair.0.raw() as usize];
        out_pairs[*pos as usize] = pair;
        *pos += 1;
    }
}

#[inline]
fn sort_sweep_keys(proxies: &[BroadphaseProxy], keys: &mut [(u32, u32)]) {
    keys.sort_unstable_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| proxies[a.1 as usize].id.cmp(&proxies[b.1 as usize].id))
    });
}

/// Moves the few passive proxies that are far wider than the median along `axis`, such as floors
/// and terrain, into `wide_passive_keys`.
///
/// The sweep skips the passive proxies that end before an active one begins, but only up to the
/// first that does not. One floor in the list would keep it from skipping anything.
fn split_wide_passives(proxies: &[BroadphaseProxy], axis: usize, soa: &mut BroadphaseSoa) {
    soa.wide_passive_keys.clear();
    if soa.passive_keys.len() < MIN_PASSIVES_TO_SPLIT {
        return;
    }
    #[cfg(test)]
    if soa.single_passive_list {
        return;
    }
    let extent = |&(_, idx): &(u32, u32)| {
        let aabb = &proxies[idx as usize].aabb;
        aabb.max[axis] - aabb.min[axis]
    };
    soa.extents.clear();
    soa.extents.extend(soa.passive_keys.iter().map(extent));
    let middle = soa.extents.len() / 2;
    let (_, median, _) = soa.extents.select_nth_unstable_by(middle, f32::total_cmp);
    let limit = *median * WIDE_PASSIVE_FACTOR;
    let wide = &mut soa.wide_passive_keys;
    soa.passive_keys.retain(|key| {
        let is_wide = extent(key) > limit;
        if is_wide {
            wide.push(*key);
        }
        !is_wide
    });
}

/// Selects the coordinate axis `(0 = X, 1 = Y, 2 = Z)` with largest center-position variance
/// across `static_cache` and `dynamic_proxies` in `O(dynamic_proxies.len())` time.
#[inline]
fn select_sweep_axis_cached(
    dynamic_proxies: &[BroadphaseProxy],
    static_cache: &StaticBroadphaseCache,
) -> usize {
    let total = dynamic_proxies.len() + static_cache.proxies.len();
    if total == 0 {
        return 0;
    }
    let mut sum = static_cache.center_sum;
    let mut sq_sum = static_cache.center_sq_sum;
    for p in dynamic_proxies {
        let c = p.aabb.min + p.aabb.max;
        let cx = f64::from(c.x);
        let cy = f64::from(c.y);
        let cz = f64::from(c.z);
        sum[0] += cx;
        sum[1] += cy;
        sum[2] += cz;
        sq_sum[0] += cx * cx;
        sq_sum[1] += cy * cy;
        sq_sum[2] += cz * cz;
    }
    let inv_n = 1.0 / (total as f64);
    let var = [
        sq_sum[0] - sum[0] * sum[0] * inv_n,
        sq_sum[1] - sum[1] * sum[1] * inv_n,
        sq_sum[2] - sum[2] * sum[2] * inv_n,
    ];
    if var[1] > var[0] && var[1] >= var[2] {
        1
    } else if var[2] > var[0] && var[2] > var[1] {
        2
    } else {
        0
    }
}

/// Deterministic adaptive-axis sweep-and-prune broadphase using a pre-sorted
/// [`StaticBroadphaseCache`] so worlds with thousands of static bodies pay `O(dynamic)` setup
/// instead of re-sorting and re-packing static AABBs every substep.
pub(crate) fn sweep_and_prune_with_static_cache(
    dynamic_proxies: &[BroadphaseProxy],
    static_cache: &mut StaticBroadphaseCache,
    soa: &mut BroadphaseSoa,
    out_pairs: &mut Vec<(RigidBodyId, RigidBodyId)>,
) {
    out_pairs.clear();
    if dynamic_proxies.is_empty() || dynamic_proxies.len() + static_cache.proxies.len() < 2 {
        return;
    }

    let axis = select_sweep_axis_cached(dynamic_proxies, static_cache);
    soa.active_keys.clear();
    soa.passive_keys.clear();
    soa.active_keys.reserve(dynamic_proxies.len());
    let mut max_raw = static_cache.max_raw;
    for (i, p) in dynamic_proxies.iter().enumerate() {
        max_raw = max_raw.max(p.id.raw());
        let key = (f32_to_sortable_u32(p.aabb.min[axis]), i as u32);
        if is_active_proxy(p) {
            soa.active_keys.push(key);
        } else {
            soa.passive_keys.push(key);
        }
    }
    if soa.active_keys.is_empty() {
        return;
    }

    let mut active_keys = std::mem::take(&mut soa.active_keys);
    sort_sweep_keys(dynamic_proxies, &mut active_keys);
    pack_sorted_soa(dynamic_proxies, axis, &active_keys, soa, false);

    // 1. Active vs Active self-sweep.
    if soa.meta.len() >= 2 {
        sweep_active_self(soa, out_pairs);
    }

    // 2. Active vs Sleeping-Dynamic sweep (typically empty or tiny).
    #[cfg(test)]
    {
        soa.passive_tests = 0;
    }
    if !soa.passive_keys.is_empty() {
        split_wide_passives(dynamic_proxies, axis, soa);
        let mut passive_keys = std::mem::take(&mut soa.passive_keys);
        sweep_active_vs_passive(
            dynamic_proxies,
            axis,
            &active_keys,
            &mut passive_keys,
            soa,
            out_pairs,
        );
        soa.passive_keys = passive_keys;
        let mut wide_keys = std::mem::take(&mut soa.wide_passive_keys);
        sweep_active_vs_passive(
            dynamic_proxies,
            axis,
            &active_keys,
            &mut wide_keys,
            soa,
            out_pairs,
        );
        soa.wide_passive_keys = wide_keys;
    }

    // 3. Active vs Cached Static sweep (zero static sorting or packing in steady state).
    if !static_cache.proxies.is_empty() {
        static_cache.ensure_packed(axis);
        if !static_cache.regular.is_empty() {
            sweep_active_vs_packed(
                dynamic_proxies,
                axis,
                &active_keys,
                &static_cache.regular,
                out_pairs,
                #[cfg(test)]
                &mut soa.passive_tests,
            );
        }
        if !static_cache.wide.is_empty() {
            sweep_active_vs_packed(
                dynamic_proxies,
                axis,
                &active_keys,
                &static_cache.wide,
                out_pairs,
                #[cfg(test)]
                &mut soa.passive_tests,
            );
        }
    }

    soa.active_keys = active_keys;
    sort_pairs_by_slot_indices(out_pairs, max_raw, &mut soa.counts, &mut soa.pair_scratch);
}

fn sweep_active_self(soa: &BroadphaseSoa, out_pairs: &mut Vec<(RigidBodyId, RigidBodyId)>) {
    struct ActiveSelfDispatch<'a> {
        meta: &'a [ProxyMeta],
        s_min: &'a [f32],
        s_max: &'a [f32],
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
            let n = self.meta.len();
            let lane_width = core::mem::size_of::<S::f32s>() / core::mem::size_of::<f32>();
            let one_u32 = simd.splat_u32s(1);
            let zero_u32 = simd.splat_u32s(0);
            let mut hit_buf = [0_u32; 16];

            let (s_min_all, _) = S::as_simd_f32s(self.s_min);
            let (o1_min_all, _) = S::as_simd_f32s(self.o1_min);
            let (o1_max_all, _) = S::as_simd_f32s(self.o1_max);
            let (o2_min_all, _) = S::as_simd_f32s(self.o2_min);
            let (o2_max_all, _) = S::as_simd_f32s(self.o2_max);
            let simd_chunks = s_min_all.len();
            let simd_end = simd_chunks * lane_width;

            for i in 0..n {
                let a = self.meta[i];
                let max_s = self.s_max[i];
                let a_o1_min_s = self.o1_min[i];
                let a_o1_max_s = self.o1_max[i];
                let a_o2_min_s = self.o2_min[i];
                let a_o2_max_s = self.o2_max[i];

                let tail_start = i + 1;
                let c_start = if lane_width > 1 {
                    tail_start.div_ceil(lane_width)
                } else {
                    tail_start
                };
                let aligned_start = (c_start * lane_width).min(n);

                let mut hit_end = false;
                for j in tail_start..aligned_start {
                    if self.s_min[j] > max_s {
                        hit_end = true;
                        break;
                    }
                    let overlaps = (a_o1_min_s <= self.o1_max[j])
                        & (a_o1_max_s >= self.o1_min[j])
                        & (a_o2_min_s <= self.o2_max[j])
                        & (a_o2_max_s >= self.o2_min[j]);
                    if overlaps {
                        let b = self.meta[j];
                        if a.is_dynamic || b.is_dynamic {
                            let pair = if a.id < b.id {
                                (a.id, b.id)
                            } else {
                                (b.id, a.id)
                            };
                            self.out_pairs.push(pair);
                        }
                    }
                }
                if hit_end || aligned_start >= n {
                    continue;
                }

                if c_start < simd_chunks {
                    let a_max_s = simd.splat_f32s(max_s);
                    let a_o1_min = simd.splat_f32s(a_o1_min_s);
                    let a_o1_max = simd.splat_f32s(a_o1_max_s);
                    let a_o2_min = simd.splat_f32s(a_o2_min_s);
                    let a_o2_max = simd.splat_f32s(a_o2_max_s);

                    for c in c_start..simd_chunks {
                        let j = c * lane_width;
                        if self.s_min[j] > max_s {
                            hit_end = true;
                            break;
                        }
                        let s_ok = simd.less_than_or_equal_f32s(s_min_all[c], a_max_s);
                        let o1_ok = simd.and_m32s(
                            simd.less_than_or_equal_f32s(a_o1_min, o1_max_all[c]),
                            simd.greater_than_or_equal_f32s(a_o1_max, o1_min_all[c]),
                        );
                        let o2_ok = simd.and_m32s(
                            simd.less_than_or_equal_f32s(a_o2_min, o2_max_all[c]),
                            simd.greater_than_or_equal_f32s(a_o2_max, o2_min_all[c]),
                        );
                        let hit = simd.and_m32s(s_ok, simd.and_m32s(o1_ok, o2_ok));

                        if simd.first_true_m32s(hit) < lane_width {
                            let hit_u32 = simd.select_u32s(hit, one_u32, zero_u32);
                            let (buf_v, _) = S::as_mut_simd_u32s(&mut hit_buf[..lane_width]);
                            buf_v[0] = hit_u32;

                            for (lane, &is_hit) in hit_buf.iter().enumerate().take(lane_width) {
                                if is_hit != 0 {
                                    let b = self.meta[j + lane];
                                    if a.is_dynamic || b.is_dynamic {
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
                }

                if !hit_end {
                    let rem_start = aligned_start.max(simd_end);
                    for j in rem_start..n {
                        if self.s_min[j] > max_s {
                            break;
                        }
                        let overlaps = (a_o1_min_s <= self.o1_max[j])
                            & (a_o1_max_s >= self.o1_min[j])
                            & (a_o2_min_s <= self.o2_max[j])
                            & (a_o2_max_s >= self.o2_min[j]);
                        if overlaps {
                            let b = self.meta[j];
                            if a.is_dynamic || b.is_dynamic {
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
        }
    }

    Arch::new().dispatch(ActiveSelfDispatch {
        meta: soa.meta.as_slice(),
        s_min: soa.s_min.as_slice(),
        s_max: soa.s_max.as_slice(),
        o1_min: soa.o1_min.as_slice(),
        o1_max: soa.o1_max.as_slice(),
        o2_min: soa.o2_min.as_slice(),
        o2_max: soa.o2_max.as_slice(),
        out_pairs,
    });
}

/// Deterministic adaptive-axis sweep-and-prune broadphase returning canonical `(min_id, max_id)`
/// candidate pairs sorted in lexicographical [`RigidBodyId`] order.
#[cfg(test)]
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

    let axis = select_sweep_axis(proxies);
    soa.active_keys.clear();
    soa.passive_keys.clear();
    soa.active_keys.reserve(n);
    let mut max_raw = 0_u32;
    for (i, p) in proxies.iter().enumerate() {
        max_raw = max_raw.max(p.id.raw());
        let key = (f32_to_sortable_u32(p.aabb.min[axis]), i as u32);
        if is_active_proxy(p) {
            soa.active_keys.push(key);
        } else {
            soa.passive_keys.push(key);
        }
    }
    if soa.active_keys.is_empty() {
        return;
    }

    let mut active_keys = std::mem::take(&mut soa.active_keys);
    sort_sweep_keys(proxies, &mut active_keys);
    pack_sorted_soa(proxies, axis, &active_keys, soa, false);

    // 1. Active vs Active self-sweep (with scalar alignment prologue so 100% of tails hit SIMD).
    if soa.meta.len() >= 2 {
        sweep_active_self(soa, out_pairs);
    }

    // 2. Active vs Passive cross-sweep (zero passive-vs-passive comparisons).
    #[cfg(test)]
    {
        soa.passive_tests = 0;
    }
    split_wide_passives(proxies, axis, soa);
    let mut passive_keys = std::mem::take(&mut soa.passive_keys);
    sweep_active_vs_passive(
        proxies,
        axis,
        &active_keys,
        &mut passive_keys,
        soa,
        out_pairs,
    );
    soa.passive_keys = passive_keys;
    let mut wide_keys = std::mem::take(&mut soa.wide_passive_keys);
    sweep_active_vs_passive(proxies, axis, &active_keys, &mut wide_keys, soa, out_pairs);
    soa.wide_passive_keys = wide_keys;
    soa.active_keys = active_keys;

    // Live bodies have unique slot indices, so a two-pass counting sort by `(b.raw(), a.raw())`
    // matches full lexicographical `(a.id, b.id)` ordering in `O(slots + pairs)` time.
    sort_pairs_by_slot_indices(out_pairs, max_raw, &mut soa.counts, &mut soa.pair_scratch);
}

/// Emits every overlapping pair of an active proxy and one of `passive_keys`, which it sorts.
fn sweep_active_vs_passive(
    proxies: &[BroadphaseProxy],
    axis: usize,
    active_keys: &[(u32, u32)],
    passive_keys: &mut [(u32, u32)],
    soa: &mut BroadphaseSoa,
    out_pairs: &mut Vec<(RigidBodyId, RigidBodyId)>,
) {
    if passive_keys.is_empty() {
        return;
    }
    sort_sweep_keys(proxies, passive_keys);
    pack_sorted_soa(proxies, axis, passive_keys, soa, true);

    sweep_active_vs_passive_slices(
        proxies,
        axis,
        active_keys,
        soa.meta.as_slice(),
        soa.s_min.as_slice(),
        soa.s_max.as_slice(),
        soa.o1_min.as_slice(),
        soa.o1_max.as_slice(),
        soa.o2_min.as_slice(),
        soa.o2_max.as_slice(),
        soa.prefix_max_s.as_slice(),
        out_pairs,
        #[cfg(test)]
        &mut soa.passive_tests,
    );
}

fn sweep_active_vs_packed(
    proxies: &[BroadphaseProxy],
    axis: usize,
    active_keys: &[(u32, u32)],
    packed: &PackedPassiveSoa,
    out_pairs: &mut Vec<(RigidBodyId, RigidBodyId)>,
    #[cfg(test)] tests: &mut u64,
) {
    sweep_active_vs_passive_slices(
        proxies,
        axis,
        active_keys,
        packed.meta.as_slice(),
        packed.s_min.as_slice(),
        packed.s_max.as_slice(),
        packed.o1_min.as_slice(),
        packed.o1_max.as_slice(),
        packed.o2_min.as_slice(),
        packed.o2_max.as_slice(),
        packed.prefix_max_s.as_slice(),
        out_pairs,
        #[cfg(test)]
        tests,
    );
}

#[expect(
    clippy::too_many_arguments,
    reason = "SIMD active-vs-passive dispatch takes the SoA axis slices directly."
)]
fn sweep_active_vs_passive_slices(
    proxies: &[BroadphaseProxy],
    axis: usize,
    active_keys: &[(u32, u32)],
    passive_meta: &[ProxyMeta],
    s_min: &[f32],
    s_max: &[f32],
    o1_min: &[f32],
    o1_max: &[f32],
    o2_min: &[f32],
    o2_max: &[f32],
    prefix_max_s: &[f32],
    out_pairs: &mut Vec<(RigidBodyId, RigidBodyId)>,
    #[cfg(test)] tests: &mut u64,
) {
    struct ActivePassiveDispatch<'a> {
        proxies: &'a [BroadphaseProxy],
        active_keys: &'a [(u32, u32)],
        passive_meta: &'a [ProxyMeta],
        axis: usize,
        s_min: &'a [f32],
        s_max: &'a [f32],
        o1_min: &'a [f32],
        o1_max: &'a [f32],
        o2_min: &'a [f32],
        o2_max: &'a [f32],
        prefix_max_s: &'a [f32],
        out_pairs: &'a mut Vec<(RigidBodyId, RigidBodyId)>,
        #[cfg(test)]
        tests: &'a mut u64,
    }

    impl WithSimd for ActivePassiveDispatch<'_> {
        type Output = ();

        #[inline(always)]
        fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
            let m = self.passive_meta.len();
            let lane_width = core::mem::size_of::<S::f32s>() / core::mem::size_of::<f32>();
            let one_u32 = simd.splat_u32s(1);
            let zero_u32 = simd.splat_u32s(0);
            let mut hit_buf = [0_u32; 16];
            let mut p_first = 0_usize;

            let (s_min_all, _) = S::as_simd_f32s(self.s_min);
            let (s_max_all, _) = S::as_simd_f32s(self.s_max);
            let (o1_min_all, _) = S::as_simd_f32s(self.o1_min);
            let (o1_max_all, _) = S::as_simd_f32s(self.o1_max);
            let (o2_min_all, _) = S::as_simd_f32s(self.o2_min);
            let (o2_max_all, _) = S::as_simd_f32s(self.o2_max);
            let simd_chunks = s_min_all.len();
            let simd_end = simd_chunks * lane_width;

            for &(_, act_idx) in self.active_keys {
                let a = self.proxies[act_idx as usize];
                let a_dyn = a.body_type == BodyType::Dynamic;
                let (min_s, max_s, a_o1_min_s, a_o1_max_s, a_o2_min_s, a_o2_max_s) =
                    axis_bounds(&a.aabb, self.axis);
                // Advance lower cursor past passive proxies whose entire prefix ends before `min_s`.
                while p_first < m && self.prefix_max_s[p_first] < min_s {
                    p_first += 1;
                }
                if p_first >= m {
                    break;
                }

                let c_start = if lane_width > 1 {
                    p_first.div_ceil(lane_width)
                } else {
                    p_first
                };
                let aligned_start = (c_start * lane_width).min(m);
                let mut hit_end = false;
                for j in p_first..aligned_start {
                    if self.s_min[j] > max_s {
                        hit_end = true;
                        break;
                    }
                    #[cfg(test)]
                    {
                        *self.tests += 1;
                    }
                    let overlaps = (self.s_max[j] >= min_s)
                        & (a_o1_min_s <= self.o1_max[j])
                        & (a_o1_max_s >= self.o1_min[j])
                        & (a_o2_min_s <= self.o2_max[j])
                        & (a_o2_max_s >= self.o2_min[j]);
                    if overlaps {
                        let b = self.passive_meta[j];
                        if a_dyn || b.is_dynamic {
                            let pair = if a.id < b.id {
                                (a.id, b.id)
                            } else {
                                (b.id, a.id)
                            };
                            self.out_pairs.push(pair);
                        }
                    }
                }
                if hit_end || aligned_start >= m {
                    continue;
                }

                if c_start < simd_chunks {
                    let a_min_s = simd.splat_f32s(min_s);
                    let a_max_s = simd.splat_f32s(max_s);
                    let a_o1_min = simd.splat_f32s(a_o1_min_s);
                    let a_o1_max = simd.splat_f32s(a_o1_max_s);
                    let a_o2_min = simd.splat_f32s(a_o2_min_s);
                    let a_o2_max = simd.splat_f32s(a_o2_max_s);

                    for c in c_start..simd_chunks {
                        let j = c * lane_width;
                        if self.s_min[j] > max_s {
                            hit_end = true;
                            break;
                        }
                        #[cfg(test)]
                        {
                            *self.tests += lane_width as u64;
                        }
                        let s_ok = simd.and_m32s(
                            simd.less_than_or_equal_f32s(s_min_all[c], a_max_s),
                            simd.greater_than_or_equal_f32s(s_max_all[c], a_min_s),
                        );
                        let o1_ok = simd.and_m32s(
                            simd.less_than_or_equal_f32s(a_o1_min, o1_max_all[c]),
                            simd.greater_than_or_equal_f32s(a_o1_max, o1_min_all[c]),
                        );
                        let o2_ok = simd.and_m32s(
                            simd.less_than_or_equal_f32s(a_o2_min, o2_max_all[c]),
                            simd.greater_than_or_equal_f32s(a_o2_max, o2_min_all[c]),
                        );
                        let hit = simd.and_m32s(s_ok, simd.and_m32s(o1_ok, o2_ok));

                        if simd.first_true_m32s(hit) < lane_width {
                            let hit_u32 = simd.select_u32s(hit, one_u32, zero_u32);
                            let (buf_v, _) = S::as_mut_simd_u32s(&mut hit_buf[..lane_width]);
                            buf_v[0] = hit_u32;

                            for (lane, &is_hit) in hit_buf.iter().enumerate().take(lane_width) {
                                if is_hit != 0 {
                                    let b = self.passive_meta[j + lane];
                                    if a_dyn || b.is_dynamic {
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
                }

                if !hit_end {
                    let rem_start = aligned_start.max(simd_end);
                    for j in rem_start..m {
                        if self.s_min[j] > max_s {
                            break;
                        }
                        #[cfg(test)]
                        {
                            *self.tests += 1;
                        }
                        let overlaps = (self.s_max[j] >= min_s)
                            & (a_o1_min_s <= self.o1_max[j])
                            & (a_o1_max_s >= self.o1_min[j])
                            & (a_o2_min_s <= self.o2_max[j])
                            & (a_o2_max_s >= self.o2_min[j]);
                        if overlaps {
                            let b = self.passive_meta[j];
                            if a_dyn || b.is_dynamic {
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
        }
    }

    Arch::new().dispatch(ActivePassiveDispatch {
        proxies,
        active_keys,
        passive_meta,
        axis,
        s_min,
        s_max,
        o1_min,
        o1_max,
        o2_min,
        o2_max,
        prefix_max_s,
        out_pairs,
        #[cfg(test)]
        tests,
    });
}

#[cfg(test)]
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

    #[test]
    fn counting_sort_and_aligned_simd_tails_match_reference_on_dense_sparse_slot_ids() {
        let mut soa = BroadphaseSoa::default();
        let mut got = Vec::new();

        // Non-contiguous recycled slot indices, negative/zero/positive bounds, and >32 overlapping
        // pairs exercise `f32_to_sortable_u32`, unaligned 0..3 SIMD prologues, and two-pass pair
        // counting sort simultaneously.
        let mut proxies: Vec<BroadphaseProxy> = (0..180_u32)
            .map(|i| {
                let slot = i * 3 + (i % 2);
                let fi = i as f32;
                let center = Vec3::new(
                    (fi * 1.91).sin() * 2.2,
                    (fi * 1.37).cos() * 2.0,
                    (fi * 2.71).sin() * 2.2,
                );
                let body_type = match i % 6 {
                    0 => BodyType::Static,
                    1 => BodyType::Kinematic,
                    _ => BodyType::Dynamic,
                };
                let sleeping = body_type == BodyType::Dynamic && i % 5 == 0;
                BroadphaseProxy {
                    id: RigidBodyId::from_parts(slot, i % 4),
                    body_type,
                    sleeping,
                    aabb: Aabb::from_center_half(center, Vec3::splat(0.75)),
                }
            })
            .collect();

        let expected = reference_pairs(&proxies);
        assert!(
            expected.len() > 200,
            "dense test must exercise counting-sort path"
        );
        sweep_and_prune(&mut proxies, &mut soa, &mut got);
        assert_eq!(got, expected);
    }

    /// Props, sleepers and awake bodies spread along `axis`, among `giants` wide static bodies.
    fn level(count: u32, giants: u32, axis: usize, seed: i32) -> Vec<BroadphaseProxy> {
        use relic_core::math::hash;
        let length = count as f32 * 0.4;
        (0..count)
            .map(|i| {
                let at = |salt: i32| hash(i as i32, seed * 16 + salt) - 0.5;
                let mut center = Vec3::new(at(0), at(1), at(2)) * 6.0;
                center[axis] = at(3) * length;
                let mut half = Vec3::splat(0.3 + 0.4 * (at(4) + 0.5));
                let is_giant = i % (count / giants.max(1)) == 3 && giants > 0;
                if is_giant {
                    half = Vec3::splat(3.0);
                    half[axis] = length * (0.2 + 0.5 * (at(5) + 0.5));
                }
                BroadphaseProxy {
                    id: RigidBodyId::from_parts(i, 0),
                    body_type: match i % 8 {
                        _ if is_giant => BodyType::Static,
                        0 => BodyType::Dynamic,
                        1 => BodyType::Kinematic,
                        2 | 3 => BodyType::Dynamic,
                        _ => BodyType::Static,
                    },
                    sleeping: !is_giant && matches!(i % 8, 2 | 3),
                    aabb: Aabb::from_center_half(center, half),
                }
            })
            .collect()
    }

    #[test]
    fn wide_statics_change_no_pair_on_any_axis() {
        let mut soa = BroadphaseSoa::default();
        let mut got = Vec::new();
        for axis in 0..3 {
            for giants in [0, 1, 7] {
                for (seed, count) in [60, 90, 400, 1_100].into_iter().enumerate() {
                    let mut proxies = level(count, giants, axis, seed as i32);
                    assert_eq!(select_sweep_axis(&proxies), axis);
                    let expected = reference_pairs(&proxies);
                    assert!(!expected.is_empty());
                    sweep_and_prune(&mut proxies, &mut soa, &mut got);
                    assert_eq!(
                        got, expected,
                        "axis {axis}, {giants} giants, {count} bodies"
                    );
                }
            }
        }
    }

    #[test]
    fn a_floor_does_not_make_every_body_test_every_prop() {
        // 1,000 awake bodies over 5,000 props and one floor, 160 units wide.
        let mut proxies = vec![BroadphaseProxy {
            id: RigidBodyId::from_parts(0, 0),
            body_type: BodyType::Static,
            sleeping: false,
            aabb: Aabb::from_center_half(Vec3::new(0.0, -0.5, 0.0), Vec3::new(80.0, 0.5, 80.0)),
        }];
        for i in 1..=6_000_u32 {
            let at = |salt| relic_core::math::hash(i as i32, salt) * 144.0 - 72.0;
            proxies.push(BroadphaseProxy {
                id: RigidBodyId::from_parts(i, 0),
                body_type: if i % 6 == 0 {
                    BodyType::Dynamic
                } else {
                    BodyType::Static
                },
                sleeping: false,
                aabb: Aabb::from_center_half(Vec3::new(at(0), 0.3, at(1)), Vec3::splat(0.3)),
            });
        }
        let (mut soa, mut split, mut single) = (BroadphaseSoa::default(), Vec::new(), Vec::new());
        sweep_and_prune(&mut proxies, &mut soa, &mut split);
        let split_tests = soa.passive_tests;
        soa.single_passive_list = true;
        sweep_and_prune(&mut proxies, &mut soa, &mut single);
        let single_tests = soa.passive_tests;
        println!("box tests per pass: {single_tests} as one list, {split_tests} split");
        assert_eq!(split, single);
        assert!(
            split_tests * 10 <= single_tests,
            "{split_tests} against {single_tests}"
        );
    }

    #[test]
    fn static_cache_sweep_matches_full_sweep_across_axes_and_states() {
        let mut soa = BroadphaseSoa::default();
        let mut cache = StaticBroadphaseCache::default();
        let (mut expected, mut got) = (Vec::new(), Vec::new());
        for axis in 0..3 {
            for giants in [0, 1, 5] {
                let mut proxies = level(400, giants, axis, (axis as i32) * 17 + (giants as i32));
                sweep_and_prune(&mut proxies, &mut soa, &mut expected);

                cache.clear();
                let mut dynamic_proxies = Vec::new();
                for &p in &proxies {
                    if p.body_type == BodyType::Static {
                        cache.push(p);
                    } else {
                        dynamic_proxies.push(p);
                    }
                }
                // Run twice to exercise both cold pack and warm cached-SoA reuse.
                for pass in 0..2 {
                    sweep_and_prune_with_static_cache(
                        &dynamic_proxies,
                        &mut cache,
                        &mut soa,
                        &mut got,
                    );
                    assert_eq!(got, expected, "axis {axis}, {giants} giants, pass {pass}");
                }
            }
        }
    }
}
