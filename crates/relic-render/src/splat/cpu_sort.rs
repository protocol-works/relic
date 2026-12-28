//! Fast CPU back-to-front 10+12-bit LSD radix sorter for [`super::SplatMesh`].
//!
//! Uses 22-bit monotonic float keys (`1` sign + `8` exponent + `13` mantissa bits, ~0.012%
//! relative depth precision), split into a 10-bit low digit (`1024` buckets, L1D-resident) and a
//! 12-bit high digit (`4096` buckets). Large clouds (`>= 65,536` splats on native targets) run
//! both SIMD projection/culling and bucket-partitioned radix scatter in parallel via
//! [`std::thread::scope`] with zero per-frame heap allocations and bit-identical output to the
//! single-threaded path.

use glam::{Mat4, Vec4};

use super::cull::{
    CpuSplatData, CullParams, HI_BITS, HI_BUCKETS, LO_BITS, LO_BUCKETS, LO_MASK, project_chunk_all,
    project_chunk_culled,
};

/// Maximum splat count whose index fits alongside a 12-bit digit inside one `u32` (`2^20`).
const MAX_COMPACT_SPLATS: usize = 1 << (32 - HI_BITS);
const COMPACT_INDEX_MASK: u32 = (MAX_COMPACT_SPLATS as u32) - 1;
/// Minimum splat count to engage multi-threaded sorting on native targets.
#[cfg(not(target_arch = "wasm32"))]
const PARALLEL_THRESHOLD: usize = 65_536;
/// Cap worker count to avoid excessive thread-spawn overhead on very high core-count systems.
#[cfg(not(target_arch = "wasm32"))]
const MAX_THREADS: usize = 10;

/// Reusable scratch buffers for allocation-free CPU depth sorting and pre-culling.
#[derive(Debug)]
pub(super) struct CpuSplatSorter {
    keys: Vec<u32>,
    indices: Vec<u32>,
    packed: Vec<u32>,
    #[cfg(not(target_arch = "wasm32"))]
    aux: Vec<u32>,
    entries_u64: Vec<u64>,
    order: Vec<u32>,
    hist_lo: Box<[u32; LO_BUCKETS]>,
    hist_hi: Box<[u32; HI_BUCKETS]>,
    #[cfg(not(target_arch = "wasm32"))]
    local_hists: Vec<Box<[u32; HI_BUCKETS]>>,
}

impl CpuSplatSorter {
    /// Creates an empty sorter; buffers grow lazily to the cloud size on first sort.
    pub(super) fn new() -> Self {
        Self {
            keys: Vec::new(),
            indices: Vec::new(),
            packed: Vec::new(),
            #[cfg(not(target_arch = "wasm32"))]
            aux: Vec::new(),
            entries_u64: Vec::new(),
            order: Vec::new(),
            hist_lo: Box::new([0; LO_BUCKETS]),
            hist_hi: Box::new([0; HI_BUCKETS]),
            #[cfg(not(target_arch = "wasm32"))]
            local_hists: Vec::new(),
        }
    }

    /// Projects, optionally frustum- and opacity-culls, and stably sorts `data` farthest-to-nearest
    /// along `depth_row`, returning the surviving splat indices in draw order.
    pub(super) fn sort(
        &mut self,
        data: &CpuSplatData,
        depth_row: Vec4,
        proj: &Mat4,
        clip_from_model: &Mat4,
        side_planes: &[Vec4; 4],
        clip_mask: u8,
        needs_opacity_filter: bool,
        min_opacity: f32,
    ) -> &[u32] {
        let n = data.len();
        if n == 0 {
            self.order.clear();
            return &self.order;
        }
        let params = CullParams::new(
            depth_row,
            proj,
            clip_from_model,
            side_planes,
            clip_mask,
            needs_opacity_filter,
            min_opacity,
        );

        #[cfg(not(target_arch = "wasm32"))]
        if (PARALLEL_THRESHOLD..=MAX_COMPACT_SPLATS).contains(&n) {
            let threads = std::thread::available_parallelism()
                .map_or(1, std::num::NonZeroUsize::get)
                .min(MAX_THREADS);
            if threads >= 2 {
                self.sort_parallel(data, &params, threads);
                return &self.order;
            }
        }

        self.sort_single(data, &params);
        &self.order
    }

    /// Single-threaded projection + fused histogram + 2-pass 10+12-bit LSD radix scatter.
    fn sort_single(&mut self, data: &CpuSplatData, params: &CullParams) {
        let n = data.len();
        self.hist_lo.fill(0);
        self.hist_hi.fill(0);
        if self.keys.len() < n {
            self.keys.resize(n, 0);
        }

        let has_indices = params.needs_cull();
        if has_indices && self.indices.len() < n {
            self.indices.resize(n, 0);
        }

        let visible = if !has_indices {
            project_chunk_all(
                &data.pos_x,
                &data.pos_y,
                &data.pos_z,
                params.depth_row,
                &mut self.keys[..n],
                Some(&mut self.hist_lo),
                &mut self.hist_hi,
            );
            n
        } else {
            project_chunk_culled(
                data,
                0..n,
                params,
                &mut self.keys[..n],
                &mut self.indices[..n],
                Some(&mut self.hist_lo),
                &mut self.hist_hi,
            )
        };

        if visible == 0 {
            self.order.clear();
            return;
        }
        self.radix_scatter_single(visible, n, has_indices);
    }

    /// Multi-threaded projection + bucket-partitioned radix sort (100% safe, zero per-frame allocs).
    #[cfg(not(target_arch = "wasm32"))]
    fn sort_parallel(&mut self, data: &CpuSplatData, params: &CullParams, threads: usize) {
        let n = data.len();
        let has_indices = params.needs_cull();
        if self.keys.len() < n {
            self.keys.resize(n, 0);
        }
        if has_indices && self.indices.len() < n {
            self.indices.resize(n, 0);
        }

        // Align chunk size to 4 for SIMD chunk alignment.
        let chunk_len = (n.div_ceil(threads) + 3) & !3;
        let num_chunks = n.div_ceil(chunk_len);

        if self.local_hists.len() < num_chunks {
            self.local_hists
                .resize_with(num_chunks, || Box::new([0u32; HI_BUCKETS]));
        }

        // Phase 1: Parallel SIMD projection, culling, and per-chunk high-digit histograms.
        let mut chunk_counts = [0usize; MAX_THREADS];
        std::thread::scope(|scope| {
            let mut keys_rem = &mut self.keys[..n];
            let mut idx_rem = if has_indices {
                &mut self.indices[..n]
            } else {
                &mut self.indices[..0]
            };
            let mut counts_rem = &mut chunk_counts[..num_chunks];
            let mut hists_rem = &mut self.local_hists[..num_chunks];

            for c in 0..num_chunks {
                let start = c * chunk_len;
                let end = (start + chunk_len).min(n);
                let len = end - start;
                let (k_slice, k_rest) = keys_rem.split_at_mut(len);
                keys_rem = k_rest;
                let i_slice = if has_indices {
                    let (s, rest) = idx_rem.split_at_mut(len);
                    idx_rem = rest;
                    s
                } else {
                    &mut []
                };
                let (cnt_slot, cnt_rest) = counts_rem.split_at_mut(1);
                counts_rem = cnt_rest;
                let (h_slot, h_rest) = hists_rem.split_at_mut(1);
                hists_rem = h_rest;

                let mut run = move || {
                    let hist_hi = &mut *h_slot[0];
                    hist_hi.fill(0);
                    if !has_indices {
                        project_chunk_all(
                            &data.pos_x[start..end],
                            &data.pos_y[start..end],
                            &data.pos_z[start..end],
                            params.depth_row,
                            k_slice,
                            None,
                            hist_hi,
                        );
                        cnt_slot[0] = len;
                    } else {
                        cnt_slot[0] = project_chunk_culled(
                            data,
                            start..end,
                            params,
                            k_slice,
                            i_slice,
                            None,
                            hist_hi,
                        );
                    }
                };
                if c + 1 == num_chunks {
                    run();
                } else {
                    scope.spawn(run);
                }
            }
        });

        let visible: usize = chunk_counts[..num_chunks].iter().sum();
        if visible == 0 {
            self.order.clear();
            return;
        }

        // Phase 2: Merge high-digit histograms and partition into balanced key ranges.
        self.hist_hi.fill(0);
        for h in &self.local_hists[..num_chunks] {
            for (dst, &src) in self.hist_hi.iter_mut().zip(h.iter()) {
                *dst += src;
            }
        }

        let mut parts: [(usize, usize, usize); MAX_THREADS] = [(0, 0, 0); MAX_THREADS];
        let num_parts = partition_buckets(&self.hist_hi, visible, threads, &mut parts);

        if num_parts <= 1 {
            self.compact_chunks(num_chunks, chunk_len, &chunk_counts, has_indices);
            self.hist_lo.fill(0);
            for &k in &self.keys[..visible] {
                self.hist_lo[(k & LO_MASK) as usize] += 1;
            }
            self.radix_scatter_single(visible, n, has_indices);
            return;
        }

        // Build high-bucket -> partition LUT and per-chunk partition offsets (branchless Phase 2a).
        let mut part_of_hi = [0u8; HI_BUCKETS];
        for (p, &(hi_lo, hi_hi, _)) in parts[..num_parts].iter().enumerate() {
            part_of_hi[hi_lo..hi_hi].fill(p as u8);
        }
        let mut chunk_part_offs = [[0usize; MAX_THREADS + 1]; MAX_THREADS];
        for (offs, h) in chunk_part_offs
            .iter_mut()
            .zip(&self.local_hists[..num_chunks])
        {
            let mut acc = 0usize;
            for (p, &(hi_lo, hi_hi, _)) in parts[..num_parts].iter().enumerate() {
                offs[p] = acc;
                let mut cnt = 0usize;
                for &v in &h[hi_lo..hi_hi] {
                    cnt += v as usize;
                }
                acc += cnt;
            }
            offs[num_parts] = acc;
        }

        // Phase 2a: Branchless local P-way bucket scatter (P <= 10 active cache lines = L1D hit).
        if self.aux.len() < n {
            self.aux.resize(n, 0);
        }
        if self.packed.len() < n {
            self.packed.resize(n, 0);
        }
        {
            let keys_in = &self.keys[..n];
            let indices_in = if has_indices { &self.indices[..n] } else { &[] };
            let counts_ref = &chunk_counts[..num_chunks];
            let offs_ref = &chunk_part_offs[..num_chunks];
            let lut_ref = &part_of_hi;

            std::thread::scope(|scope| {
                let mut aux_rem = &mut self.aux[..n];
                let mut packed_rem = &mut self.packed[..n];

                for c in 0..num_chunks {
                    let start = c * chunk_len;
                    let len = (start + chunk_len).min(n) - start;
                    let cnt = counts_ref[c];
                    let (bk, aux_rest) = aux_rem.split_at_mut(len);
                    aux_rem = aux_rest;
                    let (bi, packed_rest) = packed_rem.split_at_mut(len);
                    packed_rem = packed_rest;
                    let ks = &keys_in[start..start + cnt];
                    let chunk_is_identity = !has_indices || cnt == len;
                    let idxs = if chunk_is_identity {
                        &[]
                    } else {
                        &indices_in[start..start + cnt]
                    };
                    let mut offsets = [0usize; MAX_THREADS];
                    offsets[..num_parts].copy_from_slice(&offs_ref[c][..num_parts]);

                    let mut run = move || {
                        if chunk_is_identity {
                            for (j, &k) in ks.iter().enumerate() {
                                let p = lut_ref[(k >> LO_BITS) as usize] as usize;
                                let slot = offsets[p];
                                offsets[p] = slot + 1;
                                bk[slot] = k;
                                bi[slot] = (start + j) as u32;
                            }
                        } else {
                            for (&k, &idx) in ks.iter().zip(idxs) {
                                let p = lut_ref[(k >> LO_BITS) as usize] as usize;
                                let slot = offsets[p];
                                offsets[p] = slot + 1;
                                bk[slot] = k;
                                bi[slot] = idx;
                            }
                        }
                    };
                    if c + 1 == num_chunks {
                        run();
                    } else {
                        scope.spawn(run);
                    }
                }
            });
        }

        // Phase 3: Parallel cache-resident 1- or 2-pass radix sort over exact per-partition slices.
        self.order.resize(visible, 0);
        let bucket_keys = &self.aux[..n];
        let bucket_indices = &self.packed[..n];
        let offs_ref = &chunk_part_offs[..num_chunks];

        std::thread::scope(|scope| {
            let mut out_rem = &mut self.order[..visible];
            let mut scratch_rem = &mut self.keys[..visible];

            for (p, &(hi_lo, hi_hi, part_len)) in parts[..num_parts].iter().enumerate() {
                let (out_p, out_rest) = out_rem.split_at_mut(part_len);
                out_rem = out_rest;
                let (scratch_p, scratch_rest) = scratch_rem.split_at_mut(part_len);
                scratch_rem = scratch_rest;

                let mut run = move || {
                    sort_bucketed_partition(
                        bucket_keys,
                        bucket_indices,
                        offs_ref,
                        chunk_len,
                        p,
                        hi_lo as u32,
                        hi_hi as u32,
                        scratch_p,
                        out_p,
                    );
                };
                if out_rem.is_empty() {
                    run();
                } else {
                    scope.spawn(run);
                }
            }
        });
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn compact_chunks(
        &mut self,
        num_chunks: usize,
        chunk_len: usize,
        chunk_counts: &[usize; MAX_THREADS],
        has_indices: bool,
    ) {
        let mut dst = chunk_counts[0];
        for (c, &cnt) in chunk_counts[..num_chunks].iter().enumerate().skip(1) {
            let src = c * chunk_len;
            if dst != src && cnt > 0 {
                self.keys.copy_within(src..src + cnt, dst);
                if has_indices {
                    self.indices.copy_within(src..src + cnt, dst);
                }
            }
            dst += cnt;
        }
    }

    /// Single-threaded 2-pass 10+12-bit LSD radix scatter writing directly into `self.order`.
    fn radix_scatter_single(&mut self, visible: usize, total: usize, has_indices: bool) {
        let count_u32 = visible as u32;
        let lo_trivial = self.hist_lo.contains(&count_u32);
        let hi_trivial = self.hist_hi.contains(&count_u32);

        self.order.resize(visible, 0);
        let keys = &self.keys[..visible];
        let indices = if has_indices {
            &self.indices[..visible]
        } else {
            &[]
        };

        if lo_trivial && hi_trivial {
            if has_indices {
                self.order.copy_from_slice(indices);
            } else {
                for (i, dst) in self.order.iter_mut().enumerate() {
                    *dst = i as u32;
                }
            }
            return;
        }

        if lo_trivial {
            prefix_sum(&mut *self.hist_hi);
            scatter_single_digit(
                keys,
                indices,
                has_indices,
                &mut *self.hist_hi,
                &mut self.order[..visible],
                |k| (k >> LO_BITS) as usize,
            );
            return;
        }

        if hi_trivial {
            prefix_sum(&mut *self.hist_lo);
            scatter_single_digit(
                keys,
                indices,
                has_indices,
                &mut *self.hist_lo,
                &mut self.order[..visible],
                |k| (k & LO_MASK) as usize,
            );
            return;
        }

        prefix_sum(&mut *self.hist_lo);
        prefix_sum(&mut *self.hist_hi);
        let hist_lo = &mut *self.hist_lo;
        let hist_hi = &mut *self.hist_hi;
        let order = &mut self.order[..visible];

        if total <= MAX_COMPACT_SPLATS {
            if self.packed.len() < visible {
                self.packed.resize(visible, 0);
            }
            let packed = &mut self.packed[..visible];
            if has_indices {
                for (&k, &idx) in keys.iter().zip(indices) {
                    let slot = &mut hist_lo[(k & LO_MASK) as usize];
                    packed[*slot as usize] = ((k >> LO_BITS) << (32 - HI_BITS)) | idx;
                    *slot += 1;
                }
            } else {
                for (i, &k) in keys.iter().enumerate() {
                    let slot = &mut hist_lo[(k & LO_MASK) as usize];
                    packed[*slot as usize] = ((k >> LO_BITS) << (32 - HI_BITS)) | (i as u32);
                    *slot += 1;
                }
            }
            for &entry in packed.iter() {
                let slot = &mut hist_hi[(entry >> (32 - HI_BITS)) as usize];
                order[*slot as usize] = entry & COMPACT_INDEX_MASK;
                *slot += 1;
            }
        } else {
            if self.entries_u64.len() < visible {
                self.entries_u64.resize(visible, 0);
            }
            let entries = &mut self.entries_u64[..visible];
            if has_indices {
                for (&k, &idx) in keys.iter().zip(indices) {
                    let slot = &mut hist_lo[(k & LO_MASK) as usize];
                    entries[*slot as usize] = (u64::from(k >> LO_BITS) << 32) | u64::from(idx);
                    *slot += 1;
                }
            } else {
                for (i, &k) in keys.iter().enumerate() {
                    let slot = &mut hist_lo[(k & LO_MASK) as usize];
                    entries[*slot as usize] = (u64::from(k >> LO_BITS) << 32) | (i as u64);
                    *slot += 1;
                }
            }
            for &entry in entries.iter() {
                let slot = &mut hist_hi[(entry >> 32) as usize];
                order[*slot as usize] = entry as u32;
                *slot += 1;
            }
        }
    }
}

/// Scatters `keys` (and optional `indices`) into `order` in a single pass using `digit`.
#[inline]
fn scatter_single_digit(
    keys: &[u32],
    indices: &[u32],
    has_indices: bool,
    hist: &mut [u32],
    order: &mut [u32],
    digit: impl Fn(u32) -> usize,
) {
    if has_indices {
        for (&k, &idx) in keys.iter().zip(indices) {
            let slot = &mut hist[digit(k)];
            order[*slot as usize] = idx;
            *slot += 1;
        }
    } else {
        for (i, &k) in keys.iter().enumerate() {
            let slot = &mut hist[digit(k)];
            order[*slot as usize] = i as u32;
            *slot += 1;
        }
    }
}

/// Splits `hist_hi` into up to `max_parts` non-empty contiguous bucket ranges with roughly equal
/// element counts, returning the number of partitions written to `out`.
#[cfg(not(target_arch = "wasm32"))]
fn partition_buckets(
    hist_hi: &[u32; HI_BUCKETS],
    total: usize,
    max_parts: usize,
    out: &mut [(usize, usize, usize); MAX_THREADS],
) -> usize {
    let target = total.div_ceil(max_parts).max(1);
    let mut num_parts = 0usize;
    let mut b = 0usize;
    while b < HI_BUCKETS && num_parts < max_parts {
        while b < HI_BUCKETS && hist_hi[b] == 0 {
            b += 1;
        }
        if b == HI_BUCKETS {
            break;
        }
        let start = b;
        let mut acc = 0usize;
        if num_parts + 1 == max_parts {
            while b < HI_BUCKETS {
                acc += hist_hi[b] as usize;
                b += 1;
            }
        } else {
            while b < HI_BUCKETS && (acc == 0 || acc + hist_hi[b] as usize <= target) {
                acc += hist_hi[b] as usize;
                b += 1;
            }
        }
        if acc > 0 {
            out[num_parts] = (start, b, acc);
            num_parts += 1;
        }
    }
    num_parts
}

/// Stably sorts partition `part_idx` (whose elements are already contiguously bucketed per chunk
/// in `bucket_keys` / `bucket_indices`) directly into `out_p` with zero filtering branches.
#[cfg(not(target_arch = "wasm32"))]
fn sort_bucketed_partition(
    bucket_keys: &[u32],
    bucket_indices: &[u32],
    chunk_part_offs: &[[usize; MAX_THREADS + 1]],
    chunk_len: usize,
    part_idx: usize,
    hi_lo: u32,
    hi_hi: u32,
    scratch_p: &mut [u32],
    out_p: &mut [u32],
) {
    let part_len = out_p.len();
    let mut lo_hist = [0u32; LO_BUCKETS];
    let hi_span = (hi_hi - hi_lo) as usize;

    if hi_span == 1 {
        // Every element in this partition shares the same high digit: 1-pass L1D-resident sort!
        for (c, offs) in chunk_part_offs.iter().enumerate() {
            let base = c * chunk_len;
            let ks = &bucket_keys[base + offs[part_idx]..base + offs[part_idx + 1]];
            for &k in ks {
                lo_hist[(k & LO_MASK) as usize] += 1;
            }
        }
        if lo_hist.contains(&(part_len as u32)) {
            let mut dst = 0usize;
            for (c, offs) in chunk_part_offs.iter().enumerate() {
                let base = c * chunk_len;
                let idxs = &bucket_indices[base + offs[part_idx]..base + offs[part_idx + 1]];
                out_p[dst..dst + idxs.len()].copy_from_slice(idxs);
                dst += idxs.len();
            }
            return;
        }
        prefix_sum(&mut lo_hist);
        for (c, offs) in chunk_part_offs.iter().enumerate() {
            let base = c * chunk_len;
            let s = base + offs[part_idx];
            let e = base + offs[part_idx + 1];
            for (&k, &idx) in bucket_keys[s..e].iter().zip(&bucket_indices[s..e]) {
                let slot = &mut lo_hist[(k & LO_MASK) as usize];
                out_p[*slot as usize] = idx;
                *slot += 1;
            }
        }
        return;
    }

    // Multi-bucket partition: keep small spans on stack (avoid zeroing 16 KB per worker).
    let mut small_hi = [0u32; 64];
    let mut big_hi = if hi_span > small_hi.len() {
        vec![0u32; hi_span]
    } else {
        Vec::new()
    };
    let hi_hist: &mut [u32] = if hi_span <= small_hi.len() {
        &mut small_hi[..hi_span]
    } else {
        &mut big_hi
    };

    for (c, offs) in chunk_part_offs.iter().enumerate() {
        let base = c * chunk_len;
        let ks = &bucket_keys[base + offs[part_idx]..base + offs[part_idx + 1]];
        for &k in ks {
            lo_hist[(k & LO_MASK) as usize] += 1;
            hi_hist[((k >> LO_BITS) - hi_lo) as usize] += 1;
        }
    }

    if lo_hist.contains(&(part_len as u32)) {
        prefix_sum(hi_hist);
        for (c, offs) in chunk_part_offs.iter().enumerate() {
            let base = c * chunk_len;
            let s = base + offs[part_idx];
            let e = base + offs[part_idx + 1];
            for (&k, &idx) in bucket_keys[s..e].iter().zip(&bucket_indices[s..e]) {
                let slot = &mut hi_hist[((k >> LO_BITS) - hi_lo) as usize];
                out_p[*slot as usize] = idx;
                *slot += 1;
            }
        }
        return;
    }

    prefix_sum(&mut lo_hist);
    prefix_sum(hi_hist);
    for (c, offs) in chunk_part_offs.iter().enumerate() {
        let base = c * chunk_len;
        let s = base + offs[part_idx];
        let e = base + offs[part_idx + 1];
        for (&k, &idx) in bucket_keys[s..e].iter().zip(&bucket_indices[s..e]) {
            let slot = &mut lo_hist[(k & LO_MASK) as usize];
            let hi_rel = (k >> LO_BITS) - hi_lo;
            scratch_p[*slot as usize] = (hi_rel << (32 - HI_BITS)) | idx;
            *slot += 1;
        }
    }
    for &entry in scratch_p.iter() {
        let slot = &mut hi_hist[(entry >> (32 - HI_BITS)) as usize];
        out_p[*slot as usize] = entry & COMPACT_INDEX_MASK;
        *slot += 1;
    }
}

/// Exclusive prefix sum in place.
#[inline]
fn prefix_sum(histogram: &mut [u32]) {
    let mut offset = 0u32;
    for count in histogram.iter_mut() {
        let c = *count;
        *count = offset;
        offset = offset.wrapping_add(c);
    }
}

#[cfg(test)]
mod tests {
    use glam::{Mat4, Quat, Vec3, Vec4};
    use relic_core::math::hash;
    use relic_core::{GaussianSplat, GaussianSplatCloud, PerspectiveCamera, SplatDepthSorter};

    use super::*;
    use crate::splat::cull::{classify_aabb_frustum, depth_key_22, extract_side_planes};

    #[test]
    fn depth_key_22_is_monotonic_across_sign_and_exponents() {
        let samples = [
            f32::NAN,
            f32::NEG_INFINITY,
            -1.0e6,
            -50.0,
            -10.0,
            -1.0,
            -0.01,
            -0.0,
            0.0,
            0.01,
            1.0,
            10.0,
            50.0,
            1.0e6,
            f32::INFINITY,
        ];
        let keys: Vec<u32> = samples.iter().map(|&v| depth_key_22(v)).collect();
        for w in keys.windows(2) {
            assert!(w[0] <= w[1], "keys not monotonic: {keys:?}");
        }
        assert_eq!(keys[0], 0, "NaN maps to 0");
        assert!(keys[1] < keys[keys.len() - 1]);
    }

    #[test]
    fn cpu_sorter_matches_exact_order_and_preserves_ties() {
        let mut splats = Vec::new();
        for i in 0..1027 {
            let z = -((i * 37) % 100) as f32 * 0.25 - 0.5;
            splats.push(
                GaussianSplat::new(Vec3::new(0.0, 0.0, z), Vec3::splat(0.1), Quat::IDENTITY)
                    .with_opacity(0.8),
            );
        }
        let cloud = GaussianSplatCloud::from_splats(splats);
        let data = CpuSplatData::from_cloud(&cloud);
        let mut sorter = CpuSplatSorter::new();
        let mut ref_sorter = SplatDepthSorter::new();

        let view = Mat4::IDENTITY;
        let expected = ref_sorter.sort(&cloud, &view).to_vec();
        let side_planes = [Vec4::new(0.0, 0.0, 0.0, 1.0); 4];
        let actual = sorter
            .sort(
                &data,
                view.row(2),
                &Mat4::IDENTITY,
                &Mat4::IDENTITY,
                &side_planes,
                0,
                false,
                0.0,
            )
            .to_vec();
        assert_eq!(
            actual, expected,
            "must match exact stable back-to-front order"
        );
    }

    #[test]
    fn cpu_sorter_handles_equal_depth_and_opacity_culling() {
        let cloud = GaussianSplatCloud::from_splats(vec![
            GaussianSplat::new(Vec3::new(0.0, 0.0, -5.0), Vec3::splat(0.1), Quat::IDENTITY)
                .with_opacity(0.001),
            GaussianSplat::new(Vec3::new(1.0, 0.0, -5.0), Vec3::splat(0.1), Quat::IDENTITY)
                .with_opacity(0.5),
            GaussianSplat::new(Vec3::new(-1.0, 0.0, -5.0), Vec3::splat(0.1), Quat::IDENTITY)
                .with_opacity(0.8),
        ]);
        let data = CpuSplatData::from_cloud(&cloud);
        let mut sorter = CpuSplatSorter::new();
        let cam = PerspectiveCamera::new(0.8, 4.0 / 3.0, 0.1, 50.0)
            .look_at(Vec3::new(0.0, 0.0, 4.0), Vec3::ZERO);
        let view = cam.view_matrix();
        let proj = cam.proj_matrix();
        let clip = proj * view;
        let planes = extract_side_planes(&clip, [256.0, 192.0]);
        let (_, mask) =
            classify_aabb_frustum(cloud.aabb().unwrap(), data.max_radius, &clip, &planes);

        let actual = sorter
            .sort(&data, view.row(2), &proj, &clip, &planes, mask, true, 0.01)
            .to_vec();
        assert_eq!(
            actual,
            vec![1, 2],
            "low-opacity splat culled, equal depths keep cloud order"
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn parallel_sort_matches_single_threaded_bit_for_bit() {
        let n = 80_003i32;
        let cloud = GaussianSplatCloud::from_splats(
            (0..n)
                .map(|i| {
                    let unit = |ch| hash(i, ch) * 2.0 - 1.0;
                    let position = Vec3::new(unit(1), unit(2) * 0.5, unit(3)) * 6.0;
                    let scale = Vec3::splat(0.02 + 0.03 * hash(i, 4));
                    GaussianSplat::new(position, scale, Quat::IDENTITY)
                        .with_opacity(0.1 + 0.8 * hash(i, 5))
                })
                .collect(),
        );
        let data = CpuSplatData::from_cloud(&cloud);
        let bounds = cloud.aabb().unwrap();
        let cam = PerspectiveCamera::new(0.80, 16.0 / 9.0, 0.2, 80.0)
            .look_at(Vec3::new(0.0, 5.0, 14.0), Vec3::ZERO);
        let view = cam.view_matrix();
        let proj = cam.proj_matrix();
        let clip = proj * view;
        let planes = extract_side_planes(&clip, [1280.0, 720.0]);
        let (_, clip_mask) = classify_aabb_frustum(bounds, data.max_radius, &clip, &planes);

        let mut single = CpuSplatSorter::new();
        let mut parallel = CpuSplatSorter::new();

        for (mask, op_filter, min_op) in [
            (0, false, 0.0),
            (clip_mask, false, 0.0),
            (clip_mask, true, 0.4),
        ] {
            let params =
                CullParams::new(view.row(2), &proj, &clip, &planes, mask, op_filter, min_op);
            single.sort_single(&data, &params);
            parallel.sort_parallel(&data, &params, 4);
            assert_eq!(
                parallel.order, single.order,
                "parallel vs single mismatch for mask={mask} op_filter={op_filter}"
            );
        }
    }
}
