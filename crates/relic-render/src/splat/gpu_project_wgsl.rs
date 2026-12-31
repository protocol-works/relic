//! Pure-compute 8-slice EWA Screen Transmittance (Hi-T) occlusion culling and `u32` index stream
//! compaction WGSL shaders (`--features compute`).
//!
//! Uses `<= 4` storage buffers per stage (`wgpu::Features::empty()`, `downlevel_defaults()`) and
//! operates exclusively on the 8-byte SLC-resident `footprints` buffer + `512 × 256` fixed-point
//! `neg_log_T` buffer (`512 KB`) inside a single `ComputePass` with zero render passes.

/// Pure-compute EWA Gaussian transmittance stamping into `hi_t_buf` (`256` fixed-point units/nat).
pub(super) const HI_T_ACCUM_WGSL: &str = r#"
struct SliceUniform {
    // [front_start_pct, front_end_pct, hi_w, hi_h | (downsampled << 16)].
    params: vec4<u32>,
};

const HI_T_STRIDE: u32 = 512u;
const HI_T_VISIBLE_SLOT: u32 = 131072u;
const FOOTPRINT_CULLED: u32 = 0xffffffffu;
const HALF_LOG2E: f32 = 0.72134752;

@group(0) @binding(0) var<uniform> slice_u: SliceUniform;
@group(0) @binding(1) var<storage, read> order: array<u32>;
@group(0) @binding(2) var<storage, read> footprints: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> flags: array<u32>;
@group(0) @binding(4) var<storage, read_write> hi_t_buf: array<atomic<u32>>;

@compute @workgroup_size(256)
fn accum_slice(@builtin(global_invocation_id) id: vec3<u32>) {
    let visible = atomicLoad(&hi_t_buf[HI_T_VISIBLE_SLOT]);
    if visible == 0u {
        return;
    }
    let front_end = visible - (visible * slice_u.params.x) / 100u;
    let front_start = visible - (visible * slice_u.params.y) / 100u;
    let slot = front_start + id.x;
    if slot >= front_end || flags[slot] != 0u {
        return;
    }

    let index = order[slot];
    let foot = footprints[index];
    let w0 = foot.x;
    let w1 = foot.y;
    if w0 == 0u || w0 == FOOTPRINT_CULLED {
        return;
    }

    let opacity = f32((w0 >> 21u) & 1023u) * (1.0 / 1023.0);
    if opacity < 0.008 {
        return;
    }

    let cx = f32(w0 & 2047u) * 0.25;
    let cy = f32((w0 >> 11u) & 1023u) * 0.25;
    let ax = f32(w1 & 1023u) * (2.0 / 1023.0) - 1.0;
    let ay = sqrt(max(1.0 - ax * ax, 0.0));
    let sig_maj = max(f32((w1 >> 10u) & 2047u) * (1.0 / 32.0), 0.02);
    let sig_min = max(f32((w1 >> 21u) & 2047u) * (1.0 / 32.0), 0.02);

    let downsampled = (slice_u.params.w >> 16u) != 0u;
    let vf = select(0.0, 0.12, downsampled);
    let sig_maj_f = sqrt(sig_maj * sig_maj + vf);
    let sig_min_f = sqrt(sig_min * sig_min + vf);
    let op_hi = opacity * ((sig_maj * sig_min) / (sig_maj_f * sig_min_f));
    if op_hi < 0.005 {
        return;
    }

    // Stamp out to 2.5 sigma_f (z2 <= 6.25, >95.6% of 2D Gaussian mass), symmetrically clamped to +-12 cells.
    let r_maj = 2.5 * sig_maj_f;
    let r_min = 2.5 * sig_min_f;
    let hx = min(sqrt((ax * r_maj) * (ax * r_maj) + (ay * r_min) * (ay * r_min)), 12.0);
    let hy = min(sqrt((ay * r_maj) * (ay * r_maj) + (ax * r_min) * (ax * r_min)), 12.0);

    let hi_w = f32(slice_u.params.z);
    let hi_h = f32(slice_u.params.w & 0xFFFFu);
    if cx + hx < 0.0 || cy + hy < 0.0 || cx - hx >= hi_w || cy - hy >= hi_h {
        return;
    }

    let tx0 = u32(clamp(floor(cx - hx), 0.0, hi_w - 1.0));
    let ty0 = u32(clamp(floor(cy - hy), 0.0, hi_h - 1.0));
    let tx1 = u32(clamp(floor(cx + hx), 0.0, hi_w - 1.0));
    let ty1 = u32(clamp(floor(cy + hy), 0.0, hi_h - 1.0));

    let inv_sig_maj = 1.0 / sig_maj_f;
    let inv_sig_min = 1.0 / sig_min_f;

    for (var ty = ty0; ty <= ty1; ty += 1u) {
        let dy = f32(ty) + 0.5 - cy;
        let row_base = ty * HI_T_STRIDE;
        for (var tx = tx0; tx <= tx1; tx += 1u) {
            let dx = f32(tx) + 0.5 - cx;
            let u_s = (dx * ax + dy * ay) * inv_sig_maj;
            let v_s = (-dx * ay + dy * ax) * inv_sig_min;
            let z2 = u_s * u_s + v_s * v_s;
            if z2 <= 6.25 {
                let alpha = min(op_hi * exp2(-HALF_LOG2E * z2), 0.99);
                if alpha >= 0.004 {
                    let a2 = alpha * alpha;
                    let nlt = alpha + 0.5 * a2 + 0.33333334 * a2 * alpha;
                    let fp = u32(nlt * 256.0);
                    if fp > 0u {
                        atomicAdd(&hi_t_buf[row_base + tx], fp);
                    }
                }
            }
        }
    }
}
"#;

/// Exact oriented-ellipse per-cell radiative-transfer Hi-T occlusion test writing `flags[slot] = 1u`.
pub(super) const HI_T_CULL_WGSL: &str = r#"
struct SliceUniform {
    params: vec4<u32>,
};

const HI_T_STRIDE: u32 = 512u;
const HI_T_VISIBLE_SLOT: u32 = 131072u;
const FOOTPRINT_CULLED: u32 = 0xffffffffu;

@group(0) @binding(0) var<uniform> slice_u: SliceUniform;
@group(0) @binding(1) var<storage, read> order: array<u32>;
@group(0) @binding(2) var<storage, read> footprints: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> hi_t_buf: array<u32>;
@group(0) @binding(4) var<storage, read_write> flags: array<u32>;

@compute @workgroup_size(256)
fn cull_slice(@builtin(global_invocation_id) id: vec3<u32>) {
    let visible = hi_t_buf[HI_T_VISIBLE_SLOT];
    if visible == 0u {
        return;
    }
    let front_end = visible - (visible * slice_u.params.x) / 100u;
    let front_start = visible - (visible * slice_u.params.y) / 100u;
    let slot = front_start + id.x;
    if slot >= front_end {
        return;
    }

    let index = order[slot];
    let foot = footprints[index];
    let w0 = foot.x;
    let w1 = foot.y;
    if w0 == FOOTPRINT_CULLED {
        flags[slot] = 1u;
        return;
    }
    if slice_u.params.x == 0u || w0 == 0u {
        return;
    }

    let cx = f32(w0 & 2047u) * 0.25;
    let cy = f32((w0 >> 11u) & 1023u) * 0.25;
    let opacity = f32((w0 >> 21u) & 1023u) * (1.0 / 1023.0);
    // Require T_cell * alpha_cell_max <= 1/140 at every cell touched by the visible oriented ellipse.
    let base_nlt = log(max(opacity * 140.0, 1.15));

    let ax = f32(w1 & 1023u) * (2.0 / 1023.0) - 1.0;
    let ay = sqrt(max(1.0 - ax * ax, 0.0));
    let sig_maj = max(f32((w1 >> 10u) & 2047u) * (1.0 / 32.0), 0.02);
    let sig_min = max(f32((w1 >> 21u) & 2047u) * (1.0 / 32.0), 0.02);

    let r_cull = min(2.35, sqrt(2.0 * max(base_nlt - 0.30, 0.0)));
    let c_maj = r_cull * sig_maj;
    let c_min = r_cull * sig_min;
    let hx = sqrt((ax * c_maj) * (ax * c_maj) + (ay * c_min) * (ay * c_min)) + 0.08;
    let hy = sqrt((ay * c_maj) * (ay * c_maj) + (ax * c_min) * (ax * c_min)) + 0.08;

    let hi_w = f32(slice_u.params.z);
    let hi_h = f32(slice_u.params.w & 0xFFFFu);
    if cx + hx < 0.0 || cy + hy < 0.0 || cx - hx >= hi_w || cy - hy >= hi_h {
        return;
    }

    let tx0 = u32(clamp(floor(cx - hx), 0.0, hi_w - 1.0));
    let ty0 = u32(clamp(floor(cy - hy), 0.0, hi_h - 1.0));
    let tx1 = u32(clamp(floor(cx + hx), 0.0, hi_w - 1.0));
    let ty1 = u32(clamp(floor(cy + hy), 0.0, hi_h - 1.0));

    if (tx1 - tx0) > 15u || (ty1 - ty0) > 15u {
        return;
    }

    let half_cell = 0.35 * (abs(ax) + abs(ay)) + 0.08;
    let inv_sig_maj = 1.0 / sig_maj;
    let inv_sig_min = 1.0 / sig_min;

    for (var ty = ty0; ty <= ty1; ty += 1u) {
        let dy = f32(ty) + 0.5 - cy;
        let row_base = ty * HI_T_STRIDE;
        for (var tx = tx0; tx <= tx1; tx += 1u) {
            let dx = f32(tx) + 0.5 - cx;
            let du = max(abs(dx * ax + dy * ay) - half_cell, 0.0) * inv_sig_maj;
            let dv = max(abs(-dx * ay + dy * ax) - half_cell, 0.0) * inv_sig_min;
            let req_nlt = base_nlt - 0.5 * (du * du + dv * dv);
            if req_nlt > 0.30 {
                let req_fp = u32(req_nlt * 256.0);
                if hi_t_buf[row_base + tx] < req_fp {
                    return;
                }
            }
        }
    }
    flags[slot] = 1u;
}
"#;

/// Pass 1 of 3-pass `u32` stream compaction: count surviving splats per 256-thread workgroup.
pub(super) const COMPACT_COUNT_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read> block_sums: array<u32>;
@group(0) @binding(1) var<storage, read> flags: array<u32>;
@group(0) @binding(2) var<storage, read_write> wg_counts: array<u32>;

var<workgroup> smem: array<u32, 256>;

@compute @workgroup_size(256)
fn compact_count(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let visible = block_sums[1u];
    let slot = gid.x;
    var alive = 0u;
    if slot < visible && flags[slot] == 0u {
        alive = 1u;
    }
    smem[lid.x] = alive;
    workgroupBarrier();
    for (var stride = 128u; stride > 0u; stride >>= 1u) {
        if lid.x < stride {
            smem[lid.x] += smem[lid.x + stride];
        }
        workgroupBarrier();
    }
    if lid.x == 0u {
        wg_counts[wid.x] = smem[0];
    }
}
"#;

/// Pass 2 of stream compaction: exclusive prefix sum over workgroup counts and indirect args write.
pub(super) const COMPACT_PREFIX_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read_write> block_sums: array<u32>;
@group(0) @binding(1) var<storage, read_write> wg_counts: array<u32>;

var<workgroup> smem: array<u32, 256>;

@compute @workgroup_size(256)
fn compact_prefix(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let visible = block_sums[1u];
    let num_wgs = (visible + 255u) / 256u;
    let chunk = (num_wgs + 255u) / 256u;
    let start = min(tid * chunk, num_wgs);
    let end = min(start + chunk, num_wgs);

    var local_sum = 0u;
    for (var i = start; i < end; i += 1u) {
        local_sum += wg_counts[i];
    }
    smem[tid] = local_sum;
    workgroupBarrier();

    var offset = 1u;
    for (var d = 128u; d > 0u; d >>= 1u) {
        if tid < d {
            let ai = offset * (2u * tid + 1u) - 1u;
            let bi = offset * (2u * tid + 2u) - 1u;
            smem[bi] += smem[ai];
        }
        offset <<= 1u;
        workgroupBarrier();
    }
    if tid == 0u {
        let total = smem[255u];
        block_sums[4u] = 6u;
        block_sums[5u] = total;
        block_sums[6u] = 0u;
        block_sums[7u] = 0u;
        smem[255u] = 0u;
    }
    workgroupBarrier();
    for (var d = 1u; d < 256u; d <<= 1u) {
        offset >>= 1u;
        if tid < d {
            let ai = offset * (2u * tid + 1u) - 1u;
            let bi = offset * (2u * tid + 2u) - 1u;
            let t = smem[ai];
            smem[ai] = smem[bi];
            smem[bi] += t;
        }
        workgroupBarrier();
    }

    var running = smem[tid];
    for (var i = start; i < end; i += 1u) {
        let c = wg_counts[i];
        wg_counts[i] = running;
        running += c;
    }
}
"#;

/// Pass 3 of stream compaction: scatter surviving 4-byte `u32` splat indices in back-to-front order.
pub(super) const COMPACT_SCATTER_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read> block_sums: array<u32>;
@group(0) @binding(1) var<storage, read> order: array<u32>;
@group(0) @binding(2) var<storage, read> flags: array<u32>;
@group(0) @binding(3) var<storage, read_write> compacted_order: array<u32>;

@group(1) @binding(0) var<storage, read> wg_counts: array<u32>;

var<workgroup> smem: array<u32, 256>;

@compute @workgroup_size(256)
fn compact_scatter(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    let visible = block_sums[1u];
    let slot = gid.x;
    var alive = 0u;
    if slot < visible && flags[slot] == 0u {
        alive = 1u;
    }
    smem[tid] = alive;
    workgroupBarrier();

    var offset = 1u;
    for (var d = 128u; d > 0u; d >>= 1u) {
        if tid < d {
            let ai = offset * (2u * tid + 1u) - 1u;
            let bi = offset * (2u * tid + 2u) - 1u;
            smem[bi] += smem[ai];
        }
        offset <<= 1u;
        workgroupBarrier();
    }
    if tid == 0u {
        smem[255u] = 0u;
    }
    workgroupBarrier();
    for (var d = 1u; d < 256u; d <<= 1u) {
        offset >>= 1u;
        if tid < d {
            let ai = offset * (2u * tid + 1u) - 1u;
            let bi = offset * (2u * tid + 2u) - 1u;
            let t = smem[ai];
            smem[ai] = smem[bi];
            smem[bi] += t;
        }
        workgroupBarrier();
    }

    if alive == 1u {
        let dst = wg_counts[wid.x] + smem[tid];
        compacted_order[dst] = order[slot];
    }
}
"#;
