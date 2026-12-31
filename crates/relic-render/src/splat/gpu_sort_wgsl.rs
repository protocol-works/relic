//! WGSL compute shaders for 2-pass 8-bit workgroup-tiled radix sort and fused sequential EWA
//! screen-footprint packing (`--features compute`).
//!
//! All pipelines use `<= 3` storage buffers per stage and `<= 10,240` bytes of workgroup shared
//! memory (`wgpu::Features::empty()`, `downlevel_defaults()`).

/// Pass 0 key generation, exact 2D ellipse frustum/opacity pre-culling, 8-byte EWA Hi-T footprint
/// packing, and per-tile 256-bin low-byte histogram.
pub(super) const SPLAT_HIST0_WGSL: &str = r#"
struct SortUniforms {
    depth_row: vec4<f32>,
    range: vec4<f32>,
    // x = data_width, y = splat_count, z = frustum_cull (0/1), w = log2(width) or 0.
    dims: vec4<u32>,
    // x = min_opacity, y = bitcast<f32>(num_tiles), z = emit_footprints (0/1), w = unused.
    cull_params: vec4<f32>,
    clip_from_model: mat4x4<f32>,
    side_planes: array<vec4<f32>, 4>,
};

struct SplatUniforms {
    view_model: mat4x4<f32>,
    proj: mat4x4<f32>,
    viewport: vec4<f32>,
    dims: vec4<u32>,
};

const CULLED_KEY: u32 = 0xffffffffu;
const FOOTPRINT_CULLED: u32 = 0xffffffffu;
const LOW_PASS: f32 = 0.3;
const MAX_E2_F32: f32 = 4.9516183;
const INV_SQRT_HALF_LOG2E: f32 = 1.177410022515;

@group(0) @binding(0) var<uniform> s: SortUniforms;
@group(0) @binding(1) var<uniform> u: SplatUniforms;
@group(0) @binding(2) var splat_data: texture_2d<u32>;
@group(0) @binding(3) var<storage, read_write> keys_a: array<u32>;
@group(0) @binding(4) var<storage, read_write> tile_hists: array<u32>;
@group(0) @binding(5) var<storage, read_write> footprints: array<vec2<u32>>;

var<workgroup> local_hist: array<atomic<u32>, 256>;

fn fetch_texel(texel: u32, width: u32, mask: u32, shift: u32) -> vec4<u32> {
    let coord = select(
        vec2<u32>(texel % width, texel / width),
        vec2<u32>(texel & mask, texel >> shift),
        shift != 0u,
    );
    return textureLoad(splat_data, coord, 0);
}

@compute @workgroup_size(256)
fn cull_key_hist0(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    atomicStore(&local_hist[tid], 0u);
    workgroupBarrier();

    let count = s.dims.y;
    let width = s.dims.x;
    let shift = s.dims.w;
    let mask = width - 1u;
    let do_frustum = s.dims.z != 0u;
    let min_op = s.cull_params.x;
    let cutoff_op = max(min_op, 0.00392);
    let num_tiles = bitcast<u32>(s.cull_params.y);
    let emit_foot = s.cull_params.z > 0.5;
    let tile_base = wid.x * 1024u;

    let vp = max(u.viewport.xy, vec2<f32>(1.0));
    let half_vp = vp * 0.5;
    let inv_half_vp = 1.0 / half_vp;
    let hi_w = min(512.0, floor(vp.x));
    let hi_h = min(256.0, floor(vp.y));
    let sx = hi_w / vp.x;
    let sy = hi_h / vp.y;

    let row_x = vec3<f32>(u.proj[0][0], u.proj[1][0], u.proj[2][0]);
    let row_y = vec3<f32>(u.proj[0][1], u.proj[1][1], u.proj[2][1]);
    let row_w = vec3<f32>(u.proj[0][3], u.proj[1][3], u.proj[2][3]);
    let b0 = u.view_model[0].xyz;
    let b1 = u.view_model[1].xyz;
    let b2 = u.view_model[2].xyz;

    for (var k = 0u; k < 4u; k += 1u) {
        let index = tile_base + k * 256u + tid;
        if index >= count {
            continue;
        }
        let base_texel = index * 2u;
        let t0 = fetch_texel(base_texel, width, mask, shift);
        let scale_op = unpack2x16float(t0.w);
        let opacity = scale_op.y;
        if opacity < min_op {
            keys_a[index] = CULLED_KEY;
            continue;
        }
        let center = bitcast<vec3<f32>>(t0.xyz);
        let clip = s.clip_from_model * vec4<f32>(center, 1.0);
        if do_frustum {
            if clip.w <= 0.0 || clip.z < 0.0 || clip.z > clip.w {
                keys_a[index] = CULLED_KEY;
                continue;
            }
            if abs(clip.x) > clip.w || abs(clip.y) > clip.w {
                let radius = 3.0 * scale_op.x;
                var outside = false;
                for (var p = 0u; p < 4u; p += 1u) {
                    let plane = s.side_planes[p];
                    if dot(plane.xyz, center) + plane.w < -radius {
                        outside = true;
                        break;
                    }
                }
                if outside {
                    keys_a[index] = CULLED_KEY;
                    continue;
                }
            }
        }

        if emit_foot {
            if clip.w <= 0.0 || clip.z < 0.0 || clip.z > clip.w {
                if do_frustum {
                    keys_a[index] = CULLED_KEY;
                    continue;
                }
                footprints[index] = vec2<u32>(0u, 0u);
            } else {
                let t1 = fetch_texel(base_texel + 1u, width, mask, shift);
                let c0 = unpack2x16float(t1.x);
                let c1 = unpack2x16float(t1.y);
                let c2 = unpack2x16float(t1.z);

                let inv_w = 1.0 / clip.w;
                let ndc_raw = clip.xy * inv_w;
                let ndc = clamp(ndc_raw, vec2<f32>(-1.3), vec2<f32>(1.3));
                let inv_w_s = scale_op.x * inv_w;
                let jx = (row_x - ndc.x * row_w) * (half_vp.x * inv_w_s);
                let jy = (row_y - ndc.y * row_w) * (half_vp.y * inv_w_s);
                let tx = vec3<f32>(dot(b0, jx), dot(b1, jx), dot(b2, jx));
                let ty = vec3<f32>(dot(b0, jy), dot(b1, jy), dot(b2, jy));
                let c_tx = vec3<f32>(
                    c0.x * tx.x + c0.y * tx.y + c1.x * tx.z,
                    c0.y * tx.x + c1.y * tx.y + c2.x * tx.z,
                    c1.x * tx.x + c2.x * tx.y + c2.y * tx.z,
                );
                let c_ty = vec3<f32>(
                    c0.x * ty.x + c0.y * ty.y + c1.x * ty.z,
                    c0.y * ty.x + c1.y * ty.y + c2.x * ty.z,
                    c1.x * ty.x + c2.x * ty.y + c2.y * ty.z,
                );
                let a = dot(tx, c_tx) + LOW_PASS;
                let b = dot(ty, c_tx);
                let c = dot(ty, c_ty) + LOW_PASS;

                let max_e2 = min(MAX_E2_F32, max(log2(opacity / cutoff_op), 0.0));
                let extent_sigma = sqrt(max_e2) * INV_SQRT_HALF_LOG2E;
                let ext_ndc = (extent_sigma * sqrt(vec2<f32>(a, c))) * inv_half_vp;
                if do_frustum && (abs(ndc_raw.x) - ext_ndc.x > 1.0 || abs(ndc_raw.y) - ext_ndc.y > 1.0) {
                    footprints[index] = vec2<u32>(FOOTPRINT_CULLED, 0u);
                } else {
                    // True projected covariance in `hi_w x hi_h` transmittance grid coordinates.
                    let a_hi = a * (sx * sx);
                    let b_hi = b * (sx * sy);
                    let c_hi = c * (sy * sy);
                    let mid = 0.5 * (a_hi + c_hi);
                    let rad = length(vec2<f32>(0.5 * (a_hi - c_hi), b_hi));
                    let lam_maj = max(mid + rad, 1e-4);
                    let lam_min = max(mid - rad, 1e-4);
                    var axis = vec2<f32>(b_hi, lam_maj - a_hi);
                    let alen2 = dot(axis, axis);
                    if alen2 < 1e-12 {
                        axis = select(vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 0.0), a_hi >= c_hi);
                    } else {
                        axis = axis * inverseSqrt(alen2);
                    }
                    if axis.y < 0.0 {
                        axis = -axis;
                    }

                    let sig_maj = clamp(sqrt(lam_maj), 0.03125, 63.95);
                    let sig_min = clamp(sqrt(lam_min), 0.03125, 63.95);
                    let cx_hi = clamp((ndc_raw.x * 0.5 + 0.5) * hi_w, 0.0, 511.75);
                    let cy_hi = clamp((0.5 - ndc_raw.y * 0.5) * hi_h, 0.0, 255.75);

                    let cx_q = min(u32(cx_hi * 4.0 + 0.5), 2047u);
                    let cy_q = min(u32(cy_hi * 4.0 + 0.5), 1023u);
                    let op_q = clamp(u32(clamp(opacity, 0.0, 1.0) * 1023.0 + 0.5), 1u, 1023u);

                    let ax_q = min(u32(clamp(axis.x * 0.5 + 0.5, 0.0, 1.0) * 1023.0 + 0.5), 1023u);
                    let sig_maj_q = min(u32(sig_maj * 32.0 + 0.5), 2047u);
                    let sig_min_q = min(u32(sig_min * 32.0 + 0.5), 2047u);

                    let w0 = cx_q | (cy_q << 11u) | (op_q << 21u);
                    let w1 = ax_q | (sig_maj_q << 10u) | (sig_min_q << 21u);
                    footprints[index] = vec2<u32>(w0, w1);
                }
            }
        }

        let distance = max(-dot(s.depth_row, vec4<f32>(center, 1.0)), s.range.x);
        var coordinate = distance - s.range.x;
        if s.range.w > 0.5 {
            coordinate = log(distance / s.range.x);
        }
        let key = u32(clamp((s.range.y - coordinate) * s.range.z, 0.0, 65535.0));
        keys_a[index] = key;
        atomicAdd(&local_hist[key & 0xFFu], 1u);
    }

    workgroupBarrier();
    tile_hists[tid * num_tiles + wid.x] = atomicLoad(&local_hist[tid]);
}
"#;

/// Exclusive Blelloch prefix sum over `tile_hists[0 .. 256 * num_tiles]`, writing `DrawIndirectArgs`
/// at `block_sums[0..4]` and `total_visible` at `tile_hists[256 * num_tiles]`.
pub(super) const SPLAT_SCAN_WGSL: &str = r#"
struct SortUniforms {
    depth_row: vec4<f32>,
    range: vec4<f32>,
    dims: vec4<u32>,
    cull_params: vec4<f32>,
    clip_from_model: mat4x4<f32>,
    side_planes: array<vec4<f32>, 4>,
};

const BLOCK_SUM_BASE: u32 = 8u;

@group(0) @binding(0) var<uniform> s: SortUniforms;
@group(0) @binding(1) var<storage, read_write> tile_hists: array<u32>;
@group(0) @binding(2) var<storage, read_write> block_sums: array<u32>;

var<workgroup> scan_smem: array<u32, 256>;

@compute @workgroup_size(256)
fn scan_blocks(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    let total_entries = 256u * bitcast<u32>(s.cull_params.y);
    var val = 0u;
    if gid.x < total_entries {
        val = tile_hists[gid.x];
    }
    scan_smem[tid] = val;
    workgroupBarrier();

    var offset = 1u;
    for (var d = 128u; d > 0u; d >>= 1u) {
        if tid < d {
            let ai = offset * (2u * tid + 1u) - 1u;
            let bi = offset * (2u * tid + 2u) - 1u;
            scan_smem[bi] += scan_smem[ai];
        }
        offset <<= 1u;
        workgroupBarrier();
    }

    if tid == 0u {
        block_sums[BLOCK_SUM_BASE + wid.x] = scan_smem[255u];
        scan_smem[255u] = 0u;
    }
    workgroupBarrier();

    for (var d = 1u; d < 256u; d <<= 1u) {
        offset >>= 1u;
        if tid < d {
            let ai = offset * (2u * tid + 1u) - 1u;
            let bi = offset * (2u * tid + 2u) - 1u;
            let t = scan_smem[ai];
            scan_smem[ai] = scan_smem[bi];
            scan_smem[bi] += t;
        }
        workgroupBarrier();
    }

    if gid.x < total_entries {
        tile_hists[gid.x] = scan_smem[tid];
    }
}

@compute @workgroup_size(256)
fn scan_block_sums(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let num_blocks = bitcast<u32>(s.cull_params.y);
    let chunk = (num_blocks + 255u) / 256u;
    let start = min(tid * chunk, num_blocks);
    let end = min(start + chunk, num_blocks);

    var local_sum = 0u;
    for (var i = start; i < end; i += 1u) {
        local_sum += block_sums[BLOCK_SUM_BASE + i];
    }
    scan_smem[tid] = local_sum;
    workgroupBarrier();

    var offset = 1u;
    for (var d = 128u; d > 0u; d >>= 1u) {
        if tid < d {
            let ai = offset * (2u * tid + 1u) - 1u;
            let bi = offset * (2u * tid + 2u) - 1u;
            scan_smem[bi] += scan_smem[ai];
        }
        offset <<= 1u;
        workgroupBarrier();
    }

    if tid == 0u {
        let total = scan_smem[255u];
        block_sums[0u] = 6u;
        block_sums[1u] = total;
        block_sums[2u] = 0u;
        block_sums[3u] = 0u;
        tile_hists[256u * num_blocks] = total;
        scan_smem[255u] = 0u;
    }
    workgroupBarrier();

    for (var d = 1u; d < 256u; d <<= 1u) {
        offset >>= 1u;
        if tid < d {
            let ai = offset * (2u * tid + 1u) - 1u;
            let bi = offset * (2u * tid + 2u) - 1u;
            let t = scan_smem[ai];
            scan_smem[ai] = scan_smem[bi];
            scan_smem[bi] += t;
        }
        workgroupBarrier();
    }

    var running = scan_smem[tid];
    for (var i = start; i < end; i += 1u) {
        let c = block_sums[BLOCK_SUM_BASE + i];
        block_sums[BLOCK_SUM_BASE + i] = running;
        running += c;
    }
}

@compute @workgroup_size(256)
fn add_block_offsets(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let total_entries = 256u * bitcast<u32>(s.cull_params.y);
    if gid.x >= total_entries {
        return;
    }
    let base = block_sums[BLOCK_SUM_BASE + wid.x];
    if base != 0u {
        tile_hists[gid.x] += base;
    }
}
"#;

/// Pass 0 low-byte workgroup-shared scatter (`1 KB` shared memory, single barrier, zero global atomics).
pub(super) const SPLAT_SCATTER0_WGSL: &str = r#"
struct SortUniforms {
    depth_row: vec4<f32>,
    range: vec4<f32>,
    dims: vec4<u32>,
    cull_params: vec4<f32>,
    clip_from_model: mat4x4<f32>,
    side_planes: array<vec4<f32>, 4>,
};

const CULLED_KEY: u32 = 0xffffffffu;

@group(0) @binding(0) var<uniform> s: SortUniforms;
@group(0) @binding(1) var<storage, read> keys_a: array<u32>;
@group(0) @binding(2) var<storage, read> tile_hists: array<u32>;
@group(0) @binding(3) var<storage, read_write> intermediate: array<u32>;

var<workgroup> wg_base: array<atomic<u32>, 256>;

@compute @workgroup_size(256)
fn scatter0(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    let count = s.dims.y;
    let num_tiles = bitcast<u32>(s.cull_params.y);
    let tile_base = wid.x * 1024u;

    atomicStore(&wg_base[tid], tile_hists[tid * num_tiles + wid.x]);
    workgroupBarrier();

    for (var k = 0u; k < 4u; k += 1u) {
        let idx = tile_base + k * 256u + tid;
        if idx < count {
            let key = keys_a[idx];
            if key != CULLED_KEY {
                let dst = atomicAdd(&wg_base[key & 0xFFu], 1u);
                intermediate[dst] = ((key & 0xFF00u) << 16u) | idx;
            }
        }
    }
}
"#;

/// Pass 1 per-tile 256-bin high-byte histogram over `intermediate[0 .. total_visible]`.
pub(super) const SPLAT_HIST1_WGSL: &str = r#"
struct SortUniforms {
    depth_row: vec4<f32>,
    range: vec4<f32>,
    dims: vec4<u32>,
    cull_params: vec4<f32>,
    clip_from_model: mat4x4<f32>,
    side_planes: array<vec4<f32>, 4>,
};

@group(0) @binding(0) var<uniform> s: SortUniforms;
@group(0) @binding(1) var<storage, read> intermediate: array<u32>;
@group(0) @binding(2) var<storage, read> block_sums: array<u32>;
@group(0) @binding(3) var<storage, read_write> tile_hists: array<u32>;

var<workgroup> local_hist: array<atomic<u32>, 256>;

@compute @workgroup_size(256)
fn hist1(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    let num_tiles = bitcast<u32>(s.cull_params.y);
    let visible = block_sums[1u];
    let tile_base = wid.x * 1024u;
    if tile_base >= visible {
        tile_hists[tid * num_tiles + wid.x] = 0u;
        return;
    }

    atomicStore(&local_hist[tid], 0u);
    workgroupBarrier();

    for (var k = 0u; k < 4u; k += 1u) {
        let idx = tile_base + k * 256u + tid;
        if idx < visible {
            let hi = intermediate[idx] >> 24u;
            atomicAdd(&local_hist[hi], 1u);
        }
    }
    workgroupBarrier();
    tile_hists[tid * num_tiles + wid.x] = atomicLoad(&local_hist[tid]);
}
"#;

/// Pass 1 stable high-byte scatter (`@workgroup_size(256)`, `10 KB` shared memory, 4 steps/tile).
pub(super) const SPLAT_SCATTER1_WGSL: &str = r#"
struct SortUniforms {
    depth_row: vec4<f32>,
    range: vec4<f32>,
    dims: vec4<u32>,
    cull_params: vec4<f32>,
    clip_from_model: mat4x4<f32>,
    side_planes: array<vec4<f32>, 4>,
};

@group(0) @binding(0) var<uniform> s: SortUniforms;
@group(0) @binding(1) var<storage, read> intermediate: array<u32>;
@group(0) @binding(2) var<storage, read> tile_hists: array<u32>;
@group(0) @binding(3) var<storage, read_write> order: array<u32>;

var<workgroup> wg_base: array<u32, 256>;
var<workgroup> smem_hi: array<u32, 256>;
var<workgroup> warp_cnt: array<u32, 2048>;

@compute @workgroup_size(256)
fn scatter1(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let num_tiles = bitcast<u32>(s.cull_params.y);
    let visible = tile_hists[256u * num_tiles];
    let tile_base = wid.x * 1024u;
    if tile_base >= visible {
        return;
    }

    let tid = lid.x;
    let warp = tid >> 5u;
    let lane = tid & 31u;
    let w_base = tid & 224u;

    wg_base[tid] = tile_hists[tid * num_tiles + wid.x];

    let steps = min(4u, (visible - tile_base + 255u) >> 8u);
    for (var k = 0u; k < steps; k += 1u) {
        for (var w = 0u; w < 8u; w += 1u) {
            warp_cnt[(w << 8u) | tid] = 0u;
        }
        let idx = tile_base + (k << 8u) + tid;
        let valid = idx < visible;
        var pk = 0u;
        var b = 256u;
        if valid {
            pk = intermediate[idx];
            b = pk >> 24u;
        }
        smem_hi[tid] = b;
        workgroupBarrier();

        var intra_rank = 0u;
        if valid {
            var w_tot = 0u;
            for (var l = 0u; l < 32u; l += 1u) {
                let same = u32(smem_hi[w_base + l] == b);
                if l < lane {
                    intra_rank += same;
                }
                w_tot += same;
            }
            if intra_rank == 0u {
                warp_cnt[(warp << 8u) | b] = w_tot;
            }
        }
        workgroupBarrier();

        var acc = wg_base[tid];
        for (var w = 0u; w < 8u; w += 1u) {
            let slot = (w << 8u) | tid;
            let c = warp_cnt[slot];
            warp_cnt[slot] = acc;
            acc += c;
        }
        wg_base[tid] = acc;
        workgroupBarrier();

        if valid {
            let dst = warp_cnt[(warp << 8u) | b] + intra_rank;
            order[dst] = pk & 0x00FFFFFFu;
        }
        workgroupBarrier();
    }
}
"#;
