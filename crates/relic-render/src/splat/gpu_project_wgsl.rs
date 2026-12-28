//! WGSL shaders for Hierarchical Transmittance (Hi-T) occlusion culling and 3-pass parallel
//! stream compaction (`--features compute`).

pub(super) const HI_T_ACCUM_WGSL: &str = r#"
// Pure-WGSL IEEE-754 half-float unpack shim; remove once `rune-wgsl/src/msl/` lowers `unpack2x16float`.
fn _relic_f16_bits_to_f32(h: u32) -> f32 {
    let sign = (h & 0x8000u) << 16u;
    let exp = (h >> 10u) & 0x1fu;
    let mant = h & 0x03ffu;
    if exp == 0u {
        if mant == 0u { return bitcast<f32>(sign); }
        let v = f32(mant) * (1.0 / 16777216.0);
        return select(v, -v, sign != 0u);
    }
    if exp == 31u {
        return bitcast<f32>(sign | 0x7f800000u | (mant << 13u));
    }
    return bitcast<f32>(sign | ((exp + 112u) << 23u) | (mant << 13u));
}

fn _relic_unpack2x16float(p: u32) -> vec2<f32> {
    return vec2<f32>(_relic_f16_bits_to_f32(p & 0xffffu), _relic_f16_bits_to_f32(p >> 16u));
}

struct SliceUniform {
    slice_index: u32,
    num_slices: u32,
    hi_t_w: u32,
    hi_t_h: u32,
};

struct ProjectedSplat {
    center_depth_lx: vec4<f32>,
    axes: vec4<f32>,
    color_ly: vec4<u32>,
};

const MAX_E2_F32: f32 = 6.4921277;
const MIN_ALPHA: f32 = 0.00392;
const INDIRECT_BASE: u32 = 256u;

@group(0) @binding(0) var<uniform> slice_u: SliceUniform;
@group(0) @binding(1) var<storage, read> block_sums: array<u32>;
@group(0) @binding(2) var<storage, read> projected: array<ProjectedSplat>;

struct HitVertOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) @interpolate(linear) local: vec2<f32>,
    @location(1) @interpolate(flat) opacity: f32,
};

@vertex
fn vs_hit_accum(
    @location(0) corner: vec2<f32>,
    @builtin(instance_index) inst: u32,
) -> HitVertOut {
    var out: HitVertOut;
    out.clip_pos = vec4<f32>(0.0, 0.0, 2.0, 1.0);
    out.local = vec2<f32>(0.0);
    out.opacity = 0.0;

    let visible = block_sums[INDIRECT_BASE + 1u];
    if visible == 0u {
        return out;
    }
    let slice_len = (visible + slice_u.num_slices - 1u) / slice_u.num_slices;
    if inst >= slice_len {
        return out;
    }
    let front_end = visible - min(visible, slice_u.slice_index * slice_len);
    let front_start = visible - min(visible, (slice_u.slice_index + 1u) * slice_len);
    let slot = front_start + inst;
    if slot >= front_end {
        return out;
    }

    let sp = projected[slot];
    if sp.center_depth_lx.z > 1.0 {
        return out;
    }
    let local_scale = vec2<f32>(sp.center_depth_lx.w, bitcast<f32>(sp.color_ly.z));
    let c1 = _relic_unpack2x16float(sp.color_ly.y);

    out.clip_pos = vec4<f32>(
        sp.center_depth_lx.xy + corner.x * sp.axes.xy + corner.y * sp.axes.zw,
        0.5,
        1.0,
    );
    out.local = corner * local_scale;
    out.opacity = c1.y;
    return out;
}

@fragment
fn fs_hit_accum(in: HitVertOut) -> @location(0) f32 {
    let e2 = dot(in.local, in.local);
    if e2 > MAX_E2_F32 {
        return 0.0;
    }
    let alpha = in.opacity * exp2(-e2);
    if alpha < MIN_ALPHA {
        return 0.0;
    }
    return -log(1.0 - min(alpha, 0.999));
}
"#;

/// 2×2 min-reduction pass (`mip L -> mip L+1`).
pub(super) const HI_T_DOWN2_WGSL: &str = r#"
@group(0) @binding(0) var src_tex: texture_2d<f32>;

@vertex
fn vs_down(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let uv = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
}

@fragment
fn fs_down(@builtin(position) pos: vec4<f32>) -> @location(0) f32 {
    let base = vec2<u32>(pos.xy) * 2u;
    let a = textureLoad(src_tex, base + vec2<u32>(0u, 0u), 0).r;
    let b = textureLoad(src_tex, base + vec2<u32>(1u, 0u), 0).r;
    let c = textureLoad(src_tex, base + vec2<u32>(0u, 1u), 0).r;
    let d = textureLoad(src_tex, base + vec2<u32>(1u, 1u), 0).r;
    return min(min(a, b), min(c, d));
}
"#;

pub(super) const HI_T_CULL_WGSL: &str = r#"
struct SliceUniform {
    slice_index: u32,
    num_slices: u32,
    hi_t_w: u32,
    hi_t_h: u32,
};

struct ProjectedSplat {
    center_depth_lx: vec4<f32>,
    axes: vec4<f32>,
    color_ly: vec4<u32>,
};

const INDIRECT_BASE: u32 = 256u;
// -ln(1/512) = 6.238325: any pixel with neg_log_T >= this has T <= 1/512 (< 0.5 LSB).
const THRESHOLD: f32 = 6.238325;

@group(0) @binding(0) var<uniform> slice_u: SliceUniform;
@group(0) @binding(1) var<storage, read> block_sums: array<u32>;
@group(0) @binding(2) var<storage, read_write> projected: array<ProjectedSplat>;
@group(0) @binding(3) var hi_t_tex: texture_2d<f32>;

@compute @workgroup_size(256)
fn cull_slice(@builtin(global_invocation_id) id: vec3<u32>) {
    let visible = block_sums[INDIRECT_BASE + 1u];
    if visible == 0u {
        return;
    }
    let slice_len = (visible + slice_u.num_slices - 1u) / slice_u.num_slices;
    let local_idx = id.x;
    if local_idx >= slice_len {
        return;
    }
    let front_end = visible - min(visible, slice_u.slice_index * slice_len);
    let front_start = visible - min(visible, (slice_u.slice_index + 1u) * slice_len);
    let slot = front_start + local_idx;
    if slot >= front_end {
        return;
    }

    let sp = projected[slot];
    if sp.center_depth_lx.z > 1.0 {
        return;
    }

    let hi_w = f32(slice_u.hi_t_w);
    let hi_h = f32(slice_u.hi_t_h);
    let half_hi = vec2<f32>(hi_w * 0.5, hi_h * 0.5);
    let center_tx = vec2<f32>(
        (sp.center_depth_lx.x * 0.5 + 0.5) * hi_w,
        (0.5 - sp.center_depth_lx.y * 0.5) * hi_h,
    );
    let major_tx = sp.axes.xy * half_hi;
    let minor_tx = sp.axes.zw * half_hi;
    let half_ext = sqrt(major_tx * major_tx + minor_tx * minor_tx) + vec2<f32>(0.5);

    let min_tx = center_tx - half_ext;
    let max_tx = center_tx + half_ext;
    if max_tx.x < 0.0 || max_tx.y < 0.0 || min_tx.x >= hi_w || min_tx.y >= hi_h {
        projected[slot].center_depth_lx.z = 2.0;
        return;
    }

    let tx0 = u32(clamp(floor(min_tx.x), 0.0, hi_w - 1.0));
    let ty0 = u32(clamp(floor(min_tx.y), 0.0, hi_h - 1.0));
    let tx1 = u32(clamp(floor(max_tx.x), 0.0, hi_w - 1.0));
    let ty1 = u32(clamp(floor(max_tx.y), 0.0, hi_h - 1.0));

    // Pick tightest mip (0..=5) where AABB fits in <= 2x2 texels (at most 4 loads).
    let span = max(tx1 - tx0, ty1 - ty0);
    var mip = 0u;
    if span > 1u {
        mip = min(5u, 32u - countLeadingZeros(span - 1u));
    }
    let mx0 = tx0 >> mip;
    let my0 = ty0 >> mip;
    let mx1 = tx1 >> mip;
    let my1 = ty1 >> mip;
    if (mx1 - mx0) > 3u || (my1 - my0) > 3u {
        return;
    }

    for (var my = my0; my <= my1; my += 1u) {
        for (var mx = mx0; mx <= mx1; mx += 1u) {
            if textureLoad(hi_t_tex, vec2<u32>(mx, my), i32(mip)).r < THRESHOLD {
                return;
            }
        }
    }
    projected[slot].center_depth_lx.z = 2.0;
}
"#;

/// Pass 1 of 3-pass parallel stream compaction: count surviving splats per 256-thread workgroup.
pub(super) const COMPACT_COUNT_WGSL: &str = r#"
struct ProjectedSplat {
    center_depth_lx: vec4<f32>,
    axes: vec4<f32>,
    color_ly: vec4<u32>,
};

const INDIRECT_BASE: u32 = 256u;

@group(0) @binding(0) var<storage, read> block_sums: array<u32>;
@group(0) @binding(1) var<storage, read> projected: array<ProjectedSplat>;
@group(0) @binding(2) var<storage, read_write> wg_counts: array<u32>;

var<workgroup> smem: array<u32, 256>;

@compute @workgroup_size(256)
fn compact_count(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let visible = block_sums[INDIRECT_BASE + 1u];
    let slot = gid.x;
    var alive = 0u;
    if slot < visible && projected[slot].center_depth_lx.z <= 1.0 {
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
const INDIRECT_BASE: u32 = 256u;
const INDIRECT_COMPACT_BASE: u32 = 260u;

@group(0) @binding(0) var<storage, read_write> block_sums: array<u32>;
@group(0) @binding(1) var<storage, read_write> wg_counts: array<u32>;

var<workgroup> smem: array<u32, 256>;

@compute @workgroup_size(256)
fn compact_prefix(@builtin(local_invocation_id) lid: vec3<u32>) {
    let visible = block_sums[INDIRECT_BASE + 1u];
    let num_wgs = (visible + 255u) / 256u;
    let chunk = (num_wgs + 255u) / 256u;
    let start = lid.x * chunk;
    let end = min(start + chunk, num_wgs);

    var local_sum = 0u;
    for (var i = start; i < end; i += 1u) {
        local_sum += wg_counts[i];
    }
    smem[lid.x] = local_sum;
    workgroupBarrier();

    var offset = 0u;
    for (var j = 0u; j < lid.x; j += 1u) {
        offset += smem[j];
    }
    for (var i = start; i < end; i += 1u) {
        let c = wg_counts[i];
        wg_counts[i] = offset;
        offset += c;
    }
    if lid.x == 255u {
        block_sums[INDIRECT_COMPACT_BASE + 0u] = 6u;
        block_sums[INDIRECT_COMPACT_BASE + 1u] = offset;
        block_sums[INDIRECT_COMPACT_BASE + 2u] = 0u;
        block_sums[INDIRECT_COMPACT_BASE + 3u] = 0u;
    }
}
"#;

/// Pass 3 of stream compaction: scatter surviving `ProjectedSplat`s in back-to-front order.
pub(super) const COMPACT_SCATTER_WGSL: &str = r#"
struct ProjectedSplat {
    center_depth_lx: vec4<f32>,
    axes: vec4<f32>,
    color_ly: vec4<u32>,
};

const INDIRECT_BASE: u32 = 256u;

@group(0) @binding(0) var<storage, read> block_sums: array<u32>;
@group(0) @binding(1) var<storage, read> projected: array<ProjectedSplat>;
@group(0) @binding(2) var<storage, read> wg_counts: array<u32>;
@group(0) @binding(3) var<storage, read_write> compacted: array<ProjectedSplat>;

var<workgroup> smem: array<u32, 256>;

@compute @workgroup_size(256)
fn compact_scatter(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let visible = block_sums[INDIRECT_BASE + 1u];
    let slot = gid.x;
    var alive = 0u;
    var sp: ProjectedSplat;
    if slot < visible {
        sp = projected[slot];
        if sp.center_depth_lx.z <= 1.0 {
            alive = 1u;
        }
    }
    smem[lid.x] = alive;
    workgroupBarrier();

    for (var stride = 1u; stride < 256u; stride <<= 1u) {
        var val = 0u;
        if lid.x >= stride {
            val = smem[lid.x - stride];
        }
        workgroupBarrier();
        smem[lid.x] += val;
        workgroupBarrier();
    }
    if alive == 1u {
        let local_off = smem[lid.x] - 1u;
        let dst = wg_counts[wid.x] + local_off;
        compacted[dst] = sp;
    }
}
"#;
