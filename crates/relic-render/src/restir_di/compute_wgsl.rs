//! Compute WGSL shaders for [`super::RestirDiPass`] (`--features compute`):
//! - **Pass 1 + Pass 2 (`cs_restir_initial_temporal`)**: cooperative `8 × 8` workgroup shared-memory
//!   `64`-candidate Vose alias-table tile + `M = 32` division-free per-cell stratified STBN RIS
//!   draws, L1-resident stackless skip-pointer BVH visibility reuse on the winning sample, and
//!   in-register previous-frame reprojected Temporal Reuse with unbiased Balance-Heuristic MIS
//!   reading `16`-byte pre-unprojected history records (`0` previous-frame G-buffer texture loads).
//! - **Pass 3 (`cs_restir_spatial`)**: 2-pass 5-tap STBN-rotated Vogel disk neighbor reuse reading
//!   `16`-byte pre-unprojected SLC cell-surface records with octahedral pre-rejection and Lin et al.
//!   (SIGGRAPH 2022) unbiased Pairwise MIS merge.
//!
//! Portable across MSL, SPIR-V, and HLSL (`wgpu::Features::empty()`, `<= 4` storage buffers per
//! shader stage, zero thread-local stack arrays, zero `textureLoad` inside `select()`).

/// Shared WGSL structs, PCG + STBN random generators, 16-byte `vec4<u32>` reservoir/surface
/// codecs, and fast Cook-Torrance GGX target PDF.
pub(crate) const RESTIR_COMMON_WGSL: &str = r#"
const PI: f32 = 3.14159265359;
const TAU: f32 = 6.28318530718;
const GOLDEN_ANGLE: f32 = 2.39996322973;

struct Reservoir {
    light_idx: u32,
    w_sum: f32,
    m: u32,
    weight: f32,
};

struct GpuRestirLight {
    pos_range: vec4<f32>,
    color_pdf: vec4<f32>,
    dir_cos_outer: vec4<f32>,
    alias_prob: f32,
    alias_idx: u32,
    inv_cone_delta: f32,
    emitter_radius: f32,
};

struct GpuRestirBvhNode {
    aabb_min: vec3<f32>,
    miss_idx: u32,
    aabb_max: vec3<f32>,
    primitive_kind: u32,
};

struct RestirUniforms {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    prev_view_proj: mat4x4<f32>,
    prev_inv_view_proj: mat4x4<f32>,
    camera_pos_hdr: vec4<f32>,
    prev_camera_pos: vec4<f32>,
    viewport: vec4<f32>,
    params_a: vec4<f32>,
    params_b: vec4<f32>,
    counts_a: vec4<u32>,
    counts_b: vec4<u32>,
    res_dims: vec4<u32>,
};

struct RestirSurface {
    world_pos: vec3<f32>,
    n: vec3<f32>,
    v: vec3<f32>,
    ndotv: f32,
    cam_dist: f32,
    roughness: f32,
    alpha2: f32,
    k_direct: f32,
    diff_rgb: vec3<f32>,
    diff_luma: f32,
    f0_luma: f32,
    valid: bool,
};

fn empty_reservoir() -> Reservoir {
    var r: Reservoir;
    r.light_idx = 0u;
    r.w_sum = 0.0;
    r.m = 0u;
    r.weight = 0.0;
    return r;
}

fn pack_reservoir_u4(r: Reservoir) -> vec4<u32> {
    return vec4<u32>(r.light_idx, bitcast<u32>(r.w_sum), r.m, bitcast<u32>(r.weight));
}

fn unpack_reservoir_u4(raw: vec4<u32>) -> Reservoir {
    var r: Reservoir;
    r.light_idx = raw.x;
    r.w_sum = bitcast<f32>(raw.y);
    r.m = raw.z;
    r.weight = bitcast<f32>(raw.w);
    return r;
}

fn curr_subpixel_jitter() -> vec2<i32> {
    return vec2<i32>(i32(u.res_dims.w & 1u), i32((u.res_dims.w >> 1u) & 1u));
}

fn res_cell_to_full_px(rc: vec2<i32>, jit: vec2<i32>) -> vec2<i32> {
    let full_max = vec2<i32>(i32(u.viewport.x) - 1, i32(u.viewport.y) - 1);
    let scale = i32(u.res_dims.z);
    return clamp(rc * scale + jit, vec2<i32>(0), full_max);
}

fn pcg_hash(v_in: u32) -> u32 {
    let state = v_in * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn init_rng(px: vec2<u32>, frame: u32, salt: u32) -> u32 {
    return pcg_hash(px.x + pcg_hash(px.y + pcg_hash(frame * 13u + salt)));
}

fn pcg_next(state: ptr<function, u32>) -> f32 {
    let s = *state * 747796405u + 2891336453u;
    *state = s;
    let word = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    let out = (word >> 22u) ^ word;
    return f32(out >> 8u) * (1.0 / 16777216.0);
}

fn oct_sign_nz(v: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(
        select(-1.0, 1.0, v.x >= 0.0),
        select(-1.0, 1.0, v.y >= 0.0),
    );
}

fn decode_oct_01(e01: vec2<f32>) -> vec3<f32> {
    let e = e01 * 2.0 - vec2<f32>(1.0);
    var n = vec3<f32>(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
    if (n.z < 0.0) {
        let folded = (vec2<f32>(1.0) - abs(n.yx)) * oct_sign_nz(n.xy);
        n = vec3<f32>(folded.x, folded.y, n.z);
    }
    return normalize(n);
}

fn encode_oct_01_vec(n: vec3<f32>) -> vec2<f32> {
    let l1 = max(abs(n.x) + abs(n.y) + abs(n.z), 1e-8);
    var p = n.xy / l1;
    if (n.z < 0.0) {
        p = (vec2<f32>(1.0) - abs(p.yx)) * oct_sign_nz(p);
    }
    return clamp(p * 0.5 + vec2<f32>(0.5), vec2<f32>(0.0), vec2<f32>(1.0));
}

fn pack_cell_surface_u4(surf: RestirSurface) -> vec4<u32> {
    if (!surf.valid) {
        return vec4<u32>(0u);
    }
    let oct01 = encode_oct_01_vec(surf.n);
    let bx = u32(oct01.x * 255.0 + 0.5) & 255u;
    let by = u32(oct01.y * 255.0 + 0.5) & 255u;
    let r8 = clamp(u32(surf.roughness * 254.0 + 1.5), 1u, 255u);
    let d4 = u32(clamp(sqrt(max(surf.diff_luma, 0.0)), 0.0, 1.0) * 15.0 + 0.5) & 15u;
    let f4 = u32(clamp(sqrt(max(surf.f0_luma, 0.0)), 0.0, 1.0) * 15.0 + 0.5) & 15u;
    let packed = bx | (by << 8u) | (r8 << 16u) | (d4 << 24u) | (f4 << 28u);
    return vec4<u32>(
        bitcast<u32>(surf.world_pos.x),
        bitcast<u32>(surf.world_pos.y),
        bitcast<u32>(surf.world_pos.z),
        packed,
    );
}

fn unpack_cell_surface_u4(raw: vec4<u32>, cam_pos: vec3<f32>) -> RestirSurface {
    var surf: RestirSurface;
    let p = raw.w;
    if (p == 0u) {
        surf.valid = false;
        return surf;
    }
    let world_pos = vec3<f32>(bitcast<f32>(raw.x), bitcast<f32>(raw.y), bitcast<f32>(raw.z));
    let oct01 = vec2<f32>(f32(p & 255u), f32((p >> 8u) & 255u)) * (1.0 / 255.0);
    let n = decode_oct_01(oct01);
    let roughness = clamp(f32((p >> 16u) & 255u) * (1.0 / 255.0), 0.04, 1.0);
    let d_sqrt = f32((p >> 24u) & 15u) * (1.0 / 15.0);
    let f_sqrt = f32((p >> 28u) & 15u) * (1.0 / 15.0);

    let to_cam = cam_pos - world_pos;
    let cam_dist = max(length(to_cam), 1e-4);
    let v = to_cam / cam_dist;
    let alpha = max(roughness * roughness, 0.002);
    let r1 = roughness + 1.0;

    surf.world_pos = world_pos;
    surf.n = n;
    surf.v = v;
    surf.ndotv = max(dot(n, v), 1e-4);
    surf.cam_dist = cam_dist;
    surf.roughness = roughness;
    surf.alpha2 = alpha * alpha;
    surf.k_direct = (r1 * r1) * 0.125;
    surf.diff_luma = d_sqrt * d_sqrt;
    surf.diff_rgb = vec3<f32>(surf.diff_luma);
    surf.f0_luma = f_sqrt * f_sqrt;
    surf.valid = true;
    return surf;
}

fn unproject_world(uv: vec2<f32>, depth: f32, inv_vp: mat4x4<f32>) -> vec3<f32> {
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
    let h = inv_vp * ndc;
    return h.xyz / max(abs(h.w), 1e-7);
}

fn luminance_rgb(c: vec3<f32>) -> f32 {
    return 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z;
}

fn pow5_scalar(x: f32) -> f32 {
    let x2 = x * x;
    return x2 * x2 * x;
}

fn eval_light_radiance_and_dir(
    world_pos: vec3<f32>,
    light: GpuRestirLight,
) -> vec4<f32> {
    let to_light = light.pos_range.xyz - world_pos;
    let dist2 = dot(to_light, to_light);
    let cutoff = light.pos_range.w;
    if (cutoff > 0.0) {
        let c2 = cutoff * cutoff;
        if (dist2 >= c2) {
            return vec4<f32>(0.0);
        }
        let r_emit = max(light.emitter_radius, 0.05);
        let ratio2 = dist2 / c2;
        let win = clamp(1.0 - ratio2 * ratio2, 0.0, 1.0);
        var atten = (win * win) / max(dist2, r_emit * r_emit);
        let inv_dist = inverseSqrt(max(dist2, 1e-8));
        let l = to_light * inv_dist;
        if (light.dir_cos_outer.w > -1.5) {
            let cos_cone = dot(-l, light.dir_cos_outer.xyz);
            let t = clamp((cos_cone - light.dir_cos_outer.w) * light.inv_cone_delta, 0.0, 1.0);
            if (t <= 0.0) {
                return vec4<f32>(0.0);
            }
            atten = atten * (t * t * (3.0 - 2.0 * t));
        }
        return vec4<f32>(l, atten);
    }
    let r_emit = max(light.emitter_radius, 0.05);
    var atten = 1.0 / max(dist2, r_emit * r_emit);
    let inv_dist = inverseSqrt(max(dist2, 1e-8));
    let l = to_light * inv_dist;
    if (light.dir_cos_outer.w > -1.5) {
        let cos_cone = dot(-l, light.dir_cos_outer.xyz);
        let t = clamp((cos_cone - light.dir_cos_outer.w) * light.inv_cone_delta, 0.0, 1.0);
        if (t <= 0.0) {
            return vec4<f32>(0.0);
        }
        atten = atten * (t * t * (3.0 - 2.0 * t));
    }
    return vec4<f32>(l, atten);
}

// Division-free target PDF `p_hat(light)` using `refl_v` + `inverseSqrt(max(dist2, r_emit2))`!
fn eval_target_pdf_fast(
    surf: RestirSurface,
    refl_v: vec3<f32>,
    spec_gain: f32,
    pos_c2: vec4<f32>,
    inv_c2: f32,
    light_luma_base: f32,
    r_emit2: f32,
) -> f32 {
    let to_light = pos_c2.xyz - surf.world_pos;
    let dist2 = dot(to_light, to_light);
    let n_dot_unnorm = dot(surf.n, to_light);
    if (dist2 >= pos_c2.w || n_dot_unnorm <= 0.0) {
        return 0.0;
    }
    let ratio2 = dist2 * inv_c2;
    let win = max(1.0 - ratio2 * ratio2, 0.0);
    let inv_d = inverseSqrt(max(dist2, 1e-8));
    let inv_safe_d2 = min(inv_d * inv_d, 1.0 / r_emit2);
    let atten = (win * win) * inv_safe_d2;
    let ndotl = n_dot_unnorm * inv_d;
    let rdotl = max(dot(refl_v, to_light) * inv_d, 0.0);
    let r2 = rdotl * rdotl;
    let r8 = (r2 * r2) * (r2 * r2);
    let brdf = (1.0 - surf.f0_luma) * surf.diff_luma * (1.0 / PI) + spec_gain * r8;
    return max(brdf * (light_luma_base * atten * ndotl), 0.0);
}

fn eval_target_pdf(surf: RestirSurface, light: GpuRestirLight) -> f32 {
    let ld = eval_light_radiance_and_dir(surf.world_pos, light);
    if (ld.w <= 0.0) {
        return 0.0;
    }
    let l = ld.xyz;
    let ndotl = dot(surf.n, l);
    if (ndotl <= 1e-5) {
        return 0.0;
    }
    let refl_v = surf.n * (2.0 * surf.ndotv) - surf.v;
    let rdotl = max(dot(refl_v, l), 0.0);
    let r2 = rdotl * rdotl;
    let r8 = (r2 * r2) * (r2 * r2);
    let spec_gain = surf.f0_luma * min(1.5 / max(surf.roughness, 0.08), 14.0);
    let brdf = (1.0 - surf.f0_luma) * surf.diff_luma * (1.0 / PI) + spec_gain * r8;
    return max(brdf * (luminance_rgb(light.color_pdf.rgb) * ld.w * ndotl), 0.0);
}

fn empty_packed_light_a() -> vec4<u32> {
    return bitcast<vec4<u32>>(vec4<f32>(0.0, 0.0, 0.0, -1.0));
}
"#;

/// Stackless skip-pointer BVH shadow query WGSL chunk.
pub(crate) const RESTIR_VISIBILITY_WGSL: &str = r#"
fn trace_bvh_shadow(
    origin: vec3<f32>,
    dir: vec3<f32>,
    max_t: f32,
    node_count: u32,
) -> f32 {
    if (node_count == 0u || max_t <= 0.04) {
        return 1.0;
    }
    let safe_dir = vec3<f32>(
        select(dir.x, select(-1e-6, 1e-6, dir.x >= 0.0), abs(dir.x) < 1e-6),
        select(dir.y, select(-1e-6, 1e-6, dir.y >= 0.0), abs(dir.y) < 1e-6),
        select(dir.z, select(-1e-6, 1e-6, dir.z >= 0.0), abs(dir.z) < 1e-6),
    );
    let inv_dir = vec3<f32>(1.0) / safe_dir;
    var idx: u32 = 0u;
    var guard: u32 = 0u;
    while (idx < node_count && guard < 512u) {
        guard = guard + 1u;
        let node = bvh_nodes[idx];
        let t0 = (node.aabb_min - origin) * inv_dir;
        let t1 = (node.aabb_max - origin) * inv_dir;
        let tmin = min(t0, t1);
        let tmax = max(t0, t1);
        let t_near = max(tmin.x, max(tmin.y, tmin.z));
        let t_far = min(tmax.x, min(tmax.y, tmax.z));
        if (t_far >= 0.03 && t_near < max_t && t_near <= t_far) {
            if (node.primitive_kind == 1u) {
                if (t_near >= 0.03) {
                    return 0.0;
                }
                idx = node.miss_idx;
                continue;
            }
            if (node.primitive_kind == 2u) {
                let center = 0.5 * (node.aabb_min + node.aabb_max);
                let radius = 0.5 * (node.aabb_max.x - node.aabb_min.x);
                let oc = origin - center;
                let b_half = dot(oc, dir);
                let c = dot(oc, oc) - radius * radius;
                let disc = b_half * b_half - c;
                if (disc > 0.0) {
                    let t_enter = -b_half - sqrt(disc);
                    if (t_enter >= 0.03 && t_enter < max_t) {
                        return 0.0;
                    }
                }
                idx = node.miss_idx;
                continue;
            }
            idx = idx + 1u;
        } else {
            idx = node.miss_idx;
        }
    }
    return 1.0;
}
"#;

/// Surface reconstruction helper reading `(curr_depth_tex, curr_norm_tex, curr_diff_tex)` at full
/// G-buffer resolution `px`.
pub(crate) const RESTIR_LOAD_CURR_SURFACE_WGSL: &str = r#"
fn finish_surface(
    world_pos: vec3<f32>,
    cam_pos: vec3<f32>,
    n: vec3<f32>,
    roughness: f32,
    diff_rgb: vec3<f32>,
    f0_luma: f32,
) -> RestirSurface {
    var surf: RestirSurface;
    let to_cam = cam_pos - world_pos;
    let cam_dist = max(length(to_cam), 1e-4);
    let v = to_cam / cam_dist;
    let alpha = max(roughness * roughness, 0.002);
    let r1 = roughness + 1.0;
    surf.world_pos = world_pos;
    surf.n = n;
    surf.v = v;
    surf.ndotv = max(dot(n, v), 1e-4);
    surf.cam_dist = cam_dist;
    surf.roughness = roughness;
    surf.alpha2 = alpha * alpha;
    surf.k_direct = (r1 * r1) * 0.125;
    surf.diff_rgb = diff_rgb;
    surf.diff_luma = luminance_rgb(diff_rgb);
    surf.f0_luma = f0_luma;
    surf.valid = (surf.diff_luma + surf.f0_luma) > 1e-5;
    return surf;
}

fn load_curr_surface(px: vec2<i32>) -> RestirSurface {
    var empty: RestirSurface;
    empty.valid = false;
    let d = textureLoad(curr_depth_tex, px, 0);
    if (d >= 0.99999) {
        return empty;
    }
    let uv = (vec2<f32>(px) + vec2<f32>(0.5)) * u.viewport.zw;
    let world_pos = unproject_world(uv, d, u.inv_view_proj);
    let nr = textureLoad(curr_norm_tex, px, 0);
    if (nr.w >= 0.5) {
        let n = decode_oct_01(nr.xy);
        let roughness = clamp(nr.z, 0.04, 1.0);
        let da = textureLoad(curr_diff_tex, px, 0);
        return finish_surface(world_pos, u.camera_pos_hdr.xyz, n, roughness, da.rgb * da.rgb, da.a * da.a);
    }

    let to_cam = u.camera_pos_hdr.xyz - world_pos;
    var n = normalize(to_cam);
    let dims = vec2<i32>(i32(u.viewport.x), i32(u.viewport.y));
    let px_r = min(px + vec2<i32>(1, 0), dims - vec2<i32>(1));
    let px_d = min(px + vec2<i32>(0, 1), dims - vec2<i32>(1));
    let dr = textureLoad(curr_depth_tex, px_r, 0);
    let dd = textureLoad(curr_depth_tex, px_d, 0);
    if (dr < 0.99999 && dd < 0.99999 && px_r.x != px.x && px_d.y != px.y) {
        let pr = unproject_world((vec2<f32>(px_r) + vec2<f32>(0.5)) * u.viewport.zw, dr, u.inv_view_proj);
        let pd = unproject_world((vec2<f32>(px_d) + vec2<f32>(0.5)) * u.viewport.zw, dd, u.inv_view_proj);
        let raw_n = cross(pd - world_pos, pr - world_pos);
        let nl2 = dot(raw_n, raw_n);
        if (nl2 > 1e-14) {
            n = raw_n * inverseSqrt(nl2);
            if (dot(n, to_cam) < 0.0) {
                n = -n;
            }
        }
    }
    return finish_surface(world_pos, u.camera_pos_hdr.xyz, n, 0.65, vec3<f32>(0.45), 0.04);
}
"#;

/// Fused Pass 1 (`Initial RIS + Visibility`) + Pass 2 (`Temporal Reuse`) WGSL
/// (`cs_restir_initial_temporal`, `@workgroup_size(8, 8, 1)`).
pub(crate) fn build_initial_temporal_wgsl() -> String {
    format!(
        "{RESTIR_COMMON_WGSL}\n{}\n{RESTIR_LOAD_CURR_SURFACE_WGSL}\n{RESTIR_VISIBILITY_WGSL}\n{}",
        r#"
@group(0) @binding(0) var<uniform> u: RestirUniforms;
@group(0) @binding(1) var<storage, read> lights: array<GpuRestirLight>;
@group(0) @binding(2) var<storage, read> bvh_nodes: array<GpuRestirBvhNode>;
@group(0) @binding(3) var<storage, read> hist_prev: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read_write> hist_curr: array<vec4<u32>>;
@group(0) @binding(5) var curr_depth_tex: texture_depth_2d;
@group(0) @binding(6) var curr_norm_tex: texture_2d<f32>;
@group(0) @binding(7) var curr_diff_tex: texture_2d<f32>;
@group(0) @binding(8) var stbn_tex: texture_2d<f32>;

var<workgroup> wg_pos_c2: array<vec4<f32>, 64>;
var<workgroup> wg_params: array<vec4<f32>, 64>;
var<workgroup> wg_dir_cos: array<vec4<f32>, 64>;
var<workgroup> wg_cone_delta: array<f32, 64>;
var<workgroup> wg_cand_idx_spot: array<u32, 64>;
"#,
        r#"
fn store_hist_curr_with_sample(res_total: u32, linear_idx: u32, r: Reservoir) {
    hist_curr[linear_idx] = pack_reservoir_u4(r);
    if (((u.counts_b.z >> 2u) & 3u) != 0u) {
        return;
    }
    let pack_base = 2u * res_total + 2u * linear_idx;
    if (r.weight > 0.0 && r.light_idx < u.counts_a.x) {
        let wl = lights[r.light_idx];
        let w_tag = select(
            max(wl.pos_range.w, 0.0),
            -f32(r.light_idx + 2u),
            wl.dir_cos_outer.w > -1.5,
        );
        hist_curr[pack_base] = bitcast<vec4<u32>>(vec4<f32>(wl.pos_range.xyz, w_tag));
        hist_curr[pack_base + 1u] = bitcast<vec4<u32>>(vec4<f32>(
            wl.color_pdf.rgb * (r.weight * u.params_a.w),
            max(wl.emitter_radius, 0.05),
        ));
    } else {
        hist_curr[pack_base] = empty_packed_light_a();
        hist_curr[pack_base + 1u] = vec4<u32>(0u);
    }
}

@compute @workgroup_size(8, 8, 1)
fn cs_restir_initial_temporal(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let rw = u.res_dims.x;
    let rh = u.res_dims.y;
    let res_total = rw * rh;
    let light_count = u.counts_a.x;
    let frame = u.counts_b.x;

    // 1. Cooperative 64-candidate alias-table draw into shared SRAM.
    if (light_count > 0u) {
        var tile_rng = pcg_hash(lid + pcg_hash(wid.x * 73u + wid.y * 997u + frame * 65537u));
        let u_col = (f32(lid) + pcg_next(&tile_rng)) * (1.0 / 64.0);
        let col = min(u32(u_col * f32(light_count)), light_count - 1u);
        let primary = lights[col];
        let cand_idx = select(primary.alias_idx, col, pcg_next(&tile_rng) < primary.alias_prob);
        let cl = lights[cand_idx];
        let r_e = max(cl.emitter_radius, 0.05);
        let cutoff = cl.pos_range.w;
        let has_c = cutoff > 0.0;
        let c2 = select(1e30, cutoff * cutoff, has_c);
        let inv_c2 = select(0.0, 1.0 / max(cutoff * cutoff, 1e-8), has_c);
        let is_spot = select(0u, 0x80000000u, cl.dir_cos_outer.w > -1.5);

        wg_pos_c2[lid] = vec4<f32>(cl.pos_range.xyz, c2);
        wg_params[lid] = vec4<f32>(
            luminance_rgb(cl.color_pdf.rgb),
            1.0 / max(cl.color_pdf.w, 1e-9),
            r_e * r_e,
            inv_c2,
        );
        if (is_spot != 0u) {
            wg_dir_cos[lid] = cl.dir_cos_outer;
            wg_cone_delta[lid] = cl.inv_cone_delta;
        }
        wg_cand_idx_spot[lid] = cand_idx | is_spot;
    }
    workgroupBarrier();

    if (gid.x >= rw || gid.y >= rh) {
        return;
    }
    let linear_idx = gid.y * rw + gid.x;
    if (light_count == 0u) {
        hist_curr[res_total + linear_idx] = vec4<u32>(0u);
        store_hist_curr_with_sample(res_total, linear_idx, empty_reservoir());
        return;
    }

    let rc = vec2<i32>(i32(gid.x), i32(gid.y));
    let full_px = res_cell_to_full_px(rc, curr_subpixel_jitter());
    let surf = load_curr_surface(full_px);
    let packed_surf = pack_cell_surface_u4(surf);
    hist_curr[res_total + linear_idx] = packed_surf;
    if (!surf.valid) {
        store_hist_curr_with_sample(res_total, linear_idx, empty_reservoir());
        return;
    }

    var rng = init_rng(gid.xy, frame, 0x9E3779B9u);
    let stbn_coord = vec2<i32>(
        i32((gid.x + frame * 17u) & 63u),
        i32((gid.y + frame * 29u) & 63u),
    );
    let stbn = textureLoad(stbn_tex, stbn_coord, 0);

    let m_init = clamp(u.counts_a.z, 1u, 64u);
    let inv_m = 1.0 / f32(m_init);
    let start_slot = u32(stbn.x * 64.0) & 63u;
    let odd_stride = ((u32(stbn.y * 32.0) << 1u) | 1u) & 63u;
    let refl_v = surf.n * (2.0 * surf.ndotv) - surf.v;
    let spec_gain = surf.f0_luma * min(1.5 / max(surf.roughness, 0.08), 14.0);

    // 2. Pass 1: Stream M = 32 power-weighted RIS candidates (zero divisions in loop!).
    var r_curr = empty_reservoir();
    var p_hat_win = 0.0;

    for (var s: u32 = 0u; s < m_init; s = s + 1u) {
        let slot = (start_slot + s * odd_stride) & 63u;
        let pc2 = wg_pos_c2[slot];
        let prm = wg_params[slot];
        var p_hat = eval_target_pdf_fast(surf, refl_v, spec_gain, pc2, prm.w, prm.x, prm.z);
        if (p_hat <= 0.0) {
            continue;
        }
        let idx_spot = wg_cand_idx_spot[slot];
        if ((idx_spot & 0x80000000u) != 0u) {
            let dc = wg_dir_cos[slot];
            let l_dir = normalize(pc2.xyz - surf.world_pos);
            let t = clamp((dot(-l_dir, dc.xyz) - dc.w) * wg_cone_delta[slot], 0.0, 1.0);
            p_hat = p_hat * (t * t * (3.0 - 2.0 * t));
            if (p_hat <= 0.0) {
                continue;
            }
        }
        let w_s = p_hat * (inv_m * prm.y);
        r_curr.w_sum = r_curr.w_sum + w_s;
        if (pcg_next(&rng) * r_curr.w_sum < w_s) {
            r_curr.light_idx = idx_spot & 0x7FFFFFFFu;
            p_hat_win = p_hat;
        }
    }

    r_curr.m = m_init;
    if (p_hat_win > 1e-7 && r_curr.w_sum > 0.0) {
        var vis = 1.0;
        if ((u.counts_b.z & 2u) != 0u && u.counts_a.y > 0u) {
            let win_l = lights[r_curr.light_idx];
            let origin = surf.world_pos + surf.n * 0.025;
            let delta = win_l.pos_range.xyz - origin;
            let dist = length(delta);
            let clearance = max(win_l.emitter_radius * 1.25, 0.08);
            if (dist > clearance + 0.04) {
                vis = trace_bvh_shadow(origin, delta / dist, dist - clearance, u.counts_a.y);
            }
        }
        if (vis > 0.0) {
            r_curr.weight = (r_curr.w_sum / p_hat_win) * vis;
        } else {
            r_curr.w_sum = 0.0;
            r_curr.weight = 0.0;
        }
    } else {
        r_curr.w_sum = 0.0;
        r_curr.weight = 0.0;
    }

    // 3. Pass 2 (fused in registers!): Reproject into `hist_prev` (`0` extra texture loads!) and
    //    merge with unbiased Balance-Heuristic MIS (`M_prev <= 20 * M_curr`).
    if ((u.counts_b.z & 1u) == 0u) {
        store_hist_curr_with_sample(res_total, linear_idx, r_curr);
        return;
    }

    let prev_clip = u.prev_view_proj * vec4<f32>(surf.world_pos, 1.0);
    if (prev_clip.w <= 1e-4) {
        store_hist_curr_with_sample(res_total, linear_idx, r_curr);
        return;
    }
    let prev_ndc = prev_clip.xyz / prev_clip.w;
    let prev_uv = vec2<f32>(prev_ndc.x * 0.5 + 0.5, 0.5 - prev_ndc.y * 0.5);
    if (prev_uv.x < 0.0 || prev_uv.x >= 1.0 || prev_uv.y < 0.0 || prev_uv.y >= 1.0) {
        store_hist_curr_with_sample(res_total, linear_idx, r_curr);
        return;
    }

    let res_dims_i = vec2<i32>(i32(rw), i32(rh));
    let prev_rc = clamp(
        vec2<i32>(prev_uv * vec2<f32>(f32(rw), f32(rh))),
        vec2<i32>(0),
        res_dims_i - vec2<i32>(1),
    );
    let prev_idx = u32(prev_rc.y) * rw + u32(prev_rc.x);
    let prev_surf_raw = hist_prev[res_total + prev_idx];
    if (prev_surf_raw.w == 0u) {
        store_hist_curr_with_sample(res_total, linear_idx, r_curr);
        return;
    }

    let prev_world = vec3<f32>(
        bitcast<f32>(prev_surf_raw.x),
        bitcast<f32>(prev_surf_raw.y),
        bitcast<f32>(prev_surf_raw.z),
    );
    if (abs(dot(surf.n, prev_world - surf.world_pos)) > u.params_a.y * max(surf.cam_dist, 0.35)) {
        store_hist_curr_with_sample(res_total, linear_idx, r_curr);
        return;
    }

    let surf_prev = unpack_cell_surface_u4(prev_surf_raw, u.prev_camera_pos.xyz);
    if (dot(surf.n, surf_prev.n) < u.params_a.z || abs(surf.roughness - surf_prev.roughness) > 0.35) {
        store_hist_curr_with_sample(res_total, linear_idx, r_curr);
        return;
    }

    let r_prev = unpack_reservoir_u4(hist_prev[prev_idx]);
    let m_t = min(r_prev.m, u.counts_a.w * max(r_curr.m, 1u));
    if (m_t == 0u || r_prev.light_idx >= light_count) {
        store_hist_curr_with_sample(res_total, linear_idx, r_curr);
        return;
    }

    let mc_f = f32(r_curr.m);
    let mt_f = f32(m_t);
    var out_r = empty_reservoir();
    var p_win_curr = 0.0;

    if (r_curr.weight > 0.0 && p_hat_win > 1e-7) {
        let pt_yc = eval_target_pdf(surf_prev, lights[r_curr.light_idx]);
        let denom = mc_f * p_hat_win + mt_f * pt_yc;
        let mis_c = select(0.0, (mc_f * p_hat_win) / denom, denom > 1e-12);
        out_r.w_sum = mis_c * p_hat_win * r_curr.weight;
        out_r.light_idx = r_curr.light_idx;
        p_win_curr = p_hat_win;
    }

    if (r_prev.weight > 0.0) {
        var pq_yt = p_hat_win;
        var pt_yt = 0.0;
        let lt = lights[r_prev.light_idx];
        if (r_curr.weight <= 0.0 || r_prev.light_idx != r_curr.light_idx) {
            pq_yt = eval_target_pdf(surf, lt);
        }
        if (pq_yt > 1e-7) {
            pt_yt = eval_target_pdf(surf_prev, lt);
            let denom = mc_f * pq_yt + mt_f * pt_yt;
            let mis_t = select(0.0, (mt_f * pt_yt) / denom, denom > 1e-12);
            let wt = mis_t * pq_yt * r_prev.weight;
            out_r.w_sum = out_r.w_sum + wt;
            if (wt > 0.0 && pcg_next(&rng) * out_r.w_sum < wt) {
                out_r.light_idx = r_prev.light_idx;
                p_win_curr = pq_yt;
            }
        }
    }

    out_r.m = r_curr.m + m_t;
    if (p_win_curr > 1e-7 && out_r.w_sum > 0.0) {
        out_r.weight = out_r.w_sum / p_win_curr;
    } else {
        out_r.w_sum = 0.0;
        out_r.weight = 0.0;
    }
    store_hist_curr_with_sample(res_total, linear_idx, out_r);
}
"#
    )
}

pub(crate) use super::spatial_wgsl::build_spatial_reuse_wgsl;
