//! Shared-memory compute WGSL shaders (`f32` and `enable f16;`) for [`super::taa_stage`]:
//! native `1:1` temporal history resolve (`16×16` workgroup, `18×18` shared-memory tile) and
//! temporal upscaling resolve (`16×16` output workgroup, up to `20×20` dynamic-extent shared
//! input tile).
//!
//! Cooperatively loads `color_tex` (and precomputes YCoCg once per input texel), `motion_depth_tex`
//! (when instanced meshes moved), and `depth_tex` (when the camera reprojects) into on-chip
//! `var<workgroup>` memory so every pixel's `3×3` YCoCg variance clamp and closest-depth motion
//! dilation read from workgroup SRAM instead of issuing `9`–`27` redundant global texture fetches
//! per pixel.

/// Native `1:1` `f32` compute TAA resolve (`@workgroup_size(16, 16, 1)`, `18×18` shared tile =
/// `12,960` B workgroup storage, under WebGPU's `16,384` B baseline limit).
///
/// Expects `SSAO_DEPTH_1X_DECL` or `SSAO_DEPTH_MSAA_DECL` (`@group(0) @binding(1)` + `load_depth`)
/// prepended above this body.
pub(super) const TAA_RESOLVE_COMPUTE_WGSL: &str = r#"
struct TaaUniforms {
    reproject: mat4x4<f32>,
    viewport: vec4<f32>,
    params: vec4<f32>,
    clip: vec4<f32>,
    output: vec4<f32>,
    upscale: vec4<f32>,
    flags: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: TaaUniforms;
@group(0) @binding(2) var color_tex: texture_2d<f32>;
@group(0) @binding(3) var history_tex: texture_2d<f32>;
@group(0) @binding(4) var lin_sampler: sampler;
@group(0) @binding(5) var velocity_tex: texture_2d<f32>;
@group(0) @binding(6) var motion_depth_tex: texture_depth_2d;
@group(0) @binding(8) var reactive_tex: texture_2d<f32>;
@group(0) @binding(9) var reactive_prev_tex: texture_2d<f32>;
@group(0) @binding(10) var out_tex: texture_storage_2d<rgba16float, write>;

var<workgroup> tile_rgba: array<vec4<f32>, 324>;
var<workgroup> tile_ycocg: array<vec3<f32>, 324>;
var<workgroup> tile_depth: array<f32, 324>;
var<workgroup> tile_mdepth: array<f32, 324>;

fn rgb_to_ycocg(c: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        0.25 * c.r + 0.5 * c.g + 0.25 * c.b,
        0.5 * c.r - 0.5 * c.b,
        -0.25 * c.r + 0.5 * c.g - 0.25 * c.b,
    );
}

fn ycocg_to_rgb(c: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(c.x + c.y - c.z, c.x + c.z, c.x - c.y - c.z);
}

fn catmull_rom(tex: texture_2d<f32>, uv: vec2<f32>, size: vec4<f32>) -> vec4<f32> {
    let sample_pos = uv * size.xy;
    let center = floor(sample_pos - vec2<f32>(0.5)) + vec2<f32>(0.5);
    let f = sample_pos - center;
    let w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
    let w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
    let w2 = f * (0.5 + f * (2.0 - 1.5 * f));
    let w3 = f * f * (-0.5 + 0.5 * f);
    let w12 = w1 + w2;
    let uv0 = (center - vec2<f32>(1.0)) * size.zw;
    let uv3 = (center + vec2<f32>(2.0)) * size.zw;
    let uv12 = (center + w2 / w12) * size.zw;
    var sum = textureSampleLevel(tex, lin_sampler, vec2<f32>(uv12.x, uv0.y), 0.0) * (w12.x * w0.y);
    sum += textureSampleLevel(tex, lin_sampler, vec2<f32>(uv0.x, uv12.y), 0.0) * (w0.x * w12.y);
    sum += textureSampleLevel(tex, lin_sampler, uv12, 0.0) * (w12.x * w12.y);
    sum += textureSampleLevel(tex, lin_sampler, vec2<f32>(uv3.x, uv12.y), 0.0) * (w3.x * w12.y);
    sum += textureSampleLevel(tex, lin_sampler, vec2<f32>(uv12.x, uv3.y), 0.0) * (w12.x * w3.y);
    let weight = w12.x * w0.y + w0.x * w12.y + w12.x * w12.y + w3.x * w12.y + w12.x * w3.y;
    return max(sum / max(weight, 1e-4), vec4<f32>(0.0));
}

fn sample_history(
    out_px: vec2<i32>,
    history_uv: vec2<f32>,
    out_size: vec4<f32>,
    motion: vec2<f32>,
    fresh: bool,
) -> vec4<f32> {
    if fresh {
        return vec4<f32>(0.0);
    }
    if all(abs(motion * out_size.xy) < vec2<f32>(1e-3)) {
        return max(textureLoad(history_tex, out_px, 0), vec4<f32>(0.0));
    }
    return catmull_rom(history_tex, history_uv, out_size);
}

fn clip_to_box(lo: vec3<f32>, hi: vec3<f32>, history: vec3<f32>) -> vec3<f32> {
    let center = 0.5 * (hi + lo);
    let extent = max(0.5 * (hi - lo), vec3<f32>(1e-3 + 1e-2 * max(center.x, 0.0)));
    let offset = history - center;
    let units = abs(offset / extent);
    return center + offset / max(max(units.x, max(units.y, units.z)), 1.0);
}

fn fill_taa_tile_slot(
    idx: u32,
    tile_origin: vec2<i32>,
    max_px: vec2<i32>,
    cam_reprojects: bool,
    has_stamped: bool,
) {
    let ty = i32(idx / 18u);
    let tx = i32(idx - u32(ty) * 18u);
    let q = clamp(tile_origin + vec2<i32>(tx, ty), vec2<i32>(0), max_px);
    let raw = textureLoad(color_tex, q, 0);
    let safe_rgb = max(raw.rgb, vec3<f32>(0.0));
    tile_rgba[idx] = vec4<f32>(safe_rgb, raw.a);
    tile_ycocg[idx] = rgb_to_ycocg(safe_rgb);
    if has_stamped {
        tile_mdepth[idx] = textureLoad(motion_depth_tex, q, 0);
    }
    if cam_reprojects {
        tile_depth[idx] = load_depth(q);
    }
}

fn check_stamped_depth(
    q: vec2<i32>,
    md: f32,
    best_d: ptr<function, f32>,
    best_px: ptr<function, vec2<i32>>,
    best_md: ptr<function, f32>,
) {
    let d = load_depth(q);
    if d < *best_d {
        *best_d = d;
        *best_px = q;
        *best_md = md;
    }
}

fn check_tile_depth(
    slot: u32,
    q: vec2<i32>,
    best_d: ptr<function, f32>,
    best_px: ptr<function, vec2<i32>>,
    best_slot: ptr<function, u32>,
) {
    let d = tile_depth[slot];
    if d < *best_d {
        *best_d = d;
        *best_px = q;
        *best_slot = slot;
    }
}

fn resolve_motion_tiled(
    r0: u32,
    r1: u32,
    r2: u32,
    x0: i32,
    x1: i32,
    x2: i32,
    y0: i32,
    y1: i32,
    y2: i32,
    cam_reprojects: bool,
    has_stamped: bool,
) -> vec2<f32> {
    if !cam_reprojects && !has_stamped {
        return vec2<f32>(0.0);
    }

    let p00 = vec2<i32>(x0, y0);
    let p10 = vec2<i32>(x1, y0);
    let p20 = vec2<i32>(x2, y0);
    let p01 = vec2<i32>(x0, y1);
    let p11 = vec2<i32>(x1, y1);
    let p21 = vec2<i32>(x2, y1);
    let p02 = vec2<i32>(x0, y2);
    let p12 = vec2<i32>(x1, y2);
    let p22 = vec2<i32>(x2, y2);

    if !cam_reprojects {
        let m00 = tile_mdepth[r0];
        let m10 = tile_mdepth[r0 + 1u];
        let m20 = tile_mdepth[r0 + 2u];
        let m01 = tile_mdepth[r1];
        let m11 = tile_mdepth[r1 + 1u];
        let m21 = tile_mdepth[r1 + 2u];
        let m02 = tile_mdepth[r2];
        let m12 = tile_mdepth[r2 + 1u];
        let m22 = tile_mdepth[r2 + 2u];
        let min_top = min(m00, min(m10, m20));
        let min_mid = min(m01, min(m11, m21));
        let min_bot = min(m02, min(m12, m22));
        if min(min_top, min(min_mid, min_bot)) >= 1.0 {
            return vec2<f32>(0.0);
        }
        var closest_depth = load_depth(p11);
        var closest_px = p11;
        var closest_md = m11;
        check_stamped_depth(p00, m00, &closest_depth, &closest_px, &closest_md);
        check_stamped_depth(p10, m10, &closest_depth, &closest_px, &closest_md);
        check_stamped_depth(p20, m20, &closest_depth, &closest_px, &closest_md);
        check_stamped_depth(p01, m01, &closest_depth, &closest_px, &closest_md);
        check_stamped_depth(p21, m21, &closest_depth, &closest_px, &closest_md);
        check_stamped_depth(p02, m02, &closest_depth, &closest_px, &closest_md);
        check_stamped_depth(p12, m12, &closest_depth, &closest_px, &closest_md);
        check_stamped_depth(p22, m22, &closest_depth, &closest_px, &closest_md);
        if closest_md < 1.0
            && abs(closest_md - closest_depth) <= 0.02 * max(1.0 - closest_depth, 1e-4) + 1e-6
        {
            return textureLoad(velocity_tex, closest_px, 0).xy;
        }
        return vec2<f32>(0.0);
    }

    var closest_depth = tile_depth[r0];
    var closest_px = p00;
    var closest_slot = r0;
    check_tile_depth(r0 + 1u, p10, &closest_depth, &closest_px, &closest_slot);
    check_tile_depth(r0 + 2u, p20, &closest_depth, &closest_px, &closest_slot);
    check_tile_depth(r1,      p01, &closest_depth, &closest_px, &closest_slot);
    check_tile_depth(r1 + 1u, p11, &closest_depth, &closest_px, &closest_slot);
    check_tile_depth(r1 + 2u, p21, &closest_depth, &closest_px, &closest_slot);
    check_tile_depth(r2,      p02, &closest_depth, &closest_px, &closest_slot);
    check_tile_depth(r2 + 1u, p12, &closest_depth, &closest_px, &closest_slot);
    check_tile_depth(r2 + 2u, p22, &closest_depth, &closest_px, &closest_slot);

    let closest_uv = (vec2<f32>(closest_px) + vec2<f32>(0.5)) * u.viewport.zw;
    let ndc = vec2<f32>(closest_uv.x * 2.0 - 1.0, 1.0 - closest_uv.y * 2.0);
    let h = u.reproject * vec4<f32>(ndc, closest_depth, 1.0);
    let history_ndc = h.xy / max(h.w, 1e-6);
    let history_closest = vec2<f32>(history_ndc.x * 0.5 + 0.5, 0.5 - history_ndc.y * 0.5);
    var motion = select(vec2<f32>(4.0), closest_uv - history_closest, h.w > 1e-6);
    if has_stamped {
        let stamped_depth = tile_mdepth[closest_slot];
        if stamped_depth < 1.0
            && abs(stamped_depth - closest_depth) <= 0.02 * max(1.0 - closest_depth, 1e-4) + 1e-6
        {
            motion = textureLoad(velocity_tex, closest_px, 0).xy;
        }
    }
    return motion;
}

fn accum_tile_tap(
    slot: u32,
    m1: ptr<function, vec3<f32>>,
    m2: ptr<function, vec3<f32>>,
    lo: ptr<function, vec3<f32>>,
    hi: ptr<function, vec3<f32>>,
    alpha_lo: ptr<function, f32>,
    alpha_hi: ptr<function, f32>,
) {
    let y = tile_ycocg[slot];
    let a = tile_rgba[slot].a;
    *m1 = *m1 + y;
    *m2 = *m2 + y * y;
    *lo = min(*lo, y);
    *hi = max(*hi, y);
    *alpha_lo = min(*alpha_lo, a);
    *alpha_hi = max(*alpha_hi, a);
}

@compute @workgroup_size(16, 16, 1)
fn cs_taa(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(local_invocation_index) lidx: u32,
    @builtin(workgroup_id) wgid: vec3<u32>,
) {
    let dims = max(vec2<i32>(u.viewport.xy), vec2<i32>(1));
    if u.params.w > 0.5 {
        let px = vec2<i32>(gid.xy);
        if px.x < dims.x && px.y < dims.y {
            let c = textureLoad(color_tex, px, 0);
            textureStore(out_tex, px, vec4<f32>(max(c.rgb, vec3<f32>(0.0)), c.a));
        }
        return;
    }

    let max_px = dims - vec2<i32>(1);
    let tile_origin = vec2<i32>(wgid.xy) * 16 - vec2<i32>(1, 1);
    let cam_reprojects = u.flags.w > 0.5;
    let has_stamped = u.params.z > 0.5;

    fill_taa_tile_slot(lidx, tile_origin, max_px, cam_reprojects, has_stamped);
    let idx2 = lidx + 256u;
    if idx2 < 324u {
        fill_taa_tile_slot(idx2, tile_origin, max_px, cam_reprojects, has_stamped);
    }
    workgroupBarrier();

    let px = vec2<i32>(gid.xy);
    if px.x >= dims.x || px.y >= dims.y {
        return;
    }

    let r0 = lid.y * 18u + lid.x;
    let r1 = r0 + 18u;
    let r2 = r0 + 36u;
    let center_slot = r1 + 1u;
    let current = tile_rgba[center_slot];

    let x0 = max(px.x - 1, 0);
    let x1 = px.x;
    let x2 = min(px.x + 1, max_px.x);
    let y0 = max(px.y - 1, 0);
    let y1 = px.y;
    let y2 = min(px.y + 1, max_px.y);

    let motion = resolve_motion_tiled(r0, r1, r2, x0, x1, x2, y0, y1, y2, cam_reprojects, has_stamped);
    let uv = (vec2<f32>(px) + vec2<f32>(0.5)) * u.viewport.zw;
    let history_uv = uv - motion;
    if any(history_uv < vec2<f32>(0.0)) || any(history_uv > vec2<f32>(1.0)) {
        textureStore(out_tex, px, current);
        return;
    }

    let motion_px = length(motion * u.viewport.xy);
    var weight = max(u.params.x, u.params.y * clamp(motion_px, 0.0, 1.0));
    if u.flags.x > 0.5 {
        weight = max(weight, textureLoad(reactive_tex, px, 0).r);
        if u.flags.y > 0.5 {
            weight = max(weight, textureLoad(reactive_prev_tex, px, 0).r);
        }
    }
    if weight >= 1.0 {
        textureStore(out_tex, px, current);
        return;
    }

    let cur_rgb = current.rgb;
    let cur_y = tile_ycocg[center_slot];
    var m1 = cur_y;
    var m2 = cur_y * cur_y;
    var lo = cur_y;
    var hi = cur_y;
    var alpha_lo = current.a;
    var alpha_hi = current.a;
    accum_tile_tap(r0,      &m1, &m2, &lo, &hi, &alpha_lo, &alpha_hi);
    accum_tile_tap(r0 + 1u, &m1, &m2, &lo, &hi, &alpha_lo, &alpha_hi);
    accum_tile_tap(r0 + 2u, &m1, &m2, &lo, &hi, &alpha_lo, &alpha_hi);
    accum_tile_tap(r1,      &m1, &m2, &lo, &hi, &alpha_lo, &alpha_hi);
    accum_tile_tap(r1 + 2u, &m1, &m2, &lo, &hi, &alpha_lo, &alpha_hi);
    accum_tile_tap(r2,      &m1, &m2, &lo, &hi, &alpha_lo, &alpha_hi);
    accum_tile_tap(r2 + 1u, &m1, &m2, &lo, &hi, &alpha_lo, &alpha_hi);
    accum_tile_tap(r2 + 2u, &m1, &m2, &lo, &hi, &alpha_lo, &alpha_hi);

    let history = sample_history(px, history_uv, u.viewport, motion, false);

    let mean = m1 * (1.0 / 9.0);
    let sigma = sqrt(max(m2 * (1.0 / 9.0) - mean * mean, vec3<f32>(0.0)));
    let bounded = u.clip.y > 0.5;
    let ext = u.clip.x * sigma;
    let box_lo = select(mean - ext, max(mean - ext, lo), bounded);
    let box_hi = select(mean + ext, min(mean + ext, hi), bounded);
    let clipped = clip_to_box(box_lo, box_hi, rgb_to_ycocg(history.rgb));
    let history_rgb = max(ycocg_to_rgb(clipped), vec3<f32>(0.0));
    let history_alpha = clamp(history.a, alpha_lo, alpha_hi);

    let firefly = u.clip.z;
    let w_cur = weight / (1.0 + firefly * max(cur_y.x - 1.0, 0.0));
    let w_hist = (1.0 - weight) / (1.0 + firefly * max(clipped.x - 1.0, 0.0));
    let rgb = (cur_rgb * w_cur + history_rgb * w_hist) / max(w_cur + w_hist, 1e-6);
    textureStore(out_tex, px, vec4<f32>(rgb, mix(history_alpha, current.a, weight)));
}
"#;

/// Temporal upscaling `f32` compute resolve (`@workgroup_size(16, 16, 1)` over `u.output.xy`,
/// dynamic-extent `<= 20×20` shared input tile = `16,000` B workgroup storage, `<= 16,384` B).
pub(super) const TAA_UPSCALE_COMPUTE_WGSL: &str = r#"
struct TaaUniforms {
    reproject: mat4x4<f32>,
    viewport: vec4<f32>,
    params: vec4<f32>,
    clip: vec4<f32>,
    output: vec4<f32>,
    upscale: vec4<f32>,
    flags: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: TaaUniforms;
@group(0) @binding(2) var color_tex: texture_2d<f32>;
@group(0) @binding(3) var history_tex: texture_2d<f32>;
@group(0) @binding(4) var lin_sampler: sampler;
@group(0) @binding(5) var velocity_tex: texture_2d<f32>;
@group(0) @binding(6) var motion_depth_tex: texture_depth_2d;
@group(0) @binding(8) var reactive_tex: texture_2d<f32>;
@group(0) @binding(9) var reactive_prev_tex: texture_2d<f32>;
@group(0) @binding(10) var out_tex: texture_storage_2d<rgba16float, write>;

var<workgroup> up_rgb: array<vec3<f32>, 400>;
var<workgroup> up_ycocg: array<vec3<f32>, 400>;
var<workgroup> up_depth: array<f32, 400>;
var<workgroup> up_mdepth: array<f32, 400>;

fn rgb_to_ycocg(c: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        0.25 * c.r + 0.5 * c.g + 0.25 * c.b,
        0.5 * c.r - 0.5 * c.b,
        -0.25 * c.r + 0.5 * c.g - 0.25 * c.b,
    );
}

fn ycocg_to_rgb(c: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(c.x + c.y - c.z, c.x + c.z, c.x - c.y - c.z);
}

fn catmull_rom(tex: texture_2d<f32>, uv: vec2<f32>, size: vec4<f32>) -> vec4<f32> {
    let sample_pos = uv * size.xy;
    let center = floor(sample_pos - vec2<f32>(0.5)) + vec2<f32>(0.5);
    let f = sample_pos - center;
    let w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
    let w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
    let w2 = f * (0.5 + f * (2.0 - 1.5 * f));
    let w3 = f * f * (-0.5 + 0.5 * f);
    let w12 = w1 + w2;
    let uv0 = (center - vec2<f32>(1.0)) * size.zw;
    let uv3 = (center + vec2<f32>(2.0)) * size.zw;
    let uv12 = (center + w2 / w12) * size.zw;
    var sum = textureSampleLevel(tex, lin_sampler, vec2<f32>(uv12.x, uv0.y), 0.0) * (w12.x * w0.y);
    sum += textureSampleLevel(tex, lin_sampler, vec2<f32>(uv0.x, uv12.y), 0.0) * (w0.x * w12.y);
    sum += textureSampleLevel(tex, lin_sampler, uv12, 0.0) * (w12.x * w12.y);
    sum += textureSampleLevel(tex, lin_sampler, vec2<f32>(uv3.x, uv12.y), 0.0) * (w3.x * w12.y);
    sum += textureSampleLevel(tex, lin_sampler, vec2<f32>(uv12.x, uv3.y), 0.0) * (w12.x * w3.y);
    let weight = w12.x * w0.y + w0.x * w12.y + w12.x * w12.y + w3.x * w12.y + w12.x * w3.y;
    return max(sum / max(weight, 1e-4), vec4<f32>(0.0));
}

fn sample_history(
    out_px: vec2<i32>,
    history_uv: vec2<f32>,
    out_size: vec4<f32>,
    motion: vec2<f32>,
    fresh: bool,
) -> vec4<f32> {
    if fresh {
        return vec4<f32>(0.0);
    }
    if all(abs(motion * out_size.xy) < vec2<f32>(1e-3)) {
        return max(textureLoad(history_tex, out_px, 0), vec4<f32>(0.0));
    }
    return catmull_rom(history_tex, history_uv, out_size);
}

fn clip_to_box(lo: vec3<f32>, hi: vec3<f32>, history: vec3<f32>) -> vec3<f32> {
    let center = 0.5 * (hi + lo);
    let extent = max(0.5 * (hi - lo), vec3<f32>(1e-3 + 1e-2 * max(center.x, 0.0)));
    let offset = history - center;
    let units = abs(offset / extent);
    return center + offset / max(max(units.x, max(units.y, units.z)), 1.0);
}

fn upscale_kernel_r2(r2: f32) -> f32 {
    let t = max(1.0 - r2, 0.0);
    return t * t;
}

fn fill_upscale_tile_slot(
    idx: u32,
    tile_w: u32,
    tile_min: vec2<i32>,
    in_max_px: vec2<i32>,
    cam_reprojects: bool,
    has_stamped: bool,
) {
    let ty = i32(idx / tile_w);
    let tx = i32(idx - u32(ty) * tile_w);
    let q = clamp(tile_min + vec2<i32>(tx, ty), vec2<i32>(0), in_max_px);
    let c = max(textureLoad(color_tex, q, 0).rgb, vec3<f32>(0.0));
    up_rgb[idx] = c;
    up_ycocg[idx] = rgb_to_ycocg(c);
    if has_stamped {
        up_mdepth[idx] = textureLoad(motion_depth_tex, q, 0);
    }
    if cam_reprojects {
        up_depth[idx] = load_depth(q);
    }
}

fn accum_upscale_tile_tap(
    slot: u32,
    r2: f32,
    m1: ptr<function, vec3<f32>>,
    m2: ptr<function, vec3<f32>>,
    lo: ptr<function, vec3<f32>>,
    hi: ptr<function, vec3<f32>>,
    sum: ptr<function, vec3<f32>>,
    weight_sum: ptr<function, f32>,
) {
    let c = up_rgb[slot];
    let y = up_ycocg[slot];
    *m1 = *m1 + y;
    *m2 = *m2 + y * y;
    *lo = min(*lo, y);
    *hi = max(*hi, y);
    let w = upscale_kernel_r2(r2);
    *sum = *sum + c * w;
    *weight_sum = *weight_sum + w;
}

fn check_stamped_depth(
    q: vec2<i32>,
    md: f32,
    best_d: ptr<function, f32>,
    best_px: ptr<function, vec2<i32>>,
    best_md: ptr<function, f32>,
) {
    let d = load_depth(q);
    if d < *best_d {
        *best_d = d;
        *best_px = q;
        *best_md = md;
    }
}

fn check_up_depth(
    slot: u32,
    q: vec2<i32>,
    best_d: ptr<function, f32>,
    best_px: ptr<function, vec2<i32>>,
    best_slot: ptr<function, u32>,
) {
    let d = up_depth[slot];
    if d < *best_d {
        *best_d = d;
        *best_px = q;
        *best_slot = slot;
    }
}

fn resolve_upscale_motion(
    s00: u32, s10: u32, s20: u32,
    s01: u32, s11: u32, s21: u32,
    s02: u32, s12: u32, s22: u32,
    x0: i32, x1: i32, x2: i32,
    y0: i32, y1: i32, y2: i32,
    cam_reprojects: bool,
    has_stamped: bool,
) -> vec2<f32> {
    if !cam_reprojects && !has_stamped {
        return vec2<f32>(0.0);
    }

    let p00 = vec2<i32>(x0, y0);
    let p10 = vec2<i32>(x1, y0);
    let p20 = vec2<i32>(x2, y0);
    let p01 = vec2<i32>(x0, y1);
    let p11 = vec2<i32>(x1, y1);
    let p21 = vec2<i32>(x2, y1);
    let p02 = vec2<i32>(x0, y2);
    let p12 = vec2<i32>(x1, y2);
    let p22 = vec2<i32>(x2, y2);

    if !cam_reprojects {
        let m00 = up_mdepth[s00];
        let m10 = up_mdepth[s10];
        let m20 = up_mdepth[s20];
        let m01 = up_mdepth[s01];
        let m11 = up_mdepth[s11];
        let m21 = up_mdepth[s21];
        let m02 = up_mdepth[s02];
        let m12 = up_mdepth[s12];
        let m22 = up_mdepth[s22];
        let min_top = min(m00, min(m10, m20));
        let min_mid = min(m01, min(m11, m21));
        let min_bot = min(m02, min(m12, m22));
        if min(min_top, min(min_mid, min_bot)) >= 1.0 {
            return vec2<f32>(0.0);
        }
        var closest_depth = load_depth(p11);
        var closest_px = p11;
        var closest_md = m11;
        check_stamped_depth(p00, m00, &closest_depth, &closest_px, &closest_md);
        check_stamped_depth(p10, m10, &closest_depth, &closest_px, &closest_md);
        check_stamped_depth(p20, m20, &closest_depth, &closest_px, &closest_md);
        check_stamped_depth(p01, m01, &closest_depth, &closest_px, &closest_md);
        check_stamped_depth(p21, m21, &closest_depth, &closest_px, &closest_md);
        check_stamped_depth(p02, m02, &closest_depth, &closest_px, &closest_md);
        check_stamped_depth(p12, m12, &closest_depth, &closest_px, &closest_md);
        check_stamped_depth(p22, m22, &closest_depth, &closest_px, &closest_md);
        if closest_md < 1.0
            && abs(closest_md - closest_depth) <= 0.02 * max(1.0 - closest_depth, 1e-4) + 1e-6
        {
            return textureLoad(velocity_tex, closest_px, 0).xy;
        }
        return vec2<f32>(0.0);
    }

    var closest_depth = up_depth[s00];
    var closest_px = p00;
    var closest_slot = s00;
    check_up_depth(s10, p10, &closest_depth, &closest_px, &closest_slot);
    check_up_depth(s20, p20, &closest_depth, &closest_px, &closest_slot);
    check_up_depth(s01, p01, &closest_depth, &closest_px, &closest_slot);
    check_up_depth(s11, p11, &closest_depth, &closest_px, &closest_slot);
    check_up_depth(s21, p21, &closest_depth, &closest_px, &closest_slot);
    check_up_depth(s02, p02, &closest_depth, &closest_px, &closest_slot);
    check_up_depth(s12, p12, &closest_depth, &closest_px, &closest_slot);
    check_up_depth(s22, p22, &closest_depth, &closest_px, &closest_slot);

    let closest_uv = (vec2<f32>(closest_px) + vec2<f32>(0.5)) * u.viewport.zw;
    let ndc = vec2<f32>(closest_uv.x * 2.0 - 1.0, 1.0 - closest_uv.y * 2.0);
    let h = u.reproject * vec4<f32>(ndc, closest_depth, 1.0);
    let history_ndc = h.xy / max(h.w, 1e-6);
    let history_closest = vec2<f32>(history_ndc.x * 0.5 + 0.5, 0.5 - history_ndc.y * 0.5);
    var motion = select(vec2<f32>(4.0), closest_uv - history_closest, h.w > 1e-6);
    if has_stamped {
        let stamped_depth = up_mdepth[closest_slot];
        if stamped_depth < 1.0
            && abs(stamped_depth - closest_depth) <= 0.02 * max(1.0 - closest_depth, 1e-4) + 1e-6
        {
            motion = textureLoad(velocity_tex, closest_px, 0).xy;
        }
    }
    return motion;
}

@compute @workgroup_size(16, 16, 1)
fn cs_taa_upscale(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lidx: u32,
    @builtin(workgroup_id) wgid: vec3<u32>,
) {
    let out_dims = max(vec2<i32>(u.output.xy), vec2<i32>(1));
    let out_max_px = out_dims - vec2<i32>(1);
    let in_max_px = max(vec2<i32>(u.viewport.xy) - vec2<i32>(1), vec2<i32>(0));
    let jitter = u.upscale.xy;

    let wg_out0 = min(vec2<i32>(wgid.xy) * 16, out_max_px);
    let wg_out1 = min(wg_out0 + vec2<i32>(15, 15), out_max_px);
    let c0 = ((vec2<f32>(wg_out0) + vec2<f32>(0.5)) * u.output.zw) * u.viewport.xy;
    let c1 = ((vec2<f32>(wg_out1) + vec2<f32>(0.5)) * u.output.zw) * u.viewport.xy;
    let tile_min = vec2<i32>(floor(c0 + jitter)) - vec2<i32>(1, 1);
    let tile_max = vec2<i32>(floor(c1 + jitter)) + vec2<i32>(1, 1);
    let tile_dims = clamp(tile_max - tile_min + vec2<i32>(1, 1), vec2<i32>(1, 1), vec2<i32>(20, 20));
    let tile_w = u32(tile_dims.x);
    let tile_count = tile_w * u32(tile_dims.y);

    let cam_reprojects = u.flags.w > 0.5;
    let has_stamped = u.params.z > 0.5;

    if lidx < tile_count {
        fill_upscale_tile_slot(lidx, tile_w, tile_min, in_max_px, cam_reprojects, has_stamped);
    }
    let idx2 = lidx + 256u;
    if idx2 < tile_count {
        fill_upscale_tile_slot(idx2, tile_w, tile_min, in_max_px, cam_reprojects, has_stamped);
    }
    workgroupBarrier();

    let out_px = vec2<i32>(gid.xy);
    if out_px.x >= out_dims.x || out_px.y >= out_dims.y {
        return;
    }

    let pos = vec2<f32>(out_px) + vec2<f32>(0.5);
    let uv = pos * u.output.zw;
    let centre = uv * u.viewport.xy;
    let base = vec2<i32>(floor(centre + jitter));
    let x0 = clamp(base.x - 1, 0, in_max_px.x);
    let x1 = clamp(base.x,     0, in_max_px.x);
    let x2 = clamp(base.x + 1, 0, in_max_px.x);
    let y0 = clamp(base.y - 1, 0, in_max_px.y);
    let y1 = clamp(base.y,     0, in_max_px.y);
    let y2 = clamp(base.y + 1, 0, in_max_px.y);
    let base_px = vec2<i32>(x1, y1);

    let max_tile = tile_dims - vec2<i32>(1, 1);
    let tx0 = u32(clamp(base.x - 1 - tile_min.x, 0, max_tile.x));
    let tx1 = u32(clamp(base.x     - tile_min.x, 0, max_tile.x));
    let tx2 = u32(clamp(base.x + 1 - tile_min.x, 0, max_tile.x));
    let ry0 = u32(clamp(base.y - 1 - tile_min.y, 0, max_tile.y)) * tile_w;
    let ry1 = u32(clamp(base.y     - tile_min.y, 0, max_tile.y)) * tile_w;
    let ry2 = u32(clamp(base.y + 1 - tile_min.y, 0, max_tile.y)) * tile_w;

    let output_per_input = u.output.xy * u.viewport.zw;
    let sample_origin = vec2<f32>(0.5) - jitter - centre;
    let ox0 = (f32(x0) + sample_origin.x) * output_per_input.x;
    let ox1 = (f32(x1) + sample_origin.x) * output_per_input.x;
    let ox2 = (f32(x2) + sample_origin.x) * output_per_input.x;
    let oy0 = (f32(y0) + sample_origin.y) * output_per_input.y;
    let oy1 = (f32(y1) + sample_origin.y) * output_per_input.y;
    let oy2 = (f32(y2) + sample_origin.y) * output_per_input.y;
    let dx0 = ox0 * ox0;
    let dx1 = ox1 * ox1;
    let dx2 = ox2 * ox2;
    let dy0 = oy0 * oy0;
    let dy1 = oy1 * oy1;
    let dy2 = oy2 * oy2;

    var m1 = vec3<f32>(0.0);
    var m2 = vec3<f32>(0.0);
    var lo = vec3<f32>(1e20);
    var hi = vec3<f32>(-1e20);
    var sum = vec3<f32>(0.0);
    var weight_sum = 0.0;
    accum_upscale_tile_tap(ry0 + tx0, dx0 + dy0, &m1, &m2, &lo, &hi, &sum, &weight_sum);
    accum_upscale_tile_tap(ry0 + tx1, dx1 + dy0, &m1, &m2, &lo, &hi, &sum, &weight_sum);
    accum_upscale_tile_tap(ry0 + tx2, dx2 + dy0, &m1, &m2, &lo, &hi, &sum, &weight_sum);
    accum_upscale_tile_tap(ry1 + tx0, dx0 + dy1, &m1, &m2, &lo, &hi, &sum, &weight_sum);
    accum_upscale_tile_tap(ry1 + tx1, dx1 + dy1, &m1, &m2, &lo, &hi, &sum, &weight_sum);
    accum_upscale_tile_tap(ry1 + tx2, dx2 + dy1, &m1, &m2, &lo, &hi, &sum, &weight_sum);
    accum_upscale_tile_tap(ry2 + tx0, dx0 + dy2, &m1, &m2, &lo, &hi, &sum, &weight_sum);
    accum_upscale_tile_tap(ry2 + tx1, dx1 + dy2, &m1, &m2, &lo, &hi, &sum, &weight_sum);
    accum_upscale_tile_tap(ry2 + tx2, dx2 + dy2, &m1, &m2, &lo, &hi, &sum, &weight_sum);

    let motion = resolve_upscale_motion(
        ry0 + tx0, ry0 + tx1, ry0 + tx2,
        ry1 + tx0, ry1 + tx1, ry1 + tx2,
        ry2 + tx0, ry2 + tx1, ry2 + tx2,
        x0, x1, x2, y0, y1, y2,
        cam_reprojects, has_stamped,
    );
    let history_uv = uv - motion;
    let off_screen = any(history_uv < vec2<f32>(0.0)) || any(history_uv > vec2<f32>(1.0));
    let fresh = off_screen || u.params.w > 0.5;
    let history = sample_history(out_px, history_uv, u.output, motion, fresh);

    let mean = m1 * (1.0 / 9.0);
    let sigma = sqrt(max(m2 * (1.0 / 9.0) - mean * mean, vec3<f32>(0.0)));
    let bounded = u.clip.y > 0.5;
    let ext = u.clip.x * sigma;
    let box_lo = max(mean - ext, lo);
    let box_hi = min(mean + ext, hi);
    let history_ycocg = rgb_to_ycocg(history.rgb);
    let clipped = select(history_ycocg, clip_to_box(box_lo, box_hi, history_ycocg), bounded);

    let per_frame = u.upscale.z;
    let motion_cap = per_frame * (1.0 / max(u.params.y, 1e-3) - 1.0);
    let motion_px = length(motion * u.output.xy);
    let cap = mix(u.upscale.w, min(motion_cap, u.upscale.w), clamp(motion_px, 0.0, 1.0));
    var prior = select(min(history.a, cap), 0.1 * per_frame, fresh);
    var marked = 0.0;
    if u.flags.x > 0.5 {
        marked = textureLoad(reactive_tex, base_px, 0).r;
        if u.flags.y > 0.5 {
            marked = max(marked, textureLoad(reactive_prev_tex, base_px, 0).r);
        }
        marked = clamp(marked, 0.0, 1.0);
        prior *= 1.0 - marked;
    }

    let clip_shift = abs(clipped.x - history_ycocg.x) / max(box_hi.x - box_lo.x, 1e-4);
    let rejected = select(max(clamp(2.0 * clip_shift, 0.0, 1.0), marked), 1.0, fresh);
    let unsettled = select(0.0, max(clamp(motion_px, 0.0, 1.0), rejected), u.flags.z > 0.5);
    let fill = unsettled * max(per_frame - weight_sum, 0.0);
    let weight_in = weight_sum + fill;

    let clipped_rgb = max(ycocg_to_rgb(clipped), vec3<f32>(0.0));
    var prior_rgb = clipped_rgb;
    var current: vec3<f32>;
    if fresh || fill > 1e-6 || weight_in <= 1e-6 {
        let spatial = catmull_rom(color_tex, (centre + jitter) * u.viewport.zw, u.viewport).rgb;
        prior_rgb = select(clipped_rgb, spatial, fresh);
        current = select(spatial, (sum + spatial * fill) / max(weight_in, 1e-6), weight_in > 1e-6);
    } else {
        current = sum / weight_in;
    }

    let total = prior + weight_in;
    let share = select(1.0, weight_in / total, total > 1e-6);
    let firefly = u.clip.z;
    let w_cur = share / (1.0 + firefly * max(rgb_to_ycocg(current).x - 1.0, 0.0));
    let w_prior = (1.0 - share) / (1.0 + firefly * max(rgb_to_ycocg(prior_rgb).x - 1.0, 0.0));
    let rgb = (current * w_cur + prior_rgb * w_prior) / max(w_cur + w_prior, 1e-6);
    textureStore(out_tex, out_px, vec4<f32>(rgb, prior + weight_in));
}
"#;

#[cfg(test)]
mod tests {
    use wgpu::naga::front::wgsl;
    use wgpu::naga::valid::{Capabilities, ValidationFlags, Validator};

    use super::*;
    use crate::post::shaders::{SSAO_DEPTH_1X_DECL, SSAO_DEPTH_MSAA_DECL};
    use crate::post::taa_compute_wgsl_f16::{
        TAA_RESOLVE_COMPUTE_F16_WGSL, TAA_UPSCALE_COMPUTE_F16_WGSL,
    };

    #[test]
    fn all_taa_compute_wgsl_variants_validate_and_fit_webgpu_workgroup_memory() {
        for msaa in [false, true] {
            let depth_decl = if msaa {
                SSAO_DEPTH_MSAA_DECL
            } else {
                SSAO_DEPTH_1X_DECL
            };
            for (label, use_f16, body) in [
                ("cs_taa_f32", false, TAA_RESOLVE_COMPUTE_WGSL),
                ("cs_taa_f16", true, TAA_RESOLVE_COMPUTE_F16_WGSL),
                ("cs_taa_upscale_f32", false, TAA_UPSCALE_COMPUTE_WGSL),
                ("cs_taa_upscale_f16", true, TAA_UPSCALE_COMPUTE_F16_WGSL),
            ] {
                let prefix = if use_f16 { "enable f16;\n" } else { "" };
                let src = format!("{prefix}{depth_decl}\n{body}");
                let module = wgsl::parse_str(&src)
                    .unwrap_or_else(|e| panic!("{label} (msaa={msaa}) parse error: {e}"));
                let caps = if use_f16 {
                    Capabilities::SHADER_FLOAT16
                } else {
                    Capabilities::empty()
                };
                Validator::new(ValidationFlags::all(), caps)
                    .validate(&module)
                    .unwrap_or_else(|e| panic!("{label} (msaa={msaa}) validation error: {e:?}"));
            }
        }
    }
}
