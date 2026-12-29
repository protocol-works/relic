//! Half-precision (`enable f16;`) WGSL variants for [`super::taa`]: history resolve, fading
//! restart present, and temporal upscaling (`wgpu::Features::SHADER_F16`).
//!
//! Keeps all depth comparisons, reprojection matrices, motion vectors, texture UVs, and second-moment
//! variance accumulators (`m1`, `m2` where `y * y` can exceed `65504`) in `f32`, while executing
//! YCoCg conversions, neighborhood min/max bounds, Catmull-Rom polynomial weights & 5-tap color
//! accumulation, box clipping, and firefly-weighted HDR blending in `f16`.

pub(super) const TAA_RESOLVE_F16_WGSL: &str = r#"
struct TaaUniforms {
    reproject: mat4x4<f32>,
    viewport: vec4<f32>,
    params: vec4<f32>,
    clip: vec4<f32>,
    output: vec4<f32>,
    upscale: vec4<f32>,
    flags: vec4<f32>,
    motion_rect: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: TaaUniforms;
@group(0) @binding(2) var color_tex: texture_2d<f32>;
@group(0) @binding(3) var history_tex: texture_2d<f32>;
@group(0) @binding(4) var lin_sampler: sampler;
@group(0) @binding(5) var velocity_tex: texture_2d<f32>;
@group(0) @binding(6) var motion_depth_tex: texture_depth_2d;
@group(0) @binding(7) var backdrop_tex: texture_2d<f32>;
@group(0) @binding(8) var reactive_tex: texture_2d<f32>;
@group(0) @binding(9) var reactive_prev_tex: texture_2d<f32>;
// Depth may not be read through a filtering sampler: browsers refuse the pipeline.
@group(0) @binding(10) var depth_sampler: sampler;
@group(0) @binding(11) var prev_motion_depth_tex: texture_depth_2d;

fn read_color_h(q: vec2<i32>) -> vec4<f16> {
    let raw = vec4<f16>(textureLoad(color_tex, q, 0));
    return vec4<f16>(max(raw.rgb, vec3<f16>(0.0h)), raw.a);
}

fn read_color_rgb_h(q: vec2<i32>) -> vec3<f16> {
    return max(vec3<f16>(textureLoad(color_tex, q, 0).rgb), vec3<f16>(0.0h));
}

fn ycocg_luma_h(c: vec3<f16>) -> f16 {
    return 0.25h * c.r + 0.5h * c.g + 0.25h * c.b;
}

fn rgb_to_ycocg_h(c: vec3<f16>) -> vec3<f16> {
    let co = 0.5h * (c.r - c.b);
    let tmp = c.b + co;
    let cg = 0.5h * (c.g - tmp);
    return vec3<f16>(tmp + cg, co, cg);
}

fn ycocg_to_rgb_h(c: vec3<f16>) -> vec3<f16> {
    let tmp = c.x - c.z;
    return vec3<f16>(tmp + c.y, c.x + c.z, tmp - c.y);
}

fn catmull_rom_h(tex: texture_2d<f32>, uv: vec2<f32>, size: vec4<f32>) -> vec4<f16> {
    let sample_pos = uv * size.xy;
    let center = floor(sample_pos - vec2<f32>(0.5)) + vec2<f32>(0.5);
    let f = vec2<f16>(sample_pos - center);
    let w0 = f * (-0.5h + f * (1.0h - 0.5h * f));
    let w1 = vec2<f16>(1.0h) + f * f * (-2.5h + 1.5h * f);
    let w2 = f * (0.5h + f * (2.0h - 1.5h * f));
    let w3 = f * f * (-0.5h + 0.5h * f);
    let w12 = w1 + w2;
    let uv0 = (center - vec2<f32>(1.0)) * size.zw;
    let uv3 = (center + vec2<f32>(2.0)) * size.zw;
    let uv12 = (center + vec2<f32>(w2 / max(w12, vec2<f16>(1e-4h)))) * size.zw;

    let t0 = vec4<f16>(textureSampleLevel(tex, lin_sampler, vec2<f32>(uv12.x, uv0.y), 0.0));
    let t1 = vec4<f16>(textureSampleLevel(tex, lin_sampler, vec2<f32>(uv0.x, uv12.y), 0.0));
    let t2 = vec4<f16>(textureSampleLevel(tex, lin_sampler, uv12, 0.0));
    let t3 = vec4<f16>(textureSampleLevel(tex, lin_sampler, vec2<f32>(uv3.x, uv12.y), 0.0));
    let t4 = vec4<f16>(textureSampleLevel(tex, lin_sampler, vec2<f32>(uv12.x, uv3.y), 0.0));

    let k0 = w12.x * w0.y;
    let k1 = w0.x * w12.y;
    let k2 = w12.x * w12.y;
    let k3 = w3.x * w12.y;
    let k4 = w12.x * w3.y;
    let sum = t0 * k0 + t1 * k1 + t2 * k2 + t3 * k3 + t4 * k4;
    let weight = max(k0 + k1 + k2 + k3 + k4, 1e-4h);
    return max(sum / weight, vec4<f16>(0.0h));
}

fn catmull_rom_rgb_h(tex: texture_2d<f32>, uv: vec2<f32>, size: vec4<f32>) -> vec3<f16> {
    let sample_pos = uv * size.xy;
    let center = floor(sample_pos - vec2<f32>(0.5)) + vec2<f32>(0.5);
    let f = vec2<f16>(sample_pos - center);
    let w0 = f * (-0.5h + f * (1.0h - 0.5h * f));
    let w1 = vec2<f16>(1.0h) + f * f * (-2.5h + 1.5h * f);
    let w2 = f * (0.5h + f * (2.0h - 1.5h * f));
    let w3 = f * f * (-0.5h + 0.5h * f);
    let w12 = w1 + w2;
    let uv0 = (center - vec2<f32>(1.0)) * size.zw;
    let uv3 = (center + vec2<f32>(2.0)) * size.zw;
    let uv12 = (center + vec2<f32>(w2 / max(w12, vec2<f16>(1e-4h)))) * size.zw;

    let t0 = vec3<f16>(textureSampleLevel(tex, lin_sampler, vec2<f32>(uv12.x, uv0.y), 0.0).rgb);
    let t1 = vec3<f16>(textureSampleLevel(tex, lin_sampler, vec2<f32>(uv0.x, uv12.y), 0.0).rgb);
    let t2 = vec3<f16>(textureSampleLevel(tex, lin_sampler, uv12, 0.0).rgb);
    let t3 = vec3<f16>(textureSampleLevel(tex, lin_sampler, vec2<f32>(uv3.x, uv12.y), 0.0).rgb);
    let t4 = vec3<f16>(textureSampleLevel(tex, lin_sampler, vec2<f32>(uv12.x, uv3.y), 0.0).rgb);

    let k0 = w12.x * w0.y;
    let k1 = w0.x * w12.y;
    let k2 = w12.x * w12.y;
    let k3 = w3.x * w12.y;
    let k4 = w12.x * w3.y;
    let sum = t0 * k0 + t1 * k1 + t2 * k2 + t3 * k3 + t4 * k4;
    let weight = max(k0 + k1 + k2 + k3 + k4, 1e-4h);
    return max(sum / weight, vec3<f16>(0.0h));
}

fn sample_history_len2_h(
    out_px: vec2<i32>,
    history_uv: vec2<f32>,
    out_size: vec4<f32>,
    motion_len2: f32,
    fresh: bool,
) -> vec4<f16> {
    if fresh {
        return vec4<f16>(0.0h);
    }
    if motion_len2 < 1e-6 {
        return max(vec4<f16>(textureLoad(history_tex, out_px, 0)), vec4<f16>(0.0h));
    }
    return catmull_rom_h(history_tex, history_uv, out_size);
}

struct ResolvedMotion {
    motion: vec2<f32>,
    closest_depth: f32,
    is_dynamic: bool,
};

fn motion_depth_tol(d: f32) -> f32 {
    return 0.02 * max(1.0 - d, 1e-4) + 1e-5;
}

fn check_closest_depth_val(
    q: vec2<i32>,
    d: f32,
    best_d: ptr<function, f32>,
    best_px: ptr<function, vec2<i32>>,
) {
    if d < *best_d {
        *best_d = d;
        *best_px = q;
    }
}

fn check_unoccluded_motion(
    q: vec2<i32>,
    md: f32,
    best_md: ptr<function, f32>,
    best_mpx: ptr<function, vec2<i32>>,
) {
    if md < *best_md {
        let d = load_depth(q);
        if md <= d + motion_depth_tol(d) {
            *best_md = md;
            *best_mpx = q;
        }
    }
}

fn check_unoccluded_motion_known_d(
    q: vec2<i32>,
    d: f32,
    md: f32,
    best_md: ptr<function, f32>,
    best_mpx: ptr<function, vec2<i32>>,
) {
    if md < *best_md && md <= d + motion_depth_tol(d) {
        *best_md = md;
        *best_mpx = q;
    }
}

fn resolve_motion(
    x0: i32,
    x1: i32,
    x2: i32,
    y0: i32,
    y1: i32,
    y2: i32,
) -> ResolvedMotion {
    let cam_reprojects = u.flags.w > 0.5;
    let has_stamped = (u32(u.params.z + 0.5) & 1u) != 0u;
    let px_f = vec2<f32>(f32(x1), f32(y1));
    let in_motion_rect = has_stamped
        && px_f.x >= u.motion_rect.x
        && px_f.x <= u.motion_rect.z
        && px_f.y >= u.motion_rect.y
        && px_f.y <= u.motion_rect.w;
    if !cam_reprojects && !in_motion_rect {
        return ResolvedMotion(vec2<f32>(0.0), -1.0, false);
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
        let uv_tl = vec2<f32>(f32(x1), f32(y1)) * u.viewport.zw;
        let uv_br = vec2<f32>(f32(x1 + 1), f32(y1 + 1)) * u.viewport.zw;
        let g_tl = textureGather(motion_depth_tex, depth_sampler, uv_tl);
        let g_tr = textureGather(motion_depth_tex, depth_sampler, vec2<f32>(uv_br.x, uv_tl.y));
        let g_bl = textureGather(motion_depth_tex, depth_sampler, vec2<f32>(uv_tl.x, uv_br.y));
        let g_br = textureGather(motion_depth_tex, depth_sampler, uv_br);
        let min4 = min(min(g_tl, g_tr), min(g_bl, g_br));
        if min(min(min4.x, min4.y), min(min4.z, min4.w)) >= 1.0 {
            return ResolvedMotion(vec2<f32>(0.0), -1.0, false);
        }
        let d11 = load_depth(p11);
        var best_md = 1.0;
        var best_mpx = p11;
        check_unoccluded_motion_known_d(p11, d11, g_tl.y, &best_md, &best_mpx);
        check_unoccluded_motion(p00, g_tl.w, &best_md, &best_mpx);
        check_unoccluded_motion(p10, g_tl.z, &best_md, &best_mpx);
        check_unoccluded_motion(p20, g_tr.z, &best_md, &best_mpx);
        check_unoccluded_motion(p01, g_tl.x, &best_md, &best_mpx);
        check_unoccluded_motion(p21, g_tr.y, &best_md, &best_mpx);
        check_unoccluded_motion(p02, g_bl.x, &best_md, &best_mpx);
        check_unoccluded_motion(p12, g_bl.y, &best_md, &best_mpx);
        check_unoccluded_motion(p22, g_br.y, &best_md, &best_mpx);
        if best_md < 1.0 && best_md <= d11 + motion_depth_tol(d11) {
            return ResolvedMotion(textureLoad(velocity_tex, best_mpx, 0).xy, -1.0, true);
        }
        return ResolvedMotion(vec2<f32>(0.0), -1.0, false);
    }

    let d00 = load_depth(p00);
    let d10 = load_depth(p10);
    let d20 = load_depth(p20);
    let d01 = load_depth(p01);
    let d11 = load_depth(p11);
    let d21 = load_depth(p21);
    let d02 = load_depth(p02);
    let d12 = load_depth(p12);
    let d22 = load_depth(p22);

    if in_motion_rect {
        let uv_tl = vec2<f32>(f32(x1), f32(y1)) * u.viewport.zw;
        let uv_br = vec2<f32>(f32(x1 + 1), f32(y1 + 1)) * u.viewport.zw;
        let g_tl = textureGather(motion_depth_tex, depth_sampler, uv_tl);
        let g_tr = textureGather(motion_depth_tex, depth_sampler, vec2<f32>(uv_br.x, uv_tl.y));
        let g_bl = textureGather(motion_depth_tex, depth_sampler, vec2<f32>(uv_tl.x, uv_br.y));
        let g_br = textureGather(motion_depth_tex, depth_sampler, uv_br);
        let min4 = min(min(g_tl, g_tr), min(g_bl, g_br));
        if min(min(min4.x, min4.y), min(min4.z, min4.w)) < 1.0 {
            var best_md = 1.0;
            var best_mpx = p11;
            check_unoccluded_motion_known_d(p11, d11, g_tl.y, &best_md, &best_mpx);
            check_unoccluded_motion_known_d(p00, d00, g_tl.w, &best_md, &best_mpx);
            check_unoccluded_motion_known_d(p10, d10, g_tl.z, &best_md, &best_mpx);
            check_unoccluded_motion_known_d(p20, d20, g_tr.z, &best_md, &best_mpx);
            check_unoccluded_motion_known_d(p01, d01, g_tl.x, &best_md, &best_mpx);
            check_unoccluded_motion_known_d(p21, d21, g_tr.y, &best_md, &best_mpx);
            check_unoccluded_motion_known_d(p02, d02, g_bl.x, &best_md, &best_mpx);
            check_unoccluded_motion_known_d(p12, d12, g_bl.y, &best_md, &best_mpx);
            check_unoccluded_motion_known_d(p22, d22, g_br.y, &best_md, &best_mpx);
            if best_md < 1.0 && best_md <= d11 + motion_depth_tol(d11) {
                return ResolvedMotion(textureLoad(velocity_tex, best_mpx, 0).xy, d11, true);
            }
        }
    }

    var closest_depth = d00;
    var closest_px = p00;
    check_closest_depth_val(p10, d10, &closest_depth, &closest_px);
    check_closest_depth_val(p20, d20, &closest_depth, &closest_px);
    check_closest_depth_val(p01, d01, &closest_depth, &closest_px);
    check_closest_depth_val(p11, d11, &closest_depth, &closest_px);
    check_closest_depth_val(p21, d21, &closest_depth, &closest_px);
    check_closest_depth_val(p02, d02, &closest_depth, &closest_px);
    check_closest_depth_val(p12, d12, &closest_depth, &closest_px);
    check_closest_depth_val(p22, d22, &closest_depth, &closest_px);

    let closest_uv = (vec2<f32>(closest_px) + vec2<f32>(0.5)) * u.viewport.zw;
    let ndc = vec2<f32>(closest_uv.x * 2.0 - 1.0, 1.0 - closest_uv.y * 2.0);
    let h = u.reproject * vec4<f32>(ndc, closest_depth, 1.0);
    let history_ndc = h.xy / max(h.w, 1e-6);
    let history_closest = vec2<f32>(history_ndc.x * 0.5 + 0.5, 0.5 - history_ndc.y * 0.5);
    let cam_motion = select(vec2<f32>(4.0), closest_uv - history_closest, h.w > 1e-6);
    return ResolvedMotion(cam_motion, closest_depth, false);
}

fn is_disoccluded_by_prev_object(
    x0: i32,
    x1: i32,
    x2: i32,
    y0: i32,
    y1: i32,
    y2: i32,
    history_uv: vec2<f32>,
    known_closest_d: f32,
    is_dynamic: bool,
) -> bool {
    if is_dynamic || (u32(u.params.z + 0.5) & 3u) != 3u {
        return false;
    }
    let hist_px = history_uv * u.viewport.xy;
    if hist_px.x < u.motion_rect.x
        || hist_px.x > u.motion_rect.z
        || hist_px.y < u.motion_rect.y
        || hist_px.y > u.motion_rect.w
    {
        return false;
    }
    let half_texel = 0.5 * u.viewport.zw;
    let gather_uv = clamp(history_uv, half_texel, vec2<f32>(1.0) - half_texel);
    var prev_md: f32;
    if u.upscale.z > 0.0 {
        let uv_tl = clamp(history_uv - half_texel, half_texel, vec2<f32>(1.0) - half_texel);
        let uv_br = clamp(history_uv + half_texel, half_texel, vec2<f32>(1.0) - half_texel);
        let g0 = textureGather(prev_motion_depth_tex, depth_sampler, uv_tl);
        let g1 = textureGather(prev_motion_depth_tex, depth_sampler, vec2<f32>(uv_br.x, uv_tl.y));
        let g2 = textureGather(prev_motion_depth_tex, depth_sampler, vec2<f32>(uv_tl.x, uv_br.y));
        let g3 = textureGather(prev_motion_depth_tex, depth_sampler, uv_br);
        let m4 = min(min(g0, g1), min(g2, g3));
        prev_md = min(min(m4.x, m4.y), min(m4.z, m4.w));
    } else {
        let g_prev = textureGather(prev_motion_depth_tex, depth_sampler, gather_uv);
        prev_md = min(min(g_prev.x, g_prev.y), min(g_prev.z, g_prev.w));
    }
    if prev_md >= 1.0 {
        return false;
    }
    var d_curr = known_closest_d;
    if d_curr < 0.0 {
        let d_row0 = min(min(load_depth(vec2<i32>(x0, y0)), load_depth(vec2<i32>(x1, y0))), load_depth(vec2<i32>(x2, y0)));
        let d_row1 = min(min(load_depth(vec2<i32>(x0, y1)), load_depth(vec2<i32>(x1, y1))), load_depth(vec2<i32>(x2, y1)));
        let d_row2 = min(min(load_depth(vec2<i32>(x0, y2)), load_depth(vec2<i32>(x1, y2))), load_depth(vec2<i32>(x2, y2)));
        d_curr = min(min(d_row0, d_row1), d_row2);
    }
    var ref_d = d_curr;
    if u.flags.w > 0.5 {
        let c_uv = (vec2<f32>(f32(x1), f32(y1)) + vec2<f32>(0.5)) * u.viewport.zw;
        let c_ndc = vec2<f32>(c_uv.x * 2.0 - 1.0, 1.0 - c_uv.y * 2.0);
        let hc = u.reproject * vec4<f32>(c_ndc, d_curr, 1.0);
        if hc.w <= 1e-6 {
            return true;
        }
        ref_d = hc.z / hc.w;
    }
    let tol = 0.02 * max(1.0 - ref_d, 1e-4) + 2e-3;
    return prev_md + tol < ref_d;
}

fn read_reactive_weight_h(px: vec2<i32>) -> f16 {
    if u.flags.x <= 0.5 {
        return 0.0h;
    }
    var r = f16(textureLoad(reactive_tex, px, 0).r);
    if u.flags.y > 0.5 {
        r = max(r, f16(textureLoad(reactive_prev_tex, px, 0).r));
    }
    return clamp(r, 0.0h, 1.0h);
}

fn accum_taa_tap_h(
    q: vec2<i32>,
    m1: ptr<function, vec3<f32>>,
    m2: ptr<function, vec3<f32>>,
    lo: ptr<function, vec3<f16>>,
    hi: ptr<function, vec3<f16>>,
    alpha_lo: ptr<function, f16>,
    alpha_hi: ptr<function, f16>,
) {
    let c = read_color_h(q);
    let y = rgb_to_ycocg_h(c.rgb);
    let yf = vec3<f32>(y);
    *m1 = *m1 + yf;
    *m2 = *m2 + yf * yf;
    *lo = min(*lo, y);
    *hi = max(*hi, y);
    *alpha_lo = min(*alpha_lo, c.a);
    *alpha_hi = max(*alpha_hi, c.a);
}

fn clip_to_box_h(lo: vec3<f16>, hi: vec3<f16>, history: vec3<f16>) -> vec3<f16> {
    let center = 0.5h * (hi + lo);
    let extent = max(0.5h * (hi - lo), vec3<f16>(1e-3h + 1e-2h * max(center.x, 0.0h)));
    let offset = history - center;
    let units = abs(offset / extent);
    return center + offset / max(max(units.x, max(units.y, units.z)), 1.0h);
}

@fragment
fn fs_taa(in: FsOut) -> @location(0) vec4<f32> {
    let px = vec2<i32>(in.position.xy);
    if u.params.w > 0.5 {
        return vec4<f32>(read_color_h(px));
    }

    let max_px = max(vec2<i32>(u.viewport.xy) - vec2<i32>(1), vec2<i32>(0));
    let x0 = max(px.x - 1, 0);
    let x1 = clamp(px.x, 0, max_px.x);
    let x2 = min(px.x + 1, max_px.x);
    let y0 = max(px.y - 1, 0);
    let y1 = clamp(px.y, 0, max_px.y);
    let y2 = min(px.y + 1, max_px.y);
    let center_px = vec2<i32>(x1, y1);

    let rm = resolve_motion(x0, x1, x2, y0, y1, y2);
    let motion = rm.motion;
    let uv = (vec2<f32>(px) + vec2<f32>(0.5)) * u.viewport.zw;
    let history_uv = uv - motion;
    let off_screen = any(history_uv < vec2<f32>(0.0)) || any(history_uv > vec2<f32>(1.0));
    if off_screen || is_disoccluded_by_prev_object(x0, x1, x2, y0, y1, y2, history_uv, rm.closest_depth, rm.is_dynamic) {
        return vec4<f32>(read_color_h(px));
    }

    let motion_texels = motion * u.viewport.xy;
    let motion_len2 = dot(motion_texels, motion_texels);
    let motion_px = select(0.0h, f16(min(sqrt(motion_len2), 1.0)), motion_len2 > 0.0);
    let base_weight = max(f16(u.params.x), f16(u.params.y) * motion_px);
    let reactive = read_reactive_weight_h(center_px);
    let weight = 1.0h - (1.0h - base_weight) * (1.0h - reactive);
    if weight >= 1.0h {
        return vec4<f32>(read_color_h(px));
    }

    let current = read_color_h(center_px);
    let cur_rgb = current.rgb;
    let cur_y = rgb_to_ycocg_h(cur_rgb);
    let cur_yf = vec3<f32>(cur_y);
    var m1 = cur_yf;
    var m2 = cur_yf * cur_yf;
    var lo = cur_y;
    var hi = cur_y;
    var alpha_lo = current.a;
    var alpha_hi = current.a;
    accum_taa_tap_h(vec2<i32>(x0, y0), &m1, &m2, &lo, &hi, &alpha_lo, &alpha_hi);
    accum_taa_tap_h(vec2<i32>(x1, y0), &m1, &m2, &lo, &hi, &alpha_lo, &alpha_hi);
    accum_taa_tap_h(vec2<i32>(x2, y0), &m1, &m2, &lo, &hi, &alpha_lo, &alpha_hi);
    accum_taa_tap_h(vec2<i32>(x0, y1), &m1, &m2, &lo, &hi, &alpha_lo, &alpha_hi);
    accum_taa_tap_h(vec2<i32>(x2, y1), &m1, &m2, &lo, &hi, &alpha_lo, &alpha_hi);
    accum_taa_tap_h(vec2<i32>(x0, y2), &m1, &m2, &lo, &hi, &alpha_lo, &alpha_hi);
    accum_taa_tap_h(vec2<i32>(x1, y2), &m1, &m2, &lo, &hi, &alpha_lo, &alpha_hi);
    accum_taa_tap_h(vec2<i32>(x2, y2), &m1, &m2, &lo, &hi, &alpha_lo, &alpha_hi);

    let mean_f = m1 * (1.0 / 9.0);
    let mean = vec3<f16>(mean_f);
    let sigma = vec3<f16>(sqrt(max(m2 * (1.0 / 9.0) - mean_f * mean_f, vec3<f32>(0.0))));
    let bounded = u.clip.y > 0.5;
    let ext = f16(clamp(u.clip.x, 0.0, 16.0)) * sigma;
    let box_lo = select(mean - ext, max(mean - ext, lo), bounded);
    let box_hi = select(mean + ext, min(mean + ext, hi), bounded);
    let history = sample_history_len2_h(px, history_uv, u.viewport, motion_len2, false);
    let clipped = clip_to_box_h(box_lo, box_hi, rgb_to_ycocg_h(history.rgb));
    let history_rgb = max(ycocg_to_rgb_h(clipped), vec3<f16>(0.0h));
    let history_alpha = clamp(history.a, alpha_lo, alpha_hi);

    let firefly = f16(clamp(u.clip.z, 0.0, 16.0));
    let w_cur = weight / (1.0h + firefly * max(cur_y.x - 1.0h, 0.0h));
    let w_hist = (1.0h - weight) / (1.0h + firefly * max(clipped.x - 1.0h, 0.0h));
    let inv_w = 1.0h / max(w_cur + w_hist, 1e-4h);
    let rgb = cur_rgb * (w_cur * inv_w) + history_rgb * (w_hist * inv_w);
    return vec4<f32>(vec3<f32>(rgb), f32(mix(history_alpha, current.a, weight)));
}

@fragment
fn fs_taa_present(in: FsOut) -> @location(0) vec4<f32> {
    let px = vec2<i32>(in.position.xy);
    let bg = vec4<f16>(textureLoad(backdrop_tex, px, 0));
    let hist = vec4<f16>(textureLoad(history_tex, px, 0));
    return vec4<f32>(mix(bg, hist, f16(u.clip.w)));
}
"#;

pub(super) const TAA_UPSCALE_F16_WGSL: &str = r#"
fn upscale_kernel_r2_h(r2: f16) -> f16 {
    let t = max(1.0h - r2, 0.0h);
    return t * t;
}

fn accum_upscale_neighbor_h(
    q: vec2<i32>,
    r2: f16,
    m1: ptr<function, vec3<f32>>,
    m2: ptr<function, vec3<f32>>,
    lo: ptr<function, vec3<f16>>,
    hi: ptr<function, vec3<f16>>,
    sum_scaled: ptr<function, vec3<f16>>,
    weight_sum: ptr<function, f16>,
) {
    let c = read_color_rgb_h(q);
    let y = rgb_to_ycocg_h(c);
    let yf = vec3<f32>(y);
    *m1 = *m1 + yf;
    *m2 = *m2 + yf * yf;
    *lo = min(*lo, y);
    *hi = max(*hi, y);
    let w = upscale_kernel_r2_h(r2);
    *sum_scaled = *sum_scaled + c * (w * 0.125h);
    *weight_sum = *weight_sum + w;
}

fn accum_upscale_unbounded_h(
    q: vec2<i32>,
    r2: f16,
    sum_scaled: ptr<function, vec3<f16>>,
    weight_sum: ptr<function, f16>,
) {
    if r2 >= 1.0h {
        return;
    }
    let t = 1.0h - r2;
    let w = t * t;
    let c = read_color_rgb_h(q);
    *sum_scaled = *sum_scaled + c * (w * 0.125h);
    *weight_sum = *weight_sum + w;
}

@fragment
fn fs_taa_upscale(in: FsOut) -> @location(0) vec4<f32> {
    let out_px = vec2<i32>(in.position.xy);
    let uv = in.position.xy * u.output.zw;
    let centre = uv * u.viewport.xy;
    let jitter = u.upscale.xy;
    let base = vec2<i32>(floor(centre + jitter));
    let max_px = max(vec2<i32>(u.viewport.xy) - vec2<i32>(1), vec2<i32>(0));
    let x0 = clamp(base.x - 1, 0, max_px.x);
    let x1 = clamp(base.x,     0, max_px.x);
    let x2 = clamp(base.x + 1, 0, max_px.x);
    let y0 = clamp(base.y - 1, 0, max_px.y);
    let y1 = clamp(base.y,     0, max_px.y);
    let y2 = clamp(base.y + 1, 0, max_px.y);
    let base_px = vec2<i32>(x1, y1);
    let output_per_input = u.output.xy * u.viewport.zw;

    let sample_origin = vec2<f32>(0.5) - jitter - centre;
    let ox0 = f16((f32(x0) + sample_origin.x) * output_per_input.x);
    let ox1 = f16((f32(x1) + sample_origin.x) * output_per_input.x);
    let ox2 = f16((f32(x2) + sample_origin.x) * output_per_input.x);
    let oy0 = f16((f32(y0) + sample_origin.y) * output_per_input.y);
    let oy1 = f16((f32(y1) + sample_origin.y) * output_per_input.y);
    let oy2 = f16((f32(y2) + sample_origin.y) * output_per_input.y);
    let dx0 = ox0 * ox0;
    let dx1 = ox1 * ox1;
    let dx2 = ox2 * ox2;
    let dy0 = oy0 * oy0;
    let dy1 = oy1 * oy1;
    let dy2 = oy2 * oy2;

    let bounded = u.clip.y > 0.5;
    let rm = resolve_motion(x0, x1, x2, y0, y1, y2);
    let motion = rm.motion;
    let history_uv = uv - motion;
    let off_screen = any(history_uv < vec2<f32>(0.0)) || any(history_uv > vec2<f32>(1.0));
    let disocc = !off_screen && is_disoccluded_by_prev_object(x0, x1, x2, y0, y1, y2, history_uv, rm.closest_depth, rm.is_dynamic);
    let fresh = off_screen || u.params.w > 0.5 || disocc;
    let motion_texels = motion * u.output.xy;
    let motion_len2 = dot(motion_texels, motion_texels);
    let history = sample_history_len2_h(out_px, history_uv, u.output, motion_len2, fresh);
    let history_ycocg = rgb_to_ycocg_h(history.rgb);

    var sum_scaled = vec3<f16>(0.0h);
    var weight_sum: f16 = 0.0h;
    var clipped = history_ycocg;
    var clip_shift: f16 = 0.0h;
    if bounded {
        let c_center = read_color_rgb_h(base_px);
        let y_c = rgb_to_ycocg_h(c_center);
        let y_cf = vec3<f32>(y_c);
        let w_center = upscale_kernel_r2_h(dx1 + dy1);
        var m1 = y_cf;
        var m2 = y_cf * y_cf;
        var lo = y_c;
        var hi = y_c;
        sum_scaled = c_center * (w_center * 0.125h);
        weight_sum = w_center;
        accum_upscale_neighbor_h(vec2<i32>(x0, y0), dx0 + dy0, &m1, &m2, &lo, &hi, &sum_scaled, &weight_sum);
        accum_upscale_neighbor_h(vec2<i32>(x1, y0), dx1 + dy0, &m1, &m2, &lo, &hi, &sum_scaled, &weight_sum);
        accum_upscale_neighbor_h(vec2<i32>(x2, y0), dx2 + dy0, &m1, &m2, &lo, &hi, &sum_scaled, &weight_sum);
        accum_upscale_neighbor_h(vec2<i32>(x0, y1), dx0 + dy1, &m1, &m2, &lo, &hi, &sum_scaled, &weight_sum);
        accum_upscale_neighbor_h(vec2<i32>(x2, y1), dx2 + dy1, &m1, &m2, &lo, &hi, &sum_scaled, &weight_sum);
        accum_upscale_neighbor_h(vec2<i32>(x0, y2), dx0 + dy2, &m1, &m2, &lo, &hi, &sum_scaled, &weight_sum);
        accum_upscale_neighbor_h(vec2<i32>(x1, y2), dx1 + dy2, &m1, &m2, &lo, &hi, &sum_scaled, &weight_sum);
        accum_upscale_neighbor_h(vec2<i32>(x2, y2), dx2 + dy2, &m1, &m2, &lo, &hi, &sum_scaled, &weight_sum);

        let mean_f = m1 * (1.0 / 9.0);
        let mean = vec3<f16>(mean_f);
        let sigma = vec3<f16>(sqrt(max(m2 * (1.0 / 9.0) - mean_f * mean_f, vec3<f32>(0.0))));
        let ext = f16(clamp(u.clip.x, 0.0, 16.0)) * sigma;
        let box_lo = max(mean - ext, lo);
        let box_hi = min(mean + ext, hi);
        clipped = clip_to_box_h(box_lo, box_hi, history_ycocg);
        clip_shift = abs(clipped.x - history_ycocg.x) / max(box_hi.x - box_lo.x, 1e-4h);
    } else {
        accum_upscale_unbounded_h(vec2<i32>(x0, y0), dx0 + dy0, &sum_scaled, &weight_sum);
        accum_upscale_unbounded_h(vec2<i32>(x1, y0), dx1 + dy0, &sum_scaled, &weight_sum);
        accum_upscale_unbounded_h(vec2<i32>(x2, y0), dx2 + dy0, &sum_scaled, &weight_sum);
        accum_upscale_unbounded_h(vec2<i32>(x0, y1), dx0 + dy1, &sum_scaled, &weight_sum);
        accum_upscale_unbounded_h(vec2<i32>(x1, y1), dx1 + dy1, &sum_scaled, &weight_sum);
        accum_upscale_unbounded_h(vec2<i32>(x2, y1), dx2 + dy1, &sum_scaled, &weight_sum);
        accum_upscale_unbounded_h(vec2<i32>(x0, y2), dx0 + dy2, &sum_scaled, &weight_sum);
        accum_upscale_unbounded_h(vec2<i32>(x1, y2), dx1 + dy2, &sum_scaled, &weight_sum);
        accum_upscale_unbounded_h(vec2<i32>(x2, y2), dx2 + dy2, &sum_scaled, &weight_sum);
    }

    let per_frame = f16(u.upscale.z);
    let motion_cap = per_frame * f16(1.0 / max(u.params.y, 1e-3) - 1.0);
    let motion_px = select(0.0h, f16(min(sqrt(motion_len2), 1.0)), motion_len2 > 0.0);
    let cap_max = f16(u.upscale.w);
    let cap = mix(cap_max, min(motion_cap, cap_max), motion_px);
    var prior = select(min(history.a, cap), 0.1h * per_frame, fresh);
    let marked = read_reactive_weight_h(base_px);
    if marked > 1e-4h {
        let keep = (1.0h - marked) * f16(1.0 - u.params.y);
        let reactive_cap = per_frame * keep / max(1.0h - keep, 1e-3h);
        prior = min(prior, reactive_cap);
    }

    let rejected = select(max(clamp(2.0h * clip_shift, 0.0h, 1.0h), marked), 1.0h, fresh);
    let unsettled = select(0.0h, max(motion_px, rejected), u.flags.z > 0.5);
    let fill = unsettled * max(per_frame - weight_sum, 0.0h);
    let weight_in = weight_sum + fill;

    let clipped_rgb = max(ycocg_to_rgb_h(clipped), vec3<f16>(0.0h));
    var prior_rgb = clipped_rgb;
    var current: vec3<f16>;
    if fresh || fill > 1e-4h || weight_in <= 1e-4h {
        let spatial = catmull_rom_rgb_h(color_tex, (centre + jitter) * u.viewport.zw, u.viewport);
        prior_rgb = select(clipped_rgb, spatial, fresh);
        let denom_s = max(weight_in * 0.125h, 1e-4h);
        let blended = (sum_scaled + spatial * (fill * 0.125h)) / denom_s;
        current = select(spatial, blended, weight_in > 1e-4h);
    } else {
        current = sum_scaled / max(weight_in * 0.125h, 1e-4h);
    }

    let total = prior + weight_in;
    let share = select(1.0h, weight_in / total, total > 1e-4h);
    let firefly = f16(clamp(u.clip.z, 0.0, 16.0));
    let w_cur = share / (1.0h + firefly * max(ycocg_luma_h(current) - 1.0h, 0.0h));
    let w_prior = (1.0h - share) / (1.0h + firefly * max(ycocg_luma_h(prior_rgb) - 1.0h, 0.0h));
    let inv_w = 1.0h / max(w_cur + w_prior, 1e-4h);
    let rgb = current * (w_cur * inv_w) + prior_rgb * (w_prior * inv_w);
    return vec4<f32>(vec3<f32>(rgb), f32(total));
}
"#;
