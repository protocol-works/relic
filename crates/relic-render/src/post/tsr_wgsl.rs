//! Portable WGSL shaders for Temporal Super-Resolution ([`super::TsrStage`]):
//! - `fs_tsr_accumulate`: `3×3` closest-depth velocity dilation, depth + motion disocclusion
//!   detection, `5`-tap bicubic Catmull-Rom native-resolution history reprojection, thin-edge
//!   ridge-expanded / disocclusion-tightened YCoCg neighborhood variance clipping, reactive-mask
//!   blending, and sub-pixel kernel super-resolution reconstruction (`render_w × render_h` →
//!   `out_w × out_h`).
//! - `fs_tsr_rcas`: native-resolution reversible HDR Lottes `FSR RCAS` edge-preserving sharpening
//!   (plus optional content-restart backdrop crossfade) that never feeds back into temporal history.
//!
//! Uses only `textureLoad`, `textureGather` (with a non-filtering sampler on depth), and
//! `textureSampleLevel(..., 0.0)` — zero implicit derivatives, zero optional [`wgpu::Features`],
//! clean across Metal (`MSL`), Vulkan (`SPIR-V`), DX12 (`HLSL`), and browser WebGPU.

/// Pass 1 WGSL body (`fs_tsr_accumulate`), compiled behind `fullscreen_source(Some(msaa), false, ...)`.
pub(super) const TSR_ACCUMULATE_WGSL: &str = r#"
struct TsrUniforms {
    reproject: mat4x4<f32>,
    /// `[render_w, render_h, 1 / render_w, 1 / render_h]`.
    render_size: vec4<f32>,
    /// `[out_w, out_h, 1 / out_w, 1 / out_h]`.
    output_size: vec4<f32>,
    /// `[jitter_px_x, jitter_px_y (+Y down), per_frame_kernel_weight, rest_cap_weight]`.
    jitter_kernel: vec4<f32>,
    /// `[still_weight, motion_weight, bit0=stamped_curr | bit1=stamped_prev, reset_flag]`.
    temporal: vec4<f32>,
    /// `[history_clamp_gamma, disocclusion_boost, rcas_sharpness, fade_present_share]`.
    tuning: vec4<f32>,
    /// `[read_reactive, read_prev_reactive, active_motion_or_change, camera_reprojects]`.
    flags: vec4<f32>,
    /// Conservative input-pixel rect `[min_x, min_y, max_x, max_y]` covering dynamic movers.
    motion_rect: vec4<f32>,
    /// `[is_upscaled, unvectored_deform, firefly_suppression, 0.0]`.
    extra: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: TsrUniforms;
@group(0) @binding(2) var color_tex: texture_2d<f32>;
@group(0) @binding(3) var history_tex: texture_2d<f32>;
@group(0) @binding(4) var lin_sampler: sampler;
@group(0) @binding(5) var velocity_tex: texture_2d<f32>;
@group(0) @binding(6) var motion_depth_tex: texture_depth_2d;
@group(0) @binding(8) var reactive_tex: texture_2d<f32>;
@group(0) @binding(9) var reactive_prev_tex: texture_2d<f32>;
// Non-filtering sampler required by WebGPU for `textureGather` on `texture_depth_2d`.
@group(0) @binding(10) var depth_sampler: sampler;
@group(0) @binding(11) var prev_motion_depth_tex: texture_depth_2d;

const TSR_MAX_HDR: f32 = 65000.0;

fn sanitize_hdr(c: vec3<f32>) -> vec3<f32> {
    // Guards negative lobes, Inf, and NaN across all backends.
    let non_neg = select(vec3<f32>(0.0), c, c >= vec3<f32>(0.0));
    return min(non_neg, vec3<f32>(TSR_MAX_HDR));
}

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

/// 5-tap optimized bicubic Catmull-Rom fetch keeping native-resolution history crisp under
/// sub-pixel motion reprojection.
fn tsr_catmull_rom(tex: texture_2d<f32>, uv: vec2<f32>, size: vec4<f32>) -> vec4<f32> {
    let sample_pos = uv * size.xy;
    let center = floor(sample_pos - vec2<f32>(0.5)) + vec2<f32>(0.5);
    let f = sample_pos - center;
    let w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
    let w1 = vec2<f32>(1.0) + f * f * (-2.5 + 1.5 * f);
    let w2 = f * (0.5 + f * (2.0 - 1.5 * f));
    let w3 = f * f * (-0.5 + 0.5 * f);
    let w12 = max(w1 + w2, vec2<f32>(1e-4));
    let uv0 = (center - vec2<f32>(1.0)) * size.zw;
    let uv3 = (center + vec2<f32>(2.0)) * size.zw;
    let uv12 = (center + w2 / w12) * size.zw;

    var sum = textureSampleLevel(tex, lin_sampler, vec2<f32>(uv12.x, uv0.y), 0.0) * (w12.x * w0.y);
    sum += textureSampleLevel(tex, lin_sampler, vec2<f32>(uv0.x, uv12.y), 0.0) * (w0.x * w12.y);
    sum += textureSampleLevel(tex, lin_sampler, uv12, 0.0) * (w12.x * w12.y);
    sum += textureSampleLevel(tex, lin_sampler, vec2<f32>(uv3.x, uv12.y), 0.0) * (w3.x * w12.y);
    sum += textureSampleLevel(tex, lin_sampler, vec2<f32>(uv12.x, uv3.y), 0.0) * (w12.x * w3.y);
    let weight = w12.x * w0.y + w0.x * w12.y + w12.x * w12.y + w3.x * w12.y + w12.x * w3.y;
    let raw = sum / max(weight, 1e-4);
    let a = select(0.0, min(raw.a, TSR_MAX_HDR), raw.a >= 0.0);
    return vec4<f32>(sanitize_hdr(raw.rgb), a);
}

fn tsr_sample_history(
    out_px: vec2<i32>,
    history_uv: vec2<f32>,
    motion: vec2<f32>,
    fresh: bool,
) -> vec4<f32> {
    if fresh {
        return vec4<f32>(0.0);
    }
    if all(abs(motion * u.output_size.xy) < vec2<f32>(1e-3)) {
        let raw = textureLoad(history_tex, out_px, 0);
        let a = select(0.0, min(raw.a, TSR_MAX_HDR), raw.a >= 0.0);
        return vec4<f32>(sanitize_hdr(raw.rgb), a);
    }
    return tsr_catmull_rom(history_tex, history_uv, u.output_size);
}

struct TsrMotion {
    motion: vec2<f32>,
    closest_depth: f32,
    furthest_depth: f32,
    is_dynamic: bool,
};

fn tsr_motion_depth_tol(d: f32) -> f32 {
    return 0.02 * max(1.0 - d, 1e-4) + 1e-5;
}

fn tsr_check_closest(
    q: vec2<i32>,
    d: f32,
    best_d: ptr<function, f32>,
    max_d: ptr<function, f32>,
    best_px: ptr<function, vec2<i32>>,
) {
    if d < *best_d {
        *best_d = d;
        *best_px = q;
    }
    if d > *max_d {
        *max_d = d;
    }
}

fn tsr_check_mover_lazy_d(
    q: vec2<i32>,
    md: f32,
    best_md: ptr<function, f32>,
    best_mpx: ptr<function, vec2<i32>>,
) {
    if md < *best_md {
        let d = load_depth(q);
        if md <= d + tsr_motion_depth_tol(d) {
            *best_md = md;
            *best_mpx = q;
        }
    }
}

fn tsr_check_mover_known_d(
    q: vec2<i32>,
    d: f32,
    md: f32,
    best_md: ptr<function, f32>,
    best_mpx: ptr<function, vec2<i32>>,
) {
    if md < *best_md && md <= d + tsr_motion_depth_tol(d) {
        *best_md = md;
        *best_mpx = q;
    }
}

/// 3×3 Closest-Depth Velocity Dilation across dynamic movers and static scene geometry so
/// foreground silhouettes stay razor-sharp under camera pan and object motion.
fn tsr_resolve_motion(
    x0: i32,
    x1: i32,
    x2: i32,
    y0: i32,
    y1: i32,
    y2: i32,
) -> TsrMotion {
    let cam_reprojects = u.flags.w > 0.5;
    let has_stamped = (u32(u.temporal.z + 0.5) & 1u) != 0u;
    let px_f = vec2<f32>(f32(x1), f32(y1));
    let in_motion_rect = has_stamped
        && px_f.x >= u.motion_rect.x
        && px_f.x <= u.motion_rect.z
        && px_f.y >= u.motion_rect.y
        && px_f.y <= u.motion_rect.w;
    if !cam_reprojects && !in_motion_rect {
        return TsrMotion(vec2<f32>(0.0), -1.0, -1.0, false);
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
        let uv_tl = vec2<f32>(f32(x1), f32(y1)) * u.render_size.zw;
        let uv_br = vec2<f32>(f32(x1 + 1), f32(y1 + 1)) * u.render_size.zw;
        let g_tl = textureGather(motion_depth_tex, depth_sampler, uv_tl);
        let g_tr = textureGather(motion_depth_tex, depth_sampler, vec2<f32>(uv_br.x, uv_tl.y));
        let g_bl = textureGather(motion_depth_tex, depth_sampler, vec2<f32>(uv_tl.x, uv_br.y));
        let g_br = textureGather(motion_depth_tex, depth_sampler, uv_br);
        let min4 = min(min(g_tl, g_tr), min(g_bl, g_br));
        if min(min(min4.x, min4.y), min(min4.z, min4.w)) >= 1.0 {
            return TsrMotion(vec2<f32>(0.0), -1.0, -1.0, false);
        }
        let d11 = load_depth(p11);
        var best_md = 1.0;
        var best_mpx = p11;
        tsr_check_mover_known_d(p11, d11, g_tl.y, &best_md, &best_mpx);
        tsr_check_mover_lazy_d(p00, g_tl.w, &best_md, &best_mpx);
        tsr_check_mover_lazy_d(p10, g_tl.z, &best_md, &best_mpx);
        tsr_check_mover_lazy_d(p20, g_tr.z, &best_md, &best_mpx);
        tsr_check_mover_lazy_d(p01, g_tl.x, &best_md, &best_mpx);
        tsr_check_mover_lazy_d(p21, g_tr.y, &best_md, &best_mpx);
        tsr_check_mover_lazy_d(p02, g_bl.x, &best_md, &best_mpx);
        tsr_check_mover_lazy_d(p12, g_bl.y, &best_md, &best_mpx);
        tsr_check_mover_lazy_d(p22, g_br.y, &best_md, &best_mpx);
        if best_md < 1.0 && best_md <= d11 + tsr_motion_depth_tol(d11) {
            return TsrMotion(textureLoad(velocity_tex, best_mpx, 0).xy, d11, d11, true);
        }
        return TsrMotion(vec2<f32>(0.0), -1.0, -1.0, false);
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

    var closest_depth = d00;
    var furthest_depth = d00;
    var closest_px = p00;
    tsr_check_closest(p10, d10, &closest_depth, &furthest_depth, &closest_px);
    tsr_check_closest(p20, d20, &closest_depth, &furthest_depth, &closest_px);
    tsr_check_closest(p01, d01, &closest_depth, &furthest_depth, &closest_px);
    tsr_check_closest(p11, d11, &closest_depth, &furthest_depth, &closest_px);
    tsr_check_closest(p21, d21, &closest_depth, &furthest_depth, &closest_px);
    tsr_check_closest(p02, d02, &closest_depth, &furthest_depth, &closest_px);
    tsr_check_closest(p12, d12, &closest_depth, &furthest_depth, &closest_px);
    tsr_check_closest(p22, d22, &closest_depth, &furthest_depth, &closest_px);

    if in_motion_rect {
        let uv_tl = vec2<f32>(f32(x1), f32(y1)) * u.render_size.zw;
        let uv_br = vec2<f32>(f32(x1 + 1), f32(y1 + 1)) * u.render_size.zw;
        let g_tl = textureGather(motion_depth_tex, depth_sampler, uv_tl);
        let g_tr = textureGather(motion_depth_tex, depth_sampler, vec2<f32>(uv_br.x, uv_tl.y));
        let g_bl = textureGather(motion_depth_tex, depth_sampler, vec2<f32>(uv_tl.x, uv_br.y));
        let g_br = textureGather(motion_depth_tex, depth_sampler, uv_br);
        let min4 = min(min(g_tl, g_tr), min(g_bl, g_br));
        if min(min(min4.x, min4.y), min(min4.z, min4.w)) < 1.0 {
            var best_md = 1.0;
            var best_mpx = p11;
            tsr_check_mover_known_d(p11, d11, g_tl.y, &best_md, &best_mpx);
            tsr_check_mover_known_d(p00, d00, g_tl.w, &best_md, &best_mpx);
            tsr_check_mover_known_d(p10, d10, g_tl.z, &best_md, &best_mpx);
            tsr_check_mover_known_d(p20, d20, g_tr.z, &best_md, &best_mpx);
            tsr_check_mover_known_d(p01, d01, g_tl.x, &best_md, &best_mpx);
            tsr_check_mover_known_d(p21, d21, g_tr.y, &best_md, &best_mpx);
            tsr_check_mover_known_d(p02, d02, g_bl.x, &best_md, &best_mpx);
            tsr_check_mover_known_d(p12, d12, g_bl.y, &best_md, &best_mpx);
            tsr_check_mover_known_d(p22, d22, g_br.y, &best_md, &best_mpx);
            if best_md < 1.0 && best_md <= d11 + tsr_motion_depth_tol(d11) {
                return TsrMotion(
                    textureLoad(velocity_tex, best_mpx, 0).xy,
                    closest_depth,
                    furthest_depth,
                    true,
                );
            }
        }
    }

    let closest_uv = (vec2<f32>(closest_px) + vec2<f32>(0.5)) * u.render_size.zw;
    let ndc = vec2<f32>(closest_uv.x * 2.0 - 1.0, 1.0 - closest_uv.y * 2.0);
    let h = u.reproject * vec4<f32>(ndc, closest_depth, 1.0);
    let history_ndc = h.xy / max(h.w, 1e-6);
    let history_closest = vec2<f32>(history_ndc.x * 0.5 + 0.5, 0.5 - history_ndc.y * 0.5);
    let cam_motion = select(vec2<f32>(4.0), closest_uv - history_closest, h.w > 1e-6);
    return TsrMotion(cam_motion, closest_depth, furthest_depth, false);
}

/// Detects hard trailing-edge disocclusions where a closer dynamic object occupied `history_uv`
/// in `prev_motion_depth_tex` last frame and has now moved away.
fn tsr_prev_object_disoccluded(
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
    if is_dynamic || (u32(u.temporal.z + 0.5) & 3u) != 3u {
        return false;
    }
    let hist_px = history_uv * u.render_size.xy;
    if hist_px.x < u.motion_rect.x
        || hist_px.x > u.motion_rect.z
        || hist_px.y < u.motion_rect.y
        || hist_px.y > u.motion_rect.w
    {
        return false;
    }
    let half_texel = 0.5 * u.render_size.zw;
    var prev_md: f32;
    if u.extra.x > 0.5 {
        let uv_tl = clamp(history_uv - half_texel, half_texel, vec2<f32>(1.0) - half_texel);
        let uv_br = clamp(history_uv + half_texel, half_texel, vec2<f32>(1.0) - half_texel);
        let g0 = textureGather(prev_motion_depth_tex, depth_sampler, uv_tl);
        let g1 = textureGather(prev_motion_depth_tex, depth_sampler, vec2<f32>(uv_br.x, uv_tl.y));
        let g2 = textureGather(prev_motion_depth_tex, depth_sampler, vec2<f32>(uv_tl.x, uv_br.y));
        let g3 = textureGather(prev_motion_depth_tex, depth_sampler, uv_br);
        let m4 = min(min(g0, g1), min(g2, g3));
        prev_md = min(min(m4.x, m4.y), min(m4.z, m4.w));
    } else {
        let gather_uv = clamp(history_uv, half_texel, vec2<f32>(1.0) - half_texel);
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
        let c_uv = (vec2<f32>(f32(x1), f32(y1)) + vec2<f32>(0.5)) * u.render_size.zw;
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

/// Depth-discontinuity parallax disocclusion metric in `0.0..=1.0` active under camera or object
/// motion: measures steep depth boundaries across the `3×3` render neighborhood scaled by the
/// pixel's output-space motion speed.
fn tsr_depth_disocclusion(closest_d: f32, furthest_d: f32, motion_px: f32) -> f32 {
    if closest_d < 0.0 || motion_px <= 0.15 {
        return 0.0;
    }
    let span = max(furthest_d - closest_d, 0.0);
    let rel_jump = span / max(1.0 - closest_d, 2e-3);
    let edge = smoothstep(0.06, 0.35, rel_jump);
    let speed = smoothstep(0.15, 2.5, motion_px);
    return edge * speed;
}

/// Samples current and previous-frame reactive masks across the local 2×2 input quad around
/// `render_pos` so upscaled output pixels at translucent / water / particle boundaries smoothly
/// blend toward current-frame radiance without ghosting.
fn tsr_read_reactive(render_pos: vec2<f32>, max_px: vec2<i32>) -> f32 {
    if u.flags.x <= 0.5 {
        return 0.0;
    }
    let p = render_pos - vec2<f32>(0.5);
    let b0 = clamp(vec2<i32>(floor(p)), vec2<i32>(0), max_px);
    let b1 = clamp(b0 + vec2<i32>(1), vec2<i32>(0), max_px);
    var r = max(
        max(textureLoad(reactive_tex, b0, 0).r, textureLoad(reactive_tex, vec2<i32>(b1.x, b0.y), 0).r),
        max(textureLoad(reactive_tex, vec2<i32>(b0.x, b1.y), 0).r, textureLoad(reactive_tex, b1, 0).r),
    );
    if u.flags.y > 0.5 {
        let rp = max(
            max(textureLoad(reactive_prev_tex, b0, 0).r, textureLoad(reactive_prev_tex, vec2<i32>(b1.x, b0.y), 0).r),
            max(textureLoad(reactive_prev_tex, vec2<i32>(b0.x, b1.y), 0).r, textureLoad(reactive_prev_tex, b1, 0).r),
        );
        r = max(r, rp);
    }
    return clamp(r, 0.0, 1.0);
}

/// FSR2-style 1px ridge / thin-feature detector over the `3×3` YCoCg luma neighborhood: returns a
/// normalized `[0, 1]` score high on thin wires, vertical railings, gratings, and fine checker
/// edges (`(l_neg - l_c) * (l_pos - l_c) > 0`), and `0` on monotonic step edges or flat areas.
fn tsr_thin_edge_factor(
    y00: f32, y10: f32, y20: f32,
    y01: f32, y11: f32, y21: f32,
    y02: f32, y12: f32, y22: f32,
) -> f32 {
    let ridge_h = max((y01 - y11) * (y21 - y11), 0.0);
    let ridge_v = max((y10 - y11) * (y12 - y11), 0.0);
    let ridge_d0 = max((y00 - y11) * (y22 - y11), 0.0);
    let ridge_d1 = max((y20 - y11) * (y02 - y11), 0.0);
    let peak_ridge = sqrt(max(max(ridge_h, ridge_v), max(ridge_d0, ridge_d1)));
    let ref_scale = max(y11, 0.04);
    return clamp(peak_ridge / ref_scale * 2.5, 0.0, 1.0);
}

fn tsr_clip_to_box(lo: vec3<f32>, hi: vec3<f32>, history: vec3<f32>) -> vec3<f32> {
    let center = 0.5 * (hi + lo);
    let extent = max(0.5 * (hi - lo), vec3<f32>(1e-3 + 1e-2 * max(center.x, 0.0)));
    let offset = history - center;
    let units = abs(offset / extent);
    return center + offset / max(max(units.x, max(units.y, units.z)), 1.0);
}

fn tsr_kernel_r2(r2: f32) -> f32 {
    let t = max(1.0 - r2, 0.0);
    return t * t;
}

@fragment
fn fs_tsr_accumulate(in: FsOut) -> @location(0) vec4<f32> {
    let out_px = vec2<i32>(in.position.xy);
    let uv = in.position.xy * u.output_size.zw;
    let max_px = max(vec2<i32>(u.render_size.xy) - vec2<i32>(1), vec2<i32>(0));
    let is_upscaled = u.extra.x > 0.5;
    let active_change = u.flags.z > 0.5;
    let unvectored = u.extra.y > 0.5;
    let bounded = active_change || unvectored;

    if !is_upscaled {
        let x0 = clamp(out_px.x - 1, 0, max_px.x);
        let x1 = clamp(out_px.x,     0, max_px.x);
        let x2 = clamp(out_px.x + 1, 0, max_px.x);
        let y0 = clamp(out_px.y - 1, 0, max_px.y);
        let y1 = clamp(out_px.y,     0, max_px.y);
        let y2 = clamp(out_px.y + 1, 0, max_px.y);
        let center_px = vec2<i32>(x1, y1);
        let cur_sample = textureLoad(color_tex, center_px, 0);
        let cur_rgb = sanitize_hdr(cur_sample.rgb);
        if u.temporal.w > 0.5 {
            return vec4<f32>(cur_rgb, 1.0);
        }

        let rm = tsr_resolve_motion(x0, x1, x2, y0, y1, y2);
        let history_uv = uv - rm.motion;
        let off_screen = any(history_uv < vec2<f32>(0.0)) || any(history_uv > vec2<f32>(1.0));
        if off_screen || tsr_prev_object_disoccluded(x0, x1, x2, y0, y1, y2, history_uv, rm.closest_depth, rm.is_dynamic) {
            return vec4<f32>(cur_rgb, 1.0);
        }

        let motion_px = length(rm.motion * u.output_size.xy);
        let depth_disocc = tsr_depth_disocclusion(rm.closest_depth, rm.furthest_depth, motion_px);
        let disocc_boost = u.tuning.y;
        let reactive = tsr_read_reactive(vec2<f32>(f32(x1) + 0.5, f32(y1) + 0.5), max_px);
        let base_w = max(
            u.temporal.x,
            u.temporal.y * clamp(motion_px + disocc_boost * depth_disocc * 2.0, 0.0, 1.0),
        );
        let weight = 1.0 - (1.0 - clamp(base_w, 0.0, 1.0)) * (1.0 - reactive);
        if weight >= 1.0 {
            return vec4<f32>(cur_rgb, 1.0);
        }

        let c00 = rgb_to_ycocg(sanitize_hdr(textureLoad(color_tex, vec2<i32>(x0, y0), 0).rgb));
        let c10 = rgb_to_ycocg(sanitize_hdr(textureLoad(color_tex, vec2<i32>(x1, y0), 0).rgb));
        let c20 = rgb_to_ycocg(sanitize_hdr(textureLoad(color_tex, vec2<i32>(x2, y0), 0).rgb));
        let c01 = rgb_to_ycocg(sanitize_hdr(textureLoad(color_tex, vec2<i32>(x0, y1), 0).rgb));
        let c11 = rgb_to_ycocg(cur_rgb);
        let c21 = rgb_to_ycocg(sanitize_hdr(textureLoad(color_tex, vec2<i32>(x2, y1), 0).rgb));
        let c02 = rgb_to_ycocg(sanitize_hdr(textureLoad(color_tex, vec2<i32>(x0, y2), 0).rgb));
        let c12 = rgb_to_ycocg(sanitize_hdr(textureLoad(color_tex, vec2<i32>(x1, y2), 0).rgb));
        let c22 = rgb_to_ycocg(sanitize_hdr(textureLoad(color_tex, vec2<i32>(x2, y2), 0).rgb));

        let m1 = (c00 + c10 + c20 + c01 + c11 + c21 + c02 + c12 + c22) * (1.0 / 9.0);
        let m2 = (c00 * c00 + c10 * c10 + c20 * c20 + c01 * c01 + c11 * c11 + c21 * c21
            + c02 * c02 + c12 * c12 + c22 * c22) * (1.0 / 9.0);
        let sigma = sqrt(max(m2 - m1 * m1, vec3<f32>(0.0)));
        let lo = min(min(min(c00, c10), min(c20, c01)), min(min(c11, c21), min(c02, min(c12, c22))));
        let hi = max(max(max(c00, c10), max(c20, c01)), max(max(c11, c21), max(c02, max(c12, c22))));

        let thin = tsr_thin_edge_factor(c00.x, c10.x, c20.x, c01.x, c11.x, c21.x, c02.x, c12.x, c22.x);
        let moving_gamma = clamp(
            u.tuning.x * (1.0 + 0.65 * thin) / (1.0 + disocc_boost * depth_disocc * 1.5),
            0.25,
            4.0,
        );
        let gamma = select(max(u.tuning.x * 3.0, 4.0), moving_gamma, bounded);
        let ext = gamma * sigma;
        let box_lo = select(m1 - ext, max(m1 - ext, lo), bounded);
        let box_hi = select(m1 + ext, min(m1 + ext, hi), bounded);

        let history = tsr_sample_history(out_px, history_uv, rm.motion, false);
        let clipped = tsr_clip_to_box(box_lo, box_hi, rgb_to_ycocg(history.rgb));
        let history_rgb = sanitize_hdr(ycocg_to_rgb(clipped));

        let firefly = u.extra.z;
        let w_cur = weight / (1.0 + firefly * max(c11.x - 1.0, 0.0));
        let w_hist = (1.0 - weight) / (1.0 + firefly * max(clipped.x - 1.0, 0.0));
        let rgb = sanitize_hdr((cur_rgb * w_cur + history_rgb * w_hist) / max(w_cur + w_hist, 1e-6));
        return vec4<f32>(rgb, 1.0);
    }

    // Super-Resolution path (`render_size < output_size`).
    let centre = uv * u.render_size.xy;
    let jitter = u.jitter_kernel.xy;
    let sample_pos_in = centre + jitter;
    let base = vec2<i32>(floor(sample_pos_in));
    let x0 = clamp(base.x - 1, 0, max_px.x);
    let x1 = clamp(base.x,     0, max_px.x);
    let x2 = clamp(base.x + 1, 0, max_px.x);
    let y0 = clamp(base.y - 1, 0, max_px.y);
    let y1 = clamp(base.y,     0, max_px.y);
    let y2 = clamp(base.y + 1, 0, max_px.y);
    let output_per_input = u.output_size.xy * u.render_size.zw;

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

    let rm = tsr_resolve_motion(x0, x1, x2, y0, y1, y2);
    let motion = rm.motion;
    let history_uv = uv - motion;
    let off_screen = any(history_uv < vec2<f32>(0.0)) || any(history_uv > vec2<f32>(1.0));
    let hard_disocc = !off_screen
        && tsr_prev_object_disoccluded(x0, x1, x2, y0, y1, y2, history_uv, rm.closest_depth, rm.is_dynamic);
    let fresh = off_screen || u.temporal.w > 0.5 || hard_disocc;
    let history = tsr_sample_history(out_px, history_uv, motion, fresh);
    let history_ycocg = rgb_to_ycocg(history.rgb);

    // Fetch 3×3 render neighborhood once for sub-pixel kernel reconstruction, thin-edge detection,
    // anti-ringing bounds, and YCoCg variance clipping.
    let s00 = sanitize_hdr(textureLoad(color_tex, vec2<i32>(x0, y0), 0).rgb);
    let s10 = sanitize_hdr(textureLoad(color_tex, vec2<i32>(x1, y0), 0).rgb);
    let s20 = sanitize_hdr(textureLoad(color_tex, vec2<i32>(x2, y0), 0).rgb);
    let s01 = sanitize_hdr(textureLoad(color_tex, vec2<i32>(x0, y1), 0).rgb);
    let s11 = sanitize_hdr(textureLoad(color_tex, vec2<i32>(x1, y1), 0).rgb);
    let s21 = sanitize_hdr(textureLoad(color_tex, vec2<i32>(x2, y1), 0).rgb);
    let s02 = sanitize_hdr(textureLoad(color_tex, vec2<i32>(x0, y2), 0).rgb);
    let s12 = sanitize_hdr(textureLoad(color_tex, vec2<i32>(x1, y2), 0).rgb);
    let s22 = sanitize_hdr(textureLoad(color_tex, vec2<i32>(x2, y2), 0).rgb);

    let w00 = tsr_kernel_r2(dx0 + dy0);
    let w10 = tsr_kernel_r2(dx1 + dy0);
    let w20 = tsr_kernel_r2(dx2 + dy0);
    let w01 = tsr_kernel_r2(dx0 + dy1);
    let w11 = tsr_kernel_r2(dx1 + dy1);
    let w21 = tsr_kernel_r2(dx2 + dy1);
    let w02 = tsr_kernel_r2(dx0 + dy2);
    let w12 = tsr_kernel_r2(dx1 + dy2);
    let w22 = tsr_kernel_r2(dx2 + dy2);

    let sum = s00 * w00 + s10 * w10 + s20 * w20
        + s01 * w01 + s11 * w11 + s21 * w21
        + s02 * w02 + s12 * w12 + s22 * w22;
    let weight_sum = w00 + w10 + w20 + w01 + w11 + w21 + w02 + w12 + w22;

    let lo_rgb = min(min(min(s00, s10), min(s20, s01)), min(min(s11, s21), min(s02, min(s12, s22))));
    let hi_rgb = max(max(max(s00, s10), max(s20, s01)), max(max(s11, s21), max(s02, max(s12, s22))));

    let motion_px = length(motion * u.output_size.xy);
    let depth_disocc = tsr_depth_disocclusion(rm.closest_depth, rm.furthest_depth, motion_px);
    let disocc_boost = u.tuning.y;

    var clipped = history_ycocg;
    var clip_shift = 0.0;
    if bounded {
        let c00 = rgb_to_ycocg(s00);
        let c10 = rgb_to_ycocg(s10);
        let c20 = rgb_to_ycocg(s20);
        let c01 = rgb_to_ycocg(s01);
        let c11 = rgb_to_ycocg(s11);
        let c21 = rgb_to_ycocg(s21);
        let c02 = rgb_to_ycocg(s02);
        let c12 = rgb_to_ycocg(s12);
        let c22 = rgb_to_ycocg(s22);

        let mean = (c00 + c10 + c20 + c01 + c11 + c21 + c02 + c12 + c22) * (1.0 / 9.0);
        let m2 = (c00 * c00 + c10 * c10 + c20 * c20 + c01 * c01 + c11 * c11 + c21 * c21
            + c02 * c02 + c12 * c12 + c22 * c22) * (1.0 / 9.0);
        let sigma = sqrt(max(m2 - mean * mean, vec3<f32>(0.0)));
        let lo = min(min(min(c00, c10), min(c20, c01)), min(min(c11, c21), min(c02, min(c12, c22))));
        let hi = max(max(max(c00, c10), max(c20, c01)), max(max(c11, c21), max(c02, max(c12, c22))));

        let thin = tsr_thin_edge_factor(c00.x, c10.x, c20.x, c01.x, c11.x, c21.x, c02.x, c12.x, c22.x);
        let eff_gamma = clamp(
            u.tuning.x * (1.0 + 0.65 * thin) / (1.0 + disocc_boost * depth_disocc * 1.5),
            0.25,
            4.0,
        );
        let ext = eff_gamma * sigma;
        let box_lo = max(mean - ext, lo);
        let box_hi = min(mean + ext, hi);
        clipped = tsr_clip_to_box(box_lo, box_hi, history_ycocg);
        clip_shift = abs(clipped.x - history_ycocg.x) / max(box_hi.x - box_lo.x, 1e-4);
    }

    let per_frame = u.jitter_kernel.z;
    let rest_cap = u.jitter_kernel.w;
    let motion_cap = per_frame * (1.0 / max(u.temporal.y, 1e-3) - 1.0);
    let disocc_atten = 1.0 / (1.0 + 3.5 * disocc_boost * depth_disocc);
    let cap = mix(rest_cap, min(motion_cap, rest_cap), clamp(motion_px, 0.0, 1.0)) * disocc_atten;
    var prior = select(min(history.a, cap), 0.1 * per_frame, fresh);

    let marked = tsr_read_reactive(sample_pos_in, max_px);
    if marked > 1e-4 {
        let keep = (1.0 - marked) * (1.0 - u.temporal.y);
        let reactive_cap = per_frame * keep / max(1.0 - keep, 1e-3);
        prior = min(prior, reactive_cap);
    }

    let rejected = select(
        max(max(clamp(2.0 * clip_shift, 0.0, 1.0), marked), clamp(disocc_boost * depth_disocc, 0.0, 1.0)),
        1.0,
        fresh,
    );
    let unsettled = select(0.0, max(clamp(motion_px, 0.0, 1.0), rejected), active_change);
    let fill = unsettled * max(per_frame - weight_sum, 0.0);
    let weight_in = weight_sum + fill;

    let clipped_rgb = sanitize_hdr(ycocg_to_rgb(clipped));
    var prior_rgb = clipped_rgb;
    var current: vec3<f32>;
    if fresh || fill > 1e-6 || weight_in <= 1e-6 {
        let spatial_raw = tsr_catmull_rom(color_tex, sample_pos_in * u.render_size.zw, u.render_size).rgb;
        let spatial = clamp(spatial_raw, lo_rgb, hi_rgb);
        prior_rgb = select(clipped_rgb, spatial, fresh);
        current = select(spatial, (sum + spatial * fill) / max(weight_in, 1e-6), weight_in > 1e-6);
    } else {
        current = sum / weight_in;
    }

    let total = prior + weight_in;
    let share = select(1.0, weight_in / total, total > 1e-6);
    let firefly = u.extra.z;
    let w_cur = share / (1.0 + firefly * max(rgb_to_ycocg(current).x - 1.0, 0.0));
    let w_prior = (1.0 - share) / (1.0 + firefly * max(rgb_to_ycocg(prior_rgb).x - 1.0, 0.0));
    let rgb = sanitize_hdr((current * w_cur + prior_rgb * w_prior) / max(w_cur + w_prior, 1e-6));
    return vec4<f32>(rgb, min(total, TSR_MAX_HDR));
}
"#;

/// Pass 2 WGSL body (`fs_tsr_rcas`), compiled behind `fullscreen_source(None, false, ...)`:
/// reversible HDR-domain Lottes `FSR RCAS` edge-preserving sharpening + optional content-edit
/// restart backdrop crossfade.
pub(super) const TSR_RCAS_WGSL: &str = r#"
struct TsrUniforms {
    reproject: mat4x4<f32>,
    render_size: vec4<f32>,
    output_size: vec4<f32>,
    jitter_kernel: vec4<f32>,
    temporal: vec4<f32>,
    tuning: vec4<f32>,
    flags: vec4<f32>,
    motion_rect: vec4<f32>,
    extra: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: TsrUniforms;
@group(0) @binding(3) var history_tex: texture_2d<f32>;
@group(0) @binding(7) var backdrop_tex: texture_2d<f32>;

const TSR_RCAS_MAX_HDR: f32 = 65000.0;

fn rcas_sanitize(c: vec3<f32>) -> vec3<f32> {
    let non_neg = select(vec3<f32>(0.0), c, c >= vec3<f32>(0.0));
    return min(non_neg, vec3<f32>(TSR_RCAS_MAX_HDR));
}

fn rcas_compress_hdr(c: vec3<f32>) -> vec3<f32> {
    let s = rcas_sanitize(c);
    return s / (vec3<f32>(1.0) + s);
}

fn rcas_expand_hdr(c: vec3<f32>) -> vec3<f32> {
    let clamped = clamp(c, vec3<f32>(0.0), vec3<f32>(TSR_RCAS_MAX_HDR / (1.0 + TSR_RCAS_MAX_HDR)));
    return clamped / max(vec3<f32>(1.0) - clamped, vec3<f32>(1e-5));
}

fn rcas_load_blended(px: vec2<i32>, present_share: f32) -> vec3<f32> {
    let h = rcas_sanitize(textureLoad(history_tex, px, 0).rgb);
    if present_share >= 0.9999 {
        return h;
    }
    let b = rcas_sanitize(textureLoad(backdrop_tex, px, 0).rgb);
    return mix(b, h, clamp(present_share, 0.0, 1.0));
}

@fragment
fn fs_tsr_rcas(in: FsOut) -> @location(0) vec4<f32> {
    let max_px = max(vec2<i32>(u.output_size.xy) - vec2<i32>(1), vec2<i32>(0));
    let px = clamp(vec2<i32>(in.position.xy), vec2<i32>(0), max_px);
    let sharpness = clamp(u.tuning.z, 0.0, 1.0);
    let present_share = u.tuning.w;

    let c_hdr = rcas_load_blended(px, present_share);
    if sharpness <= 0.0 {
        return vec4<f32>(c_hdr, 1.0);
    }

    let n_hdr = rcas_load_blended(clamp(px + vec2<i32>(0, -1), vec2<i32>(0), max_px), present_share);
    let s_hdr = rcas_load_blended(clamp(px + vec2<i32>(0,  1), vec2<i32>(0), max_px), present_share);
    let w_hdr = rcas_load_blended(clamp(px + vec2<i32>(-1, 0), vec2<i32>(0), max_px), present_share);
    let e_hdr = rcas_load_blended(clamp(px + vec2<i32>( 1, 0), vec2<i32>(0), max_px), present_share);

    let lo_hdr = min(min(min(n_hdr, s_hdr), min(w_hdr, e_hdr)), c_hdr);
    let hi_hdr = max(max(max(n_hdr, s_hdr), max(w_hdr, e_hdr)), c_hdr);

    // Reversible [0, 1) compression so Lottes anti-ringing RCAS handles arbitrarily bright HDR
    // specular glints and emissive highlights without ringing or overshoot.
    let c = rcas_compress_hdr(c_hdr);
    let n = rcas_compress_hdr(n_hdr);
    let s = rcas_compress_hdr(s_hdr);
    let w_px = rcas_compress_hdr(w_hdr);
    let e = rcas_compress_hdr(e_hdr);

    let mn4 = min(min(n, s), min(w_px, e));
    let mx4 = max(max(n, s), max(w_px, e));
    let mn5 = min(mn4, c);
    let mx5 = max(mx4, c);

    let hit_min = mn5 / max(4.0 * mx4, vec3<f32>(1e-5));
    let hit_max = (vec3<f32>(1.0) - mx5) / max(4.0 * (vec3<f32>(1.0) - mn4), vec3<f32>(1e-5));
    let lobe_rgb = min(hit_min, hit_max);
    let lobe_limit = max(lobe_rgb.r, max(lobe_rgb.g, lobe_rgb.b));
    let user_lobe = sharpness * 0.185;
    let w = -clamp(min(user_lobe, lobe_limit), 0.0, 0.185);

    let rcas_tm = clamp((c + w * (n + s + w_px + e)) / max(1.0 + 4.0 * w, 0.2), mn5, mx5);
    let out_hdr = clamp(rcas_expand_hdr(rcas_tm), lo_hdr, hi_hdr);
    return vec4<f32>(rcas_sanitize(out_hdr), 1.0);
}
"#;

/// All standalone WGSL translation units of [`super::TsrStage`] for multi-backend (`MSL`,
/// `SPIR-V`, `HLSL`) validation tests.
#[cfg(test)]
pub(crate) fn tsr_wgsl_sources() -> Vec<(&'static str, String)> {
    use super::stage::fullscreen_source;
    vec![
        (
            "post/tsr_accumulate_1x",
            fullscreen_source(Some(false), false, TSR_ACCUMULATE_WGSL),
        ),
        (
            "post/tsr_accumulate_msaa",
            fullscreen_source(Some(true), false, TSR_ACCUMULATE_WGSL),
        ),
        (
            "post/tsr_rcas",
            fullscreen_source(None, false, TSR_RCAS_WGSL),
        ),
    ]
}
