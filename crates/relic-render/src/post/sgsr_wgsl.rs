//! Portable WGSL shaders for Relic's single-pass directional edge-aware spatial upscaler
//! (`SGSR 1`-style 12-tap structure-tensor Lanczos2) fused with anti-ringing contrast-adaptive
//! sharpening (`FSR RCAS`).
//!
//! Requires only [`wgpu::Features::empty()`] and [`wgpu::Limits::downlevel_defaults()`]:
//! - `4`-tap smooth-quad early-out on flat / low-contrast tiles (skipping outer fetches and RCAS
//!   on smooth gradients),
//! - `12` exact integer `textureLoad` taps + SFU-lean quadratic metric-tensor directional Lanczos2
//!   (`1` `inverseSqrt`, `0` `sqrt`, `0` trig) + zero-extra-tap fused `RCAS` on edge/detail pixels,
//! - `5` taps for native-resolution `RCAS`, `1` tap for exact native pass-through, and zero
//!   history or velocity buffers.

/// Core WGSL helper functions shared by [`SpatialUpscalePass`](super::SpatialUpscalePass) (`D2`,
/// `D2Array`, and `VK_KHR_multiview`) and `StereoCompositePass`.
pub(crate) const SGSR_RCAS_COMMON_WGSL: &str = r#"
// Smooth-quad contrast gate in perceptual luma [0, 1]: tiles flatter than this skip the 8 outer
// taps, directional structure tensor, and RCAS noise amplification.
const SGSR_FLAT_CONTRAST_GATE: f32 = 0.025;

fn sgsr_linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    let v = max(c, vec3<f32>(0.0));
    let lo = v * 12.92;
    let hi = 1.055 * pow(v, vec3<f32>(1.0 / 2.4)) - 0.055;
    return select(lo, hi, v > vec3<f32>(0.0031308));
}

// SFU-free perceptual luma on linear RGB [0, 1]: `y * (2 - y)` is strictly monotonic on [0, 1]
// with slope `2.0` in shadows (matching gamma-2 perceptual edge sensitivity) in 1 FMA and 0 `sqrt`.
fn sgsr_perceptual_luma(c: vec3<f32>) -> f32 {
    let y = clamp(dot(c, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.0, 1.0);
    return y * (2.0 - y);
}

// Timothy Lottes' anti-ringing Robust Contrast-Adaptive Sharpening (FSR RCAS) on a 5-tap cross
// `{c, n, s, w_px, e}` in linear [0, 1]. `sharpness == 0.0` is an exact mathematical identity.
fn sgsr_rcas_apply(
    c: vec3<f32>,
    n: vec3<f32>,
    s: vec3<f32>,
    w_px: vec3<f32>,
    e: vec3<f32>,
    sharpness: f32,
) -> vec3<f32> {
    if sharpness <= 0.0 {
        return c;
    }
    let mn4 = min(min(n, s), min(w_px, e));
    let mx4 = max(max(n, s), max(w_px, e));
    let mn5 = min(mn4, c);
    let mx5 = max(mx4, c);

    // Per-channel Lottes FSR 1 RCAS anti-ringing limit: evaluates `mn5 / (4 * mx4)` and
    // `(1 - mx5) / (4 * (1 - mn4))` per RGB channel first, taking `max3` across active channels so
    // a dark inactive channel (e.g. `B = 0` on saturated red/gold) does not zero out sharpening,
    // while attenuating `w -> 0` at maximum-contrast `[0 | 1]` edges.
    let hit_min = mn5 / max(4.0 * mx4, vec3<f32>(1e-5));
    let hit_max = (vec3<f32>(1.0) - mx5) / max(4.0 * (vec3<f32>(1.0) - mn4), vec3<f32>(1e-5));
    let lobe_rgb = min(hit_min, hit_max);
    let lobe_limit = max(lobe_rgb.r, max(lobe_rgb.g, lobe_rgb.b));
    let user_lobe = clamp(sharpness, 0.0, 1.0) * 0.185;
    let w = -clamp(min(user_lobe, lobe_limit), 0.0, 0.185);

    let rcas = (c + w * (n + s + w_px + e)) / max(1.0 + 4.0 * w, 0.2);
    return clamp(rcas, vec3<f32>(0.0), vec3<f32>(1.0));
}

// Fast C^2 polynomial windowed Lanczos2 approximation on squared distance `d2` in [0, 4):
// exact `1.0` at `d2 = 0`, exact `0.0` zero-crossing at `d2 = 1`, negative sharpening lobe on
// `(1, 4)` scaled by `neg_lobe`, and smooth C^2 cutoff at `d2 = 4` (4 multiplies, zero trig).
fn sgsr_lanczos2(d2: f32, neg_lobe: f32) -> f32 {
    if d2 >= 4.0 {
        return 0.0;
    }
    let win = 1.0 - 0.25 * d2;
    let win3 = win * win * win;
    let lobe = 1.0 - d2;
    return select(neg_lobe, 1.0, lobe >= 0.0) * lobe * win3;
}

// Accumulates the double-angle 2D structure tensor `(gx^2 - gy^2, 2*gx*gy, gx^2 + gy^2)` for one
// 5-tap von Neumann cross so opposite gradients on both sides of 1px thin wires/ridges reinforce.
fn sgsr_cross_tensor(l_up: f32, l_left: f32, l_right: f32, l_down: f32, w: f32) -> vec3<f32> {
    let gx = l_right - l_left;
    let gy = l_down - l_up;
    let gx2 = gx * gx;
    let gy2 = gy * gy;
    return vec3<f32>(gx2 - gy2, 2.0 * gx * gy, gx2 + gy2) * w;
}

// Core 12-tap SGSR 1 directional reconstruction + fused zero-extra-tap anti-ringing RCAS over the
// pre-fetched 12-tap cross neighborhood `{b, c, e, f, g, h, i, j, k, l, n, o}` and pre-evaluated
// inner lumas `{lf, lg, lj, lk}` around `frac`.
fn sgsr_eval_12tap(
    frac: vec2<f32>,
    sharpness: f32,
    lf: f32,
    lg: f32,
    lj: f32,
    lk: f32,
    b: vec4<f32>,
    c: vec4<f32>,
    e: vec4<f32>,
    f: vec4<f32>,
    g: vec4<f32>,
    h: vec4<f32>,
    i: vec4<f32>,
    j: vec4<f32>,
    k: vec4<f32>,
    l: vec4<f32>,
    n: vec4<f32>,
    o: vec4<f32>,
) -> vec4<f32> {
    let lb = sgsr_perceptual_luma(b.rgb);
    let lc = sgsr_perceptual_luma(c.rgb);
    let le = sgsr_perceptual_luma(e.rgb);
    let lh = sgsr_perceptual_luma(h.rgb);
    let li = sgsr_perceptual_luma(i.rgb);
    let ll = sgsr_perceptual_luma(l.rgb);
    let ln = sgsr_perceptual_luma(n.rgb);
    let lo = sgsr_perceptual_luma(o.rgb);

    let wx0 = 1.0 - frac.x;
    let wy0 = 1.0 - frac.y;
    let wf_b = wx0 * wy0;
    let wg_b = frac.x * wy0;
    let wj_b = wx0 * frac.y;
    let wk_b = frac.x * frac.y;

    let tensor = sgsr_cross_tensor(lb, le, lg, lj, wf_b)
        + sgsr_cross_tensor(lc, lf, lh, lk, wg_b)
        + sgsr_cross_tensor(lf, li, lk, ln, wj_b)
        + sgsr_cross_tensor(lg, lj, ll, lo, wk_b);

    let mag2 = tensor.x * tensor.x + tensor.y * tensor.y;
    let energy = tensor.z;

    // Directly form the rotated anisotropic quadratic metric `d2(dx, dy) = m_xx*dx^2 + m_xy*dx*dy + m_yy*dy^2`
    // from `(cos 2t, sin 2t) = tensor.xy * inverseSqrt(mag2)` using a single `inverseSqrt` and 0 `sqrt`s!
    var c2 = 1.0;
    var s2 = 0.0;
    var anisotropy = 0.0;
    if mag2 > 1e-12 && energy > 1e-7 {
        let inv_mag = inverseSqrt(mag2);
        let mag = mag2 * inv_mag;
        c2 = tensor.x * inv_mag;
        s2 = tensor.y * inv_mag;
        let coherence = clamp(mag / energy, 0.0, 1.0);
        let contrast_gate = smoothstep(0.000225, 0.0144, energy);
        anisotropy = coherence * contrast_gate;
    }

    let scale_along = 1.0 / (1.0 + 0.65 * anisotropy);
    let scale_across = 1.0 + 0.35 * anisotropy;
    let sa2 = scale_along * scale_along;
    let sc2 = scale_across * scale_across;
    let avg_s2 = 0.5 * (sa2 + sc2);
    let diff_s2 = 0.5 * (sc2 - sa2);
    let m_xx = avg_s2 + diff_s2 * c2;
    let m_yy = avg_s2 - diff_s2 * c2;
    let m_xy = 2.0 * diff_s2 * s2;

    // Precompute axis terms `m_xx * dx^2` and `m_yy * dy^2` across the 4 grid columns/rows so
    // each of the 12 taps reduces to a single FMA (`mx_k + my_r + m_xy * dx * dy`).
    let dx_m1 = -1.0 - frac.x;
    let dx_0 = -frac.x;
    let dx_1 = 1.0 - frac.x;
    let dx_2 = 2.0 - frac.x;
    let dy_m1 = -1.0 - frac.y;
    let dy_0 = -frac.y;
    let dy_1 = 1.0 - frac.y;
    let dy_2 = 2.0 - frac.y;

    let mx_m1 = m_xx * dx_m1 * dx_m1;
    let mx_0 = m_xx * dx_0 * dx_0;
    let mx_1 = m_xx * dx_1 * dx_1;
    let mx_2 = m_xx * dx_2 * dx_2;
    let my_m1 = m_yy * dy_m1 * dy_m1;
    let my_0 = m_yy * dy_0 * dy_0;
    let my_1 = m_yy * dy_1 * dy_1;
    let my_2 = m_yy * dy_2 * dy_2;

    let neg_lobe = 0.85 + 0.25 * clamp(sharpness, 0.0, 1.0);
    let wb = sgsr_lanczos2(mx_0 + my_m1 + m_xy * dx_0 * dy_m1, neg_lobe);
    let wc = sgsr_lanczos2(mx_1 + my_m1 + m_xy * dx_1 * dy_m1, neg_lobe);
    let we = sgsr_lanczos2(mx_m1 + my_0 + m_xy * dx_m1 * dy_0, neg_lobe);
    let wf = sgsr_lanczos2(mx_0 + my_0 + m_xy * dx_0 * dy_0, neg_lobe);
    let wg = sgsr_lanczos2(mx_1 + my_0 + m_xy * dx_1 * dy_0, neg_lobe);
    let wh = sgsr_lanczos2(mx_2 + my_0 + m_xy * dx_2 * dy_0, neg_lobe);
    let wi = sgsr_lanczos2(mx_m1 + my_1 + m_xy * dx_m1 * dy_1, neg_lobe);
    let wj = sgsr_lanczos2(mx_0 + my_1 + m_xy * dx_0 * dy_1, neg_lobe);
    let wk = sgsr_lanczos2(mx_1 + my_1 + m_xy * dx_1 * dy_1, neg_lobe);
    let wl = sgsr_lanczos2(mx_2 + my_1 + m_xy * dx_2 * dy_1, neg_lobe);
    let wn = sgsr_lanczos2(mx_0 + my_2 + m_xy * dx_0 * dy_2, neg_lobe);
    let wo = sgsr_lanczos2(mx_1 + my_2 + m_xy * dx_1 * dy_2, neg_lobe);

    let w_sum = wb + wc + we + wf + wg + wh + wi + wj + wk + wl + wn + wo;
    let bilin_rgb = f.rgb * wf_b + g.rgb * wg_b + j.rgb * wj_b + k.rgb * wk_b;
    let bilin_a = f.a * wf_b + g.a * wg_b + j.a * wj_b + k.a * wk_b;

    let min4 = min(min(f.rgb, g.rgb), min(j.rgb, k.rgb));
    let max4 = max(max(f.rgb, g.rgb), max(j.rgb, k.rgb));

    var rgb = bilin_rgb;
    if abs(w_sum) > 1e-5 {
        let accum = b.rgb * wb + c.rgb * wc
            + e.rgb * we + f.rgb * wf + g.rgb * wg + h.rgb * wh
            + i.rgb * wi + j.rgb * wj + k.rgb * wk + l.rgb * wl
            + n.rgb * wn + o.rgb * wo;
        rgb = clamp(accum / w_sum, min4, max4);
    }

    if sharpness > 0.0 {
        let n_sub = mix(mix(b.rgb, c.rgb, frac.x), mix(f.rgb, g.rgb, frac.x), frac.y);
        let s_sub = mix(mix(f.rgb, g.rgb, frac.x), mix(n.rgb, o.rgb, frac.x), frac.y);
        let w_sub = mix(mix(e.rgb, f.rgb, frac.x), mix(i.rgb, j.rgb, frac.x), frac.y);
        let e_sub = mix(mix(g.rgb, h.rgb, frac.x), mix(k.rgb, l.rgb, frac.x), frac.y);
        rgb = clamp(sgsr_rcas_apply(rgb, n_sub, s_sub, w_sub, e_sub, sharpness), min4, max4);
    }

    return vec4<f32>(clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0)), clamp(bilin_a, 0.0, 1.0));
}

// Samples a 2D texture using `filter_mode` (`0` = None/Native, `1` = Bilinear, `2` = SpatialEdge)
// and `sharpness` (`0.0..=1.0`) over active source sub-extent `src_size` (`>= 1`).
fn sgsr_sample_2d(
    tex: texture_2d<f32>,
    uv: vec2<f32>,
    src_size: vec2<f32>,
    filter_mode: u32,
    sharpness: f32,
) -> vec4<f32> {
    let max_px = max(vec2<i32>(src_size) - vec2<i32>(1), vec2<i32>(0));
    let p = uv * src_size - vec2<f32>(0.5);
    let base = vec2<i32>(floor(p));
    let frac = clamp(p - vec2<f32>(base), vec2<f32>(0.0), vec2<f32>(1.0));

    let f = textureLoad(tex, clamp(base, vec2<i32>(0), max_px), 0);
    let g = textureLoad(tex, clamp(base + vec2<i32>(1, 0), vec2<i32>(0), max_px), 0);
    let j = textureLoad(tex, clamp(base + vec2<i32>(0, 1), vec2<i32>(0), max_px), 0);
    let k = textureLoad(tex, clamp(base + vec2<i32>(1, 1), vec2<i32>(0), max_px), 0);
    let bilin = mix(mix(f, g, frac.x), mix(j, k, frac.x), frac.y);

    if filter_mode < 2u && sharpness <= 0.0 {
        return clamp(bilin, vec4<f32>(0.0), vec4<f32>(1.0));
    }

    let lf = sgsr_perceptual_luma(f.rgb);
    let lg = sgsr_perceptual_luma(g.rgb);
    let lj = sgsr_perceptual_luma(j.rgb);
    let lk = sgsr_perceptual_luma(k.rgb);
    let quad_contrast = max(max(lf, lg), max(lj, lk)) - min(min(lf, lg), min(lj, lk));
    if quad_contrast < SGSR_FLAT_CONTRAST_GATE {
        return clamp(bilin, vec4<f32>(0.0), vec4<f32>(1.0));
    }

    if filter_mode < 2u {
        let b = textureLoad(tex, clamp(base + vec2<i32>(0, -1), vec2<i32>(0), max_px), 0).rgb;
        let c = textureLoad(tex, clamp(base + vec2<i32>(1, -1), vec2<i32>(0), max_px), 0).rgb;
        let e = textureLoad(tex, clamp(base + vec2<i32>(-1, 0), vec2<i32>(0), max_px), 0).rgb;
        let h = textureLoad(tex, clamp(base + vec2<i32>(2, 0), vec2<i32>(0), max_px), 0).rgb;
        let i = textureLoad(tex, clamp(base + vec2<i32>(-1, 1), vec2<i32>(0), max_px), 0).rgb;
        let l = textureLoad(tex, clamp(base + vec2<i32>(2, 1), vec2<i32>(0), max_px), 0).rgb;
        let n = textureLoad(tex, clamp(base + vec2<i32>(0, 2), vec2<i32>(0), max_px), 0).rgb;
        let o = textureLoad(tex, clamp(base + vec2<i32>(1, 2), vec2<i32>(0), max_px), 0).rgb;
        let min4 = min(min(f.rgb, g.rgb), min(j.rgb, k.rgb));
        let max4 = max(max(f.rgb, g.rgb), max(j.rgb, k.rgb));
        let n_sub = mix(mix(b, c, frac.x), mix(f.rgb, g.rgb, frac.x), frac.y);
        let s_sub = mix(mix(f.rgb, g.rgb, frac.x), mix(n, o, frac.x), frac.y);
        let w_sub = mix(mix(e, f.rgb, frac.x), mix(i, j.rgb, frac.x), frac.y);
        let e_sub = mix(mix(g.rgb, h, frac.x), mix(k.rgb, l, frac.x), frac.y);
        let sharp_rgb = clamp(
            sgsr_rcas_apply(bilin.rgb, n_sub, s_sub, w_sub, e_sub, sharpness),
            min4,
            max4,
        );
        return vec4<f32>(clamp(sharp_rgb, vec3<f32>(0.0), vec3<f32>(1.0)), clamp(bilin.a, 0.0, 1.0));
    }

    let b = textureLoad(tex, clamp(base + vec2<i32>(0, -1), vec2<i32>(0), max_px), 0);
    let c = textureLoad(tex, clamp(base + vec2<i32>(1, -1), vec2<i32>(0), max_px), 0);
    let e = textureLoad(tex, clamp(base + vec2<i32>(-1, 0), vec2<i32>(0), max_px), 0);
    let h = textureLoad(tex, clamp(base + vec2<i32>(2, 0), vec2<i32>(0), max_px), 0);
    let i = textureLoad(tex, clamp(base + vec2<i32>(-1, 1), vec2<i32>(0), max_px), 0);
    let l = textureLoad(tex, clamp(base + vec2<i32>(2, 1), vec2<i32>(0), max_px), 0);
    let n = textureLoad(tex, clamp(base + vec2<i32>(0, 2), vec2<i32>(0), max_px), 0);
    let o = textureLoad(tex, clamp(base + vec2<i32>(1, 2), vec2<i32>(0), max_px), 0);
    return sgsr_eval_12tap(frac, sharpness, lf, lg, lj, lk, b, c, e, f, g, h, i, j, k, l, n, o);
}
"#;

/// Uniform header + 2D fragment entry point (`fs_sgsr_rcas`) compiled behind `FULLSCREEN_VS_WGSL`.
pub(super) const SGSR_RCAS_2D_BODY_WGSL: &str = r#"
struct SgsrUniforms {
    // `[src_w, src_h, dst_w, dst_h]`
    src_dst: vec4<f32>,
    // `[1 / src_w, 1 / src_h, 1 / dst_w, 1 / dst_h]`
    inv_sizes: vec4<f32>,
    // `[filter_mode, sharpness, flags (bit 0 = same_size, bit 1 = encode_srgb), layer_index]`
    params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: SgsrUniforms;
@group(0) @binding(1) var src_tex: texture_2d<f32>;

@fragment
fn fs_sgsr_rcas(in: FsOut) -> @location(0) vec4<f32> {
    let filter_mode = u32(round(u.params.x));
    let sharpness = clamp(u.params.y, 0.0, 1.0);
    let flags = u32(round(u.params.z));
    let same_size = (flags & 1u) != 0u;
    let encode_srgb = (flags & 2u) != 0u;

    var out_c: vec4<f32>;
    if same_size {
        let max_px = max(vec2<i32>(u.src_dst.xy) - vec2<i32>(1), vec2<i32>(0));
        let px = clamp(vec2<i32>(in.position.xy), vec2<i32>(0), max_px);
        let center = textureLoad(src_tex, px, 0);
        if sharpness <= 0.0 {
            out_c = center;
        } else {
            let n = textureLoad(src_tex, clamp(px + vec2<i32>(0, -1), vec2<i32>(0), max_px), 0).rgb;
            let s = textureLoad(src_tex, clamp(px + vec2<i32>(0, 1), vec2<i32>(0), max_px), 0).rgb;
            let w_px = textureLoad(src_tex, clamp(px + vec2<i32>(-1, 0), vec2<i32>(0), max_px), 0).rgb;
            let e = textureLoad(src_tex, clamp(px + vec2<i32>(1, 0), vec2<i32>(0), max_px), 0).rgb;
            out_c = vec4<f32>(sgsr_rcas_apply(center.rgb, n, s, w_px, e, sharpness), center.a);
        }
    } else {
        let uv = in.position.xy * u.inv_sizes.zw;
        out_c = sgsr_sample_2d(src_tex, uv, u.src_dst.xy, filter_mode, sharpness);
    }

    if encode_srgb {
        out_c = vec4<f32>(sgsr_linear_to_srgb(out_c.rgb), out_c.a);
    }
    return out_c;
}
"#;

/// Shared `D2Array` helper body for stereoscopic VR (`2`-layer `texture_2d_array<f32>`).
pub(super) const SGSR_RCAS_ARRAY_HELPER_WGSL: &str = r#"
struct SgsrUniforms {
    src_dst: vec4<f32>,
    inv_sizes: vec4<f32>,
    params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: SgsrUniforms;
@group(0) @binding(1) var src_arr: texture_2d_array<f32>;

fn sgsr_eval_array_layer(frag_xy: vec2<f32>, layer: i32) -> vec4<f32> {
    let filter_mode = u32(round(u.params.x));
    let sharpness = clamp(u.params.y, 0.0, 1.0);
    let flags = u32(round(u.params.z));
    let same_size = (flags & 1u) != 0u;
    let encode_srgb = (flags & 2u) != 0u;
    let max_px = max(vec2<i32>(u.src_dst.xy) - vec2<i32>(1), vec2<i32>(0));

    var out_c: vec4<f32>;
    if same_size {
        let px = clamp(vec2<i32>(frag_xy), vec2<i32>(0), max_px);
        let center = textureLoad(src_arr, px, layer, 0);
        if sharpness <= 0.0 {
            out_c = center;
        } else {
            let n = textureLoad(src_arr, clamp(px + vec2<i32>(0, -1), vec2<i32>(0), max_px), layer, 0).rgb;
            let s = textureLoad(src_arr, clamp(px + vec2<i32>(0, 1), vec2<i32>(0), max_px), layer, 0).rgb;
            let w_px = textureLoad(src_arr, clamp(px + vec2<i32>(-1, 0), vec2<i32>(0), max_px), layer, 0).rgb;
            let e = textureLoad(src_arr, clamp(px + vec2<i32>(1, 0), vec2<i32>(0), max_px), layer, 0).rgb;
            out_c = vec4<f32>(sgsr_rcas_apply(center.rgb, n, s, w_px, e, sharpness), center.a);
        }
    } else {
        let uv = frag_xy * u.inv_sizes.zw;
        let p = uv * u.src_dst.xy - vec2<f32>(0.5);
        let base = vec2<i32>(floor(p));
        let frac = clamp(p - vec2<f32>(base), vec2<f32>(0.0), vec2<f32>(1.0));

        let f = textureLoad(src_arr, clamp(base, vec2<i32>(0), max_px), layer, 0);
        let g = textureLoad(src_arr, clamp(base + vec2<i32>(1, 0), vec2<i32>(0), max_px), layer, 0);
        let j = textureLoad(src_arr, clamp(base + vec2<i32>(0, 1), vec2<i32>(0), max_px), layer, 0);
        let k = textureLoad(src_arr, clamp(base + vec2<i32>(1, 1), vec2<i32>(0), max_px), layer, 0);
        let bilin = mix(mix(f, g, frac.x), mix(j, k, frac.x), frac.y);

        let lf = sgsr_perceptual_luma(f.rgb);
        let lg = sgsr_perceptual_luma(g.rgb);
        let lj = sgsr_perceptual_luma(j.rgb);
        let lk = sgsr_perceptual_luma(k.rgb);
        let quad_contrast = max(max(lf, lg), max(lj, lk)) - min(min(lf, lg), min(lj, lk));

        if (filter_mode < 2u && sharpness <= 0.0) || quad_contrast < SGSR_FLAT_CONTRAST_GATE {
            out_c = clamp(bilin, vec4<f32>(0.0), vec4<f32>(1.0));
        } else if filter_mode < 2u {
            let b = textureLoad(src_arr, clamp(base + vec2<i32>(0, -1), vec2<i32>(0), max_px), layer, 0).rgb;
            let c = textureLoad(src_arr, clamp(base + vec2<i32>(1, -1), vec2<i32>(0), max_px), layer, 0).rgb;
            let e = textureLoad(src_arr, clamp(base + vec2<i32>(-1, 0), vec2<i32>(0), max_px), layer, 0).rgb;
            let h = textureLoad(src_arr, clamp(base + vec2<i32>(2, 0), vec2<i32>(0), max_px), layer, 0).rgb;
            let i = textureLoad(src_arr, clamp(base + vec2<i32>(-1, 1), vec2<i32>(0), max_px), layer, 0).rgb;
            let l = textureLoad(src_arr, clamp(base + vec2<i32>(2, 1), vec2<i32>(0), max_px), layer, 0).rgb;
            let n = textureLoad(src_arr, clamp(base + vec2<i32>(0, 2), vec2<i32>(0), max_px), layer, 0).rgb;
            let o = textureLoad(src_arr, clamp(base + vec2<i32>(1, 2), vec2<i32>(0), max_px), layer, 0).rgb;
            let min4 = min(min(f.rgb, g.rgb), min(j.rgb, k.rgb));
            let max4 = max(max(f.rgb, g.rgb), max(j.rgb, k.rgb));
            let n_sub = mix(mix(b, c, frac.x), mix(f.rgb, g.rgb, frac.x), frac.y);
            let s_sub = mix(mix(f.rgb, g.rgb, frac.x), mix(n, o, frac.x), frac.y);
            let w_sub = mix(mix(e, f.rgb, frac.x), mix(i, j.rgb, frac.x), frac.y);
            let e_sub = mix(mix(g.rgb, h, frac.x), mix(k.rgb, l, frac.x), frac.y);
            let sharp_rgb = clamp(
                sgsr_rcas_apply(bilin.rgb, n_sub, s_sub, w_sub, e_sub, sharpness),
                min4,
                max4,
            );
            out_c = vec4<f32>(clamp(sharp_rgb, vec3<f32>(0.0), vec3<f32>(1.0)), clamp(bilin.a, 0.0, 1.0));
        } else {
            let b = textureLoad(src_arr, clamp(base + vec2<i32>(0, -1), vec2<i32>(0), max_px), layer, 0);
            let c = textureLoad(src_arr, clamp(base + vec2<i32>(1, -1), vec2<i32>(0), max_px), layer, 0);
            let e = textureLoad(src_arr, clamp(base + vec2<i32>(-1, 0), vec2<i32>(0), max_px), layer, 0);
            let h = textureLoad(src_arr, clamp(base + vec2<i32>(2, 0), vec2<i32>(0), max_px), layer, 0);
            let i = textureLoad(src_arr, clamp(base + vec2<i32>(-1, 1), vec2<i32>(0), max_px), layer, 0);
            let l = textureLoad(src_arr, clamp(base + vec2<i32>(2, 1), vec2<i32>(0), max_px), layer, 0);
            let n = textureLoad(src_arr, clamp(base + vec2<i32>(0, 2), vec2<i32>(0), max_px), layer, 0);
            let o = textureLoad(src_arr, clamp(base + vec2<i32>(1, 2), vec2<i32>(0), max_px), layer, 0);
            out_c = sgsr_eval_12tap(frac, sharpness, lf, lg, lj, lk, b, c, e, f, g, h, i, j, k, l, n, o);
        }
    }

    if encode_srgb {
        out_c = vec4<f32>(sgsr_linear_to_srgb(out_c.rgb), out_c.a);
    }
    return out_c;
}
"#;

/// Portable (`Features::empty()`) per-layer fragment entry point over a `2`-layer `D2Array`.
pub(super) const SGSR_RCAS_ARRAY_SLICE_ENTRY_WGSL: &str = r#"
@fragment
fn fs_sgsr_rcas_slice(in: FsOut) -> @location(0) vec4<f32> {
    let layer = clamp(i32(round(u.params.w)), 0, 1);
    return sgsr_eval_array_layer(in.position.xy, layer);
}
"#;

/// Single-pass `VK_KHR_multiview` (`@builtin(view_index)`) fragment entry point upscaling both
/// stereo eye layers simultaneously in one render pass.
#[cfg(feature = "xr")]
pub(super) const SGSR_RCAS_MULTIVIEW_ENTRY_WGSL: &str = r#"
@fragment
fn fs_sgsr_rcas_multiview(
    in: FsOut,
    @builtin(view_index) view_idx: u32,
) -> @location(0) vec4<f32> {
    return sgsr_eval_array_layer(in.position.xy, i32(view_idx & 1u));
}
"#;
