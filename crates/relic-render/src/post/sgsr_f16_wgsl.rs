//! Half-precision (`enable f16;`) WGSL shaders for [`SpatialUpscalePass`](super::SpatialUpscalePass)
//! (`wgpu::Features::SHADER_F16`).
//!
//! Holds the 4 inner taps `{f, g, j, k}` in `vec4<f16>` and the 8 outer taps
//! `{b, c, e, h, i, l, n, o}` in `vec3<f16>` (cutting live tap VGPRs by nearly 60% vs
//! `12 × vec4<f32>`), runs Lanczos2 weights, 12-tap color accumulation, and Lottes `FSR RCAS` in
//! `f16`, and keeps UVs plus the 4th-power scalar structure-tensor metric (`mag2 > 1e-12`) in
//! `f32` so fine-detail edge orientation never underflows `f16`.

pub(super) const SGSR_RCAS_COMMON_F16_WGSL: &str = r#"
const SGSR_FLAT_CONTRAST_GATE_H: f16 = 0.025h;

fn sgsr_linear_to_srgb_h(c: vec3<f16>) -> vec3<f32> {
    let v = max(vec3<f32>(c), vec3<f32>(0.0));
    let lo = v * 12.92;
    let hi = 1.055 * pow(v, vec3<f32>(1.0 / 2.4)) - 0.055;
    return select(lo, hi, v > vec3<f32>(0.0031308));
}

fn sgsr_perceptual_luma_h(c: vec3<f16>) -> f16 {
    let y = clamp(dot(c, vec3<f16>(0.2126h, 0.7152h, 0.0722h)), 0.0h, 1.0h);
    return y * (2.0h - y);
}

fn sgsr_rcas_apply_h(
    c: vec3<f16>,
    n: vec3<f16>,
    s: vec3<f16>,
    w_px: vec3<f16>,
    e: vec3<f16>,
    sharpness: f16,
) -> vec3<f16> {
    if sharpness <= 0.0h {
        return c;
    }
    let mn4 = min(min(n, s), min(w_px, e));
    let mx4 = max(max(n, s), max(w_px, e));
    let mn5 = min(mn4, c);
    let mx5 = max(mx4, c);

    let hit_min = mn5 / max(4.0h * mx4, vec3<f16>(1e-4h));
    let hit_max = (vec3<f16>(1.0h) - mx5) / max(4.0h * (vec3<f16>(1.0h) - mn4), vec3<f16>(1e-4h));
    let lobe_rgb = min(hit_min, hit_max);
    let lobe_limit = max(lobe_rgb.r, max(lobe_rgb.g, lobe_rgb.b));
    let user_lobe = clamp(sharpness, 0.0h, 1.0h) * 0.185h;
    let w = -clamp(min(user_lobe, lobe_limit), 0.0h, 0.185h);

    let rcas = (c + w * (n + s + w_px + e)) / max(1.0h + 4.0h * w, 0.2h);
    return clamp(rcas, vec3<f16>(0.0h), vec3<f16>(1.0h));
}

fn sgsr_lanczos2_h(d2: f16, neg_lobe: f16) -> f16 {
    if d2 >= 4.0h {
        return 0.0h;
    }
    let win = 1.0h - 0.25h * d2;
    let win3 = win * win * win;
    let lobe = 1.0h - d2;
    return select(neg_lobe, 1.0h, lobe >= 0.0h) * lobe * win3;
}

fn sgsr_cross_tensor_f32(l_up: f16, l_left: f16, l_right: f16, l_down: f16, w: f32) -> vec3<f32> {
    let gx = f32(l_right - l_left);
    let gy = f32(l_down - l_up);
    let gx2 = gx * gx;
    let gy2 = gy * gy;
    return vec3<f32>(gx2 - gy2, 2.0 * gx * gy, gx2 + gy2) * w;
}

fn sgsr_eval_12tap_h(
    frac: vec2<f32>,
    sharpness: f16,
    lf: f16,
    lg: f16,
    lj: f16,
    lk: f16,
    b: vec3<f16>,
    c: vec3<f16>,
    e: vec3<f16>,
    f: vec4<f16>,
    g: vec4<f16>,
    h: vec3<f16>,
    i: vec3<f16>,
    j: vec4<f16>,
    k: vec4<f16>,
    l: vec3<f16>,
    n: vec3<f16>,
    o: vec3<f16>,
) -> vec4<f16> {
    let lb = sgsr_perceptual_luma_h(b);
    let lc = sgsr_perceptual_luma_h(c);
    let le = sgsr_perceptual_luma_h(e);
    let lh = sgsr_perceptual_luma_h(h);
    let li = sgsr_perceptual_luma_h(i);
    let ll = sgsr_perceptual_luma_h(l);
    let ln = sgsr_perceptual_luma_h(n);
    let lo = sgsr_perceptual_luma_h(o);

    let wx0 = 1.0 - frac.x;
    let wy0 = 1.0 - frac.y;
    let wf_b = wx0 * wy0;
    let wg_b = frac.x * wy0;
    let wj_b = wx0 * frac.y;
    let wk_b = frac.x * frac.y;

    let tensor = sgsr_cross_tensor_f32(lb, le, lg, lj, wf_b)
        + sgsr_cross_tensor_f32(lc, lf, lh, lk, wg_b)
        + sgsr_cross_tensor_f32(lf, li, lk, ln, wj_b)
        + sgsr_cross_tensor_f32(lg, lj, ll, lo, wk_b);

    let mag2 = tensor.x * tensor.x + tensor.y * tensor.y;
    let energy = tensor.z;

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
    let m_xx = f16(avg_s2 + diff_s2 * c2);
    let m_yy = f16(avg_s2 - diff_s2 * c2);
    let m_xy = f16(2.0 * diff_s2 * s2);

    let fx_h = f16(frac.x);
    let fy_h = f16(frac.y);
    let dx_m1 = -1.0h - fx_h;
    let dx_0 = -fx_h;
    let dx_1 = 1.0h - fx_h;
    let dx_2 = 2.0h - fx_h;
    let dy_m1 = -1.0h - fy_h;
    let dy_0 = -fy_h;
    let dy_1 = 1.0h - fy_h;
    let dy_2 = 2.0h - fy_h;

    let mx_m1 = m_xx * dx_m1 * dx_m1;
    let mx_0 = m_xx * dx_0 * dx_0;
    let mx_1 = m_xx * dx_1 * dx_1;
    let mx_2 = m_xx * dx_2 * dx_2;
    let my_m1 = m_yy * dy_m1 * dy_m1;
    let my_0 = m_yy * dy_0 * dy_0;
    let my_1 = m_yy * dy_1 * dy_1;
    let my_2 = m_yy * dy_2 * dy_2;

    let neg_lobe = 0.85h + 0.25h * clamp(sharpness, 0.0h, 1.0h);
    let wb = sgsr_lanczos2_h(mx_0 + my_m1 + m_xy * dx_0 * dy_m1, neg_lobe);
    let wc = sgsr_lanczos2_h(mx_1 + my_m1 + m_xy * dx_1 * dy_m1, neg_lobe);
    let we = sgsr_lanczos2_h(mx_m1 + my_0 + m_xy * dx_m1 * dy_0, neg_lobe);
    let wf = sgsr_lanczos2_h(mx_0 + my_0 + m_xy * dx_0 * dy_0, neg_lobe);
    let wg = sgsr_lanczos2_h(mx_1 + my_0 + m_xy * dx_1 * dy_0, neg_lobe);
    let wh = sgsr_lanczos2_h(mx_2 + my_0 + m_xy * dx_2 * dy_0, neg_lobe);
    let wi = sgsr_lanczos2_h(mx_m1 + my_1 + m_xy * dx_m1 * dy_1, neg_lobe);
    let wj = sgsr_lanczos2_h(mx_0 + my_1 + m_xy * dx_0 * dy_1, neg_lobe);
    let wk = sgsr_lanczos2_h(mx_1 + my_1 + m_xy * dx_1 * dy_1, neg_lobe);
    let wl = sgsr_lanczos2_h(mx_2 + my_1 + m_xy * dx_2 * dy_1, neg_lobe);
    let wn = sgsr_lanczos2_h(mx_0 + my_2 + m_xy * dx_0 * dy_2, neg_lobe);
    let wo = sgsr_lanczos2_h(mx_1 + my_2 + m_xy * dx_1 * dy_2, neg_lobe);

    let w_sum = wb + wc + we + wf + wg + wh + wi + wj + wk + wl + wn + wo;
    let fg_x = mix(f.rgb, g.rgb, fx_h);
    let jk_x = mix(j.rgb, k.rgb, fx_h);
    let bilin_rgb = mix(fg_x, jk_x, fy_h);
    let bilin_a = mix(mix(f.a, g.a, fx_h), mix(j.a, k.a, fx_h), fy_h);

    let min4 = min(min(f.rgb, g.rgb), min(j.rgb, k.rgb));
    let max4 = max(max(f.rgb, g.rgb), max(j.rgb, k.rgb));

    var rgb = bilin_rgb;
    if abs(w_sum) > 1e-4h {
        let accum = b * wb + c * wc
            + e * we + f.rgb * wf + g.rgb * wg + h * wh
            + i * wi + j.rgb * wj + k.rgb * wk + l * wl
            + n * wn + o * wo;
        rgb = clamp(accum / w_sum, min4, max4);
    }

    if sharpness > 0.0h {
        let n_sub = mix(mix(b, c, fx_h), fg_x, fy_h);
        let s_sub = mix(fg_x, mix(n, o, fx_h), fy_h);
        let w_sub = mix(mix(e, f.rgb, fx_h), mix(i, j.rgb, fx_h), fy_h);
        let e_sub = mix(mix(g.rgb, h, fx_h), mix(k.rgb, l, fx_h), fy_h);
        rgb = clamp(sgsr_rcas_apply_h(rgb, n_sub, s_sub, w_sub, e_sub, sharpness), min4, max4);
    }

    return vec4<f16>(clamp(rgb, vec3<f16>(0.0h), vec3<f16>(1.0h)), clamp(bilin_a, 0.0h, 1.0h));
}

fn sgsr_sample_2d_h(
    tex: texture_2d<f32>,
    uv: vec2<f32>,
    src_size: vec2<f32>,
    filter_mode: u32,
    sharpness: f16,
) -> vec4<f16> {
    let max_px = max(vec2<i32>(src_size) - vec2<i32>(1), vec2<i32>(0));
    let p = uv * src_size - vec2<f32>(0.5);
    let base_f = floor(p);
    let base = vec2<i32>(base_f);
    let frac = clamp(p - base_f, vec2<f32>(0.0), vec2<f32>(1.0));
    let fx_h = f16(frac.x);
    let fy_h = f16(frac.y);

    let f = vec4<f16>(textureLoad(tex, clamp(base, vec2<i32>(0), max_px), 0));
    let g = vec4<f16>(textureLoad(tex, clamp(base + vec2<i32>(1, 0), vec2<i32>(0), max_px), 0));
    let j = vec4<f16>(textureLoad(tex, clamp(base + vec2<i32>(0, 1), vec2<i32>(0), max_px), 0));
    let k = vec4<f16>(textureLoad(tex, clamp(base + vec2<i32>(1, 1), vec2<i32>(0), max_px), 0));
    let bilin = mix(mix(f, g, fx_h), mix(j, k, fx_h), fy_h);

    if filter_mode < 2u && sharpness <= 0.0h {
        return clamp(bilin, vec4<f16>(0.0h), vec4<f16>(1.0h));
    }

    let lf = sgsr_perceptual_luma_h(f.rgb);
    let lg = sgsr_perceptual_luma_h(g.rgb);
    let lj = sgsr_perceptual_luma_h(j.rgb);
    let lk = sgsr_perceptual_luma_h(k.rgb);
    let quad_contrast = max(max(lf, lg), max(lj, lk)) - min(min(lf, lg), min(lj, lk));
    if quad_contrast < SGSR_FLAT_CONTRAST_GATE_H {
        return clamp(bilin, vec4<f16>(0.0h), vec4<f16>(1.0h));
    }

    let b = vec3<f16>(textureLoad(tex, clamp(base + vec2<i32>(0, -1), vec2<i32>(0), max_px), 0).rgb);
    let c = vec3<f16>(textureLoad(tex, clamp(base + vec2<i32>(1, -1), vec2<i32>(0), max_px), 0).rgb);
    let e = vec3<f16>(textureLoad(tex, clamp(base + vec2<i32>(-1, 0), vec2<i32>(0), max_px), 0).rgb);
    let h = vec3<f16>(textureLoad(tex, clamp(base + vec2<i32>(2, 0), vec2<i32>(0), max_px), 0).rgb);
    let i = vec3<f16>(textureLoad(tex, clamp(base + vec2<i32>(-1, 1), vec2<i32>(0), max_px), 0).rgb);
    let l = vec3<f16>(textureLoad(tex, clamp(base + vec2<i32>(2, 1), vec2<i32>(0), max_px), 0).rgb);
    let n = vec3<f16>(textureLoad(tex, clamp(base + vec2<i32>(0, 2), vec2<i32>(0), max_px), 0).rgb);
    let o = vec3<f16>(textureLoad(tex, clamp(base + vec2<i32>(1, 2), vec2<i32>(0), max_px), 0).rgb);

    if filter_mode < 2u {
        let min4 = min(min(f.rgb, g.rgb), min(j.rgb, k.rgb));
        let max4 = max(max(f.rgb, g.rgb), max(j.rgb, k.rgb));
        let fg_x = mix(f.rgb, g.rgb, fx_h);
        let n_sub = mix(mix(b, c, fx_h), fg_x, fy_h);
        let s_sub = mix(fg_x, mix(n, o, fx_h), fy_h);
        let w_sub = mix(mix(e, f.rgb, fx_h), mix(i, j.rgb, fx_h), fy_h);
        let e_sub = mix(mix(g.rgb, h, fx_h), mix(k.rgb, l, fx_h), fy_h);
        let sharp_rgb = clamp(
            sgsr_rcas_apply_h(bilin.rgb, n_sub, s_sub, w_sub, e_sub, sharpness),
            min4,
            max4,
        );
        return vec4<f16>(
            clamp(sharp_rgb, vec3<f16>(0.0h), vec3<f16>(1.0h)),
            clamp(bilin.a, 0.0h, 1.0h),
        );
    }

    return sgsr_eval_12tap_h(frac, sharpness, lf, lg, lj, lk, b, c, e, f, g, h, i, j, k, l, n, o);
}
"#;

pub(super) const SGSR_RCAS_2D_BODY_F16_WGSL: &str = r#"
struct SgsrUniforms {
    src_dst: vec4<f32>,
    inv_sizes: vec4<f32>,
    params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: SgsrUniforms;
@group(0) @binding(1) var src_tex: texture_2d<f32>;

@fragment
fn fs_sgsr_rcas(in: FsOut) -> @location(0) vec4<f32> {
    let filter_mode = u32(round(u.params.x));
    let sharpness = f16(clamp(u.params.y, 0.0, 1.0));
    let flags = u32(round(u.params.z));
    let same_size = (flags & 1u) != 0u;
    let encode_srgb = (flags & 2u) != 0u;

    var out_c: vec4<f16>;
    if same_size {
        let max_px = max(vec2<i32>(u.src_dst.xy) - vec2<i32>(1), vec2<i32>(0));
        let px = clamp(vec2<i32>(in.position.xy), vec2<i32>(0), max_px);
        let center = vec4<f16>(textureLoad(src_tex, px, 0));
        if sharpness <= 0.0h {
            out_c = center;
        } else {
            let n = vec3<f16>(textureLoad(src_tex, clamp(px + vec2<i32>(0, -1), vec2<i32>(0), max_px), 0).rgb);
            let s = vec3<f16>(textureLoad(src_tex, clamp(px + vec2<i32>(0, 1), vec2<i32>(0), max_px), 0).rgb);
            let w_px = vec3<f16>(textureLoad(src_tex, clamp(px + vec2<i32>(-1, 0), vec2<i32>(0), max_px), 0).rgb);
            let e = vec3<f16>(textureLoad(src_tex, clamp(px + vec2<i32>(1, 0), vec2<i32>(0), max_px), 0).rgb);
            out_c = vec4<f16>(sgsr_rcas_apply_h(center.rgb, n, s, w_px, e, sharpness), center.a);
        }
    } else {
        let uv = in.position.xy * u.inv_sizes.zw;
        out_c = sgsr_sample_2d_h(src_tex, uv, u.src_dst.xy, filter_mode, sharpness);
    }

    if encode_srgb {
        return vec4<f32>(sgsr_linear_to_srgb_h(out_c.rgb), f32(out_c.a));
    }
    return vec4<f32>(out_c);
}
"#;

pub(super) const SGSR_RCAS_ARRAY_HELPER_F16_WGSL: &str = r#"
struct SgsrUniforms {
    src_dst: vec4<f32>,
    inv_sizes: vec4<f32>,
    params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: SgsrUniforms;
@group(0) @binding(1) var src_arr: texture_2d_array<f32>;

fn sgsr_eval_array_layer(frag_xy: vec2<f32>, layer: i32) -> vec4<f32> {
    let filter_mode = u32(round(u.params.x));
    let sharpness = f16(clamp(u.params.y, 0.0, 1.0));
    let flags = u32(round(u.params.z));
    let same_size = (flags & 1u) != 0u;
    let encode_srgb = (flags & 2u) != 0u;
    let max_px = max(vec2<i32>(u.src_dst.xy) - vec2<i32>(1), vec2<i32>(0));

    var out_c: vec4<f16>;
    if same_size {
        let px = clamp(vec2<i32>(frag_xy), vec2<i32>(0), max_px);
        let center = vec4<f16>(textureLoad(src_arr, px, layer, 0));
        if sharpness <= 0.0h {
            out_c = center;
        } else {
            let n = vec3<f16>(textureLoad(src_arr, clamp(px + vec2<i32>(0, -1), vec2<i32>(0), max_px), layer, 0).rgb);
            let s = vec3<f16>(textureLoad(src_arr, clamp(px + vec2<i32>(0, 1), vec2<i32>(0), max_px), layer, 0).rgb);
            let w_px = vec3<f16>(textureLoad(src_arr, clamp(px + vec2<i32>(-1, 0), vec2<i32>(0), max_px), layer, 0).rgb);
            let e = vec3<f16>(textureLoad(src_arr, clamp(px + vec2<i32>(1, 0), vec2<i32>(0), max_px), layer, 0).rgb);
            out_c = vec4<f16>(sgsr_rcas_apply_h(center.rgb, n, s, w_px, e, sharpness), center.a);
        }
    } else {
        let uv = frag_xy * u.inv_sizes.zw;
        let p = uv * u.src_dst.xy - vec2<f32>(0.5);
        let base_f = floor(p);
        let base = vec2<i32>(base_f);
        let frac = clamp(p - base_f, vec2<f32>(0.0), vec2<f32>(1.0));
        let fx_h = f16(frac.x);
        let fy_h = f16(frac.y);

        let f = vec4<f16>(textureLoad(src_arr, clamp(base, vec2<i32>(0), max_px), layer, 0));
        let g = vec4<f16>(textureLoad(src_arr, clamp(base + vec2<i32>(1, 0), vec2<i32>(0), max_px), layer, 0));
        let j = vec4<f16>(textureLoad(src_arr, clamp(base + vec2<i32>(0, 1), vec2<i32>(0), max_px), layer, 0));
        let k = vec4<f16>(textureLoad(src_arr, clamp(base + vec2<i32>(1, 1), vec2<i32>(0), max_px), layer, 0));
        let bilin = mix(mix(f, g, fx_h), mix(j, k, fx_h), fy_h);

        let lf = sgsr_perceptual_luma_h(f.rgb);
        let lg = sgsr_perceptual_luma_h(g.rgb);
        let lj = sgsr_perceptual_luma_h(j.rgb);
        let lk = sgsr_perceptual_luma_h(k.rgb);
        let quad_contrast = max(max(lf, lg), max(lj, lk)) - min(min(lf, lg), min(lj, lk));

        if (filter_mode < 2u && sharpness <= 0.0h) || quad_contrast < SGSR_FLAT_CONTRAST_GATE_H {
            out_c = clamp(bilin, vec4<f16>(0.0h), vec4<f16>(1.0h));
        } else {
            let b = vec3<f16>(textureLoad(src_arr, clamp(base + vec2<i32>(0, -1), vec2<i32>(0), max_px), layer, 0).rgb);
            let c = vec3<f16>(textureLoad(src_arr, clamp(base + vec2<i32>(1, -1), vec2<i32>(0), max_px), layer, 0).rgb);
            let e = vec3<f16>(textureLoad(src_arr, clamp(base + vec2<i32>(-1, 0), vec2<i32>(0), max_px), layer, 0).rgb);
            let h = vec3<f16>(textureLoad(src_arr, clamp(base + vec2<i32>(2, 0), vec2<i32>(0), max_px), layer, 0).rgb);
            let i = vec3<f16>(textureLoad(src_arr, clamp(base + vec2<i32>(-1, 1), vec2<i32>(0), max_px), layer, 0).rgb);
            let l = vec3<f16>(textureLoad(src_arr, clamp(base + vec2<i32>(2, 1), vec2<i32>(0), max_px), layer, 0).rgb);
            let n = vec3<f16>(textureLoad(src_arr, clamp(base + vec2<i32>(0, 2), vec2<i32>(0), max_px), layer, 0).rgb);
            let o = vec3<f16>(textureLoad(src_arr, clamp(base + vec2<i32>(1, 2), vec2<i32>(0), max_px), layer, 0).rgb);
            if filter_mode < 2u {
                let min4 = min(min(f.rgb, g.rgb), min(j.rgb, k.rgb));
                let max4 = max(max(f.rgb, g.rgb), max(j.rgb, k.rgb));
                let fg_x = mix(f.rgb, g.rgb, fx_h);
                let n_sub = mix(mix(b, c, fx_h), fg_x, fy_h);
                let s_sub = mix(fg_x, mix(n, o, fx_h), fy_h);
                let w_sub = mix(mix(e, f.rgb, fx_h), mix(i, j.rgb, fx_h), fy_h);
                let e_sub = mix(mix(g.rgb, h, fx_h), mix(k.rgb, l, fx_h), fy_h);
                let sharp_rgb = clamp(
                    sgsr_rcas_apply_h(bilin.rgb, n_sub, s_sub, w_sub, e_sub, sharpness),
                    min4,
                    max4,
                );
                out_c = vec4<f16>(
                    clamp(sharp_rgb, vec3<f16>(0.0h), vec3<f16>(1.0h)),
                    clamp(bilin.a, 0.0h, 1.0h),
                );
            } else {
                out_c = sgsr_eval_12tap_h(
                    frac, sharpness, lf, lg, lj, lk, b, c, e, f, g, h, i, j, k, l, n, o,
                );
            }
        }
    }

    if encode_srgb {
        return vec4<f32>(sgsr_linear_to_srgb_h(out_c.rgb), f32(out_c.a));
    }
    return vec4<f32>(out_c);
}
"#;

#[cfg(test)]
mod tests {
    use wgpu::naga::front::wgsl;
    use wgpu::naga::valid::{Capabilities, ValidationFlags, Validator};

    use super::*;
    use crate::post::sgsr_wgsl::SGSR_RCAS_ARRAY_SLICE_ENTRY_WGSL;
    use crate::post::shaders::FULLSCREEN_VS_WGSL;

    #[test]
    fn sgsr_rcas_f16_wgsl_variants_validate() {
        let src_2d = format!(
            "enable f16;\n{FULLSCREEN_VS_WGSL}\n{SGSR_RCAS_COMMON_F16_WGSL}\n{SGSR_RCAS_2D_BODY_F16_WGSL}"
        );
        let m2d = wgsl::parse_str(&src_2d).expect("2d f16 parse");
        Validator::new(ValidationFlags::all(), Capabilities::SHADER_FLOAT16)
            .validate(&m2d)
            .expect("2d f16 validate");

        let src_arr = format!(
            "enable f16;\n{FULLSCREEN_VS_WGSL}\n{SGSR_RCAS_COMMON_F16_WGSL}\n{SGSR_RCAS_ARRAY_HELPER_F16_WGSL}\n{SGSR_RCAS_ARRAY_SLICE_ENTRY_WGSL}"
        );
        let marr = wgsl::parse_str(&src_arr).expect("array f16 parse");
        Validator::new(ValidationFlags::all(), Capabilities::SHADER_FLOAT16)
            .validate(&marr)
            .expect("array f16 validate");
    }

    #[test]
    fn sgsr_rcas_f16_matches_f32_above_55_db_psnr_on_gpu() {
        use crate::{
            DEFAULT_UPSCALE_SHARPNESS, GpuContext, GpuContextOptions, OffscreenTarget,
            SpatialUpscalePass, UpscaleConfig, supports_shader_f16,
        };

        let Ok(gpu_f32) = GpuContext::headless() else {
            return;
        };
        let Ok(gpu_f16) =
            GpuContext::headless_with(GpuContextOptions::default().with_shader_f16(true))
        else {
            return;
        };
        if !supports_shader_f16(&gpu_f16.device) {
            return;
        }

        let (src_w, src_h, dst_w, dst_h) = (96_u32, 72_u32, 192_u32, 144_u32);
        let format = wgpu::TextureFormat::Rgba8Unorm;
        let mut pixels = vec![0_u8; (src_w * src_h * 4) as usize];
        for y in 0..src_h {
            for x in 0..src_w {
                let diag = ((x as f32 * 0.85 + y as f32 * 0.65).sin() * 0.5 + 0.5).clamp(0.0, 1.0);
                let edge = ((x as f32 * 0.53 - y as f32 * 0.85 + 22.0) + 0.5).clamp(0.0, 1.0);
                let v = (28.0 + 195.0 * (0.55 * diag + 0.45 * edge)).clamp(20.0, 235.0);
                let i = ((y * src_w + x) * 4) as usize;
                pixels[i] = v.round() as u8;
                pixels[i + 1] = (v * 0.88).round() as u8;
                pixels[i + 2] = (v * 0.72).round() as u8;
                pixels[i + 3] = 255;
            }
        }

        let run = |gpu: &GpuContext| -> Vec<u8> {
            let tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("sgsr-f16-parity-src"),
                size: wgpu::Extent3d {
                    width: src_w,
                    height: src_h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            gpu.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &pixels,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(src_w * 4),
                    rows_per_image: Some(src_h),
                },
                wgpu::Extent3d {
                    width: src_w,
                    height: src_h,
                    depth_or_array_layers: 1,
                },
            );
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            let dst = OffscreenTarget::new_color_only(&gpu.device, dst_w, dst_h, format);
            let mut pass = SpatialUpscalePass::new(&gpu.device);
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            pass.encode(
                &gpu.device,
                &gpu.queue,
                &mut enc,
                &view,
                (src_w, src_h),
                UpscaleConfig::spatial_edge(DEFAULT_UPSCALE_SHARPNESS),
                &dst,
            );
            gpu.queue.submit([enc.finish()]);
            dst.read_rgba(&gpu.device, &gpu.queue).expect("readback")
        };

        let out_f32 = run(&gpu_f32);
        let out_f16 = run(&gpu_f16);
        let mut sq_err = 0.0_f64;
        let mut count = 0_usize;
        for (a, b) in out_f32
            .as_chunks::<4>()
            .0
            .iter()
            .zip(out_f16.as_chunks::<4>().0)
        {
            for ch in 0..3 {
                let d = f64::from(a[ch]) - f64::from(b[ch]);
                sq_err += d * d;
                count += 1;
            }
        }
        let psnr = if sq_err == 0.0 {
            99.0
        } else {
            10.0 * ((255.0_f64 * 255.0_f64) / (sq_err / count as f64)).log10()
        };
        eprintln!("SGSR+RCAS f16 vs f32 PSNR: {psnr:.2} dB");
        assert!(
            psnr > 55.0,
            "SGSR+RCAS f16 vs f32 PSNR {psnr:.2} dB <= 55 dB"
        );
    }
}
