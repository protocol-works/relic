//! Separable bilateral blur, temporal reprojection blur, and depth-aware upsample composite WGSL
//! for [`super::shafts`].

/// Depth-aware separable bilateral blur smoothing the half-resolution IGN-jittered march.
/// Reads linear view distance directly from `.a` of the `Rgba16Float` source texture with zero
/// full-resolution MSAA depth texture reads.
pub(in crate::post) const SHAFT_BLUR_WGSL: &str = r#"
@group(0) @binding(2) var src_tex: texture_2d<f32>;

const SHAFT_BLUR_FALLOFF_4: vec4<f32> = vec4<f32>(0.8025188, 0.8025188, 0.4147829, 0.4147829);
const SHAFT_BLUR_FALLOFF_2: vec2<f32> = vec2<f32>(0.1380692, 0.1380692);

fn blur(center_px: vec2<i32>, axis: vec2<i32>) -> vec4<f32> {
    let c0 = textureLoad(src_tex, center_px, 0);
    let center = c0.a;

    let t_m1 = textureLoad(src_tex, clamp_half(center_px - axis), 0);
    let t_p1 = textureLoad(src_tex, clamp_half(center_px + axis), 0);
    let t_m2 = textureLoad(src_tex, clamp_half(center_px - axis * 2), 0);
    let t_p2 = textureLoad(src_tex, clamp_half(center_px + axis * 2), 0);
    let t_m3 = textureLoad(src_tex, clamp_half(center_px - axis * 3), 0);
    let t_p3 = textureLoad(src_tex, clamp_half(center_px + axis * 3), 0);

    let peak = max(
        max(c0.rgb, max(t_m1.rgb, t_p1.rgb)),
        max(max(t_m2.rgb, t_p2.rgb), max(t_m3.rgb, t_p3.rgb)),
    );
    if max(peak.x, max(peak.y, peak.z)) <= 0.0 {
        return vec4<f32>(0.0, 0.0, 0.0, center);
    }

    let inv_tol = 1.0 / (0.08 * center + 0.02);
    let dw4 = max(
        vec4<f32>(0.0),
        vec4<f32>(1.0) - abs(vec4<f32>(t_m1.a, t_p1.a, t_m2.a, t_p2.a) - vec4<f32>(center)) * inv_tol,
    );
    let dw2 = max(
        vec2<f32>(0.0),
        vec2<f32>(1.0) - abs(vec2<f32>(t_m3.a, t_p3.a) - vec2<f32>(center)) * inv_tol,
    );
    let w4 = SHAFT_BLUR_FALLOFF_4 * dw4;
    let w2 = SHAFT_BLUR_FALLOFF_2 * dw2;

    let sum = c0.rgb
        + t_m1.rgb * w4.x + t_p1.rgb * w4.y
        + t_m2.rgb * w4.z + t_p2.rgb * w4.w
        + t_m3.rgb * w2.x + t_p3.rgb * w2.y;
    let weight = 1.0 + dot(w4, vec4<f32>(1.0)) + w2.x + w2.y;
    return vec4<f32>(sum / weight, center);
}

@fragment
fn fs_blur_h(in: FsOut) -> @location(0) vec4<f32> {
    return blur(clamp_half(vec2<i32>(in.position.xy)), vec2<i32>(1, 0));
}

@fragment
fn fs_blur_v(in: FsOut) -> @location(0) vec4<f32> {
    return blur(clamp_half(vec2<i32>(in.position.xy)), vec2<i32>(0, 1));
}
"#;

/// Fused vertical bilateral blur + reprojected temporal accumulation with 3×3 neighborhood clamp.
pub(in crate::post) const SHAFT_BLUR_TEMPORAL_WGSL: &str = r#"
@group(0) @binding(2) var src_tex: texture_2d<f32>;
@group(0) @binding(3) var history_tex: texture_2d<f32>;
@group(0) @binding(4) var history_sampler: sampler;

const SHAFT_BLUR_FALLOFF_T4: vec4<f32> = vec4<f32>(0.8025188, 0.8025188, 0.4147829, 0.4147829);
const SHAFT_BLUR_FALLOFF_T2: vec2<f32> = vec2<f32>(0.1380692, 0.1380692);

@fragment
fn fs_blur_v_temporal(in: FsOut) -> @location(0) vec4<f32> {
    let half_px = clamp_half(vec2<i32>(in.position.xy));
    let c0 = textureLoad(src_tex, half_px, 0);
    let center_dist = c0.a;
    let inv_tol = 1.0 / (0.08 * center_dist + 0.02);

    let t_m1 = textureLoad(src_tex, clamp_half(half_px + vec2<i32>(0, -1)), 0);
    let t_p1 = textureLoad(src_tex, clamp_half(half_px + vec2<i32>(0,  1)), 0);
    let t_m2 = textureLoad(src_tex, clamp_half(half_px + vec2<i32>(0, -2)), 0);
    let t_p2 = textureLoad(src_tex, clamp_half(half_px + vec2<i32>(0,  2)), 0);
    let t_m3 = textureLoad(src_tex, clamp_half(half_px + vec2<i32>(0, -3)), 0);
    let t_p3 = textureLoad(src_tex, clamp_half(half_px + vec2<i32>(0,  3)), 0);

    let dw4 = max(
        vec4<f32>(0.0),
        vec4<f32>(1.0) - abs(vec4<f32>(t_m1.a, t_p1.a, t_m2.a, t_p2.a) - vec4<f32>(center_dist)) * inv_tol,
    );
    let dw2 = max(
        vec2<f32>(0.0),
        vec2<f32>(1.0) - abs(vec2<f32>(t_m3.a, t_p3.a) - vec2<f32>(center_dist)) * inv_tol,
    );
    let w4 = SHAFT_BLUR_FALLOFF_T4 * dw4;
    let w2 = SHAFT_BLUR_FALLOFF_T2 * dw2;

    let sum = c0.rgb
        + t_m1.rgb * w4.x + t_p1.rgb * w4.y
        + t_m2.rgb * w4.z + t_p2.rgb * w4.w
        + t_m3.rgb * w2.x + t_p3.rgb * w2.y;
    let weight = 1.0 + dot(w4, vec4<f32>(1.0)) + w2.x + w2.y;
    let current = sum / weight;
    if u.temporal.z < 0.5 || u.temporal.y <= 0.0 {
        return vec4<f32>(current, center_dist);
    }

    let full = full_px(half_px);
    let depth = load_depth(full);
    let uv = (vec2<f32>(full) + vec2<f32>(0.5)) * u.viewport.zw;
    let world_pos = world_at(uv, depth);
    let prev_clip = u.prev_view_proj * vec4<f32>(world_pos, 1.0);
    if prev_clip.w <= 1e-6 {
        return vec4<f32>(current, center_dist);
    }
    let prev_ndc = prev_clip.xy / prev_clip.w;
    let prev_uv = vec2<f32>(prev_ndc.x * 0.5 + 0.5, 0.5 - prev_ndc.y * 0.5);
    if prev_uv.x < 0.0 || prev_uv.x > 1.0 || prev_uv.y < 0.0 || prev_uv.y > 1.0 {
        return vec4<f32>(current, center_dist);
    }

    let s_l = textureLoad(src_tex, clamp_half(half_px + vec2<i32>(-1,  0)), 0).rgb;
    let s_r = textureLoad(src_tex, clamp_half(half_px + vec2<i32>( 1,  0)), 0).rgb;
    let s_ul = textureLoad(src_tex, clamp_half(half_px + vec2<i32>(-1, -1)), 0).rgb;
    let s_ur = textureLoad(src_tex, clamp_half(half_px + vec2<i32>( 1, -1)), 0).rgb;
    let s_dl = textureLoad(src_tex, clamp_half(half_px + vec2<i32>(-1,  1)), 0).rgb;
    let s_dr = textureLoad(src_tex, clamp_half(half_px + vec2<i32>( 1,  1)), 0).rgb;
    let m1 = c0.rgb + t_m1.rgb + t_p1.rgb + s_l + s_r + s_ul + s_ur + s_dl + s_dr;
    let m2 = c0.rgb * c0.rgb + t_m1.rgb * t_m1.rgb + t_p1.rgb * t_p1.rgb
        + s_l * s_l + s_r * s_r + s_ul * s_ul + s_ur * s_ur + s_dl * s_dl + s_dr * s_dr;
    let mean = m1 * (1.0 / 9.0);
    let stddev = sqrt(max(m2 * (1.0 / 9.0) - mean * mean, vec3<f32>(0.0)));
    let nb_min = max(min(current, mean - stddev * 1.5), vec3<f32>(0.0));
    let nb_max = max(current, mean + stddev * 1.5);
    let hist = clamp(
        textureSampleLevel(history_tex, history_sampler, prev_uv, 0.0).rgb,
        nb_min,
        nb_max,
    );
    let blended = mix(current, hist, u.temporal.y);
    return vec4<f32>(blended, center_dist);
}
"#;

/// Depth-aware bilinear upsample additively blended onto the upstream HDR scene color.
pub(in crate::post) const SHAFT_COMPOSITE_WGSL: &str = r#"
@group(0) @binding(2) var shaft_tex: texture_2d<f32>;

@fragment
fn fs_composite(in: FsOut) -> @location(0) vec4<f32> {
    let px = vec2<i32>(in.position.xy);
    let pos = (vec2<f32>(px) + vec2<f32>(0.5)) * 0.5 - vec2<f32>(0.5);
    let base_f = floor(pos);
    let base = vec2<i32>(base_f);
    let f = pos - base_f;

    let s00 = textureLoad(shaft_tex, clamp_half(base), 0);
    let s10 = textureLoad(shaft_tex, clamp_half(base + vec2<i32>(1, 0)), 0);
    let s01 = textureLoad(shaft_tex, clamp_half(base + vec2<i32>(0, 1)), 0);
    let s11 = textureLoad(shaft_tex, clamp_half(base + vec2<i32>(1, 1)), 0);

    let peak_rgb = max(max(s00.rgb, s10.rgb), max(s01.rgb, s11.rgb));
    if max(peak_rgb.x, max(peak_rgb.y, peak_rgb.z)) <= 0.0 {
        return vec4<f32>(0.0);
    }

    let wx0 = 1.0 - f.x;
    let wy0 = 1.0 - f.y;
    let b = vec4<f32>(wx0 * wy0, f.x * wy0, wx0 * f.y, f.x * f.y);
    let d_min = min(min(s00.a, s10.a), min(s01.a, s11.a));
    let d_max = max(max(s00.a, s10.a), max(s01.a, s11.a));
    if u.params2.z <= 0.5 && (d_max - d_min) <= (0.015 * d_min + 0.004) {
        let fast_rgb = s00.rgb * b.x + s10.rgb * b.y + s01.rgb * b.z + s11.rgb * b.w;
        return vec4<f32>(max(fast_rgb, vec3<f32>(0.0)), 0.0);
    }

    let depth = load_depth(px);
    if u.params2.z > 0.5 && depth >= 0.99999 {
        return vec4<f32>(0.0);
    }
    let center = view_distance(depth);
    let inv_tol = 1.0 / (0.08 * center + 0.02);
    let dw = max(
        vec4<f32>(0.0),
        vec4<f32>(1.0) - abs(vec4<f32>(s00.a, s10.a, s01.a, s11.a) - vec4<f32>(center)) * inv_tol,
    );
    let w = b * dw;
    let weight = dot(w, vec4<f32>(1.0));
    let w_final = select(b, w * (1.0 / max(weight, 1e-5)), weight > 1e-3);
    let shafts = s00.rgb * w_final.x + s10.rgb * w_final.y + s01.rgb * w_final.z + s11.rgb * w_final.w;
    return vec4<f32>(max(shafts, vec3<f32>(0.0)), 0.0);
}
"#;
