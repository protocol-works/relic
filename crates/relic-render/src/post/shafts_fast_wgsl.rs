//! Low-VGPR specialized volumetric raymarch WGSL for [`super::shafts`] when cloud shadows and
//! spotlight gobos are inactive and directional cascades are orthographic (`<= 3` cascades).

/// Lean half-resolution volumetric raymarch preserving high SIMD occupancy on tile-based GPUs
/// and using energy-exact checkerboard-interleaved distant sub-stepping prior to the 7×7
/// depth-aware bilateral blur.
pub(in crate::post) const SHAFT_MARCH_FAST_WGSL: &str = r#"
@group(0) @binding(2) var shadow_atlas: texture_depth_2d;
@group(0) @binding(3) var shadow_sampler: sampler_comparison;
@group(0) @binding(6) var stbn_tex: texture_2d<f32>;

fn shaft_stbn_1d_fast(px: vec2<u32>, frame: u32) -> f32 {
    let macro_f = (frame >> 2u) & 63u;
    let coord = vec2<i32>(
        i32((px.x + macro_f * 29u) & 63u),
        i32((px.y + macro_f * 47u) & 63u),
    );
    let blue = textureLoad(stbn_tex, coord, 0).r;
    return fract(blue + f32(frame & 63u) * 0.61803398875);
}

fn phase_fast(cos_theta: f32, g: f32) -> f32 {
    let g2 = g * g;
    let d = max(1.0 + g2 - 2.0 * g * cos_theta, 1e-4);
    return (1.0 - g2) * inverseSqrt(d) / d;
}

struct MarchFast {
    origin: vec3<f32>,
    ray: vec3<f32>,
    t0: f32,
    step_len: f32,
    steps: u32,
    parity: u32,
    atten0: f32,
    atten_step: f32,
};

fn sample_dir_cascades_fast(
    s0_idx: u32,
    s1_idx: u32,
    s2_idx: u32,
    cascades: u32,
    lo: f32,
    hi: f32,
    half_texel: vec2<f32>,
    uvz0: vec3<f32>,
    uvz1: vec3<f32>,
    uvz2: vec3<f32>,
) -> f32 {
    var decided = false;
    var has_tap = false;
    var win_slot = s0_idx;
    var win_uvz = uvz0;

    if all(uvz0 >= vec3<f32>(lo)) && all(uvz0.xy <= vec2<f32>(hi)) {
        has_tap = true;
        decided = uvz0.z <= hi;
    }
    if !decided && cascades > 1u && all(uvz1 >= vec3<f32>(lo)) && all(uvz1.xy <= vec2<f32>(hi)) {
        if uvz1.z <= hi || !has_tap {
            win_slot = s1_idx;
            win_uvz = uvz1;
            has_tap = true;
            decided = uvz1.z <= hi;
        }
    }
    if !decided && cascades > 2u && all(uvz2 >= vec3<f32>(lo)) && all(uvz2.xy <= vec2<f32>(hi)) {
        if uvz2.z <= hi || !has_tap {
            win_slot = s2_idx;
            win_uvz = uvz2;
            has_tap = true;
        }
    }

    if !has_tap {
        return 1.0;
    }
    let rb = u.shadows[win_slot].atlas_rect_bias;
    let uv = clamp(
        rb.xy + win_uvz.xy * rb.z,
        rb.xy + half_texel,
        rb.xy + vec2<f32>(rb.z) - half_texel,
    );
    return textureSampleCompareLevel(
        shadow_atlas,
        shadow_sampler,
        uv,
        clamp(win_uvz.z - rb.w, 0.0, 1.0),
    );
}

fn march_directional_fast(light: ShaftLight, m: MarchFast) -> vec3<f32> {
    if light.color_intensity.w <= 0.0 {
        return vec3<f32>(0.0);
    }
    let base_slot = u32(max(light.spot_shadow.z, 0.0) + 0.5);
    let cascades = clamp(u32(light.spot_shadow.x + 0.5), 1u, 3u);
    let lo = select(0.0, 0.02, cascades > 1u);
    let hi = 1.0 - lo;
    let p0 = m.origin + m.ray * m.t0;
    let dp = m.ray * m.step_len;
    let half_texel = vec2<f32>(0.5)
        / vec2<f32>(max(textureDimensions(shadow_atlas), vec2<u32>(1u)));

    let s0_idx = min(base_slot, 15u);
    let s1_idx = min(base_slot + 1u, 15u);
    let s2_idx = min(base_slot + 2u, 15u);

    var uvz0 = vec3<f32>(-2.0);
    var duvz0 = vec3<f32>(0.0);
    if u.shadows[s0_idx].atlas_rect_bias.z > 0.0 {
        let m0 = u.shadows[s0_idx].light_view_proj;
        let c0 = m0[0].xyz * p0.x + m0[1].xyz * p0.y + m0[2].xyz * p0.z + m0[3].xyz;
        let dc0 = m0[0].xyz * dp.x + m0[1].xyz * dp.y + m0[2].xyz * dp.z;
        uvz0 = vec3<f32>(c0.x * 0.5 + 0.5, 0.5 - c0.y * 0.5, c0.z);
        duvz0 = vec3<f32>(dc0.x * 0.5, -dc0.y * 0.5, dc0.z);
    }

    var uvz1 = vec3<f32>(-2.0);
    var duvz1 = vec3<f32>(0.0);
    if cascades > 1u && u.shadows[s1_idx].atlas_rect_bias.z > 0.0 {
        let m1 = u.shadows[s1_idx].light_view_proj;
        let c1 = m1[0].xyz * p0.x + m1[1].xyz * p0.y + m1[2].xyz * p0.z + m1[3].xyz;
        let dc1 = m1[0].xyz * dp.x + m1[1].xyz * dp.y + m1[2].xyz * dp.z;
        uvz1 = vec3<f32>(c1.x * 0.5 + 0.5, 0.5 - c1.y * 0.5, c1.z);
        duvz1 = vec3<f32>(dc1.x * 0.5, -dc1.y * 0.5, dc1.z);
    }

    var uvz2 = vec3<f32>(-2.0);
    var duvz2 = vec3<f32>(0.0);
    if cascades > 2u && u.shadows[s2_idx].atlas_rect_bias.z > 0.0 {
        let m2 = u.shadows[s2_idx].light_view_proj;
        let c2 = m2[0].xyz * p0.x + m2[1].xyz * p0.y + m2[2].xyz * p0.z + m2[3].xyz;
        let dc2 = m2[0].xyz * dp.x + m2[1].xyz * dp.y + m2[2].xyz * dp.z;
        uvz2 = vec3<f32>(c2.x * 0.5 + 0.5, 0.5 - c2.y * 0.5, c2.z);
        duvz2 = vec3<f32>(dc2.x * 0.5, -dc2.y * 0.5, dc2.z);
    }

    let near_steps = select(m.steps, 2u + (m.steps & 1u), m.steps >= 16u);
    let pair_count = (m.steps - near_steps) >> 1u;

    var atten = m.atten0;
    var vis_accum = 0.0;
    for (var i: u32 = 0u; i < near_steps; i = i + 1u) {
        let vis = sample_dir_cascades_fast(
            s0_idx, s1_idx, s2_idx, cascades, lo, hi, half_texel, uvz0, uvz1, uvz2,
        );
        vis_accum += vis * atten;
        uvz0 += duvz0;
        if cascades > 1u { uvz1 += duvz1; }
        if cascades > 2u { uvz2 += duvz2; }
        atten *= m.atten_step;
    }

    if pair_count > 0u {
        var pair_atten = atten * (1.0 + m.atten_step);
        let atten_step2 = m.atten_step * m.atten_step;
        let duvz0_2 = duvz0 * 2.0;
        let duvz1_2 = duvz1 * 2.0;
        let duvz2_2 = duvz2 * 2.0;
        if m.parity != 0u {
            uvz0 += duvz0;
            if cascades > 1u { uvz1 += duvz1; }
            if cascades > 2u { uvz2 += duvz2; }
        }
        for (var k: u32 = 0u; k < pair_count; k = k + 1u) {
            let vis = sample_dir_cascades_fast(
                s0_idx, s1_idx, s2_idx, cascades, lo, hi, half_texel, uvz0, uvz1, uvz2,
            );
            vis_accum += vis * pair_atten;
            uvz0 += duvz0_2;
            if cascades > 1u { uvz1 += duvz1_2; }
            if cascades > 2u { uvz2 += duvz2_2; }
            pair_atten *= atten_step2;
        }
    }

    let toward_sun = phase_fast(dot(m.ray, normalize(light.dir_range.xyz)), u.params.w);
    return light.color_intensity.rgb * (light.color_intensity.w * toward_sun * vis_accum);
}

fn spot_interval_fast(
    h: vec3<f32>,
    ray: vec3<f32>,
    axis: vec3<f32>,
    cos_outer: f32,
    range: f32,
) -> vec2<f32> {
    let h2 = dot(h, h);
    var span = vec2<f32>(-1e9, 1e9);
    if range > 0.0 {
        let half2 = range * range - h2;
        if half2 <= 0.0 {
            return vec2<f32>(1.0, -1.0);
        }
        let half_chord = sqrt(half2);
        span = vec2<f32>(-half_chord, half_chord);
    }
    let a = dot(axis, h);
    let b = dot(axis, ray);
    let qa = b * b - cos_outer * cos_outer;
    if cos_outer < 0.02 || abs(qa) < 1e-4 {
        return span;
    }
    let slack = 1e-5 * (a * a + h2);
    let disc = a * a + qa * h2 + select(-slack, slack, qa < 0.0);
    if disc <= 0.0 {
        if qa < 0.0 {
            return vec2<f32>(1.0, -1.0);
        }
        return span;
    }
    let root = cos_outer * sqrt(disc);
    let s0 = (a * b - root) / qa;
    let s1 = (a * b + root) / qa;
    if qa < 0.0 {
        if a - 0.5 * (s0 + s1) * b <= 0.0 {
            return vec2<f32>(1.0, -1.0);
        }
        return vec2<f32>(max(span.x, s1), min(span.y, s0));
    }
    if b > 0.0 {
        return vec2<f32>(span.x, min(span.y, s0));
    }
    return vec2<f32>(max(span.x, s1), span.y);
}

fn sample_spot_shadow_fast(slot_idx: u32, clip: vec4<f32>, half_texel: vec2<f32>) -> f32 {
    if clip.w <= 1e-6 {
        return 1.0;
    }
    let inv_w = 1.0 / clip.w;
    let uvz = vec3<f32>(
        clip.x * inv_w * 0.5 + 0.5,
        0.5 - clip.y * inv_w * 0.5,
        clip.z * inv_w,
    );
    if any(uvz < vec3<f32>(0.0)) || any(uvz.xy > vec2<f32>(1.0)) {
        return 1.0;
    }
    let rb = u.shadows[slot_idx].atlas_rect_bias;
    let uv = clamp(
        rb.xy + uvz.xy * rb.z,
        rb.xy + half_texel,
        rb.xy + vec2<f32>(rb.z) - half_texel,
    );
    return textureSampleCompareLevel(
        shadow_atlas,
        shadow_sampler,
        uv,
        clamp(uvz.z - rb.w, 0.0, 1.0),
    );
}

fn march_spot_fast(light: ShaftLight, m: MarchFast) -> vec3<f32> {
    if light.color_intensity.w <= 0.0 {
        return vec3<f32>(0.0);
    }
    let axis = normalize(light.dir_range.xyz);
    let range = light.dir_range.w;
    let cos_outer = light.spot_shadow.y;
    let cos_inner = max(light.spot_shadow.x, cos_outer + 1e-4);
    let to_light = light.pos_kind.xyz - m.origin;
    let t_near = dot(to_light, m.ray);
    let h = to_light - m.ray * t_near;
    let span = spot_interval_fast(h, m.ray, axis, cos_outer, range);
    if span.x > span.y {
        return vec3<f32>(0.0);
    }
    let s_first = m.t0 - t_near;
    let inv_step = 1.0 / m.step_len;
    let last = f32(m.steps);
    let first_i = u32(clamp(floor((span.x - s_first) * inv_step), 0.0, last));
    let end_i = u32(clamp(floor((span.y - s_first) * inv_step) + 2.0, 0.0, last));
    if first_i >= end_i {
        return vec3<f32>(0.0);
    }

    let h2 = dot(h, h);
    let axis_h = dot(axis, h);
    let axis_ray = dot(axis, m.ray);
    let inv_cone_span = 1.0 / max(cos_inner - cos_outer, 1e-5);
    let slot_idx = min(u32(max(light.spot_shadow.z, 0.0) + 0.5), 15u);
    let shadowed = light.spot_shadow.z >= -0.25 && u.shadows[slot_idx].atlas_rect_bias.z > 0.0;
    var clip = vec4<f32>(0.0);
    var dclip = vec4<f32>(0.0);
    if shadowed {
        let p_start = m.origin + m.ray * (m.t0 + m.step_len * f32(first_i));
        let dp = m.ray * m.step_len;
        let lvp = u.shadows[slot_idx].light_view_proj;
        clip = lvp * vec4<f32>(p_start, 1.0);
        dclip = lvp * vec4<f32>(dp, 0.0);
    }
    let half_texel = vec2<f32>(0.5)
        / vec2<f32>(max(textureDimensions(shadow_atlas), vec2<u32>(1u)));

    let span_steps = end_i - first_i;
    let spot_near = select(span_steps, 2u + (span_steps & 1u), span_steps >= 6u);
    let spot_pairs = (span_steps - spot_near) >> 1u;

    let g = u.params.w;
    var s = s_first + m.step_len * f32(first_i);
    var atten = m.atten0 * exp(-u.params.x * m.step_len * f32(first_i));
    var sum_vis = 0.0;
    for (var i: u32 = 0u; i < spot_near; i = i + 1u) {
        let dist2 = h2 + s * s;
        let inv_dist = inverseSqrt(max(dist2, 1e-8));
        let cos_theta = (axis_h - s * axis_ray) * inv_dist;
        if cos_theta > cos_outer {
            let ct = clamp((cos_theta - cos_outer) * inv_cone_span, 0.0, 1.0);
            var vis = (ct * ct * (3.0 - 2.0 * ct)) / max(dist2, 0.04);
            if range > 0.0 {
                let r2 = dist2 / (range * range);
                let win = clamp(1.0 - r2 * r2, 0.0, 1.0);
                vis *= win * win;
            }
            if shadowed && vis > 0.0 {
                vis *= sample_spot_shadow_fast(slot_idx, clip, half_texel);
            }
            if vis > 0.0 {
                sum_vis += vis * phase_fast(-s * inv_dist, g) * atten;
            }
        }
        s += m.step_len;
        if shadowed {
            clip += dclip;
        }
        atten *= m.atten_step;
    }

    if spot_pairs > 0u {
        var pair_atten = atten * (1.0 + m.atten_step);
        let atten_step2 = m.atten_step * m.atten_step;
        var s_mid = s + 0.5 * m.step_len;
        if shadowed && m.parity != 0u {
            clip += dclip;
        }
        for (var k: u32 = 0u; k < spot_pairs; k = k + 1u) {
            let dist2 = h2 + s_mid * s_mid;
            let inv_dist = inverseSqrt(max(dist2, 1e-8));
            let cos_theta = (axis_h - s_mid * axis_ray) * inv_dist;
            if cos_theta > cos_outer {
                let ct = clamp((cos_theta - cos_outer) * inv_cone_span, 0.0, 1.0);
                var vis = (ct * ct * (3.0 - 2.0 * ct)) / max(dist2, 0.04);
                if range > 0.0 {
                    let r2 = dist2 / (range * range);
                    let win = clamp(1.0 - r2 * r2, 0.0, 1.0);
                    vis *= win * win;
                }
                if shadowed && vis > 0.0 {
                    vis *= sample_spot_shadow_fast(slot_idx, clip, half_texel);
                }
                if vis > 0.0 {
                    sum_vis += vis * phase_fast(-s_mid * inv_dist, g) * pair_atten;
                }
            }
            s_mid += m.step_len * 2.0;
            if shadowed {
                clip += dclip * 2.0;
            }
            pair_atten *= atten_step2;
        }
    }

    return (light.color_intensity.rgb * light.color_intensity.w) * sum_vis;
}

@fragment
fn fs_march_fast(in: FsOut) -> @location(0) vec4<f32> {
    let half_px = clamp_half(vec2<i32>(in.position.xy));
    let px = full_px(half_px);
    let depth = load_depth(px);
    let out_alpha = min(view_distance(depth), 65500.0);
    if u.params2.z > 0.5 && depth >= 0.99999 {
        return vec4<f32>(0.0, 0.0, 0.0, out_alpha);
    }
    let ndc_xy = (vec2<f32>(px) + vec2<f32>(0.5)) * u.viewport.zw * vec2<f32>(2.0, -2.0)
        + vec2<f32>(-1.0, 1.0);
    let w0 = u.inv_view_proj[0] * ndc_xy.x + u.inv_view_proj[1] * ndc_xy.y + u.inv_view_proj[3];
    let origin = w0.xyz / select(w0.w, 1e-6, abs(w0.w) < 1e-6);
    let wd = w0 + u.inv_view_proj[2] * depth;
    let span = wd.xyz / select(wd.w, 1e-6, abs(wd.w) < 1e-6) - origin;
    let span_len = length(span);
    if span_len <= 1e-5 {
        return vec4<f32>(0.0, 0.0, 0.0, out_alpha);
    }
    let ray = span / span_len;
    var t_start = 0.0;
    var t_end = min(span_len, u.params.y);
    if u.bounds_min.w > 0.5 {
        let hit = intersect_aabb(origin, ray, u.bounds_min.xyz, u.bounds_max.xyz);
        t_start = max(t_start, hit.x);
        t_end = min(t_end, hit.y);
        if t_end <= t_start + 1e-5 {
            return vec4<f32>(0.0, 0.0, 0.0, out_alpha);
        }
    }
    let density = u.params.x;
    let steps = u32(clamp(u.params.z, 1.0, 64.0));
    let step_len = (t_end - t_start) / f32(steps);
    let frame_u = u32(max(u.temporal.x, 0.0) + 0.5);
    let stbn_jitter = shaft_stbn_1d_fast(vec2<u32>(half_px), frame_u);
    let parity = (u32((half_px.x ^ half_px.y) & 1) ^ (frame_u & 1u));
    let haze_t0 = stbn_jitter * step_len;
    let m = MarchFast(
        origin,
        ray,
        t_start + haze_t0,
        step_len,
        steps,
        parity,
        exp(-density * haze_t0),
        exp(-density * step_len),
    );
    let scale = density * step_len * u.params2.x;
    let count = min(u32(u.params2.y), 4u);
    var sum = vec3<f32>(0.0);
    for (var li: u32 = 0u; li < count; li = li + 1u) {
        let light = u.lights[li];
        if light.pos_kind.w < 0.5 {
            sum += march_directional_fast(light, m);
        } else {
            sum += march_spot_fast(light, m);
        }
    }
    return vec4<f32>(sum * scale, out_alpha);
}
"#;
