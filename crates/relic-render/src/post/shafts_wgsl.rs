//! WGSL for [`super::shafts`]: the IGN-jittered half-resolution volumetric shadow-map +
//! stained-glass gobo raymarch (with optional sky-depth masking and analytic room-AABB slab
//! clipping), depth-aware separable bilateral blur, and depth-aware upsample composite.

/// Uniforms and depth/AABB helpers shared by the light-shaft shaders.
pub(super) const SHAFT_COMMON_WGSL: &str = r#"
struct ShaftLight {
    pos_kind: vec4<f32>,
    dir_range: vec4<f32>,
    color_intensity: vec4<f32>,
    spot_shadow: vec4<f32>,
};

struct ShaftShadowSlot {
    light_view_proj: mat4x4<f32>,
    atlas_rect_bias: vec4<f32>,
};

struct ShaftGoboSlot {
    light_view_proj: mat4x4<f32>,
    atlas_rect: vec4<f32>,
};

struct ShaftUniforms {
    inv_view_proj: mat4x4<f32>,
    prev_view_proj: mat4x4<f32>,
    viewport: vec4<f32>,
    half: vec4<f32>,
    params: vec4<f32>,
    // [intensity, light_count, sky_mask, alpha_stores_distance]
    params2: vec4<f32>,
    // [frame_phase, temporal_blend, history_valid, 0.0]
    temporal: vec4<f32>,
    depth_lin: vec4<f32>,
    // [min_x, min_y, min_z, enabled]
    bounds_min: vec4<f32>,
    // [max_x, max_y, max_z, 0.0]
    bounds_max: vec4<f32>,
    cloud_shadow_matrix: mat4x4<f32>,
    cloud_shadow_params: vec4<f32>,
    light_gobo_slots: vec4<i32>,
    lights: array<ShaftLight, 4>,
    shadows: array<ShaftShadowSlot, 16>,
    gobos: array<ShaftGoboSlot, 8>,
};

@group(0) @binding(0) var<uniform> u: ShaftUniforms;

// Full-resolution pixel whose depth stands for a half-resolution pixel.
fn full_px(half_px: vec2<i32>) -> vec2<i32> {
    let max_px = max(vec2<i32>(u.viewport.xy) - vec2<i32>(1), vec2<i32>(0));
    return clamp(half_px * 2, vec2<i32>(0), max_px);
}

fn clamp_half(half_px: vec2<i32>) -> vec2<i32> {
    let max_px = max(vec2<i32>(u.half.xy) - vec2<i32>(1), vec2<i32>(0));
    return clamp(half_px, vec2<i32>(0), max_px);
}

// Distance in front of the camera for a clip-space depth, for either projection.
fn view_distance(depth: f32) -> f32 {
    let denom = depth * u.depth_lin.z - u.depth_lin.x;
    let z = (u.depth_lin.y - depth * u.depth_lin.w) / select(denom, 1e-6, abs(denom) < 1e-6);
    return abs(z);
}

// Weight of a neighbor whose surface lies `other` away when the center lies `center` away.
fn depth_weight(center: f32, other: f32) -> f32 {
    return max(0.0, 1.0 - abs(other - center) / (0.08 * center + 0.02));
}

fn world_at(uv: vec2<f32>, depth: f32) -> vec3<f32> {
    let w = u.inv_view_proj * vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
    return w.xyz / select(w.w, 1e-6, abs(w.w) < 1e-6);
}

fn slab_interval(orig: f32, dir: f32, bmin: f32, bmax: f32) -> vec2<f32> {
    if abs(dir) < 1e-7 {
        if orig < bmin || orig > bmax {
            return vec2<f32>(1.0, -1.0);
        }
        return vec2<f32>(-1e30, 1e30);
    }
    let inv_d = 1.0 / dir;
    let t0 = (bmin - orig) * inv_d;
    let t1 = (bmax - orig) * inv_d;
    return vec2<f32>(min(t0, t1), max(t0, t1));
}

// Analytic ray-AABB slab intersection returning `(t_enter, t_exit)` along `ray_origin + ray_dir * t`
// (`t_enter > t_exit` when the ray misses or the box is degenerate).
fn intersect_aabb(
    ray_origin: vec3<f32>,
    ray_dir: vec3<f32>,
    bounds_min: vec3<f32>,
    bounds_max: vec3<f32>,
) -> vec2<f32> {
    if bounds_min.x >= bounds_max.x
        || bounds_min.y >= bounds_max.y
        || bounds_min.z >= bounds_max.z
    {
        return vec2<f32>(1.0, -1.0);
    }
    let sx = slab_interval(ray_origin.x, ray_dir.x, bounds_min.x, bounds_max.x);
    let sy = slab_interval(ray_origin.y, ray_dir.y, bounds_min.y, bounds_max.y);
    let sz = slab_interval(ray_origin.z, ray_dir.z, bounds_min.z, bounds_max.z);
    let t_enter = max(sx.x, max(sy.x, sz.x));
    let t_exit = min(sx.y, min(sy.y, sz.y));
    return vec2<f32>(t_enter, t_exit);
}
"#;

/// Half-resolution volumetric raymarch with per-pixel IGN start-offset jitter, optional sky
/// masking, optional room-AABB slab clipping, and colored spotlight gobo transmission.
pub(super) const SHAFT_MARCH_WGSL: &str = r#"
@group(0) @binding(2) var shadow_atlas: texture_depth_2d;
@group(0) @binding(3) var shadow_sampler: sampler_comparison;
@group(0) @binding(4) var gobo_atlas: texture_2d<f32>;
@group(0) @binding(5) var gobo_sampler: sampler;
@group(0) @binding(6) var stbn_tex: texture_2d<f32>;
@group(0) @binding(7) var cloud_shadow_tex: texture_2d<f32>;
@group(0) @binding(8) var cloud_shadow_sampler: sampler;

fn shaft_stbn_1d(px: vec2<u32>, frame: u32) -> f32 {
    let macro_f = (frame >> 2u) & 63u;
    let coord = vec2<i32>(
        i32((px.x + macro_f * 29u) & 63u),
        i32((px.y + macro_f * 47u) & 63u),
    );
    let blue = textureLoad(stbn_tex, coord, 0).r;
    return fract(blue + f32(frame & 63u) * 0.61803398875);
}

fn shaft_cloud_vis(world_pos: vec3<f32>) -> f32 {
    if u.cloud_shadow_params.x < 0.5 {
        return 1.0;
    }
    let clip = u.cloud_shadow_matrix * vec4<f32>(world_pos, 1.0);
    let uv = vec2<f32>(clip.x * 0.5 + 0.5, 0.5 - clip.y * 0.5);
    let edge = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));
    if edge <= 0.002 {
        return 1.0;
    }
    let trans = clamp(
        textureSampleLevel(
            cloud_shadow_tex,
            cloud_shadow_sampler,
            clamp(uv, vec2<f32>(0.002), vec2<f32>(0.998)),
            0.0,
        ).r,
        0.0,
        1.0,
    );
    return mix(1.0, trans, smoothstep(0.002, 0.08, edge));
}

fn shaft_gobo_slot(light_idx: u32) -> i32 {
    switch (light_idx & 3u) {
        case 0u: { return u.light_gobo_slots.x; }
        case 1u: { return u.light_gobo_slots.y; }
        case 2u: { return u.light_gobo_slots.z; }
        default: { return u.light_gobo_slots.w; }
    }
}

fn sample_shaft_gobo_clip(
    clip: vec4<f32>,
    atlas_rect: vec4<f32>,
    half_texel: vec2<f32>,
) -> vec3<f32> {
    let tile_size = atlas_rect.z;
    if atlas_rect.w < 0.5 || tile_size <= 0.0 {
        return vec3<f32>(1.0);
    }
    if clip.w <= 1e-5 {
        return vec3<f32>(0.0);
    }
    let ndc = clip.xy / clip.w;
    let local_uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if local_uv.x < 0.0 || local_uv.x > 1.0 || local_uv.y < 0.0 || local_uv.y > 1.0 {
        return vec3<f32>(0.0);
    }
    let tile_min = atlas_rect.xy;
    let uv = clamp(
        tile_min + local_uv * tile_size,
        tile_min + half_texel,
        tile_min + vec2<f32>(tile_size) - half_texel,
    );
    let texel = textureSampleLevel(gobo_atlas, gobo_sampler, uv, 0.0);
    return max(texel.rgb, vec3<f32>(0.0)) * clamp(texel.a, 0.0, 1.0);
}

fn slot_light_uvz(
    uvz: vec3<f32>,
    rect_bias: vec4<f32>,
    lo: f32,
    hi: f32,
    half_texel: vec2<f32>,
) -> vec2<f32> {
    let tile_size = rect_bias.z;
    if tile_size <= 0.0 || uvz.x < lo || uvz.x > hi || uvz.y < lo || uvz.y > hi || uvz.z < lo {
        return vec2<f32>(1.0, 0.0);
    }
    let tile_min = rect_bias.xy;
    let uv = clamp(
        tile_min + uvz.xy * tile_size,
        tile_min + half_texel,
        tile_min + vec2<f32>(tile_size) - half_texel,
    );
    let ref_depth = clamp(uvz.z - rect_bias.w, 0.0, 1.0);
    let lit = textureSampleCompareLevel(shadow_atlas, shadow_sampler, uv, ref_depth);
    return vec2<f32>(lit, select(1.0, 0.5, uvz.z > hi));
}

fn slot_light_clip(
    clip: vec4<f32>,
    rect_bias: vec4<f32>,
    margin: f32,
    half_texel: vec2<f32>,
) -> vec2<f32> {
    if rect_bias.z <= 0.0 || clip.w <= 1e-6 {
        return vec2<f32>(1.0, 0.0);
    }
    let inv_w = 1.0 / clip.w;
    let ndc = clip.xyz * inv_w;
    let uvz = vec3<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5, ndc.z);
    return slot_light_uvz(uvz, rect_bias, margin, 1.0 - margin, half_texel);
}

fn distance_attenuation_sq(dist2: f32, cutoff_range: f32) -> f32 {
    let inv_sq = 1.0 / max(dist2, 0.04);
    if cutoff_range <= 0.0 {
        return inv_sq;
    }
    let r2 = dist2 / (cutoff_range * cutoff_range);
    let window = clamp(1.0 - r2 * r2, 0.0, 1.0);
    return inv_sq * window * window;
}

// Henyey-Greenstein phase function scaled so that even scattering (`g = 0`) is `1.0`.
fn phase(cos_theta: f32, g: f32) -> f32 {
    let g2 = g * g;
    let d = max(1.0 + g2 - 2.0 * g * cos_theta, 1e-4);
    return (1.0 - g2) * inverseSqrt(d) / d;
}

// One jittered view ray and its evenly spaced samples `p0 + dp * i`, `i < steps`.
struct March {
    origin: vec3<f32>,
    ray: vec3<f32>,
    p0: vec3<f32>,
    dp: vec3<f32>,
    // Distance from the origin to the first sample, and between samples.
    t0: f32,
    step_len: f32,
    steps: u32,
    // Transmittance to the first sample, and over one step.
    atten0: f32,
    atten_step: f32,
    half_texel: vec2<f32>,
};

fn is_ortho_matrix(mat: mat4x4<f32>) -> bool {
    return abs(mat[0].w) < 1e-4
        && abs(mat[1].w) < 1e-4
        && abs(mat[2].w) < 1e-4
        && abs(mat[3].w - 1.0) < 1e-4;
}

fn march_directional_ortho(base_slot: u32, cascades: u32, margin: f32, m: March) -> f32 {
    let lo = margin;
    let hi = 1.0 - margin;
    let s0_idx = min(base_slot, 15u);
    let s1_idx = min(base_slot + 1u, 15u);
    let s2_idx = min(base_slot + 2u, 15u);
    let s3_idx = min(base_slot + 3u, 15u);

    let m0 = u.shadows[s0_idx].light_view_proj;
    let c0 = m0[0].xyz * m.p0.x + m0[1].xyz * m.p0.y + m0[2].xyz * m.p0.z + m0[3].xyz;
    let dc0 = m0[0].xyz * m.dp.x + m0[1].xyz * m.dp.y + m0[2].xyz * m.dp.z;
    var uvz0 = vec3<f32>(c0.x * 0.5 + 0.5, 0.5 - c0.y * 0.5, c0.z);
    let duvz0 = vec3<f32>(dc0.x * 0.5, -dc0.y * 0.5, dc0.z);

    var uvz1 = vec3<f32>(0.0);
    var duvz1 = vec3<f32>(0.0);
    if cascades > 1u {
        let m1 = u.shadows[s1_idx].light_view_proj;
        let c1 = m1[0].xyz * m.p0.x + m1[1].xyz * m.p0.y + m1[2].xyz * m.p0.z + m1[3].xyz;
        let dc1 = m1[0].xyz * m.dp.x + m1[1].xyz * m.dp.y + m1[2].xyz * m.dp.z;
        uvz1 = vec3<f32>(c1.x * 0.5 + 0.5, 0.5 - c1.y * 0.5, c1.z);
        duvz1 = vec3<f32>(dc1.x * 0.5, -dc1.y * 0.5, dc1.z);
    }

    var uvz2 = vec3<f32>(0.0);
    var duvz2 = vec3<f32>(0.0);
    if cascades > 2u {
        let m2 = u.shadows[s2_idx].light_view_proj;
        let c2 = m2[0].xyz * m.p0.x + m2[1].xyz * m.p0.y + m2[2].xyz * m.p0.z + m2[3].xyz;
        let dc2 = m2[0].xyz * m.dp.x + m2[1].xyz * m.dp.y + m2[2].xyz * m.dp.z;
        uvz2 = vec3<f32>(c2.x * 0.5 + 0.5, 0.5 - c2.y * 0.5, c2.z);
        duvz2 = vec3<f32>(dc2.x * 0.5, -dc2.y * 0.5, dc2.z);
    }

    var uvz3 = vec3<f32>(0.0);
    var duvz3 = vec3<f32>(0.0);
    if cascades > 3u {
        let m3 = u.shadows[s3_idx].light_view_proj;
        let c3 = m3[0].xyz * m.p0.x + m3[1].xyz * m.p0.y + m3[2].xyz * m.p0.z + m3[3].xyz;
        let dc3 = m3[0].xyz * m.dp.x + m3[1].xyz * m.dp.y + m3[2].xyz * m.dp.z;
        uvz3 = vec3<f32>(c3.x * 0.5 + 0.5, 0.5 - c3.y * 0.5, c3.z);
        duvz3 = vec3<f32>(dc3.x * 0.5, -dc3.y * 0.5, dc3.z);
    }

    var p = m.p0;
    var atten = m.atten0;
    var vis_accum = 0.0;
    for (var i: u32 = 0u; i < m.steps; i = i + 1u) {
        var vis = 1.0;
        var decided = false;
        var past_far = vec2<f32>(1.0, 0.0);

        let l0 = slot_light_uvz(uvz0, u.shadows[s0_idx].atlas_rect_bias, lo, hi, m.half_texel);
        if l0.y > 0.75 {
            vis = l0.x;
            decided = true;
        } else if l0.y > 0.25 {
            past_far = l0;
        }
        if !decided && cascades > 1u {
            let l1 = slot_light_uvz(uvz1, u.shadows[s1_idx].atlas_rect_bias, lo, hi, m.half_texel);
            if l1.y > 0.75 {
                vis = l1.x;
                decided = true;
            } else if l1.y > 0.25 && past_far.y < 0.25 {
                past_far = l1;
            }
        }
        if !decided && cascades > 2u {
            let l2 = slot_light_uvz(uvz2, u.shadows[s2_idx].atlas_rect_bias, lo, hi, m.half_texel);
            if l2.y > 0.75 {
                vis = l2.x;
                decided = true;
            } else if l2.y > 0.25 && past_far.y < 0.25 {
                past_far = l2;
            }
        }
        if !decided && cascades > 3u {
            let l3 = slot_light_uvz(uvz3, u.shadows[s3_idx].atlas_rect_bias, lo, hi, m.half_texel);
            if l3.y > 0.75 {
                vis = l3.x;
                decided = true;
            } else if l3.y > 0.25 && past_far.y < 0.25 {
                past_far = l3;
            }
        }
        if !decided {
            vis = past_far.x;
        }
        vis *= shaft_cloud_vis(p);
        vis_accum += vis * atten;
        p += m.dp;
        uvz0 += duvz0;
        if cascades > 1u { uvz1 += duvz1; }
        if cascades > 2u { uvz2 += duvz2; }
        if cascades > 3u { uvz3 += duvz3; }
        atten *= m.atten_step;
    }
    return vis_accum;
}

fn march_directional_persp(base_slot: u32, cascades: u32, margin: f32, m: March) -> f32 {
    var p = m.p0;
    var atten = m.atten0;
    var vis_accum = 0.0;
    for (var i: u32 = 0u; i < m.steps; i = i + 1u) {
        var vis = 1.0;
        var decided = false;
        var past_far = vec2<f32>(1.0, 0.0);
        for (var c: u32 = 0u; c < cascades; c = c + 1u) {
            let slot_idx = min(base_slot + c, 15u);
            let clip = u.shadows[slot_idx].light_view_proj * vec4<f32>(p, 1.0);
            let l = slot_light_clip(clip, u.shadows[slot_idx].atlas_rect_bias, margin, m.half_texel);
            if l.y > 0.75 {
                vis = l.x;
                decided = true;
                break;
            }
            if l.y > 0.25 && past_far.y < 0.25 {
                past_far = l;
            }
        }
        if !decided {
            vis = past_far.x;
        }
        vis *= shaft_cloud_vis(p);
        vis_accum += vis * atten;
        p += m.dp;
        atten *= m.atten_step;
    }
    return vis_accum;
}

// Light of a directional light reaching each sample, summed with the haze's attenuation: the
// first cascade that contains a sample decides, then the first one it lies past the far side of.
// Cascade coordinates are affine along the ray, so each step is one addition per cascade.
fn march_directional(base_slot: u32, cascades: u32, m: March) -> f32 {
    let margin = select(0.0, 0.02, cascades > 1u);
    let ortho = is_ortho_matrix(u.shadows[min(base_slot, 15u)].light_view_proj)
        && (cascades <= 1u || is_ortho_matrix(u.shadows[min(base_slot + 1u, 15u)].light_view_proj))
        && (cascades <= 2u || is_ortho_matrix(u.shadows[min(base_slot + 2u, 15u)].light_view_proj))
        && (cascades <= 3u || is_ortho_matrix(u.shadows[min(base_slot + 3u, 15u)].light_view_proj));
    if ortho {
        return march_directional_ortho(base_slot, cascades, margin, m);
    }
    return march_directional_persp(base_slot, cascades, margin, m);
}

// Light of a directional light scattered toward the camera, summed over the samples.
fn directional_beam(light: ShaftLight, m: March) -> vec3<f32> {
    let base_slot = u32(max(light.spot_shadow.z, 0.0) + 0.5);
    let cascades = clamp(u32(light.spot_shadow.x + 0.5), 1u, 4u);
    let toward_sun = phase(dot(m.ray, normalize(light.dir_range.xyz)), u.params.w);
    return light.color_intensity.rgb
        * (light.color_intensity.w * toward_sun * march_directional(base_slot, cascades, m));
}

// Distances along the ray, measured from its closest point to the light, between which it can lie
// inside a spot light's cone and range (`x > y` when it never does). `h` is the vector from that
// closest point to the light and `axis` points back along the beam.
fn spot_interval(h: vec3<f32>, ray: vec3<f32>, axis: vec3<f32>, cos_outer: f32, range: f32) -> vec2<f32> {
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
    // A sample `s` along the ray is lit when `a - s * b > cos_outer * sqrt(h2 + s * s)`. Squared,
    // that is a quadratic in `s` which also holds in the mirrored cone behind the light.
    let a = dot(axis, h);
    let b = dot(axis, ray);
    let qa = b * b - cos_outer * cos_outer;
    // Cones of a half-angle near 90 degrees or more, and rays along the cone's surface, keep the
    // whole range: the per-sample test still rejects what lies outside.
    if cos_outer < 0.02 || abs(qa) < 1e-4 {
        return span;
    }
    // The error of the discriminant is taken to widen the interval.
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
        // Lit between the roots, unless they lie in the mirrored cone.
        if a - 0.5 * (s0 + s1) * b <= 0.0 {
            return vec2<f32>(1.0, -1.0);
        }
        return vec2<f32>(max(span.x, s1), min(span.y, s0));
    }
    // The ray crosses into the cone once and stays in it.
    if b > 0.0 {
        return vec2<f32>(span.x, min(span.y, s0));
    }
    return vec2<f32>(max(span.x, s1), span.y);
}

// Light of spot light `li` scattered toward the camera, summed over the samples inside its cone.
fn march_spot(li: u32, light: ShaftLight, m: March) -> vec3<f32> {
    let g = u.params.w;
    let axis = normalize(light.dir_range.xyz);
    let range = light.dir_range.w;
    let cos_outer = light.spot_shadow.y;
    let cos_inner = max(light.spot_shadow.x, cos_outer + 1e-4);
    let to_light = light.pos_kind.xyz - m.origin;
    let t_near = dot(to_light, m.ray);
    let h = to_light - m.ray * t_near;
    let span = spot_interval(h, m.ray, axis, cos_outer, range);
    if span.x > span.y {
        return vec3<f32>(0.0);
    }
    // First and past-the-end sample inside the interval, with one sample to spare on each side.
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
    let shadowed = light.spot_shadow.z >= -0.25;
    let slot = u.shadows[min(u32(max(light.spot_shadow.z, 0.0) + 0.5), 15u)];
    let p_start = m.p0 + m.dp * f32(first_i);
    var clip = slot.light_view_proj * vec4<f32>(p_start, 1.0);
    let dclip = slot.light_view_proj * vec4<f32>(m.dp, 0.0);
    let gobo_slot = shaft_gobo_slot(li);
    var gobo_clip = vec4<f32>(0.0);
    var gobo_dclip = vec4<f32>(0.0);
    var gobo_rect = vec4<f32>(0.0);
    var gobo_half_texel = vec2<f32>(0.0);
    if gobo_slot >= 0 {
        let g = u.gobos[min(u32(gobo_slot), 7u)];
        gobo_rect = g.atlas_rect;
        gobo_clip = g.light_view_proj * vec4<f32>(p_start, 1.0);
        gobo_dclip = g.light_view_proj * vec4<f32>(m.dp, 0.0);
        let gdims = vec2<f32>(max(textureDimensions(gobo_atlas, 0), vec2<u32>(1u)));
        gobo_half_texel = vec2<f32>(0.5) / gdims;
    }
    var atten = m.atten0 * exp(-u.params.x * m.step_len * f32(first_i));
    var sum = vec3<f32>(0.0);
    for (var i: u32 = first_i; i < end_i; i = i + 1u) {
        let s = s_first + m.step_len * f32(i);
        let dist2 = h2 + s * s;
        let inv_dist = inverseSqrt(max(dist2, 1e-8));
        let cos_theta = (axis_h - s * axis_ray) * inv_dist;
        if cos_theta > cos_outer {
            let cone = smoothstep(cos_outer, cos_inner, cos_theta);
            let falloff = distance_attenuation_sq(dist2, range) * cone;
            var vis = falloff;
            if shadowed && falloff > 0.0 {
                vis *= slot_light_clip(clip, slot.atlas_rect_bias, 0.0, m.half_texel).x;
            }
            if vis > 0.0 {
                var beam = vec3<f32>(vis * phase(-s * inv_dist, g) * atten);
                if gobo_slot >= 0 {
                    beam *= sample_shaft_gobo_clip(gobo_clip, gobo_rect, gobo_half_texel);
                }
                sum += beam;
            }
        }
        clip += dclip;
        if gobo_slot >= 0 {
            gobo_clip += gobo_dclip;
        }
        atten *= m.atten_step;
    }
    return sum * (light.color_intensity.rgb * light.color_intensity.w);
}

@fragment
fn fs_march(in: FsOut) -> @location(0) vec4<f32> {
    let half_px = clamp_half(vec2<i32>(in.position.xy));
    let px = full_px(half_px);
    let depth = load_depth(px);
    let out_alpha = min(view_distance(depth), 65500.0);
    // Optional sky masking: suppress volumetric scatter on unoccluded sky / far-plane pixels.
    if u.params2.z > 0.5 && depth >= 0.99999 {
        return vec4<f32>(0.0, 0.0, 0.0, out_alpha);
    }
    let uv = (vec2<f32>(px) + vec2<f32>(0.5)) * u.viewport.zw;
    let origin = world_at(uv, 0.0);
    let span = world_at(uv, depth) - origin;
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
    let half_texel = vec2<f32>(0.5) / vec2<f32>(max(textureDimensions(shadow_atlas), vec2<u32>(1u)));

    // Spatiotemporal Blue-Noise (STBN) raymarch start-offset jitter converges in 2-4 frames
    // without screen-space diagonal IGN striping or contour banding.
    let stbn_jitter = shaft_stbn_1d(vec2<u32>(half_px), u32(max(u.temporal.x, 0.0) + 0.5));
    let haze_t0 = stbn_jitter * step_len;
    let t0 = t_start + haze_t0;
    let m = March(
        origin,
        ray,
        origin + ray * t0,
        ray * step_len,
        t0,
        step_len,
        steps,
        exp(-density * haze_t0),
        exp(-density * step_len),
        half_texel,
    );
    let scale = density * step_len * u.params2.x;
    let count = min(u32(u.params2.y), 4u);
    // One sun alone is the common case, and costs a fifth less outside the loop over the lights.
    if count == 1u && u.lights[0].pos_kind.w < 0.5 {
        return vec4<f32>(directional_beam(u.lights[0], m) * scale, out_alpha);
    }
    var sum = vec3<f32>(0.0);
    for (var li: u32 = 0u; li < count; li = li + 1u) {
        let light = u.lights[li];
        if light.pos_kind.w < 0.5 {
            sum += directional_beam(light, m);
        } else {
            sum += march_spot(li, light, m);
        }
    }
    return vec4<f32>(sum * scale, out_alpha);
}
"#;

/// Depth-aware separable bilateral blur smoothing the half-resolution IGN-jittered march.
/// Reads linear view distance directly from `.a` of the `Rgba16Float` source texture with zero
/// full-resolution MSAA depth texture reads.
pub(super) const SHAFT_BLUR_WGSL: &str = r#"
@group(0) @binding(2) var src_tex: texture_2d<f32>;

const SHAFT_BLUR_FALLOFF_4: vec4<f32> = vec4<f32>(0.8025188, 0.8025188, 0.4147829, 0.4147829);
const SHAFT_BLUR_FALLOFF_2: vec2<f32> = vec2<f32>(0.1380692, 0.1380692);

fn blur(center_px: vec2<i32>, axis: vec2<i32>) -> vec4<f32> {
    let c0 = textureLoad(src_tex, center_px, 0);
    let center = c0.a;
    let inv_tol = 1.0 / (0.08 * center + 0.02);

    let t_m1 = textureLoad(src_tex, clamp_half(center_px - axis), 0);
    let t_p1 = textureLoad(src_tex, clamp_half(center_px + axis), 0);
    let t_m2 = textureLoad(src_tex, clamp_half(center_px - axis * 2), 0);
    let t_p2 = textureLoad(src_tex, clamp_half(center_px + axis * 2), 0);
    let t_m3 = textureLoad(src_tex, clamp_half(center_px - axis * 3), 0);
    let t_p3 = textureLoad(src_tex, clamp_half(center_px + axis * 3), 0);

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
pub(super) const SHAFT_BLUR_TEMPORAL_WGSL: &str = r#"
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
pub(super) const SHAFT_COMPOSITE_WGSL: &str = r#"
@group(0) @binding(2) var shaft_tex: texture_2d<f32>;

@fragment
fn fs_composite(in: FsOut) -> @location(0) vec4<f32> {
    let px = vec2<i32>(in.position.xy);
    let depth = load_depth(px);
    if u.params2.z > 0.5 && depth >= 0.99999 {
        return vec4<f32>(0.0);
    }
    let center = view_distance(depth);

    let pos = (vec2<f32>(px) + vec2<f32>(0.5)) * 0.5 - vec2<f32>(0.5);
    let base_f = floor(pos);
    let base = vec2<i32>(base_f);
    let f = pos - base_f;

    let s00 = textureLoad(shaft_tex, clamp_half(base), 0);
    let s10 = textureLoad(shaft_tex, clamp_half(base + vec2<i32>(1, 0)), 0);
    let s01 = textureLoad(shaft_tex, clamp_half(base + vec2<i32>(0, 1)), 0);
    let s11 = textureLoad(shaft_tex, clamp_half(base + vec2<i32>(1, 1)), 0);

    let wx0 = 1.0 - f.x;
    let wy0 = 1.0 - f.y;
    let b = vec4<f32>(wx0 * wy0, f.x * wy0, wx0 * f.y, f.x * f.y);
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

#[cfg(test)]
mod tests {
    use glam::Vec3;
    use relic_core::math::hash;

    use super::*;
    use crate::post::shaders::{FULLSCREEN_VS_WGSL, SSAO_DEPTH_1X_DECL, SSAO_DEPTH_MSAA_DECL};

    #[test]
    fn all_light_shaft_wgsl_passes_validate() {
        for (depth_label, depth_decl) in
            [("1x", SSAO_DEPTH_1X_DECL), ("msaa", SSAO_DEPTH_MSAA_DECL)]
        {
            for (pass_label, body, needs_depth) in [
                ("march", SHAFT_MARCH_WGSL, true),
                ("blur", SHAFT_BLUR_WGSL, false),
                ("blur_temporal", SHAFT_BLUR_TEMPORAL_WGSL, true),
                ("composite", SHAFT_COMPOSITE_WGSL, true),
            ] {
                let src = if needs_depth {
                    format!("{FULLSCREEN_VS_WGSL}\n{depth_decl}\n{SHAFT_COMMON_WGSL}\n{body}")
                } else {
                    format!("{FULLSCREEN_VS_WGSL}\n{SHAFT_COMMON_WGSL}\n{body}")
                };
                rune_wgsl::parse_and_validate_with_caps(&src, rune_wgsl::WgslCapabilities::empty())
                    .unwrap_or_else(|e| {
                        panic!("shafts {pass_label} ({depth_label}) validation error: {e}")
                    });
            }
        }
    }

    /// `spot_interval` of [`SHAFT_MARCH_WGSL`], term by term.
    fn spot_interval(h: Vec3, ray: Vec3, axis: Vec3, cos_outer: f32, range: f32) -> (f32, f32) {
        const NEVER: (f32, f32) = (1.0, -1.0);
        let h2 = h.dot(h);
        let mut span = (-1e9_f32, 1e9_f32);
        if range > 0.0 {
            let half2 = range * range - h2;
            if half2 <= 0.0 {
                return NEVER;
            }
            span = (-half2.sqrt(), half2.sqrt());
        }
        let (a, b) = (axis.dot(h), axis.dot(ray));
        let qa = b * b - cos_outer * cos_outer;
        if cos_outer < 0.02 || qa.abs() < 1e-4 {
            return span;
        }
        let slack = 1e-5 * (a * a + h2);
        let disc = a * a + qa * h2 + if qa < 0.0 { slack } else { -slack };
        if disc <= 0.0 {
            return if qa < 0.0 { NEVER } else { span };
        }
        let root = cos_outer * disc.sqrt();
        let (s0, s1) = ((a * b - root) / qa, (a * b + root) / qa);
        if qa < 0.0 {
            if a - 0.5 * (s0 + s1) * b <= 0.0 {
                return NEVER;
            }
            return (span.0.max(s1), span.1.min(s0));
        }
        if b > 0.0 {
            (span.0, span.1.min(s0))
        } else {
            (span.0.max(s1), span.1)
        }
    }

    /// The march skips the samples outside the interval, so a lit sample outside it would cut a
    /// beam. It keeps one sample to spare on each side; this allows a tenth of one.
    #[test]
    fn a_spot_interval_holds_every_lit_sample_of_the_ray() {
        const STEP: f32 = 0.05;
        const SAMPLES: i32 = 400;
        let unit = |i: i32, salt: i32| hash(i, salt) * 2.0 - 1.0;
        let vector = |i, salt| Vec3::new(unit(i, salt), unit(i, salt + 1), unit(i, salt + 2));
        let (mut lit_rays, mut tight_rays) = (0, 0);
        for i in 0..4000 {
            let axis = vector(i, 0).normalize_or(Vec3::Y);
            let half_angle = 0.05 + 1.6 * hash(i, 9);
            let to_light = vector(i, 10) * 8.0;
            let ray = if i % 4 == 0 {
                // Along the cone's surface, where the quadratic degenerates.
                let side = axis.any_orthonormal_vector();
                -(axis * half_angle.cos() + side * half_angle.sin())
            } else {
                vector(i, 3).normalize_or(Vec3::X)
            };
            let cos_outer = half_angle.cos();
            let range = if i % 3 == 0 { 0.0 } else { 6.0 };
            let near = to_light.dot(ray);
            let h = to_light - ray * near;
            let (from, to) = spot_interval(h, ray, axis, cos_outer, range);
            let mut lit = 0;
            for j in 0..SAMPLES {
                let s = STEP * j as f32 - near;
                let toward = h - ray * s;
                let dist = toward.length();
                let inside = toward.dot(axis) > (cos_outer + 1e-5) * dist;
                if inside && (range <= 0.0 || dist < range) {
                    lit += 1;
                    assert!(
                        s > from - 0.1 * STEP && s < to + 0.1 * STEP,
                        "ray {i}: the sample at {s} is lit but outside {from}..{to}"
                    );
                }
            }
            lit_rays += i32::from(lit > 0);
            tight_rays += i32::from(lit == 0 && from > to);
        }
        assert!(
            lit_rays > 500 && tight_rays > 500,
            "{lit_rays} {tight_rays}"
        );
    }
}
