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
    // [intensity, light_count, sky_mask, 0.0]
    params2: vec4<f32>,
    // [frame_phase, temporal_blend, history_valid, 0.0]
    temporal: vec4<f32>,
    depth_lin: vec4<f32>,
    // [min_x, min_y, min_z, enabled]
    bounds_min: vec4<f32>,
    // [max_x, max_y, max_z, 0.0]
    bounds_max: vec4<f32>,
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

fn half_distance(half_px: vec2<i32>) -> f32 {
    return view_distance(load_depth(full_px(clamp_half(half_px))));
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

fn shaft_gobo_slot(light_idx: u32) -> i32 {
    switch (light_idx & 3u) {
        case 0u: { return u.light_gobo_slots.x; }
        case 1u: { return u.light_gobo_slots.y; }
        case 2u: { return u.light_gobo_slots.z; }
        default: { return u.light_gobo_slots.w; }
    }
}

fn sample_shaft_gobo(slot_idx: u32, p: vec3<f32>) -> vec3<f32> {
    let slot = u.gobos[min(slot_idx, 7u)];
    let tile_size = slot.atlas_rect.z;
    if slot.atlas_rect.w < 0.5 || tile_size <= 0.0 {
        return vec3<f32>(1.0);
    }
    let clip = slot.light_view_proj * vec4<f32>(p, 1.0);
    if clip.w <= 1e-5 {
        return vec3<f32>(0.0);
    }
    let ndc = clip.xy / clip.w;
    let local_uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if local_uv.x < 0.0 || local_uv.x > 1.0 || local_uv.y < 0.0 || local_uv.y > 1.0 {
        return vec3<f32>(0.0);
    }
    let tile_min = slot.atlas_rect.xy;
    let dims = vec2<f32>(max(textureDimensions(gobo_atlas, 0), vec2<u32>(1u)));
    let half_texel = vec2<f32>(0.5) / dims;
    let uv = clamp(
        tile_min + local_uv * tile_size,
        tile_min + half_texel,
        tile_min + vec2<f32>(tile_size) - half_texel,
    );
    let texel = textureSampleLevel(gobo_atlas, gobo_sampler, uv, 0.0);
    return max(texel.rgb, vec3<f32>(0.0)) * clamp(texel.a, 0.0, 1.0);
}

// `x` = fraction of light reaching `p` through shadow slot `idx`; `y` = 1.0 when `p` lies inside
// the slot's frustum by `margin`, 0.5 when it lies past the far side but inside it sideways, and
// 0.0 otherwise. Past the far side compares at the far plane, so the casters the slot recorded
// still shadow it; in front of the near side or beside the frustum is lit.
fn slot_light(idx: u32, p: vec3<f32>, margin: f32) -> vec2<f32> {
    let slot = u.shadows[min(idx, 15u)];
    let tile_size = slot.atlas_rect_bias.z;
    let clip = slot.light_view_proj * vec4<f32>(p, 1.0);
    if tile_size <= 0.0 || clip.w <= 1e-6 {
        return vec2<f32>(1.0, 0.0);
    }
    let ndc = clip.xyz / clip.w;
    let local_uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    let lo = margin;
    let hi = 1.0 - margin;
    if local_uv.x < lo || local_uv.x > hi || local_uv.y < lo || local_uv.y > hi || ndc.z < lo {
        return vec2<f32>(1.0, 0.0);
    }
    let tile_min = slot.atlas_rect_bias.xy;
    let half_texel = 0.5 / vec2<f32>(textureDimensions(shadow_atlas));
    let uv = clamp(
        tile_min + local_uv * tile_size,
        tile_min + half_texel,
        tile_min + vec2<f32>(tile_size) - half_texel,
    );
    let ref_depth = clamp(ndc.z - slot.atlas_rect_bias.w, 0.0, 1.0);
    let lit = textureSampleCompareLevel(shadow_atlas, shadow_sampler, uv, ref_depth);
    return vec2<f32>(lit, select(1.0, 0.5, ndc.z > hi));
}

// Light reaching `p` from a directional light: the first cascade that contains it decides, then
// the first one it lies past the far side of.
fn directional_light(base_slot: u32, cascades: u32, p: vec3<f32>) -> f32 {
    var past_far = vec2<f32>(1.0, 0.0);
    for (var c: u32 = 0u; c < cascades; c = c + 1u) {
        let lit = slot_light(base_slot + c, p, select(0.0, 0.02, cascades > 1u));
        if lit.y > 0.75 {
            return lit.x;
        }
        if lit.y > 0.25 && past_far.y < 0.25 {
            past_far = lit;
        }
    }
    return past_far.x;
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
    return (1.0 - g2) / pow(max(1.0 + g2 - 2.0 * g * cos_theta, 1e-4), 1.5);
}

// Light scattered toward the camera at `p` along the unit view ray `ray`.
fn scattered(p: vec3<f32>, ray: vec3<f32>) -> vec3<f32> {
    let g = u.params.w;
    let count = u32(u.params2.y);
    var sum = vec3<f32>(0.0);
    for (var i: u32 = 0u; i < count; i = i + 1u) {
        let light = u.lights[i];
        let radiance = light.color_intensity.rgb * light.color_intensity.w;
        if light.pos_kind.w < 0.5 {
            let slot = u32(max(light.spot_shadow.z, 0.0) + 0.5);
            let l = normalize(light.dir_range.xyz);
            let cascades = clamp(u32(light.spot_shadow.x + 0.5), 1u, 4u);
            sum += radiance * (directional_light(slot, cascades, p) * phase(dot(ray, l), g));
        } else {
            let to_light = light.pos_kind.xyz - p;
            let dist2 = dot(to_light, to_light);
            let l = to_light * inverseSqrt(max(dist2, 1e-8));
            let cos_outer = light.spot_shadow.y;
            let cos_theta = dot(l, normalize(light.dir_range.xyz));
            if cos_theta <= cos_outer {
                continue;
            }
            let cone = smoothstep(cos_outer, max(light.spot_shadow.x, cos_outer + 1e-4), cos_theta);
            let falloff = distance_attenuation_sq(dist2, light.dir_range.w) * cone;
            if falloff <= 0.0 {
                continue;
            }
            var vis = 1.0;
            if light.spot_shadow.z >= -0.25 {
                let slot = u32(light.spot_shadow.z + 0.5);
                vis = slot_light(slot, p, 0.0).x;
            }
            if vis <= 0.0 {
                continue;
            }
            var beam = radiance * (falloff * vis * phase(dot(ray, l), g));
            let gobo_slot = shaft_gobo_slot(i);
            if gobo_slot >= 0 {
                beam *= sample_shaft_gobo(u32(gobo_slot), p);
            }
            sum += beam;
        }
    }
    return sum;
}

@fragment
fn fs_march(in: FsOut) -> @location(0) vec4<f32> {
    let half_px = clamp_half(vec2<i32>(in.position.xy));
    let px = full_px(half_px);
    let depth = load_depth(px);
    // Optional sky masking: suppress volumetric scatter on unoccluded sky / far-plane pixels.
    if u.params2.z > 0.5 && depth >= 0.99999 {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    let uv = (vec2<f32>(px) + vec2<f32>(0.5)) * u.viewport.zw;
    let origin = world_at(uv, 0.0);
    let span = world_at(uv, depth) - origin;
    let span_len = length(span);
    if span_len <= 1e-5 {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    let ray = span / span_len;
    var t_start = 0.0;
    var t_end = min(span_len, u.params.y);
    if u.bounds_min.w > 0.5 {
        let hit = intersect_aabb(origin, ray, u.bounds_min.xyz, u.bounds_max.xyz);
        t_start = max(t_start, hit.x);
        t_end = min(t_end, hit.y);
        if t_end <= t_start + 1e-5 {
            return vec4<f32>(0.0, 0.0, 0.0, 1.0);
        }
    }
    let density = u.params.x;
    let steps = u32(clamp(u.params.z, 1.0, 64.0));
    let step_len = (t_end - t_start) / f32(steps);

    // Interleaved gradient noise shifts each pixel's samples so banding turns into fine grain.
    // When temporal accumulation is active, `u.temporal.x` advances the IGN phase each frame.
    let jitter_px = vec2<f32>(half_px) + vec2<f32>(5.588238 * u.temporal.x);
    let ign = fract(52.9829189 * fract(0.06711056 * jitter_px.x + 0.00583715 * jitter_px.y));
    var sum = vec3<f32>(0.0);
    for (var i: u32 = 0u; i < steps; i = i + 1u) {
        let haze_t = (f32(i) + ign) * step_len;
        let t = t_start + haze_t;
        sum += scattered(origin + ray * t, ray) * exp(-density * haze_t);
    }
    return vec4<f32>(sum * (density * step_len * u.params2.x), 1.0);
}
"#;

/// Depth-aware separable bilateral blur smoothing the half-resolution IGN-jittered march.
pub(super) const SHAFT_BLUR_WGSL: &str = r#"
@group(0) @binding(2) var src_tex: texture_2d<f32>;

fn blur(center_px: vec2<i32>, axis: vec2<i32>) -> vec4<f32> {
    let center = half_distance(center_px);
    var sum = textureLoad(src_tex, center_px, 0).rgb;
    var weight = 1.0;
    for (var i: i32 = 1; i <= 3; i = i + 1) {
        let falloff = exp(-0.22 * f32(i * i));
        for (var side: i32 = -1; side <= 1; side = side + 2) {
            let tap = clamp_half(center_px + axis * (i * side));
            let w = falloff * depth_weight(center, half_distance(tap));
            sum += textureLoad(src_tex, tap, 0).rgb * w;
            weight += w;
        }
    }
    return vec4<f32>(sum / weight, 1.0);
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

@fragment
fn fs_blur_v_temporal(in: FsOut) -> @location(0) vec4<f32> {
    let half_px = clamp_half(vec2<i32>(in.position.xy));
    let center_dist = half_distance(half_px);
    var sum = textureLoad(src_tex, half_px, 0).rgb;
    var weight = 1.0;
    for (var i: i32 = 1; i <= 3; i = i + 1) {
        let falloff = exp(-0.22 * f32(i * i));
        for (var side: i32 = -1; side <= 1; side = side + 2) {
            let tap = clamp_half(half_px + vec2<i32>(0, i * side));
            let w = falloff * depth_weight(center_dist, half_distance(tap));
            sum += textureLoad(src_tex, tap, 0).rgb * w;
            weight += w;
        }
    }
    let current = sum / weight;
    if u.temporal.z < 0.5 || u.temporal.y <= 0.0 {
        return vec4<f32>(current, 1.0);
    }

    let full = full_px(half_px);
    let depth = load_depth(full);
    let uv = (vec2<f32>(full) + vec2<f32>(0.5)) * u.viewport.zw;
    let world_pos = world_at(uv, depth);
    let prev_clip = u.prev_view_proj * vec4<f32>(world_pos, 1.0);
    if prev_clip.w <= 1e-6 {
        return vec4<f32>(current, 1.0);
    }
    let prev_ndc = prev_clip.xy / prev_clip.w;
    let prev_uv = vec2<f32>(prev_ndc.x * 0.5 + 0.5, 0.5 - prev_ndc.y * 0.5);
    if prev_uv.x < 0.0 || prev_uv.x > 1.0 || prev_uv.y < 0.0 || prev_uv.y > 1.0 {
        return vec4<f32>(current, 1.0);
    }

    // Variance-guided 3x3 spatial neighborhood clamp around `current` prevents disocclusion
    // ghosting without passing vertical IGN step variance through tight min/max bounds.
    var m1 = vec3<f32>(0.0);
    var m2 = vec3<f32>(0.0);
    for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
        for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
            let s = textureLoad(src_tex, clamp_half(half_px + vec2<i32>(dx, dy)), 0).rgb;
            m1 += s;
            m2 += s * s;
        }
    }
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
    return vec4<f32>(blended, 1.0);
}
"#;

/// Depth-aware bilinear upsample adding the blurred light shafts onto the HDR scene color.
pub(super) const SHAFT_COMPOSITE_WGSL: &str = r#"
@group(0) @binding(2) var shaft_tex: texture_2d<f32>;
@group(0) @binding(3) var color_tex: texture_2d<f32>;

@fragment
fn fs_composite(in: FsOut) -> @location(0) vec4<f32> {
    let px = vec2<i32>(in.position.xy);
    let color = textureLoad(color_tex, px, 0);
    let depth = load_depth(px);
    if u.params2.z > 0.5 && depth >= 0.99999 {
        return vec4<f32>(max(color.rgb, vec3<f32>(0.0)), color.a);
    }
    let center = view_distance(depth);

    // Bilinear upsample that favors half-resolution texels on the same surface as this pixel.
    let pos = (vec2<f32>(px) + vec2<f32>(0.5)) * 0.5 - vec2<f32>(0.5);
    let base = vec2<i32>(floor(pos));
    let f = pos - floor(pos);
    var sum = vec3<f32>(0.0);
    var weight = 0.0;
    var plain = vec3<f32>(0.0);
    for (var j: i32 = 0; j <= 1; j = j + 1) {
        for (var i: i32 = 0; i <= 1; i = i + 1) {
            let tap = clamp_half(base + vec2<i32>(i, j));
            let bilinear = select(1.0 - f.x, f.x, i == 1) * select(1.0 - f.y, f.y, j == 1);
            let shaft = textureLoad(shaft_tex, tap, 0).rgb;
            let w = bilinear * depth_weight(center, half_distance(tap));
            sum += shaft * w;
            weight += w;
            plain += shaft * bilinear;
        }
    }
    let shafts = select(plain, sum / max(weight, 1e-5), weight > 1e-3);
    return vec4<f32>(max(color.rgb, vec3<f32>(0.0)) + shafts, color.a);
}
"#;
