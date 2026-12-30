//! `@group(2)` surface-detail WGSL block (`DetailMap`, `Parallax`, `hex_tiling`,
//! `SurfaceWeathering`, and `MaterialLayer`) for the SSR surface prepass shader.

pub(super) const SURFACE_DETAIL_EXT_WGSL: &str = r#"
struct SurfaceDetail {
    detail_uv: vec4<f32>,
    detail: vec4<f32>,
    parallax: vec4<f32>,
    parallax_fade: vec4<f32>,
    weather_color_amount: vec4<f32>,
    weather_slope_height: vec4<f32>,
    weather_noise_rough_cavity: vec4<f32>,
    layer_color_coverage: vec4<f32>,
    layer_pbr_mode: vec4<f32>,
    layer_spatial: vec4<f32>,
    layer_surface: vec4<f32>,
};

fn ssr_weather_hash3(p: vec3<f32>) -> f32 {
    var q = fract(p * 0.1031);
    q += vec3<f32>(dot(q, q.zyx + vec3<f32>(31.32)));
    return fract((q.x + q.y) * q.z);
}

fn ssr_weather_noise3(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u_f = f * f * (vec3<f32>(3.0) - 2.0 * f);
    let n000 = ssr_weather_hash3(i + vec3<f32>(0.0, 0.0, 0.0));
    let n100 = ssr_weather_hash3(i + vec3<f32>(1.0, 0.0, 0.0));
    let n010 = ssr_weather_hash3(i + vec3<f32>(0.0, 1.0, 0.0));
    let n110 = ssr_weather_hash3(i + vec3<f32>(1.0, 1.0, 0.0));
    let n001 = ssr_weather_hash3(i + vec3<f32>(0.0, 0.0, 1.0));
    let n101 = ssr_weather_hash3(i + vec3<f32>(1.0, 0.0, 1.0));
    let n011 = ssr_weather_hash3(i + vec3<f32>(0.0, 1.0, 1.0));
    let n111 = ssr_weather_hash3(i + vec3<f32>(1.0, 1.0, 1.0));
    let nx00 = mix(n000, n100, u_f.x);
    let nx10 = mix(n010, n110, u_f.x);
    let nx01 = mix(n001, n101, u_f.x);
    let nx11 = mix(n011, n111, u_f.x);
    return mix(mix(nx00, nx10, u_f.y), mix(nx01, nx11, u_f.y), u_f.z);
}

fn ssr_layer_fbm3(p: vec3<f32>) -> f32 {
    return ssr_weather_noise3(p) * 0.55
        + ssr_weather_noise3(p * 2.13 + vec3<f32>(17.3, 9.1, 5.7)) * 0.30
        + ssr_weather_noise3(p * 4.47 + vec3<f32>(3.9, 23.7, 11.3)) * 0.15;
}

fn ssr_eval_material_layer(
    world_pos: vec3<f32>,
    mapped_n: vec3<f32>,
    geom_n: vec3<f32>,
    tex_height: f32,
    ao: f32,
    vertex_mask: f32,
) -> vec2<f32> {
    let coverage = clamp(surface_detail.layer_color_coverage.w, 0.0, 1.0);
    if coverage <= 1e-4 {
        return vec2<f32>(0.0, 0.0);
    }
    let mode_id = u32(surface_detail.layer_pbr_mode.z + 0.5);
    let contrast = clamp(surface_detail.layer_pbr_mode.w, 0.0, 1.0);
    let slope_th = surface_detail.layer_spatial.x;
    let height_span = surface_detail.layer_spatial.y;
    let noise_scale = surface_detail.layer_spatial.z;
    let raw_noise_str = clamp(surface_detail.layer_spatial.w, 0.0, 1.0);
    let noise_active = (noise_scale > 1e-4) && (raw_noise_str > 1e-4);
    var fbm_val = 0.5;
    var noise_str = 0.0;
    if noise_active {
        fbm_val = ssr_layer_fbm3(world_pos * noise_scale);
        noise_str = raw_noise_str;
    }
    let noise_signed = (fbm_val - 0.5) * 2.0 * noise_str;
    let h_base = clamp(min(tex_height, mix(1.0, clamp(ao, 0.0, 1.0), 0.65)), 0.0, 1.0);
    let n_up = clamp(mix(geom_n.y, mapped_n.y, 0.60), -1.0, 1.0);

    var w_raw = 0.0;
    if mode_id == 1u {
        let abs_span = max(abs(height_span), 0.02);
        let hy = world_pos.y + noise_signed * abs_span * 0.40;
        let s = smoothstep(slope_th - abs_span * 0.5, slope_th + abs_span * 0.5, hy);
        w_raw = select(1.0 - s, s, height_span >= 0.0) * coverage;
    } else if mode_id == 2u {
        let th_c = clamp(slope_th, -1.0, 1.0);
        let cavity = clamp((1.0 - h_base) * 0.85 + fbm_val * noise_str * 0.65, 0.0, 1.0);
        let gate = smoothstep(th_c - 0.18, th_c + 0.18, n_up);
        w_raw = clamp(cavity * gate * coverage * 1.35, 0.0, 1.0);
    } else if mode_id == 3u {
        let bias = clamp(slope_th, -1.0, 1.0);
        let shifted = clamp(vertex_mask, 0.0, 1.0) + noise_signed * 0.35 - bias * 0.5;
        w_raw = clamp(shifted, 0.0, 1.0) * coverage;
    } else {
        let th_s = clamp(slope_th, -1.0, 1.0);
        let softness = mix(0.45, 0.04, contrast);
        let sig = n_up + noise_signed * 0.45 + (1.0 - h_base) * 0.30;
        w_raw = smoothstep(th_s - softness, th_s + softness, sig) * coverage;
    }
    let h_adv = ((0.5 - h_base) * 0.5 + (fbm_val - 0.5) * noise_str * 0.5) * contrast;
    let biased = clamp(w_raw + h_adv * (4.0 * w_raw * (1.0 - w_raw)), 0.0, 1.0);
    let half_w = max(0.5 * (1.0 - contrast * 0.94), 0.015);
    let mask = smoothstep(0.5 - half_w, 0.5 + half_w, biased);
    let fringe = clamp(max(mask, biased * 1.15), 0.0, 1.0);
    let wet_add = clamp(fringe * clamp(surface_detail.layer_surface.y, 0.0, 1.0), 0.0, 1.0);
    return vec2<f32>(mask, wet_add);
}

@group(2) @binding(0) var detail_tex: texture_2d<f32>;
@group(2) @binding(1) var<uniform> surface_detail: SurfaceDetail;
@group(2) @binding(2) var detail_sampler: sampler;

const DETAIL_NEUTRAL: f32 = 128.0 / 255.0;
const MAX_PARALLAX_STEPS: u32 = 64u;
const PARALLAX_MIN_COS: f32 = 0.08;

fn sample_detail(uv: vec2<f32>, duv1: vec2<f32>, duv2: vec2<f32>) -> vec4<f32> {
    var texel = vec4<f32>(DETAIL_NEUTRAL, DETAIL_NEUTRAL, DETAIL_NEUTRAL, 1.0);
    if surface_detail.detail.w > 0.5 {
        let scale = surface_detail.detail_uv.xy;
        let detail_uv = uv * scale + surface_detail.detail_uv.zw;
        texel = textureSampleGrad(detail_tex, detail_sampler, detail_uv, duv1 * scale, duv2 * scale);
    }
    return texel;
}

fn detail_albedo(base: vec3<f32>, texel: vec4<f32>, weight: f32) -> vec3<f32> {
    let full = texel.r * (255.0 / 128.0);
    return base * (1.0 + (full - 1.0) * clamp(weight, 0.0, 1.0));
}

fn decode_detail_normal(texel: vec4<f32>, weight: f32) -> vec3<f32> {
    let xy = (texel.gb * 255.0 - vec2<f32>(128.0)) * (clamp(weight, 0.0, 1.0) / 127.0);
    let z = sqrt(max(1.0 - dot(xy, xy), 0.0));
    let n = vec3<f32>(xy, z);
    let len2 = dot(n, n);
    return select(vec3<f32>(0.0, 0.0, 1.0), n * inverseSqrt(len2), len2 > 1e-12);
}

fn blend_detail_normal(base: vec3<f32>, detail: vec3<f32>) -> vec3<f32> {
    let t = base + vec3<f32>(0.0, 0.0, 1.0);
    let d = detail * vec3<f32>(-1.0, -1.0, 1.0);
    return normalize(t * (dot(t, d) / t.z) - d);
}

fn perturb_normal_detailed(
    geom_n: vec3<f32>,
    dp1: vec3<f32>,
    dp2: vec3<f32>,
    duv1: vec2<f32>,
    duv2: vec2<f32>,
    map_rgb: vec3<f32>,
    normal_scale: f32,
    detail: vec3<f32>,
) -> vec3<f32> {
    let duv_len2 = dot(duv1, duv1) + dot(duv2, duv2);
    let det = duv1.x * duv2.y - duv1.y * duv2.x;
    if abs(det) <= 1e-6 * duv_len2 {
        return geom_n;
    }
    let sign_det = select(-1.0, 1.0, det >= 0.0);
    let pu = (dp1 * duv2.y - dp2 * duv1.y) * sign_det;
    let pv = (dp2 * duv1.x - dp1 * duv2.x) * sign_det;
    let t_ortho = pu - geom_n * dot(geom_n, pu);
    let b_ortho = pv - geom_n * dot(geom_n, pv);
    let t_len2 = dot(t_ortho, t_ortho);
    let b_len2 = dot(b_ortho, b_ortho);
    let frame_len2 = (dot(dp1, dp1) + dot(dp2, dp2)) * duv_len2;
    if t_len2 <= 1e-8 * frame_len2 || b_len2 <= 1e-8 * frame_len2 {
        return geom_n;
    }
    let t = t_ortho * inverseSqrt(t_len2);
    let b = b_ortho * inverseSqrt(b_len2);
    let base = normalize(vec3<f32>(
        (map_rgb.x * 2.0 - 1.0) * normal_scale,
        (map_rgb.y * 2.0 - 1.0) * normal_scale,
        max(map_rgb.z * 2.0 - 1.0, 1e-3),
    ));
    let ts_n = blend_detail_normal(base, detail);
    return normalize(t * ts_n.x + b * ts_n.y + geom_n * ts_n.z);
}

fn parallax_fade(distance: f32) -> f32 {
    let start = surface_detail.parallax_fade.x;
    let end = surface_detail.parallax_fade.y;
    let span = end - start;
    if span <= 0.0 {
        return select(0.0, 1.0, distance < end);
    }
    let t = clamp((distance - start) / span, 0.0, 1.0);
    return 1.0 - t * t * (3.0 - 2.0 * t);
}

fn parallax_steps(cos_view: f32) -> u32 {
    let min_steps = surface_detail.parallax.y;
    let max_steps = surface_detail.parallax.z;
    let steps = floor(max_steps + (min_steps - max_steps) * clamp(cos_view, 0.0, 1.0) + 0.5);
    return clamp(u32(steps), 1u, MAX_PARALLAX_STEPS);
}

fn parallax_depth(uv: vec2<f32>, duv1: vec2<f32>, duv2: vec2<f32>) -> f32 {
    let lod_scale = exp2(u.irr_fog.y);
    return 1.0 - textureSampleGrad(normal_tex, mat_sampler, uv, duv1 * lod_scale, duv2 * lod_scale).a;
}

fn parallax_march(
    uv: vec2<f32>,
    shift: vec2<f32>,
    steps: u32,
    duv1: vec2<f32>,
    duv2: vec2<f32>,
) -> vec2<f32> {
    let layer = 1.0 / f32(steps);
    let delta = shift * layer;
    var at = uv;
    var depth = 0.0;
    var below = parallax_depth(at, duv1, duv2);
    var prev_at = at;
    var prev_depth = depth;
    var prev_below = below;
    for (var i = 0u; i < steps; i = i + 1u) {
        if depth >= below {
            break;
        }
        prev_at = at;
        prev_depth = depth;
        prev_below = below;
        at = at + delta;
        depth = depth + layer;
        below = parallax_depth(at, duv1, duv2);
    }
    let after = below - depth;
    let before = prev_below - prev_depth;
    let denom = after - before;
    let refined = abs(denom) > 1e-6;
    let back = select(0.0, clamp(after / select(1.0, denom, refined), 0.0, 1.0), refined);
    return mix(at, prev_at, back);
}

fn parallax_uv(
    uv: vec2<f32>,
    world_pos: vec3<f32>,
    n: vec3<f32>,
    dp1: vec3<f32>,
    dp2: vec3<f32>,
    duv1: vec2<f32>,
    duv2: vec2<f32>,
) -> vec2<f32> {
    var result = uv;
    let scale = surface_detail.parallax.x;
    if scale > 0.0 {
        let to_eye = u.camera_pos.xyz - world_pos;
        let distance = length(to_eye);
        let v = to_eye / max(distance, 1e-6);
        let cos_view = dot(v, n);
        let fade = parallax_fade(distance);
        let sigma_x = cross(dp2, n);
        let sigma_y = cross(n, dp1);
        let det = dot(dp1, sigma_x);
        if fade > 0.0 && cos_view > 0.0 && abs(det) > 1e-30 {
            let grad_u = (sigma_x * duv1.x + sigma_y * duv2.x) / det;
            let grad_v = (sigma_x * duv1.y + sigma_y * duv2.y) / det;
            let len_u = length(grad_u);
            let len_v = length(grad_v);
            if min(len_u, len_v) > 1e-4 * max(len_u, len_v) {
                let repeat = inverseSqrt(len_u * len_v);
                let along = v - n * cos_view;
                let toward_eye = vec2<f32>(dot(along, grad_u), dot(along, grad_v)) * repeat;
                let shift = -toward_eye / max(cos_view, PARALLAX_MIN_COS) * (scale * fade);
                result = parallax_march(uv, shift, parallax_steps(cos_view), duv1, duv2);
            }
        }
    }
    return result;
}

struct HexTileSetup {
    uv1: vec2<f32>,
    uv2: vec2<f32>,
    uv3: vec2<f32>,
    gx1: vec2<f32>,
    gy1: vec2<f32>,
    gx2: vec2<f32>,
    gy2: vec2<f32>,
    gx3: vec2<f32>,
    gy3: vec2<f32>,
    cs1: vec2<f32>,
    cs2: vec2<f32>,
    cs3: vec2<f32>,
    weights: vec3<f32>,
};

fn hex_hash3(v: vec2<f32>) -> vec3<f32> {
    let p = vec2<i32>(floor(v + vec2<f32>(0.5)));
    var h = bitcast<vec3<u32>>(vec3<i32>(p.x, p.y, ((p.x * 73856093) ^ (p.y * 19349663))));
    h = h * 1664525u + vec3<u32>(1013904223u);
    h.x += h.y * h.z;
    h.y += h.z * h.x;
    h.z += h.x * h.y;
    h = (h ^ (h >> vec3<u32>(16u)));
    h.x += h.y * h.z;
    h.y += h.z * h.x;
    h.z += h.x * h.y;
    return vec3<f32>(h & vec3<u32>(0x00ffffffu)) * (1.0 / 16777216.0);
}

fn hex_rot2(v: vec2<f32>, cs: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(v.x * cs.x - v.y * cs.y, v.x * cs.y + v.y * cs.x);
}

fn hex_inv_rot2(v: vec2<f32>, cs: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(v.x * cs.x + v.y * cs.y, -v.x * cs.y + v.y * cs.x);
}

fn hex_tile_setup(uv: vec2<f32>, gx: vec2<f32>, gy: vec2<f32>) -> HexTileSetup {
    let s = vec2<f32>(uv.x - uv.y * 0.57735027, uv.y * 1.15470054);
    let base_id = floor(s);
    let f = s - base_id;
    let z = 1.0 - f.x - f.y;

    var v1: vec2<f32>;
    var v2: vec2<f32>;
    var v3: vec2<f32>;
    var w: vec3<f32>;
    if z > 0.0 {
        v1 = base_id;
        v2 = base_id + vec2<f32>(1.0, 0.0);
        v3 = base_id + vec2<f32>(0.0, 1.0);
        w = vec3<f32>(z, f.x, f.y);
    } else {
        v1 = base_id + vec2<f32>(1.0, 1.0);
        v2 = base_id + vec2<f32>(1.0, 0.0);
        v3 = base_id + vec2<f32>(0.0, 1.0);
        w = vec3<f32>(-z, 1.0 - f.y, 1.0 - f.x);
    }
    let w_pow = pow(max(w, vec3<f32>(1e-5)), vec3<f32>(7.0));
    let weights = w_pow / (w_pow.x + w_pow.y + w_pow.z);

    let h1 = hex_hash3(v1);
    let h2 = hex_hash3(v2);
    let h3 = hex_hash3(v3);
    let a1 = h1.z * TAU;
    let a2 = h2.z * TAU;
    let a3 = h3.z * TAU;

    var out: HexTileSetup;
    out.cs1 = vec2<f32>(cos(a1), sin(a1));
    out.cs2 = vec2<f32>(cos(a2), sin(a2));
    out.cs3 = vec2<f32>(cos(a3), sin(a3));
    out.uv1 = hex_rot2(uv, out.cs1) + h1.xy;
    out.uv2 = hex_rot2(uv, out.cs2) + h2.xy;
    out.uv3 = hex_rot2(uv, out.cs3) + h3.xy;
    out.gx1 = hex_rot2(gx, out.cs1);
    out.gy1 = hex_rot2(gy, out.cs1);
    out.gx2 = hex_rot2(gx, out.cs2);
    out.gy2 = hex_rot2(gy, out.cs2);
    out.gx3 = hex_rot2(gx, out.cs3);
    out.gy3 = hex_rot2(gy, out.cs3);
    out.weights = weights;
    return out;
}

fn hex_sample_rgba(tex: texture_2d<f32>, samp: sampler, ht: HexTileSetup) -> vec4<f32> {
    let c1 = textureSampleGrad(tex, samp, ht.uv1, ht.gx1, ht.gy1);
    let c2 = textureSampleGrad(tex, samp, ht.uv2, ht.gx2, ht.gy2);
    let c3 = textureSampleGrad(tex, samp, ht.uv3, ht.gx3, ht.gy3);
    return c1 * ht.weights.x + c2 * ht.weights.y + c3 * ht.weights.z;
}

fn hex_sample_normal(tex: texture_2d<f32>, samp: sampler, ht: HexTileSetup) -> vec4<f32> {
    let t1 = textureSampleGrad(tex, samp, ht.uv1, ht.gx1, ht.gy1);
    let t2 = textureSampleGrad(tex, samp, ht.uv2, ht.gx2, ht.gy2);
    let t3 = textureSampleGrad(tex, samp, ht.uv3, ht.gx3, ht.gy3);
    let n1 = vec3<f32>(hex_inv_rot2(t1.xy * 2.0 - vec2<f32>(1.0), ht.cs1), t1.z * 2.0 - 1.0);
    let n2 = vec3<f32>(hex_inv_rot2(t2.xy * 2.0 - vec2<f32>(1.0), ht.cs2), t2.z * 2.0 - 1.0);
    let n3 = vec3<f32>(hex_inv_rot2(t3.xy * 2.0 - vec2<f32>(1.0), ht.cs3), t3.z * 2.0 - 1.0);
    let blended = normalize(n1 * ht.weights.x + n2 * ht.weights.y + n3 * ht.weights.z);
    let height = t1.a * ht.weights.x + t2.a * ht.weights.y + t3.a * ht.weights.z;
    return vec4<f32>(blended * 0.5 + vec3<f32>(0.5), height);
}
"#;
