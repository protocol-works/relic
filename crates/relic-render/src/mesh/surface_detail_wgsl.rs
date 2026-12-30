//! The surface-detail variant of the lit fragment stage: [`relic_core::DetailMap`] and
//! [`relic_core::Parallax`]. [`super::wgsl::mesh_fragment_wgsl`] splices these in place of the
//! base material reads when a pipeline asks for it
//! ([`super::MeshPipelineKey::with_surface_detail`]); without it none of this is compiled in.
//!
//! The math mirrors `relic_core::material::surface_detail`, which is tested on the CPU.

/// The material reads of the base shader: every map at the interpolated UV, in uniform control
/// flow before any `discard` or per-instance branch.
pub(crate) const BASE_SAMPLES_WGSL: &str = r#"    // CRITICAL PORTABILITY: sample bound material textures and compute screen-space derivatives
    // unconditionally in uniform control flow BEFORE any discard or per-instance branch.
    // `lightmap_params.z` bits `1..=5` encode which of `[albedo, normal, roughness, emissive, ao]`
    // are unbound 1×1 fallbacks and bit `6` (`64u`) marks `emissive_tex == albedo_tex` (uniform
    // across the draw call), skipping wasted or duplicate texture fetches.
    let mat_skip = u32(lightmap_params.z + 0.5);
    var albedo_sample = vec4<f32>(1.0);
    var normal_sample = vec4<f32>(128.0 / 255.0, 128.0 / 255.0, 1.0, 1.0);
    var roughness_sample = vec4<f32>(1.0);
    var emissive_sample = vec4<f32>(1.0);
    var ao_sample = vec4<f32>(1.0);
    let lod_bias = u.irr_fog.y;
    if (lod_bias == 0.0) {
        if ((mat_skip & 2u) == 0u) { albedo_sample = textureSample(albedo_tex, mat_sampler, in.uv); }
        if ((mat_skip & 4u) == 0u) { normal_sample = textureSample(normal_tex, mat_sampler, in.uv); }
        if ((mat_skip & 8u) == 0u) { roughness_sample = textureSample(roughness_tex, mat_sampler, in.uv); }
        if ((mat_skip & 80u) == 0u) { emissive_sample = textureSample(emissive_tex, mat_sampler, in.uv); }
        if ((mat_skip & 32u) == 0u) { ao_sample = textureSample(ao_tex, mat_sampler, in.uv); }
    } else {
        if ((mat_skip & 2u) == 0u) { albedo_sample = textureSampleBias(albedo_tex, mat_sampler, in.uv, lod_bias); }
        if ((mat_skip & 4u) == 0u) { normal_sample = textureSampleBias(normal_tex, mat_sampler, in.uv, lod_bias); }
        if ((mat_skip & 8u) == 0u) { roughness_sample = textureSampleBias(roughness_tex, mat_sampler, in.uv, lod_bias); }
        if ((mat_skip & 80u) == 0u) { emissive_sample = textureSampleBias(emissive_tex, mat_sampler, in.uv, lod_bias); }
        if ((mat_skip & 32u) == 0u) { ao_sample = textureSampleBias(ao_tex, mat_sampler, in.uv, lod_bias); }
    }
    if ((mat_skip & 64u) != 0u) { emissive_sample = albedo_sample; }
    let lightmap_sample = sample_lightmap(in.lightmap_uv);
    let dp1 = dpdx(in.world_pos);
    let dp2 = dpdy(in.world_pos);
    let duv1 = dpdx(in.uv);
    let duv2 = dpdy(in.uv);
    let unit_world_n = normalize(in.world_normal);
    // Specular AA: the shading normal varies across a pixel with the surface's curvature and
    // with the normal map's relief. The perturbed normal is only built inside per-instance
    // branches, so its relief enters through the tangent-space slope derivatives (decoded
    // `* 2 - 1`, times `normal_scale`), taken here in uniform control flow. Only the squared
    // lengths are read, so each part keeps its own components.
    let curve1 = dpdx(unit_world_n);
    let curve2 = dpdy(unit_world_n);
    let relief_k = 2.0 * in.mat_params.w;
    let dn1 = vec3<f32>(length(curve1), dpdx(normal_sample.xy) * relief_k);
    let dn2 = vec3<f32>(length(curve2), dpdy(normal_sample.xy) * relief_k);"#;

/// The base albedo.
pub(crate) const BASE_ALBEDO_WGSL: &str =
    "    var albedo = in.color_metallic.rgb * albedo_sample.rgb;";

/// The base shading normal (skips cotangent-frame construction when no normal map is bound).
pub(crate) const BASE_NORMAL_WGSL: &str = r#"        var mapped_n = geom_n;
        if ((mat_skip & 4u) == 0u) {
            mapped_n = perturb_normal(geom_n, dp1, dp2, duv1, duv2, normal_sample.rgb, normal_scale);
        }"#;

/// The surface-detail reads: derivatives and the lightmap first, in uniform control flow; then
/// the parallax march, which only uses explicit-gradient reads; then every map at the shifted
/// UV with the gradients of the unshifted one, so mip selection does not jump at the steps.
pub(crate) const DETAIL_SAMPLES_WGSL: &str = r#"    // CRITICAL PORTABILITY: derivatives and implicit-gradient reads come first, in uniform
    // control flow. Everything after the parallax march reads with explicit gradients.
    let lightmap_sample = sample_lightmap(in.lightmap_uv);
    let dp1 = dpdx(in.world_pos);
    let dp2 = dpdy(in.world_pos);
    let duv1 = dpdx(in.uv);
    let duv2 = dpdy(in.uv);
    let unit_world_n = normalize(in.world_normal);
    let dn1 = dpdx(unit_world_n);
    let dn2 = dpdy(unit_world_n);
    let surface_n = unit_world_n * select(-1.0, 1.0, front_facing);
    // The mip bias (`u.irr_fog.y`) scales the gradients of every map read.
    var lod_scale = 1.0;
    if (u.irr_fog.y != 0.0) {
        lod_scale = exp2(u.irr_fog.y);
    }
    let gx = duv1 * lod_scale;
    let gy = duv2 * lod_scale;
    let surface_uv = parallax_uv(in.uv, in.world_pos, surface_n, dp1, dp2, duv1, duv2, gx, gy);
    let mat_skip = u32(lightmap_params.z + 0.5);
    var albedo_sample = vec4<f32>(1.0);
    var normal_sample = vec4<f32>(128.0 / 255.0, 128.0 / 255.0, 1.0, 1.0);
    var roughness_sample = vec4<f32>(1.0);
    var emissive_sample = vec4<f32>(1.0);
    var ao_sample = vec4<f32>(1.0);
    if surface_detail.parallax.w > 0.5 {
        let ht = hex_tile_setup(surface_uv, gx, gy);
        if ((mat_skip & 2u) == 0u) { albedo_sample = hex_sample_rgba(albedo_tex, mat_sampler, ht); }
        if ((mat_skip & 4u) == 0u) { normal_sample = hex_sample_normal(normal_tex, mat_sampler, ht); }
        if ((mat_skip & 8u) == 0u) { roughness_sample = hex_sample_rgba(roughness_tex, mat_sampler, ht); }
        if ((mat_skip & 80u) == 0u) { emissive_sample = hex_sample_rgba(emissive_tex, mat_sampler, ht); }
        if ((mat_skip & 32u) == 0u) { ao_sample = hex_sample_rgba(ao_tex, mat_sampler, ht); }
    } else {
        if ((mat_skip & 2u) == 0u) { albedo_sample = textureSampleGrad(albedo_tex, mat_sampler, surface_uv, gx, gy); }
        if ((mat_skip & 4u) == 0u) { normal_sample = textureSampleGrad(normal_tex, mat_sampler, surface_uv, gx, gy); }
        if ((mat_skip & 8u) == 0u) { roughness_sample = textureSampleGrad(roughness_tex, mat_sampler, surface_uv, gx, gy); }
        if ((mat_skip & 80u) == 0u) { emissive_sample = textureSampleGrad(emissive_tex, mat_sampler, surface_uv, gx, gy); }
        if ((mat_skip & 32u) == 0u) { ao_sample = textureSampleGrad(ao_tex, mat_sampler, surface_uv, gx, gy); }
    }
    if ((mat_skip & 64u) != 0u) { emissive_sample = albedo_sample; }
    let detail_sample = sample_detail(surface_uv, gx, gy);
    let detail_mask = select(1.0, roughness_sample.a, surface_detail.detail.z > 0.5);"#;

/// The albedo with the detail albedo multiplied in.
pub(crate) const DETAIL_ALBEDO_WGSL: &str = "    var albedo = in.color_metallic.rgb\n        * detail_albedo(albedo_sample.rgb, detail_sample, surface_detail.detail.x * detail_mask);";

/// The shading normal with the detail normal blended over the base normal, plus optional
/// procedural world-space surface weathering and secondary height-contrasted [`MaterialLayer`].
pub(crate) const DETAIL_NORMAL_WGSL: &str = r#"        var mapped_n = perturb_normal_detailed(
            geom_n, dp1, dp2, duv1, duv2, normal_sample.rgb, normal_scale,
            decode_detail_normal(detail_sample, surface_detail.detail.y * detail_mask),
        );
        if (surface_detail.weather_color_amount.w > 1e-4) {
            let w_mask = eval_surface_weathering(in.world_pos, mapped_n, geom_n, ao);
            albedo = mix(albedo, surface_detail.weather_color_amount.rgb, w_mask);
            metallic = metallic * (1.0 - w_mask * 0.92);
            base_raw_roughness = mix(
                base_raw_roughness,
                surface_detail.weather_noise_rough_cavity.z,
                w_mask,
            );
            mapped_n = normalize(mix(mapped_n, geom_n, w_mask * 0.45));
        }
        if (surface_detail.layer_color_coverage.w > 1e-4) {
            let v_mask_src = select(
                clamp(in.uv.y, 0.0, 1.0),
                roughness_sample.a,
                (mat_skip & 8u) == 0u,
            );
            let h_tex = select(1.0, clamp(normal_sample.a, 0.0, 1.0), (mat_skip & 4u) == 0u);
            let layer_eval = eval_material_layer(
                in.world_pos, mapped_n, geom_n, h_tex, ao, v_mask_src,
            );
            let l_mask = layer_eval.x;
            extra_wetness = layer_eval.y;
            if (l_mask > 1e-5) {
                albedo = mix(albedo, surface_detail.layer_color_coverage.rgb, l_mask);
                base_raw_roughness = clamp(
                    mix(base_raw_roughness, surface_detail.layer_pbr_mode.x, l_mask),
                    0.04,
                    1.0,
                );
                metallic = clamp(
                    mix(metallic, surface_detail.layer_pbr_mode.y, l_mask),
                    0.0,
                    1.0,
                );
                let l_flat = clamp(l_mask * surface_detail.layer_surface.x, 0.0, 1.0);
                mapped_n = normalize(mix(mapped_n, geom_n, l_flat));
                let cc_occlude = l_mask * (1.0 - clamp(surface_detail.layer_surface.y, 0.0, 1.0));
                base_clearcoat = base_clearcoat * (1.0 - cc_occlude);
            }
        }"#;

/// Bindings and helpers of the surface-detail variant.
pub(crate) const SURFACE_DETAIL_WGSL: &str = r#"
// See `SurfaceDetailUniform`.
struct SurfaceDetail {
    // Detail UV scale (`xy`) and offset (`zw`).
    detail_uv: vec4<f32>,
    // `x` albedo strength, `y` normal strength, `z` masked by roughness alpha, `w` texture bound.
    detail: vec4<f32>,
    // `x` scale in base repeats (`0.0` off), `y` minimum and `z` maximum layers, `w` hex-tiling.
    parallax: vec4<f32>,
    // `x` fade start, `y` fade end, in world units from the camera.
    parallax_fade: vec4<f32>,
    // Procedural weathering linear RGB (`xyz`) and coverage amount (`w`).
    weather_color_amount: vec4<f32>,
    // `[slope_min, slope_sharpness, height_min, height_fade]`.
    weather_slope_height: vec4<f32>,
    // `[noise_scale, noise_strength, roughness, cavity_bias]`.
    weather_noise_rough_cavity: vec4<f32>,
    // Secondary height-contrasted PBR layer linear RGB (`xyz`) and coverage (`w`).
    layer_color_coverage: vec4<f32>,
    // `[roughness, metallic, blend_mode_id, blend_contrast]`.
    layer_pbr_mode: vec4<f32>,
    // `[slope_threshold, height_span, noise_scale, noise_strength]`.
    layer_spatial: vec4<f32>,
    // `[normal_flatten, wetness_boost, 0.0, 0.0]`.
    layer_surface: vec4<f32>,
};

fn weather_hash3(p: vec3<f32>) -> f32 {
    var q = fract(p * 0.1031);
    q += vec3<f32>(dot(q, q.zyx + vec3<f32>(31.32)));
    return fract((q.x + q.y) * q.z);
}

fn weather_noise3(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (vec3<f32>(3.0) - 2.0 * f);
    let n000 = weather_hash3(i + vec3<f32>(0.0, 0.0, 0.0));
    let n100 = weather_hash3(i + vec3<f32>(1.0, 0.0, 0.0));
    let n010 = weather_hash3(i + vec3<f32>(0.0, 1.0, 0.0));
    let n110 = weather_hash3(i + vec3<f32>(1.0, 1.0, 0.0));
    let n001 = weather_hash3(i + vec3<f32>(0.0, 0.0, 1.0));
    let n101 = weather_hash3(i + vec3<f32>(1.0, 0.0, 1.0));
    let n011 = weather_hash3(i + vec3<f32>(0.0, 1.0, 1.0));
    let n111 = weather_hash3(i + vec3<f32>(1.0, 1.0, 1.0));
    let nx00 = mix(n000, n100, u.x);
    let nx10 = mix(n010, n110, u.x);
    let nx01 = mix(n001, n101, u.x);
    let nx11 = mix(n011, n111, u.x);
    return mix(mix(nx00, nx10, u.y), mix(nx01, nx11, u.y), u.z);
}

fn weather_fbm3(p: vec3<f32>) -> f32 {
    return weather_noise3(p) * 0.65 + weather_noise3(p * 2.13 + vec3<f32>(17.3, 9.1, 5.7)) * 0.35;
}

fn eval_surface_weathering(
    world_pos: vec3<f32>,
    mapped_n: vec3<f32>,
    geom_n: vec3<f32>,
    ao: f32,
) -> f32 {
    let amount = surface_detail.weather_color_amount.w;
    if amount <= 1e-4 {
        return 0.0;
    }
    let slope_min = surface_detail.weather_slope_height.x;
    let slope_sharp = max(surface_detail.weather_slope_height.y, 0.02);
    let height_min = surface_detail.weather_slope_height.z;
    let height_fade = surface_detail.weather_slope_height.w;
    let noise_scale = surface_detail.weather_noise_rough_cavity.x;
    let noise_str = surface_detail.weather_noise_rough_cavity.y;
    let cavity_bias = surface_detail.weather_noise_rough_cavity.w;

    let n_up = mix(geom_n.y, mapped_n.y, 0.65);
    let fbm = weather_fbm3(world_pos * noise_scale);
    let noise_mod = (fbm - 0.5) * 2.0 * noise_str;

    // Slope mask with organic 3D noise breakup + AO crevice accumulation.
    let crevice = (1.0 - clamp(ao, 0.0, 1.0)) * cavity_bias;
    let slope_signal = n_up + noise_mod * 0.45 + crevice * 0.65;
    let slope_mask = smoothstep(slope_min - slope_sharp, slope_min + slope_sharp, slope_signal);

    // Optional signed height band (>0 accumulates above height_min, <0 accumulates below).
    var height_mask = 1.0;
    if abs(height_fade) > 1e-4 {
        let h_val = world_pos.y + noise_mod * abs(height_fade) * 0.35;
        if height_fade > 0.0 {
            height_mask = smoothstep(height_min, height_min + height_fade, h_val);
        } else {
            height_mask = 1.0 - smoothstep(height_min + height_fade, height_min, h_val);
        }
    }

    let raw_cov = clamp(slope_mask * height_mask * amount * (1.0 + crevice * 0.4), 0.0, 1.0);
    return smoothstep(0.05, 0.92, raw_cov);
}

fn layer_fbm3(p: vec3<f32>) -> f32 {
    return weather_noise3(p) * 0.55
        + weather_noise3(p * 2.13 + vec3<f32>(17.3, 9.1, 5.7)) * 0.30
        + weather_noise3(p * 4.47 + vec3<f32>(3.9, 23.7, 11.3)) * 0.15;
}

fn eval_material_layer(
    world_pos: vec3<f32>,
    mapped_n: vec3<f32>,
    geom_n: vec3<f32>,
    tex_height: f32,
    ao: f32,
    vertex_mask: f32,
) -> vec2<f32> {
    let coverage = clamp(surface_detail.layer_color_coverage.w, 0.0, 1.0);
    if (coverage <= 1e-4) {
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
    if (noise_active) {
        fbm_val = layer_fbm3(world_pos * noise_scale);
        noise_str = raw_noise_str;
    }
    let noise_signed = (fbm_val - 0.5) * 2.0 * noise_str;
    let h_base = clamp(min(tex_height, mix(1.0, clamp(ao, 0.0, 1.0), 0.65)), 0.0, 1.0);
    let n_up = clamp(mix(geom_n.y, mapped_n.y, 0.60), -1.0, 1.0);

    var w_raw = 0.0;
    if (mode_id == 1u) {
        let abs_span = max(abs(height_span), 0.02);
        let hy = world_pos.y + noise_signed * abs_span * 0.40;
        let s = smoothstep(slope_th - abs_span * 0.5, slope_th + abs_span * 0.5, hy);
        w_raw = select(1.0 - s, s, height_span >= 0.0) * coverage;
    } else if (mode_id == 2u) {
        let th_c = clamp(slope_th, -1.0, 1.0);
        let cavity = clamp((1.0 - h_base) * 0.85 + fbm_val * noise_str * 0.65, 0.0, 1.0);
        let gate = smoothstep(th_c - 0.18, th_c + 0.18, n_up);
        w_raw = clamp(cavity * gate * coverage * 1.35, 0.0, 1.0);
    } else if (mode_id == 3u) {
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

// Bound only by this shader variant, so the `@group(1)` material layout of every other
// pipeline keeps its texture count.
@group(2) @binding(0) var detail_tex: texture_2d<f32>;
@group(2) @binding(1) var<uniform> surface_detail: SurfaceDetail;
@group(2) @binding(2) var detail_sampler: sampler;

// `relic_core::DETAIL_NEUTRAL` as a texel value.
const DETAIL_NEUTRAL: f32 = 128.0 / 255.0;
// `relic_core::MAX_PARALLAX_STEPS`.
const MAX_PARALLAX_STEPS: u32 = 64u;
// `relic_core::PARALLAX_MIN_COS`.
const PARALLAX_MIN_COS: f32 = 0.08;

// The packed detail texel at the base `uv`, or a neutral one with no detail texture bound.
fn sample_detail(uv: vec2<f32>, duv1: vec2<f32>, duv2: vec2<f32>) -> vec4<f32> {
    var texel = vec4<f32>(DETAIL_NEUTRAL, DETAIL_NEUTRAL, DETAIL_NEUTRAL, 1.0);
    if surface_detail.detail.w > 0.5 {
        let scale = surface_detail.detail_uv.xy;
        let detail_uv = uv * scale + surface_detail.detail_uv.zw;
        texel = textureSampleGrad(detail_tex, detail_sampler, detail_uv, duv1 * scale, duv2 * scale);
    }
    return texel;
}

// `relic_core::detail_albedo_factor` applied to `base`.
fn detail_albedo(base: vec3<f32>, texel: vec4<f32>, weight: f32) -> vec3<f32> {
    let full = texel.r * (255.0 / 128.0);
    return base * (1.0 + (full - 1.0) * clamp(weight, 0.0, 1.0));
}

// `relic_core::decode_detail_normal`.
fn decode_detail_normal(texel: vec4<f32>, weight: f32) -> vec3<f32> {
    let xy = (texel.gb * 255.0 - vec2<f32>(128.0)) * (clamp(weight, 0.0, 1.0) / 127.0);
    let z = sqrt(max(1.0 - dot(xy, xy), 0.0));
    let n = vec3<f32>(xy, z);
    let len2 = dot(n, n);
    return select(vec3<f32>(0.0, 0.0, 1.0), n * inverseSqrt(len2), len2 > 1e-12);
}

// `relic_core::blend_detail_normal`: reoriented normal mapping of unit tangent-space normals.
fn blend_detail_normal(base: vec3<f32>, detail: vec3<f32>) -> vec3<f32> {
    let t = base + vec3<f32>(0.0, 0.0, 1.0);
    let d = detail * vec3<f32>(-1.0, -1.0, 1.0);
    return normalize(t * (dot(t, d) / t.z) - d);
}

// `perturb_normal` with the tangent-space `detail` normal blended over the mapped one.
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
    // The thresholds are relative to the derivatives' own size: up close a pixel spans
    // little UV and little surface, which is not a degenerate mapping.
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

// `relic_core::Parallax::fade_at`.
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

// `relic_core::Parallax::steps_for`.
fn parallax_steps(cos_view: f32) -> u32 {
    let min_steps = surface_detail.parallax.y;
    let max_steps = surface_detail.parallax.z;
    let steps = floor(max_steps + (min_steps - max_steps) * clamp(cos_view, 0.0, 1.0) + 0.5);
    return clamp(u32(steps), 1u, MAX_PARALLAX_STEPS);
}

// Depth below the surface of the height in the normal map's alpha at `uv`, read at the
// precomputed isotropic mip level `pom_lod` (single bilinear/trilinear tap per march step).
fn parallax_depth(uv: vec2<f32>, pom_lod: f32) -> f32 {
    return 1.0 - textureSampleLevel(normal_tex, mat_sampler, uv, pom_lod).a;
}

// `relic_core::Parallax::trace`: the ray shifts the UV by `shift` from the surface to the
// deepest point. It drops `steps` layers at most; the hit is placed where the straight line
// between the last two layers crosses the height field.
//
// It reads with explicit LOD only: the loop's exit differs per pixel.
fn parallax_march(
    uv: vec2<f32>,
    shift: vec2<f32>,
    steps: u32,
    gx: vec2<f32>,
    gy: vec2<f32>,
) -> vec2<f32> {
    let normal_dim = vec2<f32>(textureDimensions(normal_tex, 0));
    let gx_t = gx * normal_dim;
    let gy_t = gy * normal_dim;
    let pom_lod = max(0.5 * log2(max(max(dot(gx_t, gx_t), dot(gy_t, gy_t)), 1e-8)), 0.0);
    let layer = 1.0 / f32(steps);
    let delta = shift * layer;
    var at = uv;
    var depth = 0.0;
    var below = parallax_depth(at, pom_lod);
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
        below = parallax_depth(at, pom_lod);
    }
    let after = below - depth;
    let before = prev_below - prev_depth;
    let denom = after - before;
    let refined = abs(denom) > 1e-6;
    let back = select(0.0, clamp(after / select(1.0, denom, refined), 0.0, 1.0), refined);
    return mix(at, prev_at, back);
}

// The base UV the view ray through `uv` meets the height field at. The view direction is
// taken into UV space through the gradients of `u` and `v` across the surface, so stretched
// or skewed UVs shift correctly. Depth is measured in UV repeats; for a non-square repeat, one
// repeat is the geometric mean of its two side lengths. UVs that barely vary along one axis
// have no such length, and are left unshifted.
fn parallax_uv(
    uv: vec2<f32>,
    world_pos: vec3<f32>,
    n: vec3<f32>,
    dp1: vec3<f32>,
    dp2: vec3<f32>,
    duv1: vec2<f32>,
    duv2: vec2<f32>,
    gx: vec2<f32>,
    gy: vec2<f32>,
) -> vec2<f32> {
    var result = uv;
    let scale = surface_detail.parallax.x;
    if scale > 0.0 {
        let to_eye = u.camera_pos.xyz - world_pos;
        let distance = length(to_eye);
        let v = to_eye / max(distance, 1e-6);
        let cos_view = dot(v, n);
        let fade = parallax_fade(distance);
        if fade > 0.0 && cos_view > 0.0 {
            let sigma_x = cross(dp2, n);
            let sigma_y = cross(n, dp1);
            let det = dot(dp1, sigma_x);
            if abs(det) > 1e-30 {
                let grad_u = (sigma_x * duv1.x + sigma_y * duv2.x) / det;
                let grad_v = (sigma_x * duv1.y + sigma_y * duv2.y) / det;
                let len_u = length(grad_u);
                let len_v = length(grad_v);
                if min(len_u, len_v) > 1e-4 * max(len_u, len_v) {
                    let repeat = inverseSqrt(len_u * len_v);
                    let along = v - n * cos_view;
                    let toward_eye = vec2<f32>(dot(along, grad_u), dot(along, grad_v)) * repeat;
                    let shift = -toward_eye / max(cos_view, PARALLAX_MIN_COS) * (scale * fade);
                    result = parallax_march(uv, shift, parallax_steps(cos_view), gx, gy);
                }
            }
        }
    }
    return result;
}

// ---- Mikkelsen (JCGT) zero-LUT 3-tap hex-tiling anti-repetition --------------------------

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

// Deterministic 2D integer-lattice hash returning `[offset_u, offset_v, angle_01]` in `[0, 1)`.
fn hex_hash3(v: vec2<f32>) -> vec3<f32> {
    let p = vec2<i32>(floor(v + vec2<f32>(0.5)));
    var h = bitcast<vec3<u32>>(vec3<i32>(p.x, p.y, (p.x * 73856093) ^ (p.y * 19349663)));
    h = h * 1664525u + vec3<u32>(1013904223u);
    h.x += h.y * h.z;
    h.y += h.z * h.x;
    h.z += h.x * h.y;
    h = h ^ (h >> vec3<u32>(16u));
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

// Decomposes `uv` into 3 equilateral triangle-lattice vertices with C0-continuous barycentric
// weights, random per-tile rotations & translations, and properly rotated screen-space gradients.
fn hex_tile_setup(uv: vec2<f32>, gx: vec2<f32>, gy: vec2<f32>) -> HexTileSetup {
    // Skew UV space into the equilateral triangle lattice (`1/sqrt(3)` and `2/sqrt(3)`).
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

    // Sharpen barycentric weights to preserve local contrast across tile transitions.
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

// Samples a tangent-space normal map with hex-tiling, counter-rotating each tap's XY slope back
// into the unrotated UV tangent frame before blending.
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

#[cfg(test)]
mod tests {
    use relic_core::{DETAIL_NEUTRAL, MAX_PARALLAX_STEPS, PARALLAX_MIN_COS};

    use super::SURFACE_DETAIL_WGSL;
    use crate::mesh::wgsl::build_mesh_wgsl_variant;

    /// The shader's copies of `relic-core`'s constants must agree with them.
    #[test]
    fn shader_constants_match_the_core_reference() {
        for term in [
            format!("const DETAIL_NEUTRAL: f32 = {}.0 / 255.0;", DETAIL_NEUTRAL),
            format!("const MAX_PARALLAX_STEPS: u32 = {MAX_PARALLAX_STEPS}u;"),
            format!("const PARALLAX_MIN_COS: f32 = {PARALLAX_MIN_COS:?};"),
        ] {
            assert!(SURFACE_DETAIL_WGSL.contains(&term), "missing `{term}`");
        }
    }

    /// The march's loop exits per pixel, so an implicit-gradient read inside it (or after it in
    /// the same function) is not uniform: browser WebGPU rejects that even where naga accepts it.
    #[test]
    fn the_parallax_march_reads_only_with_explicit_gradients() {
        let source = build_mesh_wgsl_variant(false, true);
        for function in [
            "fn parallax_march(",
            "fn parallax_depth(",
            "fn parallax_uv(",
            "fn sample_detail(",
        ] {
            let start = source
                .find(function)
                .unwrap_or_else(|| panic!("the detail shader has no `{function}`"));
            let body = &source[start..];
            let body = &body[..body.find("\n}").unwrap_or(body.len())];
            for implicit in [
                "textureSample(",
                "textureSampleBias(",
                "dpdx(",
                "dpdy(",
                "fwidth(",
            ] {
                assert!(
                    !body.contains(implicit),
                    "`{function}` uses `{implicit}`:\n{body}"
                );
            }
        }
    }

    /// Specular AA sees the normal map's relief as well as the surface curvature, and takes both
    /// derivatives with the other reads: before the first per-instance branch or `discard`.
    #[test]
    fn specular_aa_variance_includes_normal_map_relief_in_uniform_control_flow() {
        for coverage in [false, true] {
            let base = build_mesh_wgsl_variant(coverage, false);
            let fs = &base[base.find("fn fs_main(").unwrap_or(0)..];
            let relief = fs
                .find("dpdx(normal_sample.xy)")
                .unwrap_or_else(|| panic!("the base shader ignores normal-map relief:\n{fs}"));
            for branch in ["if glow", "discard;"] {
                if let Some(at) = fs.find(branch) {
                    assert!(relief < at, "relief derivative taken after `{branch}`");
                }
            }
        }
    }

    /// Every base read is replaced by the variant, and the base shader keeps none of it.
    #[test]
    fn variants_splice_their_reads_in_full() {
        for coverage in [false, true] {
            let base = build_mesh_wgsl_variant(coverage, false);
            let detail = build_mesh_wgsl_variant(coverage, true);
            assert!(!base.contains("surface_detail") && !base.contains("textureSampleGrad"));
            assert!(!base.contains("/*"), "a marker is left in the base shader");
            assert!(
                !detail.contains("/*"),
                "a marker is left in the detail shader"
            );
            for map in [
                "albedo_tex",
                "normal_tex",
                "roughness_tex",
                "emissive_tex",
                "ao_tex",
            ] {
                for implicit in ["textureSample(", "textureSampleBias("] {
                    assert!(
                        !detail.contains(&format!("{implicit}{map}")),
                        "the detail shader still reads `{map}` at the unshifted UV"
                    );
                }
            }
        }
    }
}
