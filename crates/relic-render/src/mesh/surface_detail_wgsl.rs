//! The surface-detail variant of the lit fragment stage: [`relic_core::DetailMap`] and
//! [`relic_core::Parallax`]. [`super::wgsl::mesh_fragment_wgsl`] splices these in place of the
//! base material reads when a pipeline asks for it
//! ([`super::MeshPipelineKey::with_surface_detail`]); without it none of this is compiled in.
//!
//! The math mirrors `relic_core::material::surface_detail`, which is tested on the CPU.

/// The material reads of the base shader: every map at the interpolated UV, in uniform control
/// flow before any `discard` or per-instance branch.
pub(crate) const BASE_SAMPLES_WGSL: &str = r#"    // CRITICAL PORTABILITY: sample all 6 material textures and compute screen-space derivatives
    // unconditionally in uniform control flow BEFORE any discard or per-instance branch.
    // `u.irr_fog.y` is the mip bias of material textures: negative while TAA upscales a frame
    // rendered below the output size, so they keep the sharpness of the output resolution. The
    // branch is on a uniform, so both arms stay in uniform control flow; without a bias the
    // plain `textureSample` runs, which is measurably cheaper than a zero bias on some GPUs.
    var albedo_sample: vec4<f32>;
    var normal_sample: vec4<f32>;
    var roughness_sample: vec4<f32>;
    var emissive_sample: vec4<f32>;
    var ao_sample: vec4<f32>;
    let lod_bias = u.irr_fog.y;
    if (lod_bias == 0.0) {
        albedo_sample = textureSample(albedo_tex, mat_sampler, in.uv);
        normal_sample = textureSample(normal_tex, mat_sampler, in.uv);
        roughness_sample = textureSample(roughness_tex, mat_sampler, in.uv);
        emissive_sample = textureSample(emissive_tex, mat_sampler, in.uv);
        ao_sample = textureSample(ao_tex, mat_sampler, in.uv);
    } else {
        albedo_sample = textureSampleBias(albedo_tex, mat_sampler, in.uv, lod_bias);
        normal_sample = textureSampleBias(normal_tex, mat_sampler, in.uv, lod_bias);
        roughness_sample = textureSampleBias(roughness_tex, mat_sampler, in.uv, lod_bias);
        emissive_sample = textureSampleBias(emissive_tex, mat_sampler, in.uv, lod_bias);
        ao_sample = textureSampleBias(ao_tex, mat_sampler, in.uv, lod_bias);
    }
    let lightmap_sample = sample_lightmap(in.lightmap_uv);
    let dp1 = dpdx(in.world_pos);
    let dp2 = dpdy(in.world_pos);
    let duv1 = dpdx(in.uv);
    let duv2 = dpdy(in.uv);
    let unit_world_n = normalize(in.world_normal);
    let dn1 = dpdx(unit_world_n);
    let dn2 = dpdy(unit_world_n);"#;

/// The base albedo.
pub(crate) const BASE_ALBEDO_WGSL: &str =
    "    var albedo = in.color_metallic.rgb * albedo_sample.rgb;";

/// The base shading normal.
pub(crate) const BASE_NORMAL_WGSL: &str = "        let mapped_n = perturb_normal(geom_n, dp1, dp2, duv1, duv2, normal_sample.rgb, normal_scale);";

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
    let surface_uv = parallax_uv(in.uv, in.world_pos, surface_n, dp1, dp2, duv1, duv2);
    // The mip bias (`u.irr_fog.y`) scales the gradients of every map read.
    let lod_scale = exp2(u.irr_fog.y);
    let gx = duv1 * lod_scale;
    let gy = duv2 * lod_scale;
    let albedo_sample = textureSampleGrad(albedo_tex, mat_sampler, surface_uv, gx, gy);
    let normal_sample = textureSampleGrad(normal_tex, mat_sampler, surface_uv, gx, gy);
    let roughness_sample = textureSampleGrad(roughness_tex, mat_sampler, surface_uv, gx, gy);
    let emissive_sample = textureSampleGrad(emissive_tex, mat_sampler, surface_uv, gx, gy);
    let ao_sample = textureSampleGrad(ao_tex, mat_sampler, surface_uv, gx, gy);
    let detail_sample = sample_detail(surface_uv, gx, gy);
    let detail_mask = select(1.0, roughness_sample.a, surface_detail.detail.z > 0.5);"#;

/// The albedo with the detail albedo multiplied in.
pub(crate) const DETAIL_ALBEDO_WGSL: &str = "    var albedo = in.color_metallic.rgb\n        * detail_albedo(albedo_sample.rgb, detail_sample, surface_detail.detail.x * detail_mask);";

/// The shading normal with the detail normal blended over the base normal.
pub(crate) const DETAIL_NORMAL_WGSL: &str = r#"        let mapped_n = perturb_normal_detailed(
            geom_n, dp1, dp2, duv1, duv2, normal_sample.rgb, normal_scale,
            decode_detail_normal(detail_sample, surface_detail.detail.y * detail_mask),
        );"#;

/// Bindings and helpers of the surface-detail variant.
pub(crate) const SURFACE_DETAIL_WGSL: &str = r#"
// See `SurfaceDetailUniform`.
struct SurfaceDetail {
    // Detail UV scale (`xy`) and offset (`zw`).
    detail_uv: vec4<f32>,
    // `x` albedo strength, `y` normal strength, `z` masked by roughness alpha, `w` texture bound.
    detail: vec4<f32>,
    // `x` scale in base repeats (`0.0` off), `y` minimum and `z` maximum layers.
    parallax: vec4<f32>,
    // `x` fade start, `y` fade end, in world units from the camera.
    parallax_fade: vec4<f32>,
};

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

// Depth below the surface of the height in the normal map's alpha at `uv`, read at the same
// mip bias (`u.irr_fog.y`) as the other maps.
fn parallax_depth(uv: vec2<f32>, duv1: vec2<f32>, duv2: vec2<f32>) -> f32 {
    let lod_scale = exp2(u.irr_fog.y);
    return 1.0 - textureSampleGrad(normal_tex, mat_sampler, uv, duv1 * lod_scale, duv2 * lod_scale).a;
}

// `relic_core::Parallax::trace`: the ray shifts the UV by `shift` from the surface to the
// deepest point. It drops `steps` layers at most; the hit is placed where the straight line
// between the last two layers crosses the height field.
//
// It reads with explicit gradients only: the loop's exit differs per pixel.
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
