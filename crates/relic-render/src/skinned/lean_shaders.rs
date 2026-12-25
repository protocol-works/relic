//! Specialized `discard`-free fragment entry points (`fs_unlit_solid`, `fs_lean_solid`) for
//! [`super::SkinnedMeshPass`], with opt-in `SHADER_F16` (`enable f16;`) mixed-precision BRDF on
//! `fs_lean_solid`.
//!
//! Omitting `discard` on non-cutout draws keeps hardware Early-Z and TBDR (Adreno LRZ) hidden-surface
//! writes active on large opaque skeletal meshes, while `fs_unlit_solid` and `fs_lean_solid` compile
//! with compact register footprints (`LeanBrdfSurface`, `mat_skip` unbound/duplicate-texture skip).

use crate::light_clusters::{lean_light_point_tail_loop_wgsl_with, light_prefix_loop_wgsl};
use crate::mesh::lean_wgsl::brdf::{
    LEAN_BRDF_CORE_F16_WGSL, LEAN_LIGHT_BODY_F16_WGSL, LEAN_LIGHT_BODY_WGSL,
    MESH_PLAIN_POINT_BODY_F16_WGSL,
};
use crate::mesh::wgsl::{BASE_SAMPLES_WGSL, MESH_PLAIN_POINT_BODY_WGSL};

/// Isotropic `f32` `LeanBrdfSurface` helpers shared by `fs_lean_solid` inside the skinned WGSL
/// module (reusing `d_ggx_a2`, `f_schlick`, `ltc_frame`, `ltc_polygon`, and `ltc_specular` already
/// declared in `SKINNED_HEAD_WGSL` and `PHYSICAL_EXT_WGSL`).
const SKINNED_LEAN_BRDF_HELPERS_WGSL: &str = r#"
struct LeanBrdfSurface {
    n: vec3<f32>,
    v: vec3<f32>,
    albedo_diff: vec3<f32>,
    f0: vec3<f32>,
    ndotv: f32,
    a2: f32,
    k_direct: f32,
    gv: f32,
    ms_k: f32,
};

fn build_lean_brdf_surface(
    n: vec3<f32>,
    v: vec3<f32>,
    ndotv: f32,
    albedo: vec3<f32>,
    f0: vec3<f32>,
    metallic: f32,
    roughness: f32,
    ms_k: f32,
) -> LeanBrdfSurface {
    let alpha = max(roughness * roughness, 0.002);
    let r = roughness + 1.0;
    let k_direct = (r * r) * 0.125;
    let gv = ndotv / max(ndotv * (1.0 - k_direct) + k_direct, 1e-5);
    var surf: LeanBrdfSurface;
    surf.n = n;
    surf.v = v;
    surf.albedo_diff = albedo * ((1.0 - metallic) * (1.0 / PI));
    surf.f0 = f0;
    surf.ndotv = ndotv;
    surf.a2 = alpha * alpha;
    surf.k_direct = k_direct;
    surf.gv = gv;
    surf.ms_k = ms_k;
    return surf;
}

fn eval_lean_direct_brdf(
    surf: LeanBrdfSurface,
    l: vec3<f32>,
    ndotl: f32,
    radiance: vec3<f32>,
) -> vec3<f32> {
    let h = normalize(surf.v + l);
    let ndoth = max(dot(surf.n, h), 0.0);
    let vdoth = max(dot(surf.v, h), 0.0);

    let d = d_ggx_a2(ndoth, surf.a2);
    let gl = ndotl / max(ndotl * (1.0 - surf.k_direct) + surf.k_direct, 1e-5);
    let f = f_schlick(vdoth, surf.f0);
    let inv_denom = 1.0 / max(4.0 * surf.ndotv * ndotl, 1e-4);
    let spec = (d * (surf.gv * gl) * inv_denom) * f * (vec3<f32>(1.0) + surf.f0 * surf.ms_k);
    let base = (vec3<f32>(1.0) - f) * surf.albedo_diff + spec;
    return base * (radiance * ndotl);
}

fn eval_lean_rect_area_light(
    surf: LeanBrdfSurface,
    roughness: f32,
    rel: vec3<f32>,
    half_x: vec3<f32>,
    half_y: vec3<f32>,
    radiance: vec3<f32>,
) -> vec3<f32> {
    if dot(cross(half_y, half_x), rel) >= 0.0 {
        return vec3<f32>(0.0);
    }
    let c0 = rel + half_x + half_y;
    let c1 = rel - half_x + half_y;
    let c2 = rel - half_x - half_y;
    let c3 = rel + half_x - half_y;
    let frame = ltc_frame(surf.n, surf.v);

    let diffuse = ltc_polygon(frame, c0, c1, c2, c3);
    let spec = ltc_specular(frame, surf.ndotv, roughness, c0, c1, c2, c3);
    let kd = vec3<f32>(1.0) - f_schlick(surf.ndotv, surf.f0);
    let lit = kd * surf.albedo_diff * (PI * diffuse)
        + surf.f0 * spec.x + (vec3<f32>(1.0) - surf.f0) * spec.y;
    return lit * radiance;
}
"#;

/// Solid (`alpha_cutoff == 0.0`), unlit (`emissive < 0.0`) fragment entry point: zero `discard`,
/// reads only `albedo_tex` when bound, and skips normals, lightmaps, IBL, shadows, and lights.
const SKINNED_UNLIT_SOLID_WGSL: &str = r#"
@fragment
fn fs_unlit_solid(in: VertOut, @builtin(front_facing) front_facing: bool) -> @location(0) vec4<f32> {
    _ = front_facing;
    let mat_skip = u32(lightmap_params.z + 0.5);
    var albedo_sample = vec4<f32>(1.0);
    let lod_bias = u.irr_fog.y;
    if ((mat_skip & 2u) == 0u) {
        if (lod_bias == 0.0) {
            albedo_sample = textureSample(albedo_tex, mat_sampler, in.uv);
        } else {
            albedo_sample = textureSampleBias(albedo_tex, mat_sampler, in.uv, lod_bias);
        }
    }
    let alpha = clamp(in.mat_params.z * albedo_sample.a, 0.0, 1.0);
//@hook:    let hook_here = _relic_hook_at(in.world_pos);
//@hook:    var shaded = _relic_hook_grade(in.color_metallic.rgb * albedo_sample.rgb, hook_here);
    var shaded = in.color_metallic.rgb * albedo_sample.rgb; //@nohook
    if (u.fog_color.w < 0.5) {
        let exposed = max(
            shaded * select(-u.fog_color.w, 1.0, u.fog_color.w > -1e-4),
            vec3<f32>(0.0),
        );
        let peak = max(exposed.r, max(exposed.g, exposed.b));
        if (peak > 0.85) {
            let compressed = 0.85 + 0.15 * (1.0 - exp(-(peak - 0.85) / 0.15));
            shaded = exposed * (compressed / peak);
        } else {
            shaded = exposed;
        }
    }
    var rgb = shaded;
    let fog_near = u.env_params.w;
    let fog_range = u.counts.w;
    if (fog_range > 0.0001 && in.emissive_fog_shadow.y > 0.5) {
        let dist = length(in.world_pos - u.camera_pos.xyz);
        let fog = clamp((dist - fog_near) / fog_range, 0.0, 1.0);
        if (fog > 0.0) {
//@hook:            let fog_rgb = _relic_hook_grade(fog_color_at(in.world_pos), hook_here);
//@hook:            rgb = mix(shaded, fog_rgb, fog);
            rgb = mix(shaded, fog_color_at(in.world_pos), fog); //@nohook
        }
    }
    return vec4<f32>(rgb, alpha);
}
"#;

const SKINNED_LEAN_HEAD_WGSL: &str = r#"
@fragment
fn fs_lean_solid(in: VertOut, @builtin(front_facing) front_facing: bool) -> @location(0) vec4<f32> {
/*MATERIAL_SAMPLES*/
    let albedo = in.color_metallic.rgb * albedo_sample.rgb;
    let alpha = clamp(in.mat_params.z * albedo_sample.a, 0.0, 1.0);
    let glow = max(in.emissive_fog_shadow.x, 0.0);
    let metallic = clamp(in.color_metallic.w, 0.0, 1.0);
    let base_raw_roughness = clamp(in.mat_params.x * roughness_sample.g, 0.04, 1.0);
    let rim_strength = max(in.mat_params.y, 0.0);
    let normal_scale = in.mat_params.w;
    let receive_shadow = (in.emissive_fog_shadow.z >= 0.5) && (u.counts.y > 0.0);
    let ao_intensity = clamp(skin.extra_params.x, 0.0, 1.0);
    let ao = clamp(mix(1.0, ao_sample.r, ao_intensity), 0.0, 1.0);
    let ior = clamp(skin.physical_params.w, 1.0, 2.5);
    let ior_ratio = (ior - 1.0) / (ior + 1.0);
    let dielec_f0 = clamp(ior_ratio * ior_ratio, 0.0, 0.25);

    let face_sign = select(-1.0, 1.0, front_facing);
    let geom_n = unit_world_n * face_sign;
    var n = geom_n;
    if ((mat_skip & 4u) == 0u) {
        n = perturb_normal(geom_n, dp1, dp2, duv1, duv2, normal_sample.rgb, normal_scale);
    }
    let roughness = specular_aa_roughness(base_raw_roughness, dn1, dn2);
    let v = normalize(u.camera_pos.xyz - in.world_pos);
    let ndotv = max(dot(n, v), 1e-4);
    let f0 = mix(vec3<f32>(dielec_f0), albedo, metallic);
    var brdf_lut = vec2<f32>(1.0, 0.0);
    var ms_k = 0.0;
    if ((u.ibl_params.x > 0.0) || (u.irr_fog.w > 0.5)) {
        brdf_lut = sample_brdf_lut(vec2<f32>(ndotv, roughness)).xy;
        let e_ss = max(brdf_lut.x + brdf_lut.y, 0.05);
        ms_k = select(0.0, 1.0 / e_ss - 1.0, u.irr_fog.w > 0.5);
    }
    let ms_comp = vec3<f32>(1.0) + f0 * ms_k;
    let surf = build_lean_brdf_surface(n, v, ndotv, albedo, f0, metallic, roughness, ms_k);

    let env_scale = max(u.env_params.x, 0.0);
    let rim_global = max(u.env_params.y, 0.0);
    let bevel_strength = u.env_params.z;
    let studio_fill = max(u.irr_fog.z, 0.0);

    // The split sum already holds the Fresnel term, and diffuse light gets what it leaves.
    var f_env: vec3<f32>;
    var kd_env: vec3<f32>;
    if (u.ibl_params.x > 0.0) {
        f_env = (f0 * brdf_lut.x + vec3<f32>(brdf_lut.y)) * ms_comp;
        kd_env = max(vec3<f32>(1.0) - f_env, vec3<f32>(0.0)) * (1.0 - metallic);
    } else {
        f_env = f_schlick_roughness(ndotv, f0, roughness);
        kd_env = (vec3<f32>(1.0) - f_env) * (1.0 - metallic);
    }
    var lo = vec3<f32>(0.0);
    lo = baked_diffuse(
        lightmap_sample, kd_env * albedo * ao, in.world_pos, n, geom_n,
    ) + in.color_metallic.rgb * emissive_sample.rgb * (glow * 1.15);
    let rim_factor = rim_strength * rim_global * studio_fill;
    if (rim_factor > 0.0) {
        lo += pow(1.0 - ndotv, 3.5) * rim_factor
            * mix(vec3<f32>(0.55, 0.65, 0.8), albedo, metallic * 0.75) * ao;
    }

    var hemi_extra = vec3<f32>(0.0);
    var primary_key_dir = vec3<f32>(-0.3958974, 0.6862222, 0.6334359);
    var primary_key_tint = vec3<f32>(1.0);
    var found_dir = false;
"#;

const SKINNED_LEAN_MID_WGSL: &str = r#"
    var post_direct = vec3<f32>(0.0);
    if (rim_global > 0.0 && env_scale > 0.0 && studio_fill > 0.0) {
        let fill_dir = normalize(vec3<f32>(-primary_key_dir.x * 0.8, 0.35, -primary_key_dir.z * 0.9));
        let fill_ndotl = dot(n, fill_dir);
        if (fill_ndotl > 0.0) {
            let fill_rad = vec3<f32>(0.72, 0.82, 1.0) * (rim_global * 1.45 * env_scale * studio_fill);
            post_direct += eval_lean_direct_brdf(surf, fill_dir, fill_ndotl, fill_rad);
        }
    }

    let refl = reflect(-v, n);
    let ibl_intensity = u.ibl_params.x;
    var ambient_diff = vec3<f32>(0.0);
    var env_spec = vec3<f32>(0.0);
    if (ibl_intensity > 0.0) {
        let rot_n = rotate_env_y(n, u.ibl_params.y, u.ibl_params.z);
        let rot_refl = rotate_env_y(refl, u.ibl_params.y, u.ibl_params.z);
        let irradiance = textureSampleLevel(ibl_irradiance, ibl_sampler, rot_n, 0.0).rgb * ibl_intensity;
        let prefiltered = textureSampleLevel(ibl_prefiltered, ibl_sampler, rot_refl, roughness * 5.0).rgb * ibl_intensity;
        ambient_diff = kd_env * albedo * (irradiance + u.ambient.rgb * u.ambient.w + hemi_extra) * ao;
        env_spec = prefiltered * f_env * ao;
    } else {
        let hemi = mix(vec3<f32>(0.32, 0.30, 0.28), vec3<f32>(0.88, 0.92, 1.0), n.y * 0.5 + 0.5);
        ambient_diff = kd_env * albedo * (hemi * u.ambient.rgb * u.ambient.w + hemi_extra) * ao;
        env_spec = studio_env(refl, primary_key_dir, primary_key_tint, roughness)
            * f_env * ms_comp * env_scale * ao;
    }

    var bevel = vec3<f32>(0.0);
    if (bevel_strength > 0.0001) {
        let edge = min(min(in.uv.x, 1.0 - in.uv.x), min(in.uv.y, 1.0 - in.uv.y));
        let ndl = max(dot(n, primary_key_dir), 0.0);
        let b = (1.0 - smoothstep(0.0, 0.07, edge)) * bevel_strength * (0.35 + 0.65 * ndl);
        bevel = mix(albedo, vec3<f32>(1.0, 0.97, 0.9), 0.45) * b;
    }

    lo += ambient_diff + env_spec + bevel + post_direct;
"#;

const SKINNED_LEAN_HEAD_F16_WGSL: &str = r#"
@fragment
fn fs_lean_solid(in: VertOut, @builtin(front_facing) front_facing: bool) -> @location(0) vec4<f32> {
/*MATERIAL_SAMPLES*/
    let albedo = in.color_metallic.rgb * albedo_sample.rgb;
    let alpha = clamp(in.mat_params.z * albedo_sample.a, 0.0, 1.0);
    let glow = max(in.emissive_fog_shadow.x, 0.0);
    let metallic = clamp(in.color_metallic.w, 0.0, 1.0);
    let metallic_h = f16(metallic);
    let albedo_h = vec3<f16>(clamp(albedo, vec3<f32>(0.0), vec3<f32>(65504.0)));
    let base_raw_roughness = clamp(in.mat_params.x * roughness_sample.g, 0.045, 1.0);
    let rim_strength = max(in.mat_params.y, 0.0);
    let normal_scale = in.mat_params.w;
    let receive_shadow = (in.emissive_fog_shadow.z >= 0.5) && (u.counts.y > 0.0);
    let ao_intensity = clamp(skin.extra_params.x, 0.0, 1.0);
    let ao = clamp(mix(1.0, ao_sample.r, ao_intensity), 0.0, 1.0);
    let ior = clamp(skin.physical_params.w, 1.0, 2.5);
    let ior_ratio = (ior - 1.0) / (ior + 1.0);
    let dielec_f0_h = f16(clamp(ior_ratio * ior_ratio, 0.0, 0.25));

    let face_sign = select(-1.0, 1.0, front_facing);
    let geom_n = unit_world_n * face_sign;
    var n = geom_n;
    if ((mat_skip & 4u) == 0u) {
        n = perturb_normal(geom_n, dp1, dp2, duv1, duv2, normal_sample.rgb, normal_scale);
    }
    let n_h = vec3<f16>(n);
    let roughness = specular_aa_roughness_f16_safe(base_raw_roughness, dn1, dn2);
    let roughness_h = f16(roughness);
    let v = normalize(u.camera_pos.xyz - in.world_pos);
    let v_h = vec3<f16>(v);
    let ndotv_h = max(dot(n_h, v_h), 1e-3h);
    let f0_h = mix(vec3<f16>(dielec_f0_h), albedo_h, metallic_h);

    let ibl_intensity = u.ibl_params.x;
    var brdf_xy = vec2<f16>(1.0h, 0.0h);
    var ms_k_h = 0.0h;
    if ((ibl_intensity > 0.0) || (u.irr_fog.w > 0.5)) {
        brdf_xy = vec2<f16>(sample_brdf_lut(vec2<f32>(f32(ndotv_h), roughness)).xy);
        let e_ss = max(brdf_xy.x + brdf_xy.y, 0.05h);
        ms_k_h = select(0.0h, 1.0h / e_ss - 1.0h, u.irr_fog.w > 0.5);
    }
    let surf = build_lean_brdf_surface_h(
        n_h, v_h, ndotv_h, albedo_h, f0_h, metallic_h, roughness_h, ms_k_h,
    );

    let env_scale = max(u.env_params.x, 0.0);
    let rim_global = max(u.env_params.y, 0.0);
    let bevel_strength = u.env_params.z;
    let studio_fill = max(u.irr_fog.z, 0.0);

    // The split sum already holds the Fresnel term, and diffuse light gets what it leaves.
    var f_env_h: vec3<f16>;
    var kd_env_h: vec3<f16>;
    if (ibl_intensity > 0.0) {
        f_env_h = (f0_h * brdf_xy.x + vec3<f16>(brdf_xy.y)) * (vec3<f16>(1.0h) + f0_h * ms_k_h);
        kd_env_h = max(vec3<f16>(1.0h) - f_env_h, vec3<f16>(0.0h)) * (1.0h - metallic_h);
    } else {
        f_env_h = f_schlick_roughness_h(ndotv_h, f0_h, roughness_h);
        kd_env_h = (vec3<f16>(1.0h) - f_env_h) * (1.0h - metallic_h);
    }
    let kd_env = vec3<f32>(kd_env_h);
    var lo = vec3<f32>(0.0);
    lo = baked_diffuse(
        lightmap_sample, kd_env * albedo * ao, in.world_pos, n, geom_n,
    ) + in.color_metallic.rgb * emissive_sample.rgb * (glow * 1.15);
    let rim_factor = rim_strength * rim_global * studio_fill;
    if (rim_factor > 0.0) {
        lo += pow(1.0 - f32(ndotv_h), 3.5) * rim_factor
            * mix(vec3<f32>(0.55, 0.65, 0.8), albedo, metallic * 0.75) * ao;
    }

    var hemi_extra = vec3<f32>(0.0);
    var primary_key_dir = vec3<f16>(-0.3959h, 0.6862h, 0.6334h);
    var primary_key_tint = vec3<f16>(1.0h);
    var found_dir = false;
"#;

const SKINNED_LEAN_MID_F16_WGSL: &str = r#"
    var post_direct = vec3<f32>(0.0);
    let ms_comp = vec3<f32>(vec3<f16>(1.0h) + surf.f0 * surf.ms_k);
    if ((rim_global > 0.0) && (env_scale > 0.0) && (studio_fill > 0.0)) {
        let fill_dir_h = normalize(vec3<f16>(-primary_key_dir.x * 0.8h, 0.35h, -primary_key_dir.z * 0.9h));
        let fill_ndotl_h = dot(surf.n, fill_dir_h);
        if (fill_ndotl_h > 0.0h) {
            let fill_rad = vec3<f32>(0.72, 0.82, 1.0) * (rim_global * 1.45 * env_scale * studio_fill);
            post_direct += eval_lean_direct_brdf_h(surf, fill_dir_h, fill_ndotl_h, fill_rad);
        }
    }

    let refl = reflect(-v, n);
    var ambient_diff = vec3<f32>(0.0);
    var env_spec = vec3<f32>(0.0);
    let f_env = vec3<f32>(f_env_h);
    if (ibl_intensity > 0.0) {
        let rot_n = rotate_env_y(n, u.ibl_params.y, u.ibl_params.z);
        let rot_refl = rotate_env_y(refl, u.ibl_params.y, u.ibl_params.z);
        let irradiance = textureSampleLevel(ibl_irradiance, ibl_sampler, rot_n, 0.0).rgb * ibl_intensity;
        let prefiltered = textureSampleLevel(ibl_prefiltered, ibl_sampler, rot_refl, roughness * 5.0).rgb * ibl_intensity;
        ambient_diff = kd_env * albedo * (irradiance + u.ambient.rgb * u.ambient.w + hemi_extra) * ao;
        env_spec = prefiltered * f_env * ao;
    } else {
        let hemi = mix(vec3<f32>(0.32, 0.30, 0.28), vec3<f32>(0.88, 0.92, 1.0), n.y * 0.5 + 0.5);
        ambient_diff = kd_env * albedo * (hemi * u.ambient.rgb * u.ambient.w + hemi_extra) * ao;
        env_spec = studio_env(refl, vec3<f32>(primary_key_dir), vec3<f32>(primary_key_tint), roughness)
            * f_env * ms_comp * env_scale * ao;
    }

    var bevel = vec3<f32>(0.0);
    if (bevel_strength > 0.0001) {
        let edge = min(min(in.uv.x, 1.0 - in.uv.x), min(in.uv.y, 1.0 - in.uv.y));
        let ndl = max(f32(dot(surf.n, primary_key_dir)), 0.0);
        let b = (1.0 - smoothstep(0.0, 0.07, edge)) * bevel_strength * (0.35 + 0.65 * ndl);
        bevel = mix(albedo, vec3<f32>(1.0, 0.97, 0.9), 0.45) * b;
    }

    lo += ambient_diff + env_spec + bevel + post_direct;
"#;

const SKINNED_LEAN_TAIL_WGSL: &str = r#"
//@hook:    let hook_here = _relic_hook_at(in.world_pos);
//@hook:    lo = _relic_hook_grade(lo, hook_here);
    var shaded = lo;
    if (u.fog_color.w < 0.5) {
        let exposed = lo * select(-u.fog_color.w, 1.0, u.fog_color.w > -1e-4);
        shaded = tonemap_agx(max(exposed, vec3<f32>(0.0)));
    }
    var rgb = shaded;
    let fog_near = u.env_params.w;
    let fog_range = u.counts.w;
    if (fog_range > 0.0001 && in.emissive_fog_shadow.y > 0.5) {
        let dist = length(in.world_pos - u.camera_pos.xyz);
        let fog = clamp((dist - fog_near) / fog_range, 0.0, 1.0);
        if (fog > 0.0) {
//@hook:            let fog_rgb = _relic_hook_grade(fog_color_at(in.world_pos), hook_here);
//@hook:            rgb = mix(shaded, fog_rgb, fog);
            rgb = mix(shaded, fog_color_at(in.world_pos), fog); //@nohook
        }
    }
    return vec4<f32>(rgb, alpha);
}
"#;

/// Builds the solid (`discard`-free) `fs_unlit_solid` and `fs_lean_solid` WGSL entry points,
/// selecting the mixed-precision `enable f16;` BRDF core when `shader_f16` is `true`.
pub(super) fn build_skinned_fast_entry_points_wgsl(shader_f16: bool) -> String {
    let (brdf_helpers, head_tpl, light_body, mid, point_body) = if shader_f16 {
        (
            LEAN_BRDF_CORE_F16_WGSL,
            SKINNED_LEAN_HEAD_F16_WGSL,
            LEAN_LIGHT_BODY_F16_WGSL,
            SKINNED_LEAN_MID_F16_WGSL,
            MESH_PLAIN_POINT_BODY_F16_WGSL,
        )
    } else {
        (
            SKINNED_LEAN_BRDF_HELPERS_WGSL,
            SKINNED_LEAN_HEAD_WGSL,
            LEAN_LIGHT_BODY_WGSL,
            SKINNED_LEAN_MID_WGSL,
            MESH_PLAIN_POINT_BODY_WGSL,
        )
    };
    let lean_head = head_tpl.replace("/*MATERIAL_SAMPLES*/", BASE_SAMPLES_WGSL);
    format!(
        "{brdf_helpers}\n{SKINNED_UNLIT_SOLID_WGSL}\n{lean_head}{}{mid}{}{SKINNED_LEAN_TAIL_WGSL}",
        light_prefix_loop_wgsl(light_body),
        lean_light_point_tail_loop_wgsl_with(point_body, shader_f16),
    )
}
