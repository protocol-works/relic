//! WGSL shaders for [`super::SkinnedMeshPass`].

use crate::irradiance_volume::lit_irradiance_volume_wgsl;
use crate::light_clusters::{
    LIGHT_CLUSTER_WGSL, MeshShaderCaps, light_point_tail_loop_wgsl, light_prefix_loop_wgsl,
    wgsl_enable_directives,
};
use crate::mesh::wgsl::{
    BASE_SAMPLES_WGSL, LIGHTING_EXT_WGSL, LIGHTMAP_WGSL, MESH_LIGHT_BODY_WGSL,
    MESH_PLAIN_POINT_BODY_WGSL, MESH_UNSHADOWED_POINT_BODY_WGSL, PHYSICAL_EXT_WGSL,
    SHADOW_SAMPLING_WGSL, SURFACE_TRANSLUCENCY_WGSL, TRANSLUCENCY_WGSL, TRANSLUCENT_AMBIENT_WGSL,
};

#[path = "lean_shaders.rs"]
mod lean_shaders;

/// The lit skinned shader up to the light loop, which [`build_skinned_wgsl`] splices in.
const SKINNED_HEAD_WGSL: &str = r#"
const PI: f32 = 3.14159265359;
const TAU: f32 = 6.28318530718;

struct GpuLight {
    pos_kind: vec4<f32>,
    dir_range: vec4<f32>,
    color_intensity: vec4<f32>,
    spot_shadow: vec4<f32>,
};

struct ShadowSlot {
    light_view_proj: mat4x4<f32>,
    atlas_rect_bias: vec4<f32>,
};

struct SpotGoboSlot {
    light_view_proj: mat4x4<f32>,
    atlas_rect: vec4<f32>,
};

struct Uniforms {
    view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    fog_color: vec4<f32>,
    env_params: vec4<f32>,
    ambient: vec4<f32>,
    counts: vec4<f32>,
    ibl_params: vec4<f32>,
    csm_splits: vec4<f32>,
    camera_forward: vec4<f32>,
    light_grid: vec4<f32>,
    light_slices: vec4<f32>,
    irr_origin: vec4<f32>,
    irr_inv_size: vec4<f32>,
    irr_counts: vec4<f32>,
    irr_fog: vec4<f32>,
    light_gobo_slots: array<vec4<i32>, 32>,
    lights: array<GpuLight, 128>,
    shadows: array<ShadowSlot, 16>,
    gobos: array<SpotGoboSlot, 8>,
    view_proj_right: mat4x4<f32>,
    camera_pos_right: vec4<f32>,
    shadow_pcss_radii: array<vec4<f32>, 4>,
};

struct SkinnedDrawUniforms {
    joints: array<mat4x4<f32>, 64>,
    color_metallic: vec4<f32>,
    material_params: vec4<f32>,
    emissive_fog_shadow: vec4<f32>,
    uv_transform: vec4<f32>,
    physical_params: vec4<f32>,
    sheen_params: vec4<f32>,
    extra_params: vec4<f32>,
    volume_iridescence: vec4<f32>,
    aniso_film: vec4<f32>,
    lightmap_transform: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var shadow_atlas: texture_depth_2d;
@group(0) @binding(2) var shadow_sampler: sampler_comparison;
@group(0) @binding(3) var ibl_sampler: sampler;
@group(0) @binding(4) var ibl_irradiance: texture_cube<f32>;
@group(0) @binding(5) var ibl_prefiltered: texture_cube<f32>;
@group(0) @binding(6) var brdf_ltc_lut: texture_2d_array<f32>;
@group(0) @binding(7) var transmission_grab: texture_2d<f32>;

fn sample_brdf_lut(uv: vec2<f32>) -> vec4<f32> {
    return textureSampleLevel(brdf_ltc_lut, ibl_sampler, uv, 0, 0.0);
}

@group(1) @binding(0) var mat_sampler: sampler;
@group(1) @binding(1) var albedo_tex: texture_2d<f32>;
@group(1) @binding(2) var normal_tex: texture_2d<f32>;
@group(1) @binding(3) var roughness_tex: texture_2d<f32>;
@group(1) @binding(4) var emissive_tex: texture_2d<f32>;
@group(1) @binding(5) var ao_tex: texture_2d<f32>;

@group(2) @binding(0) var<uniform> skin: SkinnedDrawUniforms;

struct VertIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) joints: vec4<u32>,
    @location(4) weights: vec4<f32>,
    @location(5) lightmap_uv: vec2<f32>,
};

struct VertOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) @interpolate(flat) color_metallic: vec4<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) @interpolate(flat) emissive_fog_shadow: vec3<f32>,
    @location(5) @interpolate(flat) mat_params: vec4<f32>,
    @location(6) lightmap_uv: vec2<f32>,
};

fn rotate_env_y(v: vec3<f32>, cos_yaw: f32, sin_yaw: f32) -> vec3<f32> {
    return vec3<f32>(
        v.x * cos_yaw + v.z * sin_yaw,
        v.y,
        -v.x * sin_yaw + v.z * cos_yaw,
    );
}

@vertex
fn vs_main(v: VertIn) -> VertOut {
    let j = min(v.joints, vec4<u32>(63u));
    let w_sum = v.weights.x + v.weights.y + v.weights.z + v.weights.w;
    let w = select(vec4<f32>(1.0, 0.0, 0.0, 0.0), v.weights / w_sum, w_sum > 1e-6);
    let skin_mat = w.x * skin.joints[j.x]
        + w.y * skin.joints[j.y]
        + w.z * skin.joints[j.z]
        + w.w * skin.joints[j.w];

    let world_pos = (skin_mat * vec4<f32>(v.pos, 1.0)).xyz;

    let c0 = skin_mat[0].xyz;
    let c1 = skin_mat[1].xyz;
    let c2 = skin_mat[2].xyz;
    let det_sign = select(-1.0, 1.0, dot(c0, cross(c1, c2)) >= 0.0);
    let cof_n = (cross(c1, c2) * v.normal.x + cross(c2, c0) * v.normal.y + cross(c0, c1) * v.normal.z) * det_sign;
    let fallback_n = (skin_mat * vec4<f32>(v.normal, 0.0)).xyz;
    let raw_n = select(fallback_n, cof_n, dot(cof_n, cof_n) > 1e-12);
    let world_normal = normalize(select(vec3<f32>(0.0, 1.0, 0.0), raw_n, dot(raw_n, raw_n) > 1e-12));

    var out: VertOut;
    out.clip_pos = u.view_proj * vec4<f32>(world_pos, 1.0);
    out.world_pos = world_pos;
    out.world_normal = world_normal;
    out.color_metallic = skin.color_metallic;
    out.uv = v.uv * skin.uv_transform.xy + skin.uv_transform.zw;
    out.emissive_fog_shadow = skin.emissive_fog_shadow.xyz;
    out.mat_params = skin.material_params;
    out.lightmap_uv = lightmap_atlas_uv(v.lightmap_uv, skin.lightmap_transform);
    return out;
}

fn d_ggx_a2(ndoth: f32, a2: f32) -> f32 {
    let denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
    return a2 / max(PI * denom * denom, 1e-12);
}

fn pow5(x: f32) -> f32 {
    let x2 = x * x;
    return x2 * x2 * x;
}

fn f_schlick(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
    return f0 + (vec3<f32>(1.0) - f0) * pow5(clamp(1.0 - cos_theta, 0.0, 1.0));
}

fn f_schlick_roughness(cos_theta: f32, f0: vec3<f32>, roughness: f32) -> vec3<f32> {
    let max_f = max(vec3<f32>(1.0 - roughness), f0);
    return f0 + (max_f - f0) * pow5(clamp(1.0 - cos_theta, 0.0, 1.0));
}

fn d_charlie_inv(ndoth: f32, inv_alpha: f32) -> f32 {
    let sin2h = max(1.0 - ndoth * ndoth, 0.0078125);
    return (2.0 + inv_alpha) * pow(sin2h, inv_alpha * 0.5) / TAU;
}

fn v_neubelt(ndotv: f32, ndotl: f32) -> f32 {
    return 1.0 / max(4.0 * (ndotl + ndotv - ndotl * ndotv), 1e-4);
}

fn studio_env(refl: vec3<f32>, key_dir: vec3<f32>, key_tint: vec3<f32>, roughness: f32) -> vec3<f32> {
    let sky_t = smoothstep(-0.2, 0.9, refl.y);
    let ground = vec3<f32>(0.025, 0.022, 0.02);
    let zenith = vec3<f32>(0.24, 0.27, 0.34);
    let horizon = vec3<f32>(0.42, 0.40, 0.38) * exp(-abs(refl.y) * 5.0);

    let soft_sharp = mix(28.0, 2.5, roughness);
    let softbox = pow(max(dot(refl, normalize(key_dir + vec3<f32>(0.0, 0.45, 0.0))), 0.0), soft_sharp)
        * (1.6 - 1.05 * roughness) * vec3<f32>(1.0, 0.96, 0.88) * key_tint;
    let cool_panel = pow(max(dot(refl, normalize(vec3<f32>(0.7, 0.35, -0.6))), 0.0), mix(18.0, 2.0, roughness))
        * (0.75 - 0.45 * roughness) * vec3<f32>(0.68, 0.82, 1.0);

    return mix(ground, zenith, sky_t) + horizon * (1.0 - 0.5 * roughness) + softbox + cool_panel;
}

struct BrdfSurface {
    n: vec3<f32>,
    v: vec3<f32>,
    albedo_diff: vec3<f32>,
    f0: vec3<f32>,
    ndotv: f32,
    k_direct: f32,
    gv: f32,
    clearcoat: f32,
    cc_alpha2: f32,
    cc_k_direct: f32,
    gv_cc: f32,
    sheen_scaled: vec3<f32>,
    sheen_inv_alpha: f32,
    aniso_strength: f32,
    aniso_t: vec3<f32>,
    aniso_b: vec3<f32>,
    aniso_at: f32,
    aniso_ab: f32,
    aniso_iso: f32,
    base_f0: vec3<f32>,
    metallic: f32,
    irid_factor: f32,
    irid_ior: f32,
    irid_thickness_nm: f32,
    ms_k: f32,
};

fn build_brdf_surface(
    n: vec3<f32>,
    v: vec3<f32>,
    ndotv: f32,
    albedo: vec3<f32>,
    f0: vec3<f32>,
    metallic: f32,
    roughness: f32,
    transmission: f32,
    clearcoat: f32,
    cc_rough: f32,
    sheen_rgb: vec3<f32>,
    sheen_rough: f32,
) -> BrdfSurface {
    let alpha = max(roughness * roughness, 0.002);
    let r = roughness + 1.0;
    let k_direct = (r * r) * 0.125;
    let gv = ndotv / max(ndotv * (1.0 - k_direct) + k_direct, 1e-5);
    let active_cc = select(0.0, clearcoat, clearcoat > 1e-4);
    var cc_alpha2 = 0.0;
    var cc_k_direct = 0.0;
    var gv_cc = 0.0;
    if active_cc > 0.0 {
        let cc_alpha = max(cc_rough * cc_rough, 0.002);
        cc_alpha2 = cc_alpha * cc_alpha;
        let cc_r = cc_rough + 1.0;
        cc_k_direct = (cc_r * cc_r) * 0.125;
        gv_cc = ndotv / max(ndotv * (1.0 - cc_k_direct) + cc_k_direct, 1e-5);
    }
    let has_sheen = max(sheen_rgb.x, max(sheen_rgb.y, sheen_rgb.z)) > 1e-4;
    var sheen_inv_alpha = 0.0;
    if has_sheen {
        sheen_inv_alpha = 1.0 / max(sheen_rough * sheen_rough, 0.002);
    }
    var surf: BrdfSurface;
    surf.n = n;
    surf.v = v;
    surf.albedo_diff = albedo * ((1.0 - metallic) * (1.0 - transmission) * (1.0 / PI));
    surf.f0 = f0;
    surf.ndotv = ndotv;
    surf.k_direct = k_direct;
    surf.gv = gv;
    surf.clearcoat = active_cc;
    surf.cc_alpha2 = cc_alpha2;
    surf.cc_k_direct = cc_k_direct;
    surf.gv_cc = gv_cc;
    surf.sheen_scaled = select(vec3<f32>(0.0), (1.0 - metallic) * sheen_rgb, has_sheen);
    surf.sheen_inv_alpha = sheen_inv_alpha;
    // Isotropic until `brdf_with_anisotropy` stretches it; see `ggx_d`.
    surf.aniso_strength = 0.0;
    surf.aniso_at = alpha;
    surf.aniso_ab = alpha;
    surf.aniso_iso = alpha * alpha;
    surf.base_f0 = f0;
    surf.metallic = metallic;
    surf.irid_factor = 0.0;
    surf.irid_ior = 1.3;
    surf.irid_thickness_nm = 0.0;
    surf.ms_k = 0.0;
    return surf;
}

fn eval_direct_brdf(
    surf: BrdfSurface,
    l: vec3<f32>,
    ndotl: f32,
    radiance: vec3<f32>,
) -> vec3<f32> {
    let h = normalize(surf.v + l);
    let ndoth = max(dot(surf.n, h), 0.0);
    let vdoth = max(dot(surf.v, h), 0.0);

    let d = ggx_d(surf, h, ndoth);
    let gl = ndotl / max(ndotl * (1.0 - surf.k_direct) + surf.k_direct, 1e-5);
    let g = surf.gv * gl;
    var f = f_schlick(vdoth, surf.f0);
    if surf.irid_factor > 0.0 {
        let f_airy = eval_iridescence_airy(
            vdoth,
            surf.irid_ior,
            surf.irid_thickness_nm,
            surf.base_f0,
            surf.metallic,
        );
        f = mix(f_schlick(vdoth, surf.base_f0), f_airy, surf.irid_factor);
    }

    let inv_denom = 1.0 / max(4.0 * surf.ndotv * ndotl, 1e-4);
    let spec = (d * g * inv_denom) * f * (vec3<f32>(1.0) + surf.f0 * surf.ms_k);
    var base = (vec3<f32>(1.0) - f) * surf.albedo_diff + spec;

    if surf.sheen_inv_alpha > 0.0 {
        base += surf.sheen_scaled * (d_charlie_inv(ndoth, surf.sheen_inv_alpha) * v_neubelt(surf.ndotv, ndotl));
    }

    if surf.clearcoat > 0.0 {
        let d_cc = d_ggx_a2(ndoth, surf.cc_alpha2);
        let gl_cc = ndotl / max(ndotl * (1.0 - surf.cc_k_direct) + surf.cc_k_direct, 1e-5);
        let f_cc = f_schlick(vdoth, vec3<f32>(0.04));
        let spec_cc = (surf.clearcoat * d_cc * (surf.gv_cc * gl_cc) * inv_denom) * f_cc;
        base = base * (vec3<f32>(1.0) - surf.clearcoat * f_cc) + spec_cc;
    }

    return base * (radiance * ndotl);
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

fn point_attenuation_inv(dist2: f32, inv_dist: f32, cutoff_range: f32) -> f32 {
    let inv_sq = min(inv_dist * inv_dist, 25.0);
    if (cutoff_range <= 0.0) {
        return inv_sq;
    }
    let r2 = dist2 / (cutoff_range * cutoff_range);
    let window = clamp(1.0 - r2 * r2, 0.0, 1.0);
    return inv_sq * window * window;
}

/*SHADOW_SAMPLING*/
fn perturb_normal(
    geom_n: vec3<f32>,
    dp1: vec3<f32>,
    dp2: vec3<f32>,
    duv1: vec2<f32>,
    duv2: vec2<f32>,
    map_rgb: vec3<f32>,
    normal_scale: f32,
) -> vec3<f32> {
    if abs(normal_scale) <= 1e-4 {
        return geom_n;
    }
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
    let ts_n = vec3<f32>(
        (map_rgb.x * 2.0 - 1.0) * normal_scale,
        (map_rgb.y * 2.0 - 1.0) * normal_scale,
        max(map_rgb.z * 2.0 - 1.0, 1e-3),
    );
    return normalize(t * ts_n.x + b * ts_n.y + geom_n * ts_n.z);
}

fn specular_aa_roughness(raw_roughness: f32, dn1: vec3<f32>, dn2: vec3<f32>) -> f32 {
    // Tokuyoshi & Kaplanyan: the shading normal's screen-space variance widens the GGX lobe
    // in alpha^2 space (alpha = roughness^2), capped at kappa = 0.18 per pixel.
    let kernel_alpha2 = min(0.5 * (dot(dn1, dn1) + dot(dn2, dn2)), 0.18);
    let alpha = raw_roughness * raw_roughness;
    return clamp(sqrt(sqrt(alpha * alpha + kernel_alpha2)), 0.04, 1.0);
}

fn apply_skinned_unlit_tonemap_and_fog(
    world_pos: vec3<f32>,
    fog_flag: f32,
    base_rgb: vec3<f32>,
    alpha: f32,
) -> vec4<f32> {
//@hook:    let hook_here = _relic_hook_at(world_pos);
//@hook:    var shaded = _relic_hook_grade(base_rgb, hook_here);
    var shaded = base_rgb; //@nohook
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
    if (fog_range > 0.0001 && fog_flag > 0.5) {
        let dist = length(world_pos - u.camera_pos.xyz);
        let fog = clamp((dist - fog_near) / fog_range, 0.0, 1.0);
        if (fog > 0.0) {
//@hook:            let fog_rgb = _relic_hook_grade(fog_color_at(world_pos), hook_here);
//@hook:            rgb = mix(shaded, fog_rgb, fog);
            rgb = mix(shaded, fog_color_at(world_pos), fog); //@nohook
        }
    }
    return vec4<f32>(rgb, alpha);
}

fn shade_skinned_physical(
    in: VertOut,
    front_facing: bool,
    mat_skip: u32,
    albedo_sample: vec4<f32>,
    normal_sample: vec4<f32>,
    roughness_sample: vec4<f32>,
    emissive_sample: vec4<f32>,
    ao_sample: vec4<f32>,
    lightmap_sample: LightmapSample,
    dp1: vec3<f32>,
    dp2: vec3<f32>,
    duv1: vec2<f32>,
    duv2: vec2<f32>,
    unit_world_n: vec3<f32>,
    dn1: vec3<f32>,
    dn2: vec3<f32>,
    alpha: f32,
) -> vec4<f32> {
    var albedo = in.color_metallic.rgb * albedo_sample.rgb;
    let glow = in.emissive_fog_shadow.x;
    var shaded = albedo;
//@hook:    var hook_here = vec4<f32>(0.0);
    // Written by the shared light loop; only instanced meshes draw shadow catchers.
    var shadow_mask = 1.0;

    if glow >= 0.0 {
        let metallic = clamp(in.color_metallic.w, 0.0, 1.0);
        let base_raw_roughness = clamp(in.mat_params.x * roughness_sample.g, 0.04, 1.0);
        let rim_strength = max(in.mat_params.y, 0.0);
        let normal_scale = in.mat_params.w;
        let receive_shadow = in.emissive_fog_shadow.z >= 0.5;
        let ao_intensity = clamp(skin.extra_params.x, 0.0, 1.0);
        let ao = clamp(mix(1.0, ao_sample.r, ao_intensity), 0.0, 1.0);

        let base_clearcoat = clamp(skin.physical_params.x, 0.0, 1.0);
        let base_cc_rough = clamp(skin.physical_params.y, 0.04, 1.0);
        let transmission = clamp(skin.physical_params.z, 0.0, 1.0);
        let ior = clamp(skin.physical_params.w, 1.0, 2.5);
        let thickness_slot = skin.extra_params.z;
        let thickness = max(thickness_slot, 0.0);
        let sheen_rgb = max(skin.sheen_params.rgb, vec3<f32>(0.0));
        let sheen_rough = clamp(skin.sheen_params.w, 0.04, 1.0);

        let face_sign = select(-1.0, 1.0, front_facing);
        let geom_n = unit_world_n * face_sign;
        var mapped_n = geom_n;
        if ((mat_skip & 4u) == 0u) {
            mapped_n = perturb_normal(geom_n, dp1, dp2, duv1, duv2, normal_sample.rgb, normal_scale);
        }
        let ior_ratio = (ior - 1.0) / (ior + 1.0);
        let base_dielec_f0 = clamp(ior_ratio * ior_ratio, 0.0, 0.25);
        var wet_n = mapped_n;
        var wet_raw_rough = base_raw_roughness;
        var clearcoat = base_clearcoat;
        var wet_cc_rough = base_cc_rough;
        var dielec_f0 = base_dielec_f0;
        let wetness = clamp(skin.extra_params.w, 0.0, 1.0);
        if (wetness > 1e-4) {
            let wet = apply_material_wetness(
                wetness,
                albedo,
                metallic,
                base_raw_roughness,
                mapped_n,
                geom_n,
                normal_sample.a,
                ao,
                base_dielec_f0,
                base_clearcoat,
                base_cc_rough,
            );
            albedo = wet.albedo;
            wet_n = wet.n;
            wet_raw_rough = wet.raw_roughness;
            clearcoat = wet.clearcoat;
            wet_cc_rough = wet.cc_raw_roughness;
            dielec_f0 = wet.dielec_f0;
        }
        let n = wet_n;
        let roughness = specular_aa_roughness(wet_raw_rough, dn1, dn2);
        let cc_rough = select(
            base_cc_rough,
            specular_aa_roughness(wet_cc_rough, dn1, dn2),
            clearcoat > 1e-4,
        );

        let v = normalize(u.camera_pos.xyz - in.world_pos);
        let ndotv = max(dot(n, v), 1e-4);
        let base_f0 = mix(vec3<f32>(dielec_f0), albedo, metallic);
        var f0 = base_f0;
        // `xyz` Beer-Lambert absorption per world unit, `w` iridescence strength.
        let volume_iridescence = skin.volume_iridescence;
        // `xy` anisotropy strength * (cos, sin) of its rotation, `z` film IOR, `w` film nm.
        let aniso_film = skin.aniso_film;
        var irid_factor = 0.0;
        let irid_ior = max(aniso_film.z, 1.0);
        let irid_thickness_nm = max(aniso_film.w, 0.0);
        if volume_iridescence.w > 1e-4 {
            irid_factor = min(volume_iridescence.w, 1.0);
            let f_airy_v = eval_iridescence_airy(
                ndotv, irid_ior, irid_thickness_nm, base_f0, metallic,
            );
            f0 = mix(base_f0, f_airy_v, irid_factor);
        }

/*TRANSLUCENCY*/
        var surf = build_brdf_surface(
            n, v, ndotv, albedo, f0, metallic, roughness,
            diffuse_loss, clearcoat, cc_rough, sheen_rgb, sheen_rough,
        );
        surf.base_f0 = base_f0;
        surf.irid_factor = irid_factor;
        surf.irid_ior = irid_ior;
        surf.irid_thickness_nm = irid_thickness_nm;
        var brdf_lut = vec2<f32>(1.0, 0.0);
        var ms_k = 0.0;
        if ((u.ibl_params.x > 0.0) || (u.irr_fog.w > 0.5)) {
            brdf_lut = sample_brdf_lut(vec2<f32>(ndotv, roughness)).xy;
            let e_ss = max(brdf_lut.x + brdf_lut.y, 0.05);
            ms_k = select(0.0, 1.0 / e_ss - 1.0, u.irr_fog.w > 0.5);
        }
        surf.ms_k = ms_k;
        let ms_comp = vec3<f32>(1.0) + f0 * ms_k;
        let aniso_strength = min(length(aniso_film.xy), 1.0);
        if aniso_strength > 1e-4 {
            let stretch = aniso_direction(n, dp1, dp2, duv1, duv2, aniso_film.xy / aniso_strength);
            surf = brdf_with_anisotropy(surf, stretch, aniso_strength, roughness);
        }

        let env_scale = max(u.env_params.x, 0.0);
        let rim_global = max(u.env_params.y, 0.0);
        let bevel_strength = u.env_params.z;

        var lo = vec3<f32>(0.0);
        var hemi_extra = vec3<f32>(0.0);
        var hemi_back = vec3<f32>(0.0);
        var primary_key_dir = normalize(vec3<f32>(-0.45, 0.78, 0.72));
        var primary_key_tint = vec3<f32>(1.0);
        var found_dir = false;

"#;

/// The lit skinned shader between the prefix light loop (`0..pt_start`) and the trailing
/// unshadowed point-light loop (`pt_start..light_count`).
const SKINNED_MID_WGSL: &str = r#"
        var post_direct = vec3<f32>(0.0);
        let studio_fill = max(u.irr_fog.z, 0.0);
        if rim_global > 0.0 && env_scale > 0.0 && studio_fill > 0.0 {
            let fill_dir = normalize(vec3<f32>(-primary_key_dir.x * 0.8, 0.35, -primary_key_dir.z * 0.9));
            let fill_ndotl = dot(n, fill_dir);
            if fill_ndotl > 0.0 {
                let fill_rad = vec3<f32>(0.72, 0.82, 1.0) * (rim_global * 1.45 * env_scale * studio_fill);
                post_direct += eval_direct_brdf(surf, fill_dir, fill_ndotl, fill_rad);
            }
        }

        // The split sum already holds the Fresnel term, and diffuse light gets what it leaves.
        var f_env: vec3<f32>;
        var kd_env: vec3<f32>;
        if u.ibl_params.x > 0.0 {
            if irid_factor > 0.0 {
                let f_base_env = (base_f0 * brdf_lut.x + vec3<f32>(brdf_lut.y)) * (vec3<f32>(1.0) + base_f0 * ms_k);
                let e_ss_irid = brdf_lut.x + brdf_lut.y;
                let f_irid_env = f0 * e_ss_irid * (vec3<f32>(1.0) + f0 * ms_k);
                f_env = mix(f_base_env, f_irid_env, irid_factor);
            } else {
                f_env = (f0 * brdf_lut.x + vec3<f32>(brdf_lut.y)) * (vec3<f32>(1.0) + f0 * ms_k);
            }
            kd_env = max(vec3<f32>(1.0) - f_env, vec3<f32>(0.0)) * (1.0 - metallic);
        } else {
            if irid_factor > 0.0 {
                let f_base_env = f_schlick_roughness(ndotv, base_f0, roughness);
                let f_irid_env = mix(f0, max(vec3<f32>(1.0 - roughness), f0), pow5(clamp(1.0 - ndotv, 0.0, 1.0)) * 0.25);
                f_env = mix(f_base_env, f_irid_env, irid_factor);
            } else {
                f_env = f_schlick_roughness(ndotv, f0, roughness);
            }
            kd_env = max(vec3<f32>(1.0) - f_env, vec3<f32>(0.0)) * (1.0 - metallic);
        }
        var f_cc_env = 0.0;
        if surf.clearcoat > 0.0 {
            if u.ibl_params.x > 0.0 {
                // What the coat reflects of the environment, so the layer below gets the rest.
                let cc_brdf = sample_brdf_lut(vec2<f32>(ndotv, cc_rough)).xy;
                f_cc_env = 0.04 * cc_brdf.x + cc_brdf.y;
            } else {
                f_cc_env = f_schlick_roughness(ndotv, vec3<f32>(0.04), cc_rough).x;
            }
        }
        let cc_atten = 1.0 - clearcoat * f_cc_env;
        var refl = reflect(-v, n);
        if surf.aniso_strength > 0.0 {
            refl = aniso_reflection(surf, roughness);
        }

        let ibl_intensity = u.ibl_params.x;
        var ambient_diff = vec3<f32>(0.0);
        var env_spec = vec3<f32>(0.0);

        if ibl_intensity > 0.0 {
            let rot_n = rotate_env_y(n, u.ibl_params.y, u.ibl_params.z);
            let rot_refl = rotate_env_y(refl, u.ibl_params.y, u.ibl_params.z);
            let irradiance = textureSampleLevel(ibl_irradiance, ibl_sampler, rot_n, 0.0).rgb * ibl_intensity;
            let prefiltered = textureSampleLevel(ibl_prefiltered, ibl_sampler, rot_refl, roughness * 5.0).rgb * ibl_intensity;

            ambient_diff = kd_env * (1.0 - diffuse_loss) * albedo
                * (irradiance + u.ambient.rgb * u.ambient.w + hemi_extra) * ao * cc_atten;
            env_spec = prefiltered * f_env * ao * cc_atten;

            if surf.clearcoat > 0.0 {
                let cc_pref = textureSampleLevel(ibl_prefiltered, ibl_sampler, rot_refl, cc_rough * 5.0).rgb * ibl_intensity;
                env_spec += clearcoat * cc_pref * f_cc_env * ao;
            }
            if surf.sheen_inv_alpha > 0.0 {
                let sheen_alb = sample_brdf_lut(vec2<f32>(ndotv, sheen_rough)).z;
                ambient_diff += surf.sheen_scaled * sheen_alb * irradiance * ao * cc_atten;
            }
        } else {
            let hemi = mix(vec3<f32>(0.32, 0.30, 0.28), vec3<f32>(0.88, 0.92, 1.0), n.y * 0.5 + 0.5);
            ambient_diff = kd_env * (1.0 - diffuse_loss) * albedo
                * (hemi * u.ambient.rgb * u.ambient.w + hemi_extra) * ao * cc_atten;
            env_spec = studio_env(refl, primary_key_dir, primary_key_tint, roughness)
                * f_env * ms_comp * env_scale * ao * cc_atten;
            if surf.clearcoat > 0.0 {
                env_spec += studio_env(refl, primary_key_dir, primary_key_tint, cc_rough)
                    * (clearcoat * f_cc_env * env_scale * ao);
            }
            if surf.sheen_inv_alpha > 0.0 {
                let sheen_alb = sample_brdf_lut(vec2<f32>(ndotv, sheen_rough)).z;
                ambient_diff += surf.sheen_scaled * sheen_alb
                    * (hemi * u.ambient.rgb * max(u.ambient.w, 0.25) + vec3<f32>(0.25) * env_scale) * ao * cc_atten;
            }
        }

        ambient_diff += baked_diffuse(
            lightmap_sample, kd_env * (1.0 - diffuse_loss) * albedo * ao * cc_atten,
            in.world_pos, n, geom_n,
        );
/*TRANSLUCENT_AMBIENT*/

        var transmitted = vec3<f32>(0.0);
        if transmission > 0.001 {
            let eta = 1.0 / max(ior, 1.0);
            let raw_refr = refract(-v, n, eta);
            let refr_dir = select(-v, normalize(raw_refr), dot(raw_refr, raw_refr) > 1e-6);
            let exit_pos = in.world_pos + refr_dir * thickness;
            let refr_clip = u.view_proj * vec4<f32>(exit_pos, 1.0);
            let refr_ndc = refr_clip.xy / max(refr_clip.w, 1e-5);
            let refracted_uv = clamp(
                vec2<f32>(refr_ndc.x * 0.5 + 0.5, 0.5 - refr_ndc.y * 0.5),
                vec2<f32>(0.001),
                vec2<f32>(0.999),
            );
            let grab_mip = clamp(roughness, 0.0, 1.0) * u.ibl_params.w;
            let grab_rgb = max(
                textureSampleLevel(transmission_grab, ibl_sampler, refracted_uv, grab_mip).rgb,
                vec3<f32>(0.0),
            );
            transmitted = grab_rgb * albedo * transmission
                * (vec3<f32>(1.0) - f_env) * (1.0 - metallic) * cc_atten;
            let sigma_a = max(volume_iridescence.xyz, vec3<f32>(0.0));
            if max(sigma_a.x, max(sigma_a.y, sigma_a.z)) > 0.0 {
                transmitted *= exp(-sigma_a * thickness);
            }
//@hook:            if color_hook_data.eye.w != 0.0 {
//@hook:                // The hook has recoloured the scene behind the surface where it stands, so only the
//@hook:                // surface's filter is recoloured; the tail adds it to the surface's own light.
//@hook:                hook_here = _relic_hook_at(in.world_pos);
//@hook:                let through = albedo * transmission * (vec3<f32>(1.0) - f_env) * (1.0 - metallic)
//@hook:                    * cc_atten * exp(-sigma_a * thickness);
//@hook:                transmitted = grab_rgb * _relic_hook_filter(through, hook_here);
//@hook:            }
        }

        var fresnel_rim = vec3<f32>(0.0);
        let rim_factor = rim_strength * rim_global * studio_fill;
        if rim_factor > 0.0 {
            fresnel_rim = pow(1.0 - ndotv, 3.5) * rim_factor
                * mix(vec3<f32>(0.55, 0.65, 0.8), albedo, metallic * 0.75) * ao;
        }

        var bevel = vec3<f32>(0.0);
        if bevel_strength > 0.0001 {
            let edge = min(min(in.uv.x, 1.0 - in.uv.x), min(in.uv.y, 1.0 - in.uv.y));
            let ndl = max(dot(n, primary_key_dir), 0.0);
            let b = (1.0 - smoothstep(0.0, 0.07, edge)) * bevel_strength * (0.35 + 0.65 * ndl);
            bevel = mix(albedo, vec3<f32>(1.0, 0.97, 0.9), 0.45) * b;
        }

        let emissive_term = in.color_metallic.rgb * emissive_sample.rgb * (glow * 1.15);
        let non_point_hdr = ambient_diff + env_spec + fresnel_rim + bevel + emissive_term + post_direct;

"#;

/// The lit skinned shader after the trailing unshadowed point-light loop.
const SKINNED_TAIL_WGSL: &str = r#"
//@hook:        hook_here = _relic_hook_at(in.world_pos);
//@hook:        let hdr = _relic_hook_grade(non_point_hdr + lo, hook_here);
        let hdr = non_point_hdr + lo; //@nohook
        // The surface's own light takes the target's highlight roll-off. The scene seen through it
        // already has, so it is added afterwards.
        if u.fog_color.w >= 0.5 {
            shaded = hdr + transmitted;
        } else {
            let exposed = hdr * select(-u.fog_color.w, 1.0, u.fog_color.w > -1e-4);
            shaded = tonemap_agx(max(exposed, vec3<f32>(0.0))) + transmitted;
        }
//@hook:    } else {
//@hook:        hook_here = _relic_hook_at(in.world_pos);
//@hook:        shaded = _relic_hook_grade(shaded, hook_here);
//@hook:    }
//@hook:    if !(glow >= 0.0) && u.fog_color.w < 0.5 {
    } else if u.fog_color.w < 0.5 { //@nohook
        let exposed = max(
            shaded * select(-u.fog_color.w, 1.0, u.fog_color.w > -1e-4),
            vec3<f32>(0.0),
        );
        let peak = max(exposed.r, max(exposed.g, exposed.b));
        if peak > 0.85 {
            let compressed = 0.85 + 0.15 * (1.0 - exp(-(peak - 0.85) / 0.15));
            shaded = exposed * (compressed / peak);
        } else {
            shaded = exposed;
        }
    }

    var rgb = shaded;
    let fog_near = u.env_params.w;
    let fog_range = u.counts.w;
    if fog_range > 0.0001 && in.emissive_fog_shadow.y > 0.5 {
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

@fragment
fn fs_solid_physical(in: VertOut, @builtin(front_facing) front_facing: bool) -> @location(0) vec4<f32> {
/*MATERIAL_SAMPLES*/
    let alpha = clamp(in.mat_params.z * albedo_sample.a, 0.0, 1.0);
    return shade_skinned_physical(
        in, front_facing, mat_skip,
        albedo_sample, normal_sample, roughness_sample, emissive_sample, ao_sample,
        lightmap_sample, dp1, dp2, duv1, duv2, unit_world_n, dn1, dn2, alpha,
    );
}

fn skinned_cutout_alpha(
    raw_alpha: f32,
    raw_cutoff: f32,
    duv1: vec2<f32>,
    duv2: vec2<f32>,
    lod_bias: f32,
) -> vec2<f32> {
    var cutoff = raw_cutoff;
    var mip_scale = 0.0;
    if (raw_cutoff < 0.0) {
        let packed = -raw_cutoff;
        let q = floor((packed - 1e-5) * 0.5);
        cutoff = clamp(packed - q * 2.0, 0.0, 1.0);
        mip_scale = q * (1.0 / 512.0);
    }
    let alb_size = vec2<f32>(textureDimensions(albedo_tex, 0));
    let alb_texels = max(
        dot(duv1 * alb_size, duv1 * alb_size),
        dot(duv2 * alb_size, duv2 * alb_size),
    );
    let alb_mip = max(0.5 * log2(max(alb_texels, 1e-8)) + lod_bias, 0.0);
    let kept = raw_alpha * (1.0 + mip_scale * alb_mip);
    let sharp = clamp((kept - cutoff) / max(fwidth(kept), 1e-4) + 0.5, 0.0, 1.0);
    return vec2<f32>(cutoff, sharp);
}

@fragment
fn fs_main(in: VertOut, @builtin(front_facing) front_facing: bool) -> @location(0) vec4<f32> {
    // Uniform unlit early-out (`skin` and `lightmap_params` are `@group(2)` / `@group(1)` uniforms):
    // skips normal, roughness, emissive, AO, and lightmap fetches plus all PBR/light/shadow ALU.
    if (skin.emissive_fog_shadow.x < 0.0) {
        let mat_skip_u = u32(lightmap_params.z + 0.5);
        var albedo_u = vec4<f32>(1.0);
        let lod_bias_u = u.irr_fog.y;
        if ((mat_skip_u & 2u) == 0u) {
            if (lod_bias_u == 0.0) {
                albedo_u = textureSample(albedo_tex, mat_sampler, in.uv);
            } else {
                albedo_u = textureSampleBias(albedo_tex, mat_sampler, in.uv, lod_bias_u);
            }
        }
        let duv1_u = dpdx(in.uv);
        let duv2_u = dpdy(in.uv);
        let alpha_u = clamp(in.mat_params.z * albedo_u.a, 0.0, 1.0);
        let ca_u = skinned_cutout_alpha(alpha_u, skin.extra_params.y, duv1_u, duv2_u, lod_bias_u);
        if (ca_u.x > 0.0 && ca_u.y < 0.5) {
            discard;
        }
        return apply_skinned_unlit_tonemap_and_fog(
            in.world_pos,
            in.emissive_fog_shadow.y,
            in.color_metallic.rgb * albedo_u.rgb,
            alpha_u,
        );
    }

/*MATERIAL_SAMPLES*/
    let alpha = clamp(in.mat_params.z * albedo_sample.a, 0.0, 1.0);
    let ca = skinned_cutout_alpha(alpha, skin.extra_params.y, duv1, duv2, lod_bias);
    if (ca.x > 0.0 && ca.y < 0.5) {
        discard;
    }
    return shade_skinned_physical(
        in, front_facing, mat_skip,
        albedo_sample, normal_sample, roughness_sample, emissive_sample, ao_sample,
        lightmap_sample, dp1, dp2, duv1, duv2, unit_world_n, dn1, dn2, alpha,
    );
}

@fragment
fn fs_coverage(in: VertOut, @builtin(front_facing) front_facing: bool) -> @location(0) vec4<f32> {
    if (skin.emissive_fog_shadow.x < 0.0) {
        let mat_skip_u = u32(lightmap_params.z + 0.5);
        var albedo_u = vec4<f32>(1.0);
        let lod_bias_u = u.irr_fog.y;
        if ((mat_skip_u & 2u) == 0u) {
            if (lod_bias_u == 0.0) {
                albedo_u = textureSample(albedo_tex, mat_sampler, in.uv);
            } else {
                albedo_u = textureSampleBias(albedo_tex, mat_sampler, in.uv, lod_bias_u);
            }
        }
        let duv1_u = dpdx(in.uv);
        let duv2_u = dpdy(in.uv);
        let alpha_u = clamp(in.mat_params.z * albedo_u.a, 0.0, 1.0);
        let ca_u = skinned_cutout_alpha(alpha_u, skin.extra_params.y, duv1_u, duv2_u, lod_bias_u);
        let cov_u = select(ca_u.y, alpha_u, ca_u.x <= 0.0);
        if (ca_u.x > 0.0 && cov_u <= 0.0) {
            discard;
        }
        return apply_skinned_unlit_tonemap_and_fog(
            in.world_pos,
            in.emissive_fog_shadow.y,
            in.color_metallic.rgb * albedo_u.rgb,
            cov_u,
        );
    }

/*MATERIAL_SAMPLES*/
    let raw_alpha = clamp(in.mat_params.z * albedo_sample.a, 0.0, 1.0);
    let ca = skinned_cutout_alpha(raw_alpha, skin.extra_params.y, duv1, duv2, lod_bias);
    let alpha = select(ca.y, raw_alpha, ca.x <= 0.0);
    if (ca.x > 0.0 && alpha <= 0.0) {
        discard;
    }
    return shade_skinned_physical(
        in, front_facing, mat_skip,
        albedo_sample, normal_sample, roughness_sample, emissive_sample, ao_sample,
        lightmap_sample, dp1, dp2, duv1, duv2, unit_world_n, dn1, dn2, alpha,
    );
}
"#;

/// Transforms the monocular skinned-mesh WGSL module into its `VK_KHR_multiview` stereo variant.
pub(super) fn patch_skinned_wgsl_for_multiview(src: &str) -> String {
    let patched = src
        .replacen(
            "struct VertOut {",
            "var<private> _skinned_view_index: u32 = 0u;\n\nstruct VertOut {",
            1,
        )
        .replacen(
            "    @location(6) lightmap_uv: vec2<f32>,",
            "    @location(6) lightmap_uv: vec2<f32>,\n    @location(7) @interpolate(flat) view_index: u32,",
            1,
        )
        .replacen(
            "fn vs_main(v: VertIn) -> VertOut",
            "fn vs_main(v: VertIn, @builtin(view_index) view_index: u32) -> VertOut",
            1,
        )
        .replacen(
            "out.clip_pos = u.view_proj * vec4<f32>(world_pos, 1.0);",
            "if (view_index == 0u) {\n        out.clip_pos = u.view_proj * vec4<f32>(world_pos, 1.0);\n    } else {\n        out.clip_pos = u.view_proj_right * vec4<f32>(world_pos, 1.0);\n    }\n    out.view_index = view_index;",
            1,
        )
        .replace(
            "(in: VertOut, @builtin(front_facing) front_facing: bool) -> @location(0) vec4<f32> {",
            "(in: VertOut, @builtin(front_facing) front_facing: bool) -> @location(0) vec4<f32> {\n    _skinned_view_index = in.view_index;",
        );
    let split_idx = patched
        .find("fn light_cluster_mask")
        .or_else(|| patched.find("@fragment"));
    if let Some(frag_idx) = split_idx {
        let (head, tail) = patched.split_at(frag_idx);
        let tail_patched = tail
            .replace(
                "u.camera_pos.xyz",
                "select(u.camera_pos.xyz, u.camera_pos_right.xyz, _skinned_view_index != 0u)",
            )
            .replace(
                "let refr_clip = u.view_proj * vec4<f32>(exit_pos, 1.0);",
                "var refr_clip = u.view_proj * vec4<f32>(exit_pos, 1.0);\n            if (_skinned_view_index != 0u) {\n                refr_clip = u.view_proj_right * vec4<f32>(exit_pos, 1.0);\n            }",
            );
        format!("{head}{tail_patched}")
    } else {
        patched
    }
}

/// The lit skinned shader: its own vertex stage around the light loops and cluster lookup it
/// shares with the instanced mesh shader, plus `discard`-free `fs_unlit_solid`, `fs_lean_solid`
/// (mixed-precision `enable f16;` when `shader_f16` is `true`), and `fs_solid_physical` entry points.
pub(super) fn build_skinned_wgsl(shader_f16: bool) -> String {
    let enables = wgsl_enable_directives(MeshShaderCaps {
        shader_f16,
        subgroups: false,
    });
    let head = SKINNED_HEAD_WGSL
        .replace("/*TRANSLUCENCY*/", SURFACE_TRANSLUCENCY_WGSL)
        .replace("/*SHADOW_SAMPLING*/", SHADOW_SAMPLING_WGSL)
        .replacen(
            "fn apply_skinned_unlit_tonemap_and_fog(",
            &format!("{LIGHT_CLUSTER_WGSL}\nfn apply_skinned_unlit_tonemap_and_fog("),
            1,
        );
    let tail = SKINNED_TAIL_WGSL.replace("/*MATERIAL_SAMPLES*/", BASE_SAMPLES_WGSL);
    let fast_entries = lean_shaders::build_skinned_fast_entry_points_wgsl(shader_f16);
    format!(
        "{enables}{head}{}{}{}{tail}\n{fast_entries}\n{}\n{}\n{PHYSICAL_EXT_WGSL}\n{LIGHTING_EXT_WGSL}\n{LIGHTMAP_WGSL}{TRANSLUCENCY_WGSL}",
        light_prefix_loop_wgsl(MESH_LIGHT_BODY_WGSL),
        SKINNED_MID_WGSL.replace("/*TRANSLUCENT_AMBIENT*/", TRANSLUCENT_AMBIENT_WGSL),
        light_point_tail_loop_wgsl(MESH_PLAIN_POINT_BODY_WGSL, MESH_UNSHADOWED_POINT_BODY_WGSL),
        crate::post::TONEMAP_AGX_WGSL,
        lit_irradiance_volume_wgsl()
    )
}

/// Builds the Dual-Quaternion Skinning variant of the lit skinned WGSL module, swapping only the
/// `@group(2)` joint-palette uniform layout (`64 × GpuDualQuat`, `2,208` B) and `vs_main` while
/// sharing every PBR/lean/unlit/cutout/coverage fragment entry point, multiview patch and colour
/// hook.
pub(super) fn build_skinned_dqs_wgsl(shader_f16: bool) -> String {
    use super::dqs_shaders::{
        SKINNED_DQS_EVAL_WGSL, SKINNED_DQS_UNIFORM_STRUCT_WGSL, SKINNED_DQS_VS_MAIN_WGSL,
    };

    const LBS_UNIFORM_STRUCT: &str = r#"struct SkinnedDrawUniforms {
    joints: array<mat4x4<f32>, 64>,
    color_metallic: vec4<f32>,
    material_params: vec4<f32>,
    emissive_fog_shadow: vec4<f32>,
    uv_transform: vec4<f32>,
    physical_params: vec4<f32>,
    sheen_params: vec4<f32>,
    extra_params: vec4<f32>,
    volume_iridescence: vec4<f32>,
    aniso_film: vec4<f32>,
    lightmap_transform: vec4<f32>,
};"#;

    const LBS_VS_MAIN: &str = r#"@vertex
fn vs_main(v: VertIn) -> VertOut {
    let j = min(v.joints, vec4<u32>(63u));
    let w_sum = v.weights.x + v.weights.y + v.weights.z + v.weights.w;
    let w = select(vec4<f32>(1.0, 0.0, 0.0, 0.0), v.weights / w_sum, w_sum > 1e-6);
    let skin_mat = w.x * skin.joints[j.x]
        + w.y * skin.joints[j.y]
        + w.z * skin.joints[j.z]
        + w.w * skin.joints[j.w];

    let world_pos = (skin_mat * vec4<f32>(v.pos, 1.0)).xyz;

    let c0 = skin_mat[0].xyz;
    let c1 = skin_mat[1].xyz;
    let c2 = skin_mat[2].xyz;
    let det_sign = select(-1.0, 1.0, dot(c0, cross(c1, c2)) >= 0.0);
    let cof_n = (cross(c1, c2) * v.normal.x + cross(c2, c0) * v.normal.y + cross(c0, c1) * v.normal.z) * det_sign;
    let fallback_n = (skin_mat * vec4<f32>(v.normal, 0.0)).xyz;
    let raw_n = select(fallback_n, cof_n, dot(cof_n, cof_n) > 1e-12);
    let world_normal = normalize(select(vec3<f32>(0.0, 1.0, 0.0), raw_n, dot(raw_n, raw_n) > 1e-12));

    var out: VertOut;
    out.clip_pos = u.view_proj * vec4<f32>(world_pos, 1.0);
    out.world_pos = world_pos;
    out.world_normal = world_normal;
    out.color_metallic = skin.color_metallic;
    out.uv = v.uv * skin.uv_transform.xy + skin.uv_transform.zw;
    out.emissive_fog_shadow = skin.emissive_fog_shadow.xyz;
    out.mat_params = skin.material_params;
    out.lightmap_uv = lightmap_atlas_uv(v.lightmap_uv, skin.lightmap_transform);
    return out;
}"#;

    let dqs_vs_block = format!("{SKINNED_DQS_EVAL_WGSL}\n{SKINNED_DQS_VS_MAIN_WGSL}");
    build_skinned_wgsl(shader_f16)
        .replacen(LBS_UNIFORM_STRUCT, SKINNED_DQS_UNIFORM_STRUCT_WGSL, 1)
        .replacen(LBS_VS_MAIN, &dqs_vs_block, 1)
}
