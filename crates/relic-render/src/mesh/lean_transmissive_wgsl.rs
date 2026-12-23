//! Lean refractive-transmission PBR WGSL shader permutation
//! ([`super::MeshShadingProfile::LeanTransmissive`]) for [`super::super::InstancedMeshPass`].
//!
//! Selected automatically by [`crate::Renderer`] whenever a transmissive draw (`transmission > 0`,
//! e.g. `PhysicalMaterial::refractive_glass`, `tinted_glass`, or `diamond`) has no extended
//! coating or micro-surface lobes (`clearcoat`, `sheen`, `translucency`, `anisotropy`,
//! `iridescence`, `wetness`, `glints`, `shadow_catcher`, or `@group(2)` `surface_detail`).
//! Replaces the `34`-float `FullPhysical` uber-shader with the `17`-float isotropic
//! `LeanBrdfSurface` plus custom dielectric IOR, screen-space `transmission_grab` refraction,
//! and Beer–Lambert volume attenuation.

use crate::irradiance_volume::lit_irradiance_volume_wgsl;
use crate::light_clusters::{
    LIGHT_CLUSTER_WGSL, MeshShaderCaps, lean_light_point_tail_loop_wgsl_with,
    light_cluster_uniform_init_wgsl, light_prefix_loop_wgsl_with, wgsl_enable_directives,
};

use super::super::InstanceData;
use super::super::lighting_ext_wgsl::SPOT_GOBO_WGSL;
use super::super::lightmap_wgsl::LIGHTMAP_WGSL;
use super::super::shadow_wgsl::SHADOW_SAMPLING_WGSL;
use super::super::surface_detail_wgsl::{BASE_ALBEDO_WGSL, BASE_NORMAL_WGSL, BASE_SAMPLES_WGSL};
use super::super::wgsl::MESH_PLAIN_POINT_BODY_WGSL;
use super::brdf::{
    LEAN_BRDF_CORE_F16_WGSL, LEAN_BRDF_CORE_WGSL, LEAN_LIGHT_BODY_F16_WGSL, LEAN_LIGHT_BODY_WGSL,
    LEAN_PERTURB_NORMAL_WGSL, LEAN_SHARED_LTC_ENV_WGSL, MESH_PLAIN_POINT_BODY_F16_WGSL,
};
use super::{
    LEAN_CUTOUT_HELPERS_WGSL, LEAN_DITHER_SHADOW_FADE_WGSL, LEAN_FRAGMENT_TAIL_WGSL,
    LEAN_MATERIAL_GROUP_WGSL, LEAN_SCENE_HEADER_WGSL, LEAN_SOLID_SHADOW_FADE_WGSL,
    LEAN_TEXTURED_CUTOUT_COVERAGE_WGSL, LEAN_TEXTURED_CUTOUT_DISCARD_WGSL,
    LEAN_TEXTURED_SOLID_ALPHA_WGSL,
};

/// `10 × vec4<f32>` (`160` B of `192` B stride) instance attributes read by
/// [`super::MeshShadingProfile::LeanTransmissive`] (`locations 3..=10`, `location 12`
/// `volume_iridescence`, and `location 14` `lightmap_transform`).
pub(crate) const LEAN_TRANSMISSIVE_INSTANCE_ATTRS: [wgpu::VertexAttribute; 10] = [
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x4,
        offset: std::mem::offset_of!(InstanceData, pos_emissive) as u64,
        shader_location: 3,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x4,
        offset: std::mem::offset_of!(InstanceData, scale_fog) as u64,
        shader_location: 4,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x4,
        offset: std::mem::offset_of!(InstanceData, rotation) as u64,
        shader_location: 5,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x4,
        offset: std::mem::offset_of!(InstanceData, color_metallic) as u64,
        shader_location: 6,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x4,
        offset: std::mem::offset_of!(InstanceData, material_params) as u64,
        shader_location: 7,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x4,
        offset: std::mem::offset_of!(InstanceData, uv_transform) as u64,
        shader_location: 8,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x4,
        offset: std::mem::offset_of!(InstanceData, shadow_flags) as u64,
        shader_location: 9,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x4,
        offset: std::mem::offset_of!(InstanceData, physical_params) as u64,
        shader_location: 10,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x4,
        offset: std::mem::offset_of!(InstanceData, volume_iridescence) as u64,
        shader_location: 12,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x4,
        offset: std::mem::offset_of!(InstanceData, lightmap_transform) as u64,
        shader_location: 14,
    },
];

const LEAN_TRANSMISSIVE_GRAB_BINDING_WGSL: &str = r#"
@group(0) @binding(7) var transmission_grab: texture_2d<f32>;
"#;

const LEAN_TRANSMISSIVE_SOLID_VERTEX_WGSL: &str = r#"
struct VertIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal_oct: vec2<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) inst_pos_emissive: vec4<f32>,
    @location(4) inst_scale_fog: vec4<f32>,
    @location(5) inst_rot: vec4<f32>,
    @location(6) inst_color_metallic: vec4<f32>,
    @location(7) inst_material: vec4<f32>,
    @location(8) inst_uv_transform: vec4<f32>,
    @location(9) inst_shadow_flags: vec4<f32>,
    @location(10) inst_physical: vec4<f32>,
    @location(12) inst_volume_iridescence: vec4<f32>,
    @location(14) inst_lightmap: vec4<f32>,
    @location(15) lightmap_uv: vec2<f32>,
};

struct VertOut {
    @invariant @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) @interpolate(flat) color_metallic: vec4<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) @interpolate(flat) emissive_fog_shadow_ao: vec4<f32>,
    @location(5) @interpolate(flat) mat_params: vec4<f32>,
    @location(6) @interpolate(flat) trans_ior_thick: vec3<f32>,
    @location(7) @interpolate(flat) sigma_a: vec3<f32>,
    @location(8) lightmap_uv: vec2<f32>,
};

@vertex
fn vs_main(v: VertIn) -> VertOut {
    let scaled = v.pos * v.inst_scale_fog.xyz;
    let world_pos = v.inst_pos_emissive.xyz + quat_rotate(v.inst_rot, scaled);
    let safe_scale = max(abs(v.inst_scale_fog.xyz), vec3<f32>(1e-5));
    let local_normal = decode_oct_normal(v.normal_oct);
    let world_normal = normalize(quat_rotate(v.inst_rot, local_normal / safe_scale));

    var out: VertOut;
    out.clip_pos = u.view_proj * vec4<f32>(world_pos, 1.0);
    out.world_pos = world_pos;
    out.world_normal = world_normal;
    out.color_metallic = v.inst_color_metallic;
    out.uv = v.uv * v.inst_uv_transform.xy + v.inst_uv_transform.zw;
    out.emissive_fog_shadow_ao = vec4<f32>(
        v.inst_pos_emissive.w,
        v.inst_scale_fog.w,
        v.inst_shadow_flags.x,
        v.inst_shadow_flags.y,
    );
    out.mat_params = v.inst_material;
    out.trans_ior_thick = vec3<f32>(
        clamp(v.inst_physical.z, 0.0, 1.0),
        max(v.inst_physical.w, 1.0),
        max(v.inst_shadow_flags.w, 0.0),
    );
    out.sigma_a = max(v.inst_volume_iridescence.xyz, vec3<f32>(0.0));
    out.lightmap_uv = lightmap_atlas_uv(v.lightmap_uv, v.inst_lightmap);
    return out;
}
"#;

const LEAN_TRANSMISSIVE_CUTOUT_VERTEX_WGSL: &str = r#"
struct VertIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal_oct: vec2<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) inst_pos_emissive: vec4<f32>,
    @location(4) inst_scale_fog: vec4<f32>,
    @location(5) inst_rot: vec4<f32>,
    @location(6) inst_color_metallic: vec4<f32>,
    @location(7) inst_material: vec4<f32>,
    @location(8) inst_uv_transform: vec4<f32>,
    @location(9) inst_shadow_flags: vec4<f32>,
    @location(10) inst_physical: vec4<f32>,
    @location(12) inst_volume_iridescence: vec4<f32>,
    @location(14) inst_lightmap: vec4<f32>,
    @location(15) lightmap_uv: vec2<f32>,
};

struct VertOut {
    @invariant @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) @interpolate(flat) color_metallic: vec4<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) @interpolate(flat) emissive_fog_shadow_ao: vec4<f32>,
    @location(5) @interpolate(flat) mat_params: vec4<f32>,
    @location(6) @interpolate(flat) packed_cutoff: f32,
    @location(7) @interpolate(flat) trans_ior_thick: vec3<f32>,
    @location(8) @interpolate(flat) sigma_a: vec3<f32>,
    @location(9) lightmap_uv: vec2<f32>,
};

@vertex
fn vs_main(v: VertIn) -> VertOut {
    let scaled = v.pos * v.inst_scale_fog.xyz;
    let world_pos = v.inst_pos_emissive.xyz + quat_rotate(v.inst_rot, scaled);
    let safe_scale = max(abs(v.inst_scale_fog.xyz), vec3<f32>(1e-5));
    let local_normal = decode_oct_normal(v.normal_oct);
    let world_normal = normalize(quat_rotate(v.inst_rot, local_normal / safe_scale));

    var out: VertOut;
    out.clip_pos = u.view_proj * vec4<f32>(world_pos, 1.0);
    out.world_pos = world_pos;
    out.world_normal = world_normal;
    out.color_metallic = v.inst_color_metallic;
    out.uv = v.uv * v.inst_uv_transform.xy + v.inst_uv_transform.zw;
    out.emissive_fog_shadow_ao = vec4<f32>(
        v.inst_pos_emissive.w,
        v.inst_scale_fog.w,
        v.inst_shadow_flags.x,
        v.inst_shadow_flags.y,
    );
    out.mat_params = v.inst_material;
    out.packed_cutoff = v.inst_shadow_flags.z;
    out.trans_ior_thick = vec3<f32>(
        clamp(v.inst_physical.z, 0.0, 1.0),
        max(v.inst_physical.w, 1.0),
        max(v.inst_shadow_flags.w, 0.0),
    );
    out.sigma_a = max(v.inst_volume_iridescence.xyz, vec3<f32>(0.0));
    out.lightmap_uv = lightmap_atlas_uv(v.lightmap_uv, v.inst_lightmap);
    return out;
}
"#;

const LEAN_TRANSMISSIVE_HEAD_F32_WGSL: &str = r#"
@fragment
fn fs_main(in: VertOut, @builtin(front_facing) front_facing: bool) -> @location(0) vec4<f32> {
/*MATERIAL_SAMPLES*/
/*CLUSTER_MASK*/
/*ALBEDO*/
/*CUTOUT*/

/*SHADOW_FADE*/

    let glow = in.emissive_fog_shadow_ao.x;
    var shaded = albedo;
//@hook:    var hook_here = vec4<f32>(0.0);

    if glow >= 0.0 {
        let metallic = clamp(in.color_metallic.w, 0.0, 1.0);
        let base_raw_roughness = clamp(in.mat_params.x * roughness_sample.g, 0.04, 1.0);
        let rim_strength = max(in.mat_params.y, 0.0);
        let normal_scale = in.mat_params.w;
        let receive_shadow = (shadow_mode >= 0.5) && (u.counts.y > 0.0);
        let ao_intensity = clamp(in.emissive_fog_shadow_ao.w, 0.0, 1.0);
        let ao = clamp(mix(1.0, ao_sample.r, ao_intensity), 0.0, 1.0);

        let transmission = in.trans_ior_thick.x;
        let ior = in.trans_ior_thick.y;
        let thickness = in.trans_ior_thick.z;

        let face_sign = select(-1.0, 1.0, front_facing);
        let geom_n = unit_world_n * face_sign;
/*NORMAL*/
        let n = mapped_n;
        let roughness = specular_aa_roughness(base_raw_roughness, dn1, dn2);

        let v = normalize(u.camera_pos.xyz - in.world_pos);
        let ndotv = max(dot(n, v), 1e-4);
        let ior_r = (ior - 1.0) / (ior + 1.0);
        let f0 = mix(vec3<f32>(ior_r * ior_r), albedo, metallic);

        let ibl_intensity = u.ibl_params.x;
        var brdf_xy = vec2<f32>(1.0, 0.0);
        var ms_k = 0.0;
        if (ibl_intensity > 0.0 || u.irr_fog.w > 0.5) {
            brdf_xy = sample_brdf_lut(vec2<f32>(ndotv, roughness)).xy;
            let e_ss = max(brdf_xy.x + brdf_xy.y, 0.05);
            ms_k = select(0.0, 1.0 / e_ss - 1.0, u.irr_fog.w > 0.5);
        }
        let diff_albedo = albedo * (1.0 - transmission);
        let surf = build_lean_brdf_surface(n, v, ndotv, diff_albedo, f0, metallic, roughness, ms_k);

        let env_scale = max(u.env_params.x, 0.0);
        let rim_global = max(u.env_params.y, 0.0);
        let bevel_strength = u.env_params.z;
        let studio_fill = max(u.irr_fog.z, 0.0);

        // The split sum already holds the Fresnel term, and diffuse light gets what it leaves.
        var f_env: vec3<f32>;
        var kd_env: vec3<f32>;
        if u.ibl_params.x > 0.0 {
            f_env = (f0 * brdf_xy.x + vec3<f32>(brdf_xy.y)) * (vec3<f32>(1.0) + f0 * ms_k);
            kd_env = max(vec3<f32>(1.0) - f_env, vec3<f32>(0.0)) * (1.0 - metallic);
        } else {
            f_env = f_schlick_roughness(ndotv, f0, roughness);
            kd_env = (vec3<f32>(1.0) - f_env) * (1.0 - metallic);
        }

        var lo = vec3<f32>(0.0);
        lo = baked_diffuse(
            lightmap_sample, kd_env * diff_albedo * ao,
            in.world_pos, n, geom_n,
        ) + in.color_metallic.rgb * emissive_sample.rgb * (glow * 1.15);
        let rim_factor = rim_strength * rim_global * studio_fill;
        if rim_factor > 0.0 {
            lo += pow(1.0 - ndotv, 3.5) * rim_factor
                * mix(vec3<f32>(0.55, 0.65, 0.8), albedo, metallic * 0.75);
        }

        var hemi_extra = vec3<f32>(0.0);
        var primary_key_dir = vec3<f32>(-0.3958974, 0.6862222, 0.6334359);
        var primary_key_tint = vec3<f32>(1.0);
        var found_dir = false;

"#;

const LEAN_TRANSMISSIVE_MID_F32_WGSL: &str = r#"
        var post_direct = vec3<f32>(0.0);
        if rim_global > 0.0 && env_scale > 0.0 && studio_fill > 0.0 {
            let fill_dir = normalize(vec3<f32>(-primary_key_dir.x * 0.8, 0.35, -primary_key_dir.z * 0.9));
            let fill_ndotl = dot(n, fill_dir);
            if fill_ndotl > 0.0 {
                let fill_rad = vec3<f32>(0.72, 0.82, 1.0) * (rim_global * 1.45 * env_scale * studio_fill);
                post_direct += eval_lean_direct_brdf(surf, fill_dir, fill_ndotl, fill_rad);
            }
        }

        let refl = reflect(-v, n);
        let ms_comp = vec3<f32>(1.0) + f0 * ms_k;
        var ambient_diff = vec3<f32>(0.0);
        var env_spec = vec3<f32>(0.0);

        if ibl_intensity > 0.0 {
            let rot_n = rotate_env_y(n, u.ibl_params.y, u.ibl_params.z);
            let rot_refl = rotate_env_y(refl, u.ibl_params.y, u.ibl_params.z);
            let irradiance = textureSampleLevel(ibl_irradiance, ibl_sampler, rot_n, 0.0).rgb * ibl_intensity;
            let prefiltered = textureSampleLevel(ibl_prefiltered, ibl_sampler, rot_refl, roughness * 5.0).rgb * ibl_intensity;

            ambient_diff = kd_env * diff_albedo * (irradiance + u.ambient.rgb * u.ambient.w + hemi_extra) * ao;
            env_spec = prefiltered * f_env * ao;
        } else {
            let hemi = mix(vec3<f32>(0.32, 0.30, 0.28), vec3<f32>(0.88, 0.92, 1.0), n.y * 0.5 + 0.5);
            ambient_diff = kd_env * diff_albedo * (hemi * u.ambient.rgb * u.ambient.w + hemi_extra) * ao;
            env_spec = studio_env(refl, primary_key_dir, primary_key_tint, roughness)
                * f_env * ms_comp * env_scale * ao;
        }

        var transmitted = vec3<f32>(0.0);
        if transmission > 0.001 {
            let eta = 1.0 / ior;
            let raw_refr = refract(-v, n, eta);
            let refr_dir = select(-v, normalize(raw_refr), dot(raw_refr, raw_refr) > 1e-6);
            let exit_pos = in.world_pos + refr_dir * thickness;
            let refr_clip = u.view_proj * vec4<f32>(exit_pos, 1.0);
            let refr_ndc = refr_clip.xy / max(refr_clip.w, 1e-5);
            // Mirrored past the edge of the picture, as in the full shader.
            let past_uv = abs(vec2<f32>(refr_ndc.x * 0.5 + 0.5, 0.5 - refr_ndc.y * 0.5));
            let refracted_uv = clamp(
                vec2<f32>(1.0) - abs(vec2<f32>(1.0) - past_uv),
                vec2<f32>(0.001),
                vec2<f32>(0.999),
            );
            let grab_mip = clamp(roughness, 0.0, 1.0) * u.ibl_params.w;
            let grab_rgb = max(
                textureSampleLevel(transmission_grab, ibl_sampler, refracted_uv, grab_mip).rgb,
                vec3<f32>(0.0),
            );
            transmitted = grab_rgb * albedo * transmission * kd_env;
            if max(in.sigma_a.x, max(in.sigma_a.y, in.sigma_a.z)) > 0.0 {
                transmitted *= exp(-in.sigma_a * thickness);
            }
//@hook:            if color_hook_data.eye.w != 0.0 {
//@hook:                // The hook has recoloured the scene behind the surface where it stands, so only the
//@hook:                // surface's filter is recoloured; the tail adds it to the surface's own light.
//@hook:                hook_here = _relic_hook_at(in.world_pos);
//@hook:                let through = albedo * transmission * kd_env * exp(-in.sigma_a * thickness);
//@hook:                transmitted = grab_rgb * _relic_hook_filter(through, hook_here);
//@hook:            }
        }

        var bevel = vec3<f32>(0.0);
        if bevel_strength > 0.0001 {
            let edge = min(min(in.uv.x, 1.0 - in.uv.x), min(in.uv.y, 1.0 - in.uv.y));
            let ndl = max(dot(n, primary_key_dir), 0.0);
            let b = (1.0 - smoothstep(0.0, 0.07, edge)) * bevel_strength * (0.35 + 0.65 * ndl);
            bevel = mix(albedo, vec3<f32>(1.0, 0.97, 0.9), 0.45) * b;
        }
        lo += ambient_diff + env_spec + bevel + post_direct;
"#;

const LEAN_TRANSMISSIVE_HEAD_F16_WGSL: &str = r#"
@fragment
fn fs_main(in: VertOut, @builtin(front_facing) front_facing: bool) -> @location(0) vec4<f32> {
/*MATERIAL_SAMPLES*/
/*CLUSTER_MASK*/
/*ALBEDO*/
/*CUTOUT*/

/*SHADOW_FADE*/

    let glow = in.emissive_fog_shadow_ao.x;
    var shaded = albedo;
//@hook:    var hook_here = vec4<f32>(0.0);

    if (glow >= 0.0) {
        let metallic = clamp(in.color_metallic.w, 0.0, 1.0);
        let metallic_h = f16(metallic);
        let albedo_h = vec3<f16>(clamp(albedo, vec3<f32>(0.0), vec3<f32>(65504.0)));
        let base_raw_roughness = clamp(in.mat_params.x * roughness_sample.g, 0.045, 1.0);
        let rim_strength = max(in.mat_params.y, 0.0);
        let normal_scale = in.mat_params.w;
        let receive_shadow = (shadow_mode >= 0.5) && (u.counts.y > 0.0);
        let ao_intensity = clamp(in.emissive_fog_shadow_ao.w, 0.0, 1.0);
        let ao = clamp(mix(1.0, ao_sample.r, ao_intensity), 0.0, 1.0);

        let transmission = in.trans_ior_thick.x;
        let ior = in.trans_ior_thick.y;
        let thickness = in.trans_ior_thick.z;

        let face_sign = select(-1.0, 1.0, front_facing);
        let geom_n = unit_world_n * face_sign;
/*NORMAL*/
        let n = mapped_n;
        let n_h = vec3<f16>(n);
        let roughness = specular_aa_roughness_f16_safe(base_raw_roughness, dn1, dn2);
        let roughness_h = f16(roughness);

        let v = normalize(u.camera_pos.xyz - in.world_pos);
        let v_h = vec3<f16>(v);
        let ndotv_h = max(dot(n_h, v_h), 1e-3h);
        let ior_r = (ior - 1.0) / (ior + 1.0);
        let f0_h = mix(vec3<f16>(f16(ior_r * ior_r)), albedo_h, metallic_h);

        let ibl_intensity = u.ibl_params.x;
        var brdf_xy = vec2<f16>(1.0h, 0.0h);
        var ms_k_h = 0.0h;
        if ((ibl_intensity > 0.0) || (u.irr_fog.w > 0.5)) {
            brdf_xy = vec2<f16>(sample_brdf_lut(vec2<f32>(f32(ndotv_h), roughness)).xy);
            let e_ss = max(brdf_xy.x + brdf_xy.y, 0.05h);
            ms_k_h = select(0.0h, 1.0h / e_ss - 1.0h, u.irr_fog.w > 0.5);
        }
        let diff_albedo = albedo * (1.0 - transmission);
        let diff_albedo_h = vec3<f16>(clamp(diff_albedo, vec3<f32>(0.0), vec3<f32>(65504.0)));
        let surf = build_lean_brdf_surface_h(
            n_h, v_h, ndotv_h, diff_albedo_h, f0_h, metallic_h, roughness_h, ms_k_h,
        );

        let env_scale = max(u.env_params.x, 0.0);
        let rim_global = max(u.env_params.y, 0.0);
        let bevel_strength = u.env_params.z;
        let studio_fill = max(u.irr_fog.z, 0.0);

        // The split sum already holds the Fresnel term, and diffuse light gets what it leaves.
        var f_env_h: vec3<f16>;
        var kd_env_h: vec3<f16>;
        if (u.ibl_params.x > 0.0) {
            f_env_h = (f0_h * brdf_xy.x + vec3<f16>(brdf_xy.y)) * (vec3<f16>(1.0h) + f0_h * ms_k_h);
            kd_env_h = max(vec3<f16>(1.0h) - f_env_h, vec3<f16>(0.0h)) * (1.0h - metallic_h);
        } else {
            f_env_h = f_schlick_roughness_h(ndotv_h, f0_h, roughness_h);
            kd_env_h = (vec3<f16>(1.0h) - f_env_h) * (1.0h - metallic_h);
        }
        let kd_env = vec3<f32>(kd_env_h);

        var lo = vec3<f32>(0.0);
        lo = baked_diffuse(
            lightmap_sample, vec3<f32>(kd_env_h * diff_albedo_h) * ao,
            in.world_pos, n, geom_n,
        ) + in.color_metallic.rgb * emissive_sample.rgb * (glow * 1.15);
        let rim_factor = rim_strength * rim_global * studio_fill;
        if (rim_factor > 0.0) {
            lo += grazing_rim_3p5_h(ndotv_h) * rim_factor
                * vec3<f32>(mix(vec3<f16>(0.55h, 0.65h, 0.8h), albedo_h, metallic_h * 0.75h));
        }

        var hemi_extra = vec3<f32>(0.0);
        var primary_key_dir = vec3<f16>(-0.3959h, 0.6862h, 0.6334h);
        var primary_key_tint = vec3<f16>(1.0h);
        var found_dir = false;

"#;

const LEAN_TRANSMISSIVE_MID_F16_WGSL: &str = r#"
        var post_direct = vec3<f32>(0.0);
        if (rim_global > 0.0 && env_scale > 0.0 && studio_fill > 0.0) {
            let fill_dir_h = normalize(vec3<f16>(-primary_key_dir.x * 0.8h, 0.35h, -primary_key_dir.z * 0.9h));
            let fill_ndotl_h = dot(surf.n, fill_dir_h);
            if (fill_ndotl_h > 0.0h) {
                let fill_rad = vec3<f32>(0.72, 0.82, 1.0) * (rim_global * 1.45 * env_scale * studio_fill);
                post_direct += eval_lean_direct_brdf_h(surf, fill_dir_h, fill_ndotl_h, fill_rad);
            }
        }

        let n_env = vec3<f32>(surf.n);
        let v_env = vec3<f32>(surf.v);
        let refl = reflect(-v_env, n_env);
        let ms_comp_h = vec3<f16>(1.0h) + f0_h * ms_k_h;
        var ambient_diff = vec3<f32>(0.0);
        var env_spec = vec3<f32>(0.0);
        let diff_env = vec3<f32>(kd_env_h * diff_albedo_h) * ao;

        if (ibl_intensity > 0.0) {
            let rot_n = rotate_env_y(n_env, u.ibl_params.y, u.ibl_params.z);
            let rot_refl = rotate_env_y(refl, u.ibl_params.y, u.ibl_params.z);
            let irradiance = textureSampleLevel(ibl_irradiance, ibl_sampler, rot_n, 0.0).rgb * ibl_intensity;
            let prefiltered = textureSampleLevel(ibl_prefiltered, ibl_sampler, rot_refl, roughness * 5.0).rgb * ibl_intensity;

            ambient_diff = diff_env * (irradiance + u.ambient.rgb * u.ambient.w + hemi_extra);
            env_spec = prefiltered * vec3<f32>(f_env_h) * ao;
        } else {
            let hemi = mix(vec3<f32>(0.32, 0.30, 0.28), vec3<f32>(0.88, 0.92, 1.0), n_env.y * 0.5 + 0.5);
            ambient_diff = diff_env * (hemi * u.ambient.rgb * u.ambient.w + hemi_extra);
            env_spec = studio_env(refl, vec3<f32>(primary_key_dir), vec3<f32>(primary_key_tint), roughness)
                * vec3<f32>(f_env_h * ms_comp_h) * (env_scale * ao);
        }

        var transmitted = vec3<f32>(0.0);
        if (transmission > 0.001) {
            let eta = 1.0 / ior;
            let raw_refr = refract(-v_env, n_env, eta);
            let refr_dir = select(-v_env, normalize(raw_refr), dot(raw_refr, raw_refr) > 1e-6);
            let exit_pos = in.world_pos + refr_dir * thickness;
            let refr_clip = u.view_proj * vec4<f32>(exit_pos, 1.0);
            let refr_ndc = refr_clip.xy / max(refr_clip.w, 1e-5);
            // Mirrored past the edge of the picture, as in the full shader.
            let past_uv = abs(vec2<f32>(refr_ndc.x * 0.5 + 0.5, 0.5 - refr_ndc.y * 0.5));
            let refracted_uv = clamp(
                vec2<f32>(1.0) - abs(vec2<f32>(1.0) - past_uv),
                vec2<f32>(0.001),
                vec2<f32>(0.999),
            );
            let grab_mip = clamp(roughness, 0.0, 1.0) * u.ibl_params.w;
            let grab_rgb = max(
                textureSampleLevel(transmission_grab, ibl_sampler, refracted_uv, grab_mip).rgb,
                vec3<f32>(0.0),
            );
            transmitted = grab_rgb * albedo * transmission * kd_env;
            if (max(in.sigma_a.x, max(in.sigma_a.y, in.sigma_a.z)) > 0.0) {
                transmitted *= exp(-in.sigma_a * thickness);
            }
//@hook:            if color_hook_data.eye.w != 0.0 {
//@hook:                // The hook has recoloured the scene behind the surface where it stands, so only the
//@hook:                // surface's filter is recoloured; the tail adds it to the surface's own light.
//@hook:                hook_here = _relic_hook_at(in.world_pos);
//@hook:                let through = albedo * transmission * kd_env * exp(-in.sigma_a * thickness);
//@hook:                transmitted = grab_rgb * _relic_hook_filter(through, hook_here);
//@hook:            }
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

/// Builds the complete WGSL module for [`super::MeshShadingProfile::LeanTransmissive`] with
/// optional mixed-precision `enable f16;` BRDF and `subgroupOr` cluster-mask scalarization.
pub(crate) fn build_lean_transmissive_mesh_wgsl_with(
    solid: bool,
    coverage: bool,
    caps: MeshShaderCaps,
) -> String {
    let (cutout, shadow_fade, helpers) = if solid {
        (
            LEAN_TEXTURED_SOLID_ALPHA_WGSL,
            LEAN_SOLID_SHADOW_FADE_WGSL,
            "",
        )
    } else {
        (
            if coverage {
                LEAN_TEXTURED_CUTOUT_COVERAGE_WGSL
            } else {
                LEAN_TEXTURED_CUTOUT_DISCARD_WGSL
            },
            LEAN_DITHER_SHADOW_FADE_WGSL,
            LEAN_CUTOUT_HELPERS_WGSL,
        )
    };
    let raw_vertex = if solid {
        LEAN_TRANSMISSIVE_SOLID_VERTEX_WGSL
    } else {
        LEAN_TRANSMISSIVE_CUTOUT_VERTEX_WGSL
    };
    #[cfg(not(feature = "foliage-wind"))]
    let (header, wind_helpers, vertex) = (LEAN_SCENE_HEADER_WGSL, "", raw_vertex);
    #[cfg(feature = "foliage-wind")]
    let (header, wind_helpers, vertex) = {
        use super::super::wind_wgsl::{WIND_HELPERS_WGSL, WIND_UNIFORM_FIELDS_WGSL};
        (
            LEAN_SCENE_HEADER_WGSL.replace(
                "    shadow_pcss_radii: array<vec4<f32>, 4>,\n};",
                &format!(
                    "    shadow_pcss_radii: array<vec4<f32>, 4>,\n{WIND_UNIFORM_FIELDS_WGSL}}};"
                ),
            ),
            WIND_HELPERS_WGSL,
            raw_vertex
                .replace(
                    "    let world_pos = v.inst_pos_emissive.xyz + quat_rotate(v.inst_rot, scaled);",
                    "    let rw = unpack_rim_wind(v.inst_material.y);\n    let base_world_pos = v.inst_pos_emissive.xyz + quat_rotate(v.inst_rot, scaled);\n    let world_pos = apply_foliage_wind(v.pos, v.uv, base_world_pos, v.inst_pos_emissive.xyz, rw.y);",
                )
                .replace(
                    "    out.mat_params = v.inst_material;",
                    "    out.mat_params = vec4<f32>(v.inst_material.x, rw.x, v.inst_material.z, v.inst_material.w);",
                ),
        )
    };
    let enables = wgsl_enable_directives(caps);
    let cluster_init = light_cluster_uniform_init_wgsl(caps.subgroups);
    let (brdf_core, frag_head, light_body, frag_mid, point_body) = if caps.shader_f16 {
        (
            LEAN_BRDF_CORE_F16_WGSL,
            LEAN_TRANSMISSIVE_HEAD_F16_WGSL,
            LEAN_LIGHT_BODY_F16_WGSL,
            LEAN_TRANSMISSIVE_MID_F16_WGSL,
            MESH_PLAIN_POINT_BODY_F16_WGSL,
        )
    } else {
        (
            LEAN_BRDF_CORE_WGSL,
            LEAN_TRANSMISSIVE_HEAD_F32_WGSL,
            LEAN_LIGHT_BODY_WGSL,
            LEAN_TRANSMISSIVE_MID_F32_WGSL,
            MESH_PLAIN_POINT_BODY_WGSL,
        )
    };
    // The shared tail does not know what this profile sees through the surface. That scene already
    // took the target's highlight roll-off, so it is added to the surface's own light afterwards.
    let mut tail = LEAN_FRAGMENT_TAIL_WGSL.to_owned();
    for own_light in [
        "shaded = lo;",
        "shaded = tonemap_agx(max(exposed, vec3<f32>(0.0)));",
    ] {
        debug_assert!(tail.contains(own_light));
        let with_scene = format!("{} + transmitted;", own_light.trim_end_matches(';'));
        tail = tail.replace(own_light, &with_scene);
    }
    format!(
        "{enables}{header}\n{LEAN_TRANSMISSIVE_GRAB_BINDING_WGSL}\n{LEAN_MATERIAL_GROUP_WGSL}\n{LIGHTMAP_WGSL}\n{wind_helpers}\n{vertex}\n{}\n{LEAN_SHARED_LTC_ENV_WGSL}\n{brdf_core}\n{LEAN_PERTURB_NORMAL_WGSL}\n{SHADOW_SAMPLING_WGSL}\n{SPOT_GOBO_WGSL}\n{LIGHT_CLUSTER_WGSL}\n{}\n{helpers}\n{}{}{frag_mid}{}{tail}",
        crate::post::TONEMAP_AGX_WGSL,
        lit_irradiance_volume_wgsl(),
        frag_head
            .replace("/*MATERIAL_SAMPLES*/", BASE_SAMPLES_WGSL)
            .replace("/*CLUSTER_MASK*/", cluster_init)
            .replace("/*ALBEDO*/", BASE_ALBEDO_WGSL)
            .replace("/*CUTOUT*/", cutout)
            .replace("/*SHADOW_FADE*/", shadow_fade)
            .replace("/*NORMAL*/", BASE_NORMAL_WGSL),
        light_prefix_loop_wgsl_with(light_body, caps.subgroups),
        lean_light_point_tail_loop_wgsl_with(point_body, caps.shader_f16),
    )
}
