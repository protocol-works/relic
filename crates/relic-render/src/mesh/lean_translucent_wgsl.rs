//! Lean thin-surface translucent PBR WGSL shader permutation
//! ([`super::MeshShadingProfile::LeanTranslucent`]) for [`super::super::InstancedMeshPass`].
//!
//! Selected automatically by [`crate::Renderer`] whenever a draw uses thin-surface
//! `translucency` (leaves, paper, cloth) without extended physical lobes (`clearcoat`, `sheen`,
//! refractive `transmission`, custom `ior != 1.5`, `anisotropy`, `iridescence`, `wetness`,
//! `glints`, `shadow_catcher`, or `@group(2)` `surface_detail`). Keeps the `17`-float isotropic
//! `LeanBrdfSurface` instead of promoting foliage to the `34`-float `FullPhysical` uber-shader.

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
use super::brdf::{
    LEAN_BRDF_CORE_F16_WGSL, LEAN_BRDF_CORE_WGSL, LEAN_PERTURB_NORMAL_WGSL,
    LEAN_SHARED_LTC_ENV_WGSL,
};
use super::{
    LEAN_CUTOUT_HELPERS_WGSL, LEAN_DITHER_SHADOW_FADE_WGSL, LEAN_FRAGMENT_TAIL_WGSL,
    LEAN_MATERIAL_GROUP_WGSL, LEAN_SCENE_HEADER_WGSL, LEAN_SOLID_SHADOW_FADE_WGSL,
    LEAN_TEXTURED_CUTOUT_COVERAGE_WGSL, LEAN_TEXTURED_CUTOUT_DISCARD_WGSL,
    LEAN_TEXTURED_SOLID_ALPHA_WGSL,
};

/// `9 × vec4<f32>` (`144` B of `192` B stride) instance attributes read by
/// [`super::MeshShadingProfile::LeanTranslucent`] (`locations 3..=9`, `location 12`
/// `volume_iridescence`, and `location 14` `lightmap_transform`).
pub(crate) const LEAN_TRANSLUCENT_INSTANCE_ATTRS: [wgpu::VertexAttribute; 9] = [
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
        offset: std::mem::offset_of!(InstanceData, volume_iridescence) as u64,
        shader_location: 12,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x4,
        offset: std::mem::offset_of!(InstanceData, lightmap_transform) as u64,
        shader_location: 14,
    },
];

const LEAN_TRANSLUCENT_VERTEX_WGSL: &str = r#"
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
    @location(7) @interpolate(flat) transl_rgb: vec3<f32>,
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
    out.packed_cutoff = v.inst_shadow_flags.z;
    out.transl_rgb = select(
        vec3<f32>(0.0),
        clamp(v.inst_volume_iridescence.xyz, vec3<f32>(0.0), vec3<f32>(1.0)),
        v.inst_shadow_flags.w < 0.0,
    );
    out.lightmap_uv = lightmap_atlas_uv(v.lightmap_uv, v.inst_lightmap);
    return out;
}
"#;

const LEAN_TRANSLUCENT_HELPERS_WGSL: &str = r#"
fn lit_side_normal(geom_n: vec3<f32>, l: vec3<f32>) -> vec3<f32> {
    if (dot(geom_n, l) < 0.0) {
        return -geom_n;
    }
    return geom_n;
}

fn translucent_lobe(ndotl: f32) -> f32 {
    let wrap = 0.25;
    return clamp((wrap - ndotl) / ((1.0 + wrap) * (1.0 + wrap)), 0.0, 1.0);
}

fn translucent_ambient(n: vec3<f32>, world_pos: vec3<f32>, hemi_back: vec3<f32>) -> vec3<f32> {
    let back = -n;
    let ibl_intensity = u.ibl_params.x;
    var light = hemi_back + irradiance_volume_light(world_pos, back);
    if (ibl_intensity > 0.0) {
        let rot = rotate_env_y(back, u.ibl_params.y, u.ibl_params.z);
        light += textureSampleLevel(ibl_irradiance, ibl_sampler, rot, 0.0).rgb * ibl_intensity
            + u.ambient.rgb * u.ambient.w;
    } else {
        let hemi = mix(vec3<f32>(0.32, 0.30, 0.28), vec3<f32>(0.88, 0.92, 1.0), back.y * 0.5 + 0.5);
        light += hemi * u.ambient.rgb * u.ambient.w;
    }
    return light;
}
"#;

const LEAN_TRANSLUCENT_HEAD_F32_WGSL: &str = r#"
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
        let base_raw_roughness = clamp(in.mat_params.x * roughness_sample.g, 0.04, 1.0);
        let rim_strength = max(in.mat_params.y, 0.0);
        let normal_scale = in.mat_params.w;
        let receive_shadow = (shadow_mode >= 0.5) && (u.counts.y > 0.0);
        let ao_intensity = clamp(in.emissive_fog_shadow_ao.w, 0.0, 1.0);
        let ao = clamp(mix(1.0, ao_sample.r, ao_intensity), 0.0, 1.0);

        let face_sign = select(-1.0, 1.0, front_facing);
        let geom_n = unit_world_n * face_sign;
/*NORMAL*/
        let n = mapped_n;
        let roughness = specular_aa_roughness(base_raw_roughness, dn1, dn2);

        let v = normalize(u.camera_pos.xyz - in.world_pos);
        let ndotv = max(dot(n, v), 1e-4);
        let f0 = mix(vec3<f32>(DIELEC_F0_1_5), albedo, metallic);

        let transl_rgb = in.transl_rgb;
        let transl_amount = max(transl_rgb.x, max(transl_rgb.y, transl_rgb.z));
        let transl_diff = albedo * transl_rgb * ((1.0 - metallic) * (1.0 / PI));

        let ibl_intensity = u.ibl_params.x;
        var brdf_xy = vec2<f32>(1.0, 0.0);
        var ms_k = 0.0;
        if ((ibl_intensity > 0.0) || (u.irr_fog.w > 0.5)) {
            brdf_xy = sample_brdf_lut(vec2<f32>(ndotv, roughness)).xy;
            let e_ss = max(brdf_xy.x + brdf_xy.y, 0.05);
            ms_k = select(0.0, 1.0 / e_ss - 1.0, u.irr_fog.w > 0.5);
        }
        var surf = build_lean_brdf_surface(n, v, ndotv, albedo, f0, metallic, roughness, ms_k);
        surf.albedo_diff = surf.albedo_diff * (1.0 - transl_amount);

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
            lightmap_sample, kd_env * (1.0 - transl_amount) * albedo * ao,
            in.world_pos, n, geom_n,
        ) + in.color_metallic.rgb * emissive_sample.rgb * (glow * 1.15);
        let rim_factor = rim_strength * rim_global * studio_fill;
        if (rim_factor > 0.0) {
            lo += pow(1.0 - ndotv, 3.5) * rim_factor
                * mix(vec3<f32>(0.55, 0.65, 0.8), albedo, metallic * 0.75) * ao;
        }

        var hemi_extra = vec3<f32>(0.0);
        var hemi_back = vec3<f32>(0.0);
        var primary_key_dir = vec3<f32>(-0.3958974, 0.6862222, 0.6334359);
        var primary_key_tint = vec3<f32>(1.0);
        var found_dir = false;
"#;

const LEAN_TRANSLUCENT_HEAD_F16_WGSL: &str = r#"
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
        let base_raw_roughness = clamp(in.mat_params.x * roughness_sample.g, 0.045, 1.0);
        let rim_strength = max(in.mat_params.y, 0.0);
        let normal_scale = in.mat_params.w;
        let receive_shadow = (shadow_mode >= 0.5) && (u.counts.y > 0.0);
        let ao_intensity = clamp(in.emissive_fog_shadow_ao.w, 0.0, 1.0);
        let ao = clamp(mix(1.0, ao_sample.r, ao_intensity), 0.0, 1.0);

        let face_sign = select(-1.0, 1.0, front_facing);
        let geom_n = unit_world_n * face_sign;
/*NORMAL*/
        let n = mapped_n;
        let roughness = specular_aa_roughness_f16_safe(base_raw_roughness, dn1, dn2);

        let v = normalize(u.camera_pos.xyz - in.world_pos);
        let ndotv = max(dot(n, v), 1e-4);
        let metallic_h = f16(metallic);
        let roughness_h = f16(max(roughness, 0.045));
        let ndotv_h = f16(ndotv);
        let albedo_h = vec3<f16>(clamp(albedo, vec3<f32>(0.0), vec3<f32>(65504.0)));
        let f0_h = mix(vec3<f16>(f16(DIELEC_F0_1_5)), albedo_h, metallic_h);

        let transl_rgb = in.transl_rgb;
        let transl_amount = max(transl_rgb.x, max(transl_rgb.y, transl_rgb.z));
        let transl_diff = albedo * transl_rgb * ((1.0 - metallic) * (1.0 / PI));

        let ibl_intensity = u.ibl_params.x;
        var brdf_xy = vec2<f16>(1.0h, 0.0h);
        var ms_k_h = 0.0h;
        if ((ibl_intensity > 0.0) || (u.irr_fog.w > 0.5)) {
            brdf_xy = vec2<f16>(sample_brdf_lut(vec2<f32>(ndotv, roughness)).xy);
            let e_ss_h = max(brdf_xy.x + brdf_xy.y, 0.05h);
            ms_k_h = select(0.0h, 1.0h / e_ss_h - 1.0h, u.irr_fog.w > 0.5);
        }
        var surf = build_lean_brdf_surface_h(
            vec3<f16>(n), vec3<f16>(v), ndotv_h, albedo_h, f0_h, metallic_h, roughness_h, ms_k_h,
        );
        surf.albedo_diff = surf.albedo_diff * f16(1.0 - transl_amount);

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
            lightmap_sample, kd_env * (1.0 - transl_amount) * albedo * ao,
            in.world_pos, n, geom_n,
        ) + in.color_metallic.rgb * emissive_sample.rgb * (glow * 1.15);
        let rim_factor = rim_strength * rim_global * studio_fill;
        if (rim_factor > 0.0) {
            lo += pow(1.0 - f32(ndotv_h), 3.5) * rim_factor
                * mix(vec3<f32>(0.55, 0.65, 0.8), albedo, metallic * 0.75) * ao;
        }

        var hemi_extra = vec3<f32>(0.0);
        var hemi_back = vec3<f32>(0.0);
        var primary_key_dir = vec3<f16>(-0.3959h, 0.6862h, 0.6334h);
        var primary_key_tint = vec3<f16>(1.0h);
        var found_dir = false;
"#;

const LEAN_TRANSLUCENT_LIGHT_BODY_F32_WGSL: &str = r#"            let light = u.lights[i];
            let pos_kind = light.pos_kind;
            let kind = pos_kind.w;

            if (kind < 0.5) {
                let dir_range = light.dir_range;
                let color_int = light.color_intensity;
                let l_color = color_int.rgb;
                let l_intensity = color_int.w;
                let l = normalize(dir_range.xyz);
                if (!found_dir) {
                    primary_key_dir = l;
                    primary_key_tint = l_color;
                    found_dir = true;
                }
                if (l_intensity <= 0.0) {
                    continue;
                }
                let ndotl = dot(n, l);
                let spot_shadow = light.spot_shadow;
                var shadow = 1.0;
                if (receive_shadow && (spot_shadow.z >= -0.25)) {
                    let base_slot = u32(spot_shadow.z + 0.5);
                    let cascades = clamp(u32(spot_shadow.x + 0.5), 1u, 4u);
                    let s_n = lit_side_normal(geom_n, l);
                    if (cascades > 1u) {
                        shadow = sample_csm_shadow_pcf(
                            base_slot, cascades, in.world_pos, s_n, l, spot_shadow.w, in.clip_pos.xy,
                        );
                    } else {
                        shadow = sample_shadow_pcf(
                            base_slot, in.world_pos, s_n, l, spot_shadow.w, in.clip_pos.xy,
                        );
                    }
                    if (shadow <= 0.0) {
                        continue;
                    }
                }
                let rad = vec3<f32>(1.0, 0.97, 0.92) * l_color * (l_intensity * 2.35 * shadow);
                if (ndotl > 0.0) {
                    lo += eval_lean_direct_brdf(surf, l, ndotl, rad);
                }
                lo += transl_diff * rad * translucent_lobe(ndotl);
            } else if (kind < 1.5) {
                let to_light = pos_kind.xyz - in.world_pos;
                let range = light.dir_range.w;
                let dist2 = dot(to_light, to_light);
                if ((range > 0.0) && (dist2 >= range * range)) {
                    continue;
                }
                let color_int = light.color_intensity;
                let l_intensity = color_int.w;
                if (l_intensity <= 0.0) {
                    continue;
                }
                let atten = distance_attenuation_sq(dist2, range);
                if (atten <= 0.0) {
                    continue;
                }
                let l = to_light * inverseSqrt(max(dist2, 1e-8));
                let ndotl = dot(n, l);
                let spot_shadow = light.spot_shadow;
                var shadow = 1.0;
                if (receive_shadow && (spot_shadow.z >= -0.25)) {
                    shadow = sample_point_shadow_pcf(
                        u32(spot_shadow.z + 0.5), pos_kind.xyz, in.world_pos,
                        lit_side_normal(geom_n, l), l, spot_shadow.w, in.clip_pos.xy,
                    );
                    if (shadow <= 0.0) {
                        continue;
                    }
                }
                let rad = color_int.rgb * (l_intensity * 2.35 * atten * shadow);
                if (ndotl > 0.0) {
                    lo += eval_lean_direct_brdf(surf, l, ndotl, rad);
                }
                lo += transl_diff * rad * translucent_lobe(ndotl);
            } else if (kind < 2.5) {
                let to_light = pos_kind.xyz - in.world_pos;
                let dir_range = light.dir_range;
                let range = dir_range.w;
                let dist2 = dot(to_light, to_light);
                if ((range > 0.0) && (dist2 >= range * range)) {
                    continue;
                }
                let spot_shadow = light.spot_shadow;
                let l = to_light * inverseSqrt(max(dist2, 1e-8));
                let cos_outer = spot_shadow.y;
                let cos_theta = dot(l, normalize(dir_range.xyz));
                if (cos_theta <= cos_outer) {
                    continue;
                }
                let color_int = light.color_intensity;
                let l_intensity = color_int.w;
                if (l_intensity <= 0.0) {
                    continue;
                }
                let atten = distance_attenuation_sq(dist2, range);
                let cos_inner = spot_shadow.x;
                let cone = smoothstep(cos_outer, max(cos_inner, cos_outer + 1e-4), cos_theta);
                if (atten * cone <= 0.0) {
                    continue;
                }
                var shadow = 1.0;
                if (receive_shadow && (spot_shadow.z >= -0.25)) {
                    shadow = sample_shadow_pcf(
                        u32(spot_shadow.z + 0.5), in.world_pos, lit_side_normal(geom_n, l),
                        l, spot_shadow.w, in.clip_pos.xy,
                    );
                    if (shadow <= 0.0) {
                        continue;
                    }
                }
                var gobo_tint = vec3<f32>(1.0);
                let gobo_slot = get_light_gobo_slot(i);
                if (gobo_slot >= 0) {
                    gobo_tint = sample_spot_gobo(u32(gobo_slot), in.world_pos, dp1, dp2);
                    if (max(gobo_tint.x, max(gobo_tint.y, gobo_tint.z)) <= 0.0) {
                        continue;
                    }
                }
                let ndotl = dot(n, l);
                let rad = color_int.rgb * (l_intensity * 2.35 * atten * cone * shadow) * gobo_tint;
                if (ndotl > 0.0) {
                    lo += eval_lean_direct_brdf(surf, l, ndotl, rad);
                }
                lo += transl_diff * rad * translucent_lobe(ndotl);
            } else if (kind < 3.5) {
                let color_int = light.color_intensity;
                if (color_int.w > 0.0) {
                    let up = normalize(light.dir_range.xyz);
                    let hemi_t = dot(n, up) * 0.5 + 0.5;
                    hemi_extra += mix(light.spot_shadow.rgb, color_int.rgb, hemi_t) * color_int.w;
                    hemi_back += mix(light.spot_shadow.rgb, color_int.rgb, 1.0 - hemi_t) * color_int.w;
                }
            } else if (has_area_lights) {
                if (kind < 4.5) {
                    let color_int = light.color_intensity;
                    if (color_int.w > 0.0) {
                        lo += eval_lean_rect_area_light(
                            surf, roughness,
                            pos_kind.xyz - in.world_pos, light.dir_range.xyz, light.spot_shadow.xyz,
                            color_int.rgb * color_int.w,
                        );
                    }
                } else if (kind < 5.5) {
                    let color_int = light.color_intensity;
                    if (color_int.w > 0.0) {
                        lo += eval_lean_disc_area_light(
                            surf, roughness,
                            pos_kind.xyz - in.world_pos, light.dir_range.xyz, light.spot_shadow.xyz,
                            light.dir_range.w, color_int.rgb * color_int.w,
                        );
                    }
                } else {
                    let color_int = light.color_intensity;
                    if (color_int.w > 0.0) {
                        lo += eval_lean_tube_area_light(
                            surf, roughness,
                            pos_kind.xyz - in.world_pos, light.dir_range.xyz, light.dir_range.w,
                            light.spot_shadow.xyz, light.spot_shadow.w, color_int.rgb * color_int.w,
                        );
                    }
                }
            }
"#;

const LEAN_TRANSLUCENT_LIGHT_BODY_F16_WGSL: &str = r#"            let light = u.lights[i];
            let pos_kind = light.pos_kind;
            let kind = pos_kind.w;

            if (kind < 0.5) {
                let color_int = light.color_intensity;
                let l_color = color_int.rgb;
                let l_intensity = color_int.w;
                let l = light.dir_range.xyz;
                if (!found_dir) {
                    primary_key_dir = vec3<f16>(l);
                    primary_key_tint = vec3<f16>(min(l_color, vec3<f32>(65504.0)));
                    found_dir = true;
                }
                if (l_intensity <= 0.0) {
                    continue;
                }
                let ndotl = dot(n, l);
                let spot_shadow = light.spot_shadow;
                var shadow = 1.0;
                if (receive_shadow && (spot_shadow.z >= -0.25)) {
                    let base_slot = u32(spot_shadow.z + 0.5);
                    let cascades = clamp(u32(spot_shadow.x + 0.5), 1u, 4u);
                    let s_n = lit_side_normal(geom_n, l);
                    if (cascades > 1u) {
                        shadow = sample_csm_shadow_pcf(
                            base_slot, cascades, in.world_pos, s_n, l, spot_shadow.w, in.clip_pos.xy,
                        );
                    } else {
                        shadow = sample_shadow_pcf(
                            base_slot, in.world_pos, s_n, l, spot_shadow.w, in.clip_pos.xy,
                        );
                    }
                    if (shadow <= 0.0) {
                        continue;
                    }
                }
                let rad = vec3<f32>(1.0, 0.97, 0.92) * l_color * (l_intensity * 2.35 * shadow);
                if (ndotl > 0.0) {
                    lo += eval_lean_direct_brdf_h(surf, vec3<f16>(l), f16(ndotl), rad);
                }
                lo += transl_diff * rad * translucent_lobe(ndotl);
            } else if (kind < 1.5) {
                let to_light = pos_kind.xyz - in.world_pos;
                let dr = light.dir_range;
                let dist2 = dot(to_light, to_light);
                if (dist2 >= dr.x) {
                    continue;
                }
                let r2 = dist2 * dr.y;
                let win = 1.0 - r2 * r2;
                let atten = (win * win) / max(dist2, 0.04);
                let l = to_light * inverseSqrt(max(dist2, 1e-8));
                let ndotl = dot(n, l);
                let spot_shadow = light.spot_shadow;
                var shadow = 1.0;
                if (receive_shadow && (spot_shadow.z >= -0.25)) {
                    shadow = sample_point_shadow_pcf(
                        u32(spot_shadow.z + 0.5), pos_kind.xyz, in.world_pos,
                        lit_side_normal(geom_n, l), l, spot_shadow.w, in.clip_pos.xy,
                    );
                    if (shadow <= 0.0) {
                        continue;
                    }
                }
                let rad = light.color_intensity.rgb * (dr.z * atten * shadow);
                if (ndotl > 0.0) {
                    lo += eval_lean_direct_brdf_h(surf, vec3<f16>(l), f16(ndotl), rad);
                }
                lo += transl_diff * rad * translucent_lobe(ndotl);
            } else if (kind < 2.5) {
                let to_light = pos_kind.xyz - in.world_pos;
                let dir_range = light.dir_range;
                let range = dir_range.w;
                let dist2 = dot(to_light, to_light);
                if ((range > 0.0) && (dist2 >= range * range)) {
                    continue;
                }
                let spot_shadow = light.spot_shadow;
                let l = to_light * inverseSqrt(max(dist2, 1e-8));
                let cos_outer = spot_shadow.y;
                let cos_theta = dot(l, dir_range.xyz);
                if (cos_theta <= cos_outer) {
                    continue;
                }
                let color_int = light.color_intensity;
                let l_intensity = color_int.w;
                if (l_intensity <= 0.0) {
                    continue;
                }
                let atten = distance_attenuation_sq(dist2, range);
                let cos_inner = spot_shadow.x;
                let cone = smoothstep(cos_outer, max(cos_inner, cos_outer + 1e-4), cos_theta);
                if (atten * cone <= 0.0) {
                    continue;
                }
                var shadow = 1.0;
                if (receive_shadow && (spot_shadow.z >= -0.25)) {
                    shadow = sample_shadow_pcf(
                        u32(spot_shadow.z + 0.5), in.world_pos, lit_side_normal(geom_n, l),
                        l, spot_shadow.w, in.clip_pos.xy,
                    );
                    if (shadow <= 0.0) {
                        continue;
                    }
                }
                var gobo_tint = vec3<f32>(1.0);
                let gobo_slot = get_light_gobo_slot(i);
                if (gobo_slot >= 0) {
                    gobo_tint = sample_spot_gobo(u32(gobo_slot), in.world_pos, dp1, dp2);
                    if (max(gobo_tint.x, max(gobo_tint.y, gobo_tint.z)) <= 0.0) {
                        continue;
                    }
                }
                let ndotl = dot(n, l);
                let rad = color_int.rgb * (l_intensity * 2.35 * atten * cone * shadow) * gobo_tint;
                if (ndotl > 0.0) {
                    lo += eval_lean_direct_brdf_h(surf, vec3<f16>(l), f16(ndotl), rad);
                }
                lo += transl_diff * rad * translucent_lobe(ndotl);
            } else if (kind < 3.5) {
                let color_int = light.color_intensity;
                if (color_int.w > 0.0) {
                    let hemi_t = dot(n, light.dir_range.xyz) * 0.5 + 0.5;
                    hemi_extra += mix(light.spot_shadow.rgb, color_int.rgb, hemi_t) * color_int.w;
                    hemi_back += mix(light.spot_shadow.rgb, color_int.rgb, 1.0 - hemi_t) * color_int.w;
                }
            } else if (has_area_lights) {
                if (kind < 4.5) {
                    let color_int = light.color_intensity;
                    if (color_int.w > 0.0) {
                        lo += eval_lean_rect_area_light_h(
                            surf, roughness,
                            pos_kind.xyz - in.world_pos, light.dir_range.xyz, light.spot_shadow.xyz,
                            color_int.rgb * color_int.w,
                        );
                    }
                } else if (kind < 5.5) {
                    let color_int = light.color_intensity;
                    if (color_int.w > 0.0) {
                        lo += eval_lean_disc_area_light_h(
                            surf, roughness,
                            pos_kind.xyz - in.world_pos, light.dir_range.xyz, light.spot_shadow.xyz,
                            light.dir_range.w, color_int.rgb * color_int.w,
                        );
                    }
                } else {
                    let color_int = light.color_intensity;
                    if (color_int.w > 0.0) {
                        lo += eval_lean_tube_area_light_h(
                            surf, roughness,
                            pos_kind.xyz - in.world_pos, light.dir_range.xyz, light.dir_range.w,
                            light.spot_shadow.xyz, light.spot_shadow.w, color_int.rgb * color_int.w,
                        );
                    }
                }
            }
"#;

const LEAN_TRANSLUCENT_POINT_F32_WGSL: &str = r#"                            let to_light = u.lights[i].pos_kind.xyz - in.world_pos;
                            let dr = u.lights[i].dir_range;
                            let dist2 = dot(to_light, to_light);
                            if (dist2 >= dr.x) {
                                continue;
                            }
                            let inv_dist = inverseSqrt(max(dist2, 1e-8));
                            let r2 = dist2 * dr.y;
                            let win = 1.0 - r2 * r2;
                            let atten = min(inv_dist * inv_dist, 25.0) * (win * win);
                            let l = to_light * inv_dist;
                            let ndotl = dot(p_n, l);
                            let rad = u.lights[i].color_intensity.rgb * (dr.z * atten);
                            if (ndotl > 0.0) {
                                let vdotl = dot(p_v, l);
                                let inv_s = inverseSqrt(max(2.0 + 2.0 * vdotl, 1e-8));
                                let ndoth = min((p_ndotv + ndotl) * inv_s, 1.0);
                                let vdoth = clamp((1.0 + vdotl) * inv_s, 0.0, 1.0);
                                let denom = ndoth * ndoth * p_a2_m1 + 1.0;
                                let spec_scalar = p_vis_v / max((denom * denom) * (ndotl * p_omk + p_k), 1e-12);
                                let x5 = pow5(1.0 - vdoth);
                                let spec_f = p_spec0 + p_spec_d * x5;
                                lo += (p_diff_k * (1.0 - x5) + spec_scalar * spec_f) * (rad * ndotl);
                            }
                            lo += transl_diff * rad * translucent_lobe(ndotl);
"#;

const LEAN_TRANSLUCENT_POINT_F16_WGSL: &str = r#"                            let to_light = u.lights[i].pos_kind.xyz - in.world_pos;
                            let dr = u.lights[i].dir_range;
                            let dist2 = dot(to_light, to_light);
                            if (dist2 >= dr.x) {
                                continue;
                            }
                            let inv_dist = inverseSqrt(max(dist2, 1e-8));
                            let r2 = dist2 * dr.y;
                            let win = 1.0 - r2 * r2;
                            let atten = min(inv_dist * inv_dist, 25.0) * (win * win);
                            let l = to_light * inv_dist;
                            let l_h = vec3<f16>(l);
                            let ndotl = dot(n, l);
                            let rad = u.lights[i].color_intensity.rgb * (dr.z * atten);
                            if (ndotl > 0.0) {
                                let ndotl_h = f16(ndotl);
                                let s_h = p_v + l_h;
                                let s2_h = max(dot(s_h, s_h), 1e-6h);
                                let inv_s_h = inverseSqrt(s2_h);
                                let h_h = s_h * inv_s_h;
                                let ndoth_h = max(dot(p_n, h_h), 0.0h);
                                let vdoth_h = clamp(0.5h * s2_h * inv_s_h, 0.0h, 1.0h);
                                let nxh_h = cross(p_n, h_h);
                                let d_root = dot(nxh_h, nxh_h) * p_inv_alpha + (ndoth_h * ndoth_h) * p_alpha;
                                let g_l = ndotl_h * p_omk + p_k;
                                let kl_raw = 0.2820948h / (d_root * g_l);
                                let kv_h = min(kl_raw * (g_l * p_vis_v), 180.0h);
                                let kl_h = min(kl_raw, 180.0h);
                                let x5 = pow5_h(1.0h - vdoth_h);
                                let spec_f = p_spec0 + p_spec_d * x5;
                                lo += vec3<f32>(p_diff_k * (1.0h - x5) + spec_f * (kv_h * kl_h)) * (rad * ndotl);
                            }
                            lo += transl_diff * rad * translucent_lobe(ndotl);
"#;

const LEAN_TRANSLUCENT_MID_F32_WGSL: &str = r#"
        var post_direct = vec3<f32>(0.0);
        let ms_comp = vec3<f32>(1.0) + f0 * ms_k;
        if ((rim_global > 0.0) && (env_scale > 0.0) && (studio_fill > 0.0)) {
            let fill_dir = normalize(vec3<f32>(-primary_key_dir.x * 0.8, 0.35, -primary_key_dir.z * 0.9));
            let fill_ndotl = dot(n, fill_dir);
            if (fill_ndotl > 0.0) {
                let fill_rad = vec3<f32>(0.72, 0.82, 1.0) * (rim_global * 1.45 * env_scale * studio_fill);
                post_direct += eval_lean_direct_brdf(surf, fill_dir, fill_ndotl, fill_rad);
            }
        }

        let refl = reflect(-v, n);
        var ambient_diff = vec3<f32>(0.0);
        var env_spec = vec3<f32>(0.0);

        if (ibl_intensity > 0.0) {
            let rot_n = rotate_env_y(n, u.ibl_params.y, u.ibl_params.z);
            let rot_refl = rotate_env_y(refl, u.ibl_params.y, u.ibl_params.z);
            let irradiance = textureSampleLevel(ibl_irradiance, ibl_sampler, rot_n, 0.0).rgb * ibl_intensity;
            let prefiltered = textureSampleLevel(ibl_prefiltered, ibl_sampler, rot_refl, roughness * 5.0).rgb * ibl_intensity;

            ambient_diff = kd_env * (1.0 - transl_amount) * albedo
                * (irradiance + u.ambient.rgb * u.ambient.w + hemi_extra) * ao;
            env_spec = prefiltered * f_env * ao;
        } else {
            let hemi = mix(vec3<f32>(0.32, 0.30, 0.28), vec3<f32>(0.88, 0.92, 1.0), n.y * 0.5 + 0.5);
            ambient_diff = kd_env * (1.0 - transl_amount) * albedo
                * (hemi * u.ambient.rgb * u.ambient.w + hemi_extra) * ao;
            env_spec = studio_env(refl, primary_key_dir, primary_key_tint, roughness)
                * f_env * ms_comp * env_scale * ao;
        }

        ambient_diff += kd_env * albedo * transl_rgb * ao * translucent_ambient(n, in.world_pos, hemi_back);

        var bevel = vec3<f32>(0.0);
        if (bevel_strength > 0.0001) {
            let edge = min(min(in.uv.x, 1.0 - in.uv.x), min(in.uv.y, 1.0 - in.uv.y));
            let ndl = max(dot(n, primary_key_dir), 0.0);
            let b = (1.0 - smoothstep(0.0, 0.07, edge)) * bevel_strength * (0.35 + 0.65 * ndl);
            bevel = mix(albedo, vec3<f32>(1.0, 0.97, 0.9), 0.45) * b;
        }
        lo += ambient_diff + env_spec + bevel + post_direct;
"#;

const LEAN_TRANSLUCENT_MID_F16_WGSL: &str = r#"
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

            ambient_diff = kd_env * (1.0 - transl_amount) * albedo
                * (irradiance + u.ambient.rgb * u.ambient.w + hemi_extra) * ao;
            env_spec = prefiltered * f_env * ao;
        } else {
            let hemi = mix(vec3<f32>(0.32, 0.30, 0.28), vec3<f32>(0.88, 0.92, 1.0), n.y * 0.5 + 0.5);
            ambient_diff = kd_env * (1.0 - transl_amount) * albedo
                * (hemi * u.ambient.rgb * u.ambient.w + hemi_extra) * ao;
            env_spec = studio_env(refl, vec3<f32>(primary_key_dir), vec3<f32>(primary_key_tint), roughness)
                * f_env * ms_comp * env_scale * ao;
        }

        ambient_diff += kd_env * albedo * transl_rgb * ao * translucent_ambient(n, in.world_pos, hemi_back);

        var bevel = vec3<f32>(0.0);
        if (bevel_strength > 0.0001) {
            let edge = min(min(in.uv.x, 1.0 - in.uv.x), min(in.uv.y, 1.0 - in.uv.y));
            let ndl = max(f32(dot(surf.n, primary_key_dir)), 0.0);
            let b = (1.0 - smoothstep(0.0, 0.07, edge)) * bevel_strength * (0.35 + 0.65 * ndl);
            bevel = mix(albedo, vec3<f32>(1.0, 0.97, 0.9), 0.45) * b;
        }
        lo += ambient_diff + env_spec + bevel + post_direct;
"#;

/// Builds the complete WGSL module for [`super::MeshShadingProfile::LeanTranslucent`] with optional
/// mixed-precision `enable f16;` BRDF and `subgroupOr` cluster-mask scalarization.
pub(crate) fn build_lean_translucent_mesh_wgsl_with(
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
    #[cfg(not(feature = "foliage-wind"))]
    let (header, wind_helpers, vertex) = (LEAN_SCENE_HEADER_WGSL, "", LEAN_TRANSLUCENT_VERTEX_WGSL);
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
            LEAN_TRANSLUCENT_VERTEX_WGSL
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
            LEAN_TRANSLUCENT_HEAD_F16_WGSL,
            LEAN_TRANSLUCENT_LIGHT_BODY_F16_WGSL,
            LEAN_TRANSLUCENT_MID_F16_WGSL,
            LEAN_TRANSLUCENT_POINT_F16_WGSL,
        )
    } else {
        (
            LEAN_BRDF_CORE_WGSL,
            LEAN_TRANSLUCENT_HEAD_F32_WGSL,
            LEAN_TRANSLUCENT_LIGHT_BODY_F32_WGSL,
            LEAN_TRANSLUCENT_MID_F32_WGSL,
            LEAN_TRANSLUCENT_POINT_F32_WGSL,
        )
    };
    format!(
        "{enables}{header}\n{LEAN_MATERIAL_GROUP_WGSL}\n{LIGHTMAP_WGSL}\n{wind_helpers}\n{vertex}\n{}\n{LEAN_SHARED_LTC_ENV_WGSL}\n{brdf_core}\n{LEAN_PERTURB_NORMAL_WGSL}\n{SHADOW_SAMPLING_WGSL}\n{SPOT_GOBO_WGSL}\n{LIGHT_CLUSTER_WGSL}\n{}\n{LEAN_TRANSLUCENT_HELPERS_WGSL}\n{helpers}\n{}{}{frag_mid}{}{LEAN_FRAGMENT_TAIL_WGSL}",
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
