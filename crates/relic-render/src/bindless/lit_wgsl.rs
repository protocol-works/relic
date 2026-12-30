//! PBR-lit and camera depth pre-pass WGSL shader builders for [`super::BindlessMeshPass`].
//!
//! Pairs [`crate::mesh::SharedMeshResources::scene_bgl`] (`@group(0)` multi-light Cook-Torrance
//! GGX PBR, CSM/omnidirectional PCF/PCSS shadows, spotlight gobos, clustered forward lights,
//! split-sum IBL, irradiance volumes, AgX tone mapping / HDR output, and `ColorHook` weaving) with
//! a fixed-size [`super::BindlessTextureTable`] (`@group(1)`:
//! `binding_array<texture_2d<f32>, N>` + filtering `sampler`) so arbitrarily many
//! differently-textured opaque `StandardMaterial` meshes shade with full PBR parity in a single
//! `RenderPass::multi_draw_indexed_indirect(_count)` call.

use std::num::NonZeroU32;

use crate::irradiance_volume::lit_irradiance_volume_wgsl;
use crate::light_clusters::{
    LIGHT_CLUSTER_WGSL, MeshShaderCaps, lean_light_point_tail_loop_wgsl_with,
    light_cluster_uniform_init_wgsl, light_prefix_loop_wgsl_with, wgsl_enable_directives,
};
use crate::mesh::lean_wgsl::brdf::{
    LEAN_BRDF_CORE_F16_WGSL, LEAN_BRDF_CORE_WGSL, LEAN_LIGHT_BODY_F16_WGSL, LEAN_LIGHT_BODY_WGSL,
    LEAN_SHARED_LTC_ENV_WGSL, MESH_PLAIN_POINT_BODY_F16_WGSL,
};
use crate::mesh::lean_wgsl::{
    LEAN_FRAGMENT_MID_F16_WGSL, LEAN_FRAGMENT_MID_WGSL, LEAN_SCENE_HEADER_WGSL,
};
use crate::mesh::lighting_ext_wgsl::SPOT_GOBO_WGSL;
use crate::mesh::shadow_wgsl::SHADOW_SAMPLING_WGSL;
use crate::mesh::wgsl::MESH_PLAIN_POINT_BODY_WGSL;

/// Vertex-only camera depth pre-pass WGSL for [`super::BindlessMeshPass`].
///
/// Shares the exact `u.view_proj * (model * vec4<f32>(pos, 1.0))` expression and
/// `@invariant @builtin(position)` contract with [`build_bindless_lit_mesh_wgsl`] so rasterized
/// clip-space depth matches bit-for-bit under `CompareFunction::Equal`.
pub(crate) const BINDLESS_DEPTH_PREPASS_WGSL: &str = r#"
struct DepthCamera {
    view_proj: mat4x4<f32>,
};

@group(0) @binding(0) var<uniform> u: DepthCamera;

struct DepthVertIn {
    @location(0) pos: vec3<f32>,
    @location(3) model_col0: vec4<f32>,
    @location(4) model_col1: vec4<f32>,
    @location(5) model_col2: vec4<f32>,
    @location(6) model_col3: vec4<f32>,
};

struct DepthVertOut {
    @invariant @builtin(position) clip_pos: vec4<f32>,
};

@vertex
fn vs_depth(v: DepthVertIn) -> DepthVertOut {
    let model = mat4x4<f32>(v.model_col0, v.model_col1, v.model_col2, v.model_col3);
    let world_pos = model * vec4<f32>(v.pos, 1.0);
    var out: DepthVertOut;
    out.clip_pos = u.view_proj * world_pos;
    return out;
}
"#;

fn bindless_vertex_wgsl(max_slot: u32) -> String {
    format!(
        r#"
struct VertIn {{
    @location(0) pos: vec3<f32>,
    @location(1) normal_oct: vec2<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) model_col0: vec4<f32>,
    @location(4) model_col1: vec4<f32>,
    @location(5) model_col2: vec4<f32>,
    @location(6) model_col3: vec4<f32>,
    @location(7) color: vec4<f32>,
    @location(8) uv_scale_offset: vec4<f32>,
    @location(9) slot_meta: vec4<u32>,
}};

struct VertOut {{
    @invariant @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) @interpolate(flat) color_metallic: vec4<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) @interpolate(flat) emissive_fog_shadow_ao: vec4<f32>,
    @location(5) @interpolate(flat) mat_params: vec4<f32>,
    @location(6) @interpolate(flat) texture_slot: u32,
}};

@vertex
fn vs_main(v: VertIn) -> VertOut {{
    let model = mat4x4<f32>(v.model_col0, v.model_col1, v.model_col2, v.model_col3);
    let world_pos4 = model * vec4<f32>(v.pos, 1.0);
    let local_n = decode_oct_normal(v.normal_oct);
    let adj0 = cross(v.model_col1.xyz, v.model_col2.xyz);
    let adj1 = cross(v.model_col2.xyz, v.model_col0.xyz);
    let adj2 = cross(v.model_col0.xyz, v.model_col1.xyz);
    let det_sign = select(1.0, -1.0, dot(v.model_col0.xyz, adj0) < 0.0);
    let world_n_raw = (adj0 * local_n.x + adj1 * local_n.y + adj2 * local_n.z) * det_sign;
    let len_sq = dot(world_n_raw, world_n_raw);
    let world_normal = select(
        vec3<f32>(0.0, 1.0, 0.0),
        world_n_raw * inverseSqrt(max(len_sq, 1e-12)),
        len_sq > 1e-12,
    );

    let mr = unpack2x16float(v.slot_meta.y);
    let glow = bitcast<f32>(v.slot_meta.z);
    let rim_flags = unpack2x16float(v.slot_meta.w & 0xffffu);
    let flags = v.slot_meta.w >> 16u;
    let receive_shadow = select(0.0, 1.0, (flags & 1u) != 0u);
    let fog_enabled = select(0.0, 1.0, (flags & 2u) != 0u);
    let emissive_albedo = select(0.0, 1.0, (flags & 4u) != 0u);
    let bevel_strength = f32(v.slot_meta.w >> 19u) * (1.0 / 4095.0);

    var out: VertOut;
    out.clip_pos = u.view_proj * world_pos4;
    out.world_pos = world_pos4.xyz;
    out.world_normal = world_normal;
    out.color_metallic = vec4<f32>(v.color.rgb, mr.x);
    out.uv = v.uv * v.uv_scale_offset.xy + v.uv_scale_offset.zw;
    out.emissive_fog_shadow_ao = vec4<f32>(glow, fog_enabled, receive_shadow, emissive_albedo);
    out.mat_params = vec4<f32>(mr.y, rim_flags.x, v.color.a, bevel_strength);
    out.texture_slot = min(v.slot_meta.x, {max_slot}u);
    return out;
}}
"#
    )
}

const BINDLESS_LIT_FRAGMENT_HEAD_WGSL: &str = r#"
@fragment
fn fs_main(in: VertOut, @builtin(front_facing) front_facing: bool) -> @location(0) vec4<f32> {
    let slot = min(in.texture_slot, /*MAX_SLOT*/u);
    var albedo_sample: vec4<f32>;
    let lod_bias = u.irr_fog.y;
    if (lod_bias == 0.0) {
        albedo_sample = textureSample(bindless_textures[slot], bindless_sampler, in.uv);
    } else {
        albedo_sample = textureSampleBias(bindless_textures[slot], bindless_sampler, in.uv, lod_bias);
    }
    let unit_world_n = normalize(in.world_normal);
    let dn1 = dpdx(unit_world_n);
    let dn2 = dpdy(unit_world_n);
    var dp1 = vec3<f32>(0.0);
    var dp2 = vec3<f32>(0.0);
    if (u.gobos[0].atlas_rect.w >= 0.5) {
        dp1 = dpdx(in.world_pos);
        dp2 = dpdy(in.world_pos);
    }
/*CLUSTER_MASK*/
    let albedo = in.color_metallic.rgb * albedo_sample.rgb;
    let alpha = clamp(in.mat_params.z * albedo_sample.a, 0.0, 1.0);
    let shadow_mode = in.emissive_fog_shadow_ao.z;
    let emissive_rgb = select(vec3<f32>(1.0), albedo_sample.rgb, in.emissive_fog_shadow_ao.w > 0.5);

    let glow = in.emissive_fog_shadow_ao.x;
    var shaded = albedo;
//@hook:    var hook_here = vec4<f32>(0.0);

    if glow >= 0.0 {
        let metallic = clamp(in.color_metallic.w, 0.0, 1.0);
        let base_raw_roughness = clamp(in.mat_params.x, 0.04, 1.0);
        let rim_strength = max(in.mat_params.y, 0.0);
        let receive_shadow = (shadow_mode >= 0.5) && (u.counts.y > 0.0);
        let ao = 1.0;

        let face_sign = select(-1.0, 1.0, front_facing);
        let geom_n = unit_world_n * face_sign;
        let n = geom_n;
        let roughness = specular_aa_roughness(base_raw_roughness, dn1, dn2);

        let v = normalize(u.camera_pos.xyz - in.world_pos);
        let ndotv = max(dot(n, v), 1e-4);
        let f0 = mix(vec3<f32>(DIELEC_F0_1_5), albedo, metallic);

        let ibl_intensity = u.ibl_params.x;
        var brdf_xy = vec2<f32>(1.0, 0.0);
        var ms_k = 0.0;
        if (ibl_intensity > 0.0 || u.irr_fog.w > 0.5) {
            brdf_xy = sample_brdf_lut(vec2<f32>(ndotv, roughness)).xy;
            let e_ss = max(brdf_xy.x + brdf_xy.y, 0.05);
            ms_k = select(0.0, 1.0 / e_ss - 1.0, u.irr_fog.w > 0.5);
        }
        let surf = build_lean_brdf_surface(n, v, ndotv, albedo, f0, metallic, roughness, ms_k);

        let env_scale = max(u.env_params.x, 0.0);
        let rim_global = max(u.env_params.y, 0.0);
        let bevel_strength = in.mat_params.w;
        let studio_fill = max(u.irr_fog.z, 0.0);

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
        lo = kd_env * albedo * irradiance_volume_light(in.world_pos, n)
            + in.color_metallic.rgb * emissive_rgb * (glow * 1.15);
        let rim_factor = rim_strength * rim_global * studio_fill;
        if rim_factor > 0.0 {
            let rim_om = max(1.0 - ndotv, 0.0);
            let rim_om2 = rim_om * rim_om;
            lo += ((rim_om2 * rim_om) * sqrt(rim_om)) * rim_factor
                * mix(vec3<f32>(0.55, 0.65, 0.8), albedo, metallic * 0.75);
        }

        var hemi_extra = vec3<f32>(0.0);
        var primary_key_dir = vec3<f32>(-0.3958974, 0.6862222, 0.6334359);
        var primary_key_tint = vec3<f32>(1.0);
        var found_dir = false;

"#;

const BINDLESS_LIT_FRAGMENT_HEAD_F16_WGSL: &str = r#"
@fragment
fn fs_main(in: VertOut, @builtin(front_facing) front_facing: bool) -> @location(0) vec4<f32> {
    let slot = min(in.texture_slot, /*MAX_SLOT*/u);
    var albedo_sample: vec4<f32>;
    let lod_bias = u.irr_fog.y;
    if (lod_bias == 0.0) {
        albedo_sample = textureSample(bindless_textures[slot], bindless_sampler, in.uv);
    } else {
        albedo_sample = textureSampleBias(bindless_textures[slot], bindless_sampler, in.uv, lod_bias);
    }
    let unit_world_n = normalize(in.world_normal);
    let dn1 = dpdx(unit_world_n);
    let dn2 = dpdy(unit_world_n);
    var dp1 = vec3<f32>(0.0);
    var dp2 = vec3<f32>(0.0);
    if (u.gobos[0].atlas_rect.w >= 0.5) {
        dp1 = dpdx(in.world_pos);
        dp2 = dpdy(in.world_pos);
    }
/*CLUSTER_MASK*/
    let albedo = in.color_metallic.rgb * albedo_sample.rgb;
    let alpha = clamp(in.mat_params.z * albedo_sample.a, 0.0, 1.0);
    let shadow_mode = in.emissive_fog_shadow_ao.z;
    let emissive_rgb = select(vec3<f32>(1.0), albedo_sample.rgb, in.emissive_fog_shadow_ao.w > 0.5);

    let glow = in.emissive_fog_shadow_ao.x;
    var shaded = albedo;
//@hook:    var hook_here = vec4<f32>(0.0);

    if (glow >= 0.0) {
        let metallic_h = f16(clamp(in.color_metallic.w, 0.0, 1.0));
        let albedo_h = vec3<f16>(clamp(albedo, vec3<f32>(0.0), vec3<f32>(65504.0)));
        let base_raw_roughness = clamp(in.mat_params.x, 0.045, 1.0);
        let rim_strength = max(in.mat_params.y, 0.0);
        let receive_shadow = (shadow_mode >= 0.5) && (u.counts.y > 0.0);
        let ao = 1.0;

        let face_sign = select(-1.0, 1.0, front_facing);
        let geom_n = unit_world_n * face_sign;
        let n_h = vec3<f16>(geom_n);
        let roughness = specular_aa_roughness_f16_safe(base_raw_roughness, dn1, dn2);
        let roughness_h = f16(roughness);

        let v = normalize(u.camera_pos.xyz - in.world_pos);
        let v_h = vec3<f16>(v);
        let ndotv_h = max(dot(n_h, v_h), 1e-3h);
        let f0_h = mix(vec3<f16>(0.04h), albedo_h, metallic_h);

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
        let bevel_strength = in.mat_params.w;
        let studio_fill = max(u.irr_fog.z, 0.0);

        var f_env_h: vec3<f16>;
        var kd_env_h: vec3<f16>;
        if (u.ibl_params.x > 0.0) {
            f_env_h = (f0_h * brdf_xy.x + vec3<f16>(brdf_xy.y)) * (vec3<f16>(1.0h) + f0_h * ms_k_h);
            kd_env_h = max(vec3<f16>(1.0h) - f_env_h, vec3<f16>(0.0h)) * (1.0h - metallic_h);
        } else {
            f_env_h = f_schlick_roughness_h(ndotv_h, f0_h, roughness_h);
            kd_env_h = (vec3<f16>(1.0h) - f_env_h) * (1.0h - metallic_h);
        }

        var lo = vec3<f32>(0.0);
        lo = vec3<f32>(kd_env_h * albedo_h) * irradiance_volume_light(in.world_pos, geom_n)
            + in.color_metallic.rgb * emissive_rgb * (glow * 1.15);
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

macro_rules! bindless_fragment_tail_body_wgsl {
    () => {
        r#"
//@hook:        hook_here = _relic_hook_at(in.world_pos);
//@hook:        lo = _relic_hook_grade(lo, hook_here);
        if u.fog_color.w >= 0.5 {
            shaded = lo;
        } else {
            let exposed = lo * select(-u.fog_color.w, 1.0, u.fog_color.w > -1e-4);
            shaded = tonemap_agx(max(exposed, vec3<f32>(0.0)));
        }
    } else {
//@hook:        hook_here = _relic_hook_at(in.world_pos);
//@hook:        shaded = _relic_hook_grade(shaded, hook_here);
        if u.fog_color.w < 0.5 {
            var exposed = shaded * select(-u.fog_color.w, 1.0, u.fog_color.w > -1e-4);
            let peak = max(exposed.r, max(exposed.g, exposed.b));
            if peak > 0.85 {
                let compressed = 0.85 + 0.15 * (1.0 - exp(-(peak - 0.85) * 1.5));
                exposed *= compressed / peak;
            }
            shaded = exposed;
        }
    }

    var rgb = shaded;
    let fog_near = u.env_params.w;
    let fog_range = u.counts.w;
    if fog_range > 0.0001 && in.emissive_fog_shadow_ao.y > 0.5 {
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
"#
    };
}

#[cfg(not(feature = "virtual-shadows"))]
const BINDLESS_LIT_FRAGMENT_TAIL_WGSL: &str = bindless_fragment_tail_body_wgsl!();
#[cfg(feature = "virtual-shadows")]
const BINDLESS_LIT_FRAGMENT_TAIL_WGSL: &str = concat!(
    "\n        lo = apply_vsm_debug_overlay(lo, in.world_pos);",
    bindless_fragment_tail_body_wgsl!(),
);

/// Builds the PBR-lit bindless WGSL shader module matching `slot_count` entries in
/// [`super::BindlessTextureTable`] and optional `f16` / `subgroupOr` shader capabilities.
pub(crate) fn build_bindless_lit_mesh_wgsl(slot_count: NonZeroU32, caps: MeshShaderCaps) -> String {
    let slots = slot_count.get();
    let max_slot = slots - 1;
    let max_slot_str = max_slot.to_string();
    let bindless_group = format!(
        r#"
@group(1) @binding(0) var bindless_textures: binding_array<texture_2d<f32>, {slots}>;
@group(1) @binding(1) var bindless_sampler: sampler;
"#
    );

    #[cfg(not(feature = "foliage-wind"))]
    let header = LEAN_SCENE_HEADER_WGSL;
    #[cfg(feature = "foliage-wind")]
    let header = {
        use crate::mesh::wind_wgsl::WIND_UNIFORM_FIELDS_WGSL;
        &LEAN_SCENE_HEADER_WGSL.replace(
            "    shadow_pcss_radii: array<vec4<f32>, 4>,\n};",
            &format!("    shadow_pcss_radii: array<vec4<f32>, 4>,\n{WIND_UNIFORM_FIELDS_WGSL}}};"),
        )
    };

    let enables = wgsl_enable_directives(caps);
    let vertex = bindless_vertex_wgsl(max_slot);
    let cluster_init = light_cluster_uniform_init_wgsl(caps.subgroups);
    let (brdf_core, frag_head, light_body, frag_mid, point_body) = if caps.shader_f16 {
        (
            LEAN_BRDF_CORE_F16_WGSL,
            BINDLESS_LIT_FRAGMENT_HEAD_F16_WGSL,
            LEAN_LIGHT_BODY_F16_WGSL,
            LEAN_FRAGMENT_MID_F16_WGSL,
            MESH_PLAIN_POINT_BODY_F16_WGSL,
        )
    } else {
        (
            LEAN_BRDF_CORE_WGSL,
            BINDLESS_LIT_FRAGMENT_HEAD_WGSL,
            LEAN_LIGHT_BODY_WGSL,
            LEAN_FRAGMENT_MID_WGSL,
            MESH_PLAIN_POINT_BODY_WGSL,
        )
    };

    format!(
        "{enables}{header}\n{bindless_group}\n{vertex}\n{}\n{LEAN_SHARED_LTC_ENV_WGSL}\n{brdf_core}\n{SHADOW_SAMPLING_WGSL}\n{SPOT_GOBO_WGSL}\n{LIGHT_CLUSTER_WGSL}\n{}\n{}{}{frag_mid}{}{BINDLESS_LIT_FRAGMENT_TAIL_WGSL}",
        crate::post::TONEMAP_AGX_WGSL,
        lit_irradiance_volume_wgsl(),
        frag_head
            .replace("/*MAX_SLOT*/", &max_slot_str)
            .replace("/*CLUSTER_MASK*/", cluster_init),
        light_prefix_loop_wgsl_with(light_body, caps.subgroups),
        lean_light_point_tail_loop_wgsl_with(point_body, caps.shader_f16),
    )
}
