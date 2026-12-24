//! Minimal unlit WGSL shader permutation ([`super::MeshShadingProfile::Unlit`]) for
//! [`super::super::InstancedMeshPass`].
//!
//! Selected automatically by [`crate::Renderer`] whenever a draw has `emissive < 0.0` (unlit)
//! without `@group(2)` surface detail, `shadow_catcher`, or refractive `transmission`. Samples
//! only `albedo_tex` (`1` texture fetch instead of `6+`), skips normal decoding, lightmaps,
//! clustered light masks, dynamic light loops, shadows, and IBL, and preserves exact visual
//! parity for alpha cutout, alpha-to-coverage, LOD dither cross-fade, and distance/probe fog.

use crate::irradiance_volume::lit_irradiance_volume_wgsl;

use super::{
    LEAN_CUTOUT_HELPERS_WGSL, LEAN_DITHER_SHADOW_FADE_WGSL, LEAN_MATERIAL_GROUP_WGSL,
    LEAN_SCENE_HEADER_WGSL, LEAN_SOLID_SHADOW_FADE_WGSL, LEAN_TEXTURED_CUTOUT_COVERAGE_WGSL,
    LEAN_TEXTURED_CUTOUT_DISCARD_WGSL, LEAN_TEXTURED_SOLID_ALPHA_WGSL,
};

const UNLIT_VERTEX_WGSL: &str = r#"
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
};

struct VertOut {
    @invariant @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) @interpolate(flat) color_metallic: vec4<f32>,
    @location(3) @interpolate(flat) emissive_fog_shadow_ao: vec4<f32>,
    @location(4) @interpolate(flat) mat_params: vec4<f32>,
    @location(5) @interpolate(flat) packed_cutoff: f32,
};

@vertex
fn vs_main(v: VertIn) -> VertOut {
    let scaled = v.pos * v.inst_scale_fog.xyz;
    let world_pos = v.inst_pos_emissive.xyz + quat_rotate(v.inst_rot, scaled);

    var out: VertOut;
    out.clip_pos = u.view_proj * vec4<f32>(world_pos, 1.0);
    out.world_pos = world_pos;
    out.uv = v.uv * v.inst_uv_transform.xy + v.inst_uv_transform.zw;
    out.color_metallic = v.inst_color_metallic;
    out.emissive_fog_shadow_ao = vec4<f32>(
        v.inst_pos_emissive.w,
        v.inst_scale_fog.w,
        v.inst_shadow_flags.x,
        v.inst_shadow_flags.y,
    );
    out.mat_params = v.inst_material;
    out.packed_cutoff = v.inst_shadow_flags.z;
    return out;
}
"#;

const UNLIT_SOLID_FRAGMENT_WGSL: &str = r#"
@fragment
fn fs_main(in: VertOut) -> @location(0) vec4<f32> {
    var albedo_sample: vec4<f32>;
    let lod_bias = u.irr_fog.y;
    if (lod_bias == 0.0) {
        albedo_sample = textureSample(albedo_tex, mat_sampler, in.uv);
    } else {
        albedo_sample = textureSampleBias(albedo_tex, mat_sampler, in.uv, lod_bias);
    }
    let albedo = in.color_metallic.rgb * albedo_sample.rgb;
/*CUTOUT*/
/*SHADOW_FADE*/
    let _unused_shadow_mode = shadow_mode;

//@hook:    let hook_here = _relic_hook_at(in.world_pos);
//@hook:    let hooked = _relic_hook_grade(albedo, hook_here);
//@hook:    var rgb = hooked;
    var rgb = albedo; //@nohook
    if (u.fog_color.w < 0.5) {
//@hook:        var exposed = hooked * select(-u.fog_color.w, 1.0, u.fog_color.w > -1e-4);
        var exposed = albedo * select(-u.fog_color.w, 1.0, u.fog_color.w > -1e-4); //@nohook
        let peak = max(exposed.r, max(exposed.g, exposed.b));
        if (peak > 0.85) {
            let compressed = 0.85 + 0.15 * (1.0 - exp(-(peak - 0.85) * 1.5));
            exposed *= compressed / peak;
        }
        rgb = exposed;
    }
    let fog_near = u.env_params.w;
    let fog_range = u.counts.w;
    if (fog_range > 0.0001) && (in.emissive_fog_shadow_ao.y > 0.5) {
        let dist = length(in.world_pos - u.camera_pos.xyz);
        let fog = clamp((dist - fog_near) / fog_range, 0.0, 1.0);
        if (fog > 0.0) {
//@hook:            let fog_rgb = _relic_hook_grade(fog_color_at(in.world_pos), hook_here);
//@hook:            rgb = mix(rgb, fog_rgb, fog);
            rgb = mix(rgb, fog_color_at(in.world_pos), fog); //@nohook
        }
    }
    return vec4<f32>(rgb, alpha);
}
"#;

const UNLIT_CUTOUT_FRAGMENT_WGSL: &str = r#"
@fragment
fn fs_main(in: VertOut) -> @location(0) vec4<f32> {
    var albedo_sample: vec4<f32>;
    let lod_bias = u.irr_fog.y;
    if (lod_bias == 0.0) {
        albedo_sample = textureSample(albedo_tex, mat_sampler, in.uv);
    } else {
        albedo_sample = textureSampleBias(albedo_tex, mat_sampler, in.uv, lod_bias);
    }
    let duv1 = dpdx(in.uv);
    let duv2 = dpdy(in.uv);
    let albedo = in.color_metallic.rgb * albedo_sample.rgb;
/*CUTOUT*/
/*SHADOW_FADE*/
    let _unused_shadow_mode = shadow_mode;

//@hook:    let hook_here = _relic_hook_at(in.world_pos);
//@hook:    let hooked = _relic_hook_grade(albedo, hook_here);
//@hook:    var rgb = hooked;
    var rgb = albedo; //@nohook
    if (u.fog_color.w < 0.5) {
//@hook:        var exposed = hooked * select(-u.fog_color.w, 1.0, u.fog_color.w > -1e-4);
        var exposed = albedo * select(-u.fog_color.w, 1.0, u.fog_color.w > -1e-4); //@nohook
        let peak = max(exposed.r, max(exposed.g, exposed.b));
        if (peak > 0.85) {
            let compressed = 0.85 + 0.15 * (1.0 - exp(-(peak - 0.85) * 1.5));
            exposed *= compressed / peak;
        }
        rgb = exposed;
    }
    let fog_near = u.env_params.w;
    let fog_range = u.counts.w;
    if (fog_range > 0.0001) && (in.emissive_fog_shadow_ao.y > 0.5) {
        let dist = length(in.world_pos - u.camera_pos.xyz);
        let fog = clamp((dist - fog_near) / fog_range, 0.0, 1.0);
        if (fog > 0.0) {
//@hook:            let fog_rgb = _relic_hook_grade(fog_color_at(in.world_pos), hook_here);
//@hook:            rgb = mix(rgb, fog_rgb, fog);
            rgb = mix(rgb, fog_color_at(in.world_pos), fog); //@nohook
        }
    }
    return vec4<f32>(rgb, alpha);
}
"#;

/// Builds the complete WGSL module for [`super::MeshShadingProfile::Unlit`].
pub(crate) fn build_unlit_mesh_wgsl(solid: bool, coverage: bool) -> String {
    let (cutout, shadow_fade, helpers, frag_body) = if solid {
        (
            LEAN_TEXTURED_SOLID_ALPHA_WGSL,
            LEAN_SOLID_SHADOW_FADE_WGSL,
            "",
            UNLIT_SOLID_FRAGMENT_WGSL,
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
            UNLIT_CUTOUT_FRAGMENT_WGSL,
        )
    };
    #[cfg(not(feature = "foliage-wind"))]
    let (header, wind_helpers, vertex) = (LEAN_SCENE_HEADER_WGSL, "", UNLIT_VERTEX_WGSL);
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
            UNLIT_VERTEX_WGSL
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
    format!(
        "{header}\n{LEAN_MATERIAL_GROUP_WGSL}\n{wind_helpers}\n{vertex}\n{}\n{helpers}\n{}",
        lit_irradiance_volume_wgsl(),
        frag_body
            .replace("/*CUTOUT*/", cutout)
            .replace("/*SHADOW_FADE*/", shadow_fade),
    )
}
