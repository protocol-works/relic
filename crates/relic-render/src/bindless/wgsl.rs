//! WGSL shader builder for [`super::BindlessMeshPass`] (`binding_array<texture_2d<f32>, N>`).

use std::num::NonZeroU32;

#[cfg(test)]
use super::{BINDLESS_TEXTURE_SLOTS, clamp_slot_count};

/// Generates the WGSL vertex and fragment shader source for a [`super::BindlessTextureTable`] of
/// `slot_count` entries.
pub(crate) fn build_bindless_mesh_wgsl(slot_count: NonZeroU32) -> String {
    let slots = slot_count.get();
    let max_slot = slots - 1;
    format!(
        r#"struct BindlessSceneUniforms {{
    view_proj: mat4x4<f32>,
    light_dir_ambient: vec4<f32>,
    light_color_intensity: vec4<f32>,
}};

@group(0) @binding(0)
var<uniform> scene: BindlessSceneUniforms;

@group(1) @binding(0)
var bindless_textures: binding_array<texture_2d<f32>, {slots}>;

@group(1) @binding(1)
var bindless_sampler: sampler;

struct VertexIn {{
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

struct VertexOut {{
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) color: vec4<f32>,
    @location(3) @interpolate(flat) texture_slot: u32,
}};

fn decode_oct_normal(oct: vec2<f32>) -> vec3<f32> {{
    var n = vec3<f32>(oct.x, oct.y, 1.0 - abs(oct.x) - abs(oct.y));
    let t = max(-n.z, 0.0);
    n.x += select(t, -t, n.x >= 0.0);
    n.y += select(t, -t, n.y >= 0.0);
    return normalize(n);
}}

@vertex
fn vs_main(in: VertexIn) -> VertexOut {{
    let model = mat4x4<f32>(in.model_col0, in.model_col1, in.model_col2, in.model_col3);
    let world_pos = model * vec4<f32>(in.pos, 1.0);
    let local_n = decode_oct_normal(in.normal_oct);
    let adj0 = cross(in.model_col1.xyz, in.model_col2.xyz);
    let adj1 = cross(in.model_col2.xyz, in.model_col0.xyz);
    let adj2 = cross(in.model_col0.xyz, in.model_col1.xyz);
    let det_sign = select(1.0, -1.0, dot(in.model_col0.xyz, adj0) < 0.0);
    let world_n_raw = (adj0 * local_n.x + adj1 * local_n.y + adj2 * local_n.z) * det_sign;
    let len_sq = dot(world_n_raw, world_n_raw);
    let world_n = select(
        vec3<f32>(0.0, 1.0, 0.0),
        world_n_raw * inverseSqrt(max(len_sq, 1e-12)),
        len_sq > 1e-12,
    );

    var out: VertexOut;
    out.clip_pos = scene.view_proj * world_pos;
    out.uv = in.uv * in.uv_scale_offset.xy + in.uv_scale_offset.zw;
    out.world_normal = world_n;
    out.color = in.color;
    out.texture_slot = min(in.slot_meta.x, {max_slot}u);
    return out;
}}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {{
    let slot = min(in.texture_slot, {max_slot}u);
    let texel = textureSample(bindless_textures[slot], bindless_sampler, in.uv);
    let n_len_sq = dot(in.world_normal, in.world_normal);
    let n = select(
        vec3<f32>(0.0, 1.0, 0.0),
        in.world_normal * inverseSqrt(max(n_len_sq, 1e-12)),
        n_len_sq > 1e-12,
    );
    let ndotl = max(dot(n, scene.light_dir_ambient.xyz), 0.0);
    let lighting = vec3<f32>(scene.light_dir_ambient.w)
        + scene.light_color_intensity.rgb * (scene.light_color_intensity.w * ndotl);
    let rgb = texel.rgb * in.color.rgb * lighting;
    let alpha = texel.a * in.color.a;
    return vec4<f32>(rgb, alpha);
}}
"#
    )
}

#[cfg(test)]
pub(crate) fn cross_backend_wgsl_sources() -> [(&'static str, String); 4] {
    use super::lit_wgsl::{BINDLESS_DEPTH_PREPASS_WGSL, build_bindless_lit_mesh_wgsl};
    use crate::light_clusters::MeshShaderCaps;

    let slots = clamp_slot_count(BINDLESS_TEXTURE_SLOTS);
    [
        ("bindless/mesh_64", build_bindless_mesh_wgsl(slots)),
        (
            "bindless/depth_prepass",
            BINDLESS_DEPTH_PREPASS_WGSL.to_owned(),
        ),
        (
            "bindless/lit_f32_64",
            build_bindless_lit_mesh_wgsl(slots, MeshShaderCaps::default()),
        ),
        (
            "bindless/lit_f16_64",
            build_bindless_lit_mesh_wgsl(
                slots,
                MeshShaderCaps {
                    shader_f16: true,
                    ..MeshShaderCaps::default()
                },
            ),
        ),
    ]
}
