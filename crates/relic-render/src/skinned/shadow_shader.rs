//! Depth-only and octahedral point-light shadow WGSL shaders and helpers for
//! [`super::SkinnedMeshPass`].

use bytemuck::Zeroable;
use wgpu::util::DeviceExt;

use crate::context::DEPTH_FORMAT;
use crate::shadow::{MAX_SHADOW_MAPS, OctaShadowSlotUniforms};

pub(super) fn create_octa_slot_bindings(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
) -> (
    [[wgpu::Buffer; 2]; MAX_SHADOW_MAPS],
    [[wgpu::BindGroup; 2]; MAX_SHADOW_MAPS],
) {
    let buffers: [[wgpu::Buffer; 2]; MAX_SHADOW_MAPS] = std::array::from_fn(|i| {
        std::array::from_fn(|h| {
            let label = format!("relic-skinned-octa-shadow-slot-ub-{i}-{h}");
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(&label),
                contents: bytemuck::bytes_of(&OctaShadowSlotUniforms::zeroed()),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            })
        })
    });
    let bgs: [[wgpu::BindGroup; 2]; MAX_SHADOW_MAPS] = std::array::from_fn(|i| {
        std::array::from_fn(|h| {
            let label = format!("relic-skinned-octa-shadow-slot-bg-{i}-{h}");
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&label),
                layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: buffers[i][h].as_entire_binding(),
                }],
            })
        })
    });
    (buffers, bgs)
}

pub(super) fn create_octa_shadow_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    buffers: &[Option<wgpu::VertexBufferLayout<'_>>],
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("relic-skinned-octa-shadow-pipeline"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_octa_shadow"),
            compilation_options: Default::default(),
            buffers,
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_octa_shadow"),
            compilation_options: Default::default(),
            targets: &[],
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: Some(wgpu::Face::Back),
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState {
                constant: 2,
                slope_scale: 2.0,
                clamp: 0.0,
            },
        }),
        multisample: wgpu::MultisampleState {
            count: 1,
            mask: !0,
            alpha_to_coverage_enabled: false,
        },
        multiview_mask: None,
        cache: None,
    })
}

pub(super) const SKINNED_SHADOW_WGSL: &str = r#"
struct LightUniforms {
    view_proj: mat4x4<f32>,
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

@group(0) @binding(0) var<uniform> light: LightUniforms;
@group(1) @binding(0) var<uniform> skin: SkinnedDrawUniforms;

struct VertIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) joints: vec4<u32>,
    @location(4) weights: vec4<f32>,
};

@vertex
fn vs_shadow(v: VertIn) -> @builtin(position) vec4<f32> {
    let j = min(v.joints, vec4<u32>(63u));
    let w_sum = v.weights.x + v.weights.y + v.weights.z + v.weights.w;
    let w = select(vec4<f32>(1.0, 0.0, 0.0, 0.0), v.weights / w_sum, w_sum > 1e-6);
    let skin_mat = w.x * skin.joints[j.x]
        + w.y * skin.joints[j.y]
        + w.z * skin.joints[j.z]
        + w.w * skin.joints[j.w];
    let world_pos = (skin_mat * vec4<f32>(v.pos, 1.0)).xyz;
    return light.view_proj * vec4<f32>(world_pos, 1.0);
}
"#;

pub(super) const SKINNED_OCTA_SHADOW_WGSL: &str = r#"
struct OctaLightUniforms {
    light_pos_inv_far: vec4<f32>,
    hemi_params: vec4<f32>,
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

@group(0) @binding(0) var<uniform> light: OctaLightUniforms;
@group(1) @binding(0) var<uniform> skin: SkinnedDrawUniforms;

struct VertIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) joints: vec4<u32>,
    @location(4) weights: vec4<f32>,
};

struct OctaVertOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) rel_pos: vec3<f32>,
};

@vertex
fn vs_octa_shadow(v: VertIn) -> OctaVertOut {
    let j = min(v.joints, vec4<u32>(63u));
    let w_sum = v.weights.x + v.weights.y + v.weights.z + v.weights.w;
    let w = select(vec4<f32>(1.0, 0.0, 0.0, 0.0), v.weights / w_sum, w_sum > 1e-6);
    let skin_mat = w.x * skin.joints[j.x]
        + w.y * skin.joints[j.y]
        + w.z * skin.joints[j.z]
        + w.w * skin.joints[j.w];
    let world_pos = (skin_mat * vec4<f32>(v.pos, 1.0)).xyz;
    let rel = world_pos - light.light_pos_inv_far.xyz;
    let hemi = light.hemi_params.x;
    let h = vec3<f32>(rel.x * hemi, rel.y, rel.z * hemi);
    let hw = abs(h.x) + abs(h.y) + h.z;
    var out: OctaVertOut;
    out.clip_pos = vec4<f32>(h.x + h.y, h.x - h.y, 0.5 * hw, hw);
    out.rel_pos = rel;
    return out;
}

@fragment
fn fs_octa_shadow(in: OctaVertOut) -> @builtin(frag_depth) f32 {
    let dist = length(in.rel_pos);
    if in.rel_pos.z * light.hemi_params.x < -0.35 * dist {
        discard;
    }
    return clamp(dist * light.light_pos_inv_far.w, 0.0, 1.0);
}
"#;
