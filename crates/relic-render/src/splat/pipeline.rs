//! The render pipeline that draws sorted splats.

use super::wgsl::{SplatCutoff, splat_wgsl};
use crate::color_hook::ColorHookBinding;
use crate::context::{TargetFormats, color_target};

/// Bind group of the colour hook's block.
pub(super) const HOOK_GROUP: u32 = 1;

/// The pipeline that draws sorted splats, with the shader and layout that the
/// order-independent ones share.
pub(super) fn create_pipeline(
    device: &wgpu::Device,
    bind_group_layout: &wgpu::BindGroupLayout,
    formats: TargetFormats,
    hook: Option<&ColorHookBinding>,
    cutoff: SplatCutoff,
) -> (
    wgpu::RenderPipeline,
    wgpu::ShaderModule,
    wgpu::PipelineLayout,
) {
    let source = splat_wgsl(crate::context::supports_shader_f16(device), cutoff);
    let shader = crate::shader_module::create(
        device,
        "relic-splat-shader",
        &source,
        hook.map(|hook| hook.shader(HOOK_GROUP)),
        None,
    );
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("relic-splat-pl"),
        bind_group_layouts: &[Some(bind_group_layout), hook.map(ColorHookBinding::layout)]
            [..if hook.is_some() { 2 } else { 1 }],
        immediate_size: 0,
    });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("relic-splat-pipeline"),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: &[
                Some(wgpu::VertexBufferLayout {
                    array_stride: 8,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &wgpu::vertex_attr_array![0 => Float32x2],
                }),
                Some(wgpu::VertexBufferLayout {
                    array_stride: 4,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &wgpu::vertex_attr_array![1 => Uint32],
                }),
            ],
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            compilation_options: Default::default(),
            targets: &color_target(
                formats.color,
                Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
            ),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleStrip,
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: formats.depth_state(false, wgpu::CompareFunction::LessEqual),
        multisample: formats.multisample(),
        multiview_mask: None,
        cache: None,
    });
    (pipeline, shader, layout)
}
