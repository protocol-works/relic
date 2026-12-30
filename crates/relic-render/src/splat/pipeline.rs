//! The render pipeline and uniform block for sorted splats.

use bytemuck::{Pod, Zeroable};
use glam::Mat4;
use relic_core::SplatTransparencyMode;

use super::DEFAULT_SPLAT_MIN_OPACITY;
use super::wgsl::{SplatCutoff, splat_wgsl};
use crate::color_hook::ColorHookBinding;
use crate::context::{TargetFormats, color_target};

/// Bind group of the colour hook's block.
pub(super) const HOOK_GROUP: u32 = 1;

/// Uniform block for [`super::SplatPass`] (160 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct SplatUniforms {
    /// Model → view matrix (`view * model`).
    pub view_model: [[f32; 4]; 4],
    /// View → clip matrix.
    pub proj: [[f32; 4]; 4],
    /// `x`, `y` = viewport size in pixels.
    pub viewport: [f32; 4],
    /// `x` = data texture width in texels, `y` = splat count, `z` = transparency mode
    /// (`0` = sorted, `1` = weighted OIT, `2` = hybrid OIT).
    pub dims: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<SplatUniforms>() == 160);

impl SplatUniforms {
    /// Uniforms for drawing `count` splats stored in a data texture `data_width` texels wide.
    pub fn new(
        view_model: &Mat4,
        proj: &Mat4,
        viewport: [f32; 2],
        data_width: u32,
        count: u32,
    ) -> Self {
        Self::with_transparency_mode(
            view_model,
            proj,
            viewport,
            data_width,
            count,
            SplatTransparencyMode::Sorted,
        )
    }

    /// Uniforms with an explicit [`SplatTransparencyMode`].
    pub fn with_transparency_mode(
        view_model: &Mat4,
        proj: &Mat4,
        viewport: [f32; 2],
        data_width: u32,
        count: u32,
        mode: SplatTransparencyMode,
    ) -> Self {
        Self::with_mode_and_min_opacity(
            view_model,
            proj,
            viewport,
            data_width,
            count,
            mode,
            DEFAULT_SPLAT_MIN_OPACITY,
        )
    }

    pub(crate) fn with_mode_and_min_opacity(
        view_model: &Mat4,
        proj: &Mat4,
        viewport: [f32; 2],
        data_width: u32,
        count: u32,
        mode: SplatTransparencyMode,
        min_opacity: f32,
    ) -> Self {
        let mode_id = match mode {
            SplatTransparencyMode::Sorted => 0,
            SplatTransparencyMode::WeightedOit => 1,
            SplatTransparencyMode::Hybrid => 2,
        };
        let w = data_width.max(1);
        let w_shift = if w.is_power_of_two() {
            w.trailing_zeros()
        } else {
            0
        };
        Self {
            view_model: view_model.to_cols_array_2d(),
            proj: proj.to_cols_array_2d(),
            viewport: [
                viewport[0].max(1.0),
                viewport[1].max(1.0),
                min_opacity.max(0.0),
                0.0,
            ],
            dims: [w, count, mode_id, w_shift],
        }
    }
}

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
    let source = splat_wgsl(crate::context::supports_shader_f16_varyings(device), cutoff);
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

/// Lazily-built `1× R8Unorm` TAA reactive mask pipeline for [`super::SplatPass::draw_taa_mask`].
pub(super) fn create_taa_mask_pipeline(
    device: &wgpu::Device,
    shader: &wgpu::ShaderModule,
    layout: &wgpu::PipelineLayout,
) -> wgpu::RenderPipeline {
    let max_blend = wgpu::BlendState {
        color: wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::One,
            operation: wgpu::BlendOperation::Max,
        },
        alpha: wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::One,
            operation: wgpu::BlendOperation::Max,
        },
    };
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("relic-splat-taa-mask-pipeline"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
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
            module: shader,
            entry_point: Some("fs_taa_mask"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: crate::post::TAA_REACTIVE_MASK_FORMAT,
                blend: Some(max_blend),
                write_mask: wgpu::ColorWrites::RED,
            })],
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleStrip,
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    })
}
