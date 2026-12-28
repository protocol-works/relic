//! Pipelines that draw [`super::GpuSpringCloth`].

use std::sync::OnceLock;

use super::cloth_wgsl::cloth_render_wgsl;
use super::taa_mask::reactive_mask_pipeline;
use crate::color_hook::ColorHookBinding;
use crate::context::{TargetFormats, color_target, supports_shader_f16};

/// Bind group of the colour hook's block.
const HOOK_GROUP: u32 = 1;

/// Everything that depends on the colour hook.
#[derive(Debug)]
pub(super) struct ClothPipelines {
    hook: Option<ColorHookBinding>,
    formats: TargetFormats,
    draw_bgl: wgpu::BindGroupLayout,
    render: wgpu::RenderPipeline,
    /// Shader and layout of `render`, for the TAA reactive mask pipeline.
    mask_source: (wgpu::ShaderModule, wgpu::PipelineLayout),
    /// Built on the first [`Self::set_for_mask`].
    mask: OnceLock<wgpu::RenderPipeline>,
}

impl ClothPipelines {
    pub(super) fn new(
        device: &wgpu::Device,
        formats: TargetFormats,
        draw_bgl: wgpu::BindGroupLayout,
        hook: Option<&ColorHookBinding>,
    ) -> Self {
        let source = cloth_render_wgsl(supports_shader_f16(device));
        let render_shader = crate::shader_module::create(
            device,
            "relic-compute-cloth-render-shader",
            &source,
            hook.map(|hook| hook.shader(HOOK_GROUP)),
            None,
        );
        let render_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-compute-cloth-render-pl"),
            bind_group_layouts: &[Some(&draw_bgl), hook.map(ColorHookBinding::layout)]
                [..if hook.is_some() { 2 } else { 1 }],
            immediate_size: 0,
        });
        let render = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("relic-compute-cloth-render-pipeline"),
            layout: Some(&render_pl),
            vertex: wgpu::VertexState {
                module: &render_shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &render_shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &color_target(formats.color, None),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: formats.depth_state(true, wgpu::CompareFunction::LessEqual),
            multisample: formats.multisample(),
            multiview_mask: None,
            cache: None,
        });

        Self {
            hook: hook.cloned(),
            formats,
            draw_bgl,
            render,
            mask_source: (render_shader, render_pl),
            mask: OnceLock::new(),
        }
    }

    pub(super) fn set_color_hook(
        &mut self,
        device: &wgpu::Device,
        hook: Option<&ColorHookBinding>,
    ) {
        if ColorHookBinding::same_source(self.hook.as_ref(), hook) {
            self.hook = hook.cloned();
            return;
        }
        *self = Self::new(device, self.formats, self.draw_bgl.clone(), hook);
    }

    /// Sets the pipeline of a draw, and the bind group of the hook if there is one.
    pub(super) fn set_for_draw(&self, pass: &mut wgpu::RenderPass<'_>) {
        pass.set_pipeline(&self.render);
        self.bind_hook(pass);
    }

    /// Like [`Self::set_for_draw`], for the TAA reactive mask.
    pub(super) fn set_for_mask(&self, device: &wgpu::Device, pass: &mut wgpu::RenderPass<'_>) {
        let pipeline = self.mask.get_or_init(|| {
            let (shader, layout) = &self.mask_source;
            reactive_mask_pipeline(
                device,
                "relic-compute-cloth-taa-mask-pipeline",
                shader,
                layout,
                &[],
                "fs_mask",
            )
        });
        pass.set_pipeline(pipeline);
        self.bind_hook(pass);
    }

    fn bind_hook(&self, pass: &mut wgpu::RenderPass<'_>) {
        if let Some(hook) = &self.hook {
            pass.set_bind_group(HOOK_GROUP, hook.bind_group(), &[]);
        }
    }
}
