//! The selection outline overlay of [`EffectComposer`]: the ring drawn around the silhouettes
//! stamped into the outline mask, faded where the outlined surface is hidden by the scene.

use std::collections::HashMap;

use bytemuck::{Pod, Zeroable};

use super::shaders::{
    FULLSCREEN_VS_WGSL, OUTLINE_OVERLAY_BODY_WGSL, SSAO_DEPTH_1X_DECL, SSAO_DEPTH_MSAA_DECL,
};
use super::{
    EffectComposer, FXAA_INTERMEDIATE_FORMAT, OUTLINE_MASK_FORMAT, OutlineMaskPipeline,
    create_2d_attachment, create_fullscreen_pipeline,
};
use crate::context::{DEPTH_FORMAT, uniform_entry};
use crate::texture::sampled_texture_entry;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(super) struct OutlineOverlayUniforms {
    /// `[r, g, b, occluded_opacity]`.
    pub(super) color_occluded: [f32; 4],
    /// `[width, height, thickness_px, 0.0]`.
    pub(super) params: [f32; 4],
}

#[derive(Debug)]
pub(super) struct OutlineOverlayPipelines {
    pub(super) shader: wgpu::ShaderModule,
    pub(super) bgl: wgpu::BindGroupLayout,
    pub(super) pl: wgpu::PipelineLayout,
    pub(super) pipelines: HashMap<wgpu::TextureFormat, wgpu::RenderPipeline>,
}

impl OutlineOverlayPipelines {
    pub(super) fn new(device: &wgpu::Device, multisampled_scene_depth: bool) -> Self {
        let depth_decl = if multisampled_scene_depth {
            SSAO_DEPTH_MSAA_DECL
        } else {
            SSAO_DEPTH_1X_DECL
        };
        let src = format!("{FULLSCREEN_VS_WGSL}\n{depth_decl}\n{OUTLINE_OVERLAY_BODY_WGSL}");
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-outline-overlay-shader"),
            source: wgpu::ShaderSource::Wgsl(src.into()),
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-outline-overlay-bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::FRAGMENT),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: multisampled_scene_depth,
                    },
                    count: None,
                },
                sampled_texture_entry(2),
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-outline-overlay-pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let mut pipelines = HashMap::new();
        pipelines.insert(
            FXAA_INTERMEDIATE_FORMAT,
            create_fullscreen_pipeline(
                device,
                "relic-outline-overlay-pipeline",
                &pl,
                &shader,
                "fs_outline",
                FXAA_INTERMEDIATE_FORMAT,
                Some(wgpu::BlendState::ALPHA_BLENDING),
            ),
        );
        Self {
            shader,
            bgl,
            pl,
            pipelines,
        }
    }

    pub(super) fn ensure_format(&mut self, device: &wgpu::Device, format: wgpu::TextureFormat) {
        if self.pipelines.contains_key(&format) {
            return;
        }
        let pipeline = create_fullscreen_pipeline(
            device,
            "relic-outline-overlay-pipeline",
            &self.pl,
            &self.shader,
            "fs_outline",
            format,
            Some(wgpu::BlendState::ALPHA_BLENDING),
        );
        self.pipelines.insert(format, pipeline);
    }
}

#[derive(Debug)]
pub(super) struct OutlineAttachments {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) _outline_mask_tex: wgpu::Texture,
    pub(super) outline_mask_view: wgpu::TextureView,
    pub(super) _outline_depth_tex: wgpu::Texture,
    pub(super) outline_depth_view: wgpu::TextureView,
    pub(super) outline_bg: wgpu::BindGroup,
}

impl EffectComposer {
    #[inline]
    pub(super) fn active_outline_pipelines_mut(
        &mut self,
        device: &wgpu::Device,
    ) -> &mut OutlineOverlayPipelines {
        if self.hdr_target.samples() > 1 {
            self.outline_msaa
                .get_or_insert_with(|| OutlineOverlayPipelines::new(device, true))
        } else {
            self.outline_1x
                .get_or_insert_with(|| OutlineOverlayPipelines::new(device, false))
        }
    }

    /// Lazily allocates the `1×` [`OUTLINE_MASK_FORMAT`] (`R8Unorm`) + `Depth32Float` silhouette
    /// mask attachments and initializes [`OutlineMaskPipeline`] prior to calling
    /// [`Self::begin_outline_mask`].
    pub fn prepare_outline_mask(&mut self, device: &wgpu::Device) {
        let _ = self
            .outline_mask_pipeline
            .get_or_init(|| OutlineMaskPipeline::new(device));
        if self.attachments.outline.is_some() {
            return;
        }
        let (w, h) = (self.hdr_target.width(), self.hdr_target.height());
        let (outline_mask_tex, outline_mask_view) =
            create_2d_attachment(device, "relic-outline-mask", w, h, OUTLINE_MASK_FORMAT);
        let (outline_depth_tex, outline_depth_view) =
            create_2d_attachment(device, "relic-outline-depth", w, h, DEPTH_FORMAT);
        let _ = self.active_outline_pipelines_mut(device);
        let outline_bgl = if self.hdr_target.samples() > 1 {
            &self
                .outline_msaa
                .as_ref()
                .unwrap_or_else(|| unreachable!())
                .bgl
        } else {
            &self
                .outline_1x
                .as_ref()
                .unwrap_or_else(|| unreachable!())
                .bgl
        };
        let hdr_depth = self
            .hdr_target
            .depth_view()
            .unwrap_or_else(|| unreachable!());
        let outline_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-outline-overlay-bg"),
            layout: outline_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.outline_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(hdr_depth),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&outline_mask_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&outline_depth_view),
                },
            ],
        });
        self.attachments.outline = Some(OutlineAttachments {
            width: w,
            height: h,
            _outline_mask_tex: outline_mask_tex,
            outline_mask_view,
            _outline_depth_tex: outline_depth_tex,
            outline_depth_view,
            outline_bg,
        });
    }

    /// Draws the outline ring over `dst_view` from the stamped mask.
    pub(super) fn encode_outline_overlay(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        dst_view: &wgpu::TextureView,
        dst_format: wgpu::TextureFormat,
    ) {
        let outline_u = OutlineOverlayUniforms {
            color_occluded: [
                self.config.outline.color[0].max(0.0),
                self.config.outline.color[1].max(0.0),
                self.config.outline.color[2].max(0.0),
                self.config.outline.occluded_opacity.clamp(0.0, 1.0),
            ],
            params: [
                self.hdr_target.width().max(1) as f32,
                self.hdr_target.height().max(1) as f32,
                self.config.outline.thickness_px.clamp(0.5, 8.0),
                0.0,
            ],
        };
        queue.write_buffer(&self.outline_uniform_buf, 0, bytemuck::bytes_of(&outline_u));

        self.active_outline_pipelines_mut(device)
            .ensure_format(device, dst_format);
        let outline_pipeline = if self.hdr_target.samples() > 1 {
            self.outline_msaa
                .as_ref()
                .and_then(|p| p.pipelines.get(&dst_format))
        } else {
            self.outline_1x
                .as_ref()
                .and_then(|p| p.pipelines.get(&dst_format))
        };
        if let (Some(outline_pipeline), Some(outline_att)) =
            (outline_pipeline, &self.attachments.outline)
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("relic-outline-overlay-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: dst_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(outline_pipeline);
            pass.set_bind_group(0, &outline_att.outline_bg, &[]);
            pass.draw(0..3, 0..1);
        }
    }
}
