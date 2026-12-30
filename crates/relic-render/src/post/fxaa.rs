//! FXAA 3.11 perceptual-luma anti-aliasing intermediate attachment and pipeline helpers for
//! [`super::EffectComposer`].

use bytemuck::{Pod, Zeroable};

use super::{
    EffectComposer, FXAA_INTERMEDIATE_FORMAT, create_2d_attachment,
    create_fullscreen_pipeline_cached,
};

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(super) struct FxaaUniforms {
    /// `[1.0 / width, 1.0 / height, width, height]`.
    pub(super) texel_size: [f32; 4],
}

#[derive(Debug)]
pub(super) struct FxaaAttachments {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) _fxaa_ldr_tex: wgpu::Texture,
    pub(super) fxaa_ldr_view: wgpu::TextureView,
    pub(super) fxaa_bg: wgpu::BindGroup,
}

impl EffectComposer {
    pub(super) fn ensure_fxaa_attachments(&mut self, device: &wgpu::Device) -> bool {
        let (w, h) = self.scene_color_size();
        if self
            .attachments
            .fxaa
            .as_ref()
            .is_some_and(|f| (f.width, f.height) == (w, h))
        {
            return false;
        }
        let (fxaa_ldr_tex, fxaa_ldr_view) =
            create_2d_attachment(device, "relic-fxaa-ldr", w, h, FXAA_INTERMEDIATE_FORMAT);
        let fxaa_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-fxaa-bg"),
            layout: &self.fxaa_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.fxaa_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&fxaa_ldr_view),
                },
            ],
        });
        self.attachments.fxaa = Some(FxaaAttachments {
            width: w,
            height: h,
            _fxaa_ldr_tex: fxaa_ldr_tex,
            fxaa_ldr_view,
            fxaa_bg,
        });
        true
    }

    pub(super) fn ensure_fxaa_pipeline(
        &mut self,
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
    ) {
        if self.fxaa_pipelines.contains_key(&format) {
            return;
        }
        let pipeline = create_fullscreen_pipeline_cached(
            device,
            "relic-fxaa-pipeline",
            &self.fxaa_pl,
            &self.fxaa_shader,
            "fs_fxaa",
            format,
            None,
            self.pipeline_cache.as_ref(),
        );
        self.fxaa_pipelines.insert(format, pipeline);
    }

    pub(super) fn encode_fxaa_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        aa_dst_view: &wgpu::TextureView,
        aa_dst_format: wgpu::TextureFormat,
    ) {
        let (Some(fxaa_pipeline), Some(fxaa_att)) = (
            self.fxaa_pipelines.get(&aa_dst_format),
            &self.attachments.fxaa,
        ) else {
            return;
        };
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("relic-fxaa-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: aa_dst_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: self.timestamps("fxaa"),
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(fxaa_pipeline);
        pass.set_bind_group(0, &fxaa_att.fxaa_bg, &[]);
        pass.draw(0..3, 0..1);
    }
}
