//! Depth-reconstructed SSAO stage (native or half-resolution) and 2-pass separable (`5 + 5`-tap)
//! bilateral blur for [`super::EffectComposer`].

use bytemuck::{Pod, Zeroable};
use relic_core::Camera;

use super::shaders::{
    AO_RAW_FORMAT, FULLSCREEN_VS_WGSL, SSAO_BLUR_BODY_WGSL, SSAO_BODY_WGSL, SSAO_DEPTH_1X_DECL,
    SSAO_DEPTH_MSAA_DECL,
};
use super::{AO_COLOR_FORMAT, EffectComposer, create_2d_attachment, create_fullscreen_pipeline};
use crate::context::uniform_entry;
use crate::texture::sampled_texture_entry;

/// Bytes per half-resolution SSAO texel: `Rgba8Unorm` raw AO + 24-bit depth (`4` B), `R8Unorm`
/// horizontal blur intermediate (`1` B), and `R8Unorm` vertical blur output (`1` B).
pub(super) const SSAO_BYTES_PER_TEXEL: u64 = 6;

/// Estimates diffuse surface albedo `[0.0..=0.85]` from linear HDR scene radiance for
/// [`multi_bounce_ao`], mirroring `estimate_hdr_albedo` in WGSL.
#[cfg(test)]
#[inline]
pub(crate) fn estimate_hdr_albedo(hdr: [f32; 3]) -> [f32; 3] {
    let r = hdr[0].max(0.0);
    let g = hdr[1].max(0.0);
    let b = hdr[2].max(0.0);
    let lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    let scale = 0.5 / (lum + 0.35).max(1e-4);
    [
        (r * scale).clamp(0.0, 0.85),
        (g * scale).clamp(0.0, 0.85),
        (b * scale).clamp(0.0, 0.85),
    ]
}

/// Jiménez et al. 2016 cubic multi-bounce ambient occlusion polynomial, returning per-channel
/// colored visibility `[0.0..=1.0]` from scalar `visibility` and estimated linear `albedo`.
#[cfg(test)]
#[inline]
pub(crate) fn multi_bounce_ao(visibility: f32, albedo: [f32; 3]) -> [f32; 3] {
    let v = if visibility.is_finite() {
        visibility.clamp(0.0, 1.0)
    } else {
        1.0
    };
    albedo.map(|alb| {
        let alb = if alb.is_finite() {
            alb.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let a = 2.0404 * alb - 0.3324;
        let b = -4.7951 * alb + 0.6417;
        let c = 2.7552 * alb + 0.6903;
        let bounced = ((v * a + b) * v + c) * v;
        bounced.max(v).clamp(0.0, 1.0)
    })
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(super) struct SsaoUniforms {
    pub(super) proj: [[f32; 4]; 4],
    pub(super) inv_proj: [[f32; 4]; 4],
    /// `[width, height, 1.0 / width, 1.0 / height]`.
    pub(super) viewport: [f32; 4],
    /// `[radius, bias, intensity, half_res_flag]`.
    pub(super) params: [f32; 4],
}

#[derive(Debug)]
pub(super) struct SsaoPipelines {
    pub(super) ssao_bgl: wgpu::BindGroupLayout,
    pub(super) blur_bgl: wgpu::BindGroupLayout,
    pub(super) ssao_pipeline: wgpu::RenderPipeline,
    pub(super) blur_h_pipeline: wgpu::RenderPipeline,
    pub(super) blur_v_pipeline: wgpu::RenderPipeline,
}

impl SsaoPipelines {
    pub(super) fn new(device: &wgpu::Device, multisampled: bool) -> Self {
        let depth_decl = if multisampled {
            SSAO_DEPTH_MSAA_DECL
        } else {
            SSAO_DEPTH_1X_DECL
        };
        let ssao_src = format!("{FULLSCREEN_VS_WGSL}\n{depth_decl}\n{SSAO_BODY_WGSL}");
        let blur_src = format!("{FULLSCREEN_VS_WGSL}\n{SSAO_BLUR_BODY_WGSL}");

        let ssao_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-ssao-shader"),
            source: wgpu::ShaderSource::Wgsl(ssao_src.into()),
        });
        let blur_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-ssao-blur-shader"),
            source: wgpu::ShaderSource::Wgsl(blur_src.into()),
        });

        let depth_entry = wgpu::BindGroupLayoutEntry {
            binding: 1,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Depth,
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled,
            },
            count: None,
        };

        let ssao_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-ssao-bgl"),
            entries: &[uniform_entry(0, wgpu::ShaderStages::FRAGMENT), depth_entry],
        });
        let blur_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-ssao-blur-bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::FRAGMENT),
                sampled_texture_entry(1),
                sampled_texture_entry(2),
            ],
        });

        let ssao_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-ssao-pl"),
            bind_group_layouts: &[Some(&ssao_bgl)],
            immediate_size: 0,
        });
        let blur_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-ssao-blur-pl"),
            bind_group_layouts: &[Some(&blur_bgl)],
            immediate_size: 0,
        });

        let ssao_pipeline = create_fullscreen_pipeline(
            device,
            "relic-ssao-pipeline",
            &ssao_pl,
            &ssao_shader,
            "fs_ssao",
            AO_RAW_FORMAT,
            None,
        );
        let blur_h_pipeline = create_fullscreen_pipeline(
            device,
            "relic-ssao-blur-h-pipeline",
            &blur_pl,
            &blur_shader,
            "fs_ssao_blur_h",
            AO_COLOR_FORMAT,
            None,
        );
        let blur_v_pipeline = create_fullscreen_pipeline(
            device,
            "relic-ssao-blur-v-pipeline",
            &blur_pl,
            &blur_shader,
            "fs_ssao_blur_v",
            AO_COLOR_FORMAT,
            None,
        );

        Self {
            ssao_bgl,
            blur_bgl,
            ssao_pipeline,
            blur_h_pipeline,
            blur_v_pipeline,
        }
    }
}

#[derive(Debug)]
pub(super) struct SsaoAttachments {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) half_res: bool,
    pub(super) _ao_raw_tex: wgpu::Texture,
    pub(super) ao_raw_view: wgpu::TextureView,
    pub(super) _ao_temp_tex: wgpu::Texture,
    pub(super) ao_temp_view: wgpu::TextureView,
    pub(super) _ao_blur_tex: wgpu::Texture,
    pub(super) ao_blur_view: wgpu::TextureView,
    pub(super) ssao_bg: wgpu::BindGroup,
    pub(super) ssao_blur_h_bg: wgpu::BindGroup,
    pub(super) ssao_blur_v_bg: wgpu::BindGroup,
}

impl EffectComposer {
    #[inline]
    pub(super) fn active_ssao_pipelines(&self, device: &wgpu::Device) -> &SsaoPipelines {
        if self.hdr_target.samples() > 1 {
            self.ssao_msaa
                .get_or_init(|| SsaoPipelines::new(device, true))
        } else {
            self.ssao_1x
                .get_or_init(|| SsaoPipelines::new(device, false))
        }
    }

    pub(super) fn ensure_ssao_attachments(&mut self, device: &wgpu::Device) {
        let half_res = self.config.ssao.half_res;
        if self
            .attachments
            .ssao
            .as_ref()
            .is_some_and(|s| s.half_res == half_res)
        {
            return;
        }
        // Release VBGI attachments when switching back to classic SSAO.
        self.attachments.vbgi = None;
        let (w, h) = (self.hdr_target.width(), self.hdr_target.height());
        let (ao_w, ao_h) = if half_res {
            (w.div_ceil(2).max(1), h.div_ceil(2).max(1))
        } else {
            (w.max(1), h.max(1))
        };
        let hdr_depth = self
            .hdr_target
            .depth_view()
            .unwrap_or_else(|| unreachable!());
        let (ao_raw_tex, ao_raw_view) =
            create_2d_attachment(device, "relic-ssao-raw", ao_w, ao_h, AO_RAW_FORMAT);
        let (ao_temp_tex, ao_temp_view) =
            create_2d_attachment(device, "relic-ssao-blur-h", ao_w, ao_h, AO_COLOR_FORMAT);
        let (ao_blur_tex, ao_blur_view) =
            create_2d_attachment(device, "relic-ssao-blur", ao_w, ao_h, AO_COLOR_FORMAT);
        let ssao_pipes = self.active_ssao_pipelines(device);
        let ssao_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-ssao-bg"),
            layout: &ssao_pipes.ssao_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.ssao_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(hdr_depth),
                },
            ],
        });
        let ssao_blur_h_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-ssao-blur-h-bg"),
            layout: &ssao_pipes.blur_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.ssao_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&ao_raw_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&ao_raw_view),
                },
            ],
        });
        let ssao_blur_v_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-ssao-blur-v-bg"),
            layout: &ssao_pipes.blur_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.ssao_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&ao_raw_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&ao_temp_view),
                },
            ],
        });
        self.attachments.ssao = Some(SsaoAttachments {
            width: ao_w,
            height: ao_h,
            half_res,
            _ao_raw_tex: ao_raw_tex,
            ao_raw_view,
            _ao_temp_tex: ao_temp_tex,
            ao_temp_view,
            _ao_blur_tex: ao_blur_tex,
            ao_blur_view,
            ssao_bg,
            ssao_blur_h_bg,
            ssao_blur_v_bg,
        });
        self.attachments.composite_bg_dirty = true;
    }

    pub(super) fn encode_ssao(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        camera: &Camera,
        hdr_w: f32,
        hdr_h: f32,
    ) {
        let Some(ssao_att) = &self.attachments.ssao else {
            return;
        };
        let proj = camera.proj_matrix();
        let inv_proj = proj.inverse();
        let ssao_u = SsaoUniforms {
            proj: proj.to_cols_array_2d(),
            inv_proj: inv_proj.to_cols_array_2d(),
            viewport: [hdr_w, hdr_h, 1.0 / hdr_w, 1.0 / hdr_h],
            params: [
                self.config.ssao.radius.max(0.01),
                self.config.ssao.bias.max(0.0),
                self.config.ssao.intensity.max(0.0),
                if ssao_att.half_res { 1.0 } else { 0.0 },
            ],
        };
        queue.write_buffer(&self.ssao_uniform_buf, 0, bytemuck::bytes_of(&ssao_u));

        let ssao_pipes = self.active_ssao_pipelines(device);
        for (label, view, pipeline, bg) in [
            (
                "relic-ssao-pass",
                &ssao_att.ao_raw_view,
                &ssao_pipes.ssao_pipeline,
                &ssao_att.ssao_bg,
            ),
            (
                "relic-ssao-blur-h-pass",
                &ssao_att.ao_temp_view,
                &ssao_pipes.blur_h_pipeline,
                &ssao_att.ssao_blur_h_bg,
            ),
            (
                "relic-ssao-blur-v-pass",
                &ssao_att.ao_blur_view,
                &ssao_pipes.blur_v_pipeline,
                &ssao_att.ssao_blur_v_bg,
            ),
        ] {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some(label),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::WHITE),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: self.timestamps("ssao"),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, bg, &[]);
            pass.draw(0..3, 0..1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{estimate_hdr_albedo, multi_bounce_ao};

    #[test]
    fn multi_bounce_ao_preserves_endpoints_and_boosts_warm_chroma_over_greyscale() {
        let terracotta = estimate_hdr_albedo([0.75, 0.16, 0.05]);
        assert!(terracotta[0] > terracotta[1] && terracotta[1] > terracotta[2]);
        assert_eq!(multi_bounce_ao(0.0, terracotta), [0.0, 0.0, 0.0]);
        assert_eq!(multi_bounce_ao(1.0, terracotta), [1.0, 1.0, 1.0]);
        assert_eq!(multi_bounce_ao(0.4, [0.0, 0.0, 0.0]), [0.4, 0.4, 0.4]);

        let bounced = multi_bounce_ao(0.4, terracotta);
        assert!(
            bounced[0] > 0.52 && bounced[0] > bounced[1] && bounced[1] >= bounced[2],
            "warm surface must bounce more red than green/blue in crevices: {bounced:?}"
        );
    }
}
