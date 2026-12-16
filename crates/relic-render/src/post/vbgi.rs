//! Visibility-Bitmask Screen-Space Indirect Lighting (VBGI — Therrien, Lévesque, Gilet 2023,
//! arXiv:2301.11376) stage for [`super::EffectComposer`]:
//!
//! 1. View-space normal reconstruction prepass (`Rgba8Unorm`),
//! 2. 32-bit visibility-bitmask raymarch (`Rgba16Float` `rgb = 1-bounce GI`, `a = thin-geometry AO`)
//!    with 4-octant popcount bent-normal alignment,
//! 3. Separable 2-pass (`7 + 7`-tap) depth- and normal-aware cross-bilateral denoiser.
//!
//! Requires only [`wgpu::Features::empty()`] and [`wgpu::Limits::downlevel_defaults()`], runs at
//! native or half resolution ([`super::SsaoConfig::half_res`]), and allocates zero per-frame GPU
//! resources.

use bytemuck::{Pod, Zeroable};
use relic_core::Camera;

use super::shaders::{
    FULLSCREEN_VS_WGSL, SSAO_DEPTH_1X_DECL, SSAO_DEPTH_MSAA_DECL, VBGI_GI_FORMAT, VBGI_NORM_FORMAT,
    VBGI_NORMALS_BODY_WGSL, vbgi_blur_wgsl, vbgi_raymarch_wgsl, vbgi_temporal_wgsl,
};
use super::stage::{
    buffer_entry, depth_entry, sampler_bind, sampler_entry, uniform_buffer, view_entry,
};
use super::taa::is_camera_cut;
use super::{EffectComposer, create_2d_attachment, create_fullscreen_pipeline};
use crate::context::uniform_entry;
use crate::texture::sampled_texture_entry;

/// Bytes per VBGI texel: `Rgba16Float` view-space normal + linear view-space depth (`8` B),
/// `Rgba16Float` raw / vertical-blurred GI + AO (`8` B), and `Rgba16Float` horizontal-blur
/// intermediate (`8` B).
pub(super) const VBGI_BYTES_PER_TEXEL: u64 = 24;

/// Additional bytes per VBGI texel when temporal accumulation is enabled: `Rgba16Float` history
/// GI (`8` B) and `Rgba16Float` history normal + depth metadata (`8` B).
pub(super) const VBGI_TEMPORAL_EXTRA_BYTES_PER_TEXEL: u64 = 16;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(super) struct VbgiUniforms {
    pub(super) proj: [[f32; 4]; 4],
    pub(super) inv_proj: [[f32; 4]; 4],
    pub(super) prev_proj: [[f32; 4]; 4],
    pub(super) cur_to_prev_view: [[f32; 4]; 4],
    /// `[hdr_w, hdr_h, 1.0 / hdr_w, 1.0 / hdr_h]`.
    pub(super) viewport: [f32; 4],
    /// `[radius, bias, ao_intensity, res_divisor]`.
    pub(super) params: [f32; 4],
    /// `[gi_intensity, gi_thickness, ao_w, ao_h]`.
    pub(super) params2: [f32; 4],
    /// `[frame_index_f, reset_flag, blend_alpha, 0.0]`.
    pub(super) temporal: [f32; 4],
    /// `[prev_inv_proj[2].z, prev_inv_proj[3].z, prev_inv_proj[2].w, prev_inv_proj[3].w]`.
    pub(super) prev_depth_proj: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<VbgiUniforms>() == 336);
const _: () = assert!(std::mem::size_of::<VbgiUniforms>().is_multiple_of(16));

#[derive(Debug)]
pub(super) struct VbgiPipelines {
    pub(super) normals_bgl: wgpu::BindGroupLayout,
    pub(super) raymarch_bgl: wgpu::BindGroupLayout,
    pub(super) blur_bgl: wgpu::BindGroupLayout,
    pub(super) temporal_bgl: wgpu::BindGroupLayout,
    pub(super) normals_pipeline: wgpu::RenderPipeline,
    pub(super) raymarch_pipeline: wgpu::RenderPipeline,
    pub(super) blur_h_pipeline: wgpu::RenderPipeline,
    pub(super) blur_v_pipeline: wgpu::RenderPipeline,
    pub(super) temporal_pipeline: wgpu::RenderPipeline,
}

impl VbgiPipelines {
    pub(super) fn new(device: &wgpu::Device, multisampled: bool) -> Self {
        let depth_decl = if multisampled {
            SSAO_DEPTH_MSAA_DECL
        } else {
            SSAO_DEPTH_1X_DECL
        };
        let normals_src = format!("{FULLSCREEN_VS_WGSL}\n{depth_decl}\n{VBGI_NORMALS_BODY_WGSL}");
        let raymarch_src = format!(
            "{FULLSCREEN_VS_WGSL}\n{depth_decl}\n{}",
            vbgi_raymarch_wgsl()
        );
        let blur_src = format!("{FULLSCREEN_VS_WGSL}\n{}", vbgi_blur_wgsl());
        let temporal_src = format!(
            "{FULLSCREEN_VS_WGSL}\n{depth_decl}\n{}",
            vbgi_temporal_wgsl()
        );

        let normals_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-vbgi-normals-shader"),
            source: wgpu::ShaderSource::Wgsl(normals_src.into()),
        });
        let raymarch_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-vbgi-raymarch-shader"),
            source: wgpu::ShaderSource::Wgsl(raymarch_src.into()),
        });
        let blur_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-vbgi-blur-shader"),
            source: wgpu::ShaderSource::Wgsl(blur_src.into()),
        });
        let temporal_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-vbgi-temporal-shader"),
            source: wgpu::ShaderSource::Wgsl(temporal_src.into()),
        });

        let normals_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-vbgi-normals-bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::FRAGMENT),
                depth_entry(1, multisampled),
            ],
        });
        let raymarch_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-vbgi-raymarch-bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::FRAGMENT),
                depth_entry(1, multisampled),
                sampled_texture_entry(2),
                sampled_texture_entry(3),
                sampler_entry(4),
            ],
        });
        let blur_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-vbgi-blur-bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::FRAGMENT),
                sampled_texture_entry(1),
                sampled_texture_entry(2),
            ],
        });
        let temporal_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-vbgi-temporal-bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::FRAGMENT),
                depth_entry(1, multisampled),
                sampled_texture_entry(2),
                sampled_texture_entry(3),
                sampled_texture_entry(4),
                sampled_texture_entry(5),
                sampler_entry(6),
            ],
        });

        let normals_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-vbgi-normals-pl"),
            bind_group_layouts: &[Some(&normals_bgl)],
            immediate_size: 0,
        });
        let raymarch_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-vbgi-raymarch-pl"),
            bind_group_layouts: &[Some(&raymarch_bgl)],
            immediate_size: 0,
        });
        let blur_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-vbgi-blur-pl"),
            bind_group_layouts: &[Some(&blur_bgl)],
            immediate_size: 0,
        });
        let temporal_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-vbgi-temporal-pl"),
            bind_group_layouts: &[Some(&temporal_bgl)],
            immediate_size: 0,
        });

        let normals_pipeline = create_fullscreen_pipeline(
            device,
            "relic-vbgi-normals-pipeline",
            &normals_pl,
            &normals_shader,
            "fs_vbgi_normals",
            VBGI_NORM_FORMAT,
            None,
        );
        let raymarch_pipeline = create_fullscreen_pipeline(
            device,
            "relic-vbgi-raymarch-pipeline",
            &raymarch_pl,
            &raymarch_shader,
            "fs_vbgi_raymarch",
            VBGI_GI_FORMAT,
            None,
        );
        let blur_h_pipeline = create_fullscreen_pipeline(
            device,
            "relic-vbgi-blur-h-pipeline",
            &blur_pl,
            &blur_shader,
            "fs_vbgi_blur_h",
            VBGI_GI_FORMAT,
            None,
        );
        let blur_v_pipeline = create_fullscreen_pipeline(
            device,
            "relic-vbgi-blur-v-pipeline",
            &blur_pl,
            &blur_shader,
            "fs_vbgi_blur_v",
            VBGI_GI_FORMAT,
            None,
        );
        let temporal_pipeline = create_fullscreen_pipeline(
            device,
            "relic-vbgi-temporal-pipeline",
            &temporal_pl,
            &temporal_shader,
            "fs_vbgi_temporal",
            VBGI_GI_FORMAT,
            None,
        );

        Self {
            normals_bgl,
            raymarch_bgl,
            blur_bgl,
            temporal_bgl,
            normals_pipeline,
            raymarch_pipeline,
            blur_h_pipeline,
            blur_v_pipeline,
            temporal_pipeline,
        }
    }
}

fn create_vbgi_attachment(
    device: &wgpu::Device,
    label: &str,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
    extra: wgpu::TextureUsages,
) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | extra,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor {
        label: Some(label),
        ..Default::default()
    });
    (tex, view)
}

#[derive(Debug)]
pub(super) struct VbgiTemporalState {
    pub(super) history_gi_tex: wgpu::Texture,
    pub(super) history_meta_tex: wgpu::Texture,
    pub(super) temporal_bg: wgpu::BindGroup,
    pub(super) prev_camera: Option<Camera>,
    pub(super) frame_index: u32,
}

#[derive(Debug)]
pub(super) struct VbgiAttachments {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) res_divisor: u32,
    pub(super) ubo: wgpu::Buffer,
    pub(super) norm_tex: wgpu::Texture,
    pub(super) norm_view: wgpu::TextureView,
    pub(super) gi_tex: wgpu::Texture,
    pub(super) gi_view: wgpu::TextureView,
    pub(super) _temp_tex: wgpu::Texture,
    pub(super) temp_view: wgpu::TextureView,
    pub(super) normals_bg: wgpu::BindGroup,
    pub(super) raymarch_bg: wgpu::BindGroup,
    pub(super) blur_h_bg: wgpu::BindGroup,
    pub(super) blur_v_bg: wgpu::BindGroup,
    pub(super) temporal: Option<VbgiTemporalState>,
}

impl EffectComposer {
    #[inline]
    pub(super) fn active_vbgi_pipelines(&self, device: &wgpu::Device) -> &VbgiPipelines {
        if self.hdr_target.samples() > 1 {
            self.vbgi_msaa
                .get_or_init(|| VbgiPipelines::new(device, true))
        } else {
            self.vbgi_1x
                .get_or_init(|| VbgiPipelines::new(device, false))
        }
    }

    pub(super) fn ensure_vbgi_attachments(&mut self, device: &wgpu::Device) {
        let res_divisor = self.config.ssao.resolution_divisor();
        let temporal = self.config.ssao.temporal;
        if self
            .attachments
            .vbgi
            .as_ref()
            .is_some_and(|v| v.res_divisor == res_divisor && v.temporal.is_some() == temporal)
        {
            return;
        }
        // Release classic SSAO attachments when switching to VBGI so only one set is resident.
        self.attachments.ssao = None;

        let (w, h) = (self.hdr_target.width(), self.hdr_target.height());
        let (ao_w, ao_h) = (
            w.div_ceil(res_divisor).max(1),
            h.div_ceil(res_divisor).max(1),
        );
        let hdr_depth = self
            .hdr_target
            .depth_view()
            .unwrap_or_else(|| unreachable!());
        let hdr_resolve = self.hdr_target.resolve_view();

        let ubo = uniform_buffer::<VbgiUniforms>(device, "relic-vbgi-ub");
        let copy_src = if temporal {
            wgpu::TextureUsages::COPY_SRC
        } else {
            wgpu::TextureUsages::empty()
        };
        let (norm_tex, norm_view) = create_vbgi_attachment(
            device,
            "relic-vbgi-normals",
            ao_w,
            ao_h,
            VBGI_NORM_FORMAT,
            copy_src,
        );
        let (gi_tex, gi_view) = create_vbgi_attachment(
            device,
            "relic-vbgi-gi",
            ao_w,
            ao_h,
            VBGI_GI_FORMAT,
            copy_src,
        );
        let (temp_tex, temp_view) =
            create_2d_attachment(device, "relic-vbgi-blur-h", ao_w, ao_h, VBGI_GI_FORMAT);

        let pipes = self.active_vbgi_pipelines(device);
        let normals_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-vbgi-normals-bg"),
            layout: &pipes.normals_bgl,
            entries: &[buffer_entry(0, &ubo), view_entry(1, hdr_depth)],
        });
        let raymarch_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-vbgi-raymarch-bg"),
            layout: &pipes.raymarch_bgl,
            entries: &[
                buffer_entry(0, &ubo),
                view_entry(1, hdr_depth),
                view_entry(2, &norm_view),
                view_entry(3, hdr_resolve),
                sampler_bind(4, &self.linear_sampler),
            ],
        });
        // When temporal is enabled: raymarch -> temp_view, blur_h(temp_view) -> gi_view,
        // blur_v(gi_view) -> temp_view, temporal(temp_view) -> gi_view.
        let (blur_h_src, blur_v_src) = if temporal {
            (&temp_view, &gi_view)
        } else {
            (&gi_view, &temp_view)
        };
        let blur_h_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-vbgi-blur-h-bg"),
            layout: &pipes.blur_bgl,
            entries: &[
                buffer_entry(0, &ubo),
                view_entry(1, &norm_view),
                view_entry(2, blur_h_src),
            ],
        });
        let blur_v_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-vbgi-blur-v-bg"),
            layout: &pipes.blur_bgl,
            entries: &[
                buffer_entry(0, &ubo),
                view_entry(1, &norm_view),
                view_entry(2, blur_v_src),
            ],
        });
        let temporal_state = if temporal {
            let (history_gi_tex, history_gi_view) = create_vbgi_attachment(
                device,
                "relic-vbgi-history-gi",
                ao_w,
                ao_h,
                VBGI_GI_FORMAT,
                wgpu::TextureUsages::COPY_DST,
            );
            let (history_meta_tex, history_meta_view) = create_vbgi_attachment(
                device,
                "relic-vbgi-history-meta",
                ao_w,
                ao_h,
                VBGI_NORM_FORMAT,
                wgpu::TextureUsages::COPY_DST,
            );
            let temporal_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("relic-vbgi-temporal-bg"),
                layout: &pipes.temporal_bgl,
                entries: &[
                    buffer_entry(0, &ubo),
                    view_entry(1, hdr_depth),
                    view_entry(2, &norm_view),
                    view_entry(3, &temp_view),
                    view_entry(4, &history_gi_view),
                    view_entry(5, &history_meta_view),
                    sampler_bind(6, &self.linear_sampler),
                ],
            });
            Some(VbgiTemporalState {
                history_gi_tex,
                history_meta_tex,
                temporal_bg,
                prev_camera: None,
                frame_index: 0,
            })
        } else {
            None
        };

        self.attachments.vbgi = Some(VbgiAttachments {
            width: ao_w,
            height: ao_h,
            res_divisor,
            ubo,
            norm_tex,
            norm_view,
            gi_tex,
            gi_view,
            _temp_tex: temp_tex,
            temp_view,
            normals_bg,
            raymarch_bg,
            blur_h_bg,
            blur_v_bg,
            temporal: temporal_state,
        });
        self.attachments.composite_bg_dirty = true;
    }

    pub(super) fn encode_vbgi(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        belt: Option<&mut wgpu::util::StagingBelt>,
        camera: &Camera,
        hdr_w: f32,
        hdr_h: f32,
    ) {
        let Some(vbgi_att) = &mut self.attachments.vbgi else {
            return;
        };
        let proj = camera.proj_matrix();
        let inv_proj = proj.inverse();
        let (prev_proj, prev_inv_proj, cur_to_prev_view, frame_f, reset) =
            if let Some(t) = &mut vbgi_att.temporal {
                let reset = t
                    .prev_camera
                    .as_ref()
                    .is_none_or(|prev| is_camera_cut(prev, camera));
                let (pp, pip, c2p) = if let Some(prev) = t.prev_camera.as_ref().filter(|_| !reset) {
                    let pp = prev.proj_matrix();
                    let pip = pp.inverse();
                    let cur_v = camera.view_matrix().as_dmat4();
                    let prev_v = prev.view_matrix().as_dmat4();
                    (pp, pip, (prev_v * cur_v.inverse()).as_mat4())
                } else {
                    (proj, inv_proj, glam::Mat4::IDENTITY)
                };
                let frame_f = (t.frame_index & 63) as f32;
                t.frame_index = t.frame_index.wrapping_add(1);
                t.prev_camera = Some(*camera);
                (pp, pip, c2p, frame_f, reset)
            } else {
                (proj, inv_proj, glam::Mat4::IDENTITY, 0.0, true)
            };

        let ssao = &self.config.ssao;
        let vbgi_u = VbgiUniforms {
            proj: proj.to_cols_array_2d(),
            inv_proj: inv_proj.to_cols_array_2d(),
            prev_proj: prev_proj.to_cols_array_2d(),
            cur_to_prev_view: cur_to_prev_view.to_cols_array_2d(),
            viewport: [hdr_w, hdr_h, 1.0 / hdr_w, 1.0 / hdr_h],
            params: [
                ssao.radius.max(0.01),
                ssao.bias.max(0.0),
                ssao.intensity.max(0.0),
                vbgi_att.res_divisor as f32,
            ],
            params2: [
                ssao.gi_intensity.max(0.0),
                ssao.gi_thickness.max(0.005),
                vbgi_att.width as f32,
                vbgi_att.height as f32,
            ],
            temporal: [frame_f, if reset { 1.0 } else { 0.0 }, 0.15, 0.0],
            prev_depth_proj: [
                prev_inv_proj.z_axis.z,
                prev_inv_proj.w_axis.z,
                prev_inv_proj.z_axis.w,
                prev_inv_proj.w_axis.w,
            ],
        };
        crate::upload::write_buffer_maybe_belt(
            queue,
            encoder,
            belt,
            &vbgi_att.ubo,
            0,
            bytemuck::bytes_of(&vbgi_u),
        );

        let vbgi_att = self
            .attachments
            .vbgi
            .as_ref()
            .unwrap_or_else(|| unreachable!());
        let pipes = self.active_vbgi_pipelines(device);
        let clear_gi = wgpu::Color {
            r: 0.0,
            g: 0.0,
            b: 0.0,
            a: 1.0,
        };
        let temporal_on = vbgi_att.temporal.is_some();
        let (ray_dst, blur_h_dst, blur_v_dst) = if temporal_on {
            (&vbgi_att.temp_view, &vbgi_att.gi_view, &vbgi_att.temp_view)
        } else {
            (&vbgi_att.gi_view, &vbgi_att.temp_view, &vbgi_att.gi_view)
        };
        for (label, view, clear, pipeline, bg) in [
            (
                "relic-vbgi-normals-pass",
                &vbgi_att.norm_view,
                wgpu::Color::TRANSPARENT,
                &pipes.normals_pipeline,
                &vbgi_att.normals_bg,
            ),
            (
                "relic-vbgi-raymarch-pass",
                ray_dst,
                clear_gi,
                &pipes.raymarch_pipeline,
                &vbgi_att.raymarch_bg,
            ),
            (
                "relic-vbgi-blur-h-pass",
                blur_h_dst,
                clear_gi,
                &pipes.blur_h_pipeline,
                &vbgi_att.blur_h_bg,
            ),
            (
                "relic-vbgi-blur-v-pass",
                blur_v_dst,
                clear_gi,
                &pipes.blur_v_pipeline,
                &vbgi_att.blur_v_bg,
            ),
        ] {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some(label),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(clear),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: self.timestamps("vbgi"),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, bg, &[]);
            pass.draw(0..3, 0..1);
        }

        if let Some(t) = &vbgi_att.temporal {
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("relic-vbgi-temporal-pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &vbgi_att.gi_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(clear_gi),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: self.timestamps("vbgi"),
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(&pipes.temporal_pipeline);
                pass.set_bind_group(0, &t.temporal_bg, &[]);
                pass.draw(0..3, 0..1);
            }
            let copy_size = wgpu::Extent3d {
                width: vbgi_att.width.max(1),
                height: vbgi_att.height.max(1),
                depth_or_array_layers: 1,
            };
            encoder.copy_texture_to_texture(
                vbgi_att.gi_tex.as_image_copy(),
                t.history_gi_tex.as_image_copy(),
                copy_size,
            );
            encoder.copy_texture_to_texture(
                vbgi_att.norm_tex.as_image_copy(),
                t.history_meta_tex.as_image_copy(),
                copy_size,
            );
        }
    }
}

/// CPU mirror of `hemisphere_u` in `post/shaders/vbgi.rs` for unit testing visibility sectors.
#[cfg(test)]
fn hemisphere_u(dx: f32, dy: f32, positive_side: bool) -> f32 {
    if dy <= 0.0 {
        return if positive_side { 0.0 } else { 1.0 };
    }
    let len2 = dx * dx + dy * dy;
    if len2 <= 1e-12 {
        return 0.5;
    }
    let cos_theta = (dx / len2.sqrt()).clamp(-1.0, 1.0);
    (0.5 * (1.0 - cos_theta)).clamp(0.0, 1.0)
}

/// CPU mirror of `u_sector_bitmask` in `post/shaders/vbgi.rs`.
#[cfg(test)]
fn u_sector_bitmask(u_min: f32, u_max: f32) -> u32 {
    let b_start = (u_min * 32.0 + 0.5).floor().clamp(0.0, 32.0) as u32;
    let b_end = (u_max * 32.0 + 0.5).floor().clamp(0.0, 32.0) as u32;
    if b_end <= b_start {
        return 0;
    }
    let count = b_end - b_start;
    if count >= 32 {
        return u32::MAX;
    }
    ((1_u32 << count) - 1) << b_start
}

/// CPU mirror of the 4-octant popcount bent-normal slice integrator in `post/shaders/vbgi.rs`,
/// returning `(bent_s, bent_n)` in `(S_tangent, proj_n)`.
#[cfg(test)]
fn bent_normal_2d(ao_bitmask: u32) -> [f32; 2] {
    let open = !ao_bitmask;
    let q0 = (open & 0x0000_00ff).count_ones() as f32;
    let q1 = (open & 0x0000_ff00).count_ones() as f32;
    let q2 = (open & 0x00ff_0000).count_ones() as f32;
    let q3 = (open & 0xff00_0000).count_ones() as f32;
    [
        (0.75 * (q0 - q3) + 0.25 * (q1 - q2)) / 32.0,
        (0.62 * (q0 + q3) + 0.96 * (q1 + q2)) / 32.0,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sector_bitmask_handles_empty_partial_and_full_32_bit_spans_without_overflow() {
        assert_eq!(u_sector_bitmask(0.0, 0.0), 0);
        assert_eq!(u_sector_bitmask(0.6, 0.4), 0);
        assert_eq!(u_sector_bitmask(0.0, 1.0), u32::MAX);
        assert_eq!(u_sector_bitmask(0.0, 0.5).count_ones(), 16);
        assert_eq!(u_sector_bitmask(0.5, 1.0).count_ones(), 16);
        assert_eq!(u_sector_bitmask(0.0, 0.5) & u_sector_bitmask(0.5, 1.0), 0);
        assert_eq!(
            u_sector_bitmask(0.0, 0.5) | u_sector_bitmask(0.5, 1.0),
            u32::MAX
        );
    }

    #[test]
    fn thin_thickness_occludes_far_fewer_bits_than_thick_occluder_and_allows_bounce_behind() {
        // Receiver at origin facing camera (+Y = proj_n, +X = S_tangent); view_dir = +Y.
        // Thin railing at (dx = 0.35, dy = 0.90) in front of receiver.
        let (dx_f, dy_f) = (0.35_f32, 0.90_f32);
        let u_f = hemisphere_u(dx_f, dy_f, true);

        // Thin `gi_thickness = 0.25` keeps back of railing at `dy_b = 0.65` above receiver plane.
        let u_b_thin = hemisphere_u(dx_f, dy_f - 0.25, true);
        let mask_thin = u_sector_bitmask(u_b_thin.min(u_f), u_b_thin.max(u_f));

        // Thick `gi_thickness = 2.0` extends below receiver horizon (`dy_b = -1.10 <= 0 -> u = 0`).
        let u_b_thick = hemisphere_u(dx_f, dy_f - 2.0, true);
        let mask_thick = u_sector_bitmask(u_b_thick.min(u_f), u_b_thick.max(u_f));

        assert!(
            mask_thin.count_ones() + 6 < mask_thick.count_ones(),
            "thin railing must occlude far fewer sectors ({}) than thick wall ({})",
            mask_thin.count_ones(),
            mask_thick.count_ones()
        );

        // A lit wall behind the thin railing (`u in [0.0, 0.20]`) remains unoccluded (`new_bits > 0`).
        let wall_behind = u_sector_bitmask(0.0, 0.20);
        assert!(
            (wall_behind & !mask_thin).count_ones() >= 5,
            "sectors behind thin railing must stay open for GI bounce"
        );
        assert_eq!(
            (wall_behind & !mask_thick).count_ones(),
            0,
            "thick blocker occludes all sectors down to the horizon"
        );
    }

    #[test]
    fn bent_normal_stays_centered_when_open_and_tilts_away_from_occluded_half() {
        let open = bent_normal_2d(0);
        assert!(open[0].abs() < 1e-6 && open[1] > 0.75);

        // Occlude the `-S_tangent` half (bits 16..31): bent normal must tilt toward `+S_tangent`.
        let blocked_neg = bent_normal_2d(0xffff_0000);
        assert!(
            blocked_neg[0] > 0.20 && blocked_neg[1] > 0.30,
            "bent normal must tilt away from -S_tangent wall: {blocked_neg:?}"
        );

        // Occlude the `+S_tangent` half (bits 0..15): bent normal must tilt toward `-S_tangent`.
        let blocked_pos = bent_normal_2d(0x0000_ffff);
        assert!(
            blocked_pos[0] < -0.20 && (blocked_pos[0] + blocked_neg[0]).abs() < 1e-6,
            "bent normal tilt must be symmetric: {blocked_pos:?}"
        );
    }

    #[test]
    fn bitmask_gi_integrator_bounces_red_wall_onto_neutral_floor_and_shadows_hidden_emitters() {
        // Slice along `+Z` (`S_tangent = +X` toward wall at `x = +0.5`, `proj_n = +Y` floor normal).
        // Step 1: bright red wall (`[2.0, 0.04, 0.04]`) spanning `dx = 0.5`, `dy = 0.0..0.9`.
        // Step 2: bright blue wall (`[0.02, 0.1, 3.0]`) hidden directly behind the red wall.
        let mut gi_bitmask = 0_u32;
        let mut gi_rgb = [0.0_f32; 3];

        for (dx, dy_f, thickness, emitter_hdr) in [
            (0.5_f32, 0.9_f32, 1.2_f32, [2.0_f32, 0.04, 0.04]),
            (1.1_f32, 1.4_f32, 1.8_f32, [0.02_f32, 0.10, 3.00]),
        ] {
            let u_f = hemisphere_u(dx, dy_f, true);
            let u_b = hemisphere_u(dx, dy_f - thickness, true);
            let mask = u_sector_bitmask(u_f.min(u_b), u_f.max(u_b));
            let new_bits = mask & !gi_bitmask;
            let weight = (new_bits.count_ones() as f32) / 32.0;
            for c in 0..3 {
                gi_rgb[c] += emitter_hdr[c] * weight;
            }
            gi_bitmask |= mask;
        }

        // Red wall occupies 8/32 = 0.25 of the projected hemisphere (`0.25 * [2.0, 0.04, 0.04] =
        // [0.50, 0.01, 0.01]`), and completely shadows the hidden blue wall (`0` blue leakage!).
        assert!(
            (gi_rgb[0] - 0.50).abs() < 1e-5
                && (gi_rgb[1] - 0.01).abs() < 1e-5
                && (gi_rgb[2] - 0.01).abs() < 1e-5,
            "foreground red wall must dominate 1-bounce GI and completely shadow hidden blue wall: {gi_rgb:?}"
        );
    }
}
