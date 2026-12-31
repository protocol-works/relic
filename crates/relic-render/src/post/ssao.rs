//! Depth-reconstructed SSAO stage (native or half-resolution) and 2-pass separable (`5 + 5`-tap)
//! bilateral blur for [`super::EffectComposer`].

use bytemuck::{Pod, Zeroable};
use relic_core::Camera;

use super::shaders::{
    AO_BENT_BLUR_FORMAT, AO_RAW_FORMAT, BENT_RAW_FORMAT, SSAO_BLUR_BODY_F16_WGSL,
    SSAO_BLUR_BODY_WGSL, SSAO_BODY_F16_WGSL, SSAO_BODY_WGSL, SSAO_DEPTH_DOWN_BODY_WGSL,
    SSAO_DEPTH_MIP0_BODY_WGSL, SSAO_DEPTH_PYR_FORMAT, SSAO_TEMPORAL_BODY_F16_WGSL,
    SSAO_TEMPORAL_BODY_WGSL,
};
use super::ssao_bent::SsaoBentPipelines;
use super::stage::{
    buffer_entry, depth_entry, fullscreen_pass, fullscreen_pipeline_cached, fullscreen_shader,
    fullscreen_shader_maybe_f16, sampler_bind, sampler_entry, view_entry,
};
use super::taa::is_camera_cut;
use super::{AO_COLOR_FORMAT, EffectComposer, create_2d_attachment};
use crate::context::uniform_entry;
use crate::texture::sampled_texture_entry;

/// Bytes per SSAO texel: `Rgba8Unorm` raw AO + 24-bit depth (`4` B), `R8Unorm`
/// horizontal blur intermediate (`1` B), and `R8Unorm` vertical blur output (`1` B).
pub(super) const SSAO_BYTES_PER_TEXEL: u64 = 6;

/// Additional bytes per SSAO texel when temporal accumulation is enabled: `R8Unorm` history AO
/// (`1` B) and `Rgba8Unorm` history depth (`4` B).
pub(super) const SSAO_TEMPORAL_EXTRA_BYTES_PER_TEXEL: u64 = 5;

/// Maximum mip count of the half-resolution linear view-Z pyramid read by wide SSAO taps.
const SSAO_MAX_DEPTH_MIPS: u32 = 4;

/// Mip-0 dimensions and total mip count (`1..=4`) of the half-resolution linear view-Z pyramid
/// paired with an `(ao_w, ao_h)` SSAO attachment set.
#[inline]
pub(crate) fn ssao_depth_pyramid_mips(ao_w: u32, ao_h: u32) -> (u32, u32, u32) {
    let w0 = ao_w.div_ceil(2).max(1);
    let h0 = ao_h.div_ceil(2).max(1);
    let mips = (1 + w0.max(h0).ilog2()).min(SSAO_MAX_DEPTH_MIPS);
    (w0, h0, mips)
}

/// Exact GPU byte footprint of the `R32Float` linear view-Z mip pyramid paired with `(ao_w, ao_h)`.
#[inline]
pub(crate) fn ssao_depth_pyramid_bytes(ao_w: u32, ao_h: u32) -> u64 {
    let (w0, h0, mips) = ssao_depth_pyramid_mips(ao_w, ao_h);
    let mut bytes = 0_u64;
    for level in 0..mips {
        let mw = (w0 >> level).max(1);
        let mh = (h0 >> level).max(1);
        bytes += u64::from(mw) * u64::from(mh) * 4;
    }
    bytes
}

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
    pub(super) prev_proj: [[f32; 4]; 4],
    pub(super) cur_to_prev_view: [[f32; 4]; 4],
    /// `[width, height, 1.0 / width, 1.0 / height]`.
    pub(super) viewport: [f32; 4],
    /// `[radius, bias, intensity, res_divisor]`.
    pub(super) params: [f32; 4],
    /// `[ao_w, ao_h, 1.0 / ao_w, 1.0 / ao_h]`.
    pub(super) ao_dims: [f32; 4],
    /// `[frame_index_f, reset_flag, blend_alpha, 0.0]`.
    pub(super) temporal: [f32; 4],
    /// `[prev_inv_proj[2].z, prev_inv_proj[3].z, prev_inv_proj[2].w, prev_inv_proj[3].w]`.
    pub(super) prev_depth_proj: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<SsaoUniforms>() == 336);
const _: () = assert!(std::mem::size_of::<SsaoUniforms>().is_multiple_of(16));

#[derive(Debug)]
pub(super) struct SsaoPipelines {
    pub(super) depth_mip0_bgl: wgpu::BindGroupLayout,
    pub(super) depth_down_bgl: wgpu::BindGroupLayout,
    pub(super) ssao_bgl: wgpu::BindGroupLayout,
    pub(super) blur_bgl: wgpu::BindGroupLayout,
    pub(super) temporal_bgl: wgpu::BindGroupLayout,
    pub(super) depth_mip0_pipeline: wgpu::RenderPipeline,
    pub(super) depth_down_pipeline: wgpu::RenderPipeline,
    pub(super) ssao_pipeline: wgpu::RenderPipeline,
    pub(super) blur_h_pipeline: wgpu::RenderPipeline,
    pub(super) blur_v_pipeline: wgpu::RenderPipeline,
    pub(super) temporal_pipeline: wgpu::RenderPipeline,
}

impl SsaoPipelines {
    pub(super) fn new(
        device: &wgpu::Device,
        multisampled: bool,
        cache: Option<&wgpu::PipelineCache>,
    ) -> Self {
        let use_f16 = crate::context::supports_shader_f16(device);
        let mip0_shader = fullscreen_shader(
            device,
            "relic-ssao-depth-mip0-shader",
            Some(multisampled),
            SSAO_DEPTH_MIP0_BODY_WGSL,
        );
        let down_shader = fullscreen_shader(
            device,
            "relic-ssao-depth-down-shader",
            None,
            SSAO_DEPTH_DOWN_BODY_WGSL,
        );
        let ssao_shader = fullscreen_shader_maybe_f16(
            device,
            "relic-ssao-shader",
            Some(multisampled),
            use_f16,
            if use_f16 {
                SSAO_BODY_F16_WGSL
            } else {
                SSAO_BODY_WGSL
            },
        );
        let blur_shader = fullscreen_shader_maybe_f16(
            device,
            "relic-ssao-blur-shader",
            None,
            use_f16,
            if use_f16 {
                SSAO_BLUR_BODY_F16_WGSL
            } else {
                SSAO_BLUR_BODY_WGSL
            },
        );
        let temporal_shader = fullscreen_shader_maybe_f16(
            device,
            "relic-ssao-temporal-shader",
            None,
            use_f16,
            if use_f16 {
                SSAO_TEMPORAL_BODY_F16_WGSL
            } else {
                SSAO_TEMPORAL_BODY_WGSL
            },
        );

        let scene_depth = depth_entry(1, multisampled);
        let unfilterable_float_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };

        let depth_mip0_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-ssao-depth-mip0-bgl"),
            entries: &[uniform_entry(0, wgpu::ShaderStages::FRAGMENT), scene_depth],
        });
        let depth_down_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-ssao-depth-down-bgl"),
            entries: &[unfilterable_float_entry(0)],
        });
        let ssao_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-ssao-bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::FRAGMENT),
                scene_depth,
                unfilterable_float_entry(2),
            ],
        });
        let blur_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-ssao-blur-bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::FRAGMENT),
                sampled_texture_entry(1),
                sampled_texture_entry(2),
            ],
        });
        let temporal_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-ssao-temporal-bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::FRAGMENT),
                sampled_texture_entry(1),
                sampled_texture_entry(2),
                sampled_texture_entry(3),
                sampled_texture_entry(4),
                sampler_entry(5),
            ],
        });

        Self {
            depth_mip0_pipeline: fullscreen_pipeline_cached(
                device,
                "relic-ssao-depth-mip0-pipeline",
                &depth_mip0_bgl,
                &mip0_shader,
                "fs_ssao_depth_mip0",
                SSAO_DEPTH_PYR_FORMAT,
                cache,
            ),
            depth_down_pipeline: fullscreen_pipeline_cached(
                device,
                "relic-ssao-depth-down-pipeline",
                &depth_down_bgl,
                &down_shader,
                "fs_ssao_depth_down",
                SSAO_DEPTH_PYR_FORMAT,
                cache,
            ),
            ssao_pipeline: fullscreen_pipeline_cached(
                device,
                "relic-ssao-pipeline",
                &ssao_bgl,
                &ssao_shader,
                "fs_ssao",
                AO_RAW_FORMAT,
                cache,
            ),
            blur_h_pipeline: fullscreen_pipeline_cached(
                device,
                "relic-ssao-blur-h-pipeline",
                &blur_bgl,
                &blur_shader,
                "fs_ssao_blur_h",
                AO_COLOR_FORMAT,
                cache,
            ),
            blur_v_pipeline: fullscreen_pipeline_cached(
                device,
                "relic-ssao-blur-v-pipeline",
                &blur_bgl,
                &blur_shader,
                "fs_ssao_blur_v",
                AO_COLOR_FORMAT,
                cache,
            ),
            temporal_pipeline: fullscreen_pipeline_cached(
                device,
                "relic-ssao-temporal-pipeline",
                &temporal_bgl,
                &temporal_shader,
                "fs_ssao_temporal",
                AO_COLOR_FORMAT,
                cache,
            ),
            depth_mip0_bgl,
            depth_down_bgl,
            ssao_bgl,
            blur_bgl,
            temporal_bgl,
        }
    }
}

fn create_copyable_attachment(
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
pub(super) struct SsaoTemporalState {
    pub(super) history_ao_tex: wgpu::Texture,
    pub(super) history_depth_tex: wgpu::Texture,
    pub(super) temporal_bg: wgpu::BindGroup,
    pub(super) prev_camera: Option<Camera>,
    pub(super) frame_index: u32,
}

#[derive(Debug)]
pub(super) struct SsaoAttachments {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) res_divisor: u32,
    pub(super) bent_normals: bool,
    pub(super) pyr_mips: u32,
    pub(super) _depth_pyr_tex: wgpu::Texture,
    pub(super) depth_pyr_mip_views: Vec<wgpu::TextureView>,
    pub(super) depth_mip0_bg: wgpu::BindGroup,
    pub(super) depth_down_bgs: Vec<wgpu::BindGroup>,
    pub(super) ao_raw_tex: wgpu::Texture,
    pub(super) ao_raw_view: wgpu::TextureView,
    pub(super) _bent_raw_tex: Option<wgpu::Texture>,
    pub(super) bent_raw_view: Option<wgpu::TextureView>,
    pub(super) _ao_temp_tex: wgpu::Texture,
    pub(super) ao_temp_view: wgpu::TextureView,
    pub(super) ao_blur_tex: wgpu::Texture,
    pub(super) ao_blur_view: wgpu::TextureView,
    pub(super) ssao_bg: wgpu::BindGroup,
    pub(super) ssao_blur_h_bg: wgpu::BindGroup,
    pub(super) ssao_blur_v_bg: wgpu::BindGroup,
    pub(super) temporal: Option<SsaoTemporalState>,
}

impl EffectComposer {
    #[inline]
    pub(super) fn active_ssao_pipelines(&self, device: &wgpu::Device) -> &SsaoPipelines {
        let cache = self.pipeline_cache.as_ref();
        if self.hdr_target.samples() > 1 {
            self.ssao_msaa
                .get_or_init(|| SsaoPipelines::new(device, true, cache))
        } else {
            self.ssao_1x
                .get_or_init(|| SsaoPipelines::new(device, false, cache))
        }
    }

    #[inline]
    pub(super) fn active_ssao_bent_pipelines(&self, device: &wgpu::Device) -> &SsaoBentPipelines {
        let cache = self.pipeline_cache.as_ref();
        if self.hdr_target.samples() > 1 {
            self.ssao_bent_msaa
                .get_or_init(|| SsaoBentPipelines::new(device, true, cache))
        } else {
            self.ssao_bent_1x
                .get_or_init(|| SsaoBentPipelines::new(device, false, cache))
        }
    }

    pub(super) fn ensure_ssao_attachments(&mut self, device: &wgpu::Device) {
        let res_divisor = self.config.ssao.resolution_divisor();
        let temporal = self.config.ssao.temporal;
        let bent_normals = self.config.ssao.bent_normals;
        if self.attachments.ssao.as_ref().is_some_and(|s| {
            s.res_divisor == res_divisor
                && s.temporal.is_some() == temporal
                && s.bent_normals == bent_normals
        }) {
            return;
        }
        // Release VBGI attachments when switching back to classic SSAO.
        self.attachments.vbgi = None;
        let (w, h) = (self.hdr_target.width(), self.hdr_target.height());
        let (ao_w, ao_h) = (
            w.div_ceil(res_divisor).max(1),
            h.div_ceil(res_divisor).max(1),
        );
        let hdr_depth = self
            .hdr_target
            .depth_view()
            .unwrap_or_else(|| unreachable!());
        let copy_src = if temporal {
            wgpu::TextureUsages::COPY_SRC
        } else {
            wgpu::TextureUsages::empty()
        };
        let blur_format = if bent_normals {
            AO_BENT_BLUR_FORMAT
        } else {
            AO_COLOR_FORMAT
        };
        let (ao_raw_tex, ao_raw_view) = create_copyable_attachment(
            device,
            "relic-ssao-raw",
            ao_w,
            ao_h,
            AO_RAW_FORMAT,
            copy_src,
        );
        let (bent_raw_tex, bent_raw_view) = if bent_normals {
            let (tex, view) =
                create_2d_attachment(device, "relic-ssao-bent-raw", ao_w, ao_h, BENT_RAW_FORMAT);
            (Some(tex), Some(view))
        } else {
            (None, None)
        };
        let (ao_temp_tex, ao_temp_view) =
            create_2d_attachment(device, "relic-ssao-blur-h", ao_w, ao_h, blur_format);
        let (ao_blur_tex, ao_blur_view) = create_copyable_attachment(
            device,
            "relic-ssao-blur",
            ao_w,
            ao_h,
            blur_format,
            copy_src,
        );
        let (pyr0_w, pyr0_h, pyr_mips) = ssao_depth_pyramid_mips(ao_w, ao_h);
        let depth_pyr_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("relic-ssao-depth-pyr"),
            size: wgpu::Extent3d {
                width: pyr0_w,
                height: pyr0_h,
                depth_or_array_layers: 1,
            },
            mip_level_count: pyr_mips,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: SSAO_DEPTH_PYR_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let depth_pyr_full_view = depth_pyr_tex.create_view(&wgpu::TextureViewDescriptor {
            label: Some("relic-ssao-depth-pyr-full"),
            ..Default::default()
        });
        let depth_pyr_mip_views: Vec<wgpu::TextureView> = (0..pyr_mips)
            .map(|level| {
                depth_pyr_tex.create_view(&wgpu::TextureViewDescriptor {
                    label: Some("relic-ssao-depth-pyr-mip"),
                    base_mip_level: level,
                    mip_level_count: Some(1),
                    ..Default::default()
                })
            })
            .collect();

        let ssao_pipes = self.active_ssao_pipelines(device);
        let depth_mip0_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-ssao-depth-mip0-bg"),
            layout: &ssao_pipes.depth_mip0_bgl,
            entries: &[
                buffer_entry(0, &self.ssao_uniform_buf),
                view_entry(1, hdr_depth),
            ],
        });
        let depth_down_bgs: Vec<wgpu::BindGroup> = (0..pyr_mips.saturating_sub(1) as usize)
            .map(|src_level| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("relic-ssao-depth-down-bg"),
                    layout: &ssao_pipes.depth_down_bgl,
                    entries: &[view_entry(0, &depth_pyr_mip_views[src_level])],
                })
            })
            .collect();
        let blur_v_src = if temporal {
            &ao_blur_view
        } else {
            &ao_temp_view
        };
        let (ssao_bg, ssao_blur_h_bg, ssao_blur_v_bg, temporal_bgl) =
            if let Some(ref bent_view) = bent_raw_view {
                let bent_pipes = self.active_ssao_bent_pipelines(device);
                let s_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("relic-ssao-bent-bg"),
                    layout: &bent_pipes.ssao_bgl,
                    entries: &[
                        buffer_entry(0, &self.ssao_uniform_buf),
                        view_entry(1, hdr_depth),
                        view_entry(2, &depth_pyr_full_view),
                    ],
                });
                let bh_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("relic-ssao-bent-blur-h-bg"),
                    layout: &bent_pipes.blur_h_bgl,
                    entries: &[
                        buffer_entry(0, &self.ssao_uniform_buf),
                        view_entry(1, &ao_raw_view),
                        view_entry(2, &ao_raw_view),
                        view_entry(3, bent_view),
                    ],
                });
                let bv_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("relic-ssao-bent-blur-v-bg"),
                    layout: &bent_pipes.blur_v_bgl,
                    entries: &[
                        buffer_entry(0, &self.ssao_uniform_buf),
                        view_entry(1, &ao_raw_view),
                        view_entry(2, blur_v_src),
                        view_entry(3, bent_view),
                    ],
                });
                (s_bg, bh_bg, bv_bg, &bent_pipes.temporal_bgl)
            } else {
                let s_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("relic-ssao-bg"),
                    layout: &ssao_pipes.ssao_bgl,
                    entries: &[
                        buffer_entry(0, &self.ssao_uniform_buf),
                        view_entry(1, hdr_depth),
                        view_entry(2, &depth_pyr_full_view),
                    ],
                });
                let bh_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("relic-ssao-blur-h-bg"),
                    layout: &ssao_pipes.blur_bgl,
                    entries: &[
                        buffer_entry(0, &self.ssao_uniform_buf),
                        view_entry(1, &ao_raw_view),
                        view_entry(2, &ao_raw_view),
                    ],
                });
                let bv_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("relic-ssao-blur-v-bg"),
                    layout: &ssao_pipes.blur_bgl,
                    entries: &[
                        buffer_entry(0, &self.ssao_uniform_buf),
                        view_entry(1, &ao_raw_view),
                        view_entry(2, blur_v_src),
                    ],
                });
                (s_bg, bh_bg, bv_bg, &ssao_pipes.temporal_bgl)
            };
        let temporal_state = if temporal {
            let (history_ao_tex, history_ao_view) = create_copyable_attachment(
                device,
                "relic-ssao-history-ao",
                ao_w,
                ao_h,
                blur_format,
                wgpu::TextureUsages::COPY_DST,
            );
            let (history_depth_tex, history_depth_view) = create_copyable_attachment(
                device,
                "relic-ssao-history-depth",
                ao_w,
                ao_h,
                AO_RAW_FORMAT,
                wgpu::TextureUsages::COPY_DST,
            );
            let temporal_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("relic-ssao-temporal-bg"),
                layout: temporal_bgl,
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
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(&history_ao_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(&history_depth_view),
                    },
                    sampler_bind(5, &self.linear_sampler),
                ],
            });
            Some(SsaoTemporalState {
                history_ao_tex,
                history_depth_tex,
                temporal_bg,
                prev_camera: None,
                frame_index: 0,
            })
        } else {
            None
        };
        self.attachments.ssao = Some(SsaoAttachments {
            width: ao_w,
            height: ao_h,
            res_divisor,
            bent_normals,
            pyr_mips,
            _depth_pyr_tex: depth_pyr_tex,
            depth_pyr_mip_views,
            depth_mip0_bg,
            depth_down_bgs,
            ao_raw_tex,
            ao_raw_view,
            _bent_raw_tex: bent_raw_tex,
            bent_raw_view,
            _ao_temp_tex: ao_temp_tex,
            ao_temp_view,
            ao_blur_tex,
            ao_blur_view,
            ssao_bg,
            ssao_blur_h_bg,
            ssao_blur_v_bg,
            temporal: temporal_state,
        });
        self.attachments.composite_bg_dirty = true;
        self.lazy.dirty = true;
    }

    /// Forgets the occlusion accumulated so far: the next frame starts it over.
    pub(super) fn reset_ssao_history(&mut self) {
        let ssao = self.attachments.ssao.as_mut();
        if let Some(t) = ssao.and_then(|a| a.temporal.as_mut()) {
            t.prev_camera = None;
            t.frame_index = 0;
        }
    }

    pub(super) fn encode_ssao(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        belt: Option<&mut crate::upload::StagingBelt>,
        camera: &Camera,
        hdr_w: f32,
        hdr_h: f32,
    ) {
        let Some(ssao_att) = &mut self.attachments.ssao else {
            return;
        };
        let proj = camera.proj_matrix();
        let inv_proj = proj.inverse();
        let (prev_proj, prev_inv_proj, cur_to_prev_view, frame_f, reset) =
            if let Some(t) = &mut ssao_att.temporal {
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
                if reset {
                    t.frame_index = 0;
                }
                let frame_f = (t.frame_index & 63) as f32;
                t.frame_index = t.frame_index.wrapping_add(1);
                t.prev_camera = Some(*camera);
                (pp, pip, c2p, frame_f, reset)
            } else {
                (proj, inv_proj, glam::Mat4::IDENTITY, 0.0, true)
            };

        let ao_w = ssao_att.width.max(1) as f32;
        let ao_h = ssao_att.height.max(1) as f32;
        let ssao_u = SsaoUniforms {
            proj: proj.to_cols_array_2d(),
            inv_proj: inv_proj.to_cols_array_2d(),
            prev_proj: prev_proj.to_cols_array_2d(),
            cur_to_prev_view: cur_to_prev_view.to_cols_array_2d(),
            viewport: [hdr_w, hdr_h, 1.0 / hdr_w, 1.0 / hdr_h],
            params: [
                self.config.ssao.radius.max(0.01),
                self.config.ssao.bias.max(0.0),
                self.config.ssao.intensity.max(0.0),
                ssao_att.res_divisor as f32,
            ],
            ao_dims: [ao_w, ao_h, 1.0 / ao_w, 1.0 / ao_h],
            temporal: [
                frame_f,
                if reset { 1.0 } else { 0.0 },
                0.15,
                ssao_att.pyr_mips.saturating_sub(1) as f32,
            ],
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
            &self.ssao_uniform_buf,
            0,
            bytemuck::bytes_of(&ssao_u),
        );

        let ssao_att = self
            .attachments
            .ssao
            .as_ref()
            .unwrap_or_else(|| unreachable!());
        let ssao_pipes = self.active_ssao_pipelines(device);
        fullscreen_pass(
            encoder,
            "relic-ssao-depth-mip0-pass",
            &ssao_att.depth_pyr_mip_views[0],
            &ssao_pipes.depth_mip0_pipeline,
            &ssao_att.depth_mip0_bg,
            self.sub_timestamps("ssao", "ssao:depth-mip"),
        );
        for (idx, bg) in ssao_att.depth_down_bgs.iter().enumerate() {
            fullscreen_pass(
                encoder,
                "relic-ssao-depth-down-pass",
                &ssao_att.depth_pyr_mip_views[idx + 1],
                &ssao_pipes.depth_down_pipeline,
                bg,
                self.sub_timestamps("ssao", "ssao:depth-mip"),
            );
        }
        let temporal_on = ssao_att.temporal.is_some();
        let (blur_h_dst, blur_v_dst) = if temporal_on {
            (&ssao_att.ao_blur_view, &ssao_att.ao_temp_view)
        } else {
            (&ssao_att.ao_temp_view, &ssao_att.ao_blur_view)
        };
        if let Some(bent_view) = &ssao_att.bent_raw_view {
            let bent_pipes = self.active_ssao_bent_pipelines(device);
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("relic-ssao-bent-pass"),
                    color_attachments: &[
                        Some(wgpu::RenderPassColorAttachment {
                            view: &ssao_att.ao_raw_view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                                store: wgpu::StoreOp::Store,
                            },
                        }),
                        Some(wgpu::RenderPassColorAttachment {
                            view: bent_view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                                store: wgpu::StoreOp::Store,
                            },
                        }),
                    ],
                    depth_stencil_attachment: None,
                    timestamp_writes: self.sub_timestamps("ssao", "ssao:trace"),
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(&bent_pipes.ssao_pipeline);
                pass.set_bind_group(0, &ssao_att.ssao_bg, &[]);
                pass.draw(0..3, 0..1);
            }
            fullscreen_pass(
                encoder,
                "relic-ssao-bent-blur-h-pass",
                blur_h_dst,
                &bent_pipes.blur_h_pipeline,
                &ssao_att.ssao_blur_h_bg,
                self.sub_timestamps("ssao", "ssao:blur"),
            );
            fullscreen_pass(
                encoder,
                "relic-ssao-bent-blur-v-pass",
                blur_v_dst,
                &bent_pipes.blur_v_pipeline,
                &ssao_att.ssao_blur_v_bg,
                self.sub_timestamps("ssao", "ssao:blur"),
            );
            if let Some(t) = &ssao_att.temporal {
                fullscreen_pass(
                    encoder,
                    "relic-ssao-bent-temporal-pass",
                    &ssao_att.ao_blur_view,
                    &bent_pipes.temporal_pipeline,
                    &t.temporal_bg,
                    self.sub_timestamps("ssao", "ssao:temporal"),
                );
                let copy_size = wgpu::Extent3d {
                    width: ssao_att.width.max(1),
                    height: ssao_att.height.max(1),
                    depth_or_array_layers: 1,
                };
                encoder.copy_texture_to_texture(
                    ssao_att.ao_blur_tex.as_image_copy(),
                    t.history_ao_tex.as_image_copy(),
                    copy_size,
                );
                encoder.copy_texture_to_texture(
                    ssao_att.ao_raw_tex.as_image_copy(),
                    t.history_depth_tex.as_image_copy(),
                    copy_size,
                );
            }
            return;
        }
        for (label, detail_name, view, pipeline, bg) in [
            (
                "relic-ssao-pass",
                "ssao:trace",
                &ssao_att.ao_raw_view,
                &ssao_pipes.ssao_pipeline,
                &ssao_att.ssao_bg,
            ),
            (
                "relic-ssao-blur-h-pass",
                "ssao:blur",
                blur_h_dst,
                &ssao_pipes.blur_h_pipeline,
                &ssao_att.ssao_blur_h_bg,
            ),
            (
                "relic-ssao-blur-v-pass",
                "ssao:blur",
                blur_v_dst,
                &ssao_pipes.blur_v_pipeline,
                &ssao_att.ssao_blur_v_bg,
            ),
        ] {
            fullscreen_pass(
                encoder,
                label,
                view,
                pipeline,
                bg,
                self.sub_timestamps("ssao", detail_name),
            );
        }

        if let Some(t) = &ssao_att.temporal {
            fullscreen_pass(
                encoder,
                "relic-ssao-temporal-pass",
                &ssao_att.ao_blur_view,
                &ssao_pipes.temporal_pipeline,
                &t.temporal_bg,
                self.sub_timestamps("ssao", "ssao:temporal"),
            );
            let copy_size = wgpu::Extent3d {
                width: ssao_att.width.max(1),
                height: ssao_att.height.max(1),
                depth_or_array_layers: 1,
            };
            encoder.copy_texture_to_texture(
                ssao_att.ao_blur_tex.as_image_copy(),
                t.history_ao_tex.as_image_copy(),
                copy_size,
            );
            encoder.copy_texture_to_texture(
                ssao_att.ao_raw_tex.as_image_copy(),
                t.history_depth_tex.as_image_copy(),
                copy_size,
            );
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
