//! Visibility-Bitmask Screen-Space Indirect Lighting (VBGI — Therrien, Lévesque, Gilet 2023,
//! arXiv:2301.11376) stage for [`super::EffectComposer`]:
//!
//! 1. View-space normal + mip-0 linear view-Z MRT prepass (`Rgba16Float` + `R32Float`),
//! 2. Fused half-AO-resolution MRT pass (`depth_pyr` mip 1 `R32Float` + firefly-clamped HDR GI
//!    radiance `Rgba16Float` + compact emitter normal `Rgba8Unorm`) and mips `2..4` of `depth_pyr`,
//! 3. 32-bit visibility-bitmask raymarch (`Rgba16Float` `rgb = 1-bounce GI`, `a = thin-geometry AO`)
//!    with 4-octant popcount bent-normal alignment,
//! 4. Separable 2-pass (`7 + 7`-tap) depth- and normal-aware cross-bilateral denoiser.
//!
//! Requires only [`wgpu::Features::empty()`] and [`wgpu::Limits::downlevel_defaults()`], runs at
//! native, half, or quarter resolution, and allocates zero per-frame GPU resources.

use bytemuck::{Pod, Zeroable};
use relic_core::Camera;

use super::shaders::{
    FULLSCREEN_VS_WGSL, SSAO_DEPTH_1X_DECL, SSAO_DEPTH_MSAA_DECL, SSAO_DEPTH_PYR_FORMAT,
    VBGI_DEPTH_DOWN_BODY_WGSL, VBGI_GI_FORMAT, VBGI_NORM_FORMAT, VBGI_NORM_HALF_FORMAT,
    VBGI_NORMALS_BODY_WGSL, vbgi_blur_f16_wgsl, vbgi_blur_wgsl, vbgi_mip1_gi_f16_wgsl,
    vbgi_mip1_gi_wgsl, vbgi_raymarch_f16_wgsl, vbgi_raymarch_wgsl, vbgi_temporal_f16_wgsl,
    vbgi_temporal_wgsl,
};
use super::stage::{
    buffer_entry, depth_entry, fullscreen_pass, sampler_bind, sampler_entry, uniform_buffer,
    view_entry,
};
use super::taa::is_camera_cut;
use super::{EffectComposer, create_2d_attachment, create_fullscreen_pipeline_cached};
use crate::context::{color_target, uniform_entry};
use crate::texture::sampled_texture_entry;

/// Bytes per VBGI texel: `Rgba16Float` view-space normal + linear view-space depth (`8` B),
/// `Rgba16Float` raw / vertical-blurred GI + AO (`8` B), and `Rgba16Float` horizontal-blur
/// intermediate (`8` B).
pub(super) const VBGI_BYTES_PER_TEXEL: u64 = 24;

/// Additional bytes per VBGI texel when temporal accumulation is enabled: `Rgba16Float` history
/// GI (`8` B) and `Rgba16Float` history normal + depth metadata (`8` B).
pub(super) const VBGI_TEMPORAL_EXTRA_BYTES_PER_TEXEL: u64 = 16;

/// Maximum mip count of VBGI's `R32Float` linear view-Z pyramid (`mip 0 = ao_w × ao_h`).
const VBGI_MAX_DEPTH_MIPS: u32 = 4;

/// Total mip count (`1..=4`) of VBGI's `(ao_w, ao_h)` `R32Float` linear view-Z pyramid and
/// dimensions `(gi_w, gi_h)` of its half-AO-resolution GI radiance and emitter-normal mips
/// (`gi_w = (ao_w >> 1).max(1)` so `gi_w × gi_h` matches `depth_pyr` mip 1 identically).
#[inline]
pub(super) fn vbgi_aux_dims(ao_w: u32, ao_h: u32) -> (u32, u32, u32) {
    let w0 = ao_w.max(1);
    let h0 = ao_h.max(1);
    let mips = (1 + w0.max(h0).ilog2()).min(VBGI_MAX_DEPTH_MIPS);
    let gi_w = (w0 >> 1).max(1);
    let gi_h = (h0 >> 1).max(1);
    (mips, gi_w, gi_h)
}

/// Exact GPU byte footprint of VBGI's `R32Float` linear view-Z pyramid, half-AO-resolution
/// `Rgba16Float` prefiltered GI radiance texture (`8` B/px), and `Rgba8Unorm` compact emitter-normal
/// mip (`4` B/px) paired with `(ao_w, ao_h)`.
#[inline]
pub(super) fn vbgi_aux_bytes(ao_w: u32, ao_h: u32) -> u64 {
    let w0 = ao_w.max(1);
    let h0 = ao_h.max(1);
    let (mips, gi_w, gi_h) = vbgi_aux_dims(w0, h0);
    let mut bytes = u64::from(gi_w) * u64::from(gi_h) * (8 + 4);
    for level in 0..mips {
        let mw = (w0 >> level).max(1);
        let mh = (h0 >> level).max(1);
        bytes += u64::from(mw) * u64::from(mh) * 4;
    }
    bytes
}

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
    /// `[frame_index_f, reset_flag, blend_alpha, max_pyr_mip_f]`.
    pub(super) temporal: [f32; 4],
    /// `[1.0 / ao_w, 1.0 / ao_h, 1.0 / gi_w, 1.0 / gi_h]`.
    pub(super) inv_dims: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<VbgiUniforms>() == 336);
const _: () = assert!(std::mem::size_of::<VbgiUniforms>().is_multiple_of(16));

#[derive(Debug)]
pub(super) struct VbgiPipelines {
    pub(super) normals_bgl: wgpu::BindGroupLayout,
    pub(super) mip1_gi_bgl: wgpu::BindGroupLayout,
    pub(super) depth_down_bgl: wgpu::BindGroupLayout,
    pub(super) raymarch_bgl: wgpu::BindGroupLayout,
    pub(super) blur_bgl: wgpu::BindGroupLayout,
    pub(super) temporal_bgl: wgpu::BindGroupLayout,
    pub(super) normals_pipeline: wgpu::RenderPipeline,
    pub(super) mip1_gi_pipeline: wgpu::RenderPipeline,
    pub(super) depth_down_pipeline: wgpu::RenderPipeline,
    pub(super) raymarch_pipeline: wgpu::RenderPipeline,
    pub(super) blur_h_pipeline: wgpu::RenderPipeline,
    pub(super) blur_v_pipeline: wgpu::RenderPipeline,
    pub(super) temporal_pipeline: wgpu::RenderPipeline,
}

impl VbgiPipelines {
    pub(super) fn new(
        device: &wgpu::Device,
        multisampled: bool,
        cache: Option<&wgpu::PipelineCache>,
    ) -> Self {
        let depth_decl = if multisampled {
            SSAO_DEPTH_MSAA_DECL
        } else {
            SSAO_DEPTH_1X_DECL
        };
        let use_f16 = crate::context::supports_shader_f16(device);
        let f16_prefix = if use_f16 { "enable f16;\n" } else { "" };
        let normals_src = format!("{FULLSCREEN_VS_WGSL}\n{depth_decl}\n{VBGI_NORMALS_BODY_WGSL}");
        let mip1_gi_body = if use_f16 {
            vbgi_mip1_gi_f16_wgsl()
        } else {
            vbgi_mip1_gi_wgsl()
        };
        let raymarch_body = if use_f16 {
            vbgi_raymarch_f16_wgsl()
        } else {
            vbgi_raymarch_wgsl()
        };
        let blur_body = if use_f16 {
            vbgi_blur_f16_wgsl()
        } else {
            vbgi_blur_wgsl()
        };
        let temporal_body = if use_f16 {
            vbgi_temporal_f16_wgsl()
        } else {
            vbgi_temporal_wgsl()
        };
        let mip1_gi_src = format!("{f16_prefix}{FULLSCREEN_VS_WGSL}\n{mip1_gi_body}");
        let depth_down_src = format!("{FULLSCREEN_VS_WGSL}\n{VBGI_DEPTH_DOWN_BODY_WGSL}");
        let raymarch_src = format!("{f16_prefix}{FULLSCREEN_VS_WGSL}\n{raymarch_body}");
        let blur_src = format!("{f16_prefix}{FULLSCREEN_VS_WGSL}\n{blur_body}");
        let temporal_src = format!("{f16_prefix}{FULLSCREEN_VS_WGSL}\n{temporal_body}");

        let normals_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-vbgi-normals-shader"),
            source: wgpu::ShaderSource::Wgsl(normals_src.into()),
        });
        let mip1_gi_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-vbgi-mip1-gi-shader"),
            source: wgpu::ShaderSource::Wgsl(mip1_gi_src.into()),
        });
        let depth_down_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-vbgi-depth-down-shader"),
            source: wgpu::ShaderSource::Wgsl(depth_down_src.into()),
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

        let normals_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-vbgi-normals-bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::FRAGMENT),
                depth_entry(1, multisampled),
            ],
        });
        let mip1_gi_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-vbgi-mip1-gi-bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::FRAGMENT),
                unfilterable_float_entry(1),
                sampled_texture_entry(2),
                sampled_texture_entry(3),
                sampler_entry(4),
            ],
        });
        let depth_down_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-vbgi-depth-down-bgl"),
            entries: &[unfilterable_float_entry(0)],
        });
        let raymarch_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-vbgi-raymarch-bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::FRAGMENT),
                unfilterable_float_entry(1),
                sampled_texture_entry(2),
                sampled_texture_entry(3),
                sampler_entry(4),
                sampled_texture_entry(5),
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
                unfilterable_float_entry(1),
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
        let mip1_gi_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-vbgi-mip1-gi-pl"),
            bind_group_layouts: &[Some(&mip1_gi_bgl)],
            immediate_size: 0,
        });
        let depth_down_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-vbgi-depth-down-pl"),
            bind_group_layouts: &[Some(&depth_down_bgl)],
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

        let normals_targets = [
            color_target(VBGI_NORM_FORMAT, None)[0].clone(),
            color_target(SSAO_DEPTH_PYR_FORMAT, None)[0].clone(),
        ];
        let normals_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("relic-vbgi-normals-pipeline"),
            layout: Some(&normals_pl),
            vertex: wgpu::VertexState {
                module: &normals_shader,
                entry_point: Some("vs_fullscreen"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &normals_shader,
                entry_point: Some("fs_vbgi_normals"),
                compilation_options: Default::default(),
                targets: &normals_targets,
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache,
        });
        let mip1_gi_targets = [
            color_target(SSAO_DEPTH_PYR_FORMAT, None)[0].clone(),
            color_target(VBGI_GI_FORMAT, None)[0].clone(),
            color_target(VBGI_NORM_HALF_FORMAT, None)[0].clone(),
        ];
        let mip1_gi_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("relic-vbgi-mip1-gi-pipeline"),
            layout: Some(&mip1_gi_pl),
            vertex: wgpu::VertexState {
                module: &mip1_gi_shader,
                entry_point: Some("vs_fullscreen"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &mip1_gi_shader,
                entry_point: Some("fs_vbgi_mip1_gi"),
                compilation_options: Default::default(),
                targets: &mip1_gi_targets,
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache,
        });
        let depth_down_pipeline = create_fullscreen_pipeline_cached(
            device,
            "relic-vbgi-depth-down-pipeline",
            &depth_down_pl,
            &depth_down_shader,
            "fs_vbgi_depth_down",
            SSAO_DEPTH_PYR_FORMAT,
            None,
            cache,
        );
        let raymarch_pipeline = create_fullscreen_pipeline_cached(
            device,
            "relic-vbgi-raymarch-pipeline",
            &raymarch_pl,
            &raymarch_shader,
            "fs_vbgi_raymarch",
            VBGI_GI_FORMAT,
            None,
            cache,
        );
        let blur_h_pipeline = create_fullscreen_pipeline_cached(
            device,
            "relic-vbgi-blur-h-pipeline",
            &blur_pl,
            &blur_shader,
            "fs_vbgi_blur_h",
            VBGI_GI_FORMAT,
            None,
            cache,
        );
        let blur_v_pipeline = create_fullscreen_pipeline_cached(
            device,
            "relic-vbgi-blur-v-pipeline",
            &blur_pl,
            &blur_shader,
            "fs_vbgi_blur_v",
            VBGI_GI_FORMAT,
            None,
            cache,
        );
        let temporal_pipeline = create_fullscreen_pipeline_cached(
            device,
            "relic-vbgi-temporal-pipeline",
            &temporal_pl,
            &temporal_shader,
            "fs_vbgi_temporal",
            VBGI_GI_FORMAT,
            None,
            cache,
        );

        Self {
            normals_bgl,
            mip1_gi_bgl,
            depth_down_bgl,
            raymarch_bgl,
            blur_bgl,
            temporal_bgl,
            normals_pipeline,
            mip1_gi_pipeline,
            depth_down_pipeline,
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
    pub(super) gi_width: u32,
    pub(super) gi_height: u32,
    pub(super) res_divisor: u32,
    pub(super) pyr_mips: u32,
    pub(super) ubo: wgpu::Buffer,
    pub(super) norm_tex: wgpu::Texture,
    pub(super) norm_view: wgpu::TextureView,
    pub(super) _depth_pyr_tex: wgpu::Texture,
    pub(super) depth_pyr_mip_views: Vec<wgpu::TextureView>,
    pub(super) mip1_gi_bg: wgpu::BindGroup,
    pub(super) depth_down_bgs: Vec<wgpu::BindGroup>,
    pub(super) _gi_rad_tex: wgpu::Texture,
    pub(super) gi_rad_view: wgpu::TextureView,
    pub(super) _norm_half_tex: wgpu::Texture,
    pub(super) norm_half_view: wgpu::TextureView,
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
        let cache = self.pipeline_cache.as_ref();
        if self.hdr_target.samples() > 1 {
            self.vbgi_msaa
                .get_or_init(|| VbgiPipelines::new(device, true, cache))
        } else {
            self.vbgi_1x
                .get_or_init(|| VbgiPipelines::new(device, false, cache))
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
        self.attachments.ssao = None;

        let (w, h) = (self.hdr_target.width(), self.hdr_target.height());
        let (ao_w, ao_h) = (
            w.div_ceil(res_divisor).max(1),
            h.div_ceil(res_divisor).max(1),
        );
        let (pyr_mips, gi_w, gi_h) = vbgi_aux_dims(ao_w, ao_h);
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
        let depth_pyr_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("relic-vbgi-depth-pyr"),
            size: wgpu::Extent3d {
                width: ao_w,
                height: ao_h,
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
            label: Some("relic-vbgi-depth-pyr-full"),
            ..Default::default()
        });
        let depth_pyr_mip_views: Vec<wgpu::TextureView> = (0..pyr_mips)
            .map(|level| {
                depth_pyr_tex.create_view(&wgpu::TextureViewDescriptor {
                    label: Some("relic-vbgi-depth-pyr-mip"),
                    base_mip_level: level,
                    mip_level_count: Some(1),
                    ..Default::default()
                })
            })
            .collect();

        let (gi_rad_tex, gi_rad_view) =
            create_2d_attachment(device, "relic-vbgi-gi-rad", gi_w, gi_h, VBGI_GI_FORMAT);
        let (norm_half_tex, norm_half_view) = create_2d_attachment(
            device,
            "relic-vbgi-norm-half",
            gi_w,
            gi_h,
            VBGI_NORM_HALF_FORMAT,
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
        let mip1_gi_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-vbgi-mip1-gi-bg"),
            layout: &pipes.mip1_gi_bgl,
            entries: &[
                buffer_entry(0, &ubo),
                view_entry(1, &depth_pyr_mip_views[0]),
                view_entry(2, &norm_view),
                view_entry(3, hdr_resolve),
                sampler_bind(4, &self.linear_sampler),
            ],
        });
        // Mip 1 is written by `mip1_gi_pipeline`; `depth_down_bgs` builds mips `2..pyr_mips`.
        let depth_down_bgs: Vec<wgpu::BindGroup> = (1..pyr_mips.saturating_sub(1) as usize)
            .map(|src_level| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("relic-vbgi-depth-down-bg"),
                    layout: &pipes.depth_down_bgl,
                    entries: &[view_entry(0, &depth_pyr_mip_views[src_level])],
                })
            })
            .collect();
        let raymarch_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-vbgi-raymarch-bg"),
            layout: &pipes.raymarch_bgl,
            entries: &[
                buffer_entry(0, &ubo),
                view_entry(1, &depth_pyr_full_view),
                view_entry(2, &norm_view),
                view_entry(3, &gi_rad_view),
                sampler_bind(4, &self.linear_sampler),
                view_entry(5, &norm_half_view),
            ],
        });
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
                    view_entry(1, &depth_pyr_full_view),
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
            gi_width: gi_w,
            gi_height: gi_h,
            res_divisor,
            pyr_mips,
            ubo,
            norm_tex,
            norm_view,
            _depth_pyr_tex: depth_pyr_tex,
            depth_pyr_mip_views,
            mip1_gi_bg,
            depth_down_bgs,
            _gi_rad_tex: gi_rad_tex,
            gi_rad_view,
            _norm_half_tex: norm_half_tex,
            norm_half_view,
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

    /// Forgets the occlusion and bounce light accumulated so far: the next frame starts them over.
    pub(super) fn reset_vbgi_history(&mut self) {
        let vbgi = self.attachments.vbgi.as_mut();
        if let Some(t) = vbgi.and_then(|a| a.temporal.as_mut()) {
            t.prev_camera = None;
            t.frame_index = 0;
        }
    }

    pub(super) fn encode_vbgi(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        belt: Option<&mut crate::upload::StagingBelt>,
        camera: &Camera,
        hdr_w: f32,
        hdr_h: f32,
    ) {
        let Some(vbgi_att) = &mut self.attachments.vbgi else {
            return;
        };
        let proj = camera.proj_matrix();
        let inv_proj = proj.inverse();
        let (prev_proj, cur_to_prev_view, frame_f, reset) = if let Some(t) = &mut vbgi_att.temporal
        {
            let reset = t
                .prev_camera
                .as_ref()
                .is_none_or(|prev| is_camera_cut(prev, camera));
            let (pp, c2p) = if let Some(prev) = t.prev_camera.as_ref().filter(|_| !reset) {
                let pp = prev.proj_matrix();
                let cur_v = camera.view_matrix().as_dmat4();
                let prev_v = prev.view_matrix().as_dmat4();
                (pp, (prev_v * cur_v.inverse()).as_mat4())
            } else {
                (proj, glam::Mat4::IDENTITY)
            };
            let frame_f = (t.frame_index & 63) as f32;
            t.frame_index = t.frame_index.wrapping_add(1);
            t.prev_camera = Some(*camera);
            (pp, c2p, frame_f, reset)
        } else {
            (proj, glam::Mat4::IDENTITY, 0.0, true)
        };

        let ssao = &self.config.ssao;
        let gi_intensity = ssao.gi_intensity.max(0.0);
        let ao_w_f = vbgi_att.width.max(1) as f32;
        let ao_h_f = vbgi_att.height.max(1) as f32;
        let gi_w_f = vbgi_att.gi_width.max(1) as f32;
        let gi_h_f = vbgi_att.gi_height.max(1) as f32;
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
            params2: [gi_intensity, ssao.gi_thickness.max(0.005), ao_w_f, ao_h_f],
            temporal: [
                frame_f,
                if reset { 1.0 } else { 0.0 },
                0.15,
                vbgi_att.pyr_mips.saturating_sub(1) as f32,
            ],
            inv_dims: [1.0 / ao_w_f, 1.0 / ao_h_f, 1.0 / gi_w_f, 1.0 / gi_h_f],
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

        // Pass 1: MRT view-space normal (`norm_view`) + exact `f32` linear `view_z` (`depth_pyr` mip 0).
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("relic-vbgi-normals-pass"),
                color_attachments: &[
                    Some(wgpu::RenderPassColorAttachment {
                        view: &vbgi_att.norm_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &vbgi_att.depth_pyr_mip_views[0],
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                ],
                depth_stencil_attachment: None,
                timestamp_writes: self.sub_timestamps("vbgi", "vbgi:normals"),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&pipes.normals_pipeline);
            pass.set_bind_group(0, &vbgi_att.normals_bg, &[]);
            pass.draw(0..3, 0..1);
        }

        // Pass 2: Fused half-AO MRT (`depth_pyr` mip 1 + firefly-clamped `gi_rad` + `norm_half`),
        // followed by mips `2..pyr_mips` of `depth_pyr`.
        if vbgi_att.pyr_mips >= 2 {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("relic-vbgi-mip1-gi-pass"),
                color_attachments: &[
                    Some(wgpu::RenderPassColorAttachment {
                        view: &vbgi_att.depth_pyr_mip_views[1],
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &vbgi_att.gi_rad_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &vbgi_att.norm_half_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                ],
                depth_stencil_attachment: None,
                timestamp_writes: self.sub_timestamps("vbgi", "vbgi:depth-mip"),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&pipes.mip1_gi_pipeline);
            pass.set_bind_group(0, &vbgi_att.mip1_gi_bg, &[]);
            pass.draw(0..3, 0..1);
        }
        for (idx, bg) in vbgi_att.depth_down_bgs.iter().enumerate() {
            fullscreen_pass(
                encoder,
                "relic-vbgi-depth-down-pass",
                &vbgi_att.depth_pyr_mip_views[idx + 2],
                &pipes.depth_down_pipeline,
                bg,
                self.sub_timestamps("vbgi", "vbgi:depth-mip"),
            );
        }

        let temporal_on = vbgi_att.temporal.is_some();
        let (ray_dst, blur_h_dst, blur_v_dst) = if temporal_on {
            (&vbgi_att.temp_view, &vbgi_att.gi_view, &vbgi_att.temp_view)
        } else {
            (&vbgi_att.gi_view, &vbgi_att.temp_view, &vbgi_att.gi_view)
        };
        for (label, detail_name, view, pipeline, bg) in [
            (
                "relic-vbgi-raymarch-pass",
                "vbgi:trace",
                ray_dst,
                &pipes.raymarch_pipeline,
                &vbgi_att.raymarch_bg,
            ),
            (
                "relic-vbgi-blur-h-pass",
                "vbgi:blur",
                blur_h_dst,
                &pipes.blur_h_pipeline,
                &vbgi_att.blur_h_bg,
            ),
            (
                "relic-vbgi-blur-v-pass",
                "vbgi:blur",
                blur_v_dst,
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
                        load: wgpu::LoadOp::Clear(clear_gi),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: self.sub_timestamps("vbgi", detail_name),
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
                    timestamp_writes: self.sub_timestamps("vbgi", "vbgi:temporal"),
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
        let (dx_f, dy_f) = (0.35_f32, 0.90_f32);
        let u_f = hemisphere_u(dx_f, dy_f, true);

        let u_b_thin = hemisphere_u(dx_f, dy_f - 0.25, true);
        let mask_thin = u_sector_bitmask(u_b_thin.min(u_f), u_b_thin.max(u_f));

        let u_b_thick = hemisphere_u(dx_f, dy_f - 2.0, true);
        let mask_thick = u_sector_bitmask(u_b_thick.min(u_f), u_b_thick.max(u_f));

        assert!(
            mask_thin.count_ones() + 6 < mask_thick.count_ones(),
            "thin railing must occlude far fewer sectors ({}) than thick wall ({})",
            mask_thin.count_ones(),
            mask_thick.count_ones()
        );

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

        let blocked_neg = bent_normal_2d(0xffff_0000);
        assert!(
            blocked_neg[0] > 0.20 && blocked_neg[1] > 0.30,
            "bent normal must tilt away from -S_tangent wall: {blocked_neg:?}"
        );

        let blocked_pos = bent_normal_2d(0x0000_ffff);
        assert!(
            blocked_pos[0] < -0.20 && (blocked_pos[0] + blocked_neg[0]).abs() < 1e-6,
            "bent normal tilt must be symmetric: {blocked_pos:?}"
        );
    }

    #[test]
    fn bitmask_gi_integrator_bounces_red_wall_onto_neutral_floor_and_shadows_hidden_emitters() {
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

        assert!(
            (gi_rgb[0] - 0.50).abs() < 1e-5
                && (gi_rgb[1] - 0.01).abs() < 1e-5
                && (gi_rgb[2] - 0.01).abs() < 1e-5,
            "foreground red wall must dominate 1-bounce GI and completely shadow hidden blue wall: {gi_rgb:?}"
        );
    }
}
