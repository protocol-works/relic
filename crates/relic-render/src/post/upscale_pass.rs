//! Reusable GPU pass ([`SpatialUpscalePass`]) and lazy [`super::EffectComposer`] stage
//! ([`SpatialUpscaleStage`]) for single-pass 12-tap directional edge-aware spatial upscaling
//! (`SGSR 1`) + anti-ringing contrast-adaptive sharpening (`FSR RCAS`).

use std::collections::HashMap;

use bytemuck::{Pod, Zeroable};

use super::FXAA_INTERMEDIATE_FORMAT;
use super::sgsr_f16_wgsl::{
    SGSR_RCAS_2D_BODY_F16_WGSL, SGSR_RCAS_ARRAY_HELPER_F16_WGSL, SGSR_RCAS_COMMON_F16_WGSL,
};
#[cfg(feature = "xr")]
use super::sgsr_wgsl::SGSR_RCAS_MULTIVIEW_ENTRY_WGSL;
use super::sgsr_wgsl::{
    SGSR_RCAS_2D_BODY_WGSL, SGSR_RCAS_ARRAY_HELPER_WGSL, SGSR_RCAS_ARRAY_SLICE_ENTRY_WGSL,
    SGSR_RCAS_COMMON_WGSL,
};
use super::stage::{
    Attachment, buffer_entry, fullscreen_pass, fullscreen_pipeline, fullscreen_shader_maybe_f16,
    uniform_buffer, view_entry,
};
use super::upscale::UpscaleConfig;
#[cfg(feature = "xr")]
use crate::context::color_target;
use crate::context::{DEFAULT_COLOR_FORMAT, uniform_entry};
use crate::target::OffscreenTarget;
use crate::texture::sampled_texture_entry;

/// GPU uniform block for [`SpatialUpscalePass`] (`48` bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(super) struct SgsrUniforms {
    /// `[src_w, src_h, dst_w, dst_h]`.
    src_dst: [f32; 4],
    /// `[1 / src_w, 1 / src_h, 1 / dst_w, 1 / dst_h]`.
    inv_sizes: [f32; 4],
    /// `[filter_code, sharpness, flags (bit 0 = same_size, bit 1 = encode_srgb), layer_index]`.
    params: [f32; 4],
}

impl SgsrUniforms {
    fn new(
        src_extent: (u32, u32),
        dst_extent: (u32, u32),
        config: UpscaleConfig,
        encode_srgb: bool,
        layer: u32,
    ) -> Self {
        let (sw, sh) = (src_extent.0.max(1), src_extent.1.max(1));
        let (dw, dh) = (dst_extent.0.max(1), dst_extent.1.max(1));
        let same_size = sw == dw && sh == dh;
        let flags = u32::from(same_size) | (u32::from(encode_srgb) << 1);
        let (swf, shf, dwf, dhf) = (sw as f32, sh as f32, dw as f32, dh as f32);
        Self {
            src_dst: [swf, shf, dwf, dhf],
            inv_sizes: [1.0 / swf, 1.0 / shf, 1.0 / dwf, 1.0 / dhf],
            params: [
                config.filter.code() as f32,
                config.sanitized_sharpness(),
                flags as f32,
                layer as f32,
            ],
        }
    }
}

#[derive(Debug)]
struct StereoArrayPipelines {
    bgl: wgpu::BindGroupLayout,
    slice_shader: wgpu::ShaderModule,
    slice_pipelines: HashMap<wgpu::TextureFormat, wgpu::RenderPipeline>,
    #[cfg(feature = "xr")]
    multiview_shader: Option<wgpu::ShaderModule>,
    #[cfg(feature = "xr")]
    multiview_pipelines: HashMap<wgpu::TextureFormat, wgpu::RenderPipeline>,
    cached_bgs: [Option<(wgpu::TextureView, wgpu::BindGroup)>; 2],
}

/// Reusable single-pass 12-tap directional edge-aware spatial upscaler + anti-ringing `RCAS`
/// sharpener (`SGSR 1 + FSR RCAS`) for 2D targets, [`super::EffectComposer`], and `2`-layer
/// `D2Array` / `VK_KHR_multiview` stereoscopic VR swapchains.
///
/// Requires only [`wgpu::Features::empty()`] and [`wgpu::Limits::downlevel_defaults()`], caches
/// bind groups and per-format pipelines to avoid per-frame churn, and supports Dynamic Resolution
/// Scaling sub-viewports (`src_extent` smaller than the backing texture).
#[derive(Debug)]
pub struct SpatialUpscalePass {
    bgl_2d: wgpu::BindGroupLayout,
    shader_2d: wgpu::ShaderModule,
    pipelines_2d: HashMap<wgpu::TextureFormat, wgpu::RenderPipeline>,
    /// Two uniform slots so stereo left/right or 2-layer slice passes encoded into one
    /// `CommandEncoder` never overwrite each other's parameters.
    ubos: [wgpu::Buffer; 2],
    cached_2d_bgs: [Option<(wgpu::TextureView, wgpu::BindGroup)>; 2],
    stereo_array: Option<StereoArrayPipelines>,
}

impl SpatialUpscalePass {
    /// Creates a [`SpatialUpscalePass`] and pre-compiles the default `2D` output format pipeline.
    pub fn new(device: &wgpu::Device) -> Self {
        let use_f16 = crate::context::supports_shader_f16(device);
        let body_2d = if use_f16 {
            format!("{SGSR_RCAS_COMMON_F16_WGSL}\n{SGSR_RCAS_2D_BODY_F16_WGSL}")
        } else {
            format!("{SGSR_RCAS_COMMON_WGSL}\n{SGSR_RCAS_2D_BODY_WGSL}")
        };
        let shader_2d = fullscreen_shader_maybe_f16(
            device,
            "relic-sgsr-rcas-2d-shader",
            None,
            use_f16,
            &body_2d,
        );
        let bgl_2d = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-sgsr-rcas-2d-bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::FRAGMENT),
                sampled_texture_entry(1),
            ],
        });
        let ubos = [
            uniform_buffer::<SgsrUniforms>(device, "relic-sgsr-rcas-ub-0"),
            uniform_buffer::<SgsrUniforms>(device, "relic-sgsr-rcas-ub-1"),
        ];
        let mut this = Self {
            bgl_2d,
            shader_2d,
            pipelines_2d: HashMap::new(),
            ubos,
            cached_2d_bgs: [None, None],
            stereo_array: None,
        };
        this.prepare_format(device, DEFAULT_COLOR_FORMAT);
        this
    }

    /// Pre-compiles the 2D `SGSR + RCAS` pipeline for `dst_format` if not already cached.
    pub fn prepare_format(&mut self, device: &wgpu::Device, dst_format: wgpu::TextureFormat) {
        if self.pipelines_2d.contains_key(&dst_format) {
            return;
        }
        let pipe = fullscreen_pipeline(
            device,
            "relic-sgsr-rcas-2d-pipeline",
            &self.bgl_2d,
            &self.shader_2d,
            "fs_sgsr_rcas",
            dst_format,
        );
        self.pipelines_2d.insert(dst_format, pipe);
    }

    /// Drops cached bind-group references while keeping all compiled pipelines and uniform buffers
    /// warm.
    pub fn clear_cached_views(&mut self) {
        self.cached_2d_bgs = [None, None];
        if let Some(arr) = &mut self.stereo_array {
            arr.cached_bgs = [None, None];
        }
    }

    /// Upscales and/or sharpens `src_view` (active rendered region `src_extent`) into `dst`
    /// (`OffscreenTarget`) using `config` in a single fragment pass.
    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        src_view: &wgpu::TextureView,
        src_extent: (u32, u32),
        config: UpscaleConfig,
        dst: &OffscreenTarget,
    ) {
        self.encode_to_view(
            device,
            queue,
            encoder,
            None,
            src_view,
            src_extent,
            config,
            dst.resolve_view(),
            dst.formats().color,
            (dst.width(), dst.height()),
            false,
        );
    }

    /// Upscales and/or sharpens `src_view` (active rendered region `src_extent`) into an arbitrary
    /// `1×` destination `dst_view` (`dst_format`, `dst_extent`) in a single fragment pass.
    ///
    /// Pass `encode_srgb = true` only when writing linear RGB into a non-sRGB texture format that
    /// expects manual sRGB encoding; pass `false` for hardware `*Srgb` surfaces and linear targets.
    #[expect(
        clippy::too_many_arguments,
        reason = "explicit GPU context, optional staging belt, source view/extent, upscale config, and destination view metadata"
    )]
    pub fn encode_to_view(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        belt: Option<&mut crate::upload::StagingBelt>,
        src_view: &wgpu::TextureView,
        src_extent: (u32, u32),
        config: UpscaleConfig,
        dst_view: &wgpu::TextureView,
        dst_format: wgpu::TextureFormat,
        dst_extent: (u32, u32),
        encode_srgb: bool,
    ) {
        self.encode_slot_timed(
            0,
            device,
            queue,
            encoder,
            belt,
            src_view,
            src_extent,
            config,
            dst_view,
            dst_format,
            dst_extent,
            encode_srgb,
            None,
        );
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal helper adding uniform-slot selection and optional GPU timestamp writes"
    )]
    pub(super) fn encode_slot_timed(
        &mut self,
        slot: usize,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        belt: Option<&mut crate::upload::StagingBelt>,
        src_view: &wgpu::TextureView,
        src_extent: (u32, u32),
        config: UpscaleConfig,
        dst_view: &wgpu::TextureView,
        dst_format: wgpu::TextureFormat,
        dst_extent: (u32, u32),
        encode_srgb: bool,
        timestamps: Option<wgpu::RenderPassTimestampWrites<'_>>,
    ) {
        let slot = slot & 1;
        self.prepare_format(device, dst_format);
        let u = SgsrUniforms::new(src_extent, dst_extent, config, encode_srgb, 0);
        crate::upload::write_buffer_maybe_belt(
            queue,
            encoder,
            belt,
            &self.ubos[slot],
            0,
            bytemuck::bytes_of(&u),
        );
        let needs_bg = self.cached_2d_bgs[slot]
            .as_ref()
            .is_none_or(|(v, _)| v != src_view);
        if needs_bg {
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("relic-sgsr-rcas-2d-bg"),
                layout: &self.bgl_2d,
                entries: &[buffer_entry(0, &self.ubos[slot]), view_entry(1, src_view)],
            });
            self.cached_2d_bgs[slot] = Some((src_view.clone(), bg));
        }
        let (Some(pipe), Some((_, bg))) = (
            self.pipelines_2d.get(&dst_format),
            self.cached_2d_bgs[slot].as_ref(),
        ) else {
            return;
        };
        fullscreen_pass(
            encoder,
            "relic-sgsr-rcas-pass",
            dst_view,
            pipe,
            bg,
            timestamps,
        );
    }

    fn ensure_stereo_array(&mut self, device: &wgpu::Device) -> &mut StereoArrayPipelines {
        self.stereo_array.get_or_insert_with(|| {
            let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("relic-sgsr-rcas-array-bgl"),
                entries: &[
                    uniform_entry(0, wgpu::ShaderStages::FRAGMENT),
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2Array,
                            multisampled: false,
                        },
                        count: None,
                    },
                ],
            });
            let use_f16 = crate::context::supports_shader_f16(device);
            let (common, arr_helper) = if use_f16 {
                (SGSR_RCAS_COMMON_F16_WGSL, SGSR_RCAS_ARRAY_HELPER_F16_WGSL)
            } else {
                (SGSR_RCAS_COMMON_WGSL, SGSR_RCAS_ARRAY_HELPER_WGSL)
            };
            let slice_body = format!("{common}\n{arr_helper}\n{SGSR_RCAS_ARRAY_SLICE_ENTRY_WGSL}");
            let slice_shader = fullscreen_shader_maybe_f16(
                device,
                "relic-sgsr-rcas-slice-shader",
                None,
                use_f16,
                &slice_body,
            );
            #[cfg(feature = "xr")]
            let multiview_shader = crate::supports_multiview(device).then(|| {
                let mv_body = format!("{common}\n{arr_helper}\n{SGSR_RCAS_MULTIVIEW_ENTRY_WGSL}");
                fullscreen_shader_maybe_f16(
                    device,
                    "relic-sgsr-rcas-mv-shader",
                    None,
                    use_f16,
                    &mv_body,
                )
            });
            StereoArrayPipelines {
                bgl,
                slice_shader,
                slice_pipelines: HashMap::new(),
                #[cfg(feature = "xr")]
                multiview_shader,
                #[cfg(feature = "xr")]
                multiview_pipelines: HashMap::new(),
                cached_bgs: [None, None],
            }
        })
    }

    /// Portable (`wgpu::Features::empty()`) stereoscopic `2`-layer `D2Array` upscaler: reconstructs
    /// layer `0` (left eye) and layer `1` (right eye) from `src_array_view` (`src_extent`, e.g.
    /// `0.50×–0.75×` internal VR scale or DRS sub-viewport) into `dst_left_view` and
    /// `dst_right_view` (`dst_extent`).
    #[expect(
        clippy::too_many_arguments,
        reason = "explicit GPU context, stereo array source view/extent, upscale config, and left/right destination slice views"
    )]
    pub fn encode_stereo_array_layers(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        src_array_view: &wgpu::TextureView,
        src_extent: (u32, u32),
        config: UpscaleConfig,
        dst_left_view: &wgpu::TextureView,
        dst_right_view: &wgpu::TextureView,
        dst_format: wgpu::TextureFormat,
        dst_extent: (u32, u32),
        encode_srgb: bool,
    ) {
        let ubos = self.ubos.clone();
        let arr = self.ensure_stereo_array(device);
        arr.slice_pipelines.entry(dst_format).or_insert_with(|| {
            fullscreen_pipeline(
                device,
                "relic-sgsr-rcas-slice-pipeline",
                &arr.bgl,
                &arr.slice_shader,
                "fs_sgsr_rcas_slice",
                dst_format,
            )
        });
        for (eye, dst_view) in [(0_usize, dst_left_view), (1_usize, dst_right_view)] {
            let u = SgsrUniforms::new(src_extent, dst_extent, config, encode_srgb, eye as u32);
            queue.write_buffer(&ubos[eye], 0, bytemuck::bytes_of(&u));
            let needs_bg = arr.cached_bgs[eye]
                .as_ref()
                .is_none_or(|(v, _)| v != src_array_view);
            if needs_bg {
                let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("relic-sgsr-rcas-array-bg"),
                    layout: &arr.bgl,
                    entries: &[buffer_entry(0, &ubos[eye]), view_entry(1, src_array_view)],
                });
                arr.cached_bgs[eye] = Some((src_array_view.clone(), bg));
            }
            if let (Some(pipe), Some((_, bg))) = (
                arr.slice_pipelines.get(&dst_format),
                arr.cached_bgs[eye].as_ref(),
            ) {
                fullscreen_pass(
                    encoder,
                    "relic-sgsr-rcas-eye-pass",
                    dst_view,
                    pipe,
                    bg,
                    None,
                );
            }
        }
    }

    /// Single-pass `VK_KHR_multiview` (`multiview_mask = 0b11`) stereoscopic `2`-layer `D2Array`
    /// upscaler (`feature = "xr"`): upscales and sharpens both VR eye layers simultaneously in a
    /// single render pass when [`crate::supports_multiview`] is enabled on `device`.
    ///
    /// Returns `false` if `device` was not created with multiview support (use
    /// [`Self::encode_stereo_texture`] for automatic fallback to
    /// [`Self::encode_stereo_array_layers`]).
    #[cfg(feature = "xr")]
    #[expect(
        clippy::too_many_arguments,
        reason = "explicit GPU context, 2-layer D2Array source/destination views, extents, config, and format"
    )]
    pub fn encode_multiview_array(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        src_array_view: &wgpu::TextureView,
        src_extent: (u32, u32),
        config: UpscaleConfig,
        dst_array_view: &wgpu::TextureView,
        dst_format: wgpu::TextureFormat,
        dst_extent: (u32, u32),
        encode_srgb: bool,
    ) -> bool {
        if !crate::supports_multiview(device) {
            return false;
        }
        let ubo0 = self.ubos[0].clone();
        let arr = self.ensure_stereo_array(device);
        let Some(mv_shader) = arr.multiview_shader.as_ref() else {
            return false;
        };
        if !arr.multiview_pipelines.contains_key(&dst_format) {
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("relic-sgsr-rcas-mv-pl"),
                bind_group_layouts: &[Some(&arr.bgl)],
                immediate_size: 0,
            });
            let pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("relic-sgsr-rcas-mv-pipeline"),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: mv_shader,
                    entry_point: Some("vs_fullscreen"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: mv_shader,
                    entry_point: Some("fs_sgsr_rcas_multiview"),
                    compilation_options: Default::default(),
                    targets: &color_target(dst_format, None),
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: crate::xr::STEREO_MULTIVIEW_MASK,
                cache: None,
            });
            arr.multiview_pipelines.insert(dst_format, pipe);
        }
        let u = SgsrUniforms::new(src_extent, dst_extent, config, encode_srgb, 0);
        queue.write_buffer(&ubo0, 0, bytemuck::bytes_of(&u));
        let needs_bg = arr.cached_bgs[0]
            .as_ref()
            .is_none_or(|(v, _)| v != src_array_view);
        if needs_bg {
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("relic-sgsr-rcas-mv-bg"),
                layout: &arr.bgl,
                entries: &[buffer_entry(0, &ubo0), view_entry(1, src_array_view)],
            });
            arr.cached_bgs[0] = Some((src_array_view.clone(), bg));
        }
        let (Some(pipe), Some((_, bg))) = (
            arr.multiview_pipelines.get(&dst_format),
            arr.cached_bgs[0].as_ref(),
        ) else {
            return false;
        };
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("relic-sgsr-rcas-multiview-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: dst_array_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: crate::xr::STEREO_MULTIVIEW_MASK,
        });
        pass.set_pipeline(pipe);
        pass.set_bind_group(0, bg, &[]);
        pass.draw(0..3, 0..1);
        true
    }

    /// Turnkey stereoscopic VR `2`-layer swapchain upscaler (`feature = "xr"`): upscales and
    /// `RCAS`-sharpens both eye layers from `src_array_view` (`src_extent`, e.g. `0.50×–0.75×`
    /// internal scale) into `dst_array_texture` (`dst_extent`), using a single
    /// `VK_KHR_multiview` pass when supported on `device` and falling back cleanly to per-eye
    /// layer passes under `wgpu::Features::empty()`.
    #[cfg(feature = "xr")]
    #[expect(
        clippy::too_many_arguments,
        reason = "explicit GPU context, 2-layer D2Array source view, destination swapchain texture, extents, and upscale config"
    )]
    pub fn encode_stereo_texture(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        src_array_view: &wgpu::TextureView,
        src_extent: (u32, u32),
        config: UpscaleConfig,
        dst_array_texture: &wgpu::Texture,
        dst_format: wgpu::TextureFormat,
        dst_extent: (u32, u32),
        encode_srgb: bool,
    ) {
        if crate::supports_multiview(device) {
            let dst_array_view = dst_array_texture.create_view(&wgpu::TextureViewDescriptor {
                label: Some("relic-sgsr-rcas-mv-dst"),
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                base_array_layer: 0,
                array_layer_count: Some(2),
                ..Default::default()
            });
            if self.encode_multiview_array(
                device,
                queue,
                encoder,
                src_array_view,
                src_extent,
                config,
                &dst_array_view,
                dst_format,
                dst_extent,
                encode_srgb,
            ) {
                return;
            }
        }
        let left_view = dst_array_texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("relic-sgsr-rcas-dst-left"),
            dimension: Some(wgpu::TextureViewDimension::D2),
            base_array_layer: 0,
            array_layer_count: Some(1),
            ..Default::default()
        });
        let right_view = dst_array_texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("relic-sgsr-rcas-dst-right"),
            dimension: Some(wgpu::TextureViewDimension::D2),
            base_array_layer: 1,
            array_layer_count: Some(1),
            ..Default::default()
        });
        self.encode_stereo_array_layers(
            device,
            queue,
            encoder,
            src_array_view,
            src_extent,
            config,
            &left_view,
            &right_view,
            dst_format,
            dst_extent,
            encode_srgb,
        );
    }
}

/// Lazy [`super::EffectComposer`] stage wrapping [`SpatialUpscalePass`] and an optional
/// internal-size LDR ping-pong target (allocated only when FXAA, SMAA, or Cinematic post-FX
/// precedes spatial upscaling).
#[derive(Debug)]
pub(super) struct SpatialUpscaleStage {
    pub(super) pass: SpatialUpscalePass,
    ldr_intermediate: Option<Attachment>,
}

impl SpatialUpscaleStage {
    pub(super) fn new(device: &wgpu::Device) -> Self {
        Self {
            pass: SpatialUpscalePass::new(device),
            ldr_intermediate: None,
        }
    }

    pub(super) fn prepare_intermediate(
        &mut self,
        device: &wgpu::Device,
        needs_intermediate: bool,
        width: u32,
        height: u32,
    ) {
        if !needs_intermediate {
            if self.ldr_intermediate.take().is_some() {
                self.pass.clear_cached_views();
            }
            return;
        }
        let (w, h) = (width.max(1), height.max(1));
        let matches = self
            .ldr_intermediate
            .as_ref()
            .is_some_and(|a| a.width == w && a.height == h);
        if !matches {
            self.ldr_intermediate = Some(Attachment::new(
                device,
                "relic-upscale-ldr",
                w,
                h,
                FXAA_INTERMEDIATE_FORMAT,
            ));
            self.pass.clear_cached_views();
        }
    }

    pub(super) fn intermediate_view(&self) -> Option<&wgpu::TextureView> {
        self.ldr_intermediate.as_ref().map(|a| &a.view)
    }

    pub(super) fn release(&mut self) {
        self.ldr_intermediate = None;
        self.pass.clear_cached_views();
    }

    pub(super) fn has_attachments(&self) -> bool {
        self.ldr_intermediate.is_some()
    }

    pub(super) fn bytes(&self) -> u64 {
        self.ldr_intermediate.as_ref().map_or(0, Attachment::bytes)
    }
}
