//! GPU pipelines and transient `Rgba16Float` / tile-queue buffers for `16×16` compute tile
//! classification (`cs_visbuf_classify`), 3-class indirect deferred visibility-buffer shading
//! (`cs_visbuf_shade`), and color + depth compositing (`--features compute`).

use relic_core::{MeshletMaterialClass, MeshletVisDebugMode};

use crate::context::{TargetFormats, color_target, supports_compute, supports_subgroups};
use crate::irradiance_volume::IRRADIANCE_VOLUME_BINDING;
use crate::light_clusters::LIGHT_CLUSTER_BINDING;
use crate::mesh::{
    SPOT_GOBO_BINDING, SPOT_GOBO_SAMPLER_BINDING, SceneBindGroupKey, SharedMeshResources,
};

use super::visbuf_classify_wgsl::{
    VISBUF_TILE_SIZE, VisClassifyUniforms, build_visbuf_classify_wgsl,
};
use super::visbuf_shade_wgsl::{VISBUF_COMPOSITE_WGSL, VisShadeUniforms, build_visbuf_shade_wgsl};

const CTRL_STATS_BYTES: u64 = 80;
const STATS_BYTE_OFFSET: u64 = 64;

fn storage_ro_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn storage_rw_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: false },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn compute_tex_entry(
    binding: u32,
    sample_type: wgpu::TextureSampleType,
    view_dimension: wgpu::TextureViewDimension,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type,
            view_dimension,
            multisampled: false,
        },
        count: None,
    }
}

fn compute_sampler_entry(binding: u32, ty: wgpu::SamplerBindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Sampler(ty),
        count: None,
    }
}

fn bg_buf(binding: u32, buf: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buf.as_entire_binding(),
    }
}

fn bg_tex(binding: u32, view: &wgpu::TextureView) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::TextureView(view),
    }
}

fn bg_samp(binding: u32, s: &wgpu::Sampler) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::Sampler(s),
    }
}

/// GPU state for `16×16` compute tile classification and 3-class deferred visibility-buffer
/// shading.
#[derive(Debug)]
pub(super) struct VisBufferTilePipeline {
    formats: TargetFormats,
    uses_subgroups: bool,
    classify_bgl: wgpu::BindGroupLayout,
    classify_pipeline: wgpu::ComputePipeline,
    classify_u_buf: wgpu::Buffer,
    compute_scene_bgl: wgpu::BindGroupLayout,
    shade_bgl: wgpu::BindGroupLayout,
    shade_pipelines: [wgpu::ComputePipeline; 3],
    debug_shade_pipeline: wgpu::ComputePipeline,
    shade_u_buf: wgpu::Buffer,
    composite_bgl: wgpu::BindGroupLayout,
    composite_layout: wgpu::PipelineLayout,
    composite_shader: wgpu::ShaderModule,
    composite_pipeline: wgpu::RenderPipeline,
    tile_work_buf: wgpu::Buffer,
    tile_cap: u32,
    ctrl_stats_buf: wgpu::Buffer,
    shaded_size: (u32, u32),
    shaded_tex: Option<wgpu::Texture>,
    shaded_view: Option<wgpu::TextureView>,
    cached_scene_bg: Option<(SceneBindGroupKey, wgpu::BindGroup)>,
    classify_bg: Option<wgpu::BindGroup>,
    shade_bg: Option<wgpu::BindGroup>,
    composite_bg: Option<wgpu::BindGroup>,
    pub(super) classified_this_frame: bool,
    pub(super) shaded_in_compute_this_frame: bool,
}

impl VisBufferTilePipeline {
    /// Returns `Some` when `device` supports compute shaders and `>= 7` compute storage buffers.
    pub(super) fn try_new(device: &wgpu::Device, formats: TargetFormats) -> Option<Self> {
        let limits = device.limits();
        if !supports_compute(device)
            || limits.max_storage_buffers_per_shader_stage < 7
            || limits.max_storage_textures_per_shader_stage < 1
            || limits.max_compute_invocations_per_workgroup < 256
        {
            return None;
        }
        let uses_subgroups = supports_subgroups(device);

        let classify_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-visbuf-classify-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(std::mem::size_of::<
                            VisClassifyUniforms,
                        >() as u64),
                    },
                    count: None,
                },
                compute_tex_entry(
                    1,
                    wgpu::TextureSampleType::Uint,
                    wgpu::TextureViewDimension::D2,
                ),
                storage_ro_entry(2),
                storage_ro_entry(3),
                storage_ro_entry(4),
                storage_rw_entry(5),
                storage_rw_entry(6),
            ],
        });
        let classify_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-visbuf-classify-pl"),
            bind_group_layouts: &[Some(&classify_bgl)],
            immediate_size: 0,
        });
        let classify_src = build_visbuf_classify_wgsl(uses_subgroups);
        let classify_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-visbuf-classify-wgsl"),
            source: wgpu::ShaderSource::Wgsl(classify_src.into()),
        });
        let classify_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("relic-visbuf-classify-pipe"),
            layout: Some(&classify_pl),
            module: &classify_mod,
            entry_point: Some("cs_visbuf_classify"),
            compilation_options: Default::default(),
            cache: None,
        });

        let float_tex = wgpu::TextureSampleType::Float { filterable: true };
        let compute_scene_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-visbuf-compute-scene-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                compute_tex_entry(
                    1,
                    wgpu::TextureSampleType::Depth,
                    wgpu::TextureViewDimension::D2,
                ),
                compute_sampler_entry(2, wgpu::SamplerBindingType::Comparison),
                compute_sampler_entry(3, wgpu::SamplerBindingType::Filtering),
                compute_tex_entry(4, float_tex, wgpu::TextureViewDimension::Cube),
                compute_tex_entry(5, float_tex, wgpu::TextureViewDimension::Cube),
                compute_tex_entry(6, float_tex, wgpu::TextureViewDimension::D2Array),
                compute_tex_entry(7, float_tex, wgpu::TextureViewDimension::D2),
                compute_tex_entry(
                    LIGHT_CLUSTER_BINDING,
                    wgpu::TextureSampleType::Uint,
                    wgpu::TextureViewDimension::D2,
                ),
                compute_tex_entry(SPOT_GOBO_BINDING, float_tex, wgpu::TextureViewDimension::D2),
                compute_tex_entry(
                    IRRADIANCE_VOLUME_BINDING,
                    float_tex,
                    wgpu::TextureViewDimension::D2,
                ),
                compute_sampler_entry(
                    SPOT_GOBO_SAMPLER_BINDING,
                    wgpu::SamplerBindingType::Filtering,
                ),
                #[cfg(feature = "virtual-shadows")]
                wgpu::BindGroupLayoutEntry {
                    binding: crate::virtual_shadows::VSM_UNIFORM_BINDING,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let shade_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-visbuf-shade-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(
                            std::mem::size_of::<VisShadeUniforms>() as u64,
                        ),
                    },
                    count: None,
                },
                compute_tex_entry(
                    1,
                    wgpu::TextureSampleType::Uint,
                    wgpu::TextureViewDimension::D2,
                ),
                storage_ro_entry(2),
                storage_ro_entry(3),
                storage_ro_entry(4),
                storage_ro_entry(5),
                storage_ro_entry(6),
                storage_ro_entry(7),
                storage_ro_entry(8),
                wgpu::BindGroupLayoutEntry {
                    binding: 9,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba16Float,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
            ],
        });
        let shade_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-visbuf-shade-pl"),
            bind_group_layouts: &[Some(&compute_scene_bgl), Some(&shade_bgl)],
            immediate_size: 0,
        });

        let make_shade_pipe = |label: &str, cls: Option<MeshletMaterialClass>| {
            let src = build_visbuf_shade_wgsl(cls);
            let module = crate::shader_module::create(device, label, &src, None, None);
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&shade_pl),
                module: &module,
                entry_point: Some("cs_visbuf_shade"),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let shade_pipelines = [
            make_shade_pipe(
                "relic-visbuf-shade-opaque-pbr",
                Some(MeshletMaterialClass::OpaquePbr),
            ),
            make_shade_pipe(
                "relic-visbuf-shade-clearcoat-metal",
                Some(MeshletMaterialClass::ClearcoatMetal),
            ),
            make_shade_pipe(
                "relic-visbuf-shade-emissive-detail",
                Some(MeshletMaterialClass::EmissiveDetail),
            ),
        ];
        let debug_shade_pipeline = make_shade_pipe("relic-visbuf-shade-debug", None);

        let composite_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-visbuf-composite-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Uint,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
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
        let composite_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-visbuf-composite-pl"),
            bind_group_layouts: &[Some(&composite_bgl)],
            immediate_size: 0,
        });
        let composite_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-visbuf-composite-wgsl"),
            source: wgpu::ShaderSource::Wgsl(VISBUF_COMPOSITE_WGSL.into()),
        });
        let composite_pipeline =
            Self::create_composite_pipeline(device, &composite_layout, &composite_shader, formats);

        let classify_u_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-visbuf-classify-u"),
            size: std::mem::size_of::<VisClassifyUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let shade_u_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-visbuf-shade-u"),
            size: std::mem::size_of::<VisShadeUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let tile_cap = 1_024_u32;
        let tile_work_buf = Self::alloc_tile_work(device, tile_cap);
        let ctrl_stats_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-visbuf-tile-ctrl-stats"),
            size: CTRL_STATS_BYTES,
            usage: wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        Some(Self {
            formats,
            uses_subgroups,
            classify_bgl,
            classify_pipeline,
            classify_u_buf,
            compute_scene_bgl,
            shade_bgl,
            shade_pipelines,
            debug_shade_pipeline,
            shade_u_buf,
            composite_bgl,
            composite_layout,
            composite_shader,
            composite_pipeline,
            tile_work_buf,
            tile_cap,
            ctrl_stats_buf,
            shaded_size: (0, 0),
            shaded_tex: None,
            shaded_view: None,
            cached_scene_bg: None,
            classify_bg: None,
            shade_bg: None,
            composite_bg: None,
            classified_this_frame: false,
            shaded_in_compute_this_frame: false,
        })
    }

    #[inline]
    pub(super) const fn uses_subgroups(&self) -> bool {
        self.uses_subgroups
    }

    fn alloc_tile_work(device: &wgpu::Device, tile_cap: u32) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-visbuf-tile-work"),
            size: u64::from(tile_cap.max(64)) * 5 * 4,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        })
    }

    fn create_composite_pipeline(
        device: &wgpu::Device,
        layout: &wgpu::PipelineLayout,
        shader: &wgpu::ShaderModule,
        formats: TargetFormats,
    ) -> wgpu::RenderPipeline {
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("relic-visbuf-composite-pipe"),
            layout: Some(layout),
            vertex: wgpu::VertexState {
                module: shader,
                entry_point: Some("vs_visbuf_composite"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: shader,
                entry_point: Some("fs_visbuf_composite"),
                compilation_options: Default::default(),
                targets: &color_target(formats.color, None),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: formats.depth,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: formats.samples,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            multiview_mask: None,
            cache: None,
        })
    }

    pub(super) fn ensure_formats(&mut self, device: &wgpu::Device, formats: TargetFormats) {
        if self.formats != formats {
            self.formats = formats;
            self.composite_pipeline = Self::create_composite_pipeline(
                device,
                &self.composite_layout,
                &self.composite_shader,
                formats,
            );
        }
    }

    pub(super) fn invalidate_bindings(&mut self) {
        self.classify_bg = None;
        self.shade_bg = None;
        self.composite_bg = None;
    }

    pub(super) fn release_transient_targets(&mut self) {
        self.shaded_tex = None;
        self.shaded_view = None;
        self.shaded_size = (0, 0);
        self.invalidate_bindings();
    }

    pub(super) fn clear_frame(&mut self) {
        self.classified_this_frame = false;
        self.shaded_in_compute_this_frame = false;
    }

    pub(super) fn ensure_targets(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        let size = (width.max(1), height.max(1));
        let tiles_x = size.0.div_ceil(VISBUF_TILE_SIZE);
        let tiles_y = size.1.div_ceil(VISBUF_TILE_SIZE);
        let num_tiles = tiles_x.saturating_mul(tiles_y).max(1);
        if num_tiles > self.tile_cap {
            self.tile_cap = num_tiles.next_power_of_two().max(256);
            self.tile_work_buf = Self::alloc_tile_work(device, self.tile_cap);
            self.classify_bg = None;
            self.shade_bg = None;
        }
        if self.shaded_size == size && self.shaded_tex.is_some() {
            return;
        }
        let shaded_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("relic-visbuf-shaded-rgba16f"),
            size: wgpu::Extent3d {
                width: size.0,
                height: size.1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let shaded_view = shaded_tex.create_view(&wgpu::TextureViewDescriptor::default());
        self.shaded_tex = Some(shaded_tex);
        self.shaded_view = Some(shaded_view);
        self.shaded_size = size;
        self.shade_bg = None;
        self.composite_bg = None;
    }

    fn ensure_scene_bg(
        &mut self,
        device: &wgpu::Device,
        scene_uniform_buf: &wgpu::Buffer,
        scene_key: &SceneBindGroupKey,
    ) {
        if self
            .cached_scene_bg
            .as_ref()
            .is_some_and(|(k, _)| k == scene_key)
        {
            return;
        }
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-visbuf-compute-scene-bg"),
            layout: &self.compute_scene_bgl,
            entries: &[
                bg_buf(0, scene_uniform_buf),
                bg_tex(1, &scene_key.shadow_view),
                bg_samp(2, &scene_key.shadow_sampler),
                bg_samp(3, &scene_key.ibl_sampler),
                bg_tex(4, &scene_key.irr_view),
                bg_tex(5, &scene_key.pref_view),
                bg_tex(6, &scene_key.lut_view),
                bg_tex(7, &scene_key.grab_view),
                bg_tex(LIGHT_CLUSTER_BINDING, &scene_key.clusters_view),
                bg_tex(SPOT_GOBO_BINDING, &scene_key.gobo_view),
                bg_tex(IRRADIANCE_VOLUME_BINDING, &scene_key.volume_view),
                bg_samp(SPOT_GOBO_SAMPLER_BINDING, &scene_key.gobo_sampler),
                #[cfg(feature = "virtual-shadows")]
                bg_buf(
                    crate::virtual_shadows::VSM_UNIFORM_BINDING,
                    &scene_key.vsm_buffer,
                ),
            ],
        });
        self.cached_scene_bg = Some((scene_key.clone(), bg));
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "binds visibility ID texture, unified DAG arena, pair/instance/draw/material tables, and scene lighting together"
    )]
    pub(super) fn encode_classify_and_shade(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        shared: &SharedMeshResources,
        scene_uniform_buf: &wgpu::Buffer,
        scene_key: Option<&SceneBindGroupKey>,
        vis_view: &wgpu::TextureView,
        vis_depth_view: &wgpu::TextureView,
        arena_verts: &wgpu::Buffer,
        arena_indices: &wgpu::Buffer,
        pairs_buf: &wgpu::Buffer,
        instances_buf: &wgpu::Buffer,
        draws_buf: &wgpu::Buffer,
        materials_buf: &wgpu::Buffer,
        material_count: u32,
        debug_mode: MeshletVisDebugMode,
        run_compute_shade: bool,
    ) {
        let (w, h) = (self.shaded_size.0.max(1), self.shaded_size.1.max(1));
        let tiles_x = w.div_ceil(VISBUF_TILE_SIZE);
        let tiles_y = h.div_ceil(VISBUF_TILE_SIZE);
        let num_tiles = tiles_x.saturating_mul(tiles_y).max(1);

        let cu = VisClassifyUniforms {
            dims: [w, h, tiles_x, tiles_y],
            params: [num_tiles, material_count.max(1), debug_mode.as_u32(), 0],
        };
        queue.write_buffer(&self.classify_u_buf, 0, bytemuck::bytes_of(&cu));

        let init_ctrl: [u32; 20] = [
            0, 1, 1, 0, // class 0 DispatchIndirectArgs
            0, 1, 1, 0, // class 1 DispatchIndirectArgs
            0, 1, 1, 0, // class 2 DispatchIndirectArgs
            0, 1, 1, 0, // debug   DispatchIndirectArgs
            0, 0, 0,
            0, // classified_tiles, skipped_empty_tiles, material_tile_dispatches, pad
        ];
        queue.write_buffer(&self.ctrl_stats_buf, 0, bytemuck::cast_slice(&init_ctrl));

        if self.classify_bg.is_none() {
            self.classify_bg = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("relic-visbuf-classify-bg"),
                layout: &self.classify_bgl,
                entries: &[
                    bg_buf(0, &self.classify_u_buf),
                    bg_tex(1, vis_view),
                    bg_buf(2, pairs_buf),
                    bg_buf(3, instances_buf),
                    bg_buf(4, materials_buf),
                    bg_buf(5, &self.tile_work_buf),
                    bg_buf(6, &self.ctrl_stats_buf),
                ],
            }));
        }

        let can_shade = run_compute_shade
            && shared.hook.is_none()
            && scene_key.is_some()
            && self.shaded_view.is_some();
        if can_shade {
            let (wf, hf) = (w as f32, h as f32);
            let su = VisShadeUniforms {
                viewport: [wf, hf, 1.0 / wf, 1.0 / hf],
                params: [
                    tiles_x,
                    num_tiles,
                    material_count.max(1),
                    debug_mode.as_u32(),
                ],
            };
            queue.write_buffer(&self.shade_u_buf, 0, bytemuck::bytes_of(&su));
            if let Some(skey) = scene_key {
                self.ensure_scene_bg(device, scene_uniform_buf, skey);
            }
            if self.shade_bg.is_none()
                && let Some(shaded_view) = self.shaded_view.as_ref()
            {
                self.shade_bg = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("relic-visbuf-shade-bg"),
                    layout: &self.shade_bgl,
                    entries: &[
                        bg_buf(0, &self.shade_u_buf),
                        bg_tex(1, vis_view),
                        bg_buf(2, arena_verts),
                        bg_buf(3, arena_indices),
                        bg_buf(4, pairs_buf),
                        bg_buf(5, instances_buf),
                        bg_buf(6, draws_buf),
                        bg_buf(7, materials_buf),
                        bg_buf(8, &self.tile_work_buf),
                        bg_tex(9, shaded_view),
                    ],
                }));
            }
            if self.composite_bg.is_none()
                && let Some(shaded_view) = self.shaded_view.as_ref()
            {
                self.composite_bg = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("relic-visbuf-composite-bg"),
                    layout: &self.composite_bgl,
                    entries: &[
                        bg_tex(0, vis_view),
                        bg_tex(1, shaded_view),
                        bg_tex(2, vis_depth_view),
                    ],
                }));
            }
        }

        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("relic-visbuf-tile-classify-and-shade"),
            timestamp_writes: None,
        });
        if let Some(cbg) = self.classify_bg.as_ref() {
            cpass.set_pipeline(&self.classify_pipeline);
            cpass.set_bind_group(0, cbg, &[]);
            cpass.dispatch_workgroups(tiles_x, tiles_y, 1);
            self.classified_this_frame = true;
        }
        if can_shade
            && let (Some((_, sbg)), Some(sh_bg)) =
                (self.cached_scene_bg.as_ref(), self.shade_bg.as_ref())
        {
            cpass.set_bind_group(0, sbg, &[]);
            cpass.set_bind_group(1, sh_bg, &[]);
            if debug_mode != MeshletVisDebugMode::Shaded {
                cpass.set_pipeline(&self.debug_shade_pipeline);
                cpass.dispatch_workgroups_indirect(&self.ctrl_stats_buf, 48);
            } else {
                for (c, pipe) in self.shade_pipelines.iter().enumerate() {
                    cpass.set_pipeline(pipe);
                    cpass.dispatch_workgroups_indirect(&self.ctrl_stats_buf, (c as u64) * 16);
                }
            }
            self.shaded_in_compute_this_frame = true;
        }
    }

    pub(super) fn draw_composite(&self, pass: &mut wgpu::RenderPass<'_>) -> bool {
        if !self.shaded_in_compute_this_frame {
            return false;
        }
        let Some(cbg) = self.composite_bg.as_ref() else {
            return false;
        };
        pass.set_pipeline(&self.composite_pipeline);
        pass.set_bind_group(0, cbg, &[]);
        pass.draw(0..3, 0..1);
        true
    }

    pub(super) fn read_tile_stats(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<(u32, u32, u32), crate::RenderError> {
        if !self.classified_this_frame {
            return Ok((0, 0, 0));
        }
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-visbuf-tile-stats-readback"),
            size: 16,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("relic-visbuf-tile-stats-copy"),
        });
        enc.copy_buffer_to_buffer(&self.ctrl_stats_buf, STATS_BYTE_OFFSET, &staging, 0, 16);
        queue.submit([enc.finish()]);

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            #[expect(
                clippy::let_underscore_must_use,
                reason = "receiver outlives poll; send error cannot be acted on inside callback"
            )]
            let _ = tx.send(res);
        });
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| crate::RenderError::Readback(e.to_string()))?;
        rx.recv()
            .map_err(|e| crate::RenderError::Readback(e.to_string()))?
            .map_err(|e| crate::RenderError::Readback(e.to_string()))?;

        let mapped = slice
            .get_mapped_range()
            .map_err(|e| crate::RenderError::Readback(e.to_string()))?;
        let words: &[u32] = bytemuck::cast_slice(&mapped);
        let out = (words[0], words[1], words[2]);
        drop(mapped);
        staging.unmap();
        Ok(out)
    }
}
