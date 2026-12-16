//! Shared PBR mesh bind-group layouts, fallback textures, dummy IBL/shadow resources, the area
//! light lookup table, and
//! on-demand pipeline caches shared across [`super::InstancedMeshPass`] batches (as well as
//! [`crate::SkinnedMeshPass`] and [`crate::VatMeshPass`] fallback resources).

use std::sync::{Arc, Mutex, OnceLock};

use bytemuck::Zeroable;
use relic_core::Camera;
use wgpu::util::DeviceExt;

use crate::area_light::{LtcLut, brdf_ltc_lut_entry};
use crate::context::{TargetFormats, color_target, uniform_entry};
use crate::ibl::{DummyIbl, IblEnvironment, sampled_cube_entry};
use crate::irradiance_volume::{
    IRRADIANCE_VOLUME_BINDING, LitFrameBindings, irradiance_volume_entry,
};
use crate::light_clusters::{LIGHT_CLUSTER_BINDING, cluster_texture_entry, create_cluster_texture};
use crate::shadow::{
    create_depth_texture, create_shadow_comparison_sampler, record_depth_clear_pass,
};
use crate::texture::{
    DefaultTextures, SurfaceDetailBinding, SurfaceDetailParams, SurfaceDetailUniform,
    create_surface_detail_bind_group, create_surface_detail_layout, sampled_texture_entry,
};

use super::lightmap_uv::{self, LIGHTMAP_UV_STRIDE};
use super::{
    GpuVertex, INSTANCE_ATTRS, InstanceData, LIGHTMAP_UV_ATTRS, MeshPipelineKey, MeshUniforms,
    SPOT_GOBO_BINDING, SPOT_GOBO_SAMPLER_BINDING, SceneBindGroupKey, SceneLighting, VERTEX_ATTRS,
    wgsl,
};

#[derive(Debug)]
pub(crate) struct SharedMeshResources {
    pub(crate) device: wgpu::Device,
    pub(crate) scene_bgl: wgpu::BindGroupLayout,
    pub(crate) defaults: DefaultTextures,
    dummy_ibl: OnceLock<DummyIbl>,
    ltc_lut: LtcLut,
    gobo_nearest_sampler: wgpu::Sampler,
    _dummy_shadow_texture: wgpu::Texture,
    dummy_shadow_view: wgpu::TextureView,
    dummy_shadow_sampler: wgpu::Sampler,
    dummy_shadow_init_cmd: Mutex<Option<wgpu::CommandBuffer>>,
    _dummy_clusters_texture: wgpu::Texture,
    dummy_clusters_view: wgpu::TextureView,
    no_lightmap_uvs: wgpu::Buffer,
    layout: wgpu::PipelineLayout,
    /// `@group(2)` layout of a material's surface detail, read only by the surface-detail
    /// shader variants.
    pub(crate) detail_bgl: wgpu::BindGroupLayout,
    /// [`Self::layout`] plus [`Self::detail_bgl`].
    detail_layout: wgpu::PipelineLayout,
    /// Surface-detail bind group with both layers off, for a surface-detail draw given none.
    no_detail_bg: wgpu::BindGroup,
    /// The lit shader variants, indexed by [`shader_index`]: cutouts that discard or write
    /// coverage, without and with surface detail (see [`wgsl::build_mesh_wgsl`]).
    shaders: [OnceLock<wgpu::ShaderModule>; 4],
}

/// Position of the lit shader variant with `coverage` edges and `detail` in
/// [`SharedMeshResources::shader`]'s cache.
const fn shader_index(coverage: bool, detail: bool) -> usize {
    (coverage as usize) | ((detail as usize) << 1)
}

impl SharedMeshResources {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let scene_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-mesh-scene-bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                sampled_cube_entry(4),
                sampled_cube_entry(5),
                brdf_ltc_lut_entry(),
                sampled_texture_entry(7),
                cluster_texture_entry(),
                sampled_texture_entry(SPOT_GOBO_BINDING),
                irradiance_volume_entry(),
                wgpu::BindGroupLayoutEntry {
                    binding: SPOT_GOBO_SAMPLER_BINDING,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let defaults = DefaultTextures::from_device(device);
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-mesh-pl"),
            bind_group_layouts: &[Some(&scene_bgl), Some(&defaults.layout)],
            immediate_size: 0,
        });
        let detail_bgl = create_surface_detail_layout(device);
        let detail_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-mesh-detail-pl"),
            bind_group_layouts: &[Some(&scene_bgl), Some(&defaults.layout), Some(&detail_bgl)],
            immediate_size: 0,
        });
        let no_detail = SurfaceDetailParams::new(device, &SurfaceDetailUniform::default());
        let no_detail_bg = create_surface_detail_bind_group(
            device,
            &detail_bgl,
            SurfaceDetailBinding {
                detail: None,
                placeholder: &defaults.white_linear,
                params: &no_detail,
            },
        );
        let (dummy_shadow_texture, dummy_shadow_view) =
            create_depth_texture(device, "relic-mesh-dummy-shadow", 1);
        let dummy_shadow_sampler = create_shadow_comparison_sampler(device);
        let mut init_enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("relic-mesh-dummy-shadow-init"),
        });
        record_depth_clear_pass(
            &mut init_enc,
            &dummy_shadow_view,
            "relic-mesh-dummy-shadow-clear",
        );

        let (dummy_clusters_texture, dummy_clusters_view) = create_cluster_texture(device, 1, 1);
        let gobo_nearest_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("relic-spot-gobo-nearest-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });

        Self {
            device: device.clone(),
            scene_bgl,
            defaults,
            dummy_ibl: OnceLock::new(),
            ltc_lut: LtcLut::new(device),
            gobo_nearest_sampler,
            _dummy_shadow_texture: dummy_shadow_texture,
            dummy_shadow_view,
            dummy_shadow_sampler,
            dummy_shadow_init_cmd: Mutex::new(Some(init_enc.finish())),
            _dummy_clusters_texture: dummy_clusters_texture,
            dummy_clusters_view,
            no_lightmap_uvs: lightmap_uv::create_empty_buffer(device),
            layout,
            detail_bgl,
            detail_layout,
            no_detail_bg,
            shaders: std::array::from_fn(|_| OnceLock::new()),
        }
    }

    /// The surface-detail bind group with both layers off.
    pub(crate) fn no_detail_bind_group(&self) -> &wgpu::BindGroup {
        &self.no_detail_bg
    }

    pub(crate) fn dummy_ibl(&self) -> &DummyIbl {
        self.dummy_ibl.get_or_init(|| DummyIbl::new(&self.device))
    }

    /// Zeroed lightmap UV stream for batches whose mesh has none.
    #[inline]
    pub(crate) fn no_lightmap_uvs(&self) -> &wgpu::Buffer {
        &self.no_lightmap_uvs
    }

    /// Placeholder cluster-mask view for passes that visit every light.
    pub(crate) fn dummy_clusters_view(&self) -> &wgpu::TextureView {
        &self.dummy_clusters_view
    }

    /// `ClampToEdge` sampler for spotlight gobo projection (`Nearest` or trilinear `Linear`).
    pub(crate) fn gobo_sampler(&self, nearest: bool) -> &wgpu::Sampler {
        if nearest {
            &self.gobo_nearest_sampler
        } else {
            self.dummy_ibl().sampler()
        }
    }

    pub(crate) fn create_default_scene_bg(
        &self,
        label: &str,
        uniform_buf: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        let dummy_ibl = self.dummy_ibl();
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: &self.scene_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&self.dummy_shadow_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.dummy_shadow_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(dummy_ibl.sampler()),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(dummy_ibl.irradiance_view()),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(dummy_ibl.prefiltered_view()),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(self.ltc_lut.view()),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(dummy_ibl.grab_view()),
                },
                wgpu::BindGroupEntry {
                    binding: LIGHT_CLUSTER_BINDING,
                    resource: wgpu::BindingResource::TextureView(&self.dummy_clusters_view),
                },
                wgpu::BindGroupEntry {
                    binding: SPOT_GOBO_BINDING,
                    resource: wgpu::BindingResource::TextureView(self.defaults.white_linear.view()),
                },
                wgpu::BindGroupEntry {
                    binding: IRRADIANCE_VOLUME_BINDING,
                    resource: wgpu::BindingResource::TextureView(dummy_ibl.grab_view()),
                },
                wgpu::BindGroupEntry {
                    binding: SPOT_GOBO_SAMPLER_BINDING,
                    resource: wgpu::BindingResource::Sampler(dummy_ibl.sampler()),
                },
            ],
        })
    }

    /// The lit shader module: the one that discards below the alpha cutoff, or with
    /// `coverage` the one that turns cutout edges into multisample coverage; with `detail` the
    /// one that also reads the material's detail map and parallax height.
    fn shader(&self, coverage: bool, detail: bool) -> &wgpu::ShaderModule {
        let label = match (coverage, detail) {
            (false, false) => "relic-mesh-shader",
            (true, false) => "relic-mesh-coverage-shader",
            (false, true) => "relic-mesh-detail-shader",
            (true, true) => "relic-mesh-coverage-detail-shader",
        };
        self.shaders[shader_index(coverage, detail)].get_or_init(|| {
            let mesh_wgsl = wgsl::build_mesh_wgsl_variant(coverage, detail);
            self.device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some(label),
                    source: wgpu::ShaderSource::Wgsl(mesh_wgsl.into()),
                })
        })
    }

    pub(crate) fn flush_fallback_init(&self, queue: &wgpu::Queue) {
        self.defaults.ensure_uploaded_shared(queue);
        self.ltc_lut.ensure_uploaded(queue);
        if let Some(dummy_ibl) = self.dummy_ibl.get() {
            dummy_ibl.ensure_initialized_shared(queue);
        }
        let cmd = match self.dummy_shadow_init_cmd.lock() {
            Ok(mut guard) => guard.take(),
            Err(poisoned) => poisoned.into_inner().take(),
        };
        if let Some(cmd) = cmd {
            queue.submit([cmd]);
        }
    }
}

/// Blend of a pipeline with coverage edges: the colour replaces what is there, as on any opaque
/// pipeline, and the alpha that drove the coverage is composited over the alpha already stored,
/// so a cutout edge leaves an opaque target opaque.
const COVERAGE_BLEND: wgpu::BlendState = wgpu::BlendState {
    color: wgpu::BlendComponent::REPLACE,
    alpha: wgpu::BlendComponent::OVER,
};

#[derive(Debug)]
pub(crate) struct SharedMeshPipelines {
    resources: Arc<SharedMeshResources>,
    formats: TargetFormats,
    /// One per [`MeshPipelineKey::index`], repeated per lit shader variant in
    /// [`shader_index`] order.
    pipelines: [OnceLock<wgpu::RenderPipeline>; 4 * MeshPipelineKey::KEY_COUNT],
}

impl SharedMeshPipelines {
    pub(crate) fn new(device: &wgpu::Device, formats: TargetFormats) -> Self {
        Self::with_resources(Arc::new(SharedMeshResources::new(device)), formats)
    }

    pub(crate) fn with_resources(
        resources: Arc<SharedMeshResources>,
        formats: TargetFormats,
    ) -> Self {
        Self {
            resources,
            formats,
            pipelines: std::array::from_fn(|_| OnceLock::new()),
        }
    }

    #[inline]
    pub(crate) fn resources(&self) -> &Arc<SharedMeshResources> {
        &self.resources
    }

    #[inline]
    pub(crate) fn pipeline_slot(&self, key: MeshPipelineKey) -> usize {
        let coverage = key.covers(self.formats.samples);
        let detail = key.surface_detail;
        key.index() + shader_index(coverage, detail) * MeshPipelineKey::KEY_COUNT
    }

    #[inline]
    pub(crate) fn has_pipeline(&self, key: MeshPipelineKey) -> bool {
        self.pipelines[self.pipeline_slot(key)].get().is_some()
    }

    pub(crate) fn pipeline(&self, key: MeshPipelineKey) -> &wgpu::RenderPipeline {
        let coverage = key.covers(self.formats.samples);
        let detail = key.surface_detail;
        let idx = self.pipeline_slot(key);
        self.pipelines[idx].get_or_init(|| {
            let shader = self.resources.shader(coverage, detail);
            let (blend, multisample) = if coverage {
                (Some(COVERAGE_BLEND), self.formats.coverage_multisample())
            } else {
                (key.blend.to_blend_state(), self.formats.multisample())
            };
            let buffers = [
                Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<GpuVertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &VERTEX_ATTRS,
                }),
                Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<InstanceData>() as u64,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &INSTANCE_ATTRS,
                }),
                Some(wgpu::VertexBufferLayout {
                    array_stride: LIGHTMAP_UV_STRIDE,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &LIGHTMAP_UV_ATTRS,
                }),
            ];
            let compare = if key.depth_write {
                wgpu::CompareFunction::Less
            } else {
                wgpu::CompareFunction::LessEqual
            };
            let cull_mode = if key.double_sided {
                None
            } else {
                Some(wgpu::Face::Back)
            };
            self.resources
                .device
                .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("relic-mesh-pipeline"),
                    layout: Some(if detail {
                        &self.resources.detail_layout
                    } else {
                        &self.resources.layout
                    }),
                    vertex: wgpu::VertexState {
                        module: shader,
                        entry_point: Some("vs_main"),
                        compilation_options: Default::default(),
                        buffers: &buffers,
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: shader,
                        entry_point: Some("fs_main"),
                        compilation_options: Default::default(),
                        targets: &color_target(self.formats.color, blend),
                    }),
                    primitive: wgpu::PrimitiveState {
                        topology: wgpu::PrimitiveTopology::TriangleList,
                        front_face: wgpu::FrontFace::Ccw,
                        cull_mode,
                        ..Default::default()
                    },
                    depth_stencil: self.formats.depth_state(key.depth_write, compare),
                    multisample,
                    multiview_mask: None,
                    cache: None,
                })
        })
    }
}

impl SharedMeshResources {
    #[expect(
        clippy::too_many_arguments,
        reason = "scene bind group key checks shadow atlas, IBL environment, grab mip chain, clusters, and irradiance volume explicitly"
    )]
    pub(crate) fn update_lit_scene_bg<'a>(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        uniform_buf: &wgpu::Buffer,
        cached_bg: &'a mut Option<(SceneBindGroupKey, wgpu::BindGroup)>,
        camera: &Camera,
        scene_lighting: &SceneLighting,
        shadow_view: &wgpu::TextureView,
        shadow_sampler: &wgpu::Sampler,
        ibl: Option<&IblEnvironment>,
        grab_view: Option<&wgpu::TextureView>,
        frame: &LitFrameBindings,
    ) -> (&'a wgpu::BindGroup, bool) {
        let uniforms = MeshUniforms::from_scene_lighting_with_ibl(
            camera,
            scene_lighting,
            ibl.is_some(),
            grab_view.is_some(),
        )
        .with_frame_bindings(frame);
        queue.write_buffer(uniform_buf, 0, bytemuck::bytes_of(&uniforms));

        let (ibl_sampler, irr_view, pref_view) = match ibl {
            Some(env) => (env.sampler(), env.irradiance_view(), env.prefiltered_view()),
            None => {
                let dummy_ibl = self.dummy_ibl();
                (
                    dummy_ibl.sampler(),
                    dummy_ibl.irradiance_view(),
                    dummy_ibl.prefiltered_view(),
                )
            }
        };
        let lut_view = self.ltc_lut.view();
        let active_grab = grab_view.unwrap_or_else(|| self.dummy_ibl().grab_view());
        let clusters_view = frame.clusters_view(self);
        let volume_view = frame.irradiance_view(self);
        let gobo_view = frame.gobo_view(self);
        let gobo_sampler = frame.gobo_sampler(self);
        self.flush_fallback_init(queue);

        let cache_hit = cached_bg.as_ref().is_some_and(|(key, _)| {
            key.matches(
                shadow_view,
                shadow_sampler,
                ibl_sampler,
                irr_view,
                pref_view,
                lut_view,
                active_grab,
            ) && key.clusters_view == *clusters_view
                && key.volume_view == *volume_view
                && key.gobo_view == *gobo_view
                && key.gobo_sampler == *gobo_sampler
        });
        if !cache_hit {
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("relic-mesh-lit-scene-bg"),
                layout: &self.scene_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(shadow_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(shadow_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::Sampler(ibl_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(irr_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::TextureView(pref_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: wgpu::BindingResource::TextureView(lut_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: wgpu::BindingResource::TextureView(active_grab),
                    },
                    wgpu::BindGroupEntry {
                        binding: LIGHT_CLUSTER_BINDING,
                        resource: wgpu::BindingResource::TextureView(clusters_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: SPOT_GOBO_BINDING,
                        resource: wgpu::BindingResource::TextureView(gobo_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: IRRADIANCE_VOLUME_BINDING,
                        resource: wgpu::BindingResource::TextureView(volume_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: SPOT_GOBO_SAMPLER_BINDING,
                        resource: wgpu::BindingResource::Sampler(gobo_sampler),
                    },
                ],
            });
            let key = SceneBindGroupKey {
                shadow_view: shadow_view.clone(),
                shadow_sampler: shadow_sampler.clone(),
                ibl_sampler: ibl_sampler.clone(),
                irr_view: irr_view.clone(),
                pref_view: pref_view.clone(),
                lut_view: lut_view.clone(),
                grab_view: active_grab.clone(),
                clusters_view: clusters_view.clone(),
                volume_view: volume_view.clone(),
                gobo_view: gobo_view.clone(),
                gobo_sampler: gobo_sampler.clone(),
            };
            *cached_bg = Some((key, bg));
        }
        match cached_bg.as_ref() {
            Some((_, bg)) => (bg, !cache_hit),
            None => unreachable!(),
        }
    }
}

/// Renderer-owned `@group(0)` uniform buffer and cached bind group shared across all standard lit
/// [`super::InstancedMeshPass`] batches in a view.
#[derive(Debug, Default)]
pub(crate) struct SharedLitScene {
    uniform_buf: Option<wgpu::Buffer>,
    cached_bg: Option<(SceneBindGroupKey, wgpu::BindGroup)>,
    bg_generation: u64,
}

impl SharedLitScene {
    #[expect(
        clippy::too_many_arguments,
        reason = "uploads shared scene lighting, shadow atlas, IBL environment, grab mip chain, and frame bindings in one place"
    )]
    pub(crate) fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        resources: &SharedMeshResources,
        camera: &Camera,
        scene_lighting: &SceneLighting,
        shadow_view: &wgpu::TextureView,
        shadow_sampler: &wgpu::Sampler,
        ibl: Option<&IblEnvironment>,
        grab_view: Option<&wgpu::TextureView>,
        frame: &LitFrameBindings,
    ) {
        let uniform_buf = self.uniform_buf.get_or_insert_with(|| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("relic-shared-mesh-uniforms"),
                contents: bytemuck::bytes_of(&MeshUniforms::zeroed()),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            })
        });
        let (_, rebuilt) = resources.update_lit_scene_bg(
            device,
            queue,
            uniform_buf,
            &mut self.cached_bg,
            camera,
            scene_lighting,
            shadow_view,
            shadow_sampler,
            ibl,
            grab_view,
            frame,
        );
        if rebuilt {
            self.bg_generation = self.bg_generation.wrapping_add(1);
        }
    }

    #[inline]
    pub(crate) fn bind_group(&self) -> Option<&wgpu::BindGroup> {
        self.cached_bg.as_ref().map(|(_, bg)| bg)
    }

    /// Monotonic generation incremented whenever the cached `@group(0)` bind group is rebuilt.
    #[inline]
    pub(crate) fn bg_generation(&self) -> u64 {
        self.bg_generation
    }
}

/// Active render-pass state across consecutive [`super::InstancedMeshPass`] draws so redundant
/// pipeline, bind-group, and vertex/index buffer commands are skipped.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ActiveMeshDrawState {
    pub(crate) pipeline: Option<MeshPipelineKey>,
    pub(crate) bg0_ptr: usize,
    pub(crate) bg1_ptr: usize,
    pub(crate) bg2_ptr: usize,
    pub(crate) batch_ptr: usize,
}

/// Minimal draw-command encoder abstraction shared between [`wgpu::RenderPass`] and
/// [`wgpu::RenderBundleEncoder`] so direct draws and cached render bundles emit identical commands.
pub(crate) trait MeshDrawEncoder<'a> {
    fn set_mesh_pipeline(&mut self, pipeline: &'a wgpu::RenderPipeline);
    fn set_mesh_bind_group(&mut self, index: u32, bind_group: &'a wgpu::BindGroup);
    fn set_mesh_vertex_buffer(&mut self, slot: u32, buffer_slice: wgpu::BufferSlice<'a>);
    fn set_mesh_index_buffer(
        &mut self,
        buffer_slice: wgpu::BufferSlice<'a>,
        index_format: wgpu::IndexFormat,
    );
    fn draw_mesh_indexed(
        &mut self,
        indices: std::ops::Range<u32>,
        base_vertex: i32,
        instances: std::ops::Range<u32>,
    );
}

impl<'a> MeshDrawEncoder<'a> for wgpu::RenderPass<'_> {
    #[inline]
    fn set_mesh_pipeline(&mut self, pipeline: &'a wgpu::RenderPipeline) {
        self.set_pipeline(pipeline);
    }

    #[inline]
    fn set_mesh_bind_group(&mut self, index: u32, bind_group: &'a wgpu::BindGroup) {
        self.set_bind_group(index, bind_group, &[]);
    }

    #[inline]
    fn set_mesh_vertex_buffer(&mut self, slot: u32, buffer_slice: wgpu::BufferSlice<'a>) {
        self.set_vertex_buffer(slot, buffer_slice);
    }

    #[inline]
    fn set_mesh_index_buffer(
        &mut self,
        buffer_slice: wgpu::BufferSlice<'a>,
        index_format: wgpu::IndexFormat,
    ) {
        self.set_index_buffer(buffer_slice, index_format);
    }

    #[inline]
    fn draw_mesh_indexed(
        &mut self,
        indices: std::ops::Range<u32>,
        base_vertex: i32,
        instances: std::ops::Range<u32>,
    ) {
        self.draw_indexed(indices, base_vertex, instances);
    }
}

impl<'a> MeshDrawEncoder<'a> for wgpu::RenderBundleEncoder<'a> {
    #[inline]
    fn set_mesh_pipeline(&mut self, pipeline: &'a wgpu::RenderPipeline) {
        self.set_pipeline(pipeline);
    }

    #[inline]
    fn set_mesh_bind_group(&mut self, index: u32, bind_group: &'a wgpu::BindGroup) {
        self.set_bind_group(index, bind_group, &[]);
    }

    #[inline]
    fn set_mesh_vertex_buffer(&mut self, slot: u32, buffer_slice: wgpu::BufferSlice<'a>) {
        self.set_vertex_buffer(slot, buffer_slice);
    }

    #[inline]
    fn set_mesh_index_buffer(
        &mut self,
        buffer_slice: wgpu::BufferSlice<'a>,
        index_format: wgpu::IndexFormat,
    ) {
        self.set_index_buffer(buffer_slice, index_format);
    }

    #[inline]
    fn draw_mesh_indexed(
        &mut self,
        indices: std::ops::Range<u32>,
        base_vertex: i32,
        instances: std::ops::Range<u32>,
    ) {
        self.draw_indexed(indices, base_vertex, instances);
    }
}
