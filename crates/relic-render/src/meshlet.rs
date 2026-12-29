//! Nanite-lite GPU meshlet DAG LOD & cluster-culling render pass ([`MeshletPass`],
//! `--features meshlets`).
//!
//! * Uploads compact `24`-byte [`GpuMeshletVertex`] (`Float32x3` + `Snorm16x2` octahedral normal +
//!   `Float16x2` UV + `u32` cluster/LOD metadata) and `80`-byte [`GpuMeshletCluster`] buffers once
//!   per [`relic_core::MeshletDag`] (evicting unused DAGs on bounded frame horizons).
//! * Under `--features compute` on compute-capable adapters (`supports_compute`), runs a two-phase
//!   GPU compute cluster culler (`DAG screen-space error cut` + `6-plane frustum` +
//!   `normal-cone backface` + `Hi-Z max-depth pyramid occlusion`) compacting visible clusters into
//!   a single `draw_indexed_indirect` call per mesh with zero per-frame CPU cluster iteration.
//! * Gracefully falls back to deterministic CPU [`relic_core::select_dag_cut`] on non-compute builds
//!   or strict `wgpu::Limits::downlevel_defaults()` adapters (`wgpu::Features::empty()`).
//! * Preserves full 128-light PBR shading, split-sum IBL, CSM/octahedral shadows,
//!   [`crate::ColorHook`], and per-cluster debug color visualization.

#[cfg(feature = "compute")]
mod cull_gpu;
#[cfg(feature = "compute")]
mod cull_wgsl;
mod draw;
#[cfg(feature = "compute")]
mod instanced_gpu;
#[cfg(feature = "compute")]
mod instanced_wgsl;
mod types;
mod visbuf;
mod visbuf_wgsl;
mod wgsl;

#[cfg(test)]
pub(crate) fn cross_backend_wgsl_sources() -> Vec<(&'static str, String)> {
    #[cfg_attr(
        not(feature = "compute"),
        expect(unused_mut, reason = "compute appends cull/pack")
    )]
    let mut out = vec![
        (
            "meshlet/lit_solid",
            wgsl::build_meshlet_lit_wgsl(true, false),
        ),
        (
            "meshlet/lit_cutout",
            wgsl::build_meshlet_lit_wgsl(false, false),
        ),
        ("meshlet/depth", wgsl::MESHLET_DEPTH_WGSL.to_owned()),
    ];
    #[cfg(feature = "compute")]
    {
        out.push(("meshlet/cull", cull_wgsl::MESHLET_CULL_WGSL.to_owned()));
        out.push(("meshlet/pack", cull_wgsl::MESHLET_PACK_WGSL.to_owned()));
    }
    out
}

use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

use bytemuck::Zeroable;
use relic_core::{MeshletDag, MeshletStats, MeshletVisibilityMode};
use wgpu::util::DeviceExt;

use crate::context::{COVERAGE_BLEND, DEPTH_FORMAT, TargetFormats, color_target};
use crate::irradiance_volume::LitFrameBindings;
use crate::mesh::{
    GpuBlendMode, MeshPipelineKey, MeshUniforms, SceneBindGroupKey, SharedMeshResources,
};
use crate::shadow::MAX_SHADOW_MAPS;

#[cfg(feature = "compute")]
pub(crate) use cull_gpu::ClusterCullPhase;
pub(crate) use draw::MeshletPrepareItem;
use types::{
    CpuFallbackDrawBuffer, MESHLET_DEPTH_VERTEX_ATTRS, MESHLET_VERTEX_ATTRS, MeshletDepthUniforms,
    PreparedMeshletDraw, PreparedMeshletShadowDraw, UploadedMeshletDag,
};
pub use types::{GpuMeshletCluster, GpuMeshletVertex, MeshletConfig, MeshletDrawUniforms};

/// Frames an uploaded [`MeshletDag`] may stay unreferenced before automatic VRAM eviction.
const MESHLET_DAG_EVICT_FRAMES: u64 = 240;

/// High-throughput GPU meshlet DAG LOD & cluster-culling render pass.
#[derive(Debug)]
pub struct MeshletPass {
    pub(in crate::meshlet) device: wgpu::Device,
    formats: TargetFormats,
    pub(in crate::meshlet) shared: Arc<SharedMeshResources>,
    draw_bgl: wgpu::BindGroupLayout,
    depth_bgl: wgpu::BindGroupLayout,
    lit_layout: wgpu::PipelineLayout,
    depth_layout: wgpu::PipelineLayout,
    lit_shaders: [OnceLock<wgpu::ShaderModule>; 3],
    depth_shader: OnceLock<wgpu::ShaderModule>,
    lit_pipelines: Box<[OnceLock<wgpu::RenderPipeline>]>,
    prepass_pipelines: [OnceLock<wgpu::RenderPipeline>; 2],
    shadow_pipelines: [OnceLock<wgpu::RenderPipeline>; 2],
    pub(in crate::meshlet) scene_uniform_buf: wgpu::Buffer,
    pub(in crate::meshlet) cached_lit_scene_bg: Option<(SceneBindGroupKey, wgpu::BindGroup)>,
    pub(in crate::meshlet) frame_bindings: LitFrameBindings,
    pub(in crate::meshlet) draw_uniform_buf: wgpu::Buffer,
    pub(in crate::meshlet) draw_uniform_stride: u64,
    draw_uniform_cap: usize,
    pub(in crate::meshlet) draw_bg: wgpu::BindGroup,
    pub(in crate::meshlet) depth_uniform_buf: wgpu::Buffer,
    pub(in crate::meshlet) depth_uniform_stride: u64,
    depth_uniform_cap: usize,
    pub(in crate::meshlet) depth_bg: wgpu::BindGroup,
    pub(in crate::meshlet) dags: HashMap<u64, UploadedMeshletDag>,
    pub(in crate::meshlet) cpu_buffers: Vec<CpuFallbackDrawBuffer>,
    #[cfg(feature = "compute")]
    pub(in crate::meshlet) gpu_culler: Option<cull_gpu::GpuMeshletCuller>,
    #[cfg(feature = "compute")]
    pub(in crate::meshlet) instanced_culler: Option<instanced_gpu::GpuInstancedMeshletCuller>,
    pub(in crate::meshlet) visbuf: Option<visbuf::VisBufferPass>,
    pub(in crate::meshlet) vis_staging: types::VisFrameStaging,
    pub(in crate::meshlet) config: MeshletConfig,
    pub(in crate::meshlet) opaque_draws: Vec<PreparedMeshletDraw>,
    pub(in crate::meshlet) shadow_draws: [Vec<PreparedMeshletShadowDraw>; MAX_SHADOW_MAPS],
    pub(in crate::meshlet) last_stats: MeshletStats,
    pub(in crate::meshlet) last_cpu_only_stats: MeshletStats,
    pub(in crate::meshlet) used_gpu_cull_last_frame: bool,
}

const NUM_PIPELINE_KEYS: usize = 24;

fn align_up(val: u64, align: u64) -> u64 {
    let a = align.max(1);
    val.div_ceil(a) * a
}

fn meshlet_dynamic_uniform_entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
    min_bytes: usize,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: true,
            min_binding_size: wgpu::BufferSize::new(min_bytes as u64),
        },
        count: None,
    }
}

impl MeshletPass {
    /// Creates a new [`MeshletPass`] targeting `formats` (`wgpu::Features::empty()`).
    pub fn new(device: &wgpu::Device, formats: TargetFormats) -> Self {
        Self::with_shared_resources(device, formats, Arc::new(SharedMeshResources::new(device)))
    }

    pub(crate) fn with_shared_resources(
        device: &wgpu::Device,
        formats: TargetFormats,
        shared: Arc<SharedMeshResources>,
    ) -> Self {
        let min_align = u64::from(device.limits().min_uniform_buffer_offset_alignment.max(256));
        let draw_uniform_stride =
            align_up(std::mem::size_of::<MeshletDrawUniforms>() as u64, min_align);
        let depth_uniform_stride = align_up(
            std::mem::size_of::<MeshletDepthUniforms>() as u64,
            min_align,
        );

        let draw_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-meshlet-draw-bgl"),
            entries: &[meshlet_dynamic_uniform_entry(
                0,
                wgpu::ShaderStages::VERTEX,
                std::mem::size_of::<MeshletDrawUniforms>(),
            )],
        });
        let depth_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-meshlet-depth-bgl"),
            entries: &[meshlet_dynamic_uniform_entry(
                0,
                wgpu::ShaderStages::VERTEX,
                std::mem::size_of::<MeshletDepthUniforms>(),
            )],
        });

        let lit_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-meshlet-lit-pl"),
            bind_group_layouts: &[
                Some(&shared.scene_bgl),
                Some(&shared.defaults.layout),
                Some(&draw_bgl),
            ],
            immediate_size: 0,
        });
        let depth_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-meshlet-depth-pl"),
            bind_group_layouts: &[Some(&depth_bgl)],
            immediate_size: 0,
        });

        let scene_uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-meshlet-scene-uniforms"),
            contents: bytemuck::bytes_of(&MeshUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let draw_uniform_cap = 32_usize;
        let draw_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-meshlet-draw-uniforms"),
            size: draw_uniform_stride * (draw_uniform_cap as u64),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let draw_bg = Self::make_dynamic_bg(
            device,
            &draw_bgl,
            &draw_uniform_buf,
            std::mem::size_of::<MeshletDrawUniforms>() as u64,
        );

        let depth_uniform_cap = 128_usize;
        let depth_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-meshlet-depth-uniforms"),
            size: depth_uniform_stride * (depth_uniform_cap as u64),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let depth_bg = Self::make_dynamic_bg(
            device,
            &depth_bgl,
            &depth_uniform_buf,
            std::mem::size_of::<MeshletDepthUniforms>() as u64,
        );

        let mut lit_pipelines = Vec::with_capacity(NUM_PIPELINE_KEYS * 2);
        lit_pipelines.resize_with(NUM_PIPELINE_KEYS * 2, OnceLock::new);

        #[cfg(feature = "compute")]
        let gpu_culler = cull_gpu::GpuMeshletCuller::try_new(device);
        #[cfg(feature = "compute")]
        let instanced_culler =
            instanced_gpu::GpuInstancedMeshletCuller::try_new(device, formats, &shared);

        Self {
            device: device.clone(),
            formats,
            shared,
            draw_bgl,
            depth_bgl,
            lit_layout,
            depth_layout,
            lit_shaders: std::array::from_fn(|_| OnceLock::new()),
            depth_shader: OnceLock::new(),
            lit_pipelines: lit_pipelines.into_boxed_slice(),
            prepass_pipelines: std::array::from_fn(|_| OnceLock::new()),
            shadow_pipelines: std::array::from_fn(|_| OnceLock::new()),
            scene_uniform_buf,
            cached_lit_scene_bg: None,
            frame_bindings: LitFrameBindings::default(),
            draw_uniform_buf,
            draw_uniform_stride,
            draw_uniform_cap,
            draw_bg,
            depth_uniform_buf,
            depth_uniform_stride,
            depth_uniform_cap,
            depth_bg,
            dags: HashMap::new(),
            cpu_buffers: Vec::new(),
            #[cfg(feature = "compute")]
            gpu_culler,
            #[cfg(feature = "compute")]
            instanced_culler,
            visbuf: None,
            vis_staging: types::VisFrameStaging::default(),
            config: MeshletConfig::default(),
            opaque_draws: Vec::new(),
            shadow_draws: std::array::from_fn(|_| Vec::new()),
            last_stats: MeshletStats::default(),
            last_cpu_only_stats: MeshletStats::default(),
            used_gpu_cull_last_frame: false,
        }
    }

    pub(super) fn make_dynamic_bg(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        buffer: &wgpu::Buffer,
        struct_bytes: u64,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-meshlet-dyn-bg"),
            layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer,
                    offset: 0,
                    size: wgpu::BufferSize::new(struct_bytes),
                }),
            }],
        })
    }

    /// Ensures render pipelines match `formats` without dropping uploaded [`MeshletDag`] buffers.
    pub fn ensure_formats(&mut self, formats: TargetFormats) {
        if self.formats != formats {
            self.formats = formats;
            for slot in &mut self.lit_pipelines {
                slot.take();
            }
            for slot in &mut self.prepass_pipelines {
                slot.take();
            }
            #[cfg(feature = "compute")]
            if let Some(inst) = self.instanced_culler.as_mut() {
                inst.ensure_formats(formats);
            }
            if let Some(vb) = self.visbuf.as_mut() {
                vb.ensure_formats(&self.device, formats);
            }
        }
    }

    /// Returns the active [`MeshletConfig`].
    #[inline]
    pub const fn config(&self) -> MeshletConfig {
        self.config
    }

    /// Replaces the active [`MeshletConfig`].
    #[inline]
    pub fn set_config(&mut self, config: MeshletConfig) {
        self.config = config;
    }

    /// Returns the active [`MeshletVisibilityMode`].
    #[inline]
    pub const fn visibility_mode(&self) -> MeshletVisibilityMode {
        self.config.visibility_mode
    }

    /// Sets the default [`MeshletVisibilityMode`] for solid opaque meshlet draws.
    #[inline]
    pub fn set_visibility_mode(&mut self, mode: MeshletVisibilityMode) {
        self.config.visibility_mode = mode;
    }

    /// Whether the adapter supports the packed `R32Uint` visibility-buffer deferred resolve path
    /// (`max_storage_buffers_per_shader_stage >= 5`, `wgpu::Features::empty()`).
    #[inline]
    pub fn supports_visibility_buffer(&self) -> bool {
        self.device.limits().max_storage_buffers_per_shader_stage >= 5
    }

    /// Releases screen-sized transient visibility-buffer attachments while preserving cached DAG
    /// buffers and compiled pipelines.
    pub(crate) fn release_transient_targets(&mut self) {
        if let Some(vb) = self.visbuf.as_mut() {
            vb.release_transient_targets();
        }
    }

    #[cfg(test)]
    pub(crate) fn compile_every_shader(&self) {
        for (solid, cov) in [(true, false), (false, false), (false, true)] {
            let _ = self.lit_shader(solid, cov);
        }
        let _ = self.lit_pipeline(MeshPipelineKey::OPAQUE, true);
    }

    pub(crate) fn has_pipeline(&self, key: MeshPipelineKey, solid: bool) -> bool {
        let slot = key.index() * 2 + usize::from(solid);
        self.lit_pipelines
            .get(slot)
            .is_some_and(|lock| lock.get().is_some())
    }

    pub(crate) fn warm_pipeline(&self, key: MeshPipelineKey, solid: bool) {
        let _ = self.lit_pipeline(key, solid);
    }

    /// Number of lazily-compiled render pipelines currently resident in this pass.
    pub fn compiled_pipeline_count(&self) -> usize {
        self.lit_pipelines
            .iter()
            .filter(|p| p.get().is_some())
            .count()
            + self
                .prepass_pipelines
                .iter()
                .filter(|p| p.get().is_some())
                .count()
            + self
                .shadow_pipelines
                .iter()
                .filter(|p| p.get().is_some())
                .count()
    }

    fn lit_shader(&self, solid: bool, coverage: bool) -> &wgpu::ShaderModule {
        let idx = if solid { 0 } else { 1 + usize::from(coverage) };
        self.lit_shaders[idx].get_or_init(|| {
            let src = wgsl::build_meshlet_lit_wgsl(solid, coverage);
            crate::shader_module::create(
                &self.device,
                "relic-meshlet-lit",
                &src,
                self.shared.hook_shader(),
                None,
            )
        })
    }

    fn depth_shader(&self) -> &wgpu::ShaderModule {
        self.depth_shader.get_or_init(|| {
            self.device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("relic-meshlet-depth"),
                    source: wgpu::ShaderSource::Wgsl(wgsl::MESHLET_DEPTH_WGSL.into()),
                })
        })
    }

    pub(super) fn lit_pipeline(&self, key: MeshPipelineKey, solid: bool) -> &wgpu::RenderPipeline {
        let slot = key.index() * 2 + usize::from(solid);
        self.lit_pipelines[slot].get_or_init(|| {
            let coverage = key.alpha_to_coverage && self.formats.samples > 1;
            let shader = self.lit_shader(solid, coverage);
            let blend = match key.blend {
                GpuBlendMode::Opaque if coverage => Some(COVERAGE_BLEND),
                GpuBlendMode::Opaque => None,
                GpuBlendMode::Alpha => Some(wgpu::BlendState::ALPHA_BLENDING),
                GpuBlendMode::Additive => Some(wgpu::BlendState {
                    color: wgpu::BlendComponent {
                        src_factor: wgpu::BlendFactor::SrcAlpha,
                        dst_factor: wgpu::BlendFactor::One,
                        operation: wgpu::BlendOperation::Add,
                    },
                    alpha: wgpu::BlendComponent::OVER,
                }),
            };
            self.device
                .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("relic-meshlet-lit-pipe"),
                    layout: Some(&self.lit_layout),
                    vertex: wgpu::VertexState {
                        module: shader,
                        entry_point: Some("vs_main"),
                        compilation_options: Default::default(),
                        buffers: &[Some(wgpu::VertexBufferLayout {
                            array_stride: std::mem::size_of::<GpuMeshletVertex>() as u64,
                            step_mode: wgpu::VertexStepMode::Vertex,
                            attributes: &MESHLET_VERTEX_ATTRS,
                        })],
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: shader,
                        entry_point: Some("fs_main"),
                        compilation_options: Default::default(),
                        targets: &color_target(self.formats.color, blend),
                    }),
                    primitive: wgpu::PrimitiveState {
                        topology: wgpu::PrimitiveTopology::TriangleList,
                        strip_index_format: None,
                        front_face: wgpu::FrontFace::Ccw,
                        cull_mode: (!key.double_sided).then_some(wgpu::Face::Back),
                        unclipped_depth: false,
                        polygon_mode: wgpu::PolygonMode::Fill,
                        conservative: false,
                    },
                    depth_stencil: Some(wgpu::DepthStencilState {
                        format: self.formats.depth,
                        depth_write_enabled: Some(key.depth_write),
                        depth_compare: Some(wgpu::CompareFunction::LessEqual),
                        stencil: wgpu::StencilState::default(),
                        bias: wgpu::DepthBiasState::default(),
                    }),
                    multisample: wgpu::MultisampleState {
                        count: self.formats.samples,
                        mask: !0,
                        alpha_to_coverage_enabled: coverage,
                    },
                    multiview_mask: None,
                    cache: None,
                })
        })
    }

    pub(super) fn prepass_pipeline(&self, double_sided: bool) -> &wgpu::RenderPipeline {
        self.prepass_pipelines[usize::from(double_sided)].get_or_init(|| {
            self.create_depth_only_pipeline(
                "relic-meshlet-prepass-pipe",
                double_sided,
                self.formats.samples,
                wgpu::DepthBiasState::default(),
            )
        })
    }

    pub(super) fn shadow_pipeline(&self, double_sided: bool) -> &wgpu::RenderPipeline {
        self.shadow_pipelines[usize::from(double_sided)].get_or_init(|| {
            self.create_depth_only_pipeline(
                "relic-meshlet-shadow-pipe",
                double_sided,
                1,
                wgpu::DepthBiasState {
                    constant: 2,
                    slope_scale: 2.0,
                    clamp: 0.0,
                },
            )
        })
    }

    fn create_depth_only_pipeline(
        &self,
        label: &str,
        double_sided: bool,
        samples: u32,
        bias: wgpu::DepthBiasState,
    ) -> wgpu::RenderPipeline {
        let shader = self.depth_shader();
        self.device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&self.depth_layout),
                vertex: wgpu::VertexState {
                    module: shader,
                    entry_point: Some("vs_depth"),
                    compilation_options: Default::default(),
                    buffers: &[Some(wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<GpuMeshletVertex>() as u64,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &MESHLET_DEPTH_VERTEX_ATTRS,
                    })],
                },
                fragment: None,
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    strip_index_format: None,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: (!double_sided).then_some(wgpu::Face::Back),
                    unclipped_depth: false,
                    polygon_mode: wgpu::PolygonMode::Fill,
                    conservative: false,
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Less),
                    stencil: wgpu::StencilState::default(),
                    bias,
                }),
                multisample: wgpu::MultisampleState {
                    count: samples,
                    mask: !0,
                    alpha_to_coverage_enabled: false,
                },
                multiview_mask: None,
                cache: None,
            })
    }

    /// Ensures `dag` is uploaded into cached GPU buffers and stamps `last_used_frame = frame`.
    pub fn ensure_dag_uploaded(&mut self, dag: &MeshletDag, frame: u64) {
        if dag.is_empty() {
            return;
        }
        if let Some(existing) = self.dags.get_mut(&dag.id()) {
            existing.last_used_frame = frame;
            return;
        }

        let mut gpu_verts = Vec::with_capacity(dag.vertices.len());
        for cluster in &dag.clusters {
            let start = cluster.vertex_offset as usize;
            let end = start + cluster.vertex_count as usize;
            for v in &dag.vertices[start..end] {
                gpu_verts.push(GpuMeshletVertex::from_vertex(
                    v,
                    cluster.id,
                    cluster.lod_level,
                ));
            }
        }
        let mut vert_usage = wgpu::BufferUsages::VERTEX;
        if self.supports_visibility_buffer() {
            vert_usage |= wgpu::BufferUsages::COPY_SRC;
        }
        #[cfg(feature = "compute")]
        if self.instanced_culler.is_some() {
            vert_usage |= wgpu::BufferUsages::STORAGE;
        }
        let vertex_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("relic-meshlet-vertices"),
                contents: bytemuck::cast_slice(&gpu_verts),
                usage: vert_usage,
            });
        let vertex_count = gpu_verts.len() as u32;

        let mut shadow_indices = Vec::new();
        for c in &dag.clusters {
            if !c.parent_error.is_finite() {
                let s = c.index_offset as usize;
                let e = s + (c.triangle_count as usize) * 3;
                shadow_indices.extend_from_slice(&dag.indices[s..e]);
            }
        }
        if shadow_indices.is_empty() {
            shadow_indices.push(0);
        }
        let shadow_index_count = if dag.clusters.is_empty() {
            0
        } else {
            shadow_indices.len() as u32
        };
        let shadow_index_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("relic-meshlet-shadow-indices"),
                contents: bytemuck::cast_slice(&shadow_indices),
                usage: wgpu::BufferUsages::INDEX,
            });

        #[cfg(feature = "compute")]
        let (cluster_buf, dag_index_buf) = if self.gpu_culler.is_some() {
            let gpu_clusters: Vec<GpuMeshletCluster> = dag
                .clusters
                .iter()
                .map(GpuMeshletCluster::from_cluster)
                .collect();
            let cb = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("relic-meshlet-clusters"),
                    contents: bytemuck::cast_slice(&gpu_clusters),
                    usage: wgpu::BufferUsages::STORAGE,
                });
            let ib = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("relic-meshlet-dag-indices"),
                    contents: bytemuck::cast_slice(&dag.indices),
                    usage: wgpu::BufferUsages::STORAGE,
                });
            (Some(cb), Some(ib))
        } else {
            (None, None)
        };

        let (vis_index_buf, vis_index_count) =
            if self.supports_visibility_buffer() && !dag.indices.is_empty() {
                let ib = self
                    .device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("relic-meshlet-vis-indices"),
                        contents: bytemuck::cast_slice(&dag.indices),
                        usage: wgpu::BufferUsages::COPY_SRC,
                    });
                (Some(ib), dag.indices.len() as u32)
            } else {
                (None, 0)
            };

        self.dags.insert(
            dag.id(),
            UploadedMeshletDag {
                vertex_buf,
                vertex_count,
                #[cfg(feature = "compute")]
                cluster_buf,
                #[cfg(feature = "compute")]
                dag_index_buf,
                vis_index_buf,
                vis_index_count,
                shadow_index_buf,
                shadow_index_count,
                last_used_frame: frame,
            },
        );
    }

    pub(crate) fn clear_frame(&mut self) {
        self.opaque_draws.clear();
        for s in &mut self.shadow_draws {
            s.clear();
        }
        self.last_stats = MeshletStats::default();
        self.last_cpu_only_stats = MeshletStats::default();
        self.used_gpu_cull_last_frame = false;
        #[cfg(feature = "compute")]
        if let Some(culler) = self.gpu_culler.as_mut() {
            culler.active_slot_count = 0;
        }
        #[cfg(feature = "compute")]
        if let Some(inst) = self.instanced_culler.as_mut() {
            inst.clear_frame();
        }
        if let Some(vb) = self.visbuf.as_mut() {
            vb.clear_frame();
        }
        self.vis_staging.needed_dags.clear();
        self.vis_staging.instances.clear();
        self.vis_staging.draws.clear();
        self.vis_staging.cpu_pairs.clear();
        self.vis_staging.mat_slots.clear();
        self.vis_staging.has_front = false;
        self.vis_staging.has_back = false;
        self.vis_staging.use_indirect = false;
        self.vis_staging.max_gpu_emit = 0;
        self.vis_staging.sum_gpu_emit = 0;
    }

    /// Whether any prepared draw this frame uses the `R32Uint` visibility-buffer path.
    #[inline]
    pub(crate) fn has_visbuf_draws(&self) -> bool {
        self.vis_staging.has_front || self.vis_staging.has_back
    }

    pub(crate) fn evict_stale(&mut self, frame: u64) {
        self.dags
            .retain(|_, d| frame.saturating_sub(d.last_used_frame) <= MESHLET_DAG_EVICT_FRAMES);
    }

    pub(crate) fn reset_hiz_history(&mut self) {
        #[cfg(feature = "compute")]
        if let Some(culler) = self.gpu_culler.as_mut() {
            culler.reset_history();
        }
    }

    /// Whether GPU compute cluster culling is supported and initialized on this pass.
    #[inline]
    pub fn supports_gpu_cull(&self) -> bool {
        #[cfg(feature = "compute")]
        {
            self.gpu_culler.is_some()
        }
        #[cfg(not(feature = "compute"))]
        {
            false
        }
    }

    /// Whether any prepared meshlet draw is queued for the current frame.
    #[inline]
    pub fn has_draws(&self) -> bool {
        #[cfg(feature = "compute")]
        if self
            .instanced_culler
            .as_ref()
            .is_some_and(|c| c.active_slot_count > 0)
        {
            return true;
        }
        !self.opaque_draws.is_empty()
    }

    #[cfg(feature = "compute")]
    #[inline]
    pub(crate) fn has_gpu_culled_draws(&self) -> bool {
        self.used_gpu_cull_last_frame && self.has_draws()
    }

    /// Synchronous [`MeshletStats`] from the CPU DAG cut.
    #[inline]
    pub const fn last_stats(&self) -> MeshletStats {
        self.last_stats
    }

    /// Reads back exact [`MeshletStats`] from the most recently submitted frame.
    pub fn read_stats(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<MeshletStats, crate::RenderError> {
        #[cfg(feature = "compute")]
        if self.used_gpu_cull_last_frame {
            let mut total = self.last_cpu_only_stats;
            if let Some(culler) = self.gpu_culler.as_ref()
                && culler.active_slot_count > 0
            {
                total.accumulate(culler.read_stats(device, queue)?);
            }
            if let Some(inst) = self.instanced_culler.as_ref()
                && inst.active_slot_count > 0
            {
                total.accumulate(inst.read_stats(device, queue)?);
            }
            return Ok(total);
        }
        let _ = (device, queue);
        Ok(self.last_stats)
    }

    pub(super) fn ensure_draw_uniform_capacity(&mut self, needed: usize) {
        if needed <= self.draw_uniform_cap {
            return;
        }
        self.draw_uniform_cap = needed.next_power_of_two().max(32);
        self.draw_uniform_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-meshlet-draw-uniforms"),
            size: self.draw_uniform_stride * (self.draw_uniform_cap as u64),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.draw_bg = Self::make_dynamic_bg(
            &self.device,
            &self.draw_bgl,
            &self.draw_uniform_buf,
            std::mem::size_of::<MeshletDrawUniforms>() as u64,
        );
    }

    pub(super) fn ensure_depth_uniform_capacity(&mut self, needed: usize) {
        if needed <= self.depth_uniform_cap {
            return;
        }
        self.depth_uniform_cap = needed.next_power_of_two().max(128);
        self.depth_uniform_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-meshlet-depth-uniforms"),
            size: self.depth_uniform_stride * (self.depth_uniform_cap as u64),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.depth_bg = Self::make_dynamic_bg(
            &self.device,
            &self.depth_bgl,
            &self.depth_uniform_buf,
            std::mem::size_of::<MeshletDepthUniforms>() as u64,
        );
    }
}
