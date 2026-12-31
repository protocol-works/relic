//! Opt-in dynamic world-space irradiance probe global illumination pass ([`DynamicGiPass`],
//! `--features dynamic-gi`).
//!
//! Evaluates a world-space 3D clipmap / grid of Dynamic Diffuse Global Illumination (DDGI-lite)
//! probes storing octahedral diffuse irradiance (`8 × 8` interior texels with a `1 px` octahedral
//! wrap border = `10 × 10` tiles) and Chebyshev radial depth moments (`16 × 16` interior texels
//! with a `1 px` border = `18 × 18` tiles) to deliver multi-bounce indirect diffuse color bleeding
//! with zero light leaks across thin walls.
//!
//! - Under `--features compute` on compute-capable WebGPU / Metal / Vulkan / DX12 adapters, probe
//!   raytracing (`cs_ddgi_trace`) and octahedral convolution + border copy
//!   (`cs_ddgi_update_irradiance`, `cs_ddgi_update_moments`) execute entirely on the GPU.
//! - On downlevel non-compute adapters (`!supports_compute` or builds without `--features compute`),
//!   [`DynamicGiPass`] falls back gracefully to a bounded CPU octahedral probe update via
//!   [`wgpu::Queue::write_texture`] without panicking.
//! - Main HDR / LDR render targets never receive `STORAGE_BINDING`: indirect diffuse irradiance is
//!   composited via a single fullscreen additive draw call reading the single-sample depth and
//!   resolved opaque color copies, followed by optional hardware-instanced 3D debug probe spheres.

mod composite_wgsl;
#[cfg(feature = "compute")]
mod compute_wgsl;
mod cpu_fallback;
mod dispatch;
#[cfg(feature = "compute")]
mod gdf;
mod gdf_wgsl;
pub mod proxy;
mod resources;
#[cfg(feature = "compute")]
mod trace_wgsl;

#[cfg(test)]
pub(crate) fn cross_backend_wgsl_sources() -> Vec<(&'static str, String)> {
    #[cfg_attr(
        not(feature = "compute"),
        expect(unused_mut, reason = "compute appends trace/update")
    )]
    let mut out = vec![
        (
            "dynamic_gi/composite",
            composite_wgsl::build_composite_wgsl(),
        ),
        (
            "dynamic_gi/debug_probe",
            composite_wgsl::build_debug_probe_wgsl(),
        ),
    ];
    #[cfg(feature = "compute")]
    {
        out.push(("dynamic_gi/relocate", trace_wgsl::build_relocate_wgsl()));
        out.push(("dynamic_gi/trace", trace_wgsl::build_trace_wgsl()));
        out.push(("dynamic_gi/update", compute_wgsl::build_update_wgsl()));
    }
    out
}

use bytemuck::{Pod, Zeroable};
use relic_core::{Camera, DynamicGiConfig, Scene};
use wgpu::util::DeviceExt;

use crate::color_hook::ColorHookBinding;
use crate::context::TargetFormats;
use crate::depth_copy::SceneDepthCopy;

use dispatch::frame_ray_rotation;
pub use proxy::{GpuGiLight, GpuGiProxy, MAX_DYNAMIC_GI_LIGHTS, MAX_DYNAMIC_GI_PROXIES};
#[cfg(feature = "compute")]
use resources::{ComputeResources, build_compute_resources};
use resources::{
    DebugSphereMesh, IRR_TILE_SIZE, MOM_TILE_SIZE, ProbeAtlases, ScreenRadianceTargets,
    compute_gi_content_hash, create_dummy_gdf_view, create_filter_bgl, create_gather_bgl,
    create_render_bgl, create_render_pipelines, create_ss_pipelines,
};

/// GPU uniform block shared by [`DynamicGiPass`]'s compute and render pipelines (`2416` bytes,
/// 16-byte aligned, well inside `Limits::downlevel_defaults().max_uniform_buffer_binding_size`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct DynamicGiUniforms {
    /// Camera world → clip matrix.
    pub view_proj: [[f32; 4]; 4],
    /// Camera clip → world matrix for depth-buffer position & normal reconstruction.
    pub inv_view_proj: [[f32; 4]; 4],
    /// `xyz` = camera eye world position; `w` = `1.0` when rendering linear HDR else `0.0`.
    pub camera_pos_hdr: [f32; 4],
    /// `[width, height, 1.0 / width, 1.0 / height]`.
    pub viewport: [f32; 4],
    /// `xyz` = resolved world-space minimum probe corner; `w` = active temporal hysteresis.
    pub grid_min_hysteresis: [f32; 4],
    /// `xyz` = previous frame's world-space minimum probe corner; `w` = `1.0` when history valid.
    pub prev_grid_min_valid: [f32; 4],
    /// `xyz` = world-space probe spacing; `w` = `max_ray_distance`.
    pub probe_spacing_max_dist: [f32; 4],
    /// `xyz` = `1.0 / probe_spacing`; `w` = `irradiance_intensity`.
    pub inv_probe_spacing_intensity: [f32; 4],
    /// `[normal_bias, view_bias, bounce_intensity, sky_intensity]`.
    pub biases_bounce_sky: [f32; 4],
    /// `rgb` = upper hemisphere linear sky radiance; `w` = `debug_probe_radius`.
    pub sky_up_radius: [f32; 4],
    /// `rgb` = lower hemisphere linear ground radiance; `w` = `direct_exposure`.
    pub sky_ground_exposure: [f32; 4],
    /// Row 0 (`xyz`) of the frame's ray rotation matrix; `w` = `direct_chroma.r`.
    pub rot_row0: [f32; 4],
    /// Row 1 (`xyz`) of the frame's ray rotation matrix; `w` = `direct_chroma.g`.
    pub rot_row1: [f32; 4],
    /// Row 2 (`xyz`) of the frame's ray rotation matrix; `w` = `direct_chroma.b`.
    pub rot_row2: [f32; 4],
    /// `[1 / irr_w, 1 / irr_h, 1 / mom_w, 1 / mom_h]`.
    pub atlas_inv_sizes: [f32; 4],
    /// `[specular_intensity, contact_gi_intensity, contact_gi_radius, frame_phase]`.
    pub lumen_params: [f32; 4],
    /// Previous frame's camera world → clip matrix for temporal GI reprojection.
    pub prev_view_proj: [[f32; 4]; 4],
    /// `xyz` = GDF volume world min corner; `w` = max voxel size in metres.
    pub gdf_min_voxel: [f32; 4],
    /// `xyz` = `1.0 / gdf_world_size`; `w` = SDF clamp band in metres.
    pub gdf_inv_size_band: [f32; 4],
    /// `[gdf_nx, gdf_ny, gdf_nz, analytic_quad_count]`.
    pub gdf_dims_quads: [u32; 4],
    /// `[temporal_alpha, hist_valid (0/1), dfao_strength, 0.0]`.
    pub gi_filter_params: [f32; 4],
    /// `[nx, ny, nz, probe_count]`.
    pub grid_dims: [u32; 4],
    /// `[rays_per_probe, proxy_count, light_count, probes_per_row]`.
    pub counts: [u32; 4],
    /// Up to [`MAX_DYNAMIC_GI_LIGHTS`] direct scene lights evaluated at ray hit points.
    pub lights: [GpuGiLight; MAX_DYNAMIC_GI_LIGHTS],
}

const _: () = assert!(std::mem::size_of::<DynamicGiUniforms>() == 2560);
const _: () = assert!(std::mem::size_of::<DynamicGiUniforms>().is_multiple_of(16));
const _: () = assert!(std::mem::size_of::<DynamicGiUniforms>() <= 16_384);

/// Per-frame diagnostic telemetry reported by [`DynamicGiPass::stats`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DynamicGiStats {
    /// Total active world-space probes in the grid (`nx * ny * nz`).
    pub probe_count: u32,
    /// Rays cast per probe on this frame's update.
    pub rays_per_probe: u32,
    /// Opaque geometry proxies uploaded for probe raytracing.
    pub proxy_count: u32,
    /// Direct lights uploaded for secondary bounce shading.
    pub light_count: u32,
    /// Whether GPU compute raytracing & octahedral update executed (`false` when using CPU fallback).
    pub used_gpu_compute: bool,
    /// Whether the 3D Global Distance Field clipmap accelerated probe raytracing & DFAO.
    pub used_gdf_sphere_trace: bool,
    /// Number of GDF voxels rebuilt on the most recent frame (`0` on static converged frames).
    pub gdf_dirty_voxels: u32,
    /// Number of per-proxy-face Surface Cache cards updated for multi-bounce feedback.
    pub surface_cache_entries: u32,
}

/// Returns `true` when `device` supports the storage buffers and storage textures required by
/// [`DynamicGiPass`]'s GPU compute + GDF clipmap pipeline.
#[cfg(feature = "compute")]
#[inline]
pub fn supports_dynamic_gi_compute(device: &wgpu::Device) -> bool {
    let limits = device.limits();
    crate::supports_compute(device)
        && limits.max_storage_textures_per_shader_stage >= 2
        && limits.max_storage_buffers_per_shader_stage >= 5
}

/// World-space Dynamic Diffuse Global Illumination (`DDGI-lite`) probe pass.
#[derive(Debug)]
pub struct DynamicGiPass {
    hook: Option<ColorHookBinding>,
    formats: TargetFormats,
    render_bgl: wgpu::BindGroupLayout,
    gather_bgl: wgpu::BindGroupLayout,
    filter_bgl: wgpu::BindGroupLayout,
    gather_pipeline: wgpu::RenderPipeline,
    filter_pipeline: wgpu::RenderPipeline,
    composite_pipeline: wgpu::RenderPipeline,
    debug_pipeline: wgpu::RenderPipeline,
    uniform_buf: wgpu::Buffer,
    linear_sampler: wgpu::Sampler,
    depth_copy: SceneDepthCopy,
    color_copy: Option<(
        (u32, u32),
        wgpu::TextureFormat,
        wgpu::Texture,
        wgpu::TextureView,
    )>,
    ss_targets: Option<ScreenRadianceTargets>,
    dummy_gdf_view: Option<wgpu::TextureView>,
    gather_bgs: Option<[wgpu::BindGroup; 2]>,
    filter_bgs: Option<[wgpu::BindGroup; 2]>,
    render_bgs: Option<[wgpu::BindGroup; 4]>,
    bound_target_size: (u32, u32),
    debug_sphere: DebugSphereMesh,
    atlases: Option<ProbeAtlases>,
    extractor: proxy::ProxyExtractor,
    #[cfg(feature = "compute")]
    compute: Option<ComputeResources>,
    cpu_fallback: cpu_fallback::CpuGiFallback,
    pending_config: Option<DynamicGiConfig>,
    pending_uniforms: DynamicGiUniforms,
    pending_cold_start: bool,
    frame_counter: u32,
    active_composite: bool,
    active_debug_probes: u32,
    stats: DynamicGiStats,
}

impl DynamicGiPass {
    /// Creates a new [`DynamicGiPass`] targeting `formats`.
    pub fn new(device: &wgpu::Device, formats: TargetFormats) -> Self {
        Self::with_hook(device, formats, None)
    }

    pub(crate) fn with_hook(
        device: &wgpu::Device,
        formats: TargetFormats,
        hook: Option<&ColorHookBinding>,
    ) -> Self {
        let render_bgl = create_render_bgl(device, hook);
        let gather_bgl = create_gather_bgl(device);
        let filter_bgl = create_filter_bgl(device);
        let (gather_pipeline, filter_pipeline) =
            create_ss_pipelines(device, &gather_bgl, &filter_bgl);
        let (composite_pipeline, debug_pipeline) =
            create_render_pipelines(device, &render_bgl, formats, hook);
        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-ddgi-uniforms"),
            contents: bytemuck::bytes_of(&DynamicGiUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("relic-ddgi-linear-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let depth_copy = SceneDepthCopy::new(device, formats.samples);
        let debug_sphere = DebugSphereMesh::new(device);
        #[cfg(feature = "compute")]
        let compute = build_compute_resources(device);

        Self {
            hook: hook.cloned(),
            formats,
            render_bgl,
            gather_bgl,
            filter_bgl,
            gather_pipeline,
            filter_pipeline,
            composite_pipeline,
            debug_pipeline,
            uniform_buf,
            linear_sampler,
            depth_copy,
            color_copy: None,
            ss_targets: None,
            dummy_gdf_view: None,
            gather_bgs: None,
            filter_bgs: None,
            render_bgs: None,
            bound_target_size: (0, 0),
            debug_sphere,
            atlases: None,
            extractor: proxy::ProxyExtractor::default(),
            #[cfg(feature = "compute")]
            compute,
            cpu_fallback: cpu_fallback::CpuGiFallback::default(),
            pending_config: None,
            pending_uniforms: DynamicGiUniforms::zeroed(),
            pending_cold_start: false,
            frame_counter: 0,
            active_composite: false,
            active_debug_probes: 0,
            stats: DynamicGiStats::default(),
        }
    }

    /// Rebuilds render pipelines and copy attachments when `formats` changes while keeping probe
    /// atlases and temporal history warm.
    pub fn ensure_formats(&mut self, device: &wgpu::Device, formats: TargetFormats) {
        if self.formats != formats {
            self.formats = formats;
            let (comp, dbg) =
                create_render_pipelines(device, &self.render_bgl, formats, self.hook.as_ref());
            self.composite_pipeline = comp;
            self.debug_pipeline = dbg;
            if !self.depth_copy.reads(formats.samples) {
                self.depth_copy = SceneDepthCopy::new(device, formats.samples);
            }
            self.color_copy = None;
            self.ss_targets = None;
            self.gather_bgs = None;
            self.filter_bgs = None;
            self.render_bgs = None;
            self.bound_target_size = (0, 0);
        }
    }

    /// Resets accumulated temporal probe hysteresis so the next frame initializes fresh.
    pub fn reset_history(&mut self) {
        if let Some(atlases) = &mut self.atlases {
            atlases.history_valid = false;
            atlases.settle_frames_remaining = 0;
        }
        if let Some(ss) = &mut self.ss_targets {
            ss.hist_valid = false;
        }
        #[cfg(feature = "compute")]
        if let Some(comp) = &mut self.compute {
            comp.gdf.invalidate();
        }
        self.frame_counter = 0;
    }

    /// Diagnostic statistics from the most recently prepared frame.
    #[inline]
    pub fn stats(&self) -> DynamicGiStats {
        self.stats
    }

    /// Releases screen-sized transient depth/color copies while preserving probe atlases and
    /// compiled pipelines.
    pub(crate) fn release_transient_targets(&mut self) {
        self.depth_copy.release_texture();
        self.color_copy = None;
        self.ss_targets = None;
        self.gather_bgs = None;
        self.filter_bgs = None;
        self.render_bgs = None;
        self.bound_target_size = (0, 0);
    }

    pub(crate) fn clear_frame(&mut self) {
        self.pending_config = None;
        self.active_composite = false;
        self.active_debug_probes = 0;
        self.stats = DynamicGiStats::default();
    }

    #[inline]
    pub(crate) fn has_draws(&self) -> bool {
        self.active_composite || self.active_debug_probes > 0
    }

    #[inline]
    pub(crate) fn draw_count(&self) -> u32 {
        u32::from(self.active_composite) + u32::from(self.active_debug_probes > 0)
    }

    #[inline]
    pub(crate) fn triangle_count(&self) -> u64 {
        u64::from(self.active_composite)
            + u64::from(self.active_debug_probes) * self.debug_sphere.tri_count
    }

    fn ensure_atlases(&mut self, device: &wgpu::Device, dims: [u32; 3], scene_id: u64) {
        let probe_count = dims[0] * dims[1] * dims[2];
        let ppr = ((probe_count as f32).sqrt().ceil() as u32).max(1);
        let rows = probe_count.div_ceil(ppr).max(1);
        let irr_size = [ppr * IRR_TILE_SIZE, rows * IRR_TILE_SIZE];
        let mom_size = [ppr * MOM_TILE_SIZE, rows * MOM_TILE_SIZE];

        let needs_alloc = self.atlases.as_ref().is_none_or(|a| {
            a.grid_dims != dims || a.irr_size != irr_size || a.mom_size != mom_size
        });
        if needs_alloc {
            #[cfg(feature = "compute")]
            let storage = self.compute.is_some();
            #[cfg(not(feature = "compute"))]
            let storage = false;

            self.atlases = Some(ProbeAtlases::allocate(device, dims, scene_id, storage));
            self.gather_bgs = None;
            self.render_bgs = None;
            #[cfg(feature = "compute")]
            if let Some(comp) = &mut self.compute {
                comp.bind_groups = None;
                comp.gdf.invalidate();
            }
            self.frame_counter = 0;
        } else if let Some(atlases) = &mut self.atlases
            && atlases.prev_scene_id != scene_id
        {
            atlases.prev_scene_id = scene_id;
            atlases.history_valid = false;
            atlases.settle_frames_remaining = 0;
            if let Some(ss) = &mut self.ss_targets {
                ss.hist_valid = false;
            }
            #[cfg(feature = "compute")]
            if let Some(comp) = &mut self.compute {
                comp.gdf.invalidate();
            }
            self.frame_counter = 0;
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "prepares probe atlases, screen copies, geometry proxies, and uniforms for the current frame"
    )]
    pub(crate) fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        (scene, worlds, render_origin): (&Scene, &[glam::Mat4], glam::DVec3),
        config: &DynamicGiConfig,
        camera: &Camera,
        formats: TargetFormats,
        target_size: [u32; 2],
        hdr_output: bool,
        direct_exposure: f32,
    ) {
        self.ensure_formats(device, formats);
        let cfg = config.sanitized();
        if !cfg.active() {
            self.clear_frame();
            return;
        }

        let size = (target_size[0].max(1), target_size[1].max(1));
        self.ensure_atlases(device, cfg.grid_dims, scene.id());
        self.depth_copy.ensure_size(device, size.0, size.1);
        let need_color_realloc = self
            .color_copy
            .as_ref()
            .is_none_or(|(s, fmt, _, _)| *s != size || *fmt != formats.color);
        if need_color_realloc {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("relic-ddgi-opaque-color-copy"),
                size: wgpu::Extent3d {
                    width: size.0,
                    height: size.1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: formats.color,
                usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            self.color_copy = Some((size, formats.color, tex, view));
            self.gather_bgs = None;
            self.filter_bgs = None;
            self.render_bgs = None;
        }
        if self.ss_targets.as_ref().is_none_or(|s| s.size != size) {
            self.ss_targets = Some(ScreenRadianceTargets::allocate(device, size));
            self.gather_bgs = None;
            self.filter_bgs = None;
            self.render_bgs = None;
        }
        if self.bound_target_size != size {
            self.gather_bgs = None;
            self.filter_bgs = None;
            self.render_bgs = None;
            self.bound_target_size = size;
        }

        let lighting = self.extractor.extract(scene, worlds, render_origin);
        let proxy_count = self.extractor.proxies().len() as u32;

        #[cfg(feature = "compute")]
        let used_gpu_compute = self.prepare_compute_buffers(device, queue);
        #[cfg(not(feature = "compute"))]
        let used_gpu_compute = {
            let _ = queue;
            false
        };

        if !used_gpu_compute && self.dummy_gdf_view.is_none() {
            self.dummy_gdf_view = Some(create_dummy_gdf_view(device, queue));
        }

        if let (Some(atlases), Some(depth_view), Some((_, _, _, color_view)), Some(ss)) = (
            &self.atlases,
            self.depth_copy.view(),
            &self.color_copy,
            &self.ss_targets,
        ) {
            if self.gather_bgs.is_none() {
                let gdf_view = {
                    #[cfg(feature = "compute")]
                    {
                        self.compute
                            .as_ref()
                            .map(|c| &c.gdf.view)
                            .or(self.dummy_gdf_view.as_ref())
                    }
                    #[cfg(not(feature = "compute"))]
                    {
                        self.dummy_gdf_view.as_ref()
                    }
                };
                if let Some(gv) = gdf_view {
                    self.gather_bgs = Some(std::array::from_fn(|slot| {
                        device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("relic-ddgi-gather-bg"),
                            layout: &self.gather_bgl,
                            entries: &[
                                wgpu::BindGroupEntry {
                                    binding: 0,
                                    resource: self.uniform_buf.as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 1,
                                    resource: wgpu::BindingResource::TextureView(depth_view),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 2,
                                    resource: wgpu::BindingResource::TextureView(color_view),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 3,
                                    resource: wgpu::BindingResource::TextureView(
                                        &atlases.irr_view[slot],
                                    ),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 4,
                                    resource: wgpu::BindingResource::TextureView(
                                        &atlases.mom_view[slot],
                                    ),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 5,
                                    resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 6,
                                    resource: wgpu::BindingResource::TextureView(
                                        &atlases.state_view[slot],
                                    ),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 7,
                                    resource: wgpu::BindingResource::TextureView(gv),
                                },
                            ],
                        })
                    }));
                }
            }
            if self.filter_bgs.is_none() {
                self.filter_bgs = Some(std::array::from_fn(|hslot| {
                    let prev = 1 - hslot;
                    device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("relic-ddgi-filter-bg"),
                        layout: &self.filter_bgl,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: self.uniform_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: wgpu::BindingResource::TextureView(depth_view),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: wgpu::BindingResource::TextureView(&ss.raw_view),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: wgpu::BindingResource::TextureView(&ss.gbuf_view[hslot]),
                            },
                            wgpu::BindGroupEntry {
                                binding: 4,
                                resource: wgpu::BindingResource::TextureView(&ss.hist_view[prev]),
                            },
                            wgpu::BindGroupEntry {
                                binding: 5,
                                resource: wgpu::BindingResource::TextureView(&ss.gbuf_view[prev]),
                            },
                            wgpu::BindGroupEntry {
                                binding: 6,
                                resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
                            },
                        ],
                    })
                }));
            }
            if self.render_bgs.is_none() {
                let bgs = std::array::from_fn(|idx| {
                    let slot = idx / 2;
                    let hslot = idx % 2;
                    device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("relic-ddgi-render-bg"),
                        layout: &self.render_bgl,
                        entries: &ColorHookBinding::with_entry(
                            self.hook.as_ref(),
                            &[
                                wgpu::BindGroupEntry {
                                    binding: 0,
                                    resource: self.uniform_buf.as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 1,
                                    resource: wgpu::BindingResource::TextureView(depth_view),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 2,
                                    resource: wgpu::BindingResource::TextureView(color_view),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 3,
                                    resource: wgpu::BindingResource::TextureView(
                                        &atlases.irr_view[slot],
                                    ),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 4,
                                    resource: wgpu::BindingResource::TextureView(
                                        &atlases.mom_view[slot],
                                    ),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 5,
                                    resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 6,
                                    resource: wgpu::BindingResource::TextureView(
                                        &atlases.state_view[slot],
                                    ),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 7,
                                    resource: wgpu::BindingResource::TextureView(
                                        &ss.hist_view[hslot],
                                    ),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 8,
                                    resource: wgpu::BindingResource::TextureView(
                                        &ss.gbuf_view[hslot],
                                    ),
                                },
                            ],
                        ),
                    })
                });
                self.render_bgs = Some(bgs);
            }
        }

        let Some(atlases) = &mut self.atlases else {
            return;
        };
        let grid_min = cfg.resolved_grid_min(camera.eye);
        let time_step = if scene.time.is_finite() && scene.time > 0.0 {
            (scene.time * 60.0).round() as u32
        } else {
            0
        };
        let content_hash = compute_gi_content_hash(
            &cfg,
            grid_min,
            time_step,
            self.extractor.proxies(),
            &lighting,
        );
        let history_valid = atlases.history_valid;
        if !history_valid {
            atlases.last_content_hash = content_hash;
            atlases.settle_frames_remaining = 0;
        } else if content_hash != atlases.last_content_hash {
            atlases.last_content_hash = content_hash;
            atlases.settle_frames_remaining = if cfg.hysteresis > 1e-4 { 12 } else { 1 };
        }
        let prev_grid_min = if history_valid {
            atlases.prev_grid_min
        } else {
            grid_min
        };
        let effective_hyst = if history_valid { cfg.hysteresis } else { 0.0 };
        let rot = frame_ray_rotation(time_step);
        self.frame_counter = time_step;

        let vp = camera.view_proj();
        let inv_vp = vp.inverse();
        let (w_f, h_f) = (size.0 as f32, size.1 as f32);

        let (prev_vp, ss_hist_valid) = self
            .ss_targets
            .as_ref()
            .map_or((vp, false), |s| (s.prev_view_proj, s.hist_valid));
        let grid_max = grid_min
            + glam::Vec3::new(
                (cfg.grid_dims[0] - 1) as f32,
                (cfg.grid_dims[1] - 1) as f32,
                (cfg.grid_dims[2] - 1) as f32,
            ) * glam::Vec3::from_array(cfg.probe_spacing);

        let (gdf_min_voxel, gdf_inv_size_band, gdf_dims_quads, used_gdf, dirty_voxels) = {
            #[cfg(feature = "compute")]
            if let Some(comp) = &mut self.compute {
                comp.gdf.prepare_update(
                    queue,
                    grid_min,
                    grid_max,
                    glam::Vec3::from_array(cfg.probe_spacing),
                    self.extractor.proxies(),
                );
                let vs = comp.gdf.voxel_size;
                let gs = comp.gdf.gdf_size;
                (
                    [
                        comp.gdf.gdf_min.x,
                        comp.gdf.gdf_min.y,
                        comp.gdf.gdf_min.z,
                        vs.max_element().max(0.05),
                    ],
                    [1.0 / gs.x, 1.0 / gs.y, 1.0 / gs.z, comp.gdf.sdf_band],
                    [
                        gdf::GDF_DIM_X,
                        gdf::GDF_DIM_Y,
                        gdf::GDF_DIM_Z,
                        comp.gdf.quad_indices.len() as u32,
                    ],
                    true,
                    comp.gdf.last_dirty_voxels,
                )
            } else {
                (
                    [0.0, 0.0, 0.0, 1.0],
                    [1.0, 1.0, 1.0, 100.0],
                    [1, 1, 1, 0],
                    false,
                    0,
                )
            }
            #[cfg(not(feature = "compute"))]
            {
                let _ = grid_max;
                (
                    [0.0, 0.0, 0.0, 1.0],
                    [1.0, 1.0, 1.0, 100.0],
                    [1, 1, 1, 0],
                    false,
                    0,
                )
            }
        };
        let temporal_alpha = if !ss_hist_valid || !history_valid || cfg.hysteresis <= 1e-4 {
            1.0
        } else {
            (1.0 - cfg.hysteresis * 0.72).clamp(0.18, 0.55)
        };
        let dfao_strength = if used_gdf && cfg.contact_gi_intensity > 1e-4 {
            0.88
        } else if used_gdf {
            0.35
        } else {
            0.0
        };

        self.pending_uniforms = DynamicGiUniforms {
            view_proj: vp.to_cols_array_2d(),
            inv_view_proj: inv_vp.to_cols_array_2d(),
            camera_pos_hdr: [
                camera.eye.x,
                camera.eye.y,
                camera.eye.z,
                if hdr_output { 1.0 } else { 0.0 },
            ],
            viewport: [w_f, h_f, 1.0 / w_f, 1.0 / h_f],
            grid_min_hysteresis: [grid_min.x, grid_min.y, grid_min.z, effective_hyst],
            prev_grid_min_valid: [
                prev_grid_min.x,
                prev_grid_min.y,
                prev_grid_min.z,
                if history_valid { 1.0 } else { 0.0 },
            ],
            probe_spacing_max_dist: [
                cfg.probe_spacing[0],
                cfg.probe_spacing[1],
                cfg.probe_spacing[2],
                cfg.max_ray_distance,
            ],
            inv_probe_spacing_intensity: [
                1.0 / cfg.probe_spacing[0],
                1.0 / cfg.probe_spacing[1],
                1.0 / cfg.probe_spacing[2],
                cfg.irradiance_intensity,
            ],
            biases_bounce_sky: [
                cfg.normal_bias,
                cfg.view_bias,
                cfg.bounce_intensity,
                cfg.sky_intensity,
            ],
            sky_up_radius: [
                lighting.sky_up[0],
                lighting.sky_up[1],
                lighting.sky_up[2],
                cfg.debug_probe_radius,
            ],
            sky_ground_exposure: [
                lighting.sky_ground[0],
                lighting.sky_ground[1],
                lighting.sky_ground[2],
                direct_exposure,
            ],
            rot_row0: [rot[0].x, rot[0].y, rot[0].z, lighting.direct_chroma[0]],
            rot_row1: [rot[1].x, rot[1].y, rot[1].z, lighting.direct_chroma[1]],
            rot_row2: [rot[2].x, rot[2].y, rot[2].z, lighting.direct_chroma[2]],
            atlas_inv_sizes: [
                1.0 / (atlases.irr_size[0] as f32),
                1.0 / (atlases.irr_size[1] as f32),
                1.0 / (atlases.mom_size[0] as f32),
                1.0 / (atlases.mom_size[1] as f32),
            ],
            lumen_params: [
                cfg.specular_intensity,
                cfg.contact_gi_intensity,
                cfg.contact_gi_radius,
                (time_step & 63) as f32,
            ],
            prev_view_proj: prev_vp.to_cols_array_2d(),
            gdf_min_voxel,
            gdf_inv_size_band,
            gdf_dims_quads,
            gi_filter_params: [
                temporal_alpha,
                if ss_hist_valid && history_valid {
                    1.0
                } else {
                    0.0
                },
                dfao_strength,
                0.0,
            ],
            grid_dims: [
                cfg.grid_dims[0],
                cfg.grid_dims[1],
                cfg.grid_dims[2],
                atlases.probe_count,
            ],
            counts: [
                cfg.rays_per_probe,
                proxy_count,
                lighting.light_count,
                atlases.probes_per_row,
            ],
            lights: lighting.lights,
        };
        if let Some(ss) = &mut self.ss_targets {
            if ss.hist_valid {
                ss.hist_slot = 1 - ss.hist_slot;
            }
            ss.prev_view_proj = vp;
        }
        self.pending_cold_start = !history_valid;
        self.pending_config = Some(cfg);
        self.active_composite = cfg.irradiance_intensity > 1e-4
            || cfg.specular_intensity > 1e-4
            || cfg.contact_gi_intensity > 1e-4;
        self.active_debug_probes = if cfg.debug_probes {
            atlases.probe_count
        } else {
            0
        };
        self.stats = DynamicGiStats {
            probe_count: atlases.probe_count,
            rays_per_probe: cfg.rays_per_probe,
            proxy_count,
            light_count: lighting.light_count,
            used_gpu_compute,
            used_gdf_sphere_trace: used_gdf,
            gdf_dirty_voxels: dirty_voxels,
            #[cfg(feature = "compute")]
            surface_cache_entries: if used_gdf {
                proxy_count * gdf::SC_CARDS_PER_PROXY as u32
            } else {
                0
            },
            #[cfg(not(feature = "compute"))]
            surface_cache_entries: 0,
        };

        if !used_gpu_compute && let Some(atlases) = &mut self.atlases {
            if self.pending_cold_start || atlases.settle_frames_remaining > 0 {
                let dst = atlases.active_slot;
                self.cpu_fallback.update_atlases(
                    queue,
                    &cfg,
                    grid_min,
                    rot,
                    self.extractor.proxies(),
                    &lighting,
                    atlases.probes_per_row,
                    atlases.state_size,
                    atlases.irr_size,
                    atlases.mom_size,
                    &atlases.state_tex[dst],
                    &atlases.irr_tex[dst],
                    &atlases.mom_tex[dst],
                    effective_hyst,
                );
                atlases.settle_frames_remaining = atlases.settle_frames_remaining.saturating_sub(1);
                atlases.history_valid = true;
                atlases.prev_grid_min = grid_min;
                self.pending_cold_start = false;
            }
            queue.write_buffer(
                &self.uniform_buf,
                0,
                bytemuck::bytes_of(&self.pending_uniforms),
            );
        }
    }
}
