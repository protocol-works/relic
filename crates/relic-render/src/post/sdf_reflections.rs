//! World-Space SDF + Surface Radiance Cache Specular Reflections ([`SdfReflectionsConfig`]).
//!
//! Solves screen-space reflections' screen-edge and off-screen dropout by sphere-tracing
//! world-space rays through a compact 3D `R16Float` Signed Distance Field and prefiltered 3D
//! Surface Radiance Cache (`Rgba8Unorm` albedo/roughness + `Rgba16Float` HDR emissive/multi-bounce
//! radiance) whenever screen-space reflections miss screen bounds, hit back-faces, or fade near
//! viewport borders.

mod config;
mod volume;

use std::collections::HashMap;

use glam::{DVec3, Vec2, Vec3};
use relic_core::{Aabb, Camera, Scene, SurfaceCacheVolume, SurfaceProxy};

pub use self::config::{MAX_SDF_REFLECTION_STEPS, SdfReflectionsConfig};
use self::config::{SdfReflectionsPipelines, SdfReflectionsUniforms};
use self::volume::{
    ExtractedSdfLighting, GpuSurfaceCacheTextures, extract_sdf_lighting, hash_surface_cache_inputs,
};
use super::EffectComposer;
use super::create_2d_attachment;
#[cfg(test)]
use super::sdf_reflections_wgsl::{
    SDF_REFL_COMPOSITE_WGSL, SDF_REFL_FILTER_WGSL, SDF_REFL_TRACE_WGSL, SDF_REFL_UNIFORMS_WGSL,
};
#[cfg(not(feature = "postfx-extended"))]
use super::ssr_surface::{SURFACE_NORMAL_FORMAT, SURFACE_SPECULAR_FORMAT, SsrSurfacePipeline};
use super::stage::{
    Attachment, StageCx, buffer_entry, fullscreen_pass, sampler_bind, uniform_buffer, view_entry,
};
use super::taa::{is_camera_cut, reprojection_matrix};
use super::taa_velocity::VELOCITY_FORMAT;
use crate::color_hook::ColorHookBinding;
#[cfg(not(feature = "postfx-extended"))]
use crate::context::DEPTH_FORMAT;
#[cfg(not(feature = "postfx-extended"))]
use crate::timing::{PassTimer, sub_pass_writes};

pub(super) const SDF_HALF_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const SDF_TEMPORAL_BLEND: f32 = 0.85;

#[cfg(not(feature = "postfx-extended"))]
#[derive(Debug)]
struct FallbackSurfaceTargets {
    normal_roughness: Attachment,
    specular: Attachment,
    depth: Attachment,
}

#[derive(Debug)]
struct SdfReflectionsTargets {
    trace_out: Attachment,
    refl_half: [Attachment; 2],
    temporal_allocated: bool,
    out: Attachment,
}

#[derive(Debug)]
struct SdfReflectionsBindGroups {
    velocity_view: Option<wgpu::TextureView>,
    ssr_active: bool,
    volume_dims: [u32; 3],
    trace: wgpu::BindGroup,
    filter_composite: [(wgpu::BindGroup, wgpu::BindGroup); 2],
}

/// Lazy World-Space SDF + Surface Radiance Cache reflection stage.
#[derive(Debug)]
pub(super) struct SdfReflectionsStage {
    #[cfg(not(feature = "postfx-extended"))]
    fallback_surface_pipeline: SsrSurfacePipeline,
    #[cfg(not(feature = "postfx-extended"))]
    fallback_surface: Option<FallbackSurfaceTargets>,
    ubo: wgpu::Buffer,
    trilinear_sampler: wgpu::Sampler,
    _dummy_rgba16_tex: wgpu::Texture,
    dummy_rgba16_view: wgpu::TextureView,
    _dummy_velocity_tex: wgpu::Texture,
    dummy_velocity_view: wgpu::TextureView,
    gpu_volume: Option<GpuSurfaceCacheTextures>,
    cached_proxy_hash: Option<u64>,
    cached_volume_id: Option<u64>,
    bake_count: u64,
    proxy_scratch: Vec<SurfaceProxy>,
    tex_avg_cache: HashMap<u64, [f32; 3]>,
    lighting: ExtractedSdfLighting,
    pipelines: Option<SdfReflectionsPipelines>,
    targets: Option<SdfReflectionsTargets>,
    bind_groups: Option<SdfReflectionsBindGroups>,
    prev_camera: Option<Camera>,
    history_idx: usize,
    history_valid: bool,
}

impl SdfReflectionsStage {
    pub(super) fn new(device: &wgpu::Device, hook: Option<&ColorHookBinding>) -> Self {
        #[cfg(feature = "postfx-extended")]
        let _ = hook;
        let (dummy_rgba16_tex, dummy_rgba16_view) =
            create_2d_attachment(device, "relic-sdf-refl-dummy-rgba16", 1, 1, SDF_HALF_FORMAT);
        let (dummy_velocity_tex, dummy_velocity_view) =
            create_2d_attachment(device, "relic-sdf-refl-dummy-vel", 1, 1, VELOCITY_FORMAT);
        Self {
            #[cfg(not(feature = "postfx-extended"))]
            fallback_surface_pipeline: SsrSurfacePipeline::with_hook(device, hook),
            #[cfg(not(feature = "postfx-extended"))]
            fallback_surface: None,
            ubo: uniform_buffer::<SdfReflectionsUniforms>(device, "relic-sdf-refl-ub"),
            trilinear_sampler: device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("relic-sdf-refl-trilinear-sampler"),
                address_mode_u: wgpu::AddressMode::ClampToEdge,
                address_mode_v: wgpu::AddressMode::ClampToEdge,
                address_mode_w: wgpu::AddressMode::ClampToEdge,
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                mipmap_filter: wgpu::MipmapFilterMode::Linear,
                ..Default::default()
            }),
            _dummy_rgba16_tex: dummy_rgba16_tex,
            dummy_rgba16_view,
            _dummy_velocity_tex: dummy_velocity_tex,
            dummy_velocity_view,
            gpu_volume: None,
            cached_proxy_hash: None,
            cached_volume_id: None,
            bake_count: 0,
            proxy_scratch: Vec::new(),
            tex_avg_cache: HashMap::new(),
            lighting: ExtractedSdfLighting::default(),
            pipelines: None,
            targets: None,
            bind_groups: None,
            prev_camera: None,
            history_idx: 0,
            history_valid: false,
        }
    }

    #[cfg(not(feature = "postfx-extended"))]
    pub(super) fn surface_pipeline(&self) -> &SsrSurfacePipeline {
        &self.fallback_surface_pipeline
    }

    #[cfg(not(feature = "postfx-extended"))]
    pub(super) fn prepare_fallback_surface(
        &mut self,
        device: &wgpu::Device,
        width: u32,
        height: u32,
    ) {
        if self.fallback_surface.is_some() {
            return;
        }
        self.fallback_surface = Some(FallbackSurfaceTargets {
            normal_roughness: Attachment::new(
                device,
                "relic-sdf-surface-normal",
                width,
                height,
                SURFACE_NORMAL_FORMAT,
            ),
            specular: Attachment::new(
                device,
                "relic-sdf-surface-specular",
                width,
                height,
                SURFACE_SPECULAR_FORMAT,
            ),
            depth: Attachment::new(
                device,
                "relic-sdf-surface-depth",
                width,
                height,
                DEPTH_FORMAT,
            ),
        });
        self.bind_groups = None;
    }

    #[cfg(not(feature = "postfx-extended"))]
    pub(super) fn has_fallback_surface(&self) -> bool {
        self.fallback_surface.is_some()
    }

    #[cfg(not(feature = "postfx-extended"))]
    pub(super) fn begin_fallback_surface<'e>(
        &'e self,
        encoder: &'e mut wgpu::CommandEncoder,
        timer: Option<&PassTimer>,
    ) -> Option<wgpu::RenderPass<'e>> {
        let surface = self.fallback_surface.as_ref()?;
        let clear = |view, color| {
            Some(wgpu::RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(color),
                    store: wgpu::StoreOp::Store,
                },
            })
        };
        let no_receiver = wgpu::Color {
            r: 0.5,
            g: 0.5,
            b: 1.0,
            a: 0.0,
        };
        Some(encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("relic-sdf-surface-pass"),
            color_attachments: &[
                clear(&surface.normal_roughness.view, no_receiver),
                clear(&surface.specular.view, wgpu::Color::BLACK),
            ],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &surface.depth.view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: sub_pass_writes(timer, "sdf reflections", "sdf_refl:surface"),
            occlusion_query_set: None,
            multiview_mask: None,
        }))
    }

    pub(super) fn has_pipelines_for(
        &self,
        msaa: bool,
        hdr_format: wgpu::TextureFormat,
        hook: Option<&ColorHookBinding>,
    ) -> bool {
        self.pipelines.as_ref().is_some_and(|p| {
            p.msaa == msaa && p.hdr_format == hdr_format && p.hooked == hook.is_some()
        })
    }

    pub(super) fn warm_pipelines(
        &mut self,
        device: &wgpu::Device,
        msaa: bool,
        hdr_format: wgpu::TextureFormat,
        hook: Option<&ColorHookBinding>,
    ) {
        if !self.has_pipelines_for(msaa, hdr_format, hook) {
            self.pipelines = Some(SdfReflectionsPipelines::build(
                device, msaa, hdr_format, hook,
            ));
            self.bind_groups = None;
        }
    }

    pub(super) fn reset_history(&mut self) {
        self.prev_camera = None;
        self.history_idx = 0;
        self.history_valid = false;
    }

    pub(super) fn release(&mut self) {
        #[cfg(not(feature = "postfx-extended"))]
        {
            self.fallback_surface = None;
        }
        self.targets = None;
        self.bind_groups = None;
        self.reset_history();
    }

    pub(super) fn has_attachments(&self) -> bool {
        #[cfg(not(feature = "postfx-extended"))]
        let has_fb = self.fallback_surface.is_some();
        #[cfg(feature = "postfx-extended")]
        let has_fb = false;
        has_fb || self.targets.is_some()
    }

    pub(super) fn bytes(&self) -> u64 {
        #[cfg(not(feature = "postfx-extended"))]
        let fb_bytes = self.fallback_surface.as_ref().map_or(0, |s| {
            s.normal_roughness.bytes() + s.specular.bytes() + s.depth.bytes()
        });
        #[cfg(feature = "postfx-extended")]
        let fb_bytes = 0;
        let vol_bytes = self
            .gpu_volume
            .as_ref()
            .map_or(0, GpuSurfaceCacheTextures::bytes);
        let target_bytes = self.targets.as_ref().map_or(0, |t| {
            let hist = if t.temporal_allocated {
                t.refl_half[0].bytes() + t.refl_half[1].bytes()
            } else {
                t.refl_half[0].bytes()
            };
            t.trace_out.bytes() + hist + t.out.bytes()
        });
        fb_bytes + vol_bytes + target_bytes
    }

    pub(super) fn bake_count(&self) -> u64 {
        self.bake_count
    }

    pub(super) fn upload_explicit_volume(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        volume: &SurfaceCacheVolume,
    ) {
        if self.cached_volume_id == Some(volume.content_id()) {
            return;
        }
        let dims = volume.dims();
        let mips = volume.mip_count().max(1);
        let needs_alloc = self
            .gpu_volume
            .as_ref()
            .is_none_or(|v| v.dims != dims || v.mip_count != mips);
        if needs_alloc {
            self.gpu_volume = Some(GpuSurfaceCacheTextures::allocate(
                device,
                dims,
                mips,
                volume.bounds(),
                volume.voxel_size(),
            ));
            self.bind_groups = None;
        }
        if let Some(gpu_vol) = &mut self.gpu_volume {
            gpu_vol.upload(queue, volume);
        }
        self.cached_volume_id = Some(volume.content_id());
        self.cached_proxy_hash = None;
    }

    pub(super) fn sync_from_scene(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        render_origin: DVec3,
    ) {
        self.lighting = extract_sdf_lighting(scene, render_origin);
        let cfg = scene.surface_cache().copied().unwrap_or_default();
        if !cfg.enabled {
            return;
        }
        let clean_cfg = cfg.sanitized();
        scene.extract_surface_proxies_with_cache(
            render_origin,
            &mut self.tex_avg_cache,
            &mut self.proxy_scratch,
        );
        let hash = hash_surface_cache_inputs(&clean_cfg, &self.proxy_scratch);
        if self.cached_proxy_hash == Some(hash) && self.gpu_volume.is_some() {
            return;
        }

        let volume = SurfaceCacheVolume::bake_with_config(&clean_cfg, &self.proxy_scratch);
        let dims = volume.dims();
        let mips = volume.mip_count().max(1);
        let needs_alloc = self
            .gpu_volume
            .as_ref()
            .is_none_or(|v| v.dims != dims || v.mip_count != mips);
        if needs_alloc {
            self.gpu_volume = Some(GpuSurfaceCacheTextures::allocate(
                device,
                dims,
                mips,
                volume.bounds(),
                volume.voxel_size(),
            ));
            self.bind_groups = None;
        }
        if let Some(gpu_vol) = &mut self.gpu_volume {
            gpu_vol.upload(queue, &volume);
        }
        self.cached_proxy_hash = Some(hash);
        self.cached_volume_id = Some(volume.content_id());
        self.bake_count += 1;
    }

    pub(super) fn prepare(
        &mut self,
        cx: &StageCx<'_>,
        color: &wgpu::TextureView,
        pre_ssr_color: &wgpu::TextureView,
        surface_views: Option<(&wgpu::TextureView, &wgpu::TextureView, &wgpu::TextureView)>,
        ssr_views: Option<(&wgpu::TextureView, &wgpu::TextureView)>,
        temporal: bool,
        motion: Option<(&wgpu::TextureView, &wgpu::TextureView)>,
    ) -> Option<wgpu::TextureView> {
        #[cfg(not(feature = "postfx-extended"))]
        let surface_views = surface_views.or_else(|| {
            let s = self.fallback_surface.as_ref()?;
            Some((&s.normal_roughness.view, &s.specular.view, &s.depth.view))
        });
        let (surf_nr, surf_f0, surf_depth) = surface_views?;

        if self.gpu_volume.is_none() {
            let empty_vol =
                SurfaceCacheVolume::bake(Aabb::new(Vec3::splat(-8.0), Vec3::splat(8.0)), &[]);
            self.upload_explicit_volume(cx.device, cx.queue, &empty_vol);
        }
        let gpu_vol = self.gpu_volume.as_ref()?;

        let hook = cx.hook_binding();
        if !self.has_pipelines_for(cx.msaa, cx.hdr_format, hook) {
            self.pipelines = Some(SdfReflectionsPipelines::build(
                cx.device,
                cx.msaa,
                cx.hdr_format,
                hook,
            ));
            self.bind_groups = None;
        }

        let (hw, hh) = (cx.width.div_ceil(2).max(1), cx.height.div_ceil(2).max(1));
        let (hist_w, hist_h) = if temporal { (hw, hh) } else { (1, 1) };
        let targets = self.targets.get_or_insert_with(|| SdfReflectionsTargets {
            trace_out: Attachment::new(cx.device, "relic-sdf-refl-trace", hw, hh, SDF_HALF_FORMAT),
            refl_half: [
                Attachment::new(cx.device, "relic-sdf-refl-half-0", hw, hh, SDF_HALF_FORMAT),
                Attachment::new(
                    cx.device,
                    "relic-sdf-refl-half-1",
                    hist_w,
                    hist_h,
                    SDF_HALF_FORMAT,
                ),
            ],
            temporal_allocated: temporal,
            out: Attachment::new(
                cx.device,
                "relic-sdf-refl-color",
                cx.width,
                cx.height,
                cx.hdr_format,
            ),
        });

        let mut history_changed = false;
        if temporal != targets.temporal_allocated {
            targets.refl_half[1] = Attachment::new(
                cx.device,
                "relic-sdf-refl-half-1",
                hist_w,
                hist_h,
                SDF_HALF_FORMAT,
            );
            targets.temporal_allocated = temporal;
            self.prev_camera = None;
            self.history_idx = 0;
            self.history_valid = false;
            history_changed = true;
        }

        let incoming_vel = motion.map(|(v, _)| v.clone());
        let ssr_active = ssr_views.is_some();
        let rebind_needed = self.bind_groups.as_ref().is_none_or(|b| {
            b.velocity_view != incoming_vel
                || b.ssr_active != ssr_active
                || b.volume_dims != gpu_vol.dims
        });
        if cx.rebuild || history_changed || rebind_needed || ssr_active {
            self.bind_groups = None;
        }

        if self.bind_groups.is_none()
            && let Some(pipes) = &self.pipelines
        {
            let bind = |label, layout, entries: &[wgpu::BindGroupEntry<'_>]| {
                cx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(label),
                    layout,
                    entries,
                })
            };
            let (ssr_hit_view, ssr_refl_view) =
                ssr_views.unwrap_or((&self.dummy_rgba16_view, &self.dummy_rgba16_view));
            let (vel_view, mdepth_view) = motion.unwrap_or((&self.dummy_velocity_view, surf_depth));

            let trace = bind(
                "relic-sdf-refl-trace-bg",
                &pipes.trace_bgl,
                &[
                    buffer_entry(0, &self.ubo),
                    view_entry(1, cx.depth),
                    view_entry(2, surf_nr),
                    view_entry(3, surf_f0),
                    view_entry(4, surf_depth),
                    view_entry(5, &gpu_vol.sdf_view),
                    view_entry(6, &gpu_vol.albedo_view),
                    view_entry(7, &gpu_vol.radiance_view),
                    sampler_bind(8, &self.trilinear_sampler),
                    view_entry(9, ssr_refl_view),
                ],
            );

            let filter_composite = std::array::from_fn(|i| {
                let prev_hist = &targets.refl_half[1 - i].view;
                let curr_refl = &targets.refl_half[i].view;
                let filter_bg = bind(
                    "relic-sdf-refl-filter-bg",
                    &pipes.filter_bgl,
                    &[
                        buffer_entry(0, &self.ubo),
                        view_entry(1, cx.depth),
                        view_entry(2, &targets.trace_out.view),
                        view_entry(3, surf_nr),
                        view_entry(4, surf_f0),
                        view_entry(5, surf_depth),
                        view_entry(6, prev_hist),
                        sampler_bind(7, &self.trilinear_sampler),
                        view_entry(8, vel_view),
                        view_entry(9, mdepth_view),
                    ],
                );
                let comp_entries = ColorHookBinding::with_entry(
                    hook,
                    &[
                        buffer_entry(0, &self.ubo),
                        view_entry(1, cx.depth),
                        view_entry(2, color),
                        view_entry(3, pre_ssr_color),
                        view_entry(4, curr_refl),
                        view_entry(5, surf_nr),
                        view_entry(6, surf_f0),
                        view_entry(7, surf_depth),
                        view_entry(8, ssr_hit_view),
                        view_entry(9, ssr_refl_view),
                        sampler_bind(10, &self.trilinear_sampler),
                    ],
                );
                let comp_bg = bind(
                    "relic-sdf-refl-composite-bg",
                    &pipes.composite_bgl,
                    &comp_entries,
                );
                (filter_bg, comp_bg)
            });

            self.bind_groups = Some(SdfReflectionsBindGroups {
                velocity_view: incoming_vel,
                ssr_active,
                volume_dims: gpu_vol.dims,
                trace,
                filter_composite,
            });
        }

        Some(targets.out.view.clone())
    }

    pub(super) fn encode(
        &mut self,
        cx: &StageCx<'_>,
        encoder: &mut wgpu::CommandEncoder,
        belt: Option<&mut crate::upload::StagingBelt>,
        cfg: &SdfReflectionsConfig,
        ssr_params: Option<(f32, f32)>,
        velocity_stamped: bool,
    ) {
        let (Some(pipes), Some(targets), Some(bgs), Some(gpu_vol)) = (
            &self.pipelines,
            &self.targets,
            &self.bind_groups,
            &self.gpu_volume,
        ) else {
            return;
        };

        let proj = cx.camera.proj_matrix();
        let inv_view = cx.camera.view_matrix().inverse();
        let unjittered = cx.camera.with_jitter(Vec2::ZERO);
        let camera_cut = self
            .prev_camera
            .as_ref()
            .is_none_or(|prev| is_camera_cut(prev, &unjittered));
        let use_temporal = cfg.temporal && targets.temporal_allocated;
        let history_valid = use_temporal && self.history_valid && !camera_cut;
        let prev_view_proj = self
            .prev_camera
            .as_ref()
            .map_or_else(|| unjittered.view_proj(), Camera::view_proj);
        let reproject =
            reprojection_matrix(cx.camera.view_proj(), prev_view_proj, cx.camera.jitter);

        let (hw, hh) = (
            targets.trace_out.width as f32,
            targets.trace_out.height as f32,
        );
        let span = (gpu_vol.bounds.max - gpu_vol.bounds.min).max(Vec3::splat(1e-3));
        let min_vox = gpu_vol.voxel_size.min_element().max(1e-3);
        let max_vox = gpu_vol.voxel_size.max_element().max(1e-3);
        let max_mip = (gpu_vol.mip_count.saturating_sub(1)) as f32;
        let (has_ssr, ssr_max_rough, ssr_thick) = match ssr_params {
            Some((mr, th)) => (1.0, mr, th),
            None => (0.0, 0.6, 0.3),
        };

        let uniforms = SdfReflectionsUniforms {
            proj: proj.to_cols_array_2d(),
            inv_proj: proj.inverse().to_cols_array_2d(),
            inv_view: inv_view.to_cols_array_2d(),
            reproject: reproject.to_cols_array_2d(),
            viewport: cx.viewport(),
            half_viewport: [hw, hh, 1.0 / hw, 1.0 / hh],
            vol_min: [
                gpu_vol.bounds.min.x,
                gpu_vol.bounds.min.y,
                gpu_vol.bounds.min.z,
                min_vox,
            ],
            vol_max: [
                gpu_vol.bounds.max.x,
                gpu_vol.bounds.max.y,
                gpu_vol.bounds.max.z,
                max_vox,
            ],
            vol_inv_span: [1.0 / span.x, 1.0 / span.y, 1.0 / span.z, max_mip],
            params: [
                cfg.intensity.max(0.0),
                cfg.max_distance.clamp(0.5, 500.0),
                cfg.roughness_cutoff.clamp(0.02, 1.0),
                cfg.sky_fallback.clamp(0.0, 8.0),
            ],
            params2: [
                cfg.max_steps.clamp(4, MAX_SDF_REFLECTION_STEPS) as f32,
                has_ssr,
                ssr_max_rough,
                ssr_thick,
            ],
            temporal: [
                if use_temporal {
                    SDF_TEMPORAL_BLEND
                } else {
                    0.0
                },
                if history_valid { 1.0 } else { 0.0 },
                if velocity_stamped { 1.0 } else { 0.0 },
                self.lighting.light_count as f32,
            ],
            sun_dir_intensity: [
                self.lighting.sun_dir[0],
                self.lighting.sun_dir[1],
                self.lighting.sun_dir[2],
                self.lighting.sun_intensity,
            ],
            sun_color_gi: [
                self.lighting.sun_color[0],
                self.lighting.sun_color[1],
                self.lighting.sun_color[2],
                cfg.gi_intensity.clamp(0.0, 2.0),
            ],
            sky_up: [
                self.lighting.sky_up[0],
                self.lighting.sky_up[1],
                self.lighting.sky_up[2],
                0.0,
            ],
            sky_ground: [
                self.lighting.sky_ground[0],
                self.lighting.sky_ground[1],
                self.lighting.sky_ground[2],
                0.0,
            ],
            lights_pos_range: self.lighting.lights_pos_range,
            lights_color: self.lighting.lights_color,
        };
        crate::upload::write_buffer_maybe_belt(
            cx.queue,
            encoder,
            belt,
            &self.ubo,
            0,
            bytemuck::bytes_of(&uniforms),
        );

        fullscreen_pass(
            encoder,
            "relic-sdf-refl-trace-pass",
            &targets.trace_out.view,
            &pipes.trace,
            &bgs.trace,
            cx.sub_timestamps("sdf reflections", "sdf_refl:trace"),
        );

        let curr = if use_temporal {
            self.history_idx & 1
        } else {
            0
        };
        let (filter_bg, comp_bg) = &bgs.filter_composite[curr];
        fullscreen_pass(
            encoder,
            "relic-sdf-refl-filter-pass",
            &targets.refl_half[curr].view,
            &pipes.filter,
            filter_bg,
            cx.sub_timestamps("sdf reflections", "sdf_refl:filter"),
        );
        fullscreen_pass(
            encoder,
            "relic-sdf-refl-composite-pass",
            &targets.out.view,
            &pipes.composite,
            comp_bg,
            cx.sub_timestamps("sdf reflections", "sdf_refl:composite"),
        );

        if use_temporal {
            self.history_idx = 1 - curr;
            self.prev_camera = Some(unjittered);
            self.history_valid = true;
        } else {
            self.history_valid = false;
        }
    }
}

impl EffectComposer {
    /// Uploads a pre-baked [`SurfaceCacheVolume`] directly into `EffectComposer`'s 3D SDF and
    /// Surface Radiance Cache textures (`R16Float` + `Rgba8Unorm` + `Rgba16Float`).
    pub fn set_sdf_reflection_volume(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        volume: &SurfaceCacheVolume,
    ) {
        let hook = self.lazy.hook_binding_any().cloned();
        self.lazy
            .sdf_reflections
            .get_or_insert_with(|| Box::new(SdfReflectionsStage::new(device, hook.as_ref())))
            .upload_explicit_volume(device, queue, volume);
    }

    /// Synchronizes `EffectComposer`'s cached 3D SDF and Surface Radiance Cache textures from
    /// `scene`, re-baking on CPU (`< 2 ms`) only when proxy transforms/materials or
    /// [`relic_core::SurfaceCacheConfig`] changed.
    pub(crate) fn sync_sdf_reflections_from_scene(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        render_origin: DVec3,
    ) {
        if !self.config.sdf_reflections.active() {
            return;
        }
        let hook = self.lazy.hook_binding_any().cloned();
        self.lazy
            .sdf_reflections
            .get_or_insert_with(|| Box::new(SdfReflectionsStage::new(device, hook.as_ref())))
            .sync_from_scene(device, queue, scene, render_origin);
    }

    /// Returns `true` if any screen-sized World-Space SDF reflection attachment is allocated.
    pub fn has_sdf_reflections_attachments(&self) -> bool {
        self.lazy
            .sdf_reflections
            .as_ref()
            .is_some_and(|s| s.has_attachments())
    }

    /// Number of 3D [`SurfaceCacheVolume`] CPU bakes performed by this composer.
    #[must_use]
    pub fn sdf_reflections_bake_count(&self) -> u64 {
        self.lazy
            .sdf_reflections
            .as_ref()
            .map_or(0, |s| s.bake_count())
    }
}

/// Compiles every SDF reflection shader variant (1×/MSAA, with/without [`ColorHookBinding`]) on
/// `device` for `shader_census`.
#[cfg(test)]
pub(crate) fn compile_every_sdf_reflections_shader(
    device: &wgpu::Device,
    msaa: bool,
    hook: Option<&ColorHookBinding>,
) {
    let _ = SdfReflectionsPipelines::build(device, msaa, wgpu::TextureFormat::Rgba16Float, hook);
}

/// Returns all WGSL shader variants of the SDF Reflections pass for cross-backend MSL/SPIR-V/HLSL
/// validation.
#[cfg(test)]
pub(crate) fn cross_backend_wgsl_sources() -> Vec<(&'static str, String)> {
    use super::stage::fullscreen_source;
    let trace_body = format!("{SDF_REFL_UNIFORMS_WGSL}\n{SDF_REFL_TRACE_WGSL}");
    let filter_body = format!("{SDF_REFL_UNIFORMS_WGSL}\n{SDF_REFL_FILTER_WGSL}");
    let comp_body = format!("{SDF_REFL_UNIFORMS_WGSL}\n{SDF_REFL_COMPOSITE_WGSL}");
    vec![
        (
            "post/sdf_refl_trace_1x",
            fullscreen_source(Some(false), false, &trace_body),
        ),
        (
            "post/sdf_refl_trace_msaa",
            fullscreen_source(Some(true), false, &trace_body),
        ),
        (
            "post/sdf_refl_filter_1x",
            fullscreen_source(Some(false), false, &filter_body),
        ),
        (
            "post/sdf_refl_filter_msaa",
            fullscreen_source(Some(true), false, &filter_body),
        ),
        (
            "post/sdf_refl_composite_1x",
            fullscreen_source(Some(false), false, &comp_body),
        ),
        (
            "post/sdf_refl_composite_msaa",
            fullscreen_source(Some(true), false, &comp_body),
        ),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sdf_reflections_config_builders_and_uniform_alignment() {
        assert_eq!(std::mem::size_of::<SdfReflectionsUniforms>(), 704);
        assert_eq!(std::mem::size_of::<SdfReflectionsUniforms>() % 16, 0);

        let cfg = SdfReflectionsConfig::new()
            .with_intensity(1.3)
            .with_max_distance(40.0)
            .with_max_steps(64)
            .with_roughness_cutoff(0.75)
            .with_sky_fallback(0.8)
            .with_temporal(false)
            .with_gi_intensity(0.5);
        assert!(cfg.active());
        assert!(!cfg.temporal);
        assert_eq!(cfg.max_steps, 64);
        assert!(!SdfReflectionsConfig::disabled().active());
        assert!(!cfg.with_intensity(0.0).active());
        assert!(!cfg.with_roughness_cutoff(0.0).active());
    }
}
