//! Real-time spectral dispersion caustics pass ([`SpectralCausticsPass`], `--features water`).
//!
//! Emits a dense grid of light-space photons (`256 × 256` = `65,536` photons by default) through
//! animated Gerstner water surfaces ([`relic_core::Water`]) and refractive glass spheres,
//! biconvex lenses, and 5-plane triangular prisms ([`relic_core::CausticEmitter`]), refracting
//! three Cauchy spectral bands (`R = 650 nm`, `G = 532 nm`, `B = 460 nm`,
//! `IOR(λ) = A + B / λ²`):
//!
//! - Under `--features compute` on compute-capable adapters (`supports_spectral_caustics_compute`),
//!   `cs_trace_caustic_photons` traces photons on an `18 × 18` shared-memory tile (`9,072` bytes),
//!   evaluates exact 2D Jacobian area compression `I = clamp(Area_in / Area_out, 0, max_gain)`,
//!   and writes `GpuCausticPhoton` records into a `STORAGE | VERTEX` buffer drawn in a single
//!   hardware-instanced additive Gaussian splat pass into ping-pong `Rgba16Float` light-space
//!   spectral caustic maps (`512 × 512` or `1024 × 1024`) with fused TBDR temporal EMA
//!   stabilization (`0.45` new + `0.55` reprojected history) — zero floating-point atomics, zero
//!   storage textures, and zero `STORAGE_BINDING` on HDR targets.
//! - On downlevel non-compute adapters (`!supports_compute` or builds without `--features compute`),
//!   [`SpectralCausticsPass`] falls back automatically to an analytical 3-band Cauchy chromatic
//!   caustic projection shader (`fs_caustics_fallback`).

mod composite_wgsl;
mod compute_wgsl;
mod extract;
mod pipelines;

use bytemuck::Zeroable;
use glam::Vec3;
use relic_core::{Camera, CausticConfig, Scene};
use wgpu::util::DeviceExt;

use crate::color_hook::ColorHookBinding;
use crate::context::TargetFormats;
use crate::depth_copy::SceneDepthCopy;
use crate::mesh::SceneLighting;
use crate::shadow::{GpuShadowSlot, ShadowAtlas};
use crate::target::OffscreenTarget;
use crate::timing::PassTimer;
#[cfg(feature = "compute")]
use crate::timing::{sub_compute_pass_writes, sub_pass_writes};

pub use extract::{
    CausticUniforms, GpuCausticEmitter, GpuCausticPhoton, GpuCausticReceiver, MAX_CAUSTIC_RECEIVERS,
};
#[cfg(feature = "compute")]
use pipelines::{CausticComputeResources, build_compute_resources, build_temporal_bind_groups};
use pipelines::{
    CausticMapTarget, create_render_bgl, create_render_bind_group, create_render_pipelines,
};

/// Color format of the offscreen light-space spectral caustic map (`Rgba16Float`, filterable +
/// additive blendable across WebGPU downlevel and native backends).
pub const CAUSTIC_MAP_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// Returns `true` when `device` supports the storage buffer and workgroup shared memory required
/// by [`SpectralCausticsPass`]'s GPU photon-differential compute + instanced splat pipeline.
#[cfg(feature = "compute")]
#[inline]
#[must_use]
pub fn supports_spectral_caustics_compute(device: &wgpu::Device) -> bool {
    let limits = device.limits();
    crate::supports_compute(device)
        && limits.max_compute_workgroup_storage_size >= 12_288
        && limits.max_storage_buffers_per_shader_stage >= 2
}

/// Per-frame diagnostic telemetry reported by [`SpectralCausticsPass::stats`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SpectralCausticsStats {
    /// Active refractive glass & water emitters evaluated this frame (`0..=16`).
    pub emitter_count: u32,
    /// Active opaque receiver AABBs packed for 3D photon landing (`0..=24`).
    pub receiver_count: u32,
    /// Total light-space photons traced (`photon_grid²`, e.g. `65,536` at `256 × 256`).
    pub photon_count: u32,
    /// Square texel resolution of the `Rgba16Float` light-space spectral caustic map.
    pub map_resolution: u32,
    /// Whether the GPU photon-differential compute + additive Gaussian splat pipeline ran
    /// (`false` when using the non-compute analytical Cauchy fallback).
    pub used_gpu_compute: bool,
}

#[derive(Clone, Copy, Debug, Default)]
struct CausticHistoryState {
    valid: bool,
    parity: usize,
    map_res: u32,
    photon_grid: u32,
    emitter_count: u32,
    extent: f32,
    dispersion: f32,
    intensity: f32,
    focus: Vec3,
    sun_dir: Vec3,
    scene_time: f32,
}

/// Real-time spectral dispersion caustics pass projecting Cauchy-refracted (`650 / 532 / 460 nm`)
/// Jacobian photon-differential caustic webs onto receivers below water and glass lenses.
#[derive(Debug)]
pub struct SpectralCausticsPass {
    hook: Option<ColorHookBinding>,
    formats: TargetFormats,
    render_bgl: wgpu::BindGroupLayout,
    composite_pipeline: wgpu::RenderPipeline,
    fallback_pipeline: wgpu::RenderPipeline,
    uniform_buf: wgpu::Buffer,
    linear_sampler: wgpu::Sampler,
    dummy_caustic_map: CausticMapTarget,
    caustic_maps: Option<[CausticMapTarget; 2]>,
    depth_copy: SceneDepthCopy,
    color_copy: Option<(
        (u32, u32),
        wgpu::TextureFormat,
        wgpu::Texture,
        wgpu::TextureView,
    )>,
    render_bgs: [Option<wgpu::BindGroup>; 2],
    bound_shadow_ptr: usize,
    bound_use_compute: bool,
    #[cfg(feature = "compute")]
    compute: Option<CausticComputeResources>,
    force_fallback: bool,
    history: CausticHistoryState,
    active_map_idx: usize,
    pending_temporal_blend: bool,
    pending_uniforms: CausticUniforms,
    pending_grid: u32,
    active_frame: bool,
    active_compute: bool,
    stats: SpectralCausticsStats,
}

impl SpectralCausticsPass {
    /// Creates a new [`SpectralCausticsPass`] targeting `formats`.
    #[must_use]
    pub fn new(device: &wgpu::Device, formats: TargetFormats) -> Self {
        Self::with_hook(device, formats, None)
    }

    pub(crate) fn with_hook(
        device: &wgpu::Device,
        formats: TargetFormats,
        hook: Option<&ColorHookBinding>,
    ) -> Self {
        let render_bgl = create_render_bgl(device, hook);
        let (composite_pipeline, fallback_pipeline) =
            create_render_pipelines(device, &render_bgl, formats, hook);
        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-spectral-caustics-uniforms"),
            contents: bytemuck::bytes_of(&CausticUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("relic-spectral-caustics-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let dummy_caustic_map = CausticMapTarget::new(device, 1);
        let depth_copy = SceneDepthCopy::new(device, formats.samples);
        #[cfg(feature = "compute")]
        let compute = build_compute_resources(device);

        Self {
            hook: hook.cloned(),
            formats,
            render_bgl,
            composite_pipeline,
            fallback_pipeline,
            uniform_buf,
            linear_sampler,
            dummy_caustic_map,
            caustic_maps: None,
            depth_copy,
            color_copy: None,
            render_bgs: [None, None],
            bound_shadow_ptr: 0,
            bound_use_compute: false,
            #[cfg(feature = "compute")]
            compute,
            force_fallback: false,
            history: CausticHistoryState::default(),
            active_map_idx: 0,
            pending_temporal_blend: false,
            pending_uniforms: CausticUniforms::zeroed(),
            pending_grid: 0,
            active_frame: false,
            active_compute: false,
            stats: SpectralCausticsStats::default(),
        }
    }

    /// Rebuilds receiver composite pipelines when `formats` changes.
    pub fn ensure_formats(&mut self, device: &wgpu::Device, formats: TargetFormats) {
        if self.formats != formats {
            self.formats = formats;
            let (comp, fb) =
                create_render_pipelines(device, &self.render_bgl, formats, self.hook.as_ref());
            self.composite_pipeline = comp;
            self.fallback_pipeline = fb;
            if !self.depth_copy.reads(formats.samples) {
                self.depth_copy = SceneDepthCopy::new(device, formats.samples);
            }
            self.color_copy = None;
            self.render_bgs = [None, None];
        }
    }

    /// Forces the non-compute analytical 3-band Cauchy fallback path (for testing and comparison
    /// on compute-capable GPUs).
    pub fn set_force_fallback(&mut self, force_fallback: bool) {
        if self.force_fallback != force_fallback {
            self.force_fallback = force_fallback;
            self.render_bgs = [None, None];
            self.history.valid = false;
        }
    }

    /// Whether the analytical non-compute fallback path is currently forced.
    #[inline]
    #[must_use]
    pub const fn force_fallback(&self) -> bool {
        self.force_fallback
    }

    /// Telemetry from the most recently prepared frame.
    #[inline]
    #[must_use]
    pub const fn stats(&self) -> SpectralCausticsStats {
        self.stats
    }

    /// View of the most recently rendered `Rgba16Float` light-space spectral caustic map, if
    /// allocated.
    #[inline]
    #[must_use]
    pub fn caustic_map_view(&self) -> Option<&wgpu::TextureView> {
        self.caustic_maps
            .as_ref()
            .map(|maps| &maps[self.active_map_idx & 1].view)
    }

    pub(crate) fn compiled_pipeline_count(&self) -> usize {
        #[cfg(feature = "compute")]
        let comp_pipes = if self.compute.is_some() { 3 } else { 0 };
        #[cfg(not(feature = "compute"))]
        let comp_pipes = 0;
        2 + comp_pipes
    }

    pub(crate) fn release_transient_targets(&mut self) {
        self.caustic_maps = None;
        self.depth_copy.release_texture();
        self.color_copy = None;
        self.render_bgs = [None, None];
        #[cfg(feature = "compute")]
        if let Some(comp) = &mut self.compute {
            comp.temporal_bgs = [None, None];
        }
        self.bound_shadow_ptr = 0;
        self.history.valid = false;
    }

    pub(crate) fn clear_frame(&mut self) {
        self.active_frame = false;
        self.active_compute = false;
        self.pending_temporal_blend = false;
        self.pending_grid = 0;
        self.history.valid = false;
        self.stats = SpectralCausticsStats::default();
    }

    #[inline]
    pub(crate) const fn has_draws(&self) -> bool {
        self.active_frame
    }

    #[inline]
    pub(crate) const fn draw_count(&self) -> u32 {
        if !self.active_frame {
            0
        } else if self.active_compute {
            2 + if self.pending_temporal_blend { 1 } else { 0 }
        } else {
            1
        }
    }

    #[inline]
    pub(crate) const fn triangle_count(&self) -> u64 {
        if !self.active_frame {
            0
        } else if self.active_compute {
            1 + (if self.pending_temporal_blend { 1 } else { 0 }) + (self.stats.photon_count as u64)
        } else {
            1
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "prepares light-space caustic map, photon buffer, CSM shadow bindings, and uniforms for the current view"
    )]
    pub(crate) fn prepare(
        &mut self,
        device: &wgpu::Device,
        (scene, worlds): (&Scene, &[glam::Mat4]),
        config: &CausticConfig,
        camera: &Camera,
        lighting: &SceneLighting,
        shadow_atlas: &ShadowAtlas,
        formats: TargetFormats,
        target_size: [u32; 2],
        hdr_output: bool,
        direct_exposure: f32,
    ) {
        self.ensure_formats(device, formats);
        let cfg = config.sanitized();
        let has_water = cfg.include_scene_water && !scene.waters().is_empty();
        let has_emitters = scene.caustic_emitters().iter().any(|e| e.active());
        if !cfg.active_with_sources(has_water || has_emitters)
            || scene.directional_light.intensity <= 1e-4
        {
            self.clear_frame();
            return;
        }

        let extracted = extract::extract_scene_caustics(scene, worlds, &cfg);
        if extracted.emitter_count == 0 {
            self.clear_frame();
            return;
        }

        let max_tex = device.limits().max_texture_dimension_2d.max(256);
        let map_res = cfg.map_resolution.min(max_tex);
        let grid_n = cfg.photon_grid;
        let photon_count = grid_n * grid_n;

        #[cfg(feature = "compute")]
        let use_compute = !self.force_fallback && self.prepare_compute(device, photon_count);
        #[cfg(not(feature = "compute"))]
        let use_compute = false;

        if use_compute != self.bound_use_compute {
            self.bound_use_compute = use_compute;
            self.render_bgs = [None, None];
            self.history.valid = false;
        }

        if use_compute
            && self
                .caustic_maps
                .as_ref()
                .is_none_or(|m| m[0].resolution != map_res)
        {
            self.caustic_maps = Some([
                CausticMapTarget::new(device, map_res),
                CausticMapTarget::new(device, map_res),
            ]);
            self.render_bgs = [None, None];
            #[cfg(feature = "compute")]
            if let Some(comp) = &mut self.compute {
                comp.temporal_bgs = [None, None];
            }
            self.history.valid = false;
        }

        #[cfg(feature = "compute")]
        if use_compute
            && let (Some(comp), Some(maps)) = (&mut self.compute, &self.caustic_maps)
            && comp.temporal_bgs[0].is_none()
        {
            comp.temporal_bgs = build_temporal_bind_groups(
                device,
                &comp.temporal_bgl,
                &self.uniform_buf,
                maps,
                &self.linear_sampler,
            );
        }

        let size = (target_size[0].max(1), target_size[1].max(1));
        self.depth_copy.ensure_size(device, size.0, size.1);
        let need_color = self
            .color_copy
            .as_ref()
            .is_none_or(|(s, fmt, _, _)| *s != size || *fmt != formats.color);
        if need_color {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("relic-caustics-opaque-color-copy"),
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
            self.render_bgs = [None, None];
        }

        let (shadow_slots, shadow_cascade_count) = extract_csm_slots(lighting);
        let shadow_view = shadow_atlas.view_for_count(shadow_cascade_count as usize);
        let shadow_ptr = std::ptr::from_ref(shadow_view) as usize;
        if shadow_ptr != self.bound_shadow_ptr {
            self.render_bgs = [None, None];
            self.bound_shadow_ptr = shadow_ptr;
        }

        let slots_needed = if use_compute { 2 } else { 1 };
        if self.render_bgs[0].is_none()
            && let (Some(depth_view), Some((_, _, _, color_view))) =
                (self.depth_copy.view(), &self.color_copy)
        {
            for slot in 0..slots_needed {
                let map_view = if use_compute {
                    self.caustic_maps
                        .as_ref()
                        .map_or(&self.dummy_caustic_map.view, |m| &m[slot].view)
                } else {
                    &self.dummy_caustic_map.view
                };
                self.render_bgs[slot] = Some(create_render_bind_group(
                    device,
                    &self.render_bgl,
                    self.hook.as_ref(),
                    &self.uniform_buf,
                    depth_view,
                    color_view,
                    map_view,
                    &self.linear_sampler,
                    shadow_view,
                    shadow_atlas.sampler(),
                ));
            }
        }

        let sun_dir = scene.directional_light.direction.normalize_or(Vec3::Y);
        let sun_rad =
            Vec3::from(scene.directional_light.color) * scene.directional_light.intensity.max(0.0);
        let (light_origin, light_right, light_up, light_vp) =
            extract::build_light_space(cfg.focus, sun_dir, cfg.extent);

        let vp = camera.view_proj();
        let inv_vp = vp.inverse();
        let (w_f, h_f) = (size.0 as f32, size.1 as f32);
        let grid_f = grid_n as f32;
        let map_f = map_res as f32;
        let base_rad_uv = ((cfg.splat_radius * 0.54) / grid_f).max(1.25 / map_f);
        let hdr_or_neg_exp = if hdr_output {
            1.0
        } else {
            -direct_exposure.max(0.01)
        };
        let scene_time = if scene.time.is_finite() {
            scene.time
        } else {
            0.0
        };

        let (dst_map_idx, temporal_params, use_temporal_blend) = if use_compute {
            let delta_focus = cfg.focus - self.history.focus;
            let reproj_du = delta_focus.dot(light_right) / cfg.extent;
            let reproj_dv = -delta_focus.dot(light_up) / cfg.extent;
            let dt_abs = (scene_time - self.history.scene_time).abs();
            let continuous = self.history.valid
                && self.history.map_res == map_res
                && self.history.photon_grid == grid_n
                && self.history.emitter_count == extracted.emitter_count
                && (self.history.extent - cfg.extent).abs() <= 1e-3 * cfg.extent.max(1.0)
                && (self.history.dispersion - cfg.dispersion).abs() <= 0.05
                && (self.history.intensity - cfg.intensity).abs() <= 0.15
                && self.history.sun_dir.dot(sun_dir) >= 0.9992
                && reproj_du.abs() <= 0.35
                && reproj_dv.abs() <= 0.35
                && dt_abs <= 0.25;
            let next_idx = if continuous {
                1 - (self.history.parity & 1)
            } else {
                0
            };
            self.history = CausticHistoryState {
                valid: true,
                parity: next_idx,
                map_res,
                photon_grid: grid_n,
                emitter_count: extracted.emitter_count,
                extent: cfg.extent,
                dispersion: cfg.dispersion,
                intensity: cfg.intensity,
                focus: cfg.focus,
                sun_dir,
                scene_time,
            };
            if continuous {
                (next_idx, [reproj_du, reproj_dv, 0.55, 0.45], true)
            } else {
                (next_idx, [0.0, 0.0, 0.0, 1.0], false)
            }
        } else {
            self.history.valid = false;
            (0, [0.0, 0.0, 0.0, 1.0], false)
        };
        self.active_map_idx = dst_map_idx;
        self.pending_temporal_blend = use_temporal_blend;

        self.pending_uniforms = CausticUniforms {
            view_proj: vp.to_cols_array_2d(),
            inv_view_proj: inv_vp.to_cols_array_2d(),
            light_view_proj: light_vp.to_cols_array_2d(),
            light_origin: [light_origin.x, light_origin.y, light_origin.z, cfg.extent],
            light_right: [
                light_right.x,
                light_right.y,
                light_right.z,
                1.0 / cfg.extent,
            ],
            light_up: [light_up.x, light_up.y, light_up.z, 96.0],
            sun_dir_intensity: [sun_dir.x, sun_dir.y, sun_dir.z, cfg.intensity],
            sun_radiance_disp: [sun_rad.x, sun_rad.y, sun_rad.z, cfg.dispersion],
            sky_up_shadow: [
                extracted.sky_up[0],
                extracted.sky_up[1],
                extracted.sky_up[2],
                cfg.refractive_shadow,
            ],
            sky_ground_exp: [
                extracted.sky_ground[0],
                extracted.sky_ground[1],
                extracted.sky_ground[2],
                hdr_or_neg_exp,
            ],
            camera_pos_time: [camera.eye.x, camera.eye.y, camera.eye.z, scene_time],
            viewport: [w_f, h_f, 1.0 / w_f, 1.0 / h_f],
            solver_params: [
                cfg.max_gain,
                base_rad_uv,
                cfg.absorption_depth_scale,
                extracted.lowest_floor_y,
            ],
            grid_params: [grid_f, 1.0 / grid_f, map_f, 1.0 / map_f],
            temporal_params,
            counts: [
                extracted.emitter_count,
                extracted.receiver_count,
                shadow_cascade_count,
                grid_n,
            ],
            shadows: shadow_slots,
            emitters: extracted.emitters,
            receivers: extracted.receivers,
        };
        self.pending_grid = grid_n;
        self.active_frame = true;
        self.active_compute = use_compute;
        self.stats = SpectralCausticsStats {
            emitter_count: extracted.emitter_count,
            receiver_count: extracted.receiver_count,
            photon_count: if use_compute { photon_count } else { 0 },
            map_resolution: if use_compute { map_res } else { 0 },
            used_gpu_compute: use_compute,
        };
    }

    #[cfg(feature = "compute")]
    fn prepare_compute(&mut self, device: &wgpu::Device, photon_count: u32) -> bool {
        let Some(comp) = &mut self.compute else {
            return false;
        };
        let need_buf = comp
            .photon_buf
            .as_ref()
            .is_none_or(|(cap, _)| *cap < photon_count);
        if need_buf {
            let cap = photon_count.max(4096);
            let buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("relic-spectral-caustic-photons"),
                size: u64::from(cap) * (std::mem::size_of::<GpuCausticPhoton>() as u64),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::VERTEX,
                mapped_at_creation: false,
            });
            comp.photon_buf = Some((cap, buf));
            comp.trace_bg = None;
        }
        if comp.trace_bg.is_none()
            && let Some((_, photon_buf)) = &comp.photon_buf
        {
            comp.trace_bg = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("relic-spectral-caustics-trace-bg"),
                layout: &comp.trace_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: photon_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: comp.indirect_buf.as_entire_binding(),
                    },
                ],
            }));
        }
        comp.trace_bg.is_some()
    }

    /// Uploads `CausticUniforms` and, when compute photon splatting is active, dispatches
    /// `cs_trace_caustic_photons` followed by the additive Gaussian splat render pass into the
    /// `Rgba16Float` light-space spectral caustic map.
    pub(crate) fn encode_caustic_map(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        belt: &mut crate::upload::StagingBelt,
        timer: Option<&PassTimer>,
    ) {
        if !self.active_frame {
            return;
        }
        crate::upload::write_buffer_maybe_belt(
            queue,
            encoder,
            Some(belt),
            &self.uniform_buf,
            0,
            bytemuck::bytes_of(&self.pending_uniforms),
        );

        #[cfg(not(feature = "compute"))]
        let _ = timer;

        #[cfg(feature = "compute")]
        if self.active_compute
            && let (Some(comp), Some(maps)) = (&self.compute, &self.caustic_maps)
            && let (Some(trace_bg), Some((_, photon_buf))) = (&comp.trace_bg, &comp.photon_buf)
        {
            let dst_idx = self.active_map_idx & 1;
            let dst_map = &maps[dst_idx];
            crate::upload::write_buffer_maybe_belt(
                queue,
                encoder,
                Some(belt),
                &comp.indirect_buf,
                0,
                bytemuck::bytes_of(&[3_u32, 0, 0, 0]),
            );
            let groups = self.pending_grid.div_ceil(16);
            {
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("relic-caustics-trace-pass"),
                    timestamp_writes: sub_compute_pass_writes(
                        timer,
                        "spectral caustics",
                        "caustics:trace",
                    ),
                });
                cpass.set_pipeline(&comp.trace_pipeline);
                cpass.set_bind_group(0, trace_bg, &[]);
                cpass.dispatch_workgroups(groups, groups, 1);
            }
            {
                let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("relic-caustics-splat-pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &dst_map.view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: sub_pass_writes(timer, "spectral caustics", "caustics:splat"),
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                if self.pending_temporal_blend
                    && let Some(temporal_bg) = &comp.temporal_bgs[dst_idx]
                {
                    rpass.set_pipeline(&comp.temporal_seed_pipeline);
                    rpass.set_bind_group(0, temporal_bg, &[]);
                    rpass.draw(0..3, 0..1);
                }
                rpass.set_pipeline(&comp.splat_pipeline);
                rpass.set_vertex_buffer(0, photon_buf.slice(..));
                rpass.draw_indirect(&comp.indirect_buf, 0);
            }
        }
    }

    /// Copies single-sample depth and resolved opaque color from `target` right after the opaque
    /// scene pass (before `TransmissionGrabChain` captures the scene for water & glass refraction).
    pub(crate) fn capture_scene(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        target: &OffscreenTarget,
    ) {
        if !self.active_frame {
            return;
        }
        self.depth_copy.capture(device, encoder, target);
        if let Some((size, fmt, dst_tex, _)) = &self.color_copy
            && (target.width(), target.height()) == *size
            && target.formats().color == *fmt
        {
            encoder.copy_texture_to_texture(
                target.resolve_texture().as_image_copy(),
                dst_tex.as_image_copy(),
                wgpu::Extent3d {
                    width: size.0,
                    height: size.1,
                    depth_or_array_layers: 1,
                },
            );
        }
    }

    /// Projects the spectral caustic map (or analytical Cauchy fallback) onto scene receivers.
    pub(crate) fn draw_composite(&self, pass: &mut wgpu::RenderPass<'_>) {
        if !self.active_frame {
            return;
        }
        let slot = if self.active_compute {
            self.active_map_idx & 1
        } else {
            0
        };
        let Some(bg) = &self.render_bgs[slot] else {
            return;
        };
        if self.active_compute {
            pass.set_pipeline(&self.composite_pipeline);
        } else {
            pass.set_pipeline(&self.fallback_pipeline);
        }
        pass.set_bind_group(0, bg, &[]);
        pass.draw(0..3, 0..1);
    }
}

fn extract_csm_slots(lighting: &SceneLighting) -> ([GpuShadowSlot; 4], u32) {
    let mut slots = [GpuShadowSlot::default(); 4];
    if lighting.shadow_count == 0 {
        return (slots, 0);
    }
    for light in &lighting.lights {
        if light.pos_kind[3].abs() < 0.5 && light.spot_shadow[2] >= 0.0 {
            let first = light.spot_shadow[2].round() as usize;
            let count = (light.spot_shadow[0].round() as usize).clamp(1, 4);
            let avail = (lighting.shadow_count as usize).saturating_sub(first);
            let n = count.min(avail).min(4);
            slots[..n].copy_from_slice(&lighting.shadows[first..first + n]);
            return (slots, n as u32);
        }
    }
    (slots, 0)
}

#[cfg(test)]
pub(crate) fn cross_backend_wgsl_sources() -> Vec<(&'static str, String)> {
    #[cfg_attr(
        not(feature = "compute"),
        expect(unused_mut, reason = "compute appends 3 sources")
    )]
    let mut out = vec![
        ("caustics/composite", composite_wgsl::build_composite_wgsl()),
        ("caustics/fallback", composite_wgsl::build_fallback_wgsl()),
    ];
    #[cfg(feature = "compute")]
    {
        out.push((
            "caustics/trace_compute",
            format!(
                "{}\n{}",
                compute_wgsl::CAUSTICS_HEADER_WGSL,
                compute_wgsl::CAUSTICS_TRACE_COMPUTE_WGSL
            ),
        ));
        out.push((
            "caustics/temporal_seed",
            format!(
                "{}\n{}",
                compute_wgsl::CAUSTICS_HEADER_WGSL,
                pipelines::CAUSTICS_TEMPORAL_SEED_WGSL
            ),
        ));
        out.push(("caustics/splat", pipelines::CAUSTICS_SPLAT_WGSL.to_owned()));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn validate_wgsl_portable(label: &str, src: &str) {
        let stripped = crate::shader_module::weave(src, false);
        rune_wgsl::parse_and_validate_with_caps(&stripped, rune_wgsl::WgslCapabilities::empty())
            .unwrap_or_else(|e| panic!("{label} WGSL validation failed: {e}"));
        #[cfg(target_os = "macos")]
        rune_wgsl::compile_to_msl(&stripped, &rune_wgsl::MslOptions::default())
            .unwrap_or_else(|e| panic!("{label} MSL compilation failed: {e}"));
    }

    #[test]
    fn spectral_caustics_wgsl_validates_with_empty_caps_and_compiles_to_msl() {
        for (label, src) in cross_backend_wgsl_sources() {
            validate_wgsl_portable(label, &src);
        }
    }
}
