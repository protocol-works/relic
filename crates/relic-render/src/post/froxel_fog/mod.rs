//! Opt-in `160 × 90 × 64` 3D froxel volumetric fog & local-light/volume scattering pass
//! ([`FroxelFogPass`], [`VolumetricFogSources`], `--features volumetric-fog`).
//!
//! Executes three compute passes (`inject` → `temporal` → `integrate`) over dedicated `3D`
//! `Rgba16Float` froxel volumes followed by a single fullscreen render pass (`composite`) using
//! premultiplied-alpha `(src = One, dst = SrcAlpha)` blending directly onto the `1×` HDR scene
//! target — keeping `STORAGE_BINDING` completely off all 2D HDR render targets for full Apple
//! Silicon TBDR framebuffer compression and baseline WebGPU portability (`Features::empty()`,
//! `Limits::downlevel_defaults()`). Falls back cleanly to a single analytical fullscreen
//! height-fog pass on downlevel non-compute devices.

mod pipelines;
mod shaders;
mod shaders_resolve;
mod sources;

#[cfg(test)]
pub(crate) fn cross_backend_wgsl_sources() -> Vec<(&'static str, String)> {
    let common = format!(
        "{}\n{}\n{}",
        shaders::FROXEL_FOG_COMMON_WGSL,
        crate::post::stbn::STBN_WGSL,
        crate::post::cloud_shadow::CLOUD_SHADOW_SAMPLE_WGSL
    );
    let composite_body = format!(
        "{}\n{}",
        shaders::FROXEL_FOG_COMMON_WGSL,
        shaders_resolve::FROXEL_FOG_COMPOSITE_WGSL
    );
    let fallback_body = format!("{common}\n{}", shaders_resolve::FROXEL_FOG_FALLBACK_WGSL);
    vec![
        (
            "froxel/inject",
            format!("{common}\n{}", shaders::FROXEL_FOG_INJECT_WGSL),
        ),
        (
            "froxel/temporal",
            format!("{common}\n{}", shaders_resolve::FROXEL_FOG_TEMPORAL_WGSL),
        ),
        (
            "froxel/integrate",
            format!("{common}\n{}", shaders_resolve::FROXEL_FOG_INTEGRATE_WGSL),
        ),
        (
            "froxel/composite_1x",
            crate::post::stage::fullscreen_source(Some(false), false, &composite_body),
        ),
        (
            "froxel/composite_msaa",
            crate::post::stage::fullscreen_source(Some(true), false, &composite_body),
        ),
        (
            "froxel/fallback_1x",
            crate::post::stage::fullscreen_source(Some(false), false, &fallback_body),
        ),
    ]
}

use glam::Mat4;
use relic_core::{Camera, VolumetricFogConfig};

use self::pipelines::{
    FogPipelines, build_compute_pipelines, build_fallback_pipeline, create_3d_volume,
};
pub use self::sources::VolumetricFogSources;
use self::sources::{FroxelFogUniforms, build_slice_cull_masks};
use super::EffectComposer;
use super::cloud_shadow::{CloudShadowBinding, CloudShadowFallback};
use super::froxel_sources::MAX_FROXEL_LIGHTS;
use super::shafts_config::{VolumetricGoboFallback, pack_volumetric_bounds};
use super::stage::{StageCx, buffer_entry, sampler_bind, uniform_buffer, view_entry};
use super::stbn::StbnLut;
use super::taa::is_camera_cut;
use crate::color_hook::ColorHookBinding;
use crate::context::DEPTH_FORMAT;
use crate::irradiance_volume::SpotGoboBinding;

/// Horizontal resolution of the 3D froxel volumetric fog grid (`200` columns).
pub const VOLUMETRIC_FROXEL_X: u32 = 200;

/// Vertical resolution of the 3D froxel volumetric fog grid (`112` rows).
pub const VOLUMETRIC_FROXEL_Y: u32 = 112;

/// Exponential depth slice count of the 3D froxel volumetric fog grid (`80` slices).
pub const VOLUMETRIC_FROXEL_Z: u32 = 80;

pub(super) const VOLUME_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// Premultiplied-alpha HDR composite blend (`dst.rgb = inscatter + dst.rgb * transmittance`,
/// preserving `dst.a`).
pub(super) const PREMULTIPLIED_FOG_BLEND: wgpu::BlendState = wgpu::BlendState {
    color: wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::One,
        dst_factor: wgpu::BlendFactor::SrcAlpha,
        operation: wgpu::BlendOperation::Add,
    },
    alpha: wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::Zero,
        dst_factor: wgpu::BlendFactor::One,
        operation: wgpu::BlendOperation::Add,
    },
};

/// Returns `true` when `device` supports compute dispatches and `200 × 112 × 80` 3D `Rgba16Float`
/// storage textures for [`FroxelFogPass`].
#[must_use]
pub fn supports_froxel_fog_compute(device: &wgpu::Device) -> bool {
    let limits = device.limits();
    limits.max_storage_textures_per_shader_stage >= 1
        && limits.max_compute_workgroup_size_x >= 8
        && limits.max_compute_workgroup_size_y >= 8
        && limits.max_compute_workgroup_size_z >= 4
        && limits.max_compute_invocations_per_workgroup >= 64
        && limits.max_compute_workgroups_per_dimension >= VOLUMETRIC_FROXEL_X
        && limits.max_texture_dimension_3d >= VOLUMETRIC_FROXEL_X
}

#[derive(Debug)]
struct FroxelVolumes {
    _scratch_tex: wgpu::Texture,
    scratch_view: wgpu::TextureView,
    _history_tex: [wgpu::Texture; 2],
    history_view: [wgpu::TextureView; 2],
}

#[derive(Debug)]
struct ComputeFogBindGroups {
    atlas: Option<wgpu::TextureView>,
    gobo: Option<SpotGoboBinding>,
    cloud_shadow: Option<wgpu::TextureView>,
    inject: wgpu::BindGroup,
    temporal: [wgpu::BindGroup; 2],
    integrate: [wgpu::BindGroup; 2],
    composite: wgpu::BindGroup,
}

#[derive(Debug)]
enum FogBindGroups {
    Compute(Box<ComputeFogBindGroups>),
    Fallback {
        cloud_shadow: Option<wgpu::TextureView>,
        bg: wgpu::BindGroup,
    },
}

/// `160 × 90 × 64` frustum-aligned 3D froxel volumetric fog pass (`inject` → `temporal` →
/// `integrate` → premultiplied-alpha HDR `composite`), with clean analytical fullscreen fallback
/// on non-compute adapters.
#[derive(Debug)]
pub struct FroxelFogPass {
    ubo: wgpu::Buffer,
    _dummy_depth_tex: wgpu::Texture,
    dummy_depth_view: wgpu::TextureView,
    dummy_shadow_sampler: wgpu::Sampler,
    gobo_fallback: VolumetricGoboFallback,
    cloud_fallback: CloudShadowFallback,
    stbn: StbnLut,
    force_fallback: bool,
    pipelines: Option<FogPipelines>,
    volumes: Option<FroxelVolumes>,
    bind_groups: Option<FogBindGroups>,
    target_color: Option<wgpu::TextureView>,
    write_idx: usize,
    frame_index: u32,
    history_valid: bool,
    prev_camera: Option<Camera>,
    prev_config: Option<VolumetricFogConfig>,
    prev_volume_count: usize,
    prev_hook_active: bool,
    prev_hook_fingerprint: u64,
    prev_view_proj: Mat4,
    prev_depth_lin: [f32; 4],
    prev_near: f32,
    prev_far: f32,
    prev_bias: f32,
}

impl FroxelFogPass {
    /// Creates a lazy [`FroxelFogPass`] (3D volumes and pipelines are allocated only once active).
    #[must_use]
    pub fn new(device: &wgpu::Device) -> Self {
        let dummy_depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("relic-froxel-fog-dummy-depth"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let dummy_depth_view = dummy_depth_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let dummy_shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("relic-froxel-fog-dummy-shadow-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            compare: Some(wgpu::CompareFunction::LessEqual),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        Self {
            ubo: uniform_buffer::<FroxelFogUniforms>(device, "relic-froxel-fog-ub"),
            _dummy_depth_tex: dummy_depth_tex,
            dummy_depth_view,
            dummy_shadow_sampler,
            gobo_fallback: VolumetricGoboFallback::new(device, "relic-froxel-fog"),
            cloud_fallback: CloudShadowFallback::new(device, "relic-froxel-fog-cloud-fallback"),
            stbn: StbnLut::new(device, "relic-froxel-fog-stbn"),
            force_fallback: false,
            pipelines: None,
            volumes: None,
            bind_groups: None,
            target_color: None,
            write_idx: 0,
            frame_index: 0,
            history_valid: false,
            prev_camera: None,
            prev_config: None,
            prev_volume_count: 0,
            prev_hook_active: false,
            prev_hook_fingerprint: 0,
            prev_view_proj: Mat4::IDENTITY,
            prev_depth_lin: [0.0; 4],
            prev_near: 0.1,
            prev_far: 80.0,
            prev_bias: 3.6,
        }
    }

    #[inline]
    fn use_compute(&self, device: &wgpu::Device) -> bool {
        !self.force_fallback && supports_froxel_fog_compute(device)
    }

    pub(crate) fn set_force_fallback(&mut self, force: bool) {
        if self.force_fallback != force {
            self.force_fallback = force;
            self.pipelines = None;
            self.volumes = None;
            self.bind_groups = None;
            self.reset_history();
        }
    }

    pub(crate) fn is_warm(
        &self,
        device: &wgpu::Device,
        hdr_format: wgpu::TextureFormat,
        msaa: bool,
    ) -> bool {
        let use_compute = self.use_compute(device);
        self.pipelines
            .as_ref()
            .is_some_and(|p| p.matches(msaa, hdr_format, use_compute))
    }

    pub(crate) fn ensure_pipelines(
        &mut self,
        device: &wgpu::Device,
        hdr_format: wgpu::TextureFormat,
        msaa: bool,
        hook: Option<&ColorHookBinding>,
    ) {
        if !self.is_warm(device, hdr_format, msaa) {
            let use_compute = self.use_compute(device);
            self.pipelines = Some(if use_compute {
                FogPipelines::Compute {
                    msaa,
                    hdr_format,
                    pipes: Box::new(build_compute_pipelines(device, msaa, hdr_format, hook)),
                }
            } else {
                FogPipelines::Fallback {
                    msaa,
                    hdr_format,
                    pipe: build_fallback_pipeline(device, msaa, hdr_format, hook),
                }
            });
            self.bind_groups = None;
        }
    }

    pub(crate) fn prepare(
        &mut self,
        cx: &StageCx<'_>,
        color: &wgpu::TextureView,
        sources: &VolumetricFogSources,
        cloud_shadow: Option<&CloudShadowBinding>,
    ) -> wgpu::TextureView {
        self.ensure_pipelines(cx.device, cx.hdr_format, cx.msaa, cx.hook_binding());
        self.cloud_fallback.ensure_uploaded(cx.queue);
        self.stbn.ensure_uploaded(cx.queue);
        self.target_color = Some(color.clone());
        let src_cloud = cloud_shadow.map(|b| &b.view);

        match &self.pipelines {
            Some(FogPipelines::Compute { pipes, .. }) => {
                let src_atlas = sources.atlas.as_ref();
                let src_gobo = sources.gobo.as_ref();
                let dirty = cx.rebuild
                    || !matches!(
                        &self.bind_groups,
                        Some(FogBindGroups::Compute(bgs))
                            if bgs.atlas.as_ref() == src_atlas
                                && bgs.gobo.as_ref() == src_gobo
                                && bgs.cloud_shadow.as_ref() == src_cloud
                    );
                let volumes = self.volumes.get_or_insert_with(|| {
                    self.history_valid = false;
                    self.write_idx = 0;
                    let (s_tex, s_view) =
                        create_3d_volume(cx.device, "relic-froxel-fog-scratch-int");
                    let (h0_tex, h0_view) =
                        create_3d_volume(cx.device, "relic-froxel-fog-history-0");
                    let (h1_tex, h1_view) =
                        create_3d_volume(cx.device, "relic-froxel-fog-history-1");
                    FroxelVolumes {
                        _scratch_tex: s_tex,
                        scratch_view: s_view,
                        _history_tex: [h0_tex, h1_tex],
                        history_view: [h0_view, h1_view],
                    }
                });
                if dirty || self.bind_groups.is_none() {
                    let atlas_view = src_atlas.unwrap_or(&self.dummy_depth_view);
                    let shadow_sampler = sources
                        .sampler
                        .as_ref()
                        .unwrap_or(&self.dummy_shadow_sampler);
                    let (gobo_view, gobo_sampler) = self.gobo_fallback.resolve(src_gobo);
                    let cloud_view = src_cloud.unwrap_or_else(|| self.cloud_fallback.view());
                    let inject_entries = ColorHookBinding::with_entry(
                        cx.hook_binding(),
                        &[
                            buffer_entry(0, &self.ubo),
                            view_entry(1, atlas_view),
                            sampler_bind(2, shadow_sampler),
                            view_entry(3, gobo_view),
                            sampler_bind(4, gobo_sampler),
                            view_entry(5, &volumes.scratch_view),
                            view_entry(6, cloud_view),
                            sampler_bind(7, cx.sampler),
                            view_entry(8, self.stbn.view()),
                        ],
                    );
                    let inject = cx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("relic-froxel-fog-inject-bg"),
                        layout: &pipes.inject_bgl,
                        entries: &inject_entries,
                    });
                    let temporal = std::array::from_fn(|write_i| {
                        let read_i = 1 - write_i;
                        cx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("relic-froxel-fog-temporal-bg"),
                            layout: &pipes.temporal_bgl,
                            entries: &[
                                buffer_entry(0, &self.ubo),
                                view_entry(1, &volumes.scratch_view),
                                view_entry(2, &volumes.history_view[read_i]),
                                sampler_bind(3, cx.sampler),
                                view_entry(4, &volumes.history_view[write_i]),
                            ],
                        })
                    });
                    let integrate = std::array::from_fn(|write_i| {
                        cx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("relic-froxel-fog-integrate-bg"),
                            layout: &pipes.integrate_bgl,
                            entries: &[
                                buffer_entry(0, &self.ubo),
                                view_entry(1, &volumes.history_view[write_i]),
                                view_entry(2, &volumes.scratch_view),
                            ],
                        })
                    });
                    let composite = cx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("relic-froxel-fog-composite-bg"),
                        layout: &pipes.composite_bgl,
                        entries: &[
                            buffer_entry(0, &self.ubo),
                            view_entry(1, cx.depth),
                            view_entry(2, &volumes.scratch_view),
                            sampler_bind(3, cx.sampler),
                        ],
                    });
                    self.bind_groups =
                        Some(FogBindGroups::Compute(Box::new(ComputeFogBindGroups {
                            atlas: src_atlas.cloned(),
                            gobo: src_gobo.cloned(),
                            cloud_shadow: src_cloud.cloned(),
                            inject,
                            temporal,
                            integrate,
                            composite,
                        })));
                }
            }
            Some(FogPipelines::Fallback { pipe, .. }) => {
                self.volumes = None;
                let dirty = cx.rebuild
                    || !matches!(
                        &self.bind_groups,
                        Some(FogBindGroups::Fallback { cloud_shadow: c, .. })
                            if c.as_ref() == src_cloud
                    );
                if dirty {
                    let cloud_view = src_cloud.unwrap_or_else(|| self.cloud_fallback.view());
                    let entries = ColorHookBinding::with_entry(
                        cx.hook_binding(),
                        &[
                            buffer_entry(0, &self.ubo),
                            view_entry(1, cx.depth),
                            view_entry(2, cloud_view),
                            sampler_bind(3, cx.sampler),
                        ],
                    );
                    let bg = cx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("relic-froxel-fog-fallback-bg"),
                        layout: &pipe.bgl,
                        entries: &entries,
                    });
                    self.bind_groups = Some(FogBindGroups::Fallback {
                        cloud_shadow: src_cloud.cloned(),
                        bg,
                    });
                }
            }
            None => {}
        }
        color.clone()
    }

    pub(crate) fn encode(
        &mut self,
        cx: &StageCx<'_>,
        encoder: &mut wgpu::CommandEncoder,
        belt: Option<&mut crate::upload::StagingBelt>,
        sources: &VolumetricFogSources,
        cloud_shadow: Option<&CloudShadowBinding>,
    ) {
        let Some(target_view) = &self.target_color else {
            return;
        };
        let cfg = sources.config;
        let proj = cx.camera.proj_matrix();
        let view_proj = proj * cx.camera.view_matrix();
        let inv_view_proj = view_proj.inverse();
        let (cam_near, cam_far) = camera_near_far(cx.camera);
        let fog_near = cam_near.max(0.05);
        let fog_far = cfg.max_distance.max(fog_near + 0.5);
        // Shifted-exponential depth bias avoids wasting 39% of Z slices inside 0.1..1.0 m while
        // preserving ~5-6 cm near slices and ~1.7x finer depth slices across 2..35 m.
        let fog_bias = ((fog_far - fog_near) * 0.045).max(0.5);
        let shifted_near = fog_near + fog_bias;
        let shifted_far = fog_far + fog_bias;
        let ratio = (shifted_far / shifted_near).max(1.0001);
        let inv_log_ratio = 1.0 / ratio.ln();
        let inv_z = 1.0 / VOLUMETRIC_FROXEL_Z as f32;
        let slice_step_ratio = ratio.powf(inv_z);
        let sqrt_step = slice_step_ratio.sqrt();
        let slice_thickness_factor = (sqrt_step - 1.0 / sqrt_step).max(1e-6);

        let (slice_active_bits, slice_masks) =
            build_slice_cull_masks(cx.camera, fog_near, fog_far, fog_bias, ratio, &cfg, sources);

        let prev_shifted_near = (self.prev_near + self.prev_bias).max(1e-4);
        let prev_shifted_far = (self.prev_far + self.prev_bias).max(prev_shifted_near * 1.0001);
        let prev_ratio = (prev_shifted_far / prev_shifted_near).max(1.0001);
        let prev_inv_log_ratio = 1.0 / prev_ratio.ln();
        let depth_lin = [proj.z_axis.z, proj.w_axis.z, proj.z_axis.w, proj.w_axis.w];

        let camera_cut = self
            .prev_camera
            .as_ref()
            .is_none_or(|prev| is_camera_cut(prev, cx.camera));
        let hook_active = cx.active_hook_binding().is_some();
        let hook_changed = self.prev_hook_active != hook_active
            || (hook_active && self.prev_hook_fingerprint != sources.hook_fingerprint);
        let cfg_cut = self.prev_config.is_none_or(|prev| {
            (prev.density - cfg.density).abs() > 1e-4
                || !vec3_near(prev.albedo, cfg.albedo, 1e-4)
                || (prev.anisotropy - cfg.anisotropy).abs() > 1e-3
                || (prev.height_falloff - cfg.height_falloff).abs() > 1e-3
                || (prev.base_height - cfg.base_height).abs() > 1e-2
                || (prev.ambient_scatter - cfg.ambient_scatter).abs() > 1e-3
                || (prev.light_scatter - cfg.light_scatter).abs() > 1e-3
                || (prev.sun_scatter - cfg.sun_scatter).abs() > 1e-3
                || (prev.turbulence - cfg.turbulence).abs() > 1e-3
                || !bounds_near(prev.bounds, cfg.bounds)
        }) || self.prev_volume_count != sources.volume_count;

        let temporal_blend = cfg.temporal_blend.clamp(0.0, 0.95);
        let use_history =
            self.history_valid && !camera_cut && !hook_changed && !cfg_cut && temporal_blend > 0.0;
        let camera_stationary = use_history
            && self.prev_view_proj == view_proj
            && (self.prev_near - fog_near).abs() <= 1e-5
            && (self.prev_far - fog_far).abs() <= 1e-5;
        let jitter_scale = if use_history { 1.0 } else { 0.0 };
        let cur_to_prev_clip = if use_history {
            self.prev_view_proj * inv_view_proj
        } else {
            Mat4::IDENTITY
        };

        let lights = &sources.lights;
        let mut light_gobo_slots = [[-1_i32; 4]; MAX_FROXEL_LIGHTS / 4];
        if sources.gobo.is_some() {
            for (idx, &slot) in lights.gobo_slots[..lights.light_count].iter().enumerate() {
                light_gobo_slots[idx / 4][idx % 4] = slot;
            }
        }
        let (bounds_min, mut bounds_max) = pack_volumetric_bounds(cfg.bounds);
        bounds_max[3] = slice_thickness_factor;

        let uniforms = FroxelFogUniforms {
            inv_view_proj: inv_view_proj.to_cols_array_2d(),
            cur_to_prev_clip: cur_to_prev_clip.to_cols_array_2d(),
            camera_pos: [cx.camera.eye.x, cx.camera.eye.y, cx.camera.eye.z, fog_bias],
            grid_dims: [
                VOLUMETRIC_FROXEL_X as f32,
                VOLUMETRIC_FROXEL_Y as f32,
                VOLUMETRIC_FROXEL_Z as f32,
                inv_z,
            ],
            inv_grid_and_texels: [
                1.0 / VOLUMETRIC_FROXEL_X as f32,
                1.0 / VOLUMETRIC_FROXEL_Y as f32,
                1.0 / shifted_near.max(1e-4),
                1.0 / prev_shifted_near.max(1e-4),
            ],
            depth_range: [fog_near, fog_far, cam_near, cam_far],
            depth_ratio: [ratio, inv_log_ratio, prev_shifted_near, prev_inv_log_ratio],
            depth_lin,
            prev_depth_lin: if use_history {
                self.prev_depth_lin
            } else {
                depth_lin
            },
            temporal_params: [
                temporal_blend,
                if use_history { 1.0 } else { 0.0 },
                if camera_stationary { 1.0 } else { 0.0 },
                jitter_scale,
            ],
            global_fog: [
                cfg.density,
                cfg.height_falloff,
                cfg.base_height,
                cfg.anisotropy,
            ],
            global_albedo_amb: [
                cfg.albedo[0],
                cfg.albedo[1],
                cfg.albedo[2],
                cfg.ambient_scatter,
            ],
            scatter_scales: [
                cfg.sun_scatter,
                cfg.light_scatter,
                cx.width.max(1) as f32,
                cx.height.max(1) as f32,
            ],
            ambient_color: [
                lights.ambient_color[0].max(0.0),
                lights.ambient_color[1].max(0.0),
                lights.ambient_color[2].max(0.0),
                self.prev_bias,
            ],
            turbulence_params: [
                cfg.turbulence,
                cfg.turbulence_scale,
                sources.time * cfg.turbulence_speed,
                slice_step_ratio,
            ],
            counts: [
                lights.light_count as u32,
                lights.shadow_count as u32,
                sources.volume_count as u32,
                self.frame_index,
            ],
            bounds_min,
            bounds_max,
            cloud_shadow_matrix: cloud_shadow
                .map_or(Mat4::IDENTITY.to_cols_array_2d(), |b| b.matrix),
            cloud_shadow_params: cloud_shadow.map_or([0.0; 4], |b| b.params),
            slice_active_bits,
            slice_masks,
            light_gobo_slots,
            lights: lights.lights,
            shadows: lights.slots,
            gobos: lights.gobos,
            volumes: sources.volumes,
        };
        crate::upload::write_buffer_maybe_belt(
            cx.queue,
            encoder,
            belt,
            &self.ubo,
            0,
            bytemuck::bytes_of(&uniforms),
        );

        match (&self.pipelines, &self.bind_groups) {
            (Some(FogPipelines::Compute { pipes, .. }), Some(FogBindGroups::Compute(bgs))) => {
                let ComputeFogBindGroups {
                    inject,
                    temporal,
                    integrate,
                    composite,
                    ..
                } = &**bgs;
                let write_i = self.write_idx;
                let wg2_x = VOLUMETRIC_FROXEL_X.div_ceil(8);
                let wg2_y = VOLUMETRIC_FROXEL_Y.div_ceil(8);
                let wg3_x = VOLUMETRIC_FROXEL_X.div_ceil(4);
                let wg3_y = VOLUMETRIC_FROXEL_Y.div_ceil(4);
                let wg3_z = VOLUMETRIC_FROXEL_Z.div_ceil(4);

                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("relic-froxel-fog-inject-pass"),
                        timestamp_writes: cx
                            .sub_compute_timestamps("froxel fog", "froxel fog:inject"),
                    });
                    pass.set_pipeline(&pipes.inject);
                    pass.set_bind_group(0, inject, &[]);
                    pass.dispatch_workgroups(wg2_x, wg2_y, VOLUMETRIC_FROXEL_Z);
                }
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("relic-froxel-fog-temporal-pass"),
                        timestamp_writes: cx
                            .sub_compute_timestamps("froxel fog", "froxel fog:temporal"),
                    });
                    pass.set_pipeline(&pipes.temporal);
                    pass.set_bind_group(0, &temporal[write_i], &[]);
                    pass.dispatch_workgroups(wg3_x, wg3_y, wg3_z);
                }
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("relic-froxel-fog-integrate-pass"),
                        timestamp_writes: cx
                            .sub_compute_timestamps("froxel fog", "froxel fog:integrate"),
                    });
                    pass.set_pipeline(&pipes.integrate);
                    pass.set_bind_group(0, &integrate[write_i], &[]);
                    pass.dispatch_workgroups(wg2_x, wg2_y, 1);
                }
                encode_blend_pass(
                    encoder,
                    "relic-froxel-fog-composite-pass",
                    target_view,
                    &pipes.composite,
                    composite,
                    cx.sub_timestamps("froxel fog", "froxel fog:composite"),
                );

                self.write_idx = 1 - self.write_idx;
                self.frame_index = self.frame_index.wrapping_add(1);
                self.history_valid = true;
                self.prev_camera = Some(*cx.camera);
                self.prev_config = Some(cfg);
                self.prev_volume_count = sources.volume_count;
                self.prev_hook_active = hook_active;
                self.prev_hook_fingerprint = sources.hook_fingerprint;
                self.prev_view_proj = view_proj;
                self.prev_depth_lin = depth_lin;
                self.prev_near = fog_near;
                self.prev_far = fog_far;
                self.prev_bias = fog_bias;
            }
            (
                Some(FogPipelines::Fallback { pipe, .. }),
                Some(FogBindGroups::Fallback { bg, .. }),
            ) => {
                encode_blend_pass(
                    encoder,
                    "relic-froxel-fog-fallback-pass",
                    target_view,
                    &pipe.pipeline,
                    bg,
                    cx.sub_timestamps("froxel fog", "froxel fog:fallback"),
                );
            }
            _ => {}
        }
    }

    pub(crate) fn release(&mut self) {
        self.volumes = None;
        self.bind_groups = None;
        self.target_color = None;
        self.reset_history();
    }

    pub(crate) fn reset_history(&mut self) {
        self.history_valid = false;
        self.prev_camera = None;
        self.prev_config = None;
        self.prev_volume_count = 0;
        self.frame_index = 0;
        self.write_idx = 0;
    }

    /// Whether the 3D froxel volumes (or active fallback bindings) are currently allocated.
    #[inline]
    #[must_use]
    pub fn has_attachments(&self) -> bool {
        self.volumes.is_some() || self.target_color.is_some()
    }

    /// Estimated GPU memory footprint of the allocated 3D froxel volumes in bytes.
    #[inline]
    #[must_use]
    pub fn bytes(&self) -> u64 {
        if self.volumes.is_some() {
            let vol_bytes = u64::from(VOLUMETRIC_FROXEL_X)
                * u64::from(VOLUMETRIC_FROXEL_Y)
                * u64::from(VOLUMETRIC_FROXEL_Z)
                * 8;
            vol_bytes * 3
        } else {
            0
        }
    }
}

fn encode_blend_pass(
    encoder: &mut wgpu::CommandEncoder,
    label: &str,
    view: &wgpu::TextureView,
    pipeline: &wgpu::RenderPipeline,
    bind_group: &wgpu::BindGroup,
    timestamps: Option<wgpu::RenderPassTimestampWrites<'_>>,
) {
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Load,
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: timestamps,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, bind_group, &[]);
    pass.draw(0..3, 0..1);
}

fn camera_near_far(camera: &Camera) -> (f32, f32) {
    let near = camera.projection.near();
    let far = camera.projection.far();
    let n = near.max(1e-4);
    let f = far.max(n + 0.5);
    (n, f)
}

#[inline]
fn vec3_near(a: [f32; 3], b: [f32; 3], eps: f32) -> bool {
    (a[0] - b[0]).abs() <= eps && (a[1] - b[1]).abs() <= eps && (a[2] - b[2]).abs() <= eps
}

#[inline]
fn bounds_near(a: Option<([f32; 3], [f32; 3])>, b: Option<([f32; 3], [f32; 3])>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some((amin, amax)), Some((bmin, bmax))) => {
            vec3_near(amin, bmin, 1e-3) && vec3_near(amax, bmax, 1e-3)
        }
        _ => false,
    }
}

impl EffectComposer {
    /// Marks whether the upcoming scene pass requires scene depth to be retained for
    /// [`VolumetricFogSources`] (`--features volumetric-fog`).
    pub(crate) fn note_scene_volumetric_fog(&mut self, active: bool) {
        self.lazy.volumetric_fog_wanted = active;
    }

    /// Sets the scene's 3D froxel volumetric fog configuration, local [`relic_core::FogVolume`]s,
    /// lights, and shadow/gobo atlases for this frame (`--features volumetric-fog`), or `None` to
    /// disable it.
    ///
    /// [`crate::Renderer`] populates this automatically from [`relic_core::Scene::volumetric_fog`]
    /// and [`relic_core::Scene::fog_volumes`]. Standalone callers should set it each frame before
    /// [`Self::encode_post`].
    pub fn set_volumetric_fog(&mut self, sources: Option<VolumetricFogSources>) {
        self.lazy.volumetric_fog_sources = sources.filter(VolumetricFogSources::active);
        self.lazy.volumetric_fog_wanted = self.lazy.volumetric_fog_sources.is_some();
    }

    /// Returns `true` if the `160 × 90 × 64` 3D froxel volumetric fog volumes are allocated
    /// (`--features volumetric-fog`).
    #[must_use]
    pub fn has_volumetric_fog_attachments(&self) -> bool {
        self.lazy
            .froxel_fog
            .as_ref()
            .is_some_and(|s| s.has_attachments())
    }

    /// Forces or clears the non-compute analytical height-fog fallback on [`FroxelFogPass`] (used
    /// by integration tests to verify `!supports_compute` behavior on compute-capable GPUs).
    pub fn set_volumetric_fog_force_fallback(&mut self, force: bool) {
        let device = self.device.clone();
        self.lazy
            .froxel_fog
            .get_or_insert_with(|| Box::new(FroxelFogPass::new(&device)))
            .set_force_fallback(force);
    }
}
