//! Opt-in temporally filtered froxel volumetric fog (`FroxelFogConfig`): a frustum-aligned 3D
//! froxel grid (`96 × 54 × 48` `Rgba16Float`) evaluated by compute shaders under `--features
//! compute` with graceful no-op fallback on non-compute devices or default builds.

use bytemuck::Zeroable;

use crate::mesh::{GpuLight, SceneLighting};
use crate::shadow::{GpuShadowSlot, MAX_SHADOW_MAPS};

/// Horizontal froxel grid resolution (`96` columns across the view frustum).
pub const FROXEL_GRID_X: u32 = 96;

/// Vertical froxel grid resolution (`54` rows across the view frustum).
pub const FROXEL_GRID_Y: u32 = 54;

/// Exponential depth slice count of the froxel grid (`48` slices from near to `max_distance`).
pub const FROXEL_GRID_Z: u32 = 48;

/// Maximum number of lights (directional, point, and spot) evaluated per froxel.
pub const MAX_FROXEL_LIGHTS: usize = 32;

/// Scene lights, shadow-atlas slots, and ambient irradiance consumed by froxel volumetric fog
/// for one frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FroxelFogLights {
    lights: [GpuLight; MAX_FROXEL_LIGHTS],
    light_count: usize,
    slots: [GpuShadowSlot; MAX_SHADOW_MAPS],
    shadow_count: usize,
    ambient_color: [f32; 3],
}

impl Default for FroxelFogLights {
    fn default() -> Self {
        Self {
            lights: [GpuLight::zeroed(); MAX_FROXEL_LIGHTS],
            light_count: 0,
            slots: [GpuShadowSlot::zeroed(); MAX_SHADOW_MAPS],
            shadow_count: 0,
            ambient_color: [1.0, 1.0, 1.0],
        }
    }
}

impl FroxelFogLights {
    /// Extracts up to [`MAX_FROXEL_LIGHTS`] active directional, point, and spot lights (both
    /// shadowed and unshadowed), all shadow-atlas slots, and combined ambient/hemisphere
    /// irradiance from `lighting`.
    pub fn from_lighting(lighting: &SceneLighting) -> Self {
        let mut ambient = [
            lighting.ambient_color[0] * lighting.ambient_intensity.max(0.0),
            lighting.ambient_color[1] * lighting.ambient_intensity.max(0.0),
            lighting.ambient_color[2] * lighting.ambient_intensity.max(0.0),
        ];
        let mut out = Self {
            lights: [GpuLight::zeroed(); MAX_FROXEL_LIGHTS],
            light_count: 0,
            slots: lighting.shadows,
            shadow_count: (lighting.shadow_count as usize).min(MAX_SHADOW_MAPS),
            ambient_color: ambient,
        };
        for light in &lighting.lights {
            let kind = light.pos_kind[3];
            let intensity = light.color_intensity[3];
            if intensity <= 0.0 {
                continue;
            }
            if (kind - 3.0).abs() < 0.25 {
                // Fold hemisphere sky/ground average into volumetric ambient irradiance.
                for (dst, (&sky, &ground)) in ambient
                    .iter_mut()
                    .zip(light.color_intensity.iter().zip(light.spot_shadow.iter()))
                {
                    *dst += 0.5 * (sky + ground) * intensity;
                }
                continue;
            }
            if kind < 2.5 && out.light_count < MAX_FROXEL_LIGHTS {
                out.lights[out.light_count] = *light;
                out.light_count += 1;
            }
        }
        out.ambient_color = ambient;
        out
    }

    /// Number of directional, point, and spot lights packed into this frame's froxel light table.
    #[inline]
    #[must_use]
    pub const fn light_count(&self) -> usize {
        self.light_count
    }

    /// Number of active shadow-atlas slots referenced by this frame's lights.
    #[inline]
    #[must_use]
    pub const fn shadow_count(&self) -> usize {
        self.shadow_count
    }
}

/// Shadow atlas, comparison sampler, and scene lights fed into [`super::EffectComposer`] for one
/// frame of froxel volumetric fog.
#[derive(Clone, Debug)]
pub struct FroxelFogSources {
    atlas: wgpu::TextureView,
    sampler: wgpu::Sampler,
    lights: FroxelFogLights,
}

impl FroxelFogSources {
    /// Pairs `lights` with the depth `atlas` their shadow slots address and a comparison
    /// `sampler` (`LessEqual`), such as [`crate::ShadowAtlas::view`] and
    /// [`crate::ShadowAtlas::sampler`].
    pub fn new(atlas: wgpu::TextureView, sampler: wgpu::Sampler, lights: FroxelFogLights) -> Self {
        Self {
            atlas,
            sampler,
            lights,
        }
    }

    /// The scene lights and shadow-slot metadata carried by this source bundle.
    #[inline]
    #[must_use]
    pub const fn lights(&self) -> &FroxelFogLights {
        &self.lights
    }

    /// Shadow-atlas depth texture view referenced by [`Self::lights`].
    #[inline]
    #[must_use]
    pub const fn atlas(&self) -> &wgpu::TextureView {
        &self.atlas
    }

    /// Comparison sampler paired with [`Self::atlas`].
    #[inline]
    #[must_use]
    pub const fn sampler(&self) -> &wgpu::Sampler {
        &self.sampler
    }
}

#[cfg(feature = "compute")]
mod compute_impl {
    use bytemuck::{Pod, Zeroable};
    use glam::Mat4;
    use relic_core::{Camera, Projection};

    use super::{
        FROXEL_GRID_X, FROXEL_GRID_Y, FROXEL_GRID_Z, FroxelFogLights, FroxelFogSources,
        MAX_FROXEL_LIGHTS,
    };
    use crate::context::{DEPTH_FORMAT, uniform_entry};
    use crate::mesh::GpuLight;
    use crate::post::config::FroxelFogConfig;
    use crate::post::shaders::{
        FROXEL_ACCUMULATE_WGSL, FROXEL_COMMON_WGSL, FROXEL_COMPOSITE_WGSL, FROXEL_INJECT_WGSL,
    };
    use crate::post::stage::{
        Attachment, StageCx, buffer_entry, depth_entry, fullscreen_pass, fullscreen_pipeline,
        fullscreen_shader, sampler_bind, sampler_entry, uniform_buffer, view_entry,
    };
    use crate::shadow::{GpuShadowSlot, MAX_SHADOW_MAPS};
    use crate::texture::sampled_texture_entry;

    const FROXEL_VOLUME_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

    /// Returns `true` when `device` supports the compute shaders and 3D `Rgba16Float` storage
    /// textures required by [`FroxelStage`].
    pub(crate) fn supports_froxel_compute(device: &wgpu::Device) -> bool {
        let limits = device.limits();
        crate::supports_compute(device)
            && limits.max_storage_textures_per_shader_stage >= 1
            && limits.max_texture_dimension_3d >= FROXEL_GRID_X
    }

    /// 16-byte-aligned uniform block shared by the froxel inject, accumulate, and composite
    /// shaders (3600 bytes).
    #[repr(C)]
    #[derive(Clone, Copy, Debug, Pod, Zeroable)]
    pub(crate) struct FroxelUniforms {
        inv_view_proj: [[f32; 4]; 4],
        prev_view_proj: [[f32; 4]; 4],
        /// `[grid_x, grid_y, grid_z, 0.0]`.
        grid_dims: [f32; 4],
        /// `[fog_near, fog_far, cam_near, cam_far]`.
        depth_range: [f32; 4],
        /// `[m22, m32, m23, m33]` of current projection.
        depth_lin: [f32; 4],
        /// `[m22, m32, m23, m33]` of previous projection.
        prev_depth_lin: [f32; 4],
        /// `[prev_near, prev_far, temporal_blend, has_history]`.
        temporal: [f32; 4],
        /// `[density, height_falloff, base_height, anisotropy]`.
        fog_params: [f32; 4],
        /// `[scattering_r, scattering_g, scattering_b, ambient_intensity]`.
        scattering_ambient: [f32; 4],
        /// `[ambient_r, ambient_g, ambient_b, jitter_z]`.
        ambient_jitter: [f32; 4],
        /// `[light_count, shadow_count, 0.0, 0.0]`.
        counts: [f32; 4],
        lights: [GpuLight; MAX_FROXEL_LIGHTS],
        shadows: [GpuShadowSlot; MAX_SHADOW_MAPS],
    }

    #[derive(Debug)]
    struct FroxelPipelines {
        msaa: bool,
        hdr_format: wgpu::TextureFormat,
        inject_bgl: wgpu::BindGroupLayout,
        inject: wgpu::ComputePipeline,
        accumulate_bgl: wgpu::BindGroupLayout,
        accumulate: wgpu::ComputePipeline,
        composite_bgl: wgpu::BindGroupLayout,
        composite: wgpu::RenderPipeline,
    }

    #[derive(Debug)]
    struct FroxelTargets {
        /// Double-buffered 3D scattering/extinction history volumes (`96 × 54 × 48` `Rgba16Float`).
        _history_tex: [wgpu::Texture; 2],
        history_view: [wgpu::TextureView; 2],
        /// Integrated front-to-back in-scattering (`rgb`) and transmittance (`a`) 3D volume.
        _integrated_tex: wgpu::Texture,
        integrated_view: wgpu::TextureView,
        /// Full-resolution HDR color with froxel volumetric fog composited.
        out: Attachment,
    }

    #[derive(Debug)]
    struct FroxelBindGroups {
        /// Identity of the shadow atlas bound into `inject`, or `None` when using the dummy depth.
        atlas: Option<wgpu::TextureView>,
        inject: [wgpu::BindGroup; 2],
        accumulate: [wgpu::BindGroup; 2],
        composite: wgpu::BindGroup,
    }

    /// Lazy compute froxel volumetric fog stage owned by [`crate::EffectComposer`].
    #[derive(Debug)]
    pub(crate) struct FroxelStage {
        ubo: wgpu::Buffer,
        _dummy_depth_tex: wgpu::Texture,
        dummy_depth_view: wgpu::TextureView,
        dummy_shadow_sampler: wgpu::Sampler,
        pipelines: Option<FroxelPipelines>,
        targets: Option<FroxelTargets>,
        bind_groups: Option<FroxelBindGroups>,
        write_idx: usize,
        frame_index: u32,
        history_valid: bool,
        prev_view_proj: Mat4,
        prev_depth_lin: [f32; 4],
        prev_near: f32,
        prev_far: f32,
    }

    impl FroxelStage {
        pub(crate) fn new(device: &wgpu::Device) -> Self {
            let dummy_depth_tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("relic-froxel-dummy-depth"),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: DEPTH_FORMAT,
                usage: wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            });
            let dummy_depth_view =
                dummy_depth_tex.create_view(&wgpu::TextureViewDescriptor::default());
            let dummy_shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("relic-froxel-dummy-shadow-sampler"),
                address_mode_u: wgpu::AddressMode::ClampToEdge,
                address_mode_v: wgpu::AddressMode::ClampToEdge,
                compare: Some(wgpu::CompareFunction::LessEqual),
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            });
            Self {
                ubo: uniform_buffer::<FroxelUniforms>(device, "relic-froxel-ub"),
                _dummy_depth_tex: dummy_depth_tex,
                dummy_depth_view,
                dummy_shadow_sampler,
                pipelines: None,
                targets: None,
                bind_groups: None,
                write_idx: 0,
                frame_index: 0,
                history_valid: false,
                prev_view_proj: Mat4::IDENTITY,
                prev_depth_lin: [0.0; 4],
                prev_near: 0.1,
                prev_far: 80.0,
            }
        }

        /// Allocates the 3D froxel volumes, full-resolution HDR composite target, and bind
        /// groups, returning the stage's output HDR color view.
        pub(crate) fn prepare(
            &mut self,
            cx: &StageCx<'_>,
            color: &wgpu::TextureView,
            sources: Option<&FroxelFogSources>,
        ) -> wgpu::TextureView {
            if self
                .pipelines
                .as_ref()
                .is_none_or(|p| p.msaa != cx.msaa || p.hdr_format != cx.hdr_format)
            {
                self.pipelines = Some(Self::build_pipelines(cx.device, cx.msaa, cx.hdr_format));
                self.bind_groups = None;
            }
            let src_atlas = sources.map(|s| &s.atlas);
            if cx.rebuild
                || self
                    .bind_groups
                    .as_ref()
                    .is_some_and(|b| b.atlas.as_ref() != src_atlas)
            {
                self.bind_groups = None;
            }
            let targets = self.targets.get_or_insert_with(|| {
                let (h0_tex, h0_view) = create_3d_volume(cx.device, "relic-froxel-history-0");
                let (h1_tex, h1_view) = create_3d_volume(cx.device, "relic-froxel-history-1");
                let (int_tex, int_view) = create_3d_volume(cx.device, "relic-froxel-integrated");
                FroxelTargets {
                    _history_tex: [h0_tex, h1_tex],
                    history_view: [h0_view, h1_view],
                    _integrated_tex: int_tex,
                    integrated_view: int_view,
                    out: Attachment::new(
                        cx.device,
                        "relic-froxel-color",
                        cx.width,
                        cx.height,
                        cx.hdr_format,
                    ),
                }
            });
            if self.bind_groups.is_none()
                && let Some(pipes) = &self.pipelines
            {
                let atlas_view = src_atlas.unwrap_or(&self.dummy_depth_view);
                let shadow_sampler = sources
                    .map(|s| &s.sampler)
                    .unwrap_or(&self.dummy_shadow_sampler);
                let inject = std::array::from_fn(|write_i| {
                    let read_i = 1 - write_i;
                    cx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("relic-froxel-inject-bg"),
                        layout: &pipes.inject_bgl,
                        entries: &[
                            buffer_entry(0, &self.ubo),
                            view_entry(1, &targets.history_view[read_i]),
                            sampler_bind(2, cx.sampler),
                            view_entry(3, atlas_view),
                            sampler_bind(4, shadow_sampler),
                            view_entry(5, &targets.history_view[write_i]),
                        ],
                    })
                });
                let accumulate = std::array::from_fn(|write_i| {
                    cx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("relic-froxel-accumulate-bg"),
                        layout: &pipes.accumulate_bgl,
                        entries: &[
                            buffer_entry(0, &self.ubo),
                            view_entry(1, &targets.history_view[write_i]),
                            view_entry(2, &targets.integrated_view),
                        ],
                    })
                });
                let composite = cx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("relic-froxel-composite-bg"),
                    layout: &pipes.composite_bgl,
                    entries: &[
                        buffer_entry(0, &self.ubo),
                        view_entry(1, cx.depth),
                        view_entry(2, color),
                        view_entry(3, &targets.integrated_view),
                        sampler_bind(4, cx.sampler),
                    ],
                });
                self.bind_groups = Some(FroxelBindGroups {
                    atlas: src_atlas.cloned(),
                    inject,
                    accumulate,
                    composite,
                });
            }
            targets.out.view.clone()
        }

        /// Records Pass 1 (inject + temporal reprojection), Pass 2 (front-to-back accumulate),
        /// and Pass 3 (single trilinear 3D HDR composite).
        pub(crate) fn encode(
            &mut self,
            cx: &StageCx<'_>,
            encoder: &mut wgpu::CommandEncoder,
            belt: Option<&mut wgpu::util::StagingBelt>,
            cfg: &FroxelFogConfig,
            sources: Option<&FroxelFogSources>,
        ) {
            let (Some(pipes), Some(targets), Some(groups)) =
                (&self.pipelines, &self.targets, &self.bind_groups)
            else {
                return;
            };
            let proj = cx.camera.proj_matrix();
            let view_proj = proj * cx.camera.view_matrix();
            let (cam_near, cam_far) = camera_near_far(cx.camera);
            let fog_near = cam_near.max(0.05);
            let fog_far = cfg.max_distance.max(fog_near + 0.5);
            let depth_lin = [proj.z_axis.z, proj.w_axis.z, proj.z_axis.w, proj.w_axis.w];
            let temporal_blend = cfg.temporal_blend.clamp(0.0, 0.95);
            let use_history = self.history_valid && temporal_blend > 0.0;

            // Sub-slice Z jitter only while temporal accumulation is active so frame 0 and
            // non-temporal single-frame renders stay deterministic and noise-free.
            let jitter_z = if use_history {
                (halton_2(self.frame_index) - 0.5) * 0.5
            } else {
                0.0
            };

            let default_lights = FroxelFogLights::default();
            let lights = sources.map_or(&default_lights, |s| &s.lights);

            let uniforms = FroxelUniforms {
                inv_view_proj: view_proj.inverse().to_cols_array_2d(),
                prev_view_proj: self.prev_view_proj.to_cols_array_2d(),
                grid_dims: [
                    FROXEL_GRID_X as f32,
                    FROXEL_GRID_Y as f32,
                    FROXEL_GRID_Z as f32,
                    0.0,
                ],
                depth_range: [fog_near, fog_far, cam_near, cam_far],
                depth_lin,
                prev_depth_lin: self.prev_depth_lin,
                temporal: [
                    self.prev_near,
                    self.prev_far,
                    temporal_blend,
                    if use_history { 1.0 } else { 0.0 },
                ],
                fog_params: [
                    cfg.density.max(0.0),
                    cfg.height_falloff.max(0.0),
                    cfg.base_height,
                    cfg.anisotropy.clamp(-0.95, 0.95),
                ],
                scattering_ambient: [
                    cfg.scattering_color[0].max(0.0),
                    cfg.scattering_color[1].max(0.0),
                    cfg.scattering_color[2].max(0.0),
                    cfg.ambient_intensity.max(0.0),
                ],
                ambient_jitter: [
                    lights.ambient_color[0].max(0.0),
                    lights.ambient_color[1].max(0.0),
                    lights.ambient_color[2].max(0.0),
                    jitter_z,
                ],
                counts: [
                    lights.light_count as f32,
                    lights.shadow_count as f32,
                    0.0,
                    0.0,
                ],
                lights: lights.lights,
                shadows: lights.slots,
            };
            crate::upload::write_buffer_maybe_belt(
                cx.queue,
                encoder,
                belt,
                &self.ubo,
                0,
                bytemuck::bytes_of(&uniforms),
            );

            let write_i = self.write_idx;
            let wg_x = FROXEL_GRID_X.div_ceil(8);
            let wg_y = FROXEL_GRID_Y.div_ceil(8);

            // Pass 1: Inject height-fog density + lighting + temporal reprojection.
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("relic-froxel-inject-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&pipes.inject);
                pass.set_bind_group(0, &groups.inject[write_i], &[]);
                pass.dispatch_workgroups(wg_x, wg_y, FROXEL_GRID_Z);
            }

            // Pass 2: Front-to-back analytical prefix-sum integration along Z.
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("relic-froxel-accumulate-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&pipes.accumulate);
                pass.set_bind_group(0, &groups.accumulate[write_i], &[]);
                pass.dispatch_workgroups(wg_x, wg_y, 1);
            }

            // Pass 3: Single trilinear 3D lookup composite into full-res HDR color.
            fullscreen_pass(
                encoder,
                "relic-froxel-composite-pass",
                &targets.out.view,
                &pipes.composite,
                &groups.composite,
                cx.timestamps("froxel fog"),
            );

            self.write_idx = 1 - self.write_idx;
            self.frame_index = self.frame_index.wrapping_add(1);
            self.history_valid = true;
            self.prev_view_proj = view_proj;
            self.prev_depth_lin = depth_lin;
            self.prev_near = fog_near;
            self.prev_far = fog_far;
        }

        /// Frees the 3D volumes and full-resolution composite target (compiled pipelines stay
        /// warm) and invalidates temporal history.
        pub(crate) fn release(&mut self) {
            self.targets = None;
            self.bind_groups = None;
            self.history_valid = false;
            self.write_idx = 0;
        }

        pub(crate) fn has_attachments(&self) -> bool {
            self.targets.is_some()
        }

        pub(crate) fn bytes(&self) -> u64 {
            self.targets.as_ref().map_or(0, |t| {
                let vol_bytes = u64::from(FROXEL_GRID_X)
                    * u64::from(FROXEL_GRID_Y)
                    * u64::from(FROXEL_GRID_Z)
                    * 8;
                vol_bytes * 3 + t.out.bytes()
            })
        }

        fn build_pipelines(
            device: &wgpu::Device,
            msaa: bool,
            hdr_format: wgpu::TextureFormat,
        ) -> FroxelPipelines {
            let inject_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("relic-froxel-inject-bgl"),
                entries: &[
                    uniform_entry(0, wgpu::ShaderStages::COMPUTE),
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D3,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Depth,
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 4,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 5,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::StorageTexture {
                            access: wgpu::StorageTextureAccess::WriteOnly,
                            format: FROXEL_VOLUME_FORMAT,
                            view_dimension: wgpu::TextureViewDimension::D3,
                        },
                        count: None,
                    },
                ],
            });
            let inject_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("relic-froxel-inject-shader"),
                source: wgpu::ShaderSource::Wgsl(
                    format!("{FROXEL_COMMON_WGSL}\n{FROXEL_INJECT_WGSL}").into(),
                ),
            });
            let inject_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("relic-froxel-inject-pl"),
                bind_group_layouts: &[Some(&inject_bgl)],
                immediate_size: 0,
            });
            let inject = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("relic-froxel-inject-pipeline"),
                layout: Some(&inject_pl),
                module: &inject_shader,
                entry_point: Some("cs_inject"),
                compilation_options: Default::default(),
                cache: None,
            });

            let accumulate_bgl =
                device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("relic-froxel-accumulate-bgl"),
                    entries: &[
                        uniform_entry(0, wgpu::ShaderStages::COMPUTE),
                        wgpu::BindGroupLayoutEntry {
                            binding: 1,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Texture {
                                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                                view_dimension: wgpu::TextureViewDimension::D3,
                                multisampled: false,
                            },
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 2,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::StorageTexture {
                                access: wgpu::StorageTextureAccess::WriteOnly,
                                format: FROXEL_VOLUME_FORMAT,
                                view_dimension: wgpu::TextureViewDimension::D3,
                            },
                            count: None,
                        },
                    ],
                });
            let accumulate_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("relic-froxel-accumulate-shader"),
                source: wgpu::ShaderSource::Wgsl(
                    format!("{FROXEL_COMMON_WGSL}\n{FROXEL_ACCUMULATE_WGSL}").into(),
                ),
            });
            let accumulate_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("relic-froxel-accumulate-pl"),
                bind_group_layouts: &[Some(&accumulate_bgl)],
                immediate_size: 0,
            });
            let accumulate = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("relic-froxel-accumulate-pipeline"),
                layout: Some(&accumulate_pl),
                module: &accumulate_shader,
                entry_point: Some("cs_accumulate"),
                compilation_options: Default::default(),
                cache: None,
            });

            let composite_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("relic-froxel-composite-bgl"),
                entries: &[
                    uniform_entry(0, wgpu::ShaderStages::FRAGMENT),
                    depth_entry(1, msaa),
                    sampled_texture_entry(2),
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D3,
                            multisampled: false,
                        },
                        count: None,
                    },
                    sampler_entry(4),
                ],
            });
            let composite_shader = fullscreen_shader(
                device,
                "relic-froxel-composite-shader",
                Some(msaa),
                &format!("{FROXEL_COMMON_WGSL}\n{FROXEL_COMPOSITE_WGSL}"),
            );
            let composite = fullscreen_pipeline(
                device,
                "relic-froxel-composite-pipeline",
                &composite_bgl,
                &composite_shader,
                "fs_froxel_composite",
                hdr_format,
            );

            FroxelPipelines {
                msaa,
                hdr_format,
                inject_bgl,
                inject,
                accumulate_bgl,
                accumulate,
                composite_bgl,
                composite,
            }
        }
    }

    fn create_3d_volume(device: &wgpu::Device, label: &str) -> (wgpu::Texture, wgpu::TextureView) {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: FROXEL_GRID_X,
                height: FROXEL_GRID_Y,
                depth_or_array_layers: FROXEL_GRID_Z,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: FROXEL_VOLUME_FORMAT,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor {
            label: Some(label),
            dimension: Some(wgpu::TextureViewDimension::D3),
            ..Default::default()
        });
        (tex, view)
    }

    fn camera_near_far(camera: &Camera) -> (f32, f32) {
        match camera.projection {
            Projection::Perspective { near, far, .. }
            | Projection::Orthographic { near, far, .. } => {
                let n = near.max(1e-4);
                let f = far.max(n + 0.5);
                (n, f)
            }
        }
    }

    /// Low-discrepancy base-2 Halton sequence in `[0, 1)` for temporal sub-slice Z jitter.
    fn halton_2(mut index: u32) -> f32 {
        let mut f = 1.0_f32;
        let mut r = 0.0_f32;
        index = index.wrapping_add(1);
        while index > 0 {
            f *= 0.5;
            r += f * (index & 1) as f32;
            index >>= 1;
        }
        r
    }
}

#[cfg(feature = "compute")]
pub(crate) use compute_impl::{FroxelStage, supports_froxel_compute};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::post::FroxelFogConfig;

    #[test]
    fn froxel_config_defaults_and_builders() {
        let cfg = FroxelFogConfig::default();
        assert!(cfg.active());
        assert!(!cfg.with_density(0.0).active());
        assert!(!cfg.with_max_distance(0.0).active());

        let custom = FroxelFogConfig::new()
            .with_density(0.05)
            .with_height_falloff(0.25)
            .with_base_height(1.5)
            .with_anisotropy(0.7)
            .with_max_distance(120.0)
            .with_temporal_blend(0.9)
            .with_scattering_color([1.0, 0.8, 0.6])
            .with_ambient_intensity(0.4);
        assert!((custom.density - 0.05).abs() < 1e-6);
        assert!((custom.height_falloff - 0.25).abs() < 1e-6);
        assert!((custom.base_height - 1.5).abs() < 1e-6);
        assert!((custom.anisotropy - 0.7).abs() < 1e-6);
        assert!((custom.max_distance - 120.0).abs() < 1e-6);
        assert!((custom.temporal_blend - 0.9).abs() < 1e-6);
        assert_eq!(custom.scattering_color, [1.0, 0.8, 0.6]);
        assert!((custom.ambient_intensity - 0.4).abs() < 1e-6);
    }

    #[test]
    fn froxel_lights_extracts_directional_point_spot_and_folds_hemisphere() {
        let sun =
            GpuLight::directional(glam::Vec3::Y, [1.0, 0.9, 0.8], 2.0).with_csm_shadow_slots(0, 2);
        let point = GpuLight::point(glam::Vec3::new(1.0, 2.0, 3.0), [0.2, 0.6, 1.0], 5.0, 12.0);
        let spot = GpuLight::spot(
            glam::Vec3::new(0.0, 4.0, 0.0),
            glam::Vec3::NEG_Y,
            [1.0, 0.5, 0.2],
            4.0,
            15.0,
            0.2,
            0.4,
        )
        .with_shadow_slot(2);
        let hemi = GpuLight::hemisphere(glam::Vec3::Y, [0.4, 0.6, 1.0], [0.2, 0.2, 0.2], 0.5);
        let lighting = SceneLighting {
            ambient_color: [0.2, 0.2, 0.2],
            ambient_intensity: 0.5,
            lights: vec![sun, point, spot, hemi],
            shadow_count: 3,
            ..SceneLighting::default()
        };
        let extracted = FroxelFogLights::from_lighting(&lighting);
        assert_eq!(extracted.light_count(), 3);
        assert_eq!(extracted.shadow_count(), 3);
        // ambient (0.1) + 0.5 * (sky + ground) * 0.5 = 0.1 + 0.25 * (0.6, 0.8, 1.2)
        assert!((extracted.ambient_color[0] - 0.25).abs() < 1e-5);
        assert!((extracted.ambient_color[1] - 0.30).abs() < 1e-5);
        assert!((extracted.ambient_color[2] - 0.40).abs() < 1e-5);
    }

    #[cfg(feature = "compute")]
    #[test]
    fn froxel_uniforms_are_16_byte_aligned_and_within_uniform_budget() {
        let size = std::mem::size_of::<compute_impl::FroxelUniforms>();
        assert_eq!(size, 3600);
        assert_eq!(size % 16, 0);
        assert!(size <= 16_384);
    }
}
