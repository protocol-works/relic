//! Physical Hillaire 2020 `32 × 32 × 32` `Rgba16Float` Rayleigh + Mie Aerial Perspective Volume
//! LUT (`--features aerial-perspective`), paired with [`relic_core::AtmosphereConfig`].
//!
//! - **Zero steady-state frame cost:** the `32 × 32 × 32` `Rgba16Float` 3D volume (`256 KB` VRAM)
//!   is parameterized in sun-relative spherical coordinates `(u_azimuth, v_horizon_elevation,
//!   w_sqrt_distance)`, so camera rotation and orbit require zero rebuilds. Rebuilds execute only
//!   when [`AtmosphereConfig::aerial_cache_key`] changes (sun direction or atmosphere/aerial
//!   parameters edited), in a single `32 × 1024` render pass (`"aerial lut"`) followed by a
//!   `256 KB` GPU-to-GPU copy into the `TextureDimension::D3` volume (`wgpu::Features::empty()`
//!   and `wgpu::Limits::downlevel_defaults()` compliant, zero compute/storage-texture dependencies).
//! - **Single trilinear fetch per fragment:** `AerialPerspectiveStage` samples the `32 × 32 × 32`
//!   volume with 1 hardware trilinear `textureSampleLevel` lookup per non-sky fragment
//!   (`out_rgb = hdr_rgb * ap.a + ap.rgb`).

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec2, Vec3};
use relic_core::{AERIAL_PERSPECTIVE_LUT_SIZE, AerialPerspectiveConfig, AtmosphereConfig};
use wgpu::util::DeviceExt;

use crate::color_hook::ColorHookBinding;
use crate::context::{color_target, uniform_entry};
use crate::ibl::create_trilinear_clamp_sampler;
use crate::post::stage::{
    Attachment, StageCx, buffer_entry, depth_entry, fullscreen_pass, fullscreen_pipeline,
    hooked_fullscreen_shader, sampler_bind, sampler_entry, uniform_buffer, view_entry,
};
use crate::texture::sampled_texture_entry;
use crate::timing::{PassTimer, pass_writes};

const LUT_DIM: u32 = AERIAL_PERSPECTIVE_LUT_SIZE;
const STRIP_WIDTH: u32 = LUT_DIM;
const STRIP_HEIGHT: u32 = LUT_DIM * LUT_DIM;
const BYTES_PER_VOXEL: u32 = 8; // Rgba16Float
const BYTES_PER_ROW: u32 = STRIP_WIDTH * BYTES_PER_VOXEL; // 32 * 8 == 256 (exact COPY_BYTES_PER_ROW_ALIGNMENT)
const BRIDGE_BUFFER_BYTES: u64 = (STRIP_WIDTH * STRIP_HEIGHT * BYTES_PER_VOXEL) as u64; // 262,144 B (256 KB)
const LUT_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

const _: () = assert!(BYTES_PER_ROW.is_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT));

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
struct AerialBakeUniforms {
    /// `[sun_dir.x, sun_dir.y, sun_dir.z, sun_intensity]`.
    sun_dir_intensity: [f32; 4],
    /// `[turbidity, rayleigh, mie_coefficient, mie_directional_g]`.
    scatter_params: [f32; 4],
    /// `[ground_r, ground_g, ground_b, exposure]`.
    ground_exposure: [f32; 4],
    /// `[max_distance, density_scale, observer_altitude, multi_scattering]`.
    aerial_params: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<AerialBakeUniforms>() == 64);
const _: () = assert!(std::mem::size_of::<AerialBakeUniforms>().is_multiple_of(16));

/// Per-frame `32 × 32 × 32` `Rgba16Float` Aerial Perspective 3D LUT handle consumed by
/// [`crate::EffectComposer::set_aerial_perspective`].
#[derive(Clone, Debug)]
pub struct AerialPerspectiveSources {
    /// `TextureViewDimension::D3` view of the cached `32 × 32 × 32` `Rgba16Float` LUT.
    pub lut_view: wgpu::TextureView,
    /// Trilinear `ClampToEdge` sampler paired with [`Self::lut_view`].
    pub sampler: wgpu::Sampler,
    /// Unit horizontal sun azimuth vector `(cos_phi_sun, sin_phi_sun)` in world XZ.
    pub sun_horiz: [f32; 2],
    /// World-space distance (metres) corresponding to `w = 1.0` of the LUT.
    pub max_distance: f32,
}

/// Cached `32 × 32 × 32` `Rgba16Float` Hillaire 2020 Aerial Perspective Volume LUT and 1-pass
/// GPU strip baker.
#[derive(Debug)]
pub(crate) struct AerialPerspectiveLut {
    pipeline: wgpu::RenderPipeline,
    uniform_buf: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    strip_tex: wgpu::Texture,
    strip_view: wgpu::TextureView,
    bridge_buf: wgpu::Buffer,
    lut_tex: wgpu::Texture,
    lut_view: wgpu::TextureView,
    sampler: wgpu::Sampler,
    cached_key: Option<u64>,
    bake_count: u64,
}

impl AerialPerspectiveLut {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-aerial-lut-bake-shader"),
            source: wgpu::ShaderSource::Wgsl(AERIAL_LUT_BAKE_WGSL.into()),
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-aerial-lut-bake-bgl"),
            entries: &[uniform_entry(0, wgpu::ShaderStages::FRAGMENT)],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-aerial-lut-bake-pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("relic-aerial-lut-bake-pipeline"),
            layout: Some(&pl),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_aerial_bake"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_aerial_bake"),
                compilation_options: Default::default(),
                targets: &color_target(LUT_FORMAT, None),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-aerial-lut-bake-ub"),
            contents: bytemuck::bytes_of(&AerialBakeUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-aerial-lut-bake-bg"),
            layout: &bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buf.as_entire_binding(),
            }],
        });
        let strip_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("relic-aerial-lut-strip-2d"),
            size: wgpu::Extent3d {
                width: STRIP_WIDTH,
                height: STRIP_HEIGHT,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: LUT_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let strip_view = strip_tex.create_view(&wgpu::TextureViewDescriptor {
            label: Some("relic-aerial-lut-strip-view"),
            ..Default::default()
        });
        let bridge_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-aerial-lut-bridge-buf"),
            size: BRIDGE_BUFFER_BYTES,
            usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let lut_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("relic-aerial-perspective-lut-3d"),
            size: wgpu::Extent3d {
                width: LUT_DIM,
                height: LUT_DIM,
                depth_or_array_layers: LUT_DIM,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: LUT_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let lut_view = lut_tex.create_view(&wgpu::TextureViewDescriptor {
            label: Some("relic-aerial-perspective-lut-3d-view"),
            dimension: Some(wgpu::TextureViewDimension::D3),
            ..Default::default()
        });
        let sampler = create_trilinear_clamp_sampler(device, "relic-aerial-lut-sampler");

        Self {
            pipeline,
            uniform_buf,
            bind_group,
            strip_tex,
            strip_view,
            bridge_buf,
            lut_tex,
            lut_view,
            sampler,
            cached_key: None,
            bake_count: 0,
        }
    }

    #[inline]
    pub(crate) const fn bake_count(&self) -> u64 {
        self.bake_count
    }

    /// Resolves [`AerialPerspectiveSources`] for `(atmo, sun_dir)`, rebuilding the `32 × 32 × 32`
    /// `Rgba16Float` 3D volume only when [`AtmosphereConfig::aerial_cache_key`] misses.
    pub(crate) fn get_or_bake(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: Option<&mut wgpu::CommandEncoder>,
        timer: Option<&PassTimer>,
        atmo: &AtmosphereConfig,
        sun_dir: Vec3,
    ) -> Option<AerialPerspectiveSources> {
        let key = atmo.aerial_cache_key(sun_dir)?;
        let cfg = atmo.sanitized();
        let ap: AerialPerspectiveConfig = cfg.aerial_perspective?.sanitized();
        let q_sun = AtmosphereConfig::quantized_sun_vector(sun_dir);
        let horiz = Vec2::new(q_sun.x, q_sun.z);
        let sun_horiz = if horiz.length_squared() > 1e-8 {
            horiz.normalize().to_array()
        } else {
            [1.0, 0.0]
        };

        if self.cached_key != Some(key) {
            // Canonicalize sun into `+X` horizontal half-plane `(sun_horiz_r, sun.y, 0.0)` matching
            // the LUT's symmetric `cos_az` parameterization.
            let sun_canonical = Vec3::new(horiz.length(), q_sun.y, 0.0).normalize_or(Vec3::Y);
            let u = AerialBakeUniforms {
                sun_dir_intensity: [
                    sun_canonical.x,
                    sun_canonical.y,
                    sun_canonical.z,
                    cfg.sun_intensity,
                ],
                scatter_params: [
                    cfg.turbidity,
                    cfg.rayleigh,
                    cfg.mie_coefficient,
                    cfg.mie_directional_g,
                ],
                ground_exposure: [
                    cfg.ground_albedo[0],
                    cfg.ground_albedo[1],
                    cfg.ground_albedo[2],
                    cfg.exposure,
                ],
                aerial_params: [
                    ap.max_distance,
                    ap.density_scale,
                    ap.observer_altitude,
                    ap.multi_scattering,
                ],
            };
            queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&u));

            let record_bake = |enc: &mut wgpu::CommandEncoder, ts: Option<&PassTimer>| {
                {
                    let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("relic-aerial-lut-bake-pass"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &self.strip_view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: None,
                        timestamp_writes: pass_writes(ts, "aerial lut"),
                        occlusion_query_set: None,
                        multiview_mask: None,
                    });
                    pass.set_pipeline(&self.pipeline);
                    pass.set_bind_group(0, &self.bind_group, &[]);
                    pass.draw(0..3, 0..1);
                }
                enc.copy_texture_to_buffer(
                    self.strip_tex.as_image_copy(),
                    wgpu::TexelCopyBufferInfo {
                        buffer: &self.bridge_buf,
                        layout: wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(BYTES_PER_ROW),
                            rows_per_image: Some(STRIP_HEIGHT),
                        },
                    },
                    wgpu::Extent3d {
                        width: STRIP_WIDTH,
                        height: STRIP_HEIGHT,
                        depth_or_array_layers: 1,
                    },
                );
                enc.copy_buffer_to_texture(
                    wgpu::TexelCopyBufferInfo {
                        buffer: &self.bridge_buf,
                        layout: wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(BYTES_PER_ROW),
                            rows_per_image: Some(LUT_DIM),
                        },
                    },
                    self.lut_tex.as_image_copy(),
                    wgpu::Extent3d {
                        width: LUT_DIM,
                        height: LUT_DIM,
                        depth_or_array_layers: LUT_DIM,
                    },
                );
            };

            if let Some(enc) = encoder {
                record_bake(enc, timer);
            } else {
                let mut standalone =
                    device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("relic-aerial-lut-bake-encoder"),
                    });
                record_bake(&mut standalone, None);
                queue.submit([standalone.finish()]);
            }

            self.cached_key = Some(key);
            self.bake_count += 1;
        }

        Some(AerialPerspectiveSources {
            lut_view: self.lut_view.clone(),
            sampler: self.sampler.clone(),
            sun_horiz,
            max_distance: ap.max_distance,
        })
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct AerialApplyUniforms {
    inv_view_proj: [[f32; 4]; 4],
    /// `[cam_x, cam_y, cam_z, inv_max_distance]`.
    camera_pos_inv_dist: [f32; 4],
    /// `[width, height, 1/width, 1/height]`.
    viewport: [f32; 4],
    /// `[sun_horiz_x, sun_horiz_z, 31/32, 0.5/32]`.
    sun_lut_scale: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<AerialApplyUniforms>() == 112);
const _: () = assert!(std::mem::size_of::<AerialApplyUniforms>().is_multiple_of(16));

#[derive(Debug)]
struct AerialApplyPipeline {
    msaa: bool,
    hdr_format: wgpu::TextureFormat,
    bgl: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
}

/// Lazy fullscreen HDR stage sampling [`AerialPerspectiveSources`]'s `32 × 32 × 32` `Rgba16Float`
/// volume in 1 trilinear fetch per non-sky fragment.
#[derive(Debug)]
pub(crate) struct AerialPerspectiveStage {
    ubo: wgpu::Buffer,
    pipeline: Option<AerialApplyPipeline>,
    out: Option<Attachment>,
    bind_group: Option<(wgpu::TextureView, wgpu::BindGroup)>,
}

impl AerialPerspectiveStage {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        Self {
            ubo: uniform_buffer::<AerialApplyUniforms>(device, "relic-aerial-apply-ub"),
            pipeline: None,
            out: None,
            bind_group: None,
        }
    }

    /// Whether the pipeline for this output is compiled.
    pub(crate) fn is_warm(&self, hdr_format: wgpu::TextureFormat, msaa: bool) -> bool {
        self.pipeline
            .as_ref()
            .is_some_and(|p| p.msaa == msaa && p.hdr_format == hdr_format)
    }

    /// Compiles the pipeline unless [`Self::is_warm`].
    pub(crate) fn ensure_pipeline(
        &mut self,
        device: &wgpu::Device,
        hdr_format: wgpu::TextureFormat,
        msaa: bool,
        hook: Option<&ColorHookBinding>,
    ) {
        if self.is_warm(hdr_format, msaa) {
            return;
        }
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-aerial-apply-bgl"),
            entries: &ColorHookBinding::with_layout_entry(
                hook,
                &[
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
            ),
        });
        let shader = hooked_fullscreen_shader(
            device,
            "relic-aerial-apply-shader",
            Some(msaa),
            AERIAL_APPLY_BODY_WGSL,
            hook.map(|hook| hook.shader(0)),
        );
        let pipeline = fullscreen_pipeline(
            device,
            "relic-aerial-apply-pipeline",
            &bgl,
            &shader,
            "fs_aerial_apply",
            hdr_format,
        );
        self.pipeline = Some(AerialApplyPipeline {
            msaa,
            hdr_format,
            bgl,
            pipeline,
        });
        self.bind_group = None;
    }

    pub(crate) fn prepare(
        &mut self,
        cx: &StageCx<'_>,
        color: &wgpu::TextureView,
        sources: &AerialPerspectiveSources,
    ) -> wgpu::TextureView {
        self.ensure_pipeline(cx.device, cx.hdr_format, cx.msaa, cx.hook_binding());
        let out = self.out.get_or_insert_with(|| {
            Attachment::new(
                cx.device,
                "relic-aerial-color",
                cx.width,
                cx.height,
                cx.hdr_format,
            )
        });
        if (cx.rebuild
            || self
                .bind_group
                .as_ref()
                .is_none_or(|(lut_v, _)| *lut_v != sources.lut_view))
            && let Some(pipe) = &self.pipeline
        {
            let bg = cx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("relic-aerial-apply-bg"),
                layout: &pipe.bgl,
                entries: &ColorHookBinding::with_entry(
                    cx.hook_binding(),
                    &[
                        buffer_entry(0, &self.ubo),
                        view_entry(1, cx.depth),
                        view_entry(2, color),
                        view_entry(3, &sources.lut_view),
                        sampler_bind(4, &sources.sampler),
                    ],
                ),
            });
            self.bind_group = Some((sources.lut_view.clone(), bg));
        }
        out.view.clone()
    }

    pub(crate) fn encode(
        &self,
        cx: &StageCx<'_>,
        encoder: &mut wgpu::CommandEncoder,
        belt: Option<&mut crate::upload::StagingBelt>,
        sources: &AerialPerspectiveSources,
    ) {
        let (Some(pipe), Some(out), Some((_, bg))) = (&self.pipeline, &self.out, &self.bind_group)
        else {
            return;
        };
        let inv_vp: Mat4 = (cx.camera.proj_matrix() * cx.camera.view_matrix()).inverse();
        let u = AerialApplyUniforms {
            inv_view_proj: inv_vp.to_cols_array_2d(),
            camera_pos_inv_dist: [
                cx.camera.eye.x,
                cx.camera.eye.y,
                cx.camera.eye.z,
                1.0 / sources.max_distance.max(10.0),
            ],
            viewport: cx.viewport(),
            sun_lut_scale: [
                sources.sun_horiz[0],
                sources.sun_horiz[1],
                31.0 / 32.0,
                0.5 / 32.0,
            ],
        };
        crate::upload::write_buffer_maybe_belt(
            cx.queue,
            encoder,
            belt,
            &self.ubo,
            0,
            bytemuck::bytes_of(&u),
        );
        fullscreen_pass(
            encoder,
            "relic-aerial-apply-pass",
            &out.view,
            &pipe.pipeline,
            bg,
            cx.timestamps("aerial perspective"),
        );
    }

    pub(crate) fn release(&mut self) {
        self.out = None;
        self.bind_group = None;
    }

    pub(crate) fn has_attachments(&self) -> bool {
        self.out.is_some()
    }

    pub(crate) fn bytes(&self) -> u64 {
        self.out.as_ref().map_or(0, Attachment::bytes)
    }
}

const AERIAL_LUT_BAKE_WGSL: &str = r#"
const PI: f32 = 3.14159265359;
const TOTAL_RAYLEIGH: vec3<f32> = vec3<f32>(5.804543e-6, 1.3562911e-5, 3.0265902e-5);
const MIE_PER_TURBIDITY: vec3<f32> = vec3<f32>(1.5971129e-3, 2.4128685e-3, 3.5406136e-3);
const RAYLEIGH_ZENITH_LENGTH: f32 = 8400.0;
const MIE_ZENITH_LENGTH: f32 = 1250.0;
const RADIANCE_SCALE: f32 = 2.5;
const SUN_CUTOFF_ANGLE: f32 = 1.6110732;
const SUN_STEEPNESS: f32 = 1.5;
const EARTH_RADIUS: f32 = 6360000.0;

struct AerialBakeUniforms {
    sun_dir_intensity: vec4<f32>,
    scatter_params: vec4<f32>,
    ground_exposure: vec4<f32>,
    aerial_params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: AerialBakeUniforms;

struct BakeOut {
    @builtin(position) position: vec4<f32>,
};

@vertex
fn vs_aerial_bake(@builtin(vertex_index) vi: u32) -> BakeOut {
    let x = f32((vi << 1u) & 2u);
    let y = f32(vi & 2u);
    var out: BakeOut;
    out.position = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    return out;
}

struct UpperScatter {
    rgb: vec3<f32>,
    f_ex: vec3<f32>,
};

fn eval_upper_sky(
    ray: vec3<f32>,
    sun: vec3<f32>,
    beta_r: vec3<f32>,
    beta_m: vec3<f32>,
    g: f32,
    e_sun: f32,
    sunset_t: f32,
    exposure: f32,
) -> UpperScatter {
    let cos_z = max(ray.y, 0.0);
    let z_deg = acos(clamp(cos_z, 0.0, 1.0)) * (180.0 / PI);
    let denom = max(cos_z + 0.15 * pow(max(93.885 - z_deg, 0.5), -1.253), 1e-4);
    let s_r = RAYLEIGH_ZENITH_LENGTH / denom;
    let s_m = MIE_ZENITH_LENGTH / denom;
    let f_ex = exp(-(beta_r * s_r + beta_m * s_m));

    let cos_theta = clamp(dot(ray, sun), -1.0, 1.0);
    let r_phase = (3.0 / (16.0 * PI)) * (1.0 + cos_theta * cos_theta);
    let g2 = g * g;
    let m_phase = (1.0 / (4.0 * PI)) * (1.0 - g2) / pow(max(1.0 - 2.0 * g * cos_theta + g2, 1e-4), 1.5);

    let beta_sum = beta_r + beta_m;
    let safe_sum = max(beta_sum, vec3<f32>(1e-10));
    let raw_scatter = (beta_r * r_phase + beta_m * m_phase) / safe_sum;
    let scatter = select(vec3<f32>(0.0), raw_scatter, beta_sum > vec3<f32>(1e-10));

    let base = pow(max(e_sun * scatter * (vec3<f32>(1.0) - f_ex), vec3<f32>(0.0)), vec3<f32>(1.5));
    let sunset_mul = max(
        vec3<f32>(1.0) + sunset_t * (sqrt(max(e_sun * scatter * f_ex, vec3<f32>(0.0))) - vec3<f32>(1.0)),
        vec3<f32>(0.0),
    );
    let night_floor = vec3<f32>(0.002, 0.0025, 0.004);
    var res: UpperScatter;
    res.rgb = (base * sunset_mul * RADIANCE_SCALE + night_floor) * exposure;
    res.f_ex = f_ex;
    return res;
}

fn eval_sky_no_disc(world_dir: vec3<f32>, sun: vec3<f32>) -> vec3<f32> {
    let exposure = max(u.ground_exposure.w, 0.0);
    if exposure <= 0.0 {
        return vec3<f32>(0.0);
    }
    let sun_intensity = max(u.sun_dir_intensity.w, 0.0);
    let turbidity = max(u.scatter_params.x, 0.1);
    let rayleigh = max(u.scatter_params.y, 0.0);
    let mie_coeff = max(u.scatter_params.z, 0.0);
    let g = clamp(u.scatter_params.w, -0.995, 0.995);
    let ground_albedo = clamp(u.ground_exposure.xyz, vec3<f32>(0.0), vec3<f32>(1.0));

    let sun_fade = exp(min(sun.y, 0.0) * 5.0);
    let rayleigh_coeff = max(rayleigh - (1.0 - sun_fade), 0.0);
    let beta_r = TOTAL_RAYLEIGH * rayleigh_coeff;
    let beta_m = MIE_PER_TURBIDITY * (turbidity * mie_coeff);

    let sun_zenith = acos(clamp(sun.y, -1.0, 1.0));
    let e_sun = sun_intensity * max(1.0 - exp(-((SUN_CUTOFF_ANGLE - sun_zenith) / SUN_STEEPNESS)), 0.0);
    let sl = clamp(1.0 - sun.y, 0.0, 1.0);
    let sl2 = sl * sl;
    let sunset_t = sl2 * sl2 * sl;

    if world_dir.y >= 0.0 {
        return clamp(
            eval_upper_sky(world_dir, sun, beta_r, beta_m, g, e_sun, sunset_t, exposure).rgb,
            vec3<f32>(0.0),
            vec3<f32>(65000.0),
        );
    }
    let horiz_raw = vec3<f32>(world_dir.x, 0.015, world_dir.z);
    let horiz_len2 = dot(horiz_raw, horiz_raw);
    let horiz_dir = select(vec3<f32>(0.0, 1.0, 0.0), horiz_raw * inverseSqrt(horiz_len2), horiz_len2 > 1e-8);
    let horiz = eval_upper_sky(horiz_dir, sun, beta_r, beta_m, g, e_sun, sunset_t, exposure);
    let zenith = eval_upper_sky(vec3<f32>(0.0, 1.0, 0.0), sun, beta_r, beta_m, g, e_sun, sunset_t, exposure);
    let sun_clamp_dir = normalize(vec3<f32>(sun.x, max(sun.y, 0.02), sun.z));
    let sun_upper = eval_upper_sky(sun_clamp_dir, sun, beta_r, beta_m, g, e_sun, sunset_t, exposure);
    let direct_ground = sun_upper.f_ex * (e_sun * 0.08 * max(sun.y, 0.0) * exposure);
    let ground_lit = ground_albedo * (horiz.rgb * 0.55 + zenith.rgb * 0.45 + direct_ground);
    let t_ground = smoothstep(0.0, 0.16, -world_dir.y);
    return clamp(mix(horiz.rgb, ground_lit, t_ground), vec3<f32>(0.0), vec3<f32>(65000.0));
}

@fragment
fn fs_aerial_bake(in: BakeOut) -> @location(0) vec4<f32> {
    let px = vec2<u32>(in.position.xy);
    let iu = min(px.x, 31u);
    let iv = min(px.y & 31u, 31u);
    let iw = min(px.y >> 5u, 31u);
    if iw == 0u {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }

    let s_u = f32(iu) / 31.0;
    let s_v = f32(iv) / 31.0;
    let s_w = f32(iw) / 31.0;

    let max_dist = max(u.aerial_params.x, 10.0);
    let density_scale = max(u.aerial_params.y, 0.0);
    let obs_alt = max(u.aerial_params.z, 0.0);
    let multi_scatter = max(u.aerial_params.w, 0.0);

    let d_end = (s_w * s_w) * max_dist;
    let e = 2.0 * s_v - 1.0;
    let ray_y = clamp(select(-1.0, 1.0, e >= 0.0) * e * e, -0.9999, 0.9999);
    let horiz_r = sqrt(max(1.0 - ray_y * ray_y, 0.0));
    let cos_az = 1.0 - 2.0 * s_u;
    let sin_az = sqrt(max(1.0 - cos_az * cos_az, 0.0));
    let dir = normalize(vec3<f32>(horiz_r * cos_az, ray_y, horiz_r * sin_az));
    let sun = normalize(u.sun_dir_intensity.xyz);

    let sun_fade = exp(min(sun.y, 0.0) * 5.0);
    let rayleigh_coeff = max(u.scatter_params.y - (1.0 - sun_fade), 0.0);
    let beta_r = TOTAL_RAYLEIGH * (rayleigh_coeff * density_scale);
    let mie_factor = max(u.scatter_params.x, 0.1) * (max(u.scatter_params.z, 0.0) / 0.005);
    let beta_m = vec3<f32>(1.8e-5, 2.1e-5, 2.5e-5) * (mie_factor * density_scale);
    let ozone_abs = vec3<f32>(6.5e-7, 1.88e-6, 8.5e-8) * (rayleigh_coeff * density_scale);

    let sky_raw = eval_sky_no_disc(dir, sun);
    let sky_haze = sky_raw / (vec3<f32>(1.0) + 0.32 * max(sky_raw, vec3<f32>(0.0)));
    let zenith_sky = eval_sky_no_disc(vec3<f32>(0.0, 1.0, 0.0), sun);

    let sun_cos = max(sun.y, 0.0);
    let sun_z_deg = acos(clamp(sun_cos, 0.0, 1.0)) * (180.0 / PI);
    let sun_airmass = 1.0 / max(sun_cos + 0.15 * pow(max(93.885 - sun_z_deg, 0.5), -1.253), 1e-3);

    let r0 = EARTH_RADIUS + obs_alt;
    let steps = 16u;
    let dt = d_end / f32(steps);
    var t_view = vec3<f32>(1.0);
    var inscatter = vec3<f32>(0.0);

    for (var s: u32 = 0u; s < steps; s = s + 1u) {
        let t = (f32(s) + 0.5) * dt;
        let r_sq = r0 * r0 + t * t + 2.0 * r0 * t * dir.y;
        let h = max(sqrt(max(r_sq, 0.0)) - EARTH_RADIUS, 0.0);
        let rho_r = exp(-h / RAYLEIGH_ZENITH_LENGTH);
        let rho_m = exp(-h / MIE_ZENITH_LENGTH);

        let sig_sr = beta_r * rho_r;
        let sig_sm = beta_m * rho_m;
        let sig_s = sig_sr + sig_sm;
        let sig_e = max(sig_sr + 1.11 * sig_sm + ozone_abs * rho_r, vec3<f32>(1e-10));

        let tau_sun = (TOTAL_RAYLEIGH * (rayleigh_coeff * RAYLEIGH_ZENITH_LENGTH * rho_r)
            + vec3<f32>(2.1e-5 * mie_factor * 1.11 * MIE_ZENITH_LENGTH * rho_m)) * sun_airmass;
        let t_sun = exp(-min(tau_sun, vec3<f32>(40.0)));
        let ms_term = multi_scatter * zenith_sky * 0.35;
        let direct_src = sky_haze * (vec3<f32>(0.45) + 0.55 * t_sun);
        let src = sig_s * (direct_src + ms_term);
        let t_step = exp(-sig_e * dt);
        let s_int = src * (vec3<f32>(1.0) - t_step) / sig_e;
        inscatter += t_view * s_int;
        t_view *= t_step;
    }

    let transmittance = clamp(dot(t_view, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.0, 1.0);
    return vec4<f32>(clamp(inscatter, vec3<f32>(0.0), vec3<f32>(65000.0)), transmittance);
}
"#;

/// Fullscreen HDR Aerial Perspective apply body: 1 depth fetch + 1 trilinear 3D LUT fetch per
/// non-sky fragment (`Features::empty()`, `Limits::downlevel_defaults()`).
const AERIAL_APPLY_BODY_WGSL: &str = r#"
struct AerialApplyUniforms {
    inv_view_proj: mat4x4<f32>,
    camera_pos_inv_dist: vec4<f32>,
    viewport: vec4<f32>,
    sun_lut_scale: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: AerialApplyUniforms;
@group(0) @binding(2) var color_tex: texture_2d<f32>;
@group(0) @binding(3) var ap_lut_tex: texture_3d<f32>;
@group(0) @binding(4) var ap_sampler: sampler;

@fragment
fn fs_aerial_apply(in: FsOut) -> @location(0) vec4<f32> {
    let max_px = max(vec2<i32>(u.viewport.xy) - vec2<i32>(1), vec2<i32>(0));
    let px = clamp(vec2<i32>(in.position.xy), vec2<i32>(0), max_px);
    let color = textureLoad(color_tex, px, 0);
    let d = load_depth(px);
    if d >= 0.99999 {
        return color;
    }

    let ndc = vec4<f32>(in.uv.x * 2.0 - 1.0, 1.0 - in.uv.y * 2.0, d, 1.0);
    let wp_h = u.inv_view_proj * ndc;
    let world_pos = wp_h.xyz / select(wp_h.w, 1e-6, abs(wp_h.w) < 1e-6);
    let delta = world_pos - u.camera_pos_inv_dist.xyz;
    let dist2 = dot(delta, delta);
    let dist = sqrt(max(dist2, 1e-10));
    let ray_dir = delta / dist;

    let ray_h = vec2<f32>(ray_dir.x, ray_dir.z);
    let ray_h_len2 = dot(ray_h, ray_h);
    let cos_az = select(
        0.0,
        dot(ray_h * inverseSqrt(ray_h_len2), u.sun_lut_scale.xy),
        ray_h_len2 > 1e-10,
    );
    let t_u = clamp(0.5 - 0.5 * cos_az, 0.0, 1.0);
    let sign_y = select(-1.0, 1.0, ray_dir.y >= 0.0);
    let t_v = clamp(0.5 + 0.5 * sign_y * sqrt(abs(ray_dir.y)), 0.0, 1.0);
    let t_w = sqrt(clamp(dist * u.camera_pos_inv_dist.w, 0.0, 1.0));

    let uvw = vec3<f32>(t_u, t_v, t_w) * u.sun_lut_scale.z + vec3<f32>(u.sun_lut_scale.w);
    let ap = textureSampleLevel(ap_lut_tex, ap_sampler, uvw, 0.0);
    let out_rgb = max(color.rgb, vec3<f32>(0.0)) * clamp(ap.a, 0.0, 1.0) + max(ap.rgb, vec3<f32>(0.0)); //@nohook
//@hook:    // The surface is recoloured already. The air in front of it takes the colour of the sky it
//@hook:    // fades into, wherever the surface stands.
//@hook:    let seen = clamp(ap.a, 0.0, 1.0);
//@hook:    let veil = _relic_hook_veil(max(ap.rgb, vec3<f32>(0.0)), 1.0 - seen, ray_dir);
//@hook:    let out_rgb = max(color.rgb, vec3<f32>(0.0)) * seen + veil;
    return vec4<f32>(out_rgb, color.a);
}
"#;

#[cfg(test)]
mod tests {
    use glam::Vec3;
    use relic_core::{
        AerialPerspectiveConfig, AmbientLight, AtmosphereConfig, BoxGeometry, DirectionalLight,
        Mesh, PerspectiveCamera, Scene, StandardMaterial,
    };

    use crate::{
        BloomConfig, EffectComposer, GpuContext, GpuContextOptions, OffscreenTarget,
        PostProcessConfig, Renderer, TargetFormats, supports_gpu_timings,
    };

    #[test]
    fn aerial_lut_has_zero_steady_state_rebuilds_across_camera_orbit_and_veils_far_ridges() {
        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let (w, h) = (160_u32, 120_u32);
        let formats = TargetFormats {
            samples: 1,
            ..TargetFormats::default()
        };
        let out_off = OffscreenTarget::new(&gpu.device, w, h, formats);
        let out_on = OffscreenTarget::new(&gpu.device, w, h, formats);
        let mut renderer = Renderer::new(&gpu.device, formats);
        let mut composer = EffectComposer::with_config(
            &gpu.device,
            w,
            h,
            1,
            PostProcessConfig::default()
                .without_ssao()
                .with_bloom(BloomConfig::disabled())
                .without_fxaa(),
        );

        let sun_dir = Vec3::new(0.25, 0.14, -0.96).normalize();
        let ap_cfg = AerialPerspectiveConfig::new()
            .with_max_distance(1400.0)
            .with_density_scale(28.0);
        let atmo_off = AtmosphereConfig::golden_hour().with_turbidity(5.0);
        let atmo_on = atmo_off.with_aerial_perspective(ap_cfg);

        let mut scene = Scene::new()
            .with_atmosphere(atmo_off)
            .with_ambient_light(AmbientLight::new(0x181c24, 0.04))
            .with_directional_light(
                DirectionalLight::new(sun_dir, 2.2)
                    .with_color_hex(0xffc07a)
                    .with_cast_shadow(false),
            );
        scene.studio_fill_intensity = 0.0;

        let dark_rock = StandardMaterial::from_hex(0x14161a).with_roughness(0.92);
        // Near foreground pillar on the left (`z = -5 m`).
        scene.add_mesh(
            Mesh::new(BoxGeometry::new(1.8, 3.0, 1.2), dark_rock).with_xyz(-2.2, 0.5, -5.0),
        );
        // Far mountain ridge on the right (`z = -1250 m`).
        scene.add_mesh(
            Mesh::new(BoxGeometry::new(900.0, 320.0, 80.0), dark_rock)
                .with_xyz(240.0, 80.0, -1250.0),
        );

        let camera = PerspectiveCamera::new(0.75, w as f32 / h as f32, 0.1, 3000.0)
            .look_at(Vec3::new(0.0, 1.2, 0.0), Vec3::new(0.0, 1.0, -40.0));

        // 1) Aerial perspective off: zero LUT bakes, zero aerial attachments.
        renderer.render_with_composer(
            &mut composer,
            &gpu.device,
            &gpu.queue,
            &scene,
            &camera,
            &out_off,
        );
        assert_eq!(renderer.aerial_perspective_bake_count(), 0);
        assert!(!composer.has_aerial_perspective_attachments());

        // 2) Enable aerial perspective: exactly 1 LUT bake on first frame.
        scene.set_atmosphere(Some(atmo_on));
        renderer.render_with_composer(
            &mut composer,
            &gpu.device,
            &gpu.queue,
            &scene,
            &camera,
            &out_on,
        );
        assert_eq!(renderer.aerial_perspective_bake_count(), 1);
        assert!(composer.has_aerial_perspective_attachments());

        // 3) Steady-state + active camera orbit across 10 frames: ZERO LUT rebuilds!
        for step in 1..=10 {
            let yaw = step as f32 * 0.18;
            let moved_cam = PerspectiveCamera::new(0.75, w as f32 / h as f32, 0.1, 3000.0).look_at(
                Vec3::new(yaw.sin() * 12.0, 1.2 + step as f32 * 0.5, yaw.cos() * 4.0),
                Vec3::new(0.0, 2.0, -80.0),
            );
            renderer.render_with_composer(
                &mut composer,
                &gpu.device,
                &gpu.queue,
                &scene,
                &moved_cam,
                &out_on,
            );
        }
        assert_eq!(
            renderer.aerial_perspective_bake_count(),
            1,
            "camera movement/orbit must trigger zero LUT rebuilds"
        );

        // Re-render canonical camera for pixel comparison.
        renderer.render_with_composer(
            &mut composer,
            &gpu.device,
            &gpu.queue,
            &scene,
            &camera,
            &out_on,
        );
        assert_eq!(renderer.aerial_perspective_bake_count(), 1);

        let px_off = out_off.read_rgba(&gpu.device, &gpu.queue).expect("off");
        let px_on = out_on.read_rgba(&gpu.device, &gpu.queue).expect("on");

        let near_pt = camera
            .project_to_screen(Vec3::new(-2.2, 1.0, -4.4), w as f32, h as f32)
            .expect("near projects");
        let far_pt = camera
            .project_to_screen(Vec3::new(160.0, 65.0, -1210.0), w as f32, h as f32)
            .expect("far projects");
        let rgb_at = |buf: &[u8], pt: [f32; 2]| -> [u8; 3] {
            let x = (pt[0].floor() as i32).clamp(0, w as i32 - 1) as u32;
            let y = (pt[1].floor() as i32).clamp(0, h as i32 - 1) as u32;
            let i = ((y * w + x) * 4) as usize;
            [buf[i], buf[i + 1], buf[i + 2]]
        };

        let near_off = rgb_at(&px_off, near_pt);
        let near_on = rgb_at(&px_on, near_pt);
        let far_off = rgb_at(&px_off, far_pt);
        let far_on = rgb_at(&px_on, far_pt);

        assert!(
            near_on[0].abs_diff(near_off[0]) <= 6 && near_on[2].abs_diff(near_off[2]) <= 6,
            "near foreground pillar (5 m) must remain crisp: off={near_off:?}, on={near_on:?}"
        );
        assert!(
            far_on[0] > far_off[0].saturating_add(35) && far_on[0] > far_on[2],
            "distant ridge (1.25 km) must receive warm golden-hour Mie aerial in-scatter: off={far_off:?}, on={far_on:?}"
        );

        // 4) Sun direction change triggers rebuild #2; turbidity change triggers rebuild #3.
        scene.directional_light.direction = Vec3::new(0.2, 0.72, -0.66).normalize();
        renderer.render_with_composer(
            &mut composer,
            &gpu.device,
            &gpu.queue,
            &scene,
            &camera,
            &out_on,
        );
        assert_eq!(renderer.aerial_perspective_bake_count(), 2);

        scene.set_atmosphere(Some(atmo_on.with_turbidity(9.0)));
        renderer.render_with_composer(
            &mut composer,
            &gpu.device,
            &gpu.queue,
            &scene,
            &camera,
            &out_on,
        );
        assert_eq!(renderer.aerial_perspective_bake_count(), 3);

        // 5) Disabling frees the stage attachment cleanly.
        scene.set_atmosphere(Some(atmo_off));
        renderer.render_with_composer(
            &mut composer,
            &gpu.device,
            &gpu.queue,
            &scene,
            &camera,
            &out_off,
        );
        assert!(!composer.has_aerial_perspective_attachments());
    }

    #[test]
    fn aerial_lut_1440p_rebuild_and_steady_state_gpu_timings() {
        let Ok(gpu) =
            GpuContext::headless_with(GpuContextOptions::default().with_gpu_timings(true))
        else {
            return;
        };
        if !supports_gpu_timings(&gpu.device) {
            return;
        };
        let (w, h) = (2560_u32, 1440_u32);
        let formats = TargetFormats {
            samples: 1,
            ..TargetFormats::default()
        };
        let out = OffscreenTarget::new(&gpu.device, w, h, formats);
        let mut renderer = Renderer::new(&gpu.device, formats);
        renderer.set_detailed_gpu_timings(&gpu.queue, true);
        renderer.set_gpu_timings(&gpu.queue, true);
        let mut composer =
            EffectComposer::with_config(&gpu.device, w, h, 1, PostProcessConfig::default());

        let ap = AerialPerspectiveConfig::new()
            .with_max_distance(1600.0)
            .with_density_scale(20.0);
        let mut scene = Scene::new()
            .with_atmosphere(AtmosphereConfig::golden_hour().with_aerial_perspective(ap))
            .with_directional_light(DirectionalLight::new(
                Vec3::new(0.35, 0.20, -0.91).normalize(),
                2.4,
            ));
        let rock = StandardMaterial::from_hex(0x2c3036).with_roughness(0.85);
        for i in 0..6 {
            let z = -60.0 - i as f32 * 220.0;
            scene.add_mesh(
                Mesh::new(BoxGeometry::new(200.0 + i as f32 * 120.0, 60.0, 40.0), rock)
                    .with_xyz(0.0, 15.0, z),
            );
        }
        let camera = PerspectiveCamera::new(0.72, w as f32 / h as f32, 0.1, 3000.0)
            .look_at(Vec3::new(0.0, 4.0, 10.0), Vec3::new(0.0, 18.0, -400.0));

        // Measure rebuild frames (changing sun angle each frame).
        let mut rebuild_lut_ms = Vec::new();
        for i in 0..16 {
            let angle = 0.12 + i as f32 * 0.04;
            scene.directional_light.direction =
                Vec3::new(0.35 * angle.cos(), angle.sin(), -0.91 * angle.cos()).normalize();
            renderer.render_with_composer(
                &mut composer,
                &gpu.device,
                &gpu.queue,
                &scene,
                &camera,
                &out,
            );
            gpu.device
                .poll(wgpu::PollType::wait_indefinitely())
                .expect("poll");
            if let Some(t) = renderer.gpu_timings()
                && let Some(ms) = t.pass_ms("aerial lut")
            {
                rebuild_lut_ms.push(ms);
            }
        }

        // Now hold sun & atmosphere constant across 24 steady-state frames: `aerial lut` must NOT
        // run (`pass_ms("aerial lut") == None`, 0.000 ms steady-state cost!).
        let bakes_before_steady = renderer.aerial_perspective_bake_count();
        let mut steady_lut_seen = 0_usize;
        let mut steady_apply_ms = Vec::new();
        let mut steady_opaque_ms = Vec::new();
        for i in 0..24 {
            renderer.render_with_composer(
                &mut composer,
                &gpu.device,
                &gpu.queue,
                &scene,
                &camera,
                &out,
            );
            gpu.device
                .poll(wgpu::PollType::wait_indefinitely())
                .expect("poll");
            if i >= 6
                && let Some(t) = renderer.gpu_timings()
            {
                if t.pass_ms("aerial lut").is_some() {
                    steady_lut_seen += 1;
                }
                if let Some(ms) = t.pass_ms("aerial perspective") {
                    steady_apply_ms.push(ms);
                }
                if let Some(ms) = t
                    .pass_ms("scene opaque")
                    .or_else(|| t.pass_ms("scene:opaque"))
                    .or_else(|| t.pass_ms("scene"))
                {
                    steady_opaque_ms.push(ms);
                }
            }
        }
        assert_eq!(
            renderer.aerial_perspective_bake_count(),
            bakes_before_steady
        );
        assert_eq!(
            steady_lut_seen, 0,
            "steady-state frames must record zero `aerial lut` passes"
        );

        let med = |mut v: Vec<f64>| -> f64 {
            if v.is_empty() {
                return 0.0;
            }
            v.sort_by(f64::total_cmp);
            v[v.len() / 2]
        };
        eprintln!(
            "[aerial_lut 2560x1440] lut_rebuild_med={:.3} ms, steady_lut_rebuild=0.000 ms, scene_opaque_med={:.3} ms, aerial_apply_med={:.3} ms",
            med(rebuild_lut_ms),
            med(steady_opaque_ms),
            med(steady_apply_ms),
        );
    }
}
