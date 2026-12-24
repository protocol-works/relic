//! Opt-in GPU instanced analytical Cubic-Bezier grass blades pass ([`GrassPass`]).
//!
//! Renders tens of thousands of tapered 7-vertex Cubic-Bezier grass blades in a single instanced
//! draw call (`0` vertex buffers, `0` instance buffers, `0` storage buffers, `0` per-frame CPU
//! scatter uploads, `0` alpha-cutout overdraw) compatible with `wgpu::Features::empty()` and
//! `wgpu::Limits::downlevel_defaults()`.
//!
//! When [`relic_core::Scene::grass`] is `None` or disabled, [`crate::Renderer`] never creates a
//! [`GrassPass`] — compiling zero pipelines, allocating zero VRAM, and incurring `0.000 ms` GPU
//! time.

mod wgsl;

use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use relic_core::{Camera, GrassFieldConfig, MAX_GRASS_INTERACTORS, Scene};

use crate::color_hook::ColorHookBinding;
use crate::context::TargetFormats;
use crate::shadow::{GpuShadowSlot, ShadowAtlas};

/// Number of vertices in one tapered Cubic-Bezier grass blade triangle strip (5 triangles).
pub const GRASS_BLADE_VERTICES: u32 = 7;

/// Number of triangles per analytical grass blade (`GRASS_BLADE_VERTICES - 2`).
pub const GRASS_BLADE_TRIANGLES: u32 = 5;

/// GPU uniform buffer for [`GrassPass`] (704 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct GrassUniforms {
    /// Camera view-projection matrix.
    pub view_proj: [[f32; 4]; 4],
    /// `xyz` = camera world position, `w` = scene animation time in seconds.
    pub camera_pos_time: [f32; 4],
    /// `xyz` = meadow patch world center, `w` = distance fade end in metres.
    pub field_center_fade: [f32; 4],
    /// `xy` = meadow patch `[width_x, depth_z]`, `z` = `blade_height`, `w` = `blade_width`.
    pub area_blade_dims: [f32; 4],
    /// `xy` = normalized XZ wind direction, `z` = `wind_strength`, `w` = `wind_speed`.
    pub wind_params: [f32; 4],
    /// `[blade_count, grid_side, seed, interactor_count]`.
    pub scatter_meta: [u32; 4],
    /// `rgb` = linear root color, `w` = backlit subsurface tip translucency.
    pub base_color_trans: [f32; 4],
    /// `rgb` = linear tip color, `w` = reserved (`0.0`).
    pub tip_color_pad: [f32; 4],
    /// `xyz` = normalized direction toward sun, `w` = sun intensity.
    pub sun_dir_intensity: [f32; 4],
    /// `rgb` = linear sun color, `w` = `1.0` for HDR output else `0.0`.
    pub sun_color_hdr: [f32; 4],
    /// `rgb` = linear ambient color, `w` = ambient intensity.
    pub ambient_color_int: [f32; 4],
    /// `rgb` = linear hemisphere sky color, `w` = hemisphere intensity.
    pub hemi_sky_int: [f32; 4],
    /// `rgb` = linear hemisphere ground color, `w` = environment intensity.
    pub hemi_ground_env: [f32; 4],
    /// `rgb` = linear fog color, `w` = fog near distance.
    pub fog_color_near: [f32; 4],
    /// `x` = fog far distance, `y` = atmosphere active (`0.0`/`1.0`), `z` = CSM slot count, `w` = shadow atlas size.
    pub fog_far_shadow: [f32; 4],
    /// Up to 4 dynamic trampling spheres: `xyz` = world center, `w` = radius.
    pub interactor_pos_rad: [[f32; 4]; MAX_GRASS_INTERACTORS],
    /// Per-interactor bend strength multipliers matching `interactor_pos_rad`.
    pub interactor_strengths: [f32; MAX_GRASS_INTERACTORS],
    /// Cascaded shadow map view-space split distances.
    pub csm_splits: [f32; 4],
    /// Up to 4 directional CSM shadow-atlas slots.
    pub shadow_slots: [GpuShadowSlot; 4],
}

/// Directional sun shadow metadata forwarded from [`crate::Renderer`] to [`GrassPass`].
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct GrassShadowInfo {
    pub slots: [GpuShadowSlot; 4],
    pub slot_count: u32,
    pub csm_splits: [f32; 4],
    pub atlas_size: f32,
}

impl GrassShadowInfo {
    /// Extracts directional sun CSM shadow slots from [`crate::SceneLighting`].
    pub(crate) fn from_lighting(lighting: &crate::mesh::SceneLighting) -> Self {
        let mut info = Self {
            slots: [GpuShadowSlot::default(); 4],
            slot_count: 0,
            csm_splits: lighting.csm_splits,
            atlas_size: lighting.shadow_atlas_size.max(1.0),
        };
        if lighting.shadow_count == 0 {
            return info;
        }
        for light in &lighting.lights {
            if light.pos_kind[3].abs() < 0.5 && light.spot_shadow[2] >= 0.0 {
                let first = light.spot_shadow[2].round() as usize;
                let count = (light.spot_shadow[0].round() as usize).clamp(1, 4);
                let avail = (lighting.shadow_count as usize).saturating_sub(first);
                let n = count.min(avail).min(4);
                info.slots[..n].copy_from_slice(&lighting.shadows[first..(first + n)]);
                info.slot_count = n as u32;
                break;
            }
        }
        info
    }
}

/// GPU instanced analytical Cubic-Bezier grass blades pass.
#[derive(Debug)]
pub struct GrassPass {
    hook: Option<ColorHookBinding>,
    formats: TargetFormats,
    bind_group_layout: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
    uniform_buf: wgpu::Buffer,
    bind_group: Option<wgpu::BindGroup>,
    bind_group_shadow_gen: u64,
    blade_count: u32,
}

fn create_pipeline(
    device: &wgpu::Device,
    bind_group_layout: &wgpu::BindGroupLayout,
    formats: TargetFormats,
    hook: Option<&ColorHookBinding>,
) -> wgpu::RenderPipeline {
    let shader = crate::shader_module::create(
        device,
        "relic-grass-blades-shader",
        wgsl::GRASS_WGSL,
        hook.map(|hook| hook.shader(0)),
        None,
    );
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("relic-grass-blades-layout"),
        bind_group_layouts: &[Some(bind_group_layout)],
        immediate_size: 0,
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("relic-grass-blades-pipeline"),
        layout: Some(&pipeline_layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: formats.color,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleStrip,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None,
            polygon_mode: wgpu::PolygonMode::Fill,
            unclipped_depth: false,
            conservative: false,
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

impl GrassPass {
    /// Creates a new analytical Cubic-Bezier grass pass targeting `formats`.
    pub fn new(device: &wgpu::Device, formats: TargetFormats) -> Self {
        Self::with_hook(device, formats, None)
    }

    pub(crate) fn with_hook(
        device: &wgpu::Device,
        formats: TargetFormats,
        hook: Option<&ColorHookBinding>,
    ) -> Self {
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-grass-blades-bgl"),
            entries: &ColorHookBinding::with_layout_entry(
                hook,
                &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: wgpu::BufferSize::new(
                                std::mem::size_of::<GrassUniforms>() as u64,
                            ),
                        },
                        count: None,
                    },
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
                ],
            ),
        });

        let pipeline = create_pipeline(device, &bind_group_layout, formats, hook);
        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-grass-blades-uniforms"),
            size: std::mem::size_of::<GrassUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Self {
            hook: hook.cloned(),
            formats,
            bind_group_layout,
            pipeline,
            uniform_buf,
            bind_group: None,
            bind_group_shadow_gen: u64::MAX,
            blade_count: 0,
        }
    }

    /// Ensures the render pipeline matches `formats`.
    pub fn ensure_formats(&mut self, device: &wgpu::Device, formats: TargetFormats) {
        if self.formats != formats {
            self.formats = formats;
            self.pipeline =
                create_pipeline(device, &self.bind_group_layout, formats, self.hook.as_ref());
        }
    }

    /// Updates GPU uniforms and shadow bind group for the current frame.
    #[expect(
        clippy::too_many_arguments,
        reason = "grass prepare takes GPU device/queue, scene, config, camera, target formats, shadow atlas, shadow info, and HDR flag"
    )]
    pub(crate) fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        grass: &GrassFieldConfig,
        camera: &Camera,
        formats: TargetFormats,
        shadow_atlas: &ShadowAtlas,
        shadow_info: GrassShadowInfo,
        hdr_output: bool,
    ) {
        self.ensure_formats(device, formats);
        let cfg = grass.sanitized();
        if !cfg.active() {
            self.blade_count = 0;
            return;
        }

        let shadow_gen = shadow_atlas.atlas_generation();
        if self.bind_group.is_none() || self.bind_group_shadow_gen != shadow_gen {
            self.bind_group = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("relic-grass-blades-bg"),
                layout: &self.bind_group_layout,
                entries: &ColorHookBinding::with_entry(
                    self.hook.as_ref(),
                    &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: self.uniform_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(shadow_atlas.view()),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::Sampler(shadow_atlas.sampler()),
                        },
                    ],
                ),
            }));
            self.bind_group_shadow_gen = shadow_gen;
        }

        let grid_side = (cfg.blade_count as f64).sqrt().ceil().max(1.0) as u32;
        let sun = &scene.directional_light;
        let sun_dir = sun.direction.try_normalize().unwrap_or(Vec3::Y);
        let (hemi_sky, hemi_ground, hemi_int) = match &scene.hemisphere_light {
            Some(h) => (h.sky_color, h.ground_color, h.intensity),
            None => ([0.0; 3], [0.0; 3], 0.0),
        };
        let (fog_color, fog_near, fog_far) = match &scene.fog {
            Some(f) => (f.color, f.near, f.far),
            None => ([0.0; 3], 0.0, 0.0),
        };
        let atmo_active = if scene.atmosphere.is_some() { 1.0 } else { 0.0 };

        let mut interactor_pos_rad = [[0.0_f32; 4]; MAX_GRASS_INTERACTORS];
        let mut interactor_strengths = [0.0_f32; MAX_GRASS_INTERACTORS];
        let inter_count = (cfg.interactor_count as usize).min(MAX_GRASS_INTERACTORS);
        for i in 0..inter_count {
            let inter = cfg.interactors[i];
            interactor_pos_rad[i] = [
                inter.position[0],
                inter.position[1],
                inter.position[2],
                inter.radius,
            ];
            interactor_strengths[i] = inter.strength;
        }

        let uniforms = GrassUniforms {
            view_proj: camera.view_proj().to_cols_array_2d(),
            camera_pos_time: [camera.eye.x, camera.eye.y, camera.eye.z, scene.time],
            field_center_fade: [
                cfg.center[0],
                cfg.center[1],
                cfg.center[2],
                cfg.fade_distance,
            ],
            area_blade_dims: [
                cfg.area_size[0],
                cfg.area_size[1],
                cfg.blade_height,
                cfg.blade_width,
            ],
            wind_params: [
                cfg.wind_direction[0],
                cfg.wind_direction[1],
                cfg.wind_strength,
                cfg.wind_speed,
            ],
            scatter_meta: [cfg.blade_count, grid_side, cfg.seed, inter_count as u32],
            base_color_trans: [
                cfg.base_color[0],
                cfg.base_color[1],
                cfg.base_color[2],
                cfg.translucency,
            ],
            tip_color_pad: [cfg.tip_color[0], cfg.tip_color[1], cfg.tip_color[2], 0.0],
            sun_dir_intensity: [sun_dir.x, sun_dir.y, sun_dir.z, sun.intensity],
            sun_color_hdr: [
                sun.color[0],
                sun.color[1],
                sun.color[2],
                if hdr_output { 1.0 } else { 0.0 },
            ],
            ambient_color_int: [
                scene.ambient_light.color[0],
                scene.ambient_light.color[1],
                scene.ambient_light.color[2],
                scene.ambient_light.intensity,
            ],
            hemi_sky_int: [hemi_sky[0], hemi_sky[1], hemi_sky[2], hemi_int],
            hemi_ground_env: [
                hemi_ground[0],
                hemi_ground[1],
                hemi_ground[2],
                scene.environment_intensity,
            ],
            fog_color_near: [fog_color[0], fog_color[1], fog_color[2], fog_near],
            fog_far_shadow: [
                fog_far,
                atmo_active,
                shadow_info.slot_count as f32,
                shadow_info.atlas_size,
            ],
            interactor_pos_rad,
            interactor_strengths,
            csm_splits: shadow_info.csm_splits,
            shadow_slots: shadow_info.slots,
        };

        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));
        self.blade_count = cfg.blade_count;
    }

    /// Clears queued blades when no grass field is active for this frame.
    pub(crate) fn clear_frame(&mut self) {
        self.blade_count = 0;
    }

    /// Records the single instanced draw call for all active grass blades.
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>) {
        if self.blade_count == 0 {
            return;
        }
        let Some(bg) = &self.bind_group else {
            return;
        };
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, bg, &[]);
        pass.draw(0..GRASS_BLADE_VERTICES, 0..self.blade_count);
    }

    /// Number of draw calls recorded by this pass on the current frame (`0` or `1`).
    #[inline]
    pub fn draw_count(&self) -> u32 {
        u32::from(self.blade_count > 0)
    }

    /// Total number of triangles submitted on the current frame (`blade_count * 5`).
    #[inline]
    pub fn triangle_count(&self) -> u64 {
        u64::from(self.blade_count) * u64::from(GRASS_BLADE_TRIANGLES)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{GpuContext, OffscreenTarget, Renderer};
    use relic_core::{DirectionalLight, GrassInteractor, HemisphereLight};

    #[test]
    fn grass_uniforms_are_16_byte_aligned() {
        assert_eq!(std::mem::size_of::<GrassUniforms>() % 16, 0);
        assert_eq!(std::mem::size_of::<GrassUniforms>(), 704);
    }

    #[test]
    fn grass_pass_is_lazy_and_animates_wind_and_trampling() {
        let Ok(ctx) = GpuContext::headless() else {
            return;
        };
        let formats = TargetFormats::default();
        let target = OffscreenTarget::new(&ctx.device, 320, 180, formats);
        let mut renderer = Renderer::new(&ctx.device, formats);

        let camera = Camera::perspective(
            Vec3::new(0.0, 2.6, 7.5),
            Vec3::new(0.0, 0.35, 0.0),
            Vec3::Y,
            0.72,
            320.0 / 180.0,
            0.1,
            120.0,
        );

        // 1. Without a grass field, GrassPass stays lazily unallocated.
        let empty = Scene::new().with_background(0x182636);
        renderer.render(&ctx.device, &ctx.queue, &empty, &camera, &target);
        assert!(!renderer.has_grass_pass());

        // 2. With 20,000 blades, GrassPass allocates and renders visible sunlit blades.
        let mut scene = Scene::new()
            .with_background(0x182636)
            .with_directional_light(DirectionalLight::new(Vec3::new(0.6, 0.5, -0.6), 2.4))
            .with_hemisphere_light(HemisphereLight::new(0x9bc4f2, 0x3b4826, 0.55))
            .with_grass(
                GrassFieldConfig::new()
                    .with_area_size([16.0, 16.0])
                    .with_blade_count(20_000)
                    .with_blade_height(0.65)
                    .with_wind_strength(0.9),
            );
        scene.time = 0.0;
        renderer.render(&ctx.device, &ctx.queue, &scene, &camera, &target);
        assert!(renderer.has_grass_pass());
        assert_eq!(renderer.stats().draw_calls, 1);
        assert_eq!(renderer.stats().triangles, 100_000);
        let frame_t0 = target
            .read_rgba(&ctx.device, &ctx.queue)
            .unwrap_or_default();

        let green_pixels = frame_t0
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| px[1] > px[0] && px[1] > px[2])
            .count();
        assert!(
            green_pixels > 2_000,
            "expected lush green grass coverage, got only {green_pixels} green pixels"
        );

        // 3. Advancing time sways blades via wind gusts.
        scene.time = 2.0;
        renderer.render(&ctx.device, &ctx.queue, &scene, &camera, &target);
        let frame_t2 = target
            .read_rgba(&ctx.device, &ctx.queue)
            .unwrap_or_default();
        let wind_diff = frame_t0
            .iter()
            .zip(frame_t2.iter())
            .filter(|(a, b)| a.abs_diff(**b) > 8)
            .count();
        assert!(
            wind_diff > 500,
            "expected wind sway difference between t=0 and t=2, got {wind_diff} changed channels"
        );

        // 4. Adding a trampling sphere near the foreground visibly parts blades.
        if let Some(g) = scene.grass_mut() {
            g.set_interactors(&[GrassInteractor::new([0.0, 0.3, 1.5], 2.2, 1.2)]);
        }
        renderer.render(&ctx.device, &ctx.queue, &scene, &camera, &target);
        let frame_trampled = target
            .read_rgba(&ctx.device, &ctx.queue)
            .unwrap_or_default();
        let trample_diff = frame_t2
            .iter()
            .zip(frame_trampled.iter())
            .filter(|(a, b)| a.abs_diff(**b) > 8)
            .count();
        assert!(
            trample_diff > 400,
            "expected trampling sphere to part nearby blades, got {trample_diff} changed channels"
        );
    }

    #[test]
    fn grass_gpu_timings_2560x1440() {
        let Ok(gpu) = crate::GpuContext::headless_with(
            crate::GpuContextOptions::new().with_gpu_timings(true),
        ) else {
            return;
        };
        if !crate::timing::supports_gpu_timings(&gpu.device) {
            return;
        }
        let camera = Camera::perspective(
            Vec3::new(4.2, 3.2, 10.6),
            Vec3::new(0.0, 0.55, 0.0),
            Vec3::Y,
            0.72,
            2560.0 / 1440.0,
            0.1,
            200.0,
        );
        for &(blades, samples) in &[
            (50_000_u32, 1_u32),
            (50_000_u32, 4_u32),
            (65_000_u32, 1_u32),
        ] {
            let formats = TargetFormats {
                samples,
                ..TargetFormats::default()
            };
            let mut renderer = crate::Renderer::new(&gpu.device, formats);
            assert!(renderer.set_gpu_timings(&gpu.queue, true));
            let target = crate::OffscreenTarget::new(&gpu.device, 2560, 1440, formats);
            let scene = Scene::new()
                .with_background(0x3b4d63)
                .with_directional_light(DirectionalLight::new(
                    Vec3::new(-0.64, 0.30, -0.71).normalize(),
                    2.8,
                ))
                .with_hemisphere_light(HemisphereLight::new(0xa4c9f5, 0x3b3524, 0.52))
                .with_grass(
                    GrassFieldConfig::new()
                        .with_area_size([26.0, 26.0])
                        .with_blade_count(blades)
                        .with_blade_height(0.62)
                        .with_wind_strength(0.85)
                        .with_interactor(GrassInteractor::new([3.2, 0.25, 1.4], 2.0, 1.4)),
                );
            let mut times = Vec::new();
            for frame_idx in 0..32 {
                renderer.render(&gpu.device, &gpu.queue, &scene, &camera, &target);
                if gpu
                    .device
                    .poll(wgpu::PollType::wait_indefinitely())
                    .is_err()
                {
                    return;
                }
                if frame_idx >= 8
                    && let Some(t) = renderer.gpu_timings()
                    && let Some(ms) = t.pass_ms("scene")
                    && ms > 0.0
                {
                    times.push(ms);
                }
            }
            if !times.is_empty() {
                times.sort_by(|a, b| a.total_cmp(b));
                let med = times[times.len() / 2];
                let p90 = times[(times.len() * 9 / 10).min(times.len() - 1)];
                eprintln!(
                    "grass 2560x1440 (blades={blades}, msaa={samples}x, tris={}): median={med:.3} ms, p90={p90:.3} ms (n={})",
                    renderer.stats().triangles,
                    times.len(),
                );
            }
        }
    }
}
