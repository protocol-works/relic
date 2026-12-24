//! Opt-in GPU-instanced illuminated volumetric dust motes pass ([`DustMotesPass`]).
//!
//! Renders thousands of gently drifting airborne dust motes in a single instanced draw call
//! (`0` vertex buffers, `0` instance buffers, `0` storage buffers, `0` per-frame CPU scatter
//! uploads, `0` texture assets) compatible with `wgpu::Features::empty()` and
//! `wgpu::Limits::downlevel_defaults()`.
//!
//! When [`relic_core::Scene::dust_motes`] is `None` or disabled, [`crate::Renderer`] never creates
//! a [`DustMotesPass`] — compiling zero pipelines, allocating zero VRAM, and incurring `0.000 ms`
//! GPU time.

#[path = "dust_motes_wgsl.rs"]
mod wgsl;

use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use relic_core::{Camera, DustMotesConfig, Scene};

use crate::color_hook::ColorHookBinding;
use crate::context::TargetFormats;
use crate::depth_copy::SceneDepthCopy;
use crate::mesh::{GpuLight, SceneLighting};
use crate::shadow::{GpuShadowSlot, ShadowAtlas};
use crate::target::OffscreenTarget;

/// Number of vertices in one camera-facing dust mote billboard triangle strip (2 triangles).
pub const DUST_MOTE_VERTICES: u32 = 4;

/// Number of triangles per dust mote billboard (`DUST_MOTE_VERTICES - 2`).
pub const DUST_MOTE_TRIANGLES: u32 = 2;

/// Maximum number of spotlights evaluated for Mie forward-scatter and shadow modulation per frame.
pub const MAX_DUST_MOTE_SPOTS: usize = 4;

/// GPU uniform buffer for [`DustMotesPass`] (1152 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct DustMotesUniforms {
    /// Camera view-projection matrix.
    pub view_proj: [[f32; 4]; 4],
    /// `xyz` = camera world position, `w` = deterministic animation time in seconds.
    pub cam_pos_time: [f32; 4],
    /// `xyz` = camera right unit vector, `w` = projection matrix `z_axis.z`.
    pub cam_right_proj_zz: [f32; 4],
    /// `xyz` = camera up unit vector, `w` = projection matrix `w_axis.z`.
    pub cam_up_proj_wz: [f32; 4],
    /// `xyz` = camera forward unit vector, `w` = `1.0` for orthographic else `0.0`.
    pub cam_fwd_ortho: [f32; 4],
    /// `xyz` = world-space volume AABB minimum, `w` = mean mote radius in metres.
    pub bounds_min_size: [f32; 4],
    /// `xyz` = world-space volume AABB maximum, `w` = curl-like drift speed multiplier.
    pub bounds_max_drift: [f32; 4],
    /// `rgb` = linear mote tint, `w` = Mie-scatter glow intensity multiplier.
    pub tint_glow: [f32; 4],
    /// `x` = depth soft-fade distance (m), `y` = shadow floor (`0..=1`), `z` = HDR output flag,
    /// `w` = shadow atlas pixel size.
    pub fade_shadow_hdr: [f32; 4],
    /// `[count, seed, dir_shadow_count, spot_count]`.
    pub counts_seed: [u32; 4],
    /// `xyz` = normalized direction toward primary sun, `w` = sun intensity.
    pub sun_dir_intensity: [f32; 4],
    /// `rgb` = linear sun color, `w` = ambient intensity.
    pub sun_color_amb: [f32; 4],
    /// Cascaded shadow map view-space split distances.
    pub csm_splits: [f32; 4],
    /// Up to 4 directional CSM shadow-atlas slots.
    pub dir_shadow_slots: [GpuShadowSlot; 4],
    /// Up to 4 active spotlights for volumetric beam sparkle.
    pub spot_lights: [GpuLight; MAX_DUST_MOTE_SPOTS],
    /// Shadow-atlas slots corresponding 1:1 with `spot_lights`.
    pub spot_shadow_slots: [GpuShadowSlot; MAX_DUST_MOTE_SPOTS],
}

/// Extracted directional CSM + spotlight shadow metadata forwarded from [`crate::Renderer`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct DustMotesLightInfo {
    pub dir_slots: [GpuShadowSlot; 4],
    pub dir_slot_count: u32,
    pub csm_splits: [f32; 4],
    pub atlas_size: f32,
    pub spot_lights: [GpuLight; MAX_DUST_MOTE_SPOTS],
    pub spot_slots: [GpuShadowSlot; MAX_DUST_MOTE_SPOTS],
    pub spot_count: u32,
}

impl Default for DustMotesLightInfo {
    fn default() -> Self {
        Self {
            dir_slots: [GpuShadowSlot::default(); 4],
            dir_slot_count: 0,
            csm_splits: [0.0; 4],
            atlas_size: 1.0,
            spot_lights: [GpuLight::zeroed(); MAX_DUST_MOTE_SPOTS],
            spot_slots: [GpuShadowSlot::default(); MAX_DUST_MOTE_SPOTS],
            spot_count: 0,
        }
    }
}

impl DustMotesLightInfo {
    /// Extracts directional CSM shadow slots and up to [`MAX_DUST_MOTE_SPOTS`] spotlights from
    /// [`SceneLighting`].
    pub(crate) fn from_lighting(lighting: &SceneLighting) -> Self {
        let mut info = Self {
            csm_splits: lighting.csm_splits,
            atlas_size: lighting.shadow_atlas_size.max(1.0),
            ..Self::default()
        };
        let shadow_total = lighting.shadow_count as usize;
        let mut found_dir = false;
        let mut spot_idx = 0_usize;

        for light in &lighting.lights {
            let kind = light.pos_kind[3];
            if !found_dir && kind.abs() < 0.5 && light.spot_shadow[2] >= 0.0 && shadow_total > 0 {
                let first = light.spot_shadow[2].round() as usize;
                let count = (light.spot_shadow[0].round() as usize).clamp(1, 4);
                let avail = shadow_total.saturating_sub(first);
                let n = count.min(avail).min(4);
                info.dir_slots[..n].copy_from_slice(&lighting.shadows[first..(first + n)]);
                info.dir_slot_count = n as u32;
                found_dir = true;
            } else if (kind - 2.0).abs() < 0.5 && spot_idx < MAX_DUST_MOTE_SPOTS {
                let mut sp = *light;
                let slot_f = sp.spot_shadow[2];
                if slot_f >= 0.0 && (slot_f.round() as usize) < shadow_total {
                    let s = slot_f.round() as usize;
                    info.spot_slots[spot_idx] = lighting.shadows[s];
                    sp.spot_shadow[2] = spot_idx as f32;
                } else {
                    sp.spot_shadow[2] = -1.0;
                }
                info.spot_lights[spot_idx] = sp;
                spot_idx += 1;
            }
        }
        info.spot_count = spot_idx as u32;
        info
    }
}

/// GPU-instanced illuminated volumetric dust motes pass.
#[derive(Debug)]
pub struct DustMotesPass {
    hook: Option<ColorHookBinding>,
    formats: TargetFormats,
    bind_group_layout: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
    uniform_buf: wgpu::Buffer,
    depth_copy: SceneDepthCopy,
    depth_size: (u32, u32),
    bind_group: Option<wgpu::BindGroup>,
    bind_group_shadow_gen: u64,
    mote_count: u32,
}

fn create_pipeline(
    device: &wgpu::Device,
    bind_group_layout: &wgpu::BindGroupLayout,
    formats: TargetFormats,
    hook: Option<&ColorHookBinding>,
) -> wgpu::RenderPipeline {
    let shader = crate::shader_module::create(
        device,
        "relic-dust-motes-shader",
        wgsl::DUST_MOTES_WGSL,
        hook.map(|hook| hook.shader(0)),
        None,
    );
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("relic-dust-motes-layout"),
        bind_group_layouts: &[Some(bind_group_layout)],
        immediate_size: 0,
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("relic-dust-motes-pipeline"),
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
                blend: Some(wgpu::BlendState {
                    color: wgpu::BlendComponent {
                        src_factor: wgpu::BlendFactor::One,
                        dst_factor: wgpu::BlendFactor::One,
                        operation: wgpu::BlendOperation::Add,
                    },
                    alpha: wgpu::BlendComponent {
                        src_factor: wgpu::BlendFactor::Zero,
                        dst_factor: wgpu::BlendFactor::One,
                        operation: wgpu::BlendOperation::Add,
                    },
                }),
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
        // Smooth linear depth occlusion & soft-fade are evaluated in `fs_main` against the
        // single-sample scene depth copy so billboards never hard-clip against walls or floors.
        depth_stencil: Some(wgpu::DepthStencilState {
            format: formats.depth,
            depth_write_enabled: Some(false),
            depth_compare: Some(wgpu::CompareFunction::Always),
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

impl DustMotesPass {
    /// Creates a new illuminated volumetric dust motes pass targeting `formats`.
    pub fn new(device: &wgpu::Device, formats: TargetFormats) -> Self {
        Self::with_hook(device, formats, None)
    }

    pub(crate) fn with_hook(
        device: &wgpu::Device,
        formats: TargetFormats,
        hook: Option<&ColorHookBinding>,
    ) -> Self {
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-dust-motes-bgl"),
            entries: &ColorHookBinding::with_layout_entry(
                hook,
                &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: wgpu::BufferSize::new(std::mem::size_of::<
                                DustMotesUniforms,
                            >()
                                as u64),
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
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Depth,
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                        count: None,
                    },
                ],
            ),
        });

        let pipeline = create_pipeline(device, &bind_group_layout, formats, hook);
        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-dust-motes-uniforms"),
            size: std::mem::size_of::<DustMotesUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let depth_copy = SceneDepthCopy::new(device, formats.samples);

        Self {
            hook: hook.cloned(),
            formats,
            bind_group_layout,
            pipeline,
            uniform_buf,
            depth_copy,
            depth_size: (0, 0),
            bind_group: None,
            bind_group_shadow_gen: u64::MAX,
            mote_count: 0,
        }
    }

    /// Ensures the render pipeline and depth-copy sampler match `formats`.
    pub fn ensure_formats(&mut self, device: &wgpu::Device, formats: TargetFormats) {
        if self.formats != formats {
            self.formats = formats;
            self.pipeline =
                create_pipeline(device, &self.bind_group_layout, formats, self.hook.as_ref());
            if !self.depth_copy.reads(formats.samples) {
                self.depth_copy = SceneDepthCopy::new(device, formats.samples);
                self.depth_size = (0, 0);
                self.bind_group = None;
            }
        }
    }

    /// Captures the single-sample copy of `target`'s opaque depth buffer for soft-fade occlusion.
    pub(crate) fn capture_depth(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        target: &OffscreenTarget,
    ) {
        if self.mote_count > 0 {
            self.depth_copy.capture(device, encoder, target);
        }
    }

    /// Updates GPU uniforms and cached bind group for the current frame.
    #[expect(
        clippy::too_many_arguments,
        reason = "dust motes prepare takes GPU device/queue, scene, config, camera, target formats, target size, shadow atlas, light info, and HDR flag"
    )]
    pub(crate) fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        config: &DustMotesConfig,
        camera: &Camera,
        formats: TargetFormats,
        target_size: [u32; 2],
        shadow_atlas: &ShadowAtlas,
        light_info: DustMotesLightInfo,
        hdr_output: bool,
    ) {
        self.ensure_formats(device, formats);
        let cfg = config.sanitized();
        if !cfg.active() {
            self.mote_count = 0;
            return;
        }

        let size = (target_size[0].max(1), target_size[1].max(1));
        self.depth_copy.ensure_size(device, size.0, size.1);

        let shadow_gen = shadow_atlas.atlas_generation();
        if (self.bind_group.is_none()
            || self.bind_group_shadow_gen != shadow_gen
            || self.depth_size != size)
            && let Some(depth_view) = self.depth_copy.view()
        {
            self.bind_group = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("relic-dust-motes-bg"),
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
                            resource: wgpu::BindingResource::TextureView(depth_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::TextureView(shadow_atlas.view()),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::Sampler(shadow_atlas.sampler()),
                        },
                    ],
                ),
            }));
            self.bind_group_shadow_gen = shadow_gen;
            self.depth_size = size;
        }

        let view = camera.view_matrix();
        let proj = camera.proj_matrix();
        let view_proj = (proj * view).to_cols_array_2d();
        // Extract camera right/up/forward basis vectors directly from the view matrix rows.
        let cam_right =
            Vec3::new(view.x_axis.x, view.y_axis.x, view.z_axis.x).normalize_or(Vec3::X);
        let cam_up = Vec3::new(view.x_axis.y, view.y_axis.y, view.z_axis.y).normalize_or(Vec3::Y);
        let cam_fwd =
            Vec3::new(-view.x_axis.z, -view.y_axis.z, -view.z_axis.z).normalize_or(Vec3::NEG_Z);
        let is_ortho = if (proj.w_axis.w - 1.0).abs() < 1e-4 {
            1.0
        } else {
            0.0
        };

        let sun = &scene.directional_light;
        let sun_dir = sun.direction.normalize_or(Vec3::Y);

        let uniforms = DustMotesUniforms {
            view_proj,
            cam_pos_time: [camera.eye.x, camera.eye.y, camera.eye.z, cfg.time],
            cam_right_proj_zz: [cam_right.x, cam_right.y, cam_right.z, proj.z_axis.z],
            cam_up_proj_wz: [cam_up.x, cam_up.y, cam_up.z, proj.w_axis.z],
            cam_fwd_ortho: [cam_fwd.x, cam_fwd.y, cam_fwd.z, is_ortho],
            bounds_min_size: [
                cfg.bounds_min[0],
                cfg.bounds_min[1],
                cfg.bounds_min[2],
                cfg.mote_size,
            ],
            bounds_max_drift: [
                cfg.bounds_max[0],
                cfg.bounds_max[1],
                cfg.bounds_max[2],
                cfg.drift_speed,
            ],
            tint_glow: [cfg.tint[0], cfg.tint[1], cfg.tint[2], cfg.glow_intensity],
            fade_shadow_hdr: [
                cfg.soft_fade_distance,
                cfg.shadow_floor,
                if hdr_output { 1.0 } else { 0.0 },
                light_info.atlas_size,
            ],
            counts_seed: [
                cfg.count,
                cfg.seed,
                light_info.dir_slot_count,
                light_info.spot_count,
            ],
            sun_dir_intensity: [sun_dir.x, sun_dir.y, sun_dir.z, sun.intensity.max(0.0)],
            sun_color_amb: [
                sun.color[0],
                sun.color[1],
                sun.color[2],
                scene.ambient_light.intensity.max(0.0),
            ],
            csm_splits: light_info.csm_splits,
            dir_shadow_slots: light_info.dir_slots,
            spot_lights: light_info.spot_lights,
            spot_shadow_slots: light_info.spot_slots,
        };

        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));
        self.mote_count = cfg.count;
    }

    /// Clears the prepared draw count when no dust motes are active this frame.
    pub(crate) fn clear_frame(&mut self) {
        self.mote_count = 0;
    }

    /// Whether dust motes are prepared to draw this frame.
    #[inline]
    pub(crate) fn has_draws(&self) -> bool {
        self.mote_count > 0
    }

    /// Number of draw calls recorded by this pass in the current frame (`0` or `1`).
    #[inline]
    pub fn draw_count(&self) -> u32 {
        u32::from(self.mote_count > 0)
    }

    /// Total number of billboard triangles recorded by this pass in the current frame.
    #[inline]
    pub fn triangle_count(&self) -> u64 {
        u64::from(self.mote_count) * u64::from(DUST_MOTE_TRIANGLES)
    }

    /// Records the single zero-buffer instanced dust-motes draw call into `pass`.
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>) {
        if self.mote_count == 0 {
            return;
        }
        let Some(bg) = &self.bind_group else {
            return;
        };
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, bg, &[]);
        pass.draw(0..DUST_MOTE_VERTICES, 0..self.mote_count);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{GpuContext, OffscreenTarget, RenderError, Renderer};
    use relic_core::{BoxGeometry, DirectionalLight, Mesh, PerspectiveCamera, StandardMaterial};

    #[test]
    fn dust_motes_uniforms_layout_is_16_byte_aligned() {
        let size = std::mem::size_of::<DustMotesUniforms>();
        assert_eq!(size % 16, 0, "uniform buffer must be 16-byte aligned");
        assert_eq!(size, 1152);
    }

    #[test]
    fn dust_motes_pass_is_lazy_animates_and_respects_depth_occlusion() -> Result<(), RenderError> {
        let gpu = match GpuContext::headless() {
            Ok(g) => g,
            Err(RenderError::NoAdapter(_)) => return Ok(()),
            Err(e) => return Err(e),
        };
        let target = OffscreenTarget::new(&gpu.device, 160, 120, TargetFormats::default());
        let mut renderer = Renderer::new(&gpu.device, target.formats());

        let camera = PerspectiveCamera::new(0.75, target.aspect(), 0.1, 50.0)
            .look_at(Vec3::new(0.0, 2.0, 6.0), Vec3::new(0.0, 2.0, 0.0));

        // 1. Disabled / absent: zero lazy allocation, zero draw calls.
        let mut base_scene = Scene::new()
            .with_background(0x040508)
            .with_directional_light(
                DirectionalLight::new(Vec3::new(-0.4, 0.85, 0.3), 3.0)
                    .with_color_hex(0xfff0d0)
                    .with_cast_shadow(true),
            );
        base_scene.set_dust_motes(Some(DustMotesConfig::disabled()));
        renderer.render(&gpu.device, &gpu.queue, &base_scene, &camera, &target);
        assert!(
            !renderer.has_dust_motes_pass(),
            "disabled dust motes must not lazily allocate GPU pipelines"
        );
        let rgba_off = target.read_rgba(&gpu.device, &gpu.queue)?;

        // 2. Enabled at t = 0.0: motes brighten pixels and allocate lazily.
        let mut scene_t0 = base_scene.clone();
        scene_t0.set_dust_motes(Some(
            DustMotesConfig::new()
                .with_bounds([-4.0, 0.2, -3.0], [4.0, 4.2, 3.0])
                .with_count(3_000)
                .with_mote_size(0.06)
                .with_drift_speed(0.8)
                .with_glow_intensity(2.2)
                .with_time(0.0),
        ));
        renderer.render(&gpu.device, &gpu.queue, &scene_t0, &camera, &target);
        assert!(renderer.has_dust_motes_pass());
        let rgba_t0 = target.read_rgba(&gpu.device, &gpu.queue)?;

        let diff_off_t0: u64 = rgba_off
            .as_chunks::<4>()
            .0
            .iter()
            .zip(rgba_t0.as_chunks::<4>().0.iter())
            .map(|(a, b)| {
                u64::from(a[0].abs_diff(b[0]))
                    + u64::from(a[1].abs_diff(b[1]))
                    + u64::from(a[2].abs_diff(b[2]))
            })
            .sum();
        assert!(
            diff_off_t0 > 2_000,
            "enabled dust motes must visibly illuminate the frame (diff={diff_off_t0})"
        );

        // 3. Enabled at t = 2.5: deterministic curl drift moves motes.
        let mut scene_t2 = scene_t0.clone();
        if let Some(cfg) = scene_t2.dust_motes_mut() {
            cfg.time = 2.5;
        }
        renderer.render(&gpu.device, &gpu.queue, &scene_t2, &camera, &target);
        let rgba_t2 = target.read_rgba(&gpu.device, &gpu.queue)?;

        let diff_motion: u64 = rgba_t0
            .as_chunks::<4>()
            .0
            .iter()
            .zip(rgba_t2.as_chunks::<4>().0.iter())
            .map(|(a, b)| {
                u64::from(a[0].abs_diff(b[0]))
                    + u64::from(a[1].abs_diff(b[1]))
                    + u64::from(a[2].abs_diff(b[2]))
            })
            .sum();
        assert!(
            diff_motion > 1_000,
            "advancing time must visibly drift dust motes (diff={diff_motion})"
        );

        // 4. Depth occlusion: an opaque wall placed in front of the mote volume must completely
        //    occlude motes behind it via the depth buffer (zero leakage vs wall-without-motes).
        let wall = Mesh::new(
            BoxGeometry::new(14.0, 10.0, 0.4),
            StandardMaterial::default()
                .with_color_hex(0x101216)
                .with_roughness(1.0),
        )
        .with_xyz(0.0, 2.0, 4.2);

        let mut occluded_without = base_scene;
        occluded_without.add_mesh(wall.clone());
        renderer.render(&gpu.device, &gpu.queue, &occluded_without, &camera, &target);
        let rgba_wall_only = target.read_rgba(&gpu.device, &gpu.queue)?;

        let mut occluded_with = scene_t0;
        occluded_with.add_mesh(wall);
        renderer.render(&gpu.device, &gpu.queue, &occluded_with, &camera, &target);
        let rgba_wall_motes = target.read_rgba(&gpu.device, &gpu.queue)?;

        let diff_behind_wall: u64 = rgba_wall_only
            .as_chunks::<4>()
            .0
            .iter()
            .zip(rgba_wall_motes.as_chunks::<4>().0.iter())
            .map(|(a, b)| {
                u64::from(a[0].abs_diff(b[0]))
                    + u64::from(a[1].abs_diff(b[1]))
                    + u64::from(a[2].abs_diff(b[2]))
            })
            .sum();
        assert_eq!(
            diff_behind_wall, 0,
            "opaque wall in front of mote volume must completely occlude motes via depth buffer \
             (diff={diff_behind_wall})"
        );

        Ok(())
    }
}
