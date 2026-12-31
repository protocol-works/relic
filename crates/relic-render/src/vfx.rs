//! Hardware-instanced VFX particle & billboard pass ([`VfxPass`], [`VfxInstance`],
//! [`VfxUniforms`]).
//!
//! Renders camera-facing and velocity-stretched billboards with smooth flipbook frame cross-fading,
//! soft depth-fade against the resolved scene `Depth32Float` buffer, directional + hemisphere
//! volumetric smoke wrap lighting with Beer-Lambert backlighting, and `Alpha` / `Additive` /
//! `Premultiplied` hardware blending — requiring only [`wgpu::Features::empty()`] and portable
//! WGSL across Metal, Vulkan, DX12, and WebGPU.

#[path = "vfx_wgsl.rs"]
mod wgsl;

use std::ops::Range;

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use relic_core::{
    Camera, FlipbookAtlas, Fog, Scene, VfxAlignment, VfxBlendMode, VfxConfig, VfxParticle,
};
use wgpu::util::DeviceExt;

use crate::color_hook::ColorHookBinding;
use crate::context::{DEPTH_FORMAT, TargetFormats, color_target, uniform_entry};

const ADDITIVE_BLENDING: wgpu::BlendState = wgpu::BlendState {
    color: wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::SrcAlpha,
        dst_factor: wgpu::BlendFactor::One,
        operation: wgpu::BlendOperation::Add,
    },
    alpha: wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::One,
        dst_factor: wgpu::BlendFactor::One,
        operation: wgpu::BlendOperation::Add,
    },
};

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct QuadVertex {
    quad: [f32; 2],
    uv: [f32; 2],
}

const QUAD_VERTICES: [QuadVertex; 4] = [
    QuadVertex {
        quad: [-0.5, -0.5],
        uv: [0.0, 1.0],
    },
    QuadVertex {
        quad: [0.5, -0.5],
        uv: [1.0, 1.0],
    },
    QuadVertex {
        quad: [0.5, 0.5],
        uv: [1.0, 0.0],
    },
    QuadVertex {
        quad: [-0.5, 0.5],
        uv: [0.0, 0.0],
    },
];

const QUAD_INDICES: [u16; 6] = [0, 1, 2, 0, 2, 3];

const QUAD_ATTRS: [wgpu::VertexAttribute; 2] =
    wgpu::vertex_attr_array![0 => Float32x2, 1 => Float32x2];

const VFX_INSTANCE_ATTRS: [wgpu::VertexAttribute; 7] = wgpu::vertex_attr_array![
    2 => Float32x4,
    3 => Float32x4,
    4 => Float32x4,
    5 => Float32x4,
    6 => Float32x4,
    7 => Float32x4,
    8 => Float32x4
];

/// One hardware-instanced VFX particle draw record (112 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct VfxInstance {
    /// `xyz` = world-space center position, `w` = base billboard width in metres.
    pub pos_width: [f32; 4],
    /// `xyz` = `world_velocity * velocity_stretch`, `w` = base billboard height in metres.
    pub vel_height: [f32; 4],
    /// **Linear** RGBA color and opacity (`rgb` includes emissive boost).
    pub color: [f32; 4],
    /// Flipbook UV sub-rectangle `[u0, v0, u1, v1]` for frame `floor(f)`.
    pub uv_rect_a: [f32; 4],
    /// Flipbook UV sub-rectangle `[u0, v0, u1, v1]` for frame `ceil(f)`.
    pub uv_rect_b: [f32; 4],
    /// `[frame_blend, rotation_rad, max_stretch, soft_fade_distance]` (`max_stretch <= 1.0` selects
    /// camera-facing mode; `> 1.0` selects velocity-stretched mode).
    pub params: [f32; 4],
    /// `[lit_factor, backlighting, procedural_shape, fog_weight]`.
    pub lighting: [f32; 4],
}

impl VfxInstance {
    /// Packs a simulated [`VfxParticle`] and [`VfxConfig`] into a GPU [`VfxInstance`], applying
    /// `node_world` when `apply_node_transform` is `true`.
    pub fn from_particle(
        particle: &VfxParticle,
        config: &VfxConfig,
        node_world: Mat4,
        node_scale: f32,
        apply_node_transform: bool,
    ) -> Self {
        let (pos, vel) = if apply_node_transform && node_world != Mat4::IDENTITY {
            (
                node_world.transform_point3(particle.position),
                node_world.transform_vector3(particle.velocity),
            )
        } else {
            (particle.position, particle.velocity)
        };
        let base_h = (particle.size * node_scale).max(0.0);
        let base_w = base_h * config.aspect_ratio.max(0.01);

        let (scaled_vel, max_stretch) = match config.alignment {
            VfxAlignment::CameraFacing => (Vec3::ZERO, 0.0),
            VfxAlignment::VelocityStretched => (
                vel * config.velocity_stretch.max(0.0),
                config.max_velocity_stretch.max(1.001),
            ),
        };

        let boost = config.emissive_boost.max(0.0);
        let color = [
            particle.color[0] * boost,
            particle.color[1] * boost,
            particle.color[2] * boost,
            particle.color[3].clamp(0.0, 1.0),
        ];

        let (uv_a, uv_b, blend) = if config.texture.is_some() {
            let (fa, fb, t) = config.flipbook.frame_pair(particle.frame);
            (
                config.flipbook.frame_uv_rect(fa),
                config.flipbook.frame_uv_rect(fb),
                t,
            )
        } else {
            ([0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 1.0, 1.0], 0.0)
        };

        Self {
            pos_width: [pos.x, pos.y, pos.z, base_w],
            vel_height: [scaled_vel.x, scaled_vel.y, scaled_vel.z, base_h],
            color,
            uv_rect_a: uv_a,
            uv_rect_b: uv_b,
            params: [
                blend,
                particle.rotation,
                max_stretch,
                config.soft_fade_distance.max(0.0),
            ],
            lighting: [
                config.lit_factor.clamp(0.0, 1.0),
                config.backlighting.max(0.0),
                if config.texture.is_some() { 0.0 } else { 1.0 },
                config.fog_weight.clamp(0.0, 1.0),
            ],
        }
    }

    /// Convenience builder for a standalone textured flipbook billboard instance.
    pub fn flipbook_billboard(
        center: Vec3,
        size: f32,
        color: [f32; 4],
        atlas: FlipbookAtlas,
        frame: f32,
        soft_fade_distance: f32,
    ) -> Self {
        let (fa, fb, blend) = atlas.frame_pair(frame);
        let s = size.max(0.0);
        Self {
            pos_width: [center.x, center.y, center.z, s],
            vel_height: [0.0, 0.0, 0.0, s],
            color,
            uv_rect_a: atlas.frame_uv_rect(fa),
            uv_rect_b: atlas.frame_uv_rect(fb),
            params: [blend, 0.0, 0.0, soft_fade_distance.max(0.0)],
            lighting: [0.0, 0.0, 0.0, 1.0],
        }
    }

    /// World-space particle center position.
    #[inline]
    pub fn position(&self) -> Vec3 {
        Vec3::new(self.pos_width[0], self.pos_width[1], self.pos_width[2])
    }

    /// Soft depth-fade ramp distance in metres (`0.0` when disabled).
    #[inline]
    pub const fn soft_fade_distance(&self) -> f32 {
        self.params[3]
    }
}

/// Frame camera, depth-linearization, directional + hemisphere lighting, and fog uniform block for
/// [`VfxPass`] (240 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct VfxUniforms {
    /// Camera world → clip matrix.
    pub view_proj: [[f32; 4]; 4],
    /// `xyz` = camera eye world position, `w` = `1.0` for HDR target else `0.0`.
    pub camera_pos_hdr: [f32; 4],
    /// `xyz` = camera right unit vector, `w` = projection matrix `z_axis.z`.
    pub cam_right_proj_zz: [f32; 4],
    /// `xyz` = camera up unit vector, `w` = projection matrix `w_axis.z`.
    pub cam_up_proj_wz: [f32; 4],
    /// `xyz` = camera forward unit vector, `w` = `1.0` for orthographic else `0.0`.
    pub cam_fwd_ortho: [f32; 4],
    /// `xyz` = unit direction toward primary directional light, `w` = light intensity.
    pub sun_dir_intensity: [f32; 4],
    /// `rgb` = linear directional light color, `w` = direct LDR exposure multiplier.
    pub sun_color_exposure: [f32; 4],
    /// `rgb` = upper hemisphere + ambient linear radiance.
    pub hemi_sky: [f32; 4],
    /// `rgb` = lower hemisphere + ambient linear radiance.
    pub hemi_ground: [f32; 4],
    /// `xyz` = unit hemisphere sky-pole axis.
    pub hemi_up: [f32; 4],
    /// `rgb` = linear distance fog color.
    pub fog_color: [f32; 4],
    /// `[fog_near, fog_range, 0.0, 0.0]`.
    pub fog_params: [f32; 4],
}

impl VfxUniforms {
    /// Builds [`VfxUniforms`] from `scene` lighting/fog and `camera`.
    pub fn from_scene(
        scene: &Scene,
        camera: &Camera,
        hdr_output: bool,
        direct_exposure: f32,
    ) -> Self {
        let mut u = Self::from_camera_and_fog(camera, scene.fog, hdr_output, direct_exposure);
        let sun = &scene.directional_light;
        let sun_dir = sun.direction.normalize_or(Vec3::Y);
        u.sun_dir_intensity = [sun_dir.x, sun_dir.y, sun_dir.z, sun.intensity.max(0.0)];
        u.sun_color_exposure = [
            sun.color[0].max(0.0),
            sun.color[1].max(0.0),
            sun.color[2].max(0.0),
            direct_exposure.max(0.0),
        ];

        let amb = scene.ambient_light;
        let amb_i = amb.intensity.max(0.0);
        let mut sky = [
            amb.color[0].max(0.0) * amb_i,
            amb.color[1].max(0.0) * amb_i,
            amb.color[2].max(0.0) * amb_i,
        ];
        let mut ground = sky;
        let mut up = Vec3::Y;
        if let Some(hemi) = scene.hemisphere_light {
            let hi = hemi.intensity.max(0.0);
            for i in 0..3 {
                sky[i] += hemi.sky_color[i].max(0.0) * hi;
                ground[i] += hemi.ground_color[i].max(0.0) * hi;
            }
            up = hemi.up.normalize_or(Vec3::Y);
        }
        u.hemi_sky = [sky[0], sky[1], sky[2], 0.0];
        u.hemi_ground = [ground[0], ground[1], ground[2], 0.0];
        u.hemi_up = [up.x, up.y, up.z, 0.0];
        u
    }

    /// Builds [`VfxUniforms`] from `camera` and optional `fog` with neutral unit ambient light.
    pub fn from_camera_and_fog(
        camera: &Camera,
        fog: Option<Fog>,
        hdr_output: bool,
        direct_exposure: f32,
    ) -> Self {
        let view = camera.view_matrix();
        let proj = camera.proj_matrix();
        let right = Vec3::new(view.x_axis.x, view.y_axis.x, view.z_axis.x).normalize_or(Vec3::X);
        let up = Vec3::new(view.x_axis.y, view.y_axis.y, view.z_axis.y).normalize_or(Vec3::Y);
        let fwd =
            Vec3::new(-view.x_axis.z, -view.y_axis.z, -view.z_axis.z).normalize_or(Vec3::NEG_Z);
        let is_ortho = if (proj.w_axis.w - 1.0).abs() < 1e-4 {
            1.0
        } else {
            0.0
        };
        let (fog_rgb, fog_near, fog_range) = match fog {
            Some(f) => (f.color, f.near, (f.far - f.near).max(0.0)),
            None => ([0.0; 3], 0.0, 0.0),
        };
        Self {
            view_proj: (proj * view).to_cols_array_2d(),
            camera_pos_hdr: [
                camera.eye.x,
                camera.eye.y,
                camera.eye.z,
                if hdr_output { 1.0 } else { 0.0 },
            ],
            cam_right_proj_zz: [right.x, right.y, right.z, proj.z_axis.z],
            cam_up_proj_wz: [up.x, up.y, up.z, proj.w_axis.z],
            cam_fwd_ortho: [fwd.x, fwd.y, fwd.z, is_ortho],
            sun_dir_intensity: [0.0, 1.0, 0.0, 1.0],
            sun_color_exposure: [1.0, 1.0, 1.0, direct_exposure.max(0.0)],
            hemi_sky: [0.25, 0.25, 0.25, 0.0],
            hemi_ground: [0.1, 0.1, 0.1, 0.0],
            hemi_up: [0.0, 1.0, 0.0, 0.0],
            fog_color: [fog_rgb[0], fog_rgb[1], fog_rgb[2], 1.0],
            fog_params: [fog_near, fog_range, 0.0, 0.0],
        }
    }
}

/// Hardware-instanced VFX particle pass supporting flipbook cross-fading, velocity-stretched
/// billboards, soft depth-fade, directional + hemisphere smoke lighting, and `ColorHook`.
#[derive(Debug)]
pub struct VfxPass {
    formats: TargetFormats,
    hook: Option<ColorHookBinding>,
    uniform_bgl: wgpu::BindGroupLayout,
    texture_bgl: wgpu::BindGroupLayout,
    /// Indexed by [`blend_index`]: `[Alpha, Additive, Premultiplied]`.
    pipelines: [wgpu::RenderPipeline; 3],
    vertex_buf: wgpu::Buffer,
    index_buf: wgpu::Buffer,
    instance_buf: wgpu::Buffer,
    uniform_buf: wgpu::Buffer,
    dummy_depth_tex: wgpu::Texture,
    dummy_depth_view: wgpu::TextureView,
    dummy_depth_cleared: bool,
    bound_depth: Option<(wgpu::TextureView, wgpu::BindGroup)>,
    default_sampler: wgpu::Sampler,
    white_texture: wgpu::Texture,
    white_bg: wgpu::BindGroup,
    white_initialized: bool,
    capacity: usize,
    count: u32,
}

#[inline]
const fn blend_index(mode: VfxBlendMode) -> usize {
    match mode {
        VfxBlendMode::Alpha => 0,
        VfxBlendMode::Additive => 1,
        VfxBlendMode::Premultiplied => 2,
    }
}

fn build_uniform_bgl(
    device: &wgpu::Device,
    hook: Option<&ColorHookBinding>,
) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("relic-vfx-uniform-bgl"),
        entries: &ColorHookBinding::with_layout_entry(
            hook,
            &[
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
            ],
        ),
    })
}

fn build_pipelines(
    device: &wgpu::Device,
    formats: TargetFormats,
    uniform_bgl: &wgpu::BindGroupLayout,
    texture_bgl: &wgpu::BindGroupLayout,
    hook: Option<&ColorHookBinding>,
) -> [wgpu::RenderPipeline; 3] {
    let shader = crate::shader_module::create(
        device,
        "relic-vfx-shader",
        wgsl::VFX_WGSL,
        hook.map(|h| h.shader(0)),
        None,
    );
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("relic-vfx-pl"),
        bind_group_layouts: &[Some(uniform_bgl), Some(texture_bgl)],
        immediate_size: 0,
    });
    let buffers = [
        Some(wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<QuadVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &QUAD_ATTRS,
        }),
        Some(wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<VfxInstance>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &VFX_INSTANCE_ATTRS,
        }),
    ];

    let make = |entry: &str, blend: wgpu::BlendState| {
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("relic-vfx-pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &buffers,
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                targets: &color_target(formats.color, Some(blend)),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: formats.depth_state(false, wgpu::CompareFunction::LessEqual),
            multisample: formats.multisample(),
            multiview_mask: None,
            cache: None,
        })
    };

    [
        make("fs_alpha", wgpu::BlendState::ALPHA_BLENDING),
        make("fs_additive", ADDITIVE_BLENDING),
        make(
            "fs_premultiplied",
            wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING,
        ),
    ]
}

impl VfxPass {
    /// Creates a hardware-instanced VFX pass for `formats` with initial capacity for `capacity`
    /// particle instances.
    pub fn new(device: &wgpu::Device, formats: TargetFormats, capacity: usize) -> Self {
        Self::with_hook(device, formats, capacity, None)
    }

    pub(crate) fn with_hook(
        device: &wgpu::Device,
        formats: TargetFormats,
        capacity: usize,
        hook: Option<&ColorHookBinding>,
    ) -> Self {
        let uniform_bgl = build_uniform_bgl(device, hook);
        let texture_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-vfx-texture-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let pipelines = build_pipelines(device, formats, &uniform_bgl, &texture_bgl, hook);

        let vertex_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-vfx-quad-vb"),
            contents: bytemuck::cast_slice(&QUAD_VERTICES),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let index_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-vfx-quad-ib"),
            contents: bytemuck::cast_slice(&QUAD_INDICES),
            usage: wgpu::BufferUsages::INDEX,
        });
        let capacity = capacity.max(1);
        let instance_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-vfx-instances"),
            size: (capacity * std::mem::size_of::<VfxInstance>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-vfx-uniforms"),
            contents: bytemuck::bytes_of(&VfxUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let dummy_depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("relic-vfx-dummy-depth-1x1"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let dummy_depth_view = dummy_depth_tex.create_view(&Default::default());

        let default_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("relic-vfx-default-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let white_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("relic-vfx-white-1x1"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let white_view = white_texture.create_view(&Default::default());
        let white_bg = create_texture_bg(device, &texture_bgl, &white_view, &default_sampler);

        Self {
            formats,
            hook: hook.cloned(),
            uniform_bgl,
            texture_bgl,
            pipelines,
            vertex_buf,
            index_buf,
            instance_buf,
            uniform_buf,
            dummy_depth_tex,
            dummy_depth_view,
            dummy_depth_cleared: false,
            bound_depth: None,
            default_sampler,
            white_texture,
            white_bg,
            white_initialized: false,
            capacity,
            count: 0,
        }
    }

    /// Target formats this pass is currently compiled for.
    #[inline]
    pub const fn formats(&self) -> TargetFormats {
        self.formats
    }

    /// Current GPU instance buffer capacity.
    #[inline]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    /// Number of particle instances uploaded in the most recent upload call.
    #[inline]
    pub const fn count(&self) -> u32 {
        self.count
    }

    /// Default linear clamp-to-edge sampler for [`Self::bind_texture`].
    #[inline]
    pub const fn default_sampler(&self) -> &wgpu::Sampler {
        &self.default_sampler
    }

    /// Built-in `1 × 1` white fallback `@group(1)` texture bind group.
    #[inline]
    pub const fn white_bind_group(&self) -> &wgpu::BindGroup {
        &self.white_bg
    }

    /// Creates a `@group(1)` bind group for a sprite or flipbook texture.
    pub fn bind_texture(
        &self,
        device: &wgpu::Device,
        view: &wgpu::TextureView,
        sampler: &wgpu::Sampler,
    ) -> wgpu::BindGroup {
        create_texture_bg(device, &self.texture_bgl, view, sampler)
    }

    /// Rebuilds pipelines in place if `formats` changed.
    pub fn ensure_formats(&mut self, device: &wgpu::Device, formats: TargetFormats) {
        if self.formats != formats {
            self.formats = formats;
            self.pipelines = build_pipelines(
                device,
                formats,
                &self.uniform_bgl,
                &self.texture_bgl,
                self.hook.as_ref(),
            );
        }
    }

    /// Installs, replaces, or clears the [`ColorHookBinding`] for caller-drawn usage.
    pub fn set_color_hook(&mut self, device: &wgpu::Device, hook: Option<&ColorHookBinding>) {
        let same = match (&self.hook, hook) {
            (None, None) => true,
            (Some(a), Some(b)) => a.hook() == b.hook(),
            _ => false,
        };
        self.hook = hook.cloned();
        self.bound_depth = None;
        if !same {
            self.uniform_bgl = build_uniform_bgl(device, hook);
            self.pipelines = build_pipelines(
                device,
                self.formats,
                &self.uniform_bgl,
                &self.texture_bgl,
                hook,
            );
        }
    }

    /// Grows the GPU instance buffer (rounding up to the next power of two) when `needed`
    /// exceeds [`Self::capacity`].
    pub fn ensure_capacity(&mut self, device: &wgpu::Device, needed: usize) {
        if needed <= self.capacity {
            return;
        }
        let new_cap = needed.next_power_of_two().max(1);
        self.instance_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-vfx-instances"),
            size: (new_cap * std::mem::size_of::<VfxInstance>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.capacity = new_cap;
    }

    /// Uploads frame uniforms and particle `instances`, binding `scene_depth_view` (`None` binds a
    /// `1 × 1` `1.0`-cleared fallback depth texture). Returns the uploaded instance count.
    pub fn upload(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        uniforms: &VfxUniforms,
        instances: &[VfxInstance],
        scene_depth_view: Option<&wgpu::TextureView>,
    ) -> u32 {
        let mut uploader = crate::upload::BufferUploader::from_queue(queue);
        self.upload_with(device, &mut uploader, uniforms, instances, scene_depth_view)
    }

    pub(crate) fn upload_with(
        &mut self,
        device: &wgpu::Device,
        uploader: &mut crate::upload::BufferUploader<'_>,
        uniforms: &VfxUniforms,
        instances: &[VfxInstance],
        scene_depth_view: Option<&wgpu::TextureView>,
    ) -> u32 {
        if !self.white_initialized {
            write_white_pixel(uploader.queue(), &self.white_texture);
            self.white_initialized = true;
        }
        if scene_depth_view.is_none() && !self.dummy_depth_cleared {
            clear_dummy_depth_to_one(device, uploader.queue(), &self.dummy_depth_view);
            self.dummy_depth_cleared = true;
            let _ = &self.dummy_depth_tex;
        }

        let depth_view = scene_depth_view.unwrap_or(&self.dummy_depth_view);
        if !self
            .bound_depth
            .as_ref()
            .is_some_and(|(v, _)| v == depth_view)
        {
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("relic-vfx-uniform-bg"),
                layout: &self.uniform_bgl,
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
                    ],
                ),
            });
            self.bound_depth = Some((depth_view.clone(), bg));
        }

        uploader.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(uniforms));
        let n = instances.len().min(self.capacity);
        if n > 0 {
            uploader.write_buffer(&self.instance_buf, 0, bytemuck::cast_slice(&instances[..n]));
        }
        self.count = n as u32;
        self.count
    }

    /// Records a sub-range of uploaded particle instances with `blend_mode` and optional custom
    /// `@group(1)` `texture_bg` (`None` binds the `1 × 1` white fallback texture).
    pub fn draw_range(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        range: Range<u32>,
        texture_bg: Option<&wgpu::BindGroup>,
        blend_mode: VfxBlendMode,
    ) {
        let start = range.start.min(self.count);
        let end = range.end.min(self.count);
        if start >= end {
            return;
        }
        let Some((_, uniform_bg)) = &self.bound_depth else {
            return;
        };
        let pipeline = &self.pipelines[blend_index(blend_mode)];
        let tex_bg = texture_bg.unwrap_or(&self.white_bg);
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, uniform_bg, &[]);
        pass.set_bind_group(1, tex_bg, &[]);
        pass.set_vertex_buffer(0, self.vertex_buf.slice(..));
        pass.set_vertex_buffer(1, self.instance_buf.slice(..));
        pass.set_index_buffer(self.index_buf.slice(..), wgpu::IndexFormat::Uint16);
        pass.draw_indexed(0..6, 0, start..end);
    }
}

/// Returns WGSL sources for `wgsl_cross_backend_tests` (MSL + SPIR-V + HLSL).
#[cfg(test)]
pub(crate) fn cross_backend_wgsl_sources() -> [(&'static str, &'static str); 1] {
    [("vfx/billboard_soft_lit", wgsl::VFX_WGSL)]
}

fn create_texture_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    view: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("relic-vfx-texture-bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(view),
            },
        ],
    })
}

fn write_white_pixel(queue: &wgpu::Queue, texture: &wgpu::Texture) {
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &[255_u8, 255, 255, 255],
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(4),
            rows_per_image: Some(1),
        },
        wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
    );
}

fn clear_dummy_depth_to_one(device: &wgpu::Device, queue: &wgpu::Queue, view: &wgpu::TextureView) {
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("relic-vfx-dummy-depth-clear"),
    });
    {
        let _pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("relic-vfx-dummy-depth-pass"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
    }
    queue.submit([enc.finish()]);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vfx_gpu_structs_are_16_byte_aligned() {
        assert_eq!(std::mem::size_of::<QuadVertex>(), 16);
        assert_eq!(std::mem::size_of::<QuadVertex>() % 16, 0);
        assert_eq!(std::mem::size_of::<VfxInstance>(), 112);
        assert_eq!(std::mem::size_of::<VfxInstance>() % 16, 0);
        assert_eq!(std::mem::size_of::<VfxUniforms>(), 240);
        assert_eq!(std::mem::size_of::<VfxUniforms>() % 16, 0);
    }
}
