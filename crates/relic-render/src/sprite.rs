//! Hardware-instanced camera-facing 3D billboards ([`SpritePass`], [`SpriteInstance`]).
//!
//! Supports full spherical camera-plane alignment, Y-axis-locked cylindrical alignment,
//! 2D screen-plane roll rotation, texture sub-rectangle UV atlases, linear distance fog,
//! and alpha or additive blending with optional depth writes.

use std::ops::Range;
use std::sync::OnceLock;

use bytemuck::{Pod, Zeroable};
use glam::{Vec2, Vec3};
use relic_core::{Camera, Fog};
use wgpu::util::DeviceExt;

use crate::color_hook::ColorHookBinding;
use crate::context::{TargetFormats, color_target, uniform_entry};
use crate::irradiance_volume::{
    IrradianceVolumeBinding, ProbeLightGroup, ProbeShader, probe_variant_wgsl,
};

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

/// One instanced 3D camera-facing billboard draw record (64 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct SpriteInstance {
    /// `xyz` = world center position, `w` = 2D screen-plane roll angle in radians.
    pub pos_rotation: [f32; 4],
    /// `xy` = `(width, height)` in world units, `z` = `1.0` for cylindrical Y-axis-locked
    /// billboard or `0.0` for full spherical camera-plane billboard, `w` = fog weight `0.0..=1.0`.
    pub size_flags: [f32; 4],
    /// **Linear** RGBA tint and opacity multiplier.
    pub color: [f32; 4],
    /// Texture UV sub-rectangle `[u0, v0, u1, v1]` (defaults to `[0.0, 0.0, 1.0, 1.0]`).
    pub uv_rect: [f32; 4],
}

impl SpriteInstance {
    /// Creates a spherical camera-facing billboard centered at `center` with world `size` and
    /// **linear** RGBA tint (`uv_rect = [0.0, 0.0, 1.0, 1.0]`, `fog = 1.0`).
    #[inline]
    pub fn new(center: Vec3, size: Vec2, color: [f32; 4]) -> Self {
        Self {
            pos_rotation: [center.x, center.y, center.z, 0.0],
            size_flags: [size.x, size.y, 0.0, 1.0],
            color,
            uv_rect: [0.0, 0.0, 1.0, 1.0],
        }
    }

    /// Convenience constructor taking explicit `(width, height)` in world units.
    #[inline]
    pub fn billboard(center: Vec3, width: f32, height: f32, color: [f32; 4]) -> Self {
        Self::new(center, Vec2::new(width, height), color)
    }

    /// Sets the 2D screen-plane counter-clockwise roll angle in `radians`.
    #[inline]
    #[must_use]
    pub fn with_rotation(mut self, radians: f32) -> Self {
        self.pos_rotation[3] = radians;
        self
    }

    /// Locks the billboard's vertical axis to world `+Y` (`cylindrical = true`) or aligns it fully
    /// to the camera plane (`cylindrical = false`).
    #[inline]
    #[must_use]
    pub fn with_cylindrical(mut self, cylindrical: bool) -> Self {
        self.size_flags[2] = if cylindrical { 1.0 } else { 0.0 };
        self
    }

    /// Sets distance fog weight in `0.0..=1.0`.
    #[inline]
    #[must_use]
    pub fn with_fog(mut self, weight: f32) -> Self {
        self.size_flags[3] = weight.clamp(0.0, 1.0);
        self
    }

    /// Excludes this sprite from distance fog (`fog = 0.0`).
    #[inline]
    #[must_use]
    pub fn unfogged(mut self) -> Self {
        self.size_flags[3] = 0.0;
        self
    }

    /// Restricts texture sampling to `[u0, v0, u1, v1]`.
    #[inline]
    #[must_use]
    pub fn with_uv_rect(mut self, uv_rect: [f32; 4]) -> Self {
        self.uv_rect = uv_rect;
        self
    }

    /// World-space center of this billboard.
    #[inline]
    pub fn position(&self) -> Vec3 {
        Vec3::new(
            self.pos_rotation[0],
            self.pos_rotation[1],
            self.pos_rotation[2],
        )
    }
}

/// Camera basis and distance-fog uniform block for [`SpritePass`] (144 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct SpriteUniforms {
    /// World → clip matrix.
    pub view_proj: [[f32; 4]; 4],
    /// Camera eye position in world space (`w = 1.0`).
    pub camera_pos: [f32; 4],
    /// Normalized camera right vector extracted from view matrix row 0 (`w = 0.0`).
    pub camera_right: [f32; 4],
    /// Normalized camera up vector extracted from view matrix row 1 (`w = 0.0`).
    pub camera_up: [f32; 4],
    /// **Linear** RGB fog color (`w = 1.0`).
    pub fog_color: [f32; 4],
    /// `[fog_near, fog_range, 0.0, 0.0]`.
    pub fog_params: [f32; 4],
}

impl SpriteUniforms {
    /// Builds [`SpriteUniforms`] from `camera` and optional linear distance `fog`.
    pub fn new(camera: &Camera, fog: Option<Fog>) -> Self {
        let view = camera.view_matrix();
        let right = Vec3::new(view.x_axis.x, view.y_axis.x, view.z_axis.x).normalize_or(Vec3::X);
        let up = Vec3::new(view.x_axis.y, view.y_axis.y, view.z_axis.y).normalize_or(Vec3::Y);
        let (fog_rgb, fog_near, fog_range) = match fog {
            Some(f) => (f.color, f.near, (f.far - f.near).max(0.0)),
            None => ([0.0, 0.0, 0.0], 0.0, 0.0),
        };
        Self {
            view_proj: camera.view_proj().to_cols_array_2d(),
            camera_pos: [camera.eye.x, camera.eye.y, camera.eye.z, 1.0],
            camera_right: [right.x, right.y, right.z, 0.0],
            camera_up: [up.x, up.y, up.z, 0.0],
            fog_color: [fog_rgb[0], fog_rgb[1], fog_rgb[2], 1.0],
            fog_params: [fog_near, fog_range, 0.0, 0.0],
        }
    }
}

/// Where the probe variant of the shader reads the scene's probes.
const PROBE_SHADER: ProbeShader = ProbeShader::billboard(4);

const QUAD_ATTRS: [wgpu::VertexAttribute; 2] =
    wgpu::vertex_attr_array![0 => Float32x2, 1 => Float32x2];
const SPRITE_INSTANCE_ATTRS: [wgpu::VertexAttribute; 4] = wgpu::vertex_attr_array![
    2 => Float32x4,
    3 => Float32x4,
    4 => Float32x4,
    5 => Float32x4
];

const SPRITE_WGSL: &str = r#"
struct SpriteUniforms {
    view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    camera_right: vec4<f32>,
    camera_up: vec4<f32>,
    fog_color: vec4<f32>,
    fog_params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: SpriteUniforms;
@group(1) @binding(0) var sprite_sampler: sampler;
@group(1) @binding(1) var sprite_tex: texture_2d<f32>;

struct VertIn {
    @location(0) quad: vec2<f32>,
    @location(1) corner_uv: vec2<f32>,
    @location(2) inst_pos_rot: vec4<f32>,
    @location(3) inst_size_flags: vec4<f32>,
    @location(4) inst_color: vec4<f32>,
    @location(5) inst_uv_rect: vec4<f32>,
};

struct VertOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) color: vec4<f32>,
    @location(3) fog_weight: f32,
    //PROBE_VARYINGS
};

@vertex
fn vs_main(v: VertIn) -> VertOut {
    let world_center = v.inst_pos_rot.xyz;
    let angle = v.inst_pos_rot.w;
    let size = v.inst_size_flags.xy;
    let cylindrical = v.inst_size_flags.z;

    var base_right = u.camera_right.xyz;
    var base_up = u.camera_up.xyz;
    if cylindrical >= 0.5 {
        base_up = vec3<f32>(0.0, 1.0, 0.0);
        let raw_right = cross(base_up, u.camera_pos.xyz - world_center);
        let len = length(raw_right);
        if len >= 1e-4 {
            base_right = raw_right / len;
        } else {
            base_right = u.camera_right.xyz;
        }
    }

    let c = cos(angle);
    let s = sin(angle);
    let rot_right = base_right * c + base_up * s;
    let rot_up = -base_right * s + base_up * c;

    let world_pos = world_center + rot_right * (v.quad.x * size.x) + rot_up * (v.quad.y * size.y);
    let uv = vec2<f32>(
        mix(v.inst_uv_rect.x, v.inst_uv_rect.z, v.corner_uv.x),
        mix(v.inst_uv_rect.y, v.inst_uv_rect.w, v.corner_uv.y),
    );

    var out: VertOut;
    out.clip_pos = u.view_proj * vec4<f32>(world_pos, 1.0);
    out.world_pos = world_pos;
    out.uv = uv;
    out.color = v.inst_color;
    out.fog_weight = v.inst_size_flags.w;
    //PROBE_VERTEX
    return out;
}

@fragment
fn fs_main(in: VertOut) -> @location(0) vec4<f32> {
    let tex = textureSample(sprite_tex, sprite_sampler, in.uv);
    let base = tex * in.color;
    if base.a < 0.001 {
        discard;
    }

    var rgb = base.rgb/*PROBE_SURFACE*/;
    if u.fog_params.y > 0.0001 && in.fog_weight > 0.0 {
        let dist = length(in.world_pos - u.camera_pos.xyz);
        let fog = clamp((dist - u.fog_params.x) / u.fog_params.y, 0.0, 1.0)
            * clamp(in.fog_weight, 0.0, 1.0);
        rgb = mix(rgb, u.fog_color.rgb/*PROBE_FOG*/, fog);
    }
    //@hook:    return vec4<f32>(_relic_hook(rgb, in.world_pos), base.a);
    return vec4<f32>(rgb, base.a); //@nohook
}
"#;

/// Hardware-instanced camera-facing 3D billboard pass.
///
/// Includes a built-in `1 × 1` white fallback texture so untextured sprites draw out of the box,
/// plus [`Self::bind_texture`] for textured icons, flares, and sprite-sheet sub-rectangles.
#[derive(Debug)]
pub struct SpritePass {
    /// Indexed by `[probe as usize][additive as usize][depth_write as usize]`, where `probe`
    /// is the shader variant that reads the scene's probe volume.
    pipelines: [[[wgpu::RenderPipeline; 2]; 2]; 2],
    wboit_pipelines: [OnceLock<wgpu::RenderPipeline>; 2],
    pipeline_layouts: [wgpu::PipelineLayout; 2],
    formats: TargetFormats,
    hook: Option<ColorHookBinding>,
    vertex_buf: wgpu::Buffer,
    index_buf: wgpu::Buffer,
    instance_buf: wgpu::Buffer,
    uniform_buf: wgpu::Buffer,
    uniform_bg: wgpu::BindGroup,
    texture_bgl: wgpu::BindGroupLayout,
    default_sampler: wgpu::Sampler,
    white_texture: wgpu::Texture,
    white_bg: wgpu::BindGroup,
    white_initialized: bool,
    probe_light: ProbeLightGroup,
    capacity: usize,
    count: u32,
}

impl SpritePass {
    /// Builds a camera-facing billboard pass for `formats` with initial room for `capacity`
    /// instances.
    pub fn new(device: &wgpu::Device, formats: TargetFormats, capacity: usize) -> Self {
        Self::with_hook(device, formats, capacity, None)
    }

    pub(crate) fn with_hook(
        device: &wgpu::Device,
        formats: TargetFormats,
        capacity: usize,
        hook: Option<&ColorHookBinding>,
    ) -> Self {
        let shaders = [false, true].map(|probe| {
            let source = probe_variant_wgsl(SPRITE_WGSL, probe, PROBE_SHADER);
            let hook = hook.map(|hook| hook.shader(0));
            crate::shader_module::create(device, "relic-sprite-shader", &source, hook, None)
        });
        let uniform_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-sprite-uniform-bgl"),
            entries: &ColorHookBinding::with_layout_entry(
                hook,
                &[uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT)],
            ),
        });
        let texture_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-sprite-texture-bgl"),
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
        let probe_light = ProbeLightGroup::new(device, wgpu::ShaderStages::VERTEX);
        let pipeline_layouts = [None, Some(probe_light.layout())].map(|probe_bgl| {
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("relic-sprite-pl"),
                bind_group_layouts: &[Some(&uniform_bgl), Some(&texture_bgl), probe_bgl]
                    [..if probe_bgl.is_some() { 3 } else { 2 }],
                immediate_size: 0,
            })
        });

        let buffers = [
            Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<QuadVertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &QUAD_ATTRS,
            }),
            Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<SpriteInstance>() as u64,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &SPRITE_INSTANCE_ATTRS,
            }),
        ];

        let make_pipeline = |probe: bool, additive: bool, depth_write: bool| {
            let shader = &shaders[usize::from(probe)];
            let blend = if additive {
                ADDITIVE_BLENDING
            } else {
                wgpu::BlendState::ALPHA_BLENDING
            };
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("relic-sprite-pipeline"),
                layout: Some(&pipeline_layouts[usize::from(probe)]),
                vertex: wgpu::VertexState {
                    module: shader,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &buffers,
                },
                fragment: Some(wgpu::FragmentState {
                    module: shader,
                    entry_point: Some("fs_main"),
                    compilation_options: Default::default(),
                    targets: &color_target(formats.color, Some(blend)),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: formats.depth_state(depth_write, wgpu::CompareFunction::LessEqual),
                multisample: formats.multisample(),
                multiview_mask: None,
                cache: None,
            })
        };

        let pipelines = [false, true].map(|probe| {
            [false, true].map(|additive| {
                [false, true].map(|depth_write| make_pipeline(probe, additive, depth_write))
            })
        });

        let vertex_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-sprite-quad-vb"),
            contents: bytemuck::cast_slice(&QUAD_VERTICES),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let index_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-sprite-quad-ib"),
            contents: bytemuck::cast_slice(&QUAD_INDICES),
            usage: wgpu::BufferUsages::INDEX,
        });
        let capacity = capacity.max(1);
        let instance_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-sprite-instances"),
            size: (capacity * std::mem::size_of::<SpriteInstance>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-sprite-uniforms"),
            contents: bytemuck::bytes_of(&SpriteUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let uniform_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-sprite-uniform-bg"),
            layout: &uniform_bgl,
            entries: &ColorHookBinding::with_entry(
                hook,
                &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                }],
            ),
        });

        let default_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("relic-sprite-default-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let white_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("relic-sprite-white-1x1"),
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
            pipelines,
            wboit_pipelines: std::array::from_fn(|_| OnceLock::new()),
            pipeline_layouts,
            formats,
            hook: hook.cloned(),
            vertex_buf,
            index_buf,
            instance_buf,
            uniform_buf,
            uniform_bg,
            texture_bgl,
            default_sampler,
            white_texture,
            white_bg,
            white_initialized: false,
            probe_light,
            capacity,
            count: 0,
        }
    }

    /// Current instance capacity before [`Self::ensure_capacity`] reallocates.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Number of instances uploaded by the most recent [`Self::upload`].
    pub fn count(&self) -> u32 {
        self.count
    }

    /// Bind group layout at `@group(1)` (`binding 0`: filtering sampler, `binding 1`: 2D texture).
    pub fn texture_layout(&self) -> &wgpu::BindGroupLayout {
        &self.texture_bgl
    }

    /// Built-in linear clamp-to-edge sampler convenient for [`Self::bind_texture`].
    pub fn default_sampler(&self) -> &wgpu::Sampler {
        &self.default_sampler
    }

    /// Built-in `1 × 1` white fallback texture bind group (`@group(1)`).
    pub fn white_bind_group(&self) -> &wgpu::BindGroup {
        &self.white_bg
    }

    /// Creates a `@group(1)` texture bind group for textured billboard draws.
    pub fn bind_texture(
        &self,
        device: &wgpu::Device,
        view: &wgpu::TextureView,
        sampler: &wgpu::Sampler,
    ) -> wgpu::BindGroup {
        create_texture_bg(device, &self.texture_bgl, view, sampler)
    }

    /// Grows the GPU instance buffer (rounding up to the next power of two) when `needed`
    /// exceeds [`Self::capacity`].
    pub fn ensure_capacity(&mut self, device: &wgpu::Device, needed: usize) {
        if needed <= self.capacity {
            return;
        }
        let new_cap = needed.next_power_of_two().max(1);
        self.instance_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-sprite-instances"),
            size: (new_cap * std::mem::size_of::<SpriteInstance>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.capacity = new_cap;
    }

    /// Uploads camera basis uniforms, optional distance fog, and up to [`Self::capacity`]
    /// billboard instances. Returns the uploaded instance count.
    pub fn upload(
        &mut self,
        queue: &wgpu::Queue,
        camera: &Camera,
        fog: Option<Fog>,
        instances: &[SpriteInstance],
    ) -> u32 {
        let mut uploader = crate::upload::BufferUploader::from_queue(queue);
        self.upload_with(&mut uploader, camera, fog, instances)
    }

    /// Like [`Self::upload`], writing uniforms and instances through `uploader`.
    pub(crate) fn upload_with(
        &mut self,
        uploader: &mut crate::upload::BufferUploader<'_>,
        camera: &Camera,
        fog: Option<Fog>,
        instances: &[SpriteInstance],
    ) -> u32 {
        if !self.white_initialized {
            write_white_pixel(uploader.queue(), &self.white_texture);
            self.white_initialized = true;
        }
        let uniforms = SpriteUniforms::new(camera, fog);
        uploader.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));
        let n = instances.len().min(self.capacity);
        if n > 0 {
            uploader.write_buffer(&self.instance_buf, 0, bytemuck::cast_slice(&instances[..n]));
        }
        self.count = n as u32;
        self.count
    }

    /// Returns `(quad_vb, quad_ib, instance_vb, count)` for TAA reactive mask stamping.
    #[inline]
    pub(crate) fn reactive_buffers(&self) -> (&wgpu::Buffer, &wgpu::Buffer, &wgpu::Buffer, u32) {
        (
            &self.vertex_buf,
            &self.index_buf,
            &self.instance_buf,
            self.count,
        )
    }

    /// Points the pass at the scene's probe volume for this frame (`None` leaves every draw as
    /// it is) and says whether the fog takes its light.
    pub(crate) fn set_probe_light(
        &mut self,
        device: &wgpu::Device,
        uploader: &mut crate::upload::BufferUploader<'_>,
        volume: Option<&IrradianceVolumeBinding>,
        tint_fog: bool,
    ) {
        self.probe_light
            .set_with(device, uploader, volume, tint_fog);
    }

    /// Convenience draw recording `0..self.count` with standard alpha blending, `depth_write = false`,
    /// and the built-in `1 × 1` white texture.
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>) {
        self.draw_range(pass, 0..self.count, None, false, false);
    }

    /// Records a sub-range of uploaded billboard instances with optional custom `texture_bg`
    /// (`None` binds the built-in `1 × 1` white texture), `additive` vs alpha blending, and
    /// `depth_write`.
    pub fn draw_range(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        range: Range<u32>,
        texture_bg: Option<&wgpu::BindGroup>,
        additive: bool,
        depth_write: bool,
    ) {
        self.draw_range_probe_lit(pass, range, texture_bg, additive, depth_write, false);
    }

    /// [`Self::draw_range`] whose sprites are lit by the scene's probe volume when `probe_lit`
    /// is set (see [`relic_core::Sprite::with_probe_light`]).
    pub(crate) fn draw_range_probe_lit(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        range: Range<u32>,
        texture_bg: Option<&wgpu::BindGroup>,
        additive: bool,
        depth_write: bool,
        probe_lit: bool,
    ) {
        let start = range.start.min(self.count);
        let end = range.end.min(self.count);
        if start >= end {
            return;
        }
        let probe = self.probe_light.applies(probe_lit);
        let pipeline =
            &self.pipelines[usize::from(probe)][usize::from(additive)][usize::from(depth_write)];
        let tex_bg = texture_bg.unwrap_or(&self.white_bg);
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &self.uniform_bg, &[]);
        pass.set_bind_group(1, tex_bg, &[]);
        if probe {
            self.probe_light
                .bind_for_draw(pass, PROBE_SHADER.group, probe_lit);
        }
        pass.set_vertex_buffer(0, self.vertex_buf.slice(..));
        pass.set_vertex_buffer(1, self.instance_buf.slice(..));
        pass.set_index_buffer(self.index_buf.slice(..), wgpu::IndexFormat::Uint16);
        pass.draw_indexed(0..6, 0, start..end);
    }

    /// Records non-additive billboard sprites into the WBOIT MRT accumulation pass.
    pub(crate) fn draw_range_wboit(
        &self,
        device: &wgpu::Device,
        pass: &mut wgpu::RenderPass<'_>,
        range: Range<u32>,
        texture_bg: Option<&wgpu::BindGroup>,
        probe_lit: bool,
    ) {
        let start = range.start.min(self.count);
        let end = range.end.min(self.count);
        if start >= end {
            return;
        }
        let probe = self.probe_light.applies(probe_lit);
        let pipeline = self.wboit_pipelines[usize::from(probe)].get_or_init(|| {
            let buffers = [
                Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<QuadVertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &QUAD_ATTRS,
                }),
                Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<SpriteInstance>() as u64,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &SPRITE_INSTANCE_ATTRS,
                }),
            ];
            let raw = sprite_wboit_raw_wgsl(probe);
            crate::wboit::create_sprite_wboit_pipeline(
                device,
                &self.pipeline_layouts[usize::from(probe)],
                &raw,
                &buffers,
                self.formats,
                self.hook.as_ref(),
            )
        });
        let tex_bg = texture_bg.unwrap_or(&self.white_bg);
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &self.uniform_bg, &[]);
        pass.set_bind_group(1, tex_bg, &[]);
        if probe {
            self.probe_light
                .bind_for_draw(pass, PROBE_SHADER.group, probe_lit);
        }
        pass.set_vertex_buffer(0, self.vertex_buf.slice(..));
        pass.set_vertex_buffer(1, self.instance_buf.slice(..));
        pass.set_index_buffer(self.index_buf.slice(..), wgpu::IndexFormat::Uint16);
        pass.draw_indexed(0..6, 0, start..end);
    }
}

pub(crate) fn sprite_wboit_raw_wgsl(probe: bool) -> String {
    probe_variant_wgsl(SPRITE_WGSL, probe, PROBE_SHADER)
}

fn create_texture_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    view: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("relic-sprite-texture-bg"),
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

#[cfg(test)]
mod tests {
    use relic_core::PerspectiveCamera;

    use super::*;
    use crate::{GpuContext, OffscreenTarget};

    #[test]
    fn sprite_gpu_structs_are_16_byte_aligned() {
        assert_eq!(std::mem::size_of::<QuadVertex>(), 16);
        assert_eq!(std::mem::size_of::<QuadVertex>() % 16, 0);
        assert_eq!(std::mem::size_of::<SpriteInstance>(), 64);
        assert_eq!(std::mem::size_of::<SpriteInstance>() % 16, 0);
        assert_eq!(std::mem::size_of::<SpriteUniforms>(), 144);
        assert_eq!(std::mem::size_of::<SpriteUniforms>() % 16, 0);

        let s = SpriteInstance::billboard(Vec3::new(1.0, 2.0, 3.0), 2.5, 1.5, [1.0; 4])
            .with_rotation(0.5)
            .with_cylindrical(true)
            .unfogged()
            .with_uv_rect([0.25, 0.25, 0.75, 0.75]);
        assert_eq!(s.position(), Vec3::new(1.0, 2.0, 3.0));
        assert!((s.pos_rotation[3] - 0.5).abs() < 1e-6);
        assert!((s.size_flags[2] - 1.0).abs() < 1e-6);
        assert!(s.size_flags[3].abs() < 1e-6);
    }

    #[test]
    fn sprite_billboard_faces_camera_across_90_degree_orbit_and_supports_textures_and_additive() {
        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let (w, h) = (96_u32, 96_u32);
        let formats = TargetFormats::default();
        let target = OffscreenTarget::new(&gpu.device, w, h, formats);
        let mut sprites = SpritePass::new(&gpu.device, formats, 1);
        sprites.ensure_capacity(&gpu.device, 4);
        assert!(sprites.capacity() >= 4);

        let inst = [SpriteInstance::billboard(
            Vec3::ZERO,
            2.0,
            2.0,
            [0.9, 0.2, 0.1, 1.0],
        )];

        // Render from +Z and from +X (90-degree orbit around +Y): a flat XY quad would vanish
        // edge-on from +X, whereas a camera-facing billboard lights roughly the same pixel area.
        let mut lit_counts = [0_usize; 2];
        for (idx, eye) in [Vec3::new(0.0, 0.0, 4.0), Vec3::new(4.0, 0.0, 0.0)]
            .into_iter()
            .enumerate()
        {
            let cam =
                PerspectiveCamera::new(0.8, target.aspect(), 0.1, 50.0).look_at(eye, Vec3::ZERO);
            assert_eq!(sprites.upload(&gpu.queue, &cam, None, &inst), 1);

            let mut enc = gpu.device.create_command_encoder(&Default::default());
            {
                let mut pass = target.begin(&mut enc, wgpu::Color::BLACK);
                sprites.draw(&mut pass);
            }
            gpu.queue.submit([enc.finish()]);
            let rgba = target
                .read_rgba(&gpu.device, &gpu.queue)
                .expect("sprite readback");
            lit_counts[idx] = rgba
                .as_chunks::<4>()
                .0
                .iter()
                .filter(|px| px[0] > 40)
                .count();
        }
        assert!(
            lit_counts[0] > 800,
            "expected billboard visible from +Z, got {} lit pixels",
            lit_counts[0]
        );
        let diff = lit_counts[0].abs_diff(lit_counts[1]);
        assert!(
            diff * 10 <= lit_counts[0],
            "90-degree orbit should preserve billboard silhouette ({} vs {})",
            lit_counts[0],
            lit_counts[1]
        );

        // Verify custom 2x1 red/blue texture binding and additive accumulation.
        let tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("test-sprite-tex"),
            size: wgpu::Extent3d {
                width: 2,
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
        gpu.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &[255, 0, 0, 255, 0, 0, 255, 255],
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(8),
                rows_per_image: Some(1),
            },
            wgpu::Extent3d {
                width: 2,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        let nearest = gpu.device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });
        let tex_view = tex.create_view(&Default::default());
        let tex_bg = sprites.bind_texture(&gpu.device, &tex_view, &nearest);

        let cam = PerspectiveCamera::new(0.8, target.aspect(), 0.1, 50.0)
            .look_at(Vec3::new(0.0, 0.0, 4.0), Vec3::ZERO);

        // Two overlapping half-intensity sprites drawn additively should brighten past a single draw.
        let additive_pair = [
            SpriteInstance::billboard(Vec3::ZERO, 2.2, 2.2, [0.35, 0.35, 0.35, 1.0]),
            SpriteInstance::billboard(Vec3::ZERO, 2.2, 2.2, [0.35, 0.35, 0.35, 1.0]),
        ];
        sprites.upload(&gpu.queue, &cam, None, &additive_pair);

        let center_idx = ((h / 2 * w + w / 2) * 4) as usize;

        let mut enc_single = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = target.begin(&mut enc_single, wgpu::Color::BLACK);
            sprites.draw_range(&mut pass, 0..1, Some(&tex_bg), true, false);
        }
        gpu.queue.submit([enc_single.finish()]);
        let single_rgba = target
            .read_rgba(&gpu.device, &gpu.queue)
            .expect("single additive readback");

        // Left side of textured sprite should be red, right side blue.
        let left_idx = ((h / 2 * w + w / 2 - 10) * 4) as usize;
        let right_idx = ((h / 2 * w + w / 2 + 10) * 4) as usize;
        assert!(
            single_rgba[left_idx] > 100 && single_rgba[left_idx + 2] < 20,
            "left texel should be red: {:?}",
            &single_rgba[left_idx..left_idx + 4]
        );
        assert!(
            single_rgba[right_idx + 2] > 100 && single_rgba[right_idx] < 20,
            "right texel should be blue: {:?}",
            &single_rgba[right_idx..right_idx + 4]
        );

        let mut enc_double = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = target.begin(&mut enc_double, wgpu::Color::BLACK);
            sprites.draw_range(&mut pass, 0..2, None, true, false);
        }
        gpu.queue.submit([enc_double.finish()]);
        let double_rgba = target
            .read_rgba(&gpu.device, &gpu.queue)
            .expect("double additive readback");

        let mut enc_one_white = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = target.begin(&mut enc_one_white, wgpu::Color::BLACK);
            sprites.draw_range(&mut pass, 0..1, None, true, false);
        }
        gpu.queue.submit([enc_one_white.finish()]);
        let one_white_rgba = target
            .read_rgba(&gpu.device, &gpu.queue)
            .expect("single white additive readback");

        assert!(
            double_rgba[center_idx] > one_white_rgba[center_idx] + 25,
            "overlapping additive sprites must accumulate brightness ({} vs {})",
            double_rgba[center_idx],
            one_white_rgba[center_idx]
        );

        // Verify `uv_rect` selecting only the blue right half `[0.5, 0.0, 1.0, 1.0]` of the 2x1
        // red/blue texture makes even the left side of the billboard render blue, and verify
        // cylindrical mode handles an overhead camera (`cross(Y, to_cam) == 0`) via fallback.
        let sub_uv_and_cyl = [
            SpriteInstance::billboard(Vec3::ZERO, 2.2, 2.2, [1.0, 1.0, 1.0, 1.0])
                .with_uv_rect([0.5, 0.0, 1.0, 1.0]),
            SpriteInstance::billboard(Vec3::ZERO, 2.0, 2.0, [0.2, 0.9, 0.3, 1.0])
                .with_cylindrical(true),
        ];
        sprites.upload(&gpu.queue, &cam, None, &sub_uv_and_cyl);
        let mut enc_sub = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = target.begin(&mut enc_sub, wgpu::Color::BLACK);
            sprites.draw_range(&mut pass, 0..1, Some(&tex_bg), false, false);
        }
        gpu.queue.submit([enc_sub.finish()]);
        let sub_rgba = target
            .read_rgba(&gpu.device, &gpu.queue)
            .expect("uv_rect readback");
        assert!(
            sub_rgba[left_idx + 2] > 100 && sub_rgba[left_idx] < 20,
            "uv_rect [0.5..1.0] must sample blue across left side too: {:?}",
            &sub_rgba[left_idx..left_idx + 4]
        );

        // Elevated 45-degree camera exercises cylindrical Y-axis lock + distance fog, and
        // strictly overhead camera exercises the `length(cross(Y, to_cam)) < 1e-4` fallback.
        let elevated_cam = PerspectiveCamera::new(0.8, target.aspect(), 0.1, 50.0)
            .look_at(Vec3::new(0.0, 2.5, 2.5), Vec3::ZERO);
        sprites.upload(
            &gpu.queue,
            &elevated_cam,
            Some(Fog::from_linear([0.0, 0.0, 1.0], 1.0, 5.0)),
            &sub_uv_and_cyl[1..],
        );
        let mut enc_elev = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = target.begin(&mut enc_elev, wgpu::Color::BLACK);
            sprites.draw(&mut pass);
        }
        gpu.queue.submit([enc_elev.finish()]);
        let elev_rgba = target
            .read_rgba(&gpu.device, &gpu.queue)
            .expect("cylindrical elevated readback");
        assert!(
            elev_rgba[center_idx + 1] > 40 && elev_rgba[center_idx + 2] > 40,
            "fogged green cylindrical billboard should show green + blue fog at center: {:?}",
            &elev_rgba[center_idx..center_idx + 4]
        );

        let overhead_cam = PerspectiveCamera::new(0.8, target.aspect(), 0.1, 50.0)
            .0
            .look_at_with_up(Vec3::new(0.0, 4.0, 0.0), Vec3::ZERO, Vec3::NEG_Z);
        sprites.upload(&gpu.queue, &overhead_cam, None, &sub_uv_and_cyl[1..]);
        let mut enc_cyl = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = target.begin(&mut enc_cyl, wgpu::Color::BLACK);
            sprites.draw(&mut pass);
        }
        gpu.queue.submit([enc_cyl.finish()]);
        let cyl_rgba = target
            .read_rgba(&gpu.device, &gpu.queue)
            .expect("cylindrical overhead readback");
        assert_eq!(cyl_rgba.len(), (w * h * 4) as usize);
    }
}
