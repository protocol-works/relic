//! Portable hardware-instanced 3D point cloud and particle pass ([`PointsPass`], [`PointInstance`]).
//!
//! Expands points into camera-facing quads in WGSL — avoiding backend-limited 1-pixel hardware
//! `PointList` rasterization while supporting arbitrary world-attenuated (`size > 0.0`) or
//! constant screen-pixel (`size < 0.0`) diameters, 4× MSAA, soft circular disc anti-aliasing,
//! custom particle textures, linear distance fog, and alpha or additive blending.

use std::num::NonZeroU32;
use std::ops::Range;
use std::sync::OnceLock;

use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use relic_core::{Camera, Fog};
use wgpu::util::DeviceExt;

use crate::color_hook::ColorHookBinding;
use crate::context::{TargetFormats, color_target, supports_shader_f16, uniform_entry};
use crate::irradiance_volume::{
    IrradianceVolumeBinding, ProbeLightGroup, ProbeShader, probe_variant_wgsl,
};
use crate::shader_module::Patch;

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

/// Tight equilateral triangle circumscribing the unit disc (`dot(p, p) <= 1.0`).
/// `quad` is half-scale (`p * 0.5`) to match `QUAD_VERTICES`' `[-0.5, 0.5]` diameter; `uv`
/// stores `p` directly so `fs_disc` computes `dot(in.uv, in.uv)` with zero remap ALU.
const DISC_TRI_VERTICES: [QuadVertex; 3] = [
    QuadVertex {
        quad: [0.0, 1.0],
        uv: [0.0, 2.0],
    },
    QuadVertex {
        quad: [-0.866_025_4, -0.5],
        uv: [-1.732_050_8, -1.0],
    },
    QuadVertex {
        quad: [0.866_025_4, -0.5],
        uv: [1.732_050_8, -1.0],
    },
];

/// One instanced 3D point or particle draw record (32 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct PointInstance {
    /// `xyz` = world position; `w > 0.0` = world-space diameter (`size_attenuation = true`),
    /// `w < 0.0` = constant screen-space diameter in pixels `|w|` (`size_attenuation = false`).
    pub pos_size: [f32; 4],
    /// **Linear** RGBA tint and opacity multiplier.
    pub color: [f32; 4],
}

impl PointInstance {
    /// Creates a point at `position` with raw signed `size` (`> 0.0` world units, `< 0.0` screen
    /// pixels) and **linear** RGBA `color`.
    #[inline]
    pub const fn new(position: Vec3, size: f32, color: [f32; 4]) -> Self {
        Self {
            pos_size: [position.x, position.y, position.z, size],
            color,
        }
    }

    /// Creates a perspective-attenuated point whose diameter is `world_diameter` world units.
    #[inline]
    pub fn world(position: Vec3, world_diameter: f32, color: [f32; 4]) -> Self {
        Self::new(position, world_diameter.max(0.0), color)
    }

    /// Creates a constant screen-size point whose diameter is `diameter_px` pixels regardless of
    /// camera distance (`size_attenuation = false`).
    #[inline]
    pub fn screen_px(position: Vec3, diameter_px: f32, color: [f32; 4]) -> Self {
        Self::new(position, -diameter_px.abs(), color)
    }

    /// World-space center of this point.
    #[inline]
    pub fn position(&self) -> Vec3 {
        Vec3::new(self.pos_size[0], self.pos_size[1], self.pos_size[2])
    }
}

/// Camera basis, viewport dimensions, and distance-fog uniform block for [`PointsPass`]
/// (144 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct PointsUniforms {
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
    /// `x` = viewport width (px), `y` = viewport height (px), `z` = `fog_near`, `w` = `fog_range`.
    pub viewport_fog: [f32; 4],
}

impl PointsUniforms {
    /// Builds [`PointsUniforms`] from `camera`, physical `viewport` dimensions `[width_px, height_px]`,
    /// and optional linear distance `fog`.
    pub fn new(camera: &Camera, viewport: [f32; 2], fog: Option<Fog>) -> Self {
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
            viewport_fog: [
                viewport[0].max(1.0),
                viewport[1].max(1.0),
                fog_near,
                fog_range,
            ],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
struct PointsGpuUniforms {
    base: PointsUniforms,
    view_proj_right: [[f32; 4]; 4],
    camera_pos_right: [f32; 4],
}

impl PointsGpuUniforms {
    fn new(
        camera: &Camera,
        right_camera: Option<&Camera>,
        viewport: [f32; 2],
        fog: Option<Fog>,
    ) -> Self {
        let base = PointsUniforms::new(camera, viewport, fog);
        let (view_proj_right, camera_pos_right) = match right_camera {
            Some(right_cam) => (
                right_cam.view_proj().to_cols_array_2d(),
                [right_cam.eye.x, right_cam.eye.y, right_cam.eye.z, 1.0],
            ),
            None => (base.view_proj, base.camera_pos),
        };
        Self {
            base,
            view_proj_right,
            camera_pos_right,
        }
    }
}

/// Where the probe variant of the shader reads the scene's probes.
const PROBE_SHADER: ProbeShader = ProbeShader::billboard(3);

const QUAD_ATTRS: [wgpu::VertexAttribute; 2] =
    wgpu::vertex_attr_array![0 => Float32x2, 1 => Float32x2];
const POINT_INSTANCE_ATTRS: [wgpu::VertexAttribute; 2] =
    wgpu::vertex_attr_array![2 => Float32x4, 3 => Float32x4];

const POINTS_WGSL: &str = r#"
struct PointsUniforms {
    view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    camera_right: vec4<f32>,
    camera_up: vec4<f32>,
    fog_color: vec4<f32>,
    viewport_fog: vec4<f32>,
    view_proj_right: mat4x4<f32>,
    camera_pos_right: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: PointsUniforms;
@group(1) @binding(0) var point_sampler: sampler;
@group(1) @binding(1) var point_tex: texture_2d<f32>;

struct VertIn {
    @location(0) quad: vec2<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) inst_pos_size: vec4<f32>,
    @location(3) inst_color: vec4<f32>,
};

struct VertOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) @interpolate(flat) fog_factor: f32,
    @location(1) uv: vec2<f32>,
    @location(2) @interpolate(flat) color: vec4<f32>,
    //PROBE_VARYINGS
    //@hook:    @location(5) @interpolate(flat) world_pos: vec3<f32>,
};

@vertex
fn vs_main(v: VertIn) -> VertOut {
    let world_center = v.inst_pos_size.xyz;
    let size = v.inst_pos_size.w;

    var out: VertOut;
    out.fog_factor = 0.0;
    out.uv = v.uv;
    out.color = v.inst_color;
    //@hook:    out.world_pos = world_center;

    if v.inst_color.a < 0.004 || size == 0.0 {
        out.clip_pos = vec4<f32>(0.0, 0.0, 2.0, 1.0);
        //PROBE_VERTEX
        return out;
    }

    if size > 0.0 {
        let world_pos = world_center
            + u.camera_right.xyz * (v.quad.x * size)
            + u.camera_up.xyz * (v.quad.y * size);
        out.clip_pos = u.view_proj * vec4<f32>(world_pos, 1.0);
    } else {
        var clip = u.view_proj * vec4<f32>(world_center, 1.0);
        if clip.w <= 0.0 || clip.z < 0.0 || clip.z > clip.w {
            out.clip_pos = vec4<f32>(0.0, 0.0, 2.0, 1.0);
            //PROBE_VERTEX
            return out;
        }
        let vp = max(u.viewport_fog.xy, vec2<f32>(1.0, 1.0));
        let offset = v.quad * ((abs(size) * 2.0) / vp) * clip.w;
        out.clip_pos = vec4<f32>(clip.xy + offset, clip.z, clip.w);
    }
    if u.viewport_fog.w > 0.0001 {
        let dist = length(world_center - u.camera_pos.xyz);
        out.fog_factor = clamp((dist - u.viewport_fog.z) / u.viewport_fog.w, 0.0, 1.0);
    }
    //PROBE_VERTEX
    return out;
}

// The colour `base` of a point after probe light and distance fog.
fn shade(base: vec3<f32>, in: VertOut) -> vec3<f32> {
    let rgb = base/*PROBE_SURFACE*/;
    if in.fog_factor > 0.0 {
    //@hook:        return _relic_hook(mix(rgb, u.fog_color.rgb/*PROBE_FOG*/, in.fog_factor), in.world_pos);
        return mix(rgb, u.fog_color.rgb/*PROBE_FOG*/, in.fog_factor); //@nohook
    }
    //@hook:    return _relic_hook(rgb, in.world_pos);
    return rgb; //@nohook
}

@fragment
fn fs_disc(in: VertOut) -> @location(0) vec4<f32> {
    let r2 = dot(in.uv, in.uv);
    if r2 >= 1.0 {
        discard;
    }
    let alpha = in.color.a * (1.0 - smoothstep(0.3025, 1.0, r2));
    if alpha < 0.004 {
        discard;
    }
    return vec4<f32>(shade(in.color.rgb, in), alpha);
}

@fragment
fn fs_textured(in: VertOut) -> @location(0) vec4<f32> {
    let tex = textureSample(point_tex, point_sampler, in.uv);
    let base = tex * in.color;
    if base.a < 0.004 {
        discard;
    }
    return vec4<f32>(shade(base.rgb, in), base.a);
}
"#;

/// Lean procedural-disc shader for the common untextured, non-probe, non-hook, mono path:
/// folds flat distance fog into `@vertex` so `fs_disc` has zero uniform reads, zero fog varying,
/// and minimal ALU while keeping the low-ALU `camera_right`/`camera_up` world-space billboard path.
const POINTS_DISC_LEAN_WGSL: &str = r#"
struct PointsUniforms {
    view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    camera_right: vec4<f32>,
    camera_up: vec4<f32>,
    fog_color: vec4<f32>,
    viewport_fog: vec4<f32>,
    view_proj_right: mat4x4<f32>,
    camera_pos_right: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: PointsUniforms;

struct VertIn {
    @location(0) quad: vec2<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) inst_pos_size: vec4<f32>,
    @location(3) inst_color: vec4<f32>,
};

struct VertOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) @interpolate(flat) color: vec4<f32>,
};

@vertex
fn vs_main(v: VertIn) -> VertOut {
    var out: VertOut;
    let world_center = v.inst_pos_size.xyz;
    let size = v.inst_pos_size.w;

    out.uv = v.uv;
    if v.inst_color.a < 0.004 || size == 0.0 {
        out.clip_pos = vec4<f32>(0.0, 0.0, 2.0, 1.0);
        out.color = v.inst_color;
        return out;
    }

    if size > 0.0 {
        let world_pos = world_center
            + u.camera_right.xyz * (v.quad.x * size)
            + u.camera_up.xyz * (v.quad.y * size);
        out.clip_pos = u.view_proj * vec4<f32>(world_pos, 1.0);
    } else {
        let clip = u.view_proj * vec4<f32>(world_center, 1.0);
        if clip.w <= 0.0 || clip.z < 0.0 || clip.z > clip.w {
            out.clip_pos = vec4<f32>(0.0, 0.0, 2.0, 1.0);
            out.color = v.inst_color;
            return out;
        }
        let vp = max(u.viewport_fog.xy, vec2<f32>(1.0, 1.0));
        let offset = v.quad * ((abs(size) * 2.0) / vp) * clip.w;
        out.clip_pos = vec4<f32>(clip.xy + offset, clip.z, clip.w);
    }

    var rgb = v.inst_color.rgb;
    if u.viewport_fog.w > 0.0001 {
        let dist = length(world_center - u.camera_pos.xyz);
        let fog_factor = clamp((dist - u.viewport_fog.z) / u.viewport_fog.w, 0.0, 1.0);
        rgb = mix(rgb, u.fog_color.rgb, fog_factor);
    }
    out.color = vec4<f32>(rgb, v.inst_color.a);
    return out;
}

@fragment
fn fs_disc(in: VertOut) -> @location(0) vec4<f32> {
    let r2 = dot(in.uv, in.uv);
    if r2 >= 1.0 {
        discard;
    }
    let alpha = in.color.a * (1.0 - smoothstep(0.3025, 1.0, r2));
    if alpha < 0.004 {
        discard;
    }
    return vec4<f32>(in.color.rgb, alpha);
}
"#;

/// Half-precision (`enable f16;`) variant of [`POINTS_DISC_LEAN_WGSL`]: halves interpolated UV
/// varying width (`vec2<f16>`) and executes disc falloff in native `f16`.
const POINTS_DISC_LEAN_F16_WGSL: &str = r#"enable f16;

struct PointsUniforms {
    view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    camera_right: vec4<f32>,
    camera_up: vec4<f32>,
    fog_color: vec4<f32>,
    viewport_fog: vec4<f32>,
    view_proj_right: mat4x4<f32>,
    camera_pos_right: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: PointsUniforms;

struct VertIn {
    @location(0) quad: vec2<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) inst_pos_size: vec4<f32>,
    @location(3) inst_color: vec4<f32>,
};

struct VertOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f16>,
    @location(1) @interpolate(flat) color: vec4<f16>,
};

@vertex
fn vs_main(v: VertIn) -> VertOut {
    var out: VertOut;
    let world_center = v.inst_pos_size.xyz;
    let size = v.inst_pos_size.w;

    out.uv = vec2<f16>(v.uv);
    if v.inst_color.a < 0.004 || size == 0.0 {
        out.clip_pos = vec4<f32>(0.0, 0.0, 2.0, 1.0);
        out.color = vec4<f16>(v.inst_color);
        return out;
    }

    if size > 0.0 {
        let world_pos = world_center
            + u.camera_right.xyz * (v.quad.x * size)
            + u.camera_up.xyz * (v.quad.y * size);
        out.clip_pos = u.view_proj * vec4<f32>(world_pos, 1.0);
    } else {
        let clip = u.view_proj * vec4<f32>(world_center, 1.0);
        if clip.w <= 0.0 || clip.z < 0.0 || clip.z > clip.w {
            out.clip_pos = vec4<f32>(0.0, 0.0, 2.0, 1.0);
            out.color = vec4<f16>(v.inst_color);
            return out;
        }
        let vp = max(u.viewport_fog.xy, vec2<f32>(1.0, 1.0));
        let offset = v.quad * ((abs(size) * 2.0) / vp) * clip.w;
        out.clip_pos = vec4<f32>(clip.xy + offset, clip.z, clip.w);
    }

    var rgb = v.inst_color.rgb;
    if u.viewport_fog.w > 0.0001 {
        let dist = length(world_center - u.camera_pos.xyz);
        let fog_factor = clamp((dist - u.viewport_fog.z) / u.viewport_fog.w, 0.0, 1.0);
        rgb = mix(rgb, u.fog_color.rgb, fog_factor);
    }
    out.color = vec4<f16>(vec3<f16>(rgb), f16(v.inst_color.a));
    return out;
}

@fragment
fn fs_disc(in: VertOut) -> @location(0) vec4<f32> {
    let r2 = dot(in.uv, in.uv);
    if r2 >= 1.0h {
        discard;
    }
    let alpha = in.color.a * (1.0h - smoothstep(0.3025h, 1.0h, r2));
    if alpha < 0.004h {
        discard;
    }
    return vec4<f32>(vec3<f32>(in.color.rgb), f32(alpha));
}
"#;

/// Pipeline permutation key for [`PointsPass`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct PointsPipelineKey {
    pub(crate) probe: bool,
    pub(crate) textured: bool,
    pub(crate) additive: bool,
    pub(crate) depth_write: bool,
}

/// Portable hardware-instanced GPU `Points` / particle pass.
///
/// Untextured draws (`texture_bg = None`) shape each point into a soft anti-aliased circular disc;
/// textured draws (`texture_bg = Some(...)` via [`Self::bind_texture`]) multiply the sampled sprite
/// texture by each point's linear RGBA color.
#[derive(Debug)]
pub struct PointsPass {
    hook: Option<ColorHookBinding>,
    device: wgpu::Device,
    formats: TargetFormats,
    multiview_mask: Option<NonZeroU32>,
    shaders: [OnceLock<wgpu::ShaderModule>; 2],
    disc_lean_shader: OnceLock<wgpu::ShaderModule>,
    pipeline_layouts: [wgpu::PipelineLayout; 2],
    /// Indexed by `[probe as usize][textured as usize][additive as usize][depth_write as usize]`,
    /// where `probe` is the shader variant that reads the scene's probe volume; compiled lazily on
    /// first draw or [`Renderer::warm_scene`].
    pipelines: [[[[OnceLock<wgpu::RenderPipeline>; 2]; 2]; 2]; 2],
    vertex_buf: wgpu::Buffer,
    disc_vertex_buf: wgpu::Buffer,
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

fn patch_points_wgsl_for_multiview(src: &str) -> String {
    src.replacen(
        "    @location(2) @interpolate(flat) color: vec4<f32>,",
        "    @location(2) @interpolate(flat) color: vec4<f32>,\n    @location(7) @interpolate(flat) view_index: u32,",
        1,
    )
    .replacen(
        "fn vs_main(v: VertIn) -> VertOut {",
        "fn vs_main(v: VertIn, @builtin(view_index) view_index: u32) -> VertOut {\n    var vp_mat = u.view_proj;\n    if (view_index != 0u) {\n        vp_mat = u.view_proj_right;\n    }",
        1,
    )
    .replacen(
        "out.clip_pos = u.view_proj * vec4<f32>(world_pos, 1.0);",
        "out.clip_pos = vp_mat * vec4<f32>(world_pos, 1.0);",
        1,
    )
    .replacen(
        "var clip = u.view_proj * vec4<f32>(world_center, 1.0);",
        "var clip = vp_mat * vec4<f32>(world_center, 1.0);",
        1,
    )
    .replacen(
        "    out.color = v.inst_color;",
        "    out.color = v.inst_color;\n    out.view_index = view_index;",
        1,
    )
    .replacen(
        "let dist = length(world_center - u.camera_pos.xyz);",
        "let cam_pos = select(u.camera_pos.xyz, u.camera_pos_right.xyz, view_index != 0u);\n        let dist = length(world_center - cam_pos);",
        1,
    )
}

impl PointsPass {
    /// Builds a particle/point-cloud pass for `formats` with initial room for `capacity` points.
    pub fn new(device: &wgpu::Device, formats: TargetFormats, capacity: usize) -> Self {
        Self::new_with_multiview(device, formats, capacity, None, None)
    }

    /// Builds a particle/point-cloud pass for `formats` and an optional multiview mask.
    pub(crate) fn new_with_multiview(
        device: &wgpu::Device,
        formats: TargetFormats,
        capacity: usize,
        multiview_mask: Option<NonZeroU32>,
        hook: Option<&ColorHookBinding>,
    ) -> Self {
        let uniform_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-points-uniform-bgl"),
            entries: &ColorHookBinding::with_layout_entry(
                hook,
                &[uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT)],
            ),
        });
        let texture_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-points-texture-bgl"),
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
                label: Some("relic-points-pl"),
                bind_group_layouts: &[Some(&uniform_bgl), Some(&texture_bgl), probe_bgl]
                    [..if probe_bgl.is_some() { 3 } else { 2 }],
                immediate_size: 0,
            })
        });

        let pipelines = std::array::from_fn(|_| {
            std::array::from_fn(|_| {
                std::array::from_fn(|_| std::array::from_fn(|_| OnceLock::new()))
            })
        });

        let vertex_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-points-quad-vb"),
            contents: bytemuck::cast_slice(&QUAD_VERTICES),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let disc_vertex_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-points-disc-tri-vb"),
            contents: bytemuck::cast_slice(&DISC_TRI_VERTICES),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let index_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-points-quad-ib"),
            contents: bytemuck::cast_slice(&QUAD_INDICES),
            usage: wgpu::BufferUsages::INDEX,
        });
        let capacity = capacity.max(1);
        let instance_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-points-instances"),
            size: (capacity * std::mem::size_of::<PointInstance>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-points-uniforms"),
            contents: bytemuck::bytes_of(&PointsGpuUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let uniform_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-points-uniform-bg"),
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
            label: Some("relic-points-default-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let white_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("relic-points-white-1x1"),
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
            hook: hook.cloned(),
            device: device.clone(),
            formats,
            multiview_mask,
            shaders: std::array::from_fn(|_| OnceLock::new()),
            disc_lean_shader: OnceLock::new(),
            pipeline_layouts,
            pipelines,
            vertex_buf,
            disc_vertex_buf,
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

    #[inline]
    fn use_lean_disc(&self, probe: bool, textured: bool) -> bool {
        !probe && !textured && self.hook.is_none() && self.multiview_mask.is_none()
    }

    fn disc_lean_shader(&self) -> &wgpu::ShaderModule {
        self.disc_lean_shader.get_or_init(|| {
            let source = if supports_shader_f16(&self.device) {
                POINTS_DISC_LEAN_F16_WGSL
            } else {
                POINTS_DISC_LEAN_WGSL
            };
            self.device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("relic-points-disc-lean-shader"),
                    source: wgpu::ShaderSource::Wgsl(source.into()),
                })
        })
    }

    fn shader(&self, probe: bool) -> &wgpu::ShaderModule {
        self.shaders[usize::from(probe)].get_or_init(|| {
            let base = probe_variant_wgsl(POINTS_WGSL, probe, PROBE_SHADER);
            let hook = self.hook.as_ref().map(|hook| hook.shader(0));
            let patch: Option<Patch<'_>> = self
                .multiview_mask
                .map(|_| &patch_points_wgsl_for_multiview as _);
            crate::shader_module::create(&self.device, "relic-points-shader", &base, hook, patch)
        })
    }

    /// Compiles one pipeline of every shader variant.
    #[cfg(test)]
    pub(crate) fn compile_every_shader(&self) {
        for probe in [false, true] {
            self.pipeline(PointsPipelineKey {
                probe,
                textured: false,
                additive: false,
                depth_write: true,
            });
        }
    }

    /// Returns `(disc_vb, instance_vb, count)` for TAA reactive mask stamping.
    #[inline]
    pub(crate) fn reactive_buffers(&self) -> (&wgpu::Buffer, &wgpu::Buffer, u32) {
        (&self.disc_vertex_buf, &self.instance_buf, self.count)
    }

    fn pipeline(&self, key: PointsPipelineKey) -> &wgpu::RenderPipeline {
        let PointsPipelineKey {
            probe,
            textured,
            additive,
            depth_write,
        } = key;
        self.pipelines[usize::from(probe)][usize::from(textured)][usize::from(additive)]
            [usize::from(depth_write)]
        .get_or_init(|| {
            let shader = if self.use_lean_disc(probe, textured) {
                self.disc_lean_shader()
            } else {
                self.shader(probe)
            };
            let buffers = [
                Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<QuadVertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &QUAD_ATTRS,
                }),
                Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<PointInstance>() as u64,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &POINT_INSTANCE_ATTRS,
                }),
            ];
            let blend = if additive {
                ADDITIVE_BLENDING
            } else {
                wgpu::BlendState::ALPHA_BLENDING
            };
            let fs_entry = if textured { "fs_textured" } else { "fs_disc" };
            self.device
                .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("relic-points-pipeline"),
                    layout: Some(&self.pipeline_layouts[usize::from(probe)]),
                    vertex: wgpu::VertexState {
                        module: shader,
                        entry_point: Some("vs_main"),
                        compilation_options: Default::default(),
                        buffers: &buffers,
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: shader,
                        entry_point: Some(fs_entry),
                        compilation_options: Default::default(),
                        targets: &color_target(self.formats.color, Some(blend)),
                    }),
                    primitive: wgpu::PrimitiveState {
                        topology: wgpu::PrimitiveTopology::TriangleList,
                        cull_mode: None,
                        ..Default::default()
                    },
                    depth_stencil: self
                        .formats
                        .depth_state(depth_write, wgpu::CompareFunction::LessEqual),
                    multisample: self.formats.multisample(),
                    multiview_mask: self.multiview_mask,
                    cache: None,
                })
        })
    }

    #[inline]
    pub(crate) fn matches_target(
        &self,
        formats: TargetFormats,
        multiview_mask: Option<NonZeroU32>,
    ) -> bool {
        self.formats == formats && self.multiview_mask == multiview_mask
    }

    #[inline]
    pub(crate) fn has_pipeline(&self, key: PointsPipelineKey) -> bool {
        self.pipelines[usize::from(key.probe)][usize::from(key.textured)][usize::from(key.additive)]
            [usize::from(key.depth_write)]
        .get()
        .is_some()
    }

    pub(crate) fn warm_pipeline(&self, key: PointsPipelineKey) {
        let _ = self.pipeline(key);
    }

    pub(crate) fn compiled_pipeline_count(&self) -> usize {
        self.pipelines
            .iter()
            .flat_map(|a| a.iter())
            .flat_map(|b| b.iter())
            .flat_map(|c| c.iter())
            .filter(|slot| slot.get().is_some())
            .count()
    }

    /// Current point capacity before [`Self::ensure_capacity`] reallocates.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Number of points uploaded by the most recent [`Self::upload`].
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

    /// Creates a `@group(1)` texture bind group for textured particle draws.
    pub fn bind_texture(
        &self,
        device: &wgpu::Device,
        view: &wgpu::TextureView,
        sampler: &wgpu::Sampler,
    ) -> wgpu::BindGroup {
        create_texture_bg(device, &self.texture_bgl, view, sampler)
    }

    /// Grows the GPU point instance buffer (rounding up to the next power of two) when `needed`
    /// exceeds [`Self::capacity`].
    pub fn ensure_capacity(&mut self, device: &wgpu::Device, needed: usize) {
        if needed <= self.capacity {
            return;
        }
        let new_cap = needed.next_power_of_two().max(1);
        self.instance_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-points-instances"),
            size: (new_cap * std::mem::size_of::<PointInstance>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.capacity = new_cap;
    }

    /// Uploads camera basis uniforms, physical `viewport` pixel dimensions `[width_px, height_px]`,
    /// optional distance `fog`, and up to [`Self::capacity`] point instances. Returns the uploaded
    /// point count.
    pub fn upload(
        &mut self,
        queue: &wgpu::Queue,
        camera: &Camera,
        viewport: [f32; 2],
        fog: Option<Fog>,
        instances: &[PointInstance],
    ) -> u32 {
        let mut uploader = crate::upload::BufferUploader::from_queue(queue);
        self.upload_with(&mut uploader, camera, viewport, fog, instances)
    }

    /// Like [`Self::upload`], writing uniforms and instances through `uploader`.
    pub(crate) fn upload_with(
        &mut self,
        uploader: &mut crate::upload::BufferUploader<'_>,
        camera: &Camera,
        viewport: [f32; 2],
        fog: Option<Fog>,
        instances: &[PointInstance],
    ) -> u32 {
        self.upload_with_right(uploader, camera, None, viewport, fog, instances)
    }

    /// Like [`Self::upload_with`], populating right-eye uniforms for single-pass stereo multiview.
    pub(crate) fn upload_with_right(
        &mut self,
        uploader: &mut crate::upload::BufferUploader<'_>,
        camera: &Camera,
        right_camera: Option<&Camera>,
        viewport: [f32; 2],
        fog: Option<Fog>,
        instances: &[PointInstance],
    ) -> u32 {
        if !self.white_initialized {
            write_white_pixel(uploader.queue(), &self.white_texture);
            self.white_initialized = true;
        }
        let uniforms = PointsGpuUniforms::new(camera, right_camera, viewport, fog);
        uploader.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));
        let n = instances.len().min(self.capacity);
        if n > 0 {
            uploader.write_buffer(&self.instance_buf, 0, bytemuck::cast_slice(&instances[..n]));
        }
        self.count = n as u32;
        self.count
    }

    /// Updates only camera, viewport, and fog uniforms, retaining the previously uploaded GPU
    /// point instance buffer and [`Self::count`].
    pub(crate) fn upload_uniforms_only(
        &mut self,
        uploader: &mut crate::upload::BufferUploader<'_>,
        camera: &Camera,
        right_camera: Option<&Camera>,
        viewport: [f32; 2],
        fog: Option<Fog>,
    ) {
        if !self.white_initialized {
            write_white_pixel(uploader.queue(), &self.white_texture);
            self.white_initialized = true;
        }
        let uniforms = PointsGpuUniforms::new(camera, right_camera, viewport, fog);
        uploader.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));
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

    /// Convenience draw recording `0..self.count` as anti-aliased soft circular discs with standard
    /// alpha blending and `depth_write = false`.
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>) {
        self.draw_range(pass, 0..self.count, None, false, false);
    }

    /// Records a sub-range of uploaded points. Passing `texture_bg = None` shapes each point into
    /// an anti-aliased procedural circular disc; passing `Some(bg)` samples the bound custom
    /// particle texture directly.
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

    /// [`Self::draw_range`] whose points are lit by the scene's probe volume when `probe_lit`
    /// is set (see [`relic_core::PointsMaterial::with_probe_light`]).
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
        let textured = texture_bg.is_some();
        let probe = self.probe_light.applies(probe_lit);
        let pipeline = self.pipeline(PointsPipelineKey {
            probe,
            textured,
            additive,
            depth_write,
        });
        let tex_bg = texture_bg.unwrap_or(&self.white_bg);
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &self.uniform_bg, &[]);
        pass.set_bind_group(1, tex_bg, &[]);
        if probe {
            self.probe_light
                .bind_for_draw(pass, PROBE_SHADER.group, probe_lit);
        }
        if textured {
            pass.set_vertex_buffer(0, self.vertex_buf.slice(..));
            pass.set_vertex_buffer(1, self.instance_buf.slice(..));
            pass.set_index_buffer(self.index_buf.slice(..), wgpu::IndexFormat::Uint16);
            pass.draw_indexed(0..6, 0, start..end);
        } else {
            pass.set_vertex_buffer(0, self.disc_vertex_buf.slice(..));
            pass.set_vertex_buffer(1, self.instance_buf.slice(..));
            pass.draw(0..3, start..end);
        }
    }
}

fn create_texture_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    view: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("relic-points-texture-bg"),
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
    fn points_gpu_structs_are_16_byte_aligned() {
        assert_eq!(std::mem::size_of::<QuadVertex>(), 16);
        assert_eq!(std::mem::size_of::<QuadVertex>() % 16, 0);
        assert_eq!(std::mem::size_of::<PointInstance>(), 32);
        assert_eq!(std::mem::size_of::<PointInstance>() % 16, 0);
        assert_eq!(std::mem::size_of::<PointsUniforms>(), 144);
        assert_eq!(std::mem::size_of::<PointsUniforms>() % 16, 0);

        let w = PointInstance::world(Vec3::new(1.0, 2.0, 3.0), 0.75, [1.0; 4]);
        assert!((w.pos_size[3] - 0.75).abs() < 1e-6);
        assert_eq!(w.position(), Vec3::new(1.0, 2.0, 3.0));

        let px = PointInstance::screen_px(Vec3::ZERO, 12.0, [1.0; 4]);
        assert!((px.pos_size[3] + 12.0).abs() < 1e-6);
    }

    #[test]
    fn points_pass_renders_world_attenuated_and_constant_pixel_discs_with_circular_falloff() {
        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let (w, h) = (128_u32, 128_u32);
        let formats = TargetFormats::default();
        let target = OffscreenTarget::new(&gpu.device, w, h, formats);
        let mut points = PointsPass::new(&gpu.device, formats, 1);
        points.ensure_capacity(&gpu.device, 8);

        let cam = PerspectiveCamera::new(0.8, target.aspect(), 0.1, 100.0)
            .look_at(Vec3::new(0.0, 0.0, 6.0), Vec3::ZERO);
        let vp = [w as f32, h as f32];

        // 1. World-attenuated (`size > 0`): a near point at z = 3.0 covers far more pixels than
        //    the same world diameter at z = -12.0.
        let mut world_lit = [0_usize; 2];
        for (i, z) in [3.0_f32, -12.0_f32].into_iter().enumerate() {
            let inst = [PointInstance::world(
                Vec3::new(0.0, 0.0, z),
                1.2,
                [0.2, 0.7, 1.0, 1.0],
            )];
            points.upload(&gpu.queue, &cam, vp, None, &inst);
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            {
                let mut pass = target.begin(&mut enc, wgpu::Color::BLACK);
                points.draw(&mut pass);
            }
            gpu.queue.submit([enc.finish()]);
            let rgba = target
                .read_rgba(&gpu.device, &gpu.queue)
                .expect("world point readback");
            world_lit[i] = rgba
                .as_chunks::<4>()
                .0
                .iter()
                .filter(|px| px[2] > 20)
                .count();
        }
        assert!(
            world_lit[0] > world_lit[1] * 4 && world_lit[1] > 10,
            "world-attenuated point must shrink with distance (near={}, far={})",
            world_lit[0],
            world_lit[1]
        );

        // 2. Constant screen-space pixels (`size < 0`, 44px diameter): near (z = 3.0) and far
        //    (z = -18.0) render with nearly identical pixel area, and quad corners outside the
        //    disc radius stay dark while the center pixel is brightly lit.
        let mut screen_lit = [0_usize; 2];
        for (i, z) in [3.0_f32, -18.0_f32].into_iter().enumerate() {
            let inst = [PointInstance::screen_px(
                Vec3::new(0.0, 0.0, z),
                44.0,
                [1.0, 0.8, 0.2, 1.0],
            )];
            points.upload(&gpu.queue, &cam, vp, None, &inst);
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            {
                let mut pass = target.begin(&mut enc, wgpu::Color::BLACK);
                points.draw(&mut pass);
            }
            gpu.queue.submit([enc.finish()]);
            let rgba = target
                .read_rgba(&gpu.device, &gpu.queue)
                .expect("screen point readback");
            screen_lit[i] = rgba
                .as_chunks::<4>()
                .0
                .iter()
                .filter(|px| px[0] > 20)
                .count();

            let cx = w / 2;
            let cy = h / 2;
            let pixel = |x: u32, y: u32| -> [u8; 4] {
                let idx = ((y * w + x) * 4) as usize;
                [rgba[idx], rgba[idx + 1], rgba[idx + 2], rgba[idx + 3]]
            };
            let center = pixel(cx, cy);
            assert!(
                center[0] > 200 && center[1] > 150,
                "center of 44px disc should be brightly lit: {center:?}"
            );
            // Radius is 22px; corner offsets (±19, ±19) sit at distance ~26.9px > 22px (outside
            // the circular disc, inside the 44x44 bounding quad) and must remain unlit!
            for (dx, dy) in [(-19_i32, -19_i32), (19, -19), (-19, 19), (19, 19)] {
                let corner = pixel((cx as i32 + dx) as u32, (cy as i32 + dy) as u32);
                assert!(
                    corner[0] == 0 && corner[1] == 0 && corner[2] == 0,
                    "quad corner ({dx}, {dy}) must be discarded by circular falloff, got {corner:?}"
                );
            }
        }
        assert!(
            screen_lit[0] > 800,
            "expected 44px disc to cover >800 pixels, got {}",
            screen_lit[0]
        );
        assert!(
            screen_lit[0].abs_diff(screen_lit[1]) <= 40,
            "constant-pixel size must be distance-invariant (near={}, far={})",
            screen_lit[0],
            screen_lit[1]
        );

        // 3. Mix untextured procedural disc (`None`) and full-bleed custom textured square
        //    (`Some(&tex_bg)`) in the same render pass via `draw_range`.
        let solid_tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("test-point-tex"),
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
        gpu.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &solid_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &[0, 255, 128, 255],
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
        let solid_view = solid_tex.create_view(&Default::default());
        let solid_bg = points.bind_texture(&gpu.device, &solid_view, points.default_sampler());

        let mixed = [
            PointInstance::screen_px(Vec3::new(-1.2, 0.0, 0.0), 36.0, [1.0, 0.2, 0.2, 1.0]),
            PointInstance::screen_px(Vec3::new(1.2, 0.0, 0.0), 36.0, [1.0, 1.0, 1.0, 1.0]),
        ];
        points.upload(&gpu.queue, &cam, vp, None, &mixed);
        let mut mix_enc = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = target.begin(&mut mix_enc, wgpu::Color::BLACK);
            points.draw_range(&mut pass, 0..1, None, false, false);
            points.draw_range(&mut pass, 1..2, Some(&solid_bg), true, false);
        }
        gpu.queue.submit([mix_enc.finish()]);
        let mix_rgba = target
            .read_rgba(&gpu.device, &gpu.queue)
            .expect("mixed point pass readback");
        let green_tex_lit = mix_rgba
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| px[1] > 150 && px[0] < 30)
            .count();
        assert!(
            green_tex_lit > 1100,
            "full-bleed 36x36 textured point should cover ~1296 px, got {green_tex_lit}"
        );
    }

    #[test]
    fn points_multiview_wgsl_variants_have_unique_locations_and_compile() {
        use wgpu::naga::front::wgsl;
        use wgpu::naga::valid::{Capabilities, ValidationFlags, Validator};

        for probe in [false, true] {
            let base = probe_variant_wgsl(POINTS_WGSL, probe, PROBE_SHADER);
            let mv = patch_points_wgsl_for_multiview(&base);
            assert!(
                mv.contains("@location(7) @interpolate(flat) view_index: u32,"),
                "probe={probe}: missing @location(7) view_index"
            );
            assert!(
                mv.contains("@builtin(view_index) view_index: u32"),
                "probe={probe}: missing @builtin(view_index)"
            );
            let mv_mod = wgsl::parse_str(&mv).expect("parse multiview points WGSL");
            Validator::new(ValidationFlags::all(), Capabilities::MULTIVIEW)
                .validate(&mv_mod)
                .expect("validate multiview points WGSL");
            let vert_out = mv
                .split("struct VertOut {")
                .nth(1)
                .and_then(|s| s.split("};").next())
                .expect("VertOut block");
            let mut seen = std::collections::HashSet::new();
            for part in vert_out.split("@location(").skip(1) {
                let loc: u32 = part
                    .split(')')
                    .next()
                    .expect("closed @location")
                    .parse()
                    .expect("integer @location");
                assert!(
                    seen.insert(loc),
                    "duplicate @location({loc}) in PointsPass VertOut (probe={probe}):\n{vert_out}"
                );
            }
        }

        let Ok(gpu) =
            crate::GpuContext::headless_with(crate::GpuContextOptions::new().with_multiview(true))
        else {
            return;
        };
        if crate::supports_multiview(&gpu.device) {
            let _pass = PointsPass::new_with_multiview(
                &gpu.device,
                TargetFormats::single_sample(),
                16,
                NonZeroU32::new(0b11),
                None,
            );
        }
    }

    #[test]
    fn points_lean_disc_wgsl_f32_and_f16_validate() {
        use wgpu::naga::front::wgsl;
        use wgpu::naga::valid::{Capabilities, ValidationFlags, Validator};

        for (label, src, caps) in [
            ("f32", POINTS_DISC_LEAN_WGSL, Capabilities::empty()),
            (
                "f16",
                POINTS_DISC_LEAN_F16_WGSL,
                Capabilities::SHADER_FLOAT16,
            ),
        ] {
            let module = wgsl::parse_str(src).unwrap_or_else(|e| panic!("parse {label}: {e}"));
            Validator::new(ValidationFlags::all(), caps)
                .validate(&module)
                .unwrap_or_else(|e| panic!("validate {label}: {e}"));
        }
    }
}
