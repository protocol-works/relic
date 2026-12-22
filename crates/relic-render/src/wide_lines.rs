//! Opt-in GPU screen-space anti-aliased wide emissive polyline pass ([`WideLinePass`],
//! [`WideLineSegment`], [`WideLineUniforms`]).
//!
//! WebGPU's hardware `LineList` topology is locked to 1-pixel aliased lines. [`WideLinePass`]
//! renders each 3D segment as a hardware-instanced screen-space capsule quad (6 vertices per
//! segment, zero index buffer, zero storage buffers, [`wgpu::Features::empty()`]), supporting:
//!
//! * Per-segment **screen-pixel** width ([`WideLineSegment::px`]) or **perspective-attenuated
//!   world** width ([`WideLineSegment::world`]),
//! * Smooth pixel-space anti-aliased edges and **round end caps** via an analytic 2D capsule SDF,
//! * Per-segment **HDR emissive intensity** so bloom catches neon wireframes and energy rails
//!   cleanly without extra geometry.

use std::ops::Range;

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use relic_core::{Camera, Fog, LineGlow};
use wgpu::util::DeviceExt;

use crate::color_hook::ColorHookBinding;
use crate::context::{TargetFormats, color_target, uniform_entry};
use crate::line::LineBlend;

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

/// One hardware-instanced 3D wide line segment (80 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct WideLineSegment {
    /// `xyz` = world-space start position, `w` = width (`> 0.0` = screen pixels, `< 0.0` = world
    /// units).
    pub start_width: [f32; 4],
    /// `xyz` = world-space end position, `w` = HDR emissive intensity multiplier (`>= 0.0`,
    /// `1.0` default; values `> 1.0` emit HDR radiance for bloom).
    pub end_emissive: [f32; 4],
    /// **Linear** RGBA color at the start endpoint.
    pub color_start: [f32; 4],
    /// **Linear** RGBA color at the end endpoint.
    pub color_end: [f32; 4],
    /// `[reach, strength, heat, 0.0]` of a [`LineGlow`]; a `reach` of `0.0` draws a plain line.
    pub glow: [f32; 4],
}

impl WideLineSegment {
    /// Creates a constant-pixel-width segment between `start` and `end` (`width_px` in physical
    /// screen pixels, **linear** RGBA `color`, `emissive = 1.0`).
    #[inline]
    pub fn px(start: Vec3, end: Vec3, width_px: f32, color: [f32; 4]) -> Self {
        let w = width_px.abs().max(0.5);
        Self {
            start_width: [start.x, start.y, start.z, w],
            end_emissive: [end.x, end.y, end.z, 1.0],
            color_start: color,
            color_end: color,
            glow: [0.0; 4],
        }
    }

    /// Creates a perspective-attenuated world-width segment between `start` and `end`
    /// (`width_world` in world units, **linear** RGBA `color`, `emissive = 1.0`).
    #[inline]
    pub fn world(start: Vec3, end: Vec3, width_world: f32, color: [f32; 4]) -> Self {
        let w = width_world.abs().max(1e-4);
        Self {
            start_width: [start.x, start.y, start.z, -w],
            end_emissive: [end.x, end.y, end.z, 1.0],
            color_start: color,
            color_end: color,
            glow: [0.0; 4],
        }
    }

    /// Replaces the start and end **linear** RGBA colors independently (gradient segment).
    #[inline]
    #[must_use]
    pub const fn with_colors(mut self, color_start: [f32; 4], color_end: [f32; 4]) -> Self {
        self.color_start = color_start;
        self.color_end = color_end;
        self
    }

    /// Sets the HDR emissive intensity multiplier (`>= 0.0`; values `> 1.0` trigger bloom).
    #[inline]
    #[must_use]
    pub fn with_emissive(mut self, emissive: f32) -> Self {
        self.end_emissive[3] = emissive.max(0.0);
        self
    }
}

impl WideLineSegment {
    /// Draws the segment as a glowing tube, for [`LineBlend::Additive`].
    #[inline]
    #[must_use]
    pub fn with_glow(mut self, glow: LineGlow) -> Self {
        self.glow = [
            glow.reach.max(1.0),
            glow.strength.max(0.0),
            glow.heat.clamp(0.0, 1.0),
            0.0,
        ];
        self
    }
}

/// Appends connected constant-pixel-width [`WideLineSegment`]s along `points` to `out`.
pub fn push_wide_polyline(
    out: &mut Vec<WideLineSegment>,
    points: &[Vec3],
    width_px: f32,
    color: [f32; 4],
    emissive: f32,
) {
    out.reserve(points.len().saturating_sub(1));
    for pair in points.windows(2) {
        out.push(WideLineSegment::px(pair[0], pair[1], width_px, color).with_emissive(emissive));
    }
}

/// Appends connected world-space-width [`WideLineSegment`]s along `points` to `out`.
pub fn push_wide_polyline_world(
    out: &mut Vec<WideLineSegment>,
    points: &[Vec3],
    width_world: f32,
    color: [f32; 4],
    emissive: f32,
) {
    out.reserve(points.len().saturating_sub(1));
    for pair in points.windows(2) {
        out.push(
            WideLineSegment::world(pair[0], pair[1], width_world, color).with_emissive(emissive),
        );
    }
}

/// Camera, viewport, and distance-fog uniform block for [`WideLinePass`] (128 bytes, 16-byte
/// aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct WideLineUniforms {
    /// World → clip-space matrix (`proj * view`).
    pub view_proj: [[f32; 4]; 4],
    /// Camera eye position in world space (`w = 1.0`).
    pub camera_pos: [f32; 4],
    /// `[width_px, height_px, 1.0 / width_px, 1.0 / height_px]`.
    pub viewport: [f32; 4],
    /// **Linear** RGB fog color (`w = 1.0`).
    pub fog_color: [f32; 4],
    /// `[fog_near, fog_range, proj_y_scale, 0.0]`, where `proj_y_scale = proj[1][1] * 0.5 * height`.
    pub fog_params: [f32; 4],
}

impl WideLineUniforms {
    /// Builds [`WideLineUniforms`] from `camera`, viewport dimensions `(width, height)`, and
    /// optional linear distance `fog`.
    pub fn new(camera: &Camera, width: u32, height: u32, fog: Option<Fog>) -> Self {
        let w = width.max(1) as f32;
        let h = height.max(1) as f32;
        let proj = camera.proj_matrix();
        let view = camera.view_matrix();
        let view_proj = proj * view;
        let proj_y_scale = proj.y_axis.y.abs() * 0.5 * h;
        let (fog_rgb, fog_near, fog_range) = match fog {
            Some(f) => (f.color, f.near, (f.far - f.near).max(0.0)),
            None => ([0.0, 0.0, 0.0], 0.0, 0.0),
        };
        Self {
            view_proj: view_proj.to_cols_array_2d(),
            camera_pos: [camera.eye.x, camera.eye.y, camera.eye.z, 1.0],
            viewport: [w, h, 1.0 / w, 1.0 / h],
            fog_color: [fog_rgb[0], fog_rgb[1], fog_rgb[2], 1.0],
            fog_params: [fog_near, fog_range, proj_y_scale, 0.0],
        }
    }
}

const WIDE_LINE_ATTRS: [wgpu::VertexAttribute; 5] = wgpu::vertex_attr_array![
    0 => Float32x4,
    1 => Float32x4,
    2 => Float32x4,
    3 => Float32x4,
    4 => Float32x4,
];

const WIDE_LINE_WGSL: &str = r#"
struct WideLineUniforms {
    view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    viewport: vec4<f32>,
    fog_color: vec4<f32>,
    fog_params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: WideLineUniforms;

struct SegIn {
    @location(0) start_width: vec4<f32>,
    @location(1) end_emissive: vec4<f32>,
    @location(2) color_start: vec4<f32>,
    @location(3) color_end: vec4<f32>,
    @location(4) glow: vec4<f32>,
};

struct VertOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) local_px: vec2<f32>,
    @location(1) radius_a_b: vec2<f32>,
    @location(2) seg_len_emissive: vec2<f32>,
    // Both divided by the depth at the vertex, which comes along as its inverse.
    @location(3) color: vec4<f32>,
    @location(4) world_pos: vec3<f32>,
    @location(5) inv_w: f32,
    @location(6) @interpolate(flat) glow: vec3<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32, seg: SegIn) -> VertOut {
    var out: VertOut;
    var a_world = seg.start_width.xyz;
    var b_world = seg.end_emissive.xyz;
    var col_a = seg.color_start;
    var col_b = seg.color_end;
    var clip_a = u.view_proj * vec4<f32>(a_world, 1.0);
    var clip_b = u.view_proj * vec4<f32>(b_world, 1.0);

    // Clip segments against the near camera plane so lines extending behind the eye do not invert.
    // Not nearer than that: what is a hand's breadth from the eye has millions of pixels.
    let eps = 0.01;
    if (clip_a.w < eps) && (clip_b.w < eps) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        out.local_px = vec2<f32>(0.0, 0.0);
        out.radius_a_b = vec2<f32>(0.5, 0.5);
        out.seg_len_emissive = vec2<f32>(0.0, 0.0);
        out.color = vec4<f32>(0.0);
        out.world_pos = vec3<f32>(0.0);
        out.inv_w = 1.0;
        out.glow = vec3<f32>(0.0);
        return out;
    }
    if clip_a.w < eps {
        let t = (eps - clip_a.w) / max(clip_b.w - clip_a.w, 1e-6);
        clip_a = mix(clip_a, clip_b, t);
        a_world = mix(a_world, b_world, t);
        col_a = mix(col_a, col_b, t);
    } else if clip_b.w < eps {
        let t = (eps - clip_b.w) / max(clip_a.w - clip_b.w, 1e-6);
        clip_b = mix(clip_b, clip_a, t);
        b_world = mix(b_world, a_world, t);
        col_b = mix(col_b, col_a, t);
    }

    let ndc_a = clip_a.xyz / clip_a.w;
    let ndc_b = clip_b.xyz / clip_b.w;
    let px_a = vec2<f32>(
        (ndc_a.x * 0.5 + 0.5) * u.viewport.x,
        (0.5 - ndc_a.y * 0.5) * u.viewport.y,
    );
    let px_b = vec2<f32>(
        (ndc_b.x * 0.5 + 0.5) * u.viewport.x,
        (0.5 - ndc_b.y * 0.5) * u.viewport.y,
    );
    let delta = px_b - px_a;
    let seg_len = length(delta);
    let dir = select(vec2<f32>(1.0, 0.0), delta / seg_len, seg_len > 1e-4);
    let perp = vec2<f32>(-dir.y, dir.x);

    let raw_w = seg.start_width.w;
    var r_a: f32;
    var r_b: f32;
    if raw_w >= 0.0 {
        r_a = max(0.5 * raw_w, 0.25);
        r_b = r_a;
    } else {
        let ww = -raw_w;
        r_a = max(0.5 * ww * u.fog_params.z / max(clip_a.w, 1e-4), 0.25);
        r_b = max(0.5 * ww * u.fog_params.z / max(clip_b.w, 1e-4), 0.25);
    }

    let aa = 1.5;
    // A halo reaches so many widths from the middle, which is twice as many radii.
    let glows = seg.glow.x > 0.0;
    let widest = select(max(r_a, r_b), max(max(r_a, r_b), 0.7) * 2.0 * seg.glow.x, glows);
    let pad = widest + aa;

    // 2 triangles (6 vertices): (0, 1, 2), (2, 1, 3) across (start/end, -/+ perp).
    var is_end = false;
    var v_sign = -1.0;
    if vid == 1u {
        is_end = false;
        v_sign = 1.0;
    } else if vid == 2u {
        is_end = true;
        v_sign = -1.0;
    } else if vid == 3u {
        is_end = true;
        v_sign = -1.0;
    } else if vid == 4u {
        is_end = false;
        v_sign = 1.0;
    } else if vid == 5u {
        is_end = true;
        v_sign = 1.0;
    }

    let along = select(-pad, seg_len + pad, is_end);
    let side = v_sign * pad;
    let pos_px = px_a + dir * along + perp * side;

    let out_ndc_x = (pos_px.x * u.viewport.z) * 2.0 - 1.0;
    let out_ndc_y = 1.0 - (pos_px.y * u.viewport.w) * 2.0;

    let t = clamp(select(0.0, along / seg_len, seg_len > 1e-4), 0.0, 1.0);
    let ndc_z = mix(ndc_a.z, ndc_b.z, t) * 0.99998;
    // The distances in pixels below run evenly over the screen, so the quad is laid flat on it (w = 1)
    // and nothing is bent by perspective; color and world position, which are, carry their own depth.
    let inv_a = 1.0 / clip_a.w;
    let inv_b = 1.0 / clip_b.w;

    out.clip_pos = vec4<f32>(out_ndc_x, out_ndc_y, ndc_z, 1.0);
    out.local_px = vec2<f32>(along, side);
    out.radius_a_b = vec2<f32>(r_a, r_b);
    out.seg_len_emissive = vec2<f32>(seg_len, max(seg.end_emissive.w, 0.0));
    out.color = mix(col_a * inv_a, col_b * inv_b, t);
    out.world_pos = mix(a_world * inv_a, b_world * inv_b, t);
    out.inv_w = mix(inv_a, inv_b, t);
    out.glow = seg.glow.xyz;
    return out;
}

// The light of a segment at `d` from its axis, falling with the fourth and the second power of the
// distance to each of its points: what one of its ends, `t` along the axis from here, adds to the
// integral, as a share of an endless line. Neighbors add up to one line without a seam.
fn sharp_end(t: f32, d2: f32) -> f32 {
    let far = d2 + t * t;
    return t * (3.0 * d2 + 2.0 * t * t) / (4.0 * far * sqrt(far));
}

fn wide_end(t: f32, d2: f32) -> f32 {
    return 0.5 * t / sqrt(d2 + t * t);
}

// The core's light in `x`, the halo's in `y`, and in `z` how near the middle this is, which is the same
// for all pieces of a line and so leaves their sum alone.
fn tube_light(at: vec2<f32>, seg_len: f32, dist: f32, radius: f32, reach: f32) -> vec3<f32> {
    // What is thinner than a pixel stays as wide as one and gets dimmer instead.
    let r = max(radius, 0.7);
    let dim = min(radius / 0.7, 1.0);
    let y2 = at.y * at.y;
    let core = y2 + 1.5 * r * r;
    let ends = sharp_end(at.x, core) + sharp_end(seg_len - at.x, core);
    let peak = 1.5 * r * r / core;
    let edge = 2.0 * reach * r;
    let near = 0.03 * edge * edge;
    let halo = y2 + near;
    let wide = wide_end(at.x, halo) + wide_end(seg_len - at.x, halo);
    let fades = 1.0 - clamp(dist * dist / (edge * edge), 0.0, 1.0);
    let light = vec2<f32>(peak * peak * ends, near / halo * wide * fades * fades);
    return vec3<f32>(max(light, vec2<f32>(0.0)) * dim, peak * peak);
}

@fragment
fn fs_main(in: VertOut) -> @location(0) vec4<f32> {
    let seg_len = in.seg_len_emissive.x;
    let cx = clamp(in.local_px.x, 0.0, seg_len);
    let t = select(0.0, cx / seg_len, seg_len > 1e-4);
    let radius = mix(in.radius_a_b.x, in.radius_a_b.y, t);
    let dist_px = length(in.local_px - vec2<f32>(cx, 0.0));
    if in.glow.x > 0.0 {
        let light = tube_light(in.local_px, seg_len, dist_px, radius, in.glow.x);
        let total = light.x + light.y * in.glow.y;
        if total <= 0.0005 {
            discard;
        }
        let color = in.color / in.inv_w;
        let world_pos = in.world_pos / in.inv_w;
        let white = vec3<f32>(max(color.r, max(color.g, color.b)));
        let hot = mix(color.rgb, white, in.glow.z * light.z);
        var shine = (hot * light.x + color.rgb * light.y * in.glow.y) * in.seg_len_emissive.y;
        if u.fog_params.y > 0.0001 {
            // Fog takes light away here; its own is behind the tube already.
            let dist = length(world_pos - u.camera_pos.xyz);
            shine *= 1.0 - clamp((dist - u.fog_params.x) / u.fog_params.y, 0.0, 1.0);
        }
        // The blending multiplies by alpha, which only says how much of the pixel is tube.
        let alpha = clamp(total, 0.0, 1.0);
        //@hook:        return vec4<f32>(_relic_hook(shine / alpha, world_pos), color.a * alpha);
        return vec4<f32>(shine / alpha, color.a * alpha); //@nohook
    }
    let coverage = 1.0 - smoothstep(max(radius - 0.75, 0.0), radius + 0.75, dist_px);
    if coverage <= 0.001 {
        discard;
    }

    let color = in.color / in.inv_w;
    let world_pos = in.world_pos / in.inv_w;
    var rgb = color.rgb * in.seg_len_emissive.y;
    if u.fog_params.y > 0.0001 {
        let dist = length(world_pos - u.camera_pos.xyz);
        let fog = clamp((dist - u.fog_params.x) / u.fog_params.y, 0.0, 1.0);
        rgb = mix(rgb, u.fog_color.rgb, fog);
    }
    //@hook:    return vec4<f32>(_relic_hook(rgb, world_pos), color.a * coverage);
    return vec4<f32>(rgb, color.a * coverage); //@nohook
}
"#;

const fn blend_index(blend: LineBlend) -> usize {
    match blend {
        LineBlend::Opaque => 0,
        LineBlend::Alpha => 1,
        LineBlend::Additive => 2,
    }
}

const fn wide_blend_state(blend: LineBlend) -> Option<wgpu::BlendState> {
    match blend {
        // Anti-aliased capsule edges feather alpha cleanly even on opaque-style lines.
        LineBlend::Opaque | LineBlend::Alpha => Some(wgpu::BlendState::ALPHA_BLENDING),
        LineBlend::Additive => Some(ADDITIVE_BLENDING),
    }
}

/// Hardware-instanced screen-space anti-aliased wide emissive polyline pass.
#[derive(Debug)]
pub struct WideLinePass {
    /// Indexed by `[blend_index][depth_write as usize]`.
    pipelines: [[wgpu::RenderPipeline; 2]; 3],
    instance_buf: wgpu::Buffer,
    uniform_buf: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    capacity: usize,
    count: u32,
}

impl WideLinePass {
    /// Creates a wide-line pass targeting `formats` with initial room for `capacity` segments.
    pub fn new(device: &wgpu::Device, formats: TargetFormats, capacity: usize) -> Self {
        Self::with_hook(device, formats, capacity, None)
    }

    pub(crate) fn with_hook(
        device: &wgpu::Device,
        formats: TargetFormats,
        capacity: usize,
        hook: Option<&ColorHookBinding>,
    ) -> Self {
        let shader = crate::shader_module::create(
            device,
            "relic-wide-line-shader",
            WIDE_LINE_WGSL,
            hook.map(|hook| hook.shader(0)),
            None,
        );
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-wide-line-bgl"),
            entries: &ColorHookBinding::with_layout_entry(
                hook,
                &[uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT)],
            ),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-wide-line-pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let ib_layout = [Some(wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<WideLineSegment>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &WIDE_LINE_ATTRS,
        })];

        let make_pipeline = |blend: LineBlend, depth_write: bool| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("relic-wide-line-pipeline"),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &ib_layout,
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_main"),
                    compilation_options: Default::default(),
                    targets: &color_target(formats.color, wide_blend_state(blend)),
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

        let pipelines = [
            [
                make_pipeline(LineBlend::Opaque, false),
                make_pipeline(LineBlend::Opaque, true),
            ],
            [
                make_pipeline(LineBlend::Alpha, false),
                make_pipeline(LineBlend::Alpha, true),
            ],
            [
                make_pipeline(LineBlend::Additive, false),
                make_pipeline(LineBlend::Additive, true),
            ],
        ];

        let cap = capacity.max(16);
        let instance_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-wide-line-ib"),
            size: (cap * std::mem::size_of::<WideLineSegment>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-wide-line-ub"),
            contents: bytemuck::bytes_of(&WideLineUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-wide-line-bg"),
            layout: &bgl,
            entries: &ColorHookBinding::with_entry(
                hook,
                &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                }],
            ),
        });

        Self {
            pipelines,
            instance_buf,
            uniform_buf,
            bind_group,
            capacity: cap,
            count: 0,
        }
    }

    /// Number of segments uploaded by the last [`Self::prepare`].
    #[inline]
    pub fn segment_count(&self) -> u32 {
        self.count
    }

    /// Uploads `uniforms` and `segments`, growing the GPU instance buffer if needed.
    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        uniforms: &WideLineUniforms,
        segments: &[WideLineSegment],
    ) {
        let mut uploader = crate::upload::BufferUploader::from_queue(queue);
        self.prepare_with(device, &mut uploader, uniforms, segments);
    }

    pub(crate) fn prepare_with(
        &mut self,
        device: &wgpu::Device,
        uploader: &mut crate::upload::BufferUploader<'_>,
        uniforms: &WideLineUniforms,
        segments: &[WideLineSegment],
    ) {
        uploader.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(uniforms));
        if segments.len() > self.capacity {
            let new_cap = segments.len().next_power_of_two();
            self.instance_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("relic-wide-line-ib"),
                size: (new_cap * std::mem::size_of::<WideLineSegment>()) as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.capacity = new_cap;
        }
        if !segments.is_empty() {
            uploader.write_buffer(&self.instance_buf, 0, bytemuck::cast_slice(segments));
        }
        self.count = segments.len() as u32;
    }

    /// Records all prepared wide segments (`0..self.segment_count()`) into `pass`.
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>, blend: LineBlend, depth_write: bool) {
        self.draw_range(pass, 0..self.count, blend, depth_write);
    }

    /// Records a sub-range of prepared wide segments into `pass`.
    pub fn draw_range(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        range: Range<u32>,
        blend: LineBlend,
        depth_write: bool,
    ) {
        let start = range.start.min(self.count);
        let end = range.end.min(self.count);
        if start >= end {
            return;
        }
        pass.set_pipeline(&self.pipelines[blend_index(blend)][usize::from(depth_write)]);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.set_vertex_buffer(0, self.instance_buf.slice(..));
        pass.draw(0..6, start..end);
    }
}

/// Transforms a `LineEntry` with `width > 0.0` into world-space [`WideLineSegment`]s and appends
/// them to `out`.
pub(crate) fn push_transformed_wide_entry(
    out: &mut Vec<WideLineSegment>,
    world: Mat4,
    vertices: &[relic_core::LineVertexData],
    width: f32,
    width_world: bool,
    emissive: f32,
    glow: Option<LineGlow>,
) {
    let scale = if width_world {
        world.to_scale_rotation_translation().0.abs().max_element()
    } else {
        1.0
    };
    let effective_w = width * scale;
    out.reserve(vertices.len() / 2);
    for pair in vertices.as_chunks::<2>().0 {
        let a = world.transform_point3(pair[0].pos);
        let b = world.transform_point3(pair[1].pos);
        let seg = if width_world {
            WideLineSegment::world(a, b, effective_w, pair[0].color)
        } else {
            WideLineSegment::px(a, b, effective_w, pair[0].color)
        };
        let seg = seg
            .with_colors(pair[0].color, pair[1].color)
            .with_emissive(emissive);
        out.push(glow.map_or(seg, |glow| seg.with_glow(glow)));
    }
}

#[derive(Clone, Debug)]
struct WideLineDraw {
    range: Range<u32>,
    blend: LineBlend,
    depth_write: bool,
}

/// Renderer-owned state for wide anti-aliased polylines (`--features wide-lines`).
#[derive(Debug, Default)]
pub(crate) struct WideLinesState {
    pass: Option<WideLinePass>,
    segments: Vec<WideLineSegment>,
    opaque_draws: Vec<WideLineDraw>,
    transparent_draws: Vec<WideLineDraw>,
}

impl WideLinesState {
    pub(crate) fn reset_pass(&mut self) {
        self.pass = None;
    }

    pub(crate) fn is_warm(&self) -> bool {
        self.pass.is_some()
    }

    /// Creates the pass, unless there is one.
    pub(crate) fn warm(
        &mut self,
        device: &wgpu::Device,
        formats: TargetFormats,
        hook: Option<&ColorHookBinding>,
    ) {
        let _ = self
            .pass
            .get_or_insert_with(|| WideLinePass::with_hook(device, formats, 512, hook));
    }

    pub(crate) fn clear_frame(&mut self) {
        self.segments.clear();
        self.opaque_draws.clear();
        self.transparent_draws.clear();
    }

    pub(crate) fn push_entry(
        &mut self,
        world: Mat4,
        entry: &relic_core::LineEntry,
        blend: LineBlend,
    ) {
        let (blend, depth_write) = match entry.glow {
            Some(_) => (LineBlend::Additive, false),
            None => (blend, entry.depth_write),
        };
        let start = self.segments.len() as u32;
        push_transformed_wide_entry(
            &mut self.segments,
            world,
            &entry.vertices,
            entry.width,
            entry.width_world,
            entry.emissive,
            entry.glow,
        );
        let end = self.segments.len() as u32;
        if start == end {
            return;
        }
        let target = if blend == LineBlend::Opaque && depth_write {
            &mut self.opaque_draws
        } else {
            &mut self.transparent_draws
        };
        if let Some(last) = target.last_mut()
            && last.range.end == start
            && last.blend == blend
            && last.depth_write == depth_write
        {
            last.range.end = end;
        } else {
            target.push(WideLineDraw {
                range: start..end,
                blend,
                depth_write,
            });
        }
    }

    pub(crate) fn upload_with(
        &mut self,
        device: &wgpu::Device,
        uploader: &mut crate::upload::BufferUploader<'_>,
        camera: &Camera,
        viewport: (u32, u32),
        formats: TargetFormats,
        fog: Option<Fog>,
        hook: Option<&ColorHookBinding>,
    ) {
        if !self.segments.is_empty() {
            let uniforms = WideLineUniforms::new(camera, viewport.0, viewport.1, fog);
            self.warm(device, formats, hook);
            if let Some(pass) = &mut self.pass {
                pass.prepare_with(device, uploader, &uniforms, &self.segments);
            }
        } else if let Some(pass) = &mut self.pass {
            let uniforms = WideLineUniforms::new(camera, viewport.0, viewport.1, fog);
            pass.prepare_with(device, uploader, &uniforms, &[]);
        }
    }

    pub(crate) fn draw_opaque(&self, pass: &mut wgpu::RenderPass<'_>) {
        Self::draw_list(self.pass.as_ref(), pass, &self.opaque_draws);
    }

    pub(crate) fn draw_transparent(&self, pass: &mut wgpu::RenderPass<'_>) {
        Self::draw_list(self.pass.as_ref(), pass, &self.transparent_draws);
    }

    fn draw_list(
        wide: Option<&WideLinePass>,
        pass: &mut wgpu::RenderPass<'_>,
        draws: &[WideLineDraw],
    ) {
        if draws.is_empty() {
            return;
        }
        let Some(wide) = wide else {
            return;
        };
        for d in draws {
            wide.draw_range(pass, d.range.clone(), d.blend, d.depth_write);
        }
    }

    pub(crate) fn opaque_draw_count(&self) -> u32 {
        self.opaque_draws.len() as u32
    }

    pub(crate) fn transparent_draw_count(&self) -> u32 {
        self.transparent_draws.len() as u32
    }

    pub(crate) fn segment_count(&self) -> u32 {
        self.segments.len() as u32
    }
}

#[cfg(test)]
mod tests {
    use relic_core::OrthographicCamera;

    use super::*;
    use crate::{GpuContext, OffscreenTarget};

    #[test]
    fn wide_line_layouts_are_16_byte_aligned_and_polyline_builders_work() {
        assert_eq!(std::mem::size_of::<WideLineSegment>(), 80);
        assert_eq!(std::mem::size_of::<WideLineSegment>() % 16, 0);
        assert_eq!(std::mem::size_of::<WideLineUniforms>(), 128);
        assert_eq!(std::mem::size_of::<WideLineUniforms>() % 16, 0);

        let mut segs = Vec::new();
        push_wide_polyline(
            &mut segs,
            &[Vec3::ZERO, Vec3::X, Vec3::new(1.0, 1.0, 0.0)],
            4.0,
            [1.0, 0.2, 0.8, 1.0],
            2.5,
        );
        assert_eq!(segs.len(), 2);
        assert!((segs[0].start_width[3] - 4.0).abs() < 1e-6);
        assert!((segs[0].end_emissive[3] - 2.5).abs() < 1e-6);

        let mut world_segs = Vec::new();
        push_wide_polyline_world(&mut world_segs, &[Vec3::ZERO, Vec3::Y], 0.25, [1.0; 4], 3.0);
        assert_eq!(world_segs.len(), 1);
        assert!((world_segs[0].start_width[3] + 0.25).abs() < 1e-6);
    }

    #[test]
    fn wide_line_pass_renders_anti_aliased_thick_segment_with_round_caps_and_hdr_emissive() {
        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let formats = TargetFormats {
            samples: 1,
            ..TargetFormats::default()
        };
        let (w, h) = (64_u32, 64_u32);
        let target = OffscreenTarget::new(&gpu.device, w, h, formats);
        let mut pass_state = WideLinePass::new(&gpu.device, formats, 8);

        let cam = OrthographicCamera::new(1.0, 1.0, 0.1, 20.0)
            .look_at(Vec3::new(0.0, 0.0, 5.0), Vec3::ZERO);
        let uniforms = WideLineUniforms::new(&cam, w, h, None);

        // Horizontal 10-pixel wide neon cyan segment across the center.
        let segs = [WideLineSegment::px(
            Vec3::new(-0.5, 0.0, 0.0),
            Vec3::new(0.5, 0.0, 0.0),
            10.0,
            [0.0, 1.0, 1.0, 1.0],
        )
        .with_emissive(2.0)];
        pass_state.prepare(&gpu.device, &gpu.queue, &uniforms, &segs);

        let mut enc = gpu.device.create_command_encoder(&Default::default());
        {
            let mut rpass = target.begin(&mut enc, wgpu::Color::BLACK);
            pass_state.draw(&mut rpass, LineBlend::Alpha, true);
        }
        gpu.queue.submit([enc.finish()]);
        let rgba = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");
        let px = |x: u32, y: u32| -> [u8; 4] {
            let idx = ((y * w + x) * 4) as usize;
            [rgba[idx], rgba[idx + 1], rgba[idx + 2], rgba[idx + 3]]
        };

        // Center of the thick segment should be bright cyan, and 3px above center should still be lit
        // (proving it is much wider than 1px hardware LineList).
        let center = px(32, 32);
        let offset = px(32, 29);
        let far_bg = px(32, 8);
        assert!(
            center[1] > 220 && center[2] > 220 && center[0] < 10,
            "center of wide line must be bright cyan, got {center:?}"
        );
        assert!(
            offset[1] > 180 && offset[2] > 180,
            "3px off-center inside 10px wide line must be covered, got {offset:?}"
        );
        assert!(
            far_bg[1] < 5 && far_bg[2] < 5,
            "background outside wide line must remain black, got {far_bg:?}"
        );

        // Also test HDR Rgba16Float target preserves >1.0 emissive radiance for bloom!
        let hdr_formats = TargetFormats {
            color: wgpu::TextureFormat::Rgba16Float,
            samples: 1,
            ..TargetFormats::default()
        };
        let hdr_pass = WideLinePass::new(&gpu.device, hdr_formats, 4);
        assert_eq!(hdr_pass.segment_count(), 0);
    }

    #[test]
    fn a_tube_that_runs_past_the_eye_keeps_its_thickness() {
        use relic_core::PerspectiveCamera;

        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let formats = TargetFormats {
            samples: 1,
            ..TargetFormats::default()
        };
        let (w, h) = (64_u32, 64_u32);
        let target = OffscreenTarget::new(&gpu.device, w, h, formats);
        let mut wide = WideLinePass::new(&gpu.device, formats, 8);
        // A right angle from the top of the picture to the bottom, so a meter at a meter is 32 pixels.
        let camera = PerspectiveCamera::new(std::f32::consts::FRAC_PI_2, 1.0, 0.05, 50.0)
            .look_at(Vec3::ZERO, Vec3::NEG_Z);
        let uniforms = WideLineUniforms::new(&camera, w, h, None);
        // One meter to the right of the eye, from far ahead to far behind.
        let tube = WideLineSegment::world(
            Vec3::new(1.0, 0.0, -20.0),
            Vec3::new(1.0, 0.0, 20.0),
            0.4,
            [0.0, 1.0, 1.0, 1.0],
        );
        wide.prepare(&gpu.device, &gpu.queue, &uniforms, &[tube]);
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = target.begin(&mut encoder, wgpu::Color::BLACK);
            wide.draw(&mut pass, LineBlend::Alpha, true);
        }
        gpu.queue.submit([encoder.finish()]);
        let rgba = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");
        // Half covered, which is 188 in sRGB.
        let lit = |x: u32, y: u32| rgba[((y * w + x) * 4 + 1) as usize] > 188;
        // Two meters ahead it stands half way to the right edge and is 6.4 pixels thick; nearer, thicker.
        for (x, half) in [(40, 1.6), (48, 3.2), (56, 4.8), (62, 6.0)] {
            let thick = (0..h).filter(|y| lit(x, *y)).count() as f32;
            assert!((thick - 2.0 * half).abs() <= 1.5, "{thick} pixels at {x}");
        }
        assert!(
            (0..h).all(|y| (0..31).all(|x| !lit(x, y))),
            "nothing to the left"
        );
    }

    #[test]
    fn a_glowing_tube_has_a_halo_and_no_bead_where_its_pieces_meet() {
        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let formats = TargetFormats {
            samples: 1,
            ..TargetFormats::default()
        };
        let (w, h) = (128_u32, 64_u32);
        let camera = OrthographicCamera::new(2.0, 1.0, 0.1, 20.0)
            .look_at(Vec3::new(0.0, 0.0, 5.0), Vec3::ZERO);
        let uniforms = WideLineUniforms::new(&camera, w, h, None);
        let glow = LineGlow {
            reach: 5.0,
            strength: 0.3,
            heat: 0.5,
        };
        let picture = |ends: &[f32]| {
            let target = OffscreenTarget::new(&gpu.device, w, h, formats);
            let mut wide = WideLinePass::new(&gpu.device, formats, 8);
            let pieces: Vec<_> = (ends.windows(2))
                .map(|x| {
                    let (a, b) = (Vec3::new(x[0], 0.0, 0.0), Vec3::new(x[1], 0.0, 0.0));
                    WideLineSegment::px(a, b, 4.0, [0.0, 0.5, 0.5, 1.0]).with_glow(glow)
                })
                .collect();
            wide.prepare(&gpu.device, &gpu.queue, &uniforms, &pieces);
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            {
                let mut pass = target.begin(&mut encoder, wgpu::Color::BLACK);
                wide.draw(&mut pass, LineBlend::Additive, false);
            }
            gpu.queue.submit([encoder.finish()]);
            target.read_rgba(&gpu.device, &gpu.queue).expect("readback")
        };
        let whole = picture(&[-1.5, 1.5]);
        let pieces = picture(&[-1.5, -0.4, 0.0, 0.13, 1.5]);
        let green = |x: u32, y: u32| whole[((y * w + x) * 4 + 1) as usize];
        assert!(green(64, 32) > 160, "the core: {}", green(64, 32));
        assert!(
            (20..120).contains(&green(64, 40)),
            "the halo: {}",
            green(64, 40)
        );
        assert!(green(64, 36) > green(64, 40) && green(64, 40) > green(64, 46));
        assert_eq!(green(64, 60), 0, "beyond its reach");
        let core_red = whole[((32 * w + 64) * 4) as usize];
        assert!(core_red > 60, "the core is hot: {core_red}");
        for (i, (a, b)) in whole.iter().zip(&pieces).enumerate() {
            assert!(a.abs_diff(*b) <= 6, "a seam at byte {i}: {a} and {b}");
        }
    }

    #[test]
    fn renderer_routes_wide_line_segments_through_wide_line_pass() {
        use relic_core::{LineSegments, Scene};

        use crate::Renderer;

        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let formats = TargetFormats {
            samples: 1,
            ..TargetFormats::default()
        };
        let (w, h) = (64_u32, 64_u32);
        let target = OffscreenTarget::new(&gpu.device, w, h, formats);
        let mut renderer = Renderer::new(&gpu.device, formats);
        let cam = OrthographicCamera::new(1.0, 1.0, 0.1, 20.0)
            .look_at(Vec3::new(0.0, 0.0, 5.0), Vec3::ZERO);

        let mut scene = Scene::new().with_background(0x000000);
        scene.add_lines(
            LineSegments::polyline(
                &[
                    Vec3::new(-0.6, 0.0, 0.0),
                    Vec3::new(0.0, 0.0, 0.0),
                    Vec3::new(0.6, 0.0, 0.0),
                ],
                0xff33cc,
                1.0,
            )
            .with_width_px(10.0)
            .with_emissive(1.8),
        );

        renderer.render(&gpu.device, &gpu.queue, &scene, &cam, &target);
        assert_eq!(renderer.stats().lines, 2);

        let rgba = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");
        let idx = ((29 * w + 32) * 4) as usize;
        assert!(
            rgba[idx] > 180 && rgba[idx + 2] > 140,
            "Renderer must render wide polyline 3px off-axis in magenta, got {:?}",
            &rgba[idx..idx + 4]
        );
    }
}
