//! Hardware 3D line-segment pass ([`LinePass`], [`LineVertex`], [`LineBlend`]) for grids,
//! coordinate axes, rays, and mesh wireframe overlays.

use std::ops::Range;
use std::sync::OnceLock;

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use relic_core::{Camera, Fog};
use wgpu::util::DeviceExt;

use crate::color_hook::ColorHookBinding;
use crate::context::{TargetFormats, color_target, supports_shader_f16, uniform_entry};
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

/// Blending mode for [`LinePass`] (and shared primitive draw modes via [`PrimBlendMode`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum LineBlend {
    /// Unblended opaque output.
    #[default]
    Opaque,
    /// Standard straight-alpha compositing (`SrcAlpha`, `OneMinusSrcAlpha`).
    Alpha,
    /// Glow-accumulating additive compositing (`SrcAlpha`, `One`).
    Additive,
}

impl LineBlend {
    const fn index(self) -> usize {
        match self {
            Self::Opaque => 0,
            Self::Alpha => 1,
            Self::Additive => 2,
        }
    }

    const fn blend_state(self) -> Option<wgpu::BlendState> {
        match self {
            Self::Opaque => None,
            Self::Alpha => Some(wgpu::BlendState::ALPHA_BLENDING),
            Self::Additive => Some(ADDITIVE_BLENDING),
        }
    }
}

/// Shared primitive blend mode alias used across billboard, line, and point passes.
pub type PrimBlendMode = LineBlend;

/// One 3D line-segment endpoint vertex (32 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct LineVertex {
    /// `xyz` = world position, `w` = fog weight (`0.0..=1.0`, `1.0` default).
    pub pos_fog: [f32; 4],
    /// **Linear** RGBA color at this endpoint.
    pub color: [f32; 4],
}

impl LineVertex {
    /// Creates a fogged (`w = 1.0`) line endpoint at `pos` with **linear** RGBA `color`.
    #[inline]
    pub const fn new(pos: Vec3, color: [f32; 4]) -> Self {
        Self {
            pos_fog: [pos.x, pos.y, pos.z, 1.0],
            color,
        }
    }

    /// Sets the distance fog weight (`0.0..=1.0`).
    #[inline]
    #[must_use]
    pub fn with_fog(mut self, fog: f32) -> Self {
        self.pos_fog[3] = fog.clamp(0.0, 1.0);
        self
    }

    /// Excludes this vertex from distance fog (`fog = 0.0`).
    #[inline]
    #[must_use]
    pub const fn unfogged(mut self) -> Self {
        self.pos_fog[3] = 0.0;
        self
    }

    /// World-space position of this endpoint.
    #[inline]
    pub fn position(&self) -> Vec3 {
        Vec3::new(self.pos_fog[0], self.pos_fog[1], self.pos_fog[2])
    }
}

/// Transforms local 3D line `segments` by `world` and appends pairs of [`LineVertex`] endpoints
/// with **linear** RGBA `color` and `fog` weight (`0.0..=1.0`) to `out`.
pub fn push_transformed_segments(
    out: &mut Vec<LineVertex>,
    world: Mat4,
    segments: &[[Vec3; 2]],
    color: [f32; 4],
    fog: f32,
) {
    let fog_w = fog.clamp(0.0, 1.0);
    out.reserve(segments.len() * 2);
    for &[a, b] in segments {
        let wa = world.transform_point3(a);
        let wb = world.transform_point3(b);
        out.push(LineVertex {
            pos_fog: [wa.x, wa.y, wa.z, fog_w],
            color,
        });
        out.push(LineVertex {
            pos_fog: [wb.x, wb.y, wb.z, fog_w],
            color,
        });
    }
}

/// Camera and distance-fog uniform block for [`LinePass`] (112 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct LineUniforms {
    /// World → clip matrix.
    pub view_proj: [[f32; 4]; 4],
    /// Camera eye position in world space (`w = 1.0`).
    pub camera_pos: [f32; 4],
    /// **Linear** RGB fog color (`w = 1.0`).
    pub fog_color: [f32; 4],
    /// `[fog_near, fog_range, 0.0, 0.0]`.
    pub fog_params: [f32; 4],
}

impl LineUniforms {
    /// Builds [`LineUniforms`] from `camera` and optional linear distance `fog`.
    pub fn new(camera: &Camera, fog: Option<Fog>) -> Self {
        let (fog_rgb, fog_near, fog_range) = match fog {
            Some(f) => (f.color, f.near, (f.far - f.near).max(0.0)),
            None => ([0.0, 0.0, 0.0], 0.0, 0.0),
        };
        Self {
            view_proj: camera.view_proj().to_cols_array_2d(),
            camera_pos: [camera.eye.x, camera.eye.y, camera.eye.z, 1.0],
            fog_color: [fog_rgb[0], fog_rgb[1], fog_rgb[2], 1.0],
            fog_params: [fog_near, fog_range, 0.0, 0.0],
        }
    }
}

/// Where the probe variant of the shader reads the scene's probes: at each end of a segment,
/// blended along it.
const PROBE_SHADER: ProbeShader = ProbeShader {
    group: 1,
    first_location: 3,
    sample_at: "world_pos",
    flat: false,
};

const LINE_ATTRS: [wgpu::VertexAttribute; 2] =
    wgpu::vertex_attr_array![0 => Float32x4, 1 => Float32x4];

const LINE_WGSL: &str = r#"
struct LineUniforms {
    view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    fog_color: vec4<f32>,
    fog_params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: LineUniforms;

struct VertIn {
    @location(0) pos_fog: vec4<f32>,
    @location(1) color: vec4<f32>,
};

struct VertOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) color: vec4<f32>,
    @location(2) fog_weight: f32,
    //PROBE_VARYINGS
};

@vertex
fn vs_main(v: VertIn) -> VertOut {
    let world_pos = v.pos_fog.xyz;
    var clip = u.view_proj * vec4<f32>(world_pos, 1.0);
    // WebGPU forbids hardware `DepthBiasState` on `LineList` pipelines; a subtle homogeneous
    // negative depth scale (~2e-5) keeps coplanar wireframe overlays visible over solid triangles
    // without disturbing near-plane frustum clipping for lines extending behind the camera.
    clip.z = clip.z * 0.99998;

    var out: VertOut;
    out.clip_pos = clip;
    out.world_pos = world_pos;
    out.color = v.color;
    out.fog_weight = v.pos_fog.w;
    //PROBE_VERTEX
    return out;
}

@fragment
fn fs_main(in: VertOut) -> @location(0) vec4<f32> {
    var rgb = in.color.rgb;
    if u.fog_params.y > 0.0001 && in.fog_weight > 0.0 {
        let dist = length(in.world_pos - u.camera_pos.xyz);
        let fog = clamp((dist - u.fog_params.x) / u.fog_params.y, 0.0, 1.0)
            * clamp(in.fog_weight, 0.0, 1.0);
        rgb = mix(rgb, u.fog_color.rgb/*PROBE_FOG*/, fog);
    }
    //@hook:    return vec4<f32>(_relic_hook(rgb, in.world_pos), in.color.a);
    return vec4<f32>(rgb, in.color.a); //@nohook
}
"#;

const LINE_NO_FOG_WGSL: &str = r#"
struct LineUniforms {
    view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    fog_color: vec4<f32>,
    fog_params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: LineUniforms;

struct VertIn {
    @location(0) pos_fog: vec4<f32>,
    @location(1) color: vec4<f32>,
};

struct VertOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) color: vec4<f32>,
};

@vertex
fn vs_main(v: VertIn) -> VertOut {
    var clip = u.view_proj * vec4<f32>(v.pos_fog.xyz, 1.0);
    clip.z = clip.z * 0.99998;
    var out: VertOut;
    out.clip_pos = clip;
    out.color = v.color;
    return out;
}

@fragment
fn fs_main(in: VertOut) -> @location(0) vec4<f32> {
    return in.color;
}
"#;

const LINE_NO_FOG_F16_WGSL: &str = r#"enable f16;

struct LineUniforms {
    view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    fog_color: vec4<f32>,
    fog_params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: LineUniforms;

struct VertIn {
    @location(0) pos_fog: vec4<f32>,
    @location(1) color: vec4<f32>,
};

struct VertOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) color: vec4<f16>,
};

@vertex
fn vs_main(v: VertIn) -> VertOut {
    var clip = u.view_proj * vec4<f32>(v.pos_fog.xyz, 1.0);
    clip.z = clip.z * 0.99998;
    var out: VertOut;
    out.clip_pos = clip;
    out.color = vec4<f16>(v.color);
    return out;
}

@fragment
fn fs_main(in: VertOut) -> @location(0) vec4<f32> {
    return vec4<f32>(in.color);
}
"#;

/// Hardware [`wgpu::PrimitiveTopology::LineList`] pass for 3D line segments, grids, axes, and
/// wireframe overlays.
#[derive(Debug)]
pub struct LinePass {
    device: wgpu::Device,
    formats: TargetFormats,
    hook: Option<ColorHookBinding>,
    /// `[0]` = lean no-fog/no-probe shader, `[1]` = fog (no-probe), `[2]` = probe + fog.
    shaders: [OnceLock<wgpu::ShaderModule>; 3],
    layouts: [wgpu::PipelineLayout; 2],
    /// Indexed by `[shader_idx][blend.index()][depth_write as usize]`, compiled lazily on first use.
    pipelines: [[[OnceLock<wgpu::RenderPipeline>; 2]; 3]; 3],
    probe_light: ProbeLightGroup,
    vertex_buf: wgpu::Buffer,
    uniform_buf: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    capacity: usize,
    count: u32,
    has_fog: bool,
}

impl LinePass {
    /// Builds the line-segment pass for `formats` with initial room for `capacity` vertices
    /// (rounded up to at least 2 even vertices).
    pub fn new(device: &wgpu::Device, formats: TargetFormats, capacity: usize) -> Self {
        Self::with_hook(device, formats, capacity, None)
    }

    pub(crate) fn with_hook(
        device: &wgpu::Device,
        formats: TargetFormats,
        capacity: usize,
        hook: Option<&ColorHookBinding>,
    ) -> Self {
        let probe_light = ProbeLightGroup::new(device, wgpu::ShaderStages::VERTEX);
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-line-bgl"),
            entries: &ColorHookBinding::with_layout_entry(
                hook,
                &[uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT)],
            ),
        });
        let layouts = [None, Some(probe_light.layout())].map(|probe_bgl| {
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("relic-line-pl"),
                bind_group_layouts: &[Some(&bgl), probe_bgl]
                    [..if probe_bgl.is_some() { 2 } else { 1 }],
                immediate_size: 0,
            })
        });

        let capacity = (capacity.div_ceil(2) * 2).max(2);
        let vertex_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-line-vb"),
            size: (capacity * std::mem::size_of::<LineVertex>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-line-uniforms"),
            contents: bytemuck::bytes_of(&LineUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-line-bg"),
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
            device: device.clone(),
            formats,
            hook: hook.cloned(),
            shaders: std::array::from_fn(|_| OnceLock::new()),
            layouts,
            pipelines: std::array::from_fn(|_| {
                std::array::from_fn(|_| std::array::from_fn(|_| OnceLock::new()))
            }),
            probe_light,
            vertex_buf,
            uniform_buf,
            bind_group,
            capacity,
            count: 0,
            has_fog: false,
        }
    }

    fn shader_index(&self, has_fog: bool, probe: bool) -> usize {
        if probe {
            2
        } else if has_fog || self.hook.is_some() {
            1
        } else {
            0
        }
    }

    /// Pre-compiles the shader and render pipeline for `(has_fog, probe, blend, depth_write)` so
    /// [`crate::Renderer::warm_scene`] avoids first-frame pipeline compilation hitches.
    pub(crate) fn warm_pipeline(
        &self,
        has_fog: bool,
        probe: bool,
        blend: LineBlend,
        depth_write: bool,
    ) {
        let shader_idx = self.shader_index(has_fog, probe);
        let _ = self.pipeline(shader_idx, blend, depth_write);
    }

    fn shader(&self, shader_idx: usize) -> &wgpu::ShaderModule {
        self.shaders[shader_idx].get_or_init(|| {
            let source = match shader_idx {
                0 if self.hook.is_none() => {
                    if supports_shader_f16(&self.device) {
                        LINE_NO_FOG_F16_WGSL.to_owned()
                    } else {
                        LINE_NO_FOG_WGSL.to_owned()
                    }
                }
                0 | 1 => probe_variant_wgsl(LINE_WGSL, false, PROBE_SHADER),
                _ => probe_variant_wgsl(LINE_WGSL, true, PROBE_SHADER),
            };
            let hook = self.hook.as_ref().map(|hook| hook.shader(0));
            crate::shader_module::create(&self.device, "relic-line-shader", &source, hook, None)
        })
    }

    fn pipeline(
        &self,
        shader_idx: usize,
        blend: LineBlend,
        depth_write: bool,
    ) -> &wgpu::RenderPipeline {
        self.pipelines[shader_idx][blend.index()][usize::from(depth_write)].get_or_init(|| {
            let shader = self.shader(shader_idx);
            let layout_idx = usize::from(shader_idx == 2);
            let vb_layout = [Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<LineVertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &LINE_ATTRS,
            })];
            self.device
                .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("relic-line-pipeline"),
                    layout: Some(&self.layouts[layout_idx]),
                    vertex: wgpu::VertexState {
                        module: shader,
                        entry_point: Some("vs_main"),
                        compilation_options: Default::default(),
                        buffers: &vb_layout,
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: shader,
                        entry_point: Some("fs_main"),
                        compilation_options: Default::default(),
                        targets: &color_target(self.formats.color, blend.blend_state()),
                    }),
                    primitive: wgpu::PrimitiveState {
                        topology: wgpu::PrimitiveTopology::LineList,
                        cull_mode: None,
                        ..Default::default()
                    },
                    depth_stencil: self
                        .formats
                        .depth_state(depth_write, wgpu::CompareFunction::LessEqual),
                    multisample: self.formats.multisample(),
                    multiview_mask: None,
                    cache: None,
                })
        })
    }

    /// Current vertex capacity before [`Self::ensure_capacity`] reallocates.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Number of line vertices uploaded by the most recent [`Self::upload`] (always even).
    pub fn count(&self) -> u32 {
        self.count
    }

    /// Grows the GPU vertex buffer (rounding up to an even power of two) when `needed_vertices`
    /// exceeds [`Self::capacity`].
    pub fn ensure_capacity(&mut self, device: &wgpu::Device, needed_vertices: usize) {
        if needed_vertices <= self.capacity {
            return;
        }
        let new_cap = needed_vertices.next_power_of_two().max(2);
        self.vertex_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-line-vb"),
            size: (new_cap * std::mem::size_of::<LineVertex>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.capacity = new_cap;
    }

    /// Uploads camera uniforms, optional distance fog, and line endpoint `vertices` (clamped to an
    /// even vertex count `n / 2 * 2` within [`Self::capacity`]). Returns the uploaded vertex count.
    pub fn upload(
        &mut self,
        queue: &wgpu::Queue,
        camera: &Camera,
        fog: Option<Fog>,
        vertices: &[LineVertex],
    ) -> u32 {
        let mut uploader = crate::upload::BufferUploader::from_queue(queue);
        self.upload_with(&mut uploader, camera, fog, vertices)
    }

    /// Like [`Self::upload`], writing uniforms and vertices through `uploader`.
    pub(crate) fn upload_with(
        &mut self,
        uploader: &mut crate::upload::BufferUploader<'_>,
        camera: &Camera,
        fog: Option<Fog>,
        vertices: &[LineVertex],
    ) -> u32 {
        let uniforms = LineUniforms::new(camera, fog);
        self.has_fog = uniforms.fog_params[1] > 0.0001;
        uploader.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));
        let n = (vertices.len().min(self.capacity)) / 2 * 2;
        if n > 0 {
            uploader.write_buffer(&self.vertex_buf, 0, bytemuck::cast_slice(&vertices[..n]));
        }
        self.count = n as u32;
        self.count
    }

    /// Updates only camera and fog uniforms, retaining the previously uploaded GPU vertex buffer
    /// and [`Self::count`].
    pub(crate) fn upload_uniforms_only(
        &mut self,
        uploader: &mut crate::upload::BufferUploader<'_>,
        camera: &Camera,
        fog: Option<Fog>,
    ) {
        let uniforms = LineUniforms::new(camera, fog);
        self.has_fog = uniforms.fog_params[1] > 0.0001;
        uploader.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));
    }

    /// Points the pass at the scene's probe volume for this frame (`None` leaves the fog as it
    /// is) and says whether the fog over the lines takes its light.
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

    /// Convenience draw recording `0..self.count` with [`LineBlend::Alpha`] and `depth_write = false`.
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>) {
        self.draw_range(pass, 0..self.count, LineBlend::Alpha, false);
    }

    /// Records a sub-range of uploaded line vertices (clamped to even segment boundaries) using
    /// `blend` and `depth_write`.
    pub fn draw_range(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        vertex_range: Range<u32>,
        blend: LineBlend,
        depth_write: bool,
    ) {
        let start = (vertex_range.start.min(self.count)) / 2 * 2;
        let end = (vertex_range.end.min(self.count)) / 2 * 2;
        if start >= end {
            return;
        }
        let probe = self.probe_light.applies(false);
        let shader_idx = self.shader_index(self.has_fog, probe);
        let pipeline = self.pipeline(shader_idx, blend, depth_write);
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        if probe {
            self.probe_light
                .bind_for_draw(pass, PROBE_SHADER.group, false);
        }
        pass.set_vertex_buffer(0, self.vertex_buf.slice(..));
        pass.draw(start..end, 0..1);
    }
}

#[cfg(test)]
mod tests {
    use relic_core::PerspectiveCamera;

    use super::*;
    use crate::{GpuContext, InstanceData, InstancedMeshPass, Lighting, OffscreenTarget};

    #[test]
    fn line_gpu_structs_are_16_byte_aligned_and_segments_transform() {
        assert_eq!(std::mem::size_of::<LineVertex>(), 32);
        assert_eq!(std::mem::size_of::<LineVertex>() % 16, 0);
        assert_eq!(std::mem::size_of::<LineUniforms>(), 112);
        assert_eq!(std::mem::size_of::<LineUniforms>() % 16, 0);

        let mut out = Vec::new();
        let world =
            Mat4::from_translation(Vec3::new(1.0, 2.0, 3.0)) * Mat4::from_scale(Vec3::splat(2.0));
        push_transformed_segments(
            &mut out,
            world,
            &[[Vec3::ZERO, Vec3::X]],
            [0.2, 0.8, 1.0, 0.75],
            0.5,
        );
        assert_eq!(out.len(), 2);
        assert!((out[0].position() - Vec3::new(1.0, 2.0, 3.0)).length() < 1e-6);
        assert!((out[1].position() - Vec3::new(3.0, 2.0, 3.0)).length() < 1e-6);
        assert!((out[0].pos_fog[3] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn line_pass_renders_3d_segments_and_wireframe_box_edges() {
        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let (w, h) = (128_u32, 96_u32);
        let formats = TargetFormats::default();
        let target = OffscreenTarget::new(&gpu.device, w, h, formats);
        let mut lines = LinePass::new(&gpu.device, formats, 4);

        // 12 edges of a unit cube [-0.8, 0.8]^3 plus a diagonal segment.
        let e = 0.8_f32;
        let corners = [
            Vec3::new(-e, -e, -e),
            Vec3::new(e, -e, -e),
            Vec3::new(e, e, -e),
            Vec3::new(-e, e, -e),
            Vec3::new(-e, -e, e),
            Vec3::new(e, -e, e),
            Vec3::new(e, e, e),
            Vec3::new(-e, e, e),
        ];
        let box_edges = [
            [corners[0], corners[1]],
            [corners[1], corners[2]],
            [corners[2], corners[3]],
            [corners[3], corners[0]],
            [corners[4], corners[5]],
            [corners[5], corners[6]],
            [corners[6], corners[7]],
            [corners[7], corners[4]],
            [corners[0], corners[4]],
            [corners[1], corners[5]],
            [corners[2], corners[6]],
            [corners[3], corners[7]],
        ];

        let mut verts = Vec::new();
        push_transformed_segments(
            &mut verts,
            Mat4::IDENTITY,
            &box_edges,
            [0.1, 1.0, 0.3, 1.0],
            1.0,
        );
        // Append an odd trailing vertex to verify `upload` clamps cleanly to even pairs.
        verts.push(LineVertex::new(Vec3::ZERO, [1.0; 4]).unfogged());

        lines.ensure_capacity(&gpu.device, verts.len());
        let cam = PerspectiveCamera::new(0.75, target.aspect(), 0.1, 40.0)
            .look_at(Vec3::new(2.2, 1.8, 3.4), Vec3::ZERO);
        let uploaded = lines.upload(&gpu.queue, &cam, None, &verts);
        assert_eq!(uploaded, 24);

        let mut enc = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = target.begin(&mut enc, wgpu::Color::BLACK);
            lines.draw(&mut pass);
        }
        gpu.queue.submit([enc.finish()]);

        let rgba = target
            .read_rgba(&gpu.device, &gpu.queue)
            .expect("line readback");
        let green_lit = rgba
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| px[1] > 30)
            .count();
        assert!(
            green_lit > 40,
            "expected visible wireframe box edges, got {green_lit} lit pixels"
        );

        // Overlay wireframe edges + a front-face coplanar diagonal (`z = +e`) + an occluded red
        // segment behind the box (`z = -2.0`) on top of a solid dark box at identical vertex
        // positions to confirm depth bias prevents coplanar z-fighting without bleeding through!
        let mut overlay_verts = Vec::new();
        push_transformed_segments(
            &mut overlay_verts,
            Mat4::IDENTITY,
            &box_edges,
            [0.1, 1.0, 0.3, 1.0],
            1.0,
        );
        push_transformed_segments(
            &mut overlay_verts,
            Mat4::IDENTITY,
            &[[corners[4], corners[6]]],
            [0.1, 1.0, 0.3, 1.0],
            1.0,
        );
        push_transformed_segments(
            &mut overlay_verts,
            Mat4::IDENTITY,
            &[[Vec3::new(-0.3, 0.0, -2.0), Vec3::new(0.3, 0.0, -2.0)]],
            [1.0, 0.0, 0.0, 1.0],
            0.0,
        );
        let front_cam = PerspectiveCamera::new(0.75, target.aspect(), 0.1, 40.0)
            .look_at(Vec3::new(0.0, 0.0, 3.6), Vec3::ZERO);
        lines.ensure_capacity(&gpu.device, overlay_verts.len());
        let overlay_count = lines.upload(&gpu.queue, &front_cam, None, &overlay_verts);

        let mut boxes = InstancedMeshPass::boxes(&gpu.device, formats, 1);
        let box_inst = [InstanceData::cube(
            Vec3::ZERO,
            e * 2.0,
            glam::Quat::IDENTITY,
            [0.02, 0.02, 0.03],
        )
        .emissive()];
        boxes.upload(&gpu.queue, &front_cam, &Lighting::default(), &box_inst);

        let mut overlay_enc = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = target.begin(&mut overlay_enc, wgpu::Color::BLACK);
            boxes.draw(&mut pass);
            lines.draw_range(&mut pass, 0..overlay_count, LineBlend::Opaque, true);
        }
        gpu.queue.submit([overlay_enc.finish()]);
        let overlay_rgba = target
            .read_rgba(&gpu.device, &gpu.queue)
            .expect("wireframe overlay readback");
        let mut interior_green = 0_usize;
        for y in (h / 2 - 4)..=(h / 2 + 4) {
            for x in (w / 2 - 4)..=(w / 2 + 4) {
                let idx = ((y * w + x) * 4) as usize;
                if overlay_rgba[idx + 1] > 80 && overlay_rgba[idx + 1] > overlay_rgba[idx] + 30 {
                    interior_green += 1;
                }
            }
        }
        assert!(
            interior_green >= 5,
            "coplanar front-face diagonal should light interior pixels over solid box, got {interior_green}"
        );
        let red_bleed = overlay_rgba
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| px[0] > 80 && px[1] < 20)
            .count();
        assert_eq!(
            red_bleed, 0,
            "segment behind solid box must remain occluded by depth buffer"
        );
    }

    #[test]
    fn line_no_fog_wgsl_f32_and_f16_validate() {
        use wgpu::naga::front::wgsl;
        use wgpu::naga::valid::{Capabilities, ValidationFlags, Validator};

        for (label, src, caps) in [
            ("f32", LINE_NO_FOG_WGSL, Capabilities::empty()),
            ("f16", LINE_NO_FOG_F16_WGSL, Capabilities::SHADER_FLOAT16),
        ] {
            let module = wgsl::parse_str(src).unwrap_or_else(|e| panic!("parse {label}: {e}"));
            Validator::new(ValidationFlags::all(), caps)
                .validate(&module)
                .unwrap_or_else(|e| panic!("validate {label}: {e}"));
        }
    }
}
