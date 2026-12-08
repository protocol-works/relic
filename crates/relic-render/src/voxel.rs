//! Instanced, depth-tested boxes with Lambert lighting and linear fog ([`InstancedVoxelPass`]).

use bytemuck::{Pod, Zeroable};
use glam::{Quat, Vec3};
use relic_core::Camera;
use wgpu::util::DeviceExt;

use crate::context::{TargetFormats, color_target, uniform_entry};
use crate::mesh::{CubeVertex, unit_cube};

/// Appends one [`VoxelInstance`] per occupied cell of `grid`, placed by
/// `world * origin.voxel_position(cell, unit)` and colored by `palette[tone]`
/// (**linear** RGB; tones past the end of the palette reuse its last entry).
///
/// `gap` shrinks each cube by that fraction of `unit` (e.g. `0.04`) so neighbouring cells
/// stay legible; non-uniform `world` scales are honored.
pub fn append_grid_instances(
    out: &mut Vec<VoxelInstance>,
    grid: &relic_core::VoxelGrid,
    world: glam::Mat4,
    origin: relic_core::GridOrigin,
    unit: f32,
    palette: &[[f32; 3]],
    gap: f32,
) {
    let Some(&fallback) = palette.last() else {
        return;
    };
    let (world_scale, world_rot, _) = world.to_scale_rotation_translation();
    let size = world_scale * (unit * (1.0 - gap.clamp(0.0, 0.9)));
    out.extend(grid.iter().map(|v| {
        let center = world.transform_point3(origin.voxel_position(v.coord(), unit));
        let color = palette.get(v.tone as usize).copied().unwrap_or(fallback);
        VoxelInstance::cuboid(center, size, world_rot, color)
    }));
}

/// One instanced box (64 bytes, tightly packed for the GPU).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct VoxelInstance {
    /// `xyz` center; `w < 0` draws unlit (emissive), `w >= 0` is an extra lit glow.
    pub pos_emissive: [f32; 4],
    /// `xyz` box size in world units; `w` fog amount (`1` fogged, `0` unfogged).
    pub scale_fog: [f32; 4],
    /// Unit rotation quaternion `[x, y, z, w]`.
    pub rotation: [f32; 4],
    /// **Linear** RGB color; `w` unused.
    pub color: [f32; 4],
}

impl VoxelInstance {
    /// An axis-scaled box (`size` per axis) — lit and fogged.
    #[inline]
    pub fn cuboid(center: Vec3, size: Vec3, rotation: Quat, linear_rgb: [f32; 3]) -> Self {
        Self {
            pos_emissive: [center.x, center.y, center.z, 0.0],
            scale_fog: [size.x, size.y, size.z, 1.0],
            rotation: rotation.to_array(),
            color: [linear_rgb[0], linear_rgb[1], linear_rgb[2], 1.0],
        }
    }

    /// A cube of edge `size` — lit and fogged.
    #[inline]
    pub fn cube(center: Vec3, size: f32, rotation: Quat, linear_rgb: [f32; 3]) -> Self {
        Self::cuboid(center, Vec3::splat(size), rotation, linear_rgb)
    }

    /// Draws unlit at full color (a glowing / emissive box).
    #[inline]
    #[must_use]
    pub fn emissive(mut self) -> Self {
        self.pos_emissive[3] = -1.0;
        self
    }

    /// Adds a lit glow boost (`0` = none).
    #[inline]
    #[must_use]
    pub fn with_glow(mut self, glow: f32) -> Self {
        if self.pos_emissive[3] >= 0.0 {
            self.pos_emissive[3] = glow.max(0.0);
        }
        self
    }

    /// Excludes the box from distance fog.
    #[inline]
    #[must_use]
    pub fn unfogged(mut self) -> Self {
        self.scale_fog[3] = 0.0;
        self
    }

    /// Box center.
    #[inline]
    pub fn center(&self) -> Vec3 {
        Vec3::new(
            self.pos_emissive[0],
            self.pos_emissive[1],
            self.pos_emissive[2],
        )
    }
}

/// Lighting and fog for an [`InstancedVoxelPass`] frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VoxelLighting {
    /// Direction *towards* the sun (normalized in the shader).
    pub sun_dir: Vec3,
    /// Ambient term (Three.js `AmbientLight(π·a)` ≙ `a`).
    pub ambient: f32,
    /// Diffuse term multiplied by `max(n·l, 0)`.
    pub diffuse: f32,
    /// **Linear** fog color (usually the clear color).
    pub fog_color: [f32; 3],
    /// Distance where fog starts.
    pub fog_near: f32,
    /// Distance where fog is total; `fog_far <= fog_near` disables fog.
    pub fog_far: f32,
    /// Strength of the subtle face-edge bevel highlight (`0` disables it).
    pub bevel: f32,
}

impl Default for VoxelLighting {
    fn default() -> Self {
        Self {
            sun_dir: Vec3::new(-0.5, 0.6, 1.0),
            ambient: 0.62,
            diffuse: 0.54,
            fog_color: [0.0, 0.0, 0.0],
            fog_near: 0.0,
            fog_far: 0.0,
            bevel: 0.06,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct VoxelUniforms {
    view_proj: [[f32; 4]; 4],
    camera_pos: [f32; 4],
    fog_color: [f32; 4],
    sun_dir: [f32; 4],
    /// `x` fog near, `y` fog range, `z` ambient, `w` diffuse.
    params: [f32; 4],
}

const CUBE_ATTRS: [wgpu::VertexAttribute; 3] =
    wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x2];
const INSTANCE_ATTRS: [wgpu::VertexAttribute; 4] =
    wgpu::vertex_attr_array![3 => Float32x4, 4 => Float32x4, 5 => Float32x4, 6 => Float32x4];

const VOXEL_WGSL: &str = r#"
struct Uniforms {
    view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    fog_color: vec4<f32>,
    sun_dir: vec4<f32>,
    params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: Uniforms;

struct VertIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) inst_pos_emissive: vec4<f32>,
    @location(4) inst_scale_fog: vec4<f32>,
    @location(5) inst_rot: vec4<f32>,
    @location(6) inst_color: vec4<f32>,
};

struct VertOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) color: vec3<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) emissive_fog: vec2<f32>,
};

fn quat_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

@vertex
fn vs_main(v: VertIn) -> VertOut {
    let scaled = v.pos * v.inst_scale_fog.xyz;
    let world_pos = v.inst_pos_emissive.xyz + quat_rotate(v.inst_rot, scaled);
    let safe_scale = max(abs(v.inst_scale_fog.xyz), vec3<f32>(1e-5));
    let world_normal = normalize(quat_rotate(v.inst_rot, v.normal / safe_scale));

    var out: VertOut;
    out.clip_pos = u.view_proj * vec4<f32>(world_pos, 1.0);
    out.world_pos = world_pos;
    out.world_normal = world_normal;
    out.color = v.inst_color.rgb;
    out.uv = v.uv;
    out.emissive_fog = vec2<f32>(v.inst_pos_emissive.w, v.inst_scale_fog.w);
    return out;
}

@fragment
fn fs_main(in: VertOut) -> @location(0) vec4<f32> {
    let glow = in.emissive_fog.x;
    var shaded = in.color;
    if glow >= 0.0 {
        let n = normalize(in.world_normal);
        let l = normalize(u.sun_dir.xyz);
        let ndl = max(dot(n, l), 0.0);
        let edge = min(min(in.uv.x, 1.0 - in.uv.x), min(in.uv.y, 1.0 - in.uv.y));
        let bevel = (1.0 - smoothstep(0.0, 0.065, edge)) * u.sun_dir.w * (0.4 + 0.6 * ndl);
        shaded = in.color * (u.params.z + u.params.w * ndl + glow * 0.35 + bevel);
    }
    var rgb = shaded;
    if u.params.y > 0.0001 && in.emissive_fog.y > 0.5 {
        let dist = length(in.world_pos - u.camera_pos.xyz);
        let fog = clamp((dist - u.params.x) / u.params.y, 0.0, 1.0);
        rgb = mix(shaded, u.fog_color.rgb, fog);
    }
    return vec4<f32>(rgb, 1.0);
}
"#;

/// Draws up to `capacity` [`VoxelInstance`]s per frame with one instanced draw call.
#[derive(Debug)]
pub struct InstancedVoxelPass {
    pipeline: wgpu::RenderPipeline,
    vertex_buf: wgpu::Buffer,
    index_buf: wgpu::Buffer,
    index_count: u32,
    instance_buf: wgpu::Buffer,
    uniform_buf: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    capacity: usize,
    count: u32,
}

impl InstancedVoxelPass {
    /// Builds the pipeline for `formats` with room for `capacity` instances.
    pub fn new(device: &wgpu::Device, formats: TargetFormats, capacity: usize) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-voxel-shader"),
            source: wgpu::ShaderSource::Wgsl(VOXEL_WGSL.into()),
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-voxel-bgl"),
            entries: &[uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT)],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-voxel-pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let buffers = [
            Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<CubeVertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &CUBE_ATTRS,
            }),
            Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<VoxelInstance>() as u64,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &INSTANCE_ATTRS,
            }),
        ];
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("relic-voxel-pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &buffers,
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &color_target(formats.color, None),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: formats.depth_state(true, wgpu::CompareFunction::Less),
            multisample: formats.multisample(),
            multiview_mask: None,
            cache: None,
        });

        let (verts, indices) = unit_cube();
        let vertex_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-cube-vb"),
            contents: bytemuck::cast_slice(&verts),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let index_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-cube-ib"),
            contents: bytemuck::cast_slice(&indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        let capacity = capacity.max(1);
        let instance_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-voxel-instances"),
            size: (capacity * std::mem::size_of::<VoxelInstance>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-voxel-uniforms"),
            contents: bytemuck::bytes_of(&VoxelUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-voxel-bg"),
            layout: &bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buf.as_entire_binding(),
            }],
        });
        Self {
            pipeline,
            vertex_buf,
            index_buf,
            index_count: indices.len() as u32,
            instance_buf,
            uniform_buf,
            bind_group,
            capacity,
            count: 0,
        }
    }

    /// Maximum instances per frame.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Instances uploaded by the last [`Self::upload`].
    pub fn count(&self) -> u32 {
        self.count
    }

    /// Uploads camera, lighting, and instances (extra instances beyond capacity are dropped).
    /// Returns the number of instances that will be drawn.
    pub fn upload(
        &mut self,
        queue: &wgpu::Queue,
        camera: &Camera,
        lighting: &VoxelLighting,
        instances: &[VoxelInstance],
    ) -> u32 {
        let fog_range = (lighting.fog_far - lighting.fog_near).max(0.0);
        let uniforms = VoxelUniforms {
            view_proj: camera.view_proj().to_cols_array_2d(),
            camera_pos: [camera.eye.x, camera.eye.y, camera.eye.z, 1.0],
            fog_color: [
                lighting.fog_color[0],
                lighting.fog_color[1],
                lighting.fog_color[2],
                1.0,
            ],
            sun_dir: [
                lighting.sun_dir.x,
                lighting.sun_dir.y,
                lighting.sun_dir.z,
                lighting.bevel,
            ],
            params: [
                lighting.fog_near,
                fog_range,
                lighting.ambient,
                lighting.diffuse,
            ],
        };
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));
        let n = instances.len().min(self.capacity);
        if n > 0 {
            queue.write_buffer(&self.instance_buf, 0, bytemuck::cast_slice(&instances[..n]));
        }
        self.count = n as u32;
        self.count
    }

    /// Records the instanced draw into `pass`.
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>) {
        if self.count == 0 {
            return;
        }
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.set_vertex_buffer(0, self.vertex_buf.slice(..));
        pass.set_vertex_buffer(1, self.instance_buf.slice(..));
        pass.set_index_buffer(self.index_buf.slice(..), wgpu::IndexFormat::Uint16);
        pass.draw_indexed(0..self.index_count, 0, 0..self.count);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn instance_layout_is_64_bytes_and_flags_compose() {
        assert_eq!(std::mem::size_of::<VoxelInstance>(), 64);
        assert_eq!(std::mem::size_of::<VoxelUniforms>() % 16, 0);
        let v = VoxelInstance::cube(Vec3::ONE, 0.5, Quat::IDENTITY, [1.0, 0.5, 0.0])
            .with_glow(0.3)
            .unfogged();
        assert!((v.pos_emissive[3] - 0.3).abs() < 1e-6);
        assert!(v.scale_fog[3].abs() < 1e-6);
        let e = v.emissive().with_glow(2.0);
        assert!(e.pos_emissive[3] < 0.0, "glow must not cancel emissive");
        assert_eq!(e.center(), Vec3::ONE);
    }
}
