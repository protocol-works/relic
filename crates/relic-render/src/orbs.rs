//! Smoked-glass orbs with Fresnel rims and specular highlights, plus luminous dots
//! ([`GlassOrbPass`]).

use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use wgpu::util::DeviceExt;

use crate::context::{CameraBinding, TargetFormats, color_target};
use crate::mesh::{SphereVertex, uv_sphere};

/// One instanced sphere (a glass orb or an opaque glowing dot).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct SphereInstance {
    /// `xyz` center, `w` radius.
    pub pos_r: [f32; 4],
    /// `x` vertical squash (`1` = round), `y` body opacity, `z` rim strength, `w` highlight.
    pub style: [f32; 4],
    /// **Linear** RGB, `w` inner glow.
    pub color_glow: [f32; 4],
}

impl SphereInstance {
    /// A glass orb with sensible defaults (slightly squashed, translucent body, bright rim).
    pub fn orb(center: Vec3, radius: f32, linear_rgb: [f32; 3]) -> Self {
        Self {
            pos_r: [center.x, center.y, center.z, radius],
            style: [0.94, 0.2, 1.18, 0.0],
            color_glow: [linear_rgb[0], linear_rgb[1], linear_rgb[2], 0.42],
        }
    }

    /// A small glowing dot (round, opaque).
    pub fn dot(center: Vec3, radius: f32, linear_rgb: [f32; 3], glow: f32) -> Self {
        Self {
            pos_r: [center.x, center.y, center.z, radius],
            style: [1.0, 1.0, 0.0, 0.0],
            color_glow: [linear_rgb[0], linear_rgb[1], linear_rgb[2], glow],
        }
    }

    /// Sets the highlight / selection boost (`0..=1`).
    #[must_use]
    pub fn highlighted(mut self, amount: f32) -> Self {
        self.style[3] = amount;
        self
    }

    /// Sets the body opacity (orbs) or overall alpha (dots).
    #[must_use]
    pub fn with_opacity(mut self, opacity: f32) -> Self {
        self.style[1] = opacity;
        self
    }
}

const SPHERE_ATTRS: [wgpu::VertexAttribute; 2] =
    wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3];
const INSTANCE_ATTRS: [wgpu::VertexAttribute; 3] =
    wgpu::vertex_attr_array![2 => Float32x4, 3 => Float32x4, 4 => Float32x4];

const ORB_WGSL: &str = r#"
struct Camera {
    view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    fog_color: vec4<f32>,
    params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> cam: Camera;

struct VertIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) inst_pos_r: vec4<f32>,
    @location(3) inst_style: vec4<f32>,
    @location(4) inst_color_glow: vec4<f32>,
};

struct VertOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) style: vec4<f32>,
    @location(3) color_glow: vec4<f32>,
};

@vertex
fn vs_main(v: VertIn) -> VertOut {
    let r = v.inst_pos_r.w;
    let squash = v.inst_style.x;
    let world_pos = v.inst_pos_r.xyz + vec3<f32>(v.pos.x * r, v.pos.y * r * squash, v.pos.z * r);
    var out: VertOut;
    out.clip_pos = cam.view_proj * vec4<f32>(world_pos, 1.0);
    out.world_pos = world_pos;
    out.world_normal = normalize(vec3<f32>(v.normal.x, v.normal.y / max(squash, 0.5), v.normal.z));
    out.style = v.inst_style;
    out.color_glow = v.inst_color_glow;
    return out;
}

@fragment
fn fs_dot(in: VertOut) -> @location(0) vec4<f32> {
    let n = normalize(in.world_normal);
    let v = normalize(cam.camera_pos.xyz - in.world_pos);
    let ndv = max(dot(n, v), 0.0);
    let core = mix(in.color_glow.rgb * 1.15, vec3<f32>(0.98, 0.97, 0.95), pow(ndv, 2.2) * 0.65);
    return vec4<f32>(core * (1.0 + in.color_glow.w), in.style.y);
}

@fragment
fn fs_glass(in: VertOut) -> @location(0) vec4<f32> {
    let n = normalize(in.world_normal);
    let v = normalize(cam.camera_pos.xyz - in.world_pos);
    let ndv = max(dot(n, v), 0.0);
    let key_l = normalize(vec3<f32>(-0.48, 0.82, 0.52));
    let fill_l = normalize(vec3<f32>(0.62, 0.28, -0.65));
    let spec_key = pow(max(dot(n, normalize(key_l + v)), 0.0), 42.0) * 0.85;
    let spec_fill = pow(max(dot(n, normalize(fill_l + v)), 0.0), 18.0) * 0.22;
    let fresnel = pow(1.0 - ndv, 2.35);
    let inner = pow(ndv, 1.8) * in.color_glow.w;
    let base = in.color_glow.rgb;
    let boost = in.style.w;
    let rim = mix(base, vec3<f32>(0.96, 0.97, 0.98), 0.28 + 0.24 * boost);
    let rgb = base * (0.14 + 0.24 * max(dot(n, key_l), 0.0))
        + base * inner * 0.28
        + rim * fresnel * (in.style.z + 0.55 * boost)
        + vec3<f32>(0.98, 0.97, 0.96) * spec_key * 0.9
        + rim * spec_fill;
    let alpha = clamp(in.style.y + fresnel * (0.76 + 0.16 * boost) + spec_key * 0.72, 0.0, 0.95);
    return vec4<f32>(rgb, alpha);
}
"#;

/// Draws opaque dots (depth-writing) and translucent glass orbs (depth-reading).
///
/// For correct blending, sort orbs back-to-front before [`Self::upload`]
/// (see [`sort_back_to_front`]).
#[derive(Debug)]
pub struct GlassOrbPass {
    dot_pipeline: wgpu::RenderPipeline,
    glass_pipeline: wgpu::RenderPipeline,
    sphere_vb: wgpu::Buffer,
    sphere_ib: wgpu::Buffer,
    index_count: u32,
    dot_buf: wgpu::Buffer,
    orb_buf: wgpu::Buffer,
    capacity: (usize, usize),
    counts: (u32, u32),
}

impl GlassOrbPass {
    /// Builds both pipelines with room for `max_dots` dots and `max_orbs` orbs.
    pub fn new(
        device: &wgpu::Device,
        camera: &CameraBinding,
        formats: TargetFormats,
        max_dots: usize,
        max_orbs: usize,
    ) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-orb-shader"),
            source: wgpu::ShaderSource::Wgsl(ORB_WGSL.into()),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-orb-pl"),
            bind_group_layouts: &[Some(&camera.layout)],
            immediate_size: 0,
        });
        let buffers = [
            Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<SphereVertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &SPHERE_ATTRS,
            }),
            Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<SphereInstance>() as u64,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &INSTANCE_ATTRS,
            }),
        ];
        let make = |entry: &str, depth_write: bool, compare: wgpu::CompareFunction| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(entry),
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
                    targets: &color_target(formats.color, Some(wgpu::BlendState::ALPHA_BLENDING)),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: Some(wgpu::Face::Back),
                    ..Default::default()
                },
                depth_stencil: formats.depth_state(depth_write, compare),
                multisample: formats.multisample(),
                multiview_mask: None,
                cache: None,
            })
        };
        let dot_pipeline = make("fs_dot", true, wgpu::CompareFunction::Less);
        let glass_pipeline = make("fs_glass", false, wgpu::CompareFunction::LessEqual);

        let (verts, indices) = uv_sphere(24, 32);
        let sphere_vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-sphere-vb"),
            contents: bytemuck::cast_slice(&verts),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let sphere_ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-sphere-ib"),
            contents: bytemuck::cast_slice(&indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        let instance_buffer = |label: &str, n: usize| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: (n.max(1) * std::mem::size_of::<SphereInstance>()) as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        Self {
            dot_pipeline,
            glass_pipeline,
            sphere_vb,
            sphere_ib,
            index_count: indices.len() as u32,
            dot_buf: instance_buffer("relic-dot-instances", max_dots),
            orb_buf: instance_buffer("relic-orb-instances", max_orbs),
            capacity: (max_dots.max(1), max_orbs.max(1)),
            counts: (0, 0),
        }
    }

    /// Uploads dots and orbs; returns the `(dots, orbs)` that will be drawn.
    pub fn upload(
        &mut self,
        queue: &wgpu::Queue,
        dots: &[SphereInstance],
        orbs: &[SphereInstance],
    ) -> (u32, u32) {
        let nd = dots.len().min(self.capacity.0);
        let no = orbs.len().min(self.capacity.1);
        if nd > 0 {
            queue.write_buffer(&self.dot_buf, 0, bytemuck::cast_slice(&dots[..nd]));
        }
        if no > 0 {
            queue.write_buffer(&self.orb_buf, 0, bytemuck::cast_slice(&orbs[..no]));
        }
        self.counts = (nd as u32, no as u32);
        self.counts
    }

    /// Records the opaque dots (draw before transparent passes).
    pub fn draw_dots(&self, pass: &mut wgpu::RenderPass<'_>, camera: &CameraBinding) {
        self.draw_set(
            pass,
            camera,
            &self.dot_pipeline,
            &self.dot_buf,
            self.counts.0,
        );
    }

    /// Records the glass orbs (draw last).
    pub fn draw_glass(&self, pass: &mut wgpu::RenderPass<'_>, camera: &CameraBinding) {
        self.draw_set(
            pass,
            camera,
            &self.glass_pipeline,
            &self.orb_buf,
            self.counts.1,
        );
    }

    fn draw_set(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        camera: &CameraBinding,
        pipeline: &wgpu::RenderPipeline,
        instances: &wgpu::Buffer,
        count: u32,
    ) {
        if count == 0 {
            return;
        }
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &camera.bind_group, &[]);
        pass.set_vertex_buffer(0, self.sphere_vb.slice(..));
        pass.set_vertex_buffer(1, instances.slice(..));
        pass.set_index_buffer(self.sphere_ib.slice(..), wgpu::IndexFormat::Uint16);
        pass.draw_indexed(0..self.index_count, 0, 0..count);
    }
}

/// Sorts spheres farthest-first from `eye` (for alpha blending).
pub fn sort_back_to_front(spheres: &mut [SphereInstance], eye: Vec3) {
    let dist =
        |s: &SphereInstance| Vec3::new(s.pos_r[0], s.pos_r[1], s.pos_r[2]).distance_squared(eye);
    spheres.sort_by(|a, b| dist(b).total_cmp(&dist(a)));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn back_to_front_sort_puts_far_orbs_first() {
        let mut s = vec![
            SphereInstance::orb(Vec3::new(0.0, 0.0, 1.0), 0.5, [1.0; 3]),
            SphereInstance::orb(Vec3::new(0.0, 0.0, -9.0), 0.5, [1.0; 3]),
        ];
        sort_back_to_front(&mut s, Vec3::new(0.0, 0.0, 5.0));
        assert!(s[0].pos_r[2] < s[1].pos_r[2]);
        assert_eq!(std::mem::size_of::<SphereInstance>(), 48);
    }
}
