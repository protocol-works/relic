//! Glowing camera-facing ribbons along curves ([`TubeCurvePass`]) — links, arcs, trails.

use bytemuck::{Pod, Zeroable};
use glam::Vec3;

use crate::context::{CameraBinding, TargetFormats, color_target};

/// One ribbon vertex.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct ArcVertex {
    /// World position.
    pub pos: [f32; 3],
    /// `x`: across the ribbon `0..1`; `y`: along the curve `0..1`.
    pub uv: [f32; 2],
    /// **Linear** RGBA (alpha scales the ribbon's opacity).
    pub color: [f32; 4],
}

/// Appends a camera-facing ribbon following the quadratic Bézier `p0 → ctrl → p1`
/// (`segments` quads, 6 vertices each) to `out`.
pub fn push_ribbon(
    out: &mut Vec<ArcVertex>,
    p0: Vec3,
    ctrl: Vec3,
    p1: Vec3,
    width: f32,
    linear_rgba: [f32; 4],
    segments: u32,
    eye: Vec3,
) {
    let segments = segments.max(1);
    let point = |t: f32| {
        let u = 1.0 - t;
        p0 * (u * u) + ctrl * (2.0 * u * t) + p1 * (t * t)
    };
    let tangent = |t: f32| ((ctrl - p0) * (1.0 - t) + (p1 - ctrl) * t).normalize_or(Vec3::X);
    let side = |t: f32| {
        let p = point(t);
        let s = tangent(t).cross(eye - p).normalize_or(Vec3::Y);
        (p, s * (width * 0.5))
    };
    let vert = |pos: Vec3, across: f32, along: f32| ArcVertex {
        pos: pos.to_array(),
        uv: [across, along],
        color: linear_rgba,
    };
    for i in 0..segments {
        let (ta, tb) = (i as f32 / segments as f32, (i + 1) as f32 / segments as f32);
        let (pa, sa) = side(ta);
        let (pb, sb) = side(tb);
        let (a0, a1, b0, b1) = (pa - sa, pa + sa, pb - sb, pb + sb);
        out.extend_from_slice(&[
            vert(a0, 0.0, ta),
            vert(a1, 1.0, ta),
            vert(b1, 1.0, tb),
            vert(a0, 0.0, ta),
            vert(b1, 1.0, tb),
            vert(b0, 0.0, tb),
        ]);
    }
}

const ARC_ATTRS: [wgpu::VertexAttribute; 3] =
    wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x2, 2 => Float32x4];

const ARC_WGSL: &str = r#"
struct Camera {
    view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    fog_color: vec4<f32>,
    params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> cam: Camera;

struct VertIn {
    @location(0) pos: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) color: vec4<f32>,
};

struct VertOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
};

@vertex
fn vs_main(v: VertIn) -> VertOut {
    var out: VertOut;
    out.clip_pos = cam.view_proj * vec4<f32>(v.pos, 1.0);
    out.uv = v.uv;
    out.color = v.color;
    return out;
}

@fragment
fn fs_main(in: VertOut) -> @location(0) vec4<f32> {
    let across = 1.0 - abs(in.uv.x * 2.0 - 1.0);
    let profile = smoothstep(0.0, 0.65, across);
    let end_fade = smoothstep(0.0, 0.12, in.uv.y) * smoothstep(1.0, 0.88, in.uv.y);
    let pulse = 0.72 + 0.28 * sin(in.uv.y * 12.0 - cam.params.x * 3.0);
    let alpha = in.color.a * profile * end_fade * pulse;
    return vec4<f32>(in.color.rgb * (1.1 + 0.35 * profile), alpha);
}
"#;

/// Alpha-blended ribbons that read depth but do not write it.
#[derive(Debug)]
pub struct TubeCurvePass {
    pipeline: wgpu::RenderPipeline,
    vertex_buf: wgpu::Buffer,
    capacity: usize,
    count: u32,
}

impl TubeCurvePass {
    /// Builds the pipeline with room for `capacity` vertices.
    pub fn new(
        device: &wgpu::Device,
        camera: &CameraBinding,
        formats: TargetFormats,
        capacity: usize,
    ) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-ribbon-shader"),
            source: wgpu::ShaderSource::Wgsl(ARC_WGSL.into()),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-ribbon-pl"),
            bind_group_layouts: &[Some(&camera.layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("relic-ribbon-pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<ArcVertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &ARC_ATTRS,
                })],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &color_target(formats.color, Some(wgpu::BlendState::ALPHA_BLENDING)),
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
        });
        let capacity = capacity.max(6);
        let vertex_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-ribbon-vb"),
            size: (capacity * std::mem::size_of::<ArcVertex>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            pipeline,
            vertex_buf,
            capacity,
            count: 0,
        }
    }

    /// Uploads vertices (whole triangles beyond capacity are dropped). Returns the count.
    pub fn upload(&mut self, queue: &wgpu::Queue, verts: &[ArcVertex]) -> u32 {
        let n = verts.len().min(self.capacity) / 3 * 3;
        if n > 0 {
            queue.write_buffer(&self.vertex_buf, 0, bytemuck::cast_slice(&verts[..n]));
        }
        self.count = n as u32;
        self.count
    }

    /// Records the ribbon draw; `camera` must be the binding used at construction.
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>, camera: &CameraBinding) {
        if self.count == 0 {
            return;
        }
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &camera.bind_group, &[]);
        pass.set_vertex_buffer(0, self.vertex_buf.slice(..));
        pass.draw(0..self.count, 0..1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ribbon_emits_six_vertices_per_segment_spanning_the_curve() {
        let mut v = Vec::new();
        push_ribbon(
            &mut v,
            Vec3::ZERO,
            Vec3::new(1.0, 1.0, 0.0),
            Vec3::new(2.0, 0.0, 0.0),
            0.2,
            [1.0; 4],
            8,
            Vec3::new(1.0, 0.5, 10.0),
        );
        assert_eq!(v.len(), 48);
        assert!((v[0].uv[1]).abs() < 1e-6);
        assert!((v[47].uv[1] - 1.0).abs() < 1e-6);
        let w = Vec3::from(v[0].pos).distance(Vec3::from(v[1].pos));
        assert!((w - 0.2).abs() < 1e-4, "ribbon width {w}");
    }
}
