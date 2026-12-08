//! An analytic studio floor ([`StudioFloorPass`]): soft pools of light under objects,
//! contact shadows, selection and ghost rings, and an organic "membrane" contour that
//! smoothly encloses every [`RingKind::Member`] / [`RingKind::Home`] footprint.

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::context::{CameraBinding, TargetFormats, color_target, uniform_entry};

/// Maximum footprints per frame.
pub const MAX_GROUND_RINGS: usize = 32;

/// How a footprint relates to the membrane.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RingKind {
    /// The anchor of the membrane (drawn like a member, slightly stronger).
    Home,
    /// Inside the membrane.
    Member,
    /// Outside the membrane.
    #[default]
    Outside,
    /// A faint dashed outline (archived / provisional objects).
    Ghost,
}

impl RingKind {
    fn code(self) -> f32 {
        match self {
            Self::Home => 1.6,
            Self::Member => 1.0,
            Self::Outside => 0.0,
            Self::Ghost => -1.0,
        }
    }
}

/// One object's footprint on the `y = 0` floor.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GroundRing {
    /// `xy` floor position `(x, z)`, `z` radius, `w` kind code.
    pub pos_r_kind: [f32; 4],
    /// Linear RGB tint, `w` highlight (`> 0.5` draws a breathing selection ring).
    pub color_highlight: [f32; 4],
}

impl GroundRing {
    /// A footprint at floor position `(x, z)`.
    pub fn new(x: f32, z: f32, radius: f32, kind: RingKind, linear_rgb: [f32; 3]) -> Self {
        Self {
            pos_r_kind: [x, z, radius, kind.code()],
            color_highlight: [linear_rgb[0], linear_rgb[1], linear_rgb[2], 0.0],
        }
    }

    /// Sets the highlight amount (`0..=1`).
    #[must_use]
    pub fn highlighted(mut self, amount: f32) -> Self {
        self.color_highlight[3] = amount;
        self
    }
}

/// Floor appearance.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FloorStyle {
    /// Linear color of the membrane contour line.
    pub membrane_line: [f32; 3],
    /// Linear tint added inside the membrane.
    pub membrane_fill: [f32; 3],
    /// Padding between footprints and the membrane contour, world units.
    pub membrane_pad: f32,
    /// Smooth-min blend radius joining neighbouring footprints.
    pub membrane_blend: f32,
    /// Radius where the floor starts fading to the fog color.
    pub fade_start: f32,
    /// Radius where the floor has fully faded.
    pub fade_end: f32,
    /// Half extent of the floor quad, world units.
    pub extent: f32,
}

impl Default for FloorStyle {
    fn default() -> Self {
        Self {
            membrane_line: [0.55, 0.39, 0.19],
            membrane_fill: [0.042, 0.033, 0.021],
            membrane_pad: 0.82,
            membrane_blend: 1.55,
            fade_start: 5.8,
            fade_end: 12.5,
            extent: 18.0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FloorUniforms {
    line: [f32; 4],
    fill: [f32; 4],
    /// `x` pad, `y` blend, `z` fade start, `w` fade end.
    shape: [f32; 4],
    /// `x` extent, `y` ring count.
    extra: [f32; 4],
    rings: [GroundRing; MAX_GROUND_RINGS],
}

const FLOOR_WGSL: &str = r#"
struct Camera {
    view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    fog_color: vec4<f32>,
    params: vec4<f32>,
};

struct Ring {
    pos_r_kind: vec4<f32>,
    color_highlight: vec4<f32>,
};

struct Floor {
    line: vec4<f32>,
    fill: vec4<f32>,
    shape: vec4<f32>,
    extra: vec4<f32>,
    rings: array<Ring, 32>,
};

@group(0) @binding(0) var<uniform> cam: Camera;
@group(0) @binding(1) var<uniform> floor_u: Floor;

struct VertOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_xz: vec2<f32>,
};

fn smin(a: f32, b: f32, k: f32) -> f32 {
    let h = clamp(0.5 + 0.5 * (b - a) / k, 0.0, 1.0);
    return mix(b, a, h) - k * h * (1.0 - h);
}

@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> VertOut {
    let e = floor_u.extra.x;
    let corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, 1.0),
    );
    let xz = corners[idx] * e;
    var out: VertOut;
    out.clip_pos = cam.view_proj * vec4<f32>(xz.x, 0.0, xz.y, 1.0);
    out.world_xz = xz;
    return out;
}

@fragment
fn fs_main(in: VertOut) -> @location(0) vec4<f32> {
    let p = in.world_xz;
    let t = cam.params.x;
    let count = min(u32(floor_u.extra.y), 32u);
    let r_origin = length(p);

    var col = cam.fog_color.rgb;
    col += vec3<f32>(0.0085, 0.0085, 0.009) * exp(-r_origin * r_origin * 0.065);

    var mem_sdf = 100.0;
    var members = 0u;
    for (var i = 0u; i < count; i = i + 1u) {
        let rd = floor_u.rings[i];
        if rd.pos_r_kind.w >= 0.75 {
            let d = length(p - rd.pos_r_kind.xy) - (rd.pos_r_kind.z + floor_u.shape.x);
            if members == 0u { mem_sdf = d; } else { mem_sdf = smin(mem_sdf, d, floor_u.shape.y); }
            members = members + 1u;
        }
    }
    if members > 0u {
        let inside = smoothstep(0.03, -0.04, mem_sdf);
        col = mix(col, col + floor_u.fill.rgb, inside * 0.85);
        let border = smoothstep(0.042, 0.008, abs(mem_sdf));
        let halo = exp(-abs(mem_sdf) * 7.5) * 0.12;
        col += floor_u.line.rgb * (border * 0.88 + halo);
    }

    for (var i = 0u; i < count; i = i + 1u) {
        let rd = floor_u.rings[i];
        let d = length(p - rd.pos_r_kind.xy);
        let rad = max(rd.pos_r_kind.z, 1e-3);
        let kind = rd.pos_r_kind.w;
        let c = rd.color_highlight.rgb;
        let sel = rd.color_highlight.w;
        col += c * exp(-(d * d) / (rad * rad * 1.35)) * (0.08 + 0.05 * sel);
        col *= 1.0 - exp(-(d * d) / (rad * rad * 0.36)) * 0.32;
        if kind < -0.5 {
            let ang = atan2(p.y - rd.pos_r_kind.y, p.x - rd.pos_r_kind.x);
            let dash = smoothstep(0.0, 0.15, sin(ang * 14.0));
            col += c * smoothstep(0.022, 0.0, abs(d - rad * 1.18)) * dash * 0.42;
        } else if sel > 0.5 {
            let pulse = 1.0 + 0.03 * sin(t * 2.0 + f32(i));
            col += c * smoothstep(0.024, 0.0, abs(d - rad * 1.34 * pulse)) * 0.55;
        }
    }

    let fog = smoothstep(floor_u.shape.z, floor_u.shape.w, r_origin);
    return vec4<f32>(mix(col, cam.fog_color.rgb, fog), 1.0);
}
"#;

/// Draws the studio floor quad on `y = 0`.
#[derive(Debug)]
pub struct StudioFloorPass {
    pipeline: wgpu::RenderPipeline,
    floor_buf: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

impl StudioFloorPass {
    /// Builds the pipeline; `camera` supplies the shared [`crate::SceneUniforms`] buffer.
    pub fn new(device: &wgpu::Device, camera: &CameraBinding, formats: TargetFormats) -> Self {
        let floor_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-floor-uniforms"),
            contents: bytemuck::bytes_of(&FloorUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-floor-bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT),
                uniform_entry(1, wgpu::ShaderStages::VERTEX_FRAGMENT),
            ],
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-floor-bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: camera.buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: floor_buf.as_entire_binding(),
                },
            ],
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-floor-shader"),
            source: wgpu::ShaderSource::Wgsl(FLOOR_WGSL.into()),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-floor-pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("relic-floor-pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &color_target(formats.color, None),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: formats.depth_state(true, wgpu::CompareFunction::LessEqual),
            multisample: formats.multisample(),
            multiview_mask: None,
            cache: None,
        });
        Self {
            pipeline,
            floor_buf,
            bind_group,
        }
    }

    /// Uploads the style and up to [`MAX_GROUND_RINGS`] footprints.
    pub fn upload(&self, queue: &wgpu::Queue, style: &FloorStyle, rings: &[GroundRing]) {
        let n = rings.len().min(MAX_GROUND_RINGS);
        let mut u = FloorUniforms {
            line: [
                style.membrane_line[0],
                style.membrane_line[1],
                style.membrane_line[2],
                1.0,
            ],
            fill: [
                style.membrane_fill[0],
                style.membrane_fill[1],
                style.membrane_fill[2],
                1.0,
            ],
            shape: [
                style.membrane_pad,
                style.membrane_blend.max(1e-3),
                style.fade_start,
                style.fade_end,
            ],
            extra: [style.extent.max(0.01), n as f32, 0.0, 0.0],
            rings: [GroundRing::default(); MAX_GROUND_RINGS],
        };
        u.rings[..n].copy_from_slice(&rings[..n]);
        queue.write_buffer(&self.floor_buf, 0, bytemuck::bytes_of(&u));
    }

    /// Records the floor draw.
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.draw(0..6, 0..1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn floor_uniforms_are_16_byte_aligned() {
        assert_eq!(std::mem::size_of::<GroundRing>(), 32);
        assert_eq!(std::mem::size_of::<FloorUniforms>() % 16, 0);
        let r = GroundRing::new(1.0, 2.0, 0.5, RingKind::Ghost, [1.0; 3]).highlighted(1.0);
        assert!(r.pos_r_kind[3] < -0.5 && (r.color_highlight[3] - 1.0).abs() < 1e-6);
    }
}
