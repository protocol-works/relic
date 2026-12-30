//! Dual-hemisphere octahedral single-tile omnidirectional point-light shadow helpers and
//! pipelines for [`super::ShadowPass`].
//!
//! Each shadow-casting point light occupies **1** [`super::ShadowAtlas`] tile split into two
//! rectangular halves: the left half stores the `+Z` hemisphere (`rel.z >= 0`) and the right half
//! stores the `-Z` hemisphere (`rel.z <= 0`, rotated 180° around `+Y` so front-face CCW winding
//! is preserved).
//!
//! Inside each hemisphere (`h.z >= 0`), the rotated octahedral homogeneous projection
//! `clip = (h.x + h.y, h.x - h.y, 0.5 * w, w)` with `w = |h.x| + |h.y| + h.z` maps the entire
//! hemisphere bijectively onto `[-1, 1]²` with 100% texel utilization and exact hardware frustum
//! clipping at the equator `h.z = 0`. Linear radial depth `length(rel) / far` is written via
//! `@builtin(frag_depth)` so large triangles spanning octant folds record accurate depth.

use bytemuck::{Pod, Zeroable};
use glam::camera::rh::{proj::directx, view::look_at_mat4};
use glam::{Mat4, Vec3, Vec4};
use wgpu::util::DeviceExt;

use super::MAX_SHADOW_MAPS;
use crate::context::uniform_entry;

/// Per-hemisphere GPU uniform block for octahedral point-light shadow rendering (32 bytes,
/// 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct OctaShadowSlotUniforms {
    /// `xyz` = world-space point-light position, `w` = `1.0 / far`.
    pub light_pos_inv_far: [f32; 4],
    /// `x` = `+1.0` for `+Z` hemisphere (left half), `-1.0` for `-Z` hemisphere (right half).
    pub hemi_params: [f32; 4],
}

impl OctaShadowSlotUniforms {
    #[inline]
    pub(crate) fn new(position: Vec3, far: f32, hemisphere: usize) -> Self {
        let safe_far = far.max(0.1);
        let hemi = if hemisphere == 0 { 1.0 } else { -1.0 };
        Self {
            light_pos_inv_far: [position.x, position.y, position.z, 1.0 / safe_far],
            hemi_params: [hemi, 0.0, 0.0, 0.0],
        }
    }
}

/// Encodes `(position, 1.0 / far)` into column 0 of a `Mat4` for [`super::GpuShadowSlot`] and
/// shadow-cache signatures.
#[inline]
pub(crate) fn octahedral_point_slot_matrix(position: Vec3, far: f32) -> Mat4 {
    let safe_far = far.max(0.1);
    Mat4::from_cols(
        Vec4::new(position.x, position.y, position.z, 1.0 / safe_far),
        Vec4::ZERO,
        Vec4::ZERO,
        Vec4::ZERO,
    )
}

/// Builds an orthographic `view_proj` whose frustum is the exact world-space bounding box
/// `[position - far, position + far]³` of a point light's shadow range, for per-slot AABB culling.
#[inline]
pub fn point_light_shadow_bounds_matrix(position: Vec3, far: f32) -> Mat4 {
    let r = far.abs().max(0.5);
    let eye = position + Vec3::Z * r;
    directx::orthographic(-r, r, -r, r, 0.0, r * 2.0) * look_at_mat4(eye, position, Vec3::Y)
}

const SHADOW_OCTA_WGSL: &str = r#"
struct OctaLightUniforms {
    light_pos_inv_far: vec4<f32>,
    hemi_params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> light: OctaLightUniforms;

struct VertIn {
    @location(0) pos: vec3<f32>,
    @location(3) inst_pos_emissive: vec4<f32>,
    @location(4) inst_scale_fog: vec4<f32>,
    @location(5) inst_rot: vec4<f32>,
};

struct OctaVertOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) scaled_rel: vec3<f32>,
};

fn quat_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

@vertex
fn vs_octa(v: VertIn) -> OctaVertOut {
    let scaled = v.pos * v.inst_scale_fog.xyz;
    let world_pos = v.inst_pos_emissive.xyz + quat_rotate(v.inst_rot, scaled);
    let rel = world_pos - light.light_pos_inv_far.xyz;
    let hemi = light.hemi_params.x;
    let inv_far = light.light_pos_inv_far.w;
    let h = vec3<f32>(rel.x * hemi, rel.y, rel.z * hemi);
    let w = abs(h.x) + abs(h.y) + h.z;
    var out: OctaVertOut;
    out.clip_pos = vec4<f32>(h.x + h.y, h.x - h.y, 0.5 * w, w);
    out.scaled_rel = h * inv_far;
    return out;
}

@fragment
fn fs_octa(in: OctaVertOut) -> @builtin(frag_depth) f32 {
    let d2 = dot(in.scaled_rel, in.scaled_rel);
    if in.scaled_rel.z < 0.0 && in.scaled_rel.z * in.scaled_rel.z > 0.1225 * d2 {
        discard;
    }
    return min(sqrt(d2), 1.0);
}
"#;

const SHADOW_OCTA_CUTOUT_WGSL: &str = r#"
struct OctaLightUniforms {
    light_pos_inv_far: vec4<f32>,
    hemi_params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> light: OctaLightUniforms;

@group(1) @binding(0) var mat_sampler: sampler;
@group(1) @binding(1) var albedo_tex: texture_2d<f32>;

struct CutoutVertIn {
    @location(0) pos: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) inst_pos_emissive: vec4<f32>,
    @location(4) inst_scale_fog: vec4<f32>,
    @location(5) inst_rot: vec4<f32>,
    @location(7) inst_material: vec4<f32>,
    @location(8) inst_uv_transform: vec4<f32>,
    @location(9) inst_shadow_flags: vec4<f32>,
};

struct OctaCutoutVertOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) @interpolate(flat) cutout_params: vec3<f32>,
    @location(2) scaled_rel: vec3<f32>,
};

fn quat_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

fn unpack_alpha_cutoff(packed: f32) -> vec2<f32> {
    if packed >= 0.0 {
        return vec2<f32>(packed, 0.0);
    }
    let raw = -packed;
    let q = floor((raw - 1e-5) * 0.5);
    return vec2<f32>(clamp(raw - q * 2.0, 0.0, 1.0), q * (1.0 / 512.0));
}

@vertex
fn vs_octa_cutout(v: CutoutVertIn) -> OctaCutoutVertOut {
    let scaled = v.pos * v.inst_scale_fog.xyz;
    let world_pos = v.inst_pos_emissive.xyz + quat_rotate(v.inst_rot, scaled);
    let rel = world_pos - light.light_pos_inv_far.xyz;
    let hemi = light.hemi_params.x;
    let inv_far = light.light_pos_inv_far.w;
    let h = vec3<f32>(rel.x * hemi, rel.y, rel.z * hemi);
    let w = abs(h.x) + abs(h.y) + h.z;
    let cp = unpack_alpha_cutoff(v.inst_shadow_flags.z);
    var out: OctaCutoutVertOut;
    out.clip_pos = vec4<f32>(h.x + h.y, h.x - h.y, 0.5 * w, w);
    out.uv = v.uv * v.inst_uv_transform.xy + v.inst_uv_transform.zw;
    out.cutout_params = vec3<f32>(clamp(v.inst_material.z, 0.0, 1.0), cp.x, cp.y);
    out.scaled_rel = h * inv_far;
    return out;
}

@fragment
fn fs_octa_cutout(in: OctaCutoutVertOut) -> @builtin(frag_depth) f32 {
    let duv1 = dpdx(in.uv);
    let duv2 = dpdy(in.uv);
    let sample_a = textureSample(albedo_tex, mat_sampler, in.uv).a;
    let d2 = dot(in.scaled_rel, in.scaled_rel);
    if in.scaled_rel.z < 0.0 && in.scaled_rel.z * in.scaled_rel.z > 0.1225 * d2 {
        discard;
    }
    if in.cutout_params.y > 0.0 {
        var kept = sample_a * in.cutout_params.x;
        if in.cutout_params.z > 0.0 {
            let size = vec2<f32>(textureDimensions(albedo_tex, 0));
            let texels = max(dot(duv1 * size, duv1 * size), dot(duv2 * size, duv2 * size));
            let mip = max(0.5 * log2(max(texels, 1e-8)), 0.0);
            kept *= 1.0 + in.cutout_params.z * mip;
        }
        if kept < in.cutout_params.y {
            discard;
        }
    }
    return min(sqrt(d2), 1.0);
}
"#;

pub(crate) struct OctaShadowResources {
    pub pipeline: wgpu::RenderPipeline,
    pub cutout_pipelines: [wgpu::RenderPipeline; 2],
    pub slot_buffers: [[wgpu::Buffer; 2]; MAX_SHADOW_MAPS],
    pub slot_bind_groups: [[wgpu::BindGroup; 2]; MAX_SHADOW_MAPS],
}

pub(crate) fn create_octa_shadow_resources(
    device: &wgpu::Device,
    mat_bgl: &wgpu::BindGroupLayout,
    buffers: &[Option<wgpu::VertexBufferLayout<'_>>],
    cutout_buffers: &[Option<wgpu::VertexBufferLayout<'_>>],
    depth_stencil: Option<wgpu::DepthStencilState>,
    cache: Option<&wgpu::PipelineCache>,
) -> OctaShadowResources {
    let octa_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("relic-shadow-octa-shader"),
        source: wgpu::ShaderSource::Wgsl(SHADOW_OCTA_WGSL.into()),
    });
    let octa_cutout_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("relic-shadow-octa-cutout-shader"),
        source: wgpu::ShaderSource::Wgsl(SHADOW_OCTA_CUTOUT_WGSL.into()),
    });
    let octa_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("relic-shadow-octa-bgl"),
        entries: &[uniform_entry(0, wgpu::ShaderStages::VERTEX)],
    });
    let octa_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("relic-shadow-octa-pl"),
        bind_group_layouts: &[Some(&octa_bgl)],
        immediate_size: 0,
    });
    let octa_cutout_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("relic-shadow-octa-cutout-pl"),
        bind_group_layouts: &[Some(&octa_bgl), Some(mat_bgl)],
        immediate_size: 0,
    });

    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("relic-shadow-octa-pipeline"),
        layout: Some(&octa_layout),
        vertex: wgpu::VertexState {
            module: &octa_shader,
            entry_point: Some("vs_octa"),
            compilation_options: Default::default(),
            buffers,
        },
        fragment: Some(wgpu::FragmentState {
            module: &octa_shader,
            entry_point: Some("fs_octa"),
            compilation_options: Default::default(),
            targets: &[],
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: Some(wgpu::Face::Back),
            ..Default::default()
        },
        depth_stencil: depth_stencil.clone(),
        multisample: wgpu::MultisampleState {
            count: 1,
            mask: !0,
            alpha_to_coverage_enabled: false,
        },
        multiview_mask: None,
        cache,
    });

    let cutout_pipelines = std::array::from_fn(|ds_idx| {
        let cull_mode = if ds_idx == 1 {
            None
        } else {
            Some(wgpu::Face::Back)
        };
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("relic-shadow-octa-cutout-pipeline"),
            layout: Some(&octa_cutout_layout),
            vertex: wgpu::VertexState {
                module: &octa_cutout_shader,
                entry_point: Some("vs_octa_cutout"),
                compilation_options: Default::default(),
                buffers: cutout_buffers,
            },
            fragment: Some(wgpu::FragmentState {
                module: &octa_cutout_shader,
                entry_point: Some("fs_octa_cutout"),
                compilation_options: Default::default(),
                targets: &[],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode,
                ..Default::default()
            },
            depth_stencil: depth_stencil.clone(),
            multisample: wgpu::MultisampleState {
                count: 1,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            multiview_mask: None,
            cache,
        })
    });

    let slot_buffers: [[wgpu::Buffer; 2]; MAX_SHADOW_MAPS] = std::array::from_fn(|i| {
        std::array::from_fn(|h| {
            let label = format!("relic-shadow-octa-slot-ub-{i}-{h}");
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(&label),
                contents: bytemuck::bytes_of(&OctaShadowSlotUniforms::zeroed()),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            })
        })
    });
    let slot_bind_groups: [[wgpu::BindGroup; 2]; MAX_SHADOW_MAPS] = std::array::from_fn(|i| {
        std::array::from_fn(|h| {
            let label = format!("relic-shadow-octa-slot-bg-{i}-{h}");
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&label),
                layout: &octa_bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: slot_buffers[i][h].as_entire_binding(),
                }],
            })
        })
    });

    OctaShadowResources {
        pipeline,
        cutout_pipelines,
        slot_buffers,
        slot_bind_groups,
    }
}
