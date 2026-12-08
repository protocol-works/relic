//! Instanced, depth-tested 3D mesh pass with PBR-style Cook-Torrance GGX metallic/roughness
//! shading, studio environment reflection, rim lighting, optional edge beveling, and linear
//! distance fog ([`InstancedMeshPass`]).
//!
//! Bind any [`MeshData`] ([`relic_core::box_mesh`], [`relic_core::sphere_mesh`],
//! [`relic_core::plane_mesh`], or custom geometry) and draw thousands of [`InstanceData`]
//! transforms — each with its own [`Material`] (`metallic`, `roughness`, `emissive`, `rim`) —
//! in a single instanced draw call.

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Quat, Vec3};
use relic_core::{Camera, MeshData, Transform};
pub use relic_core::{Material, StandardMaterial};
use wgpu::util::DeviceExt;

use crate::context::{TargetFormats, color_target, uniform_entry};

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct GpuVertex {
    pos: [f32; 3],
    normal: [f32; 3],
    uv: [f32; 2],
}

/// One instanced 3D mesh draw record (80 bytes, 16-byte aligned for the GPU).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct InstanceData {
    /// `xyz` world position; `w < 0` draws flat unlit color, `w >= 0` is emissive self-illumination.
    pub pos_emissive: [f32; 4],
    /// `xyz` per-axis scale applied to the mesh's local vertices; `w` fog weight (`1` = fogged, `0` = unfogged).
    pub scale_fog: [f32; 4],
    /// Unit rotation quaternion `[x, y, z, w]`.
    pub rotation: [f32; 4],
    /// **Linear** RGB base color in `xyz`; `w` = `metallic` (`0.0..=1.0`).
    pub color_metallic: [f32; 4],
    /// `x` = `roughness` (`0.04..=1.0`), `y` = `rim` (`0.0..=1.0`), `zw` reserved.
    pub material_params: [f32; 4],
}

impl InstanceData {
    /// An instance at `position` with non-uniform `scale`, `rotation`, and **linear** RGB color
    /// (defaulting to a balanced satin finish: `metallic = 0.1`, `roughness = 0.38`).
    #[inline]
    pub fn new(position: Vec3, scale: Vec3, rotation: Quat, linear_rgb: [f32; 3]) -> Self {
        Self {
            pos_emissive: [position.x, position.y, position.z, 0.0],
            scale_fog: [scale.x, scale.y, scale.z, 1.0],
            rotation: rotation.to_array(),
            color_metallic: [linear_rgb[0], linear_rgb[1], linear_rgb[2], 0.1],
            material_params: [0.38, 0.25, 0.0, 0.0],
        }
    }

    /// Builds an instance directly from a [`Transform`].
    #[inline]
    pub fn from_transform(transform: Transform, linear_rgb: [f32; 3]) -> Self {
        Self::new(
            transform.position,
            transform.scale,
            transform.rotation,
            linear_rgb,
        )
    }

    /// Decomposes a world `Mat4` (such as [`relic_core::SceneGraph::world_matrix`]) into an instance.
    #[inline]
    pub fn from_matrix(world: Mat4, linear_rgb: [f32; 3]) -> Self {
        let (scale, rotation, position) = world.to_scale_rotation_translation();
        Self::new(position, scale, rotation, linear_rgb)
    }

    /// Convenience for a unit-box [`InstancedMeshPass::boxes`] pass: a box of `size` at `center`.
    #[inline]
    pub fn box_at(center: Vec3, size: Vec3, rotation: Quat, linear_rgb: [f32; 3]) -> Self {
        Self::new(center, size, rotation, linear_rgb)
    }

    /// Convenience for a unit-box [`InstancedMeshPass::boxes`] pass: a cube of edge `size`.
    #[inline]
    pub fn cube(center: Vec3, size: f32, rotation: Quat, linear_rgb: [f32; 3]) -> Self {
        Self::new(center, Vec3::splat(size), rotation, linear_rgb)
    }

    /// Convenience for a unit-radius [`InstancedMeshPass::spheres`] pass: a sphere of `radius`.
    #[inline]
    pub fn sphere(center: Vec3, radius: f32, linear_rgb: [f32; 3]) -> Self {
        Self::new(center, Vec3::splat(radius), Quat::IDENTITY, linear_rgb)
    }

    /// Applies a complete [`Material`] (`color`, `metallic`, `roughness`, `emissive`, `rim`).
    #[inline]
    #[must_use]
    pub fn with_material(mut self, material: Material) -> Self {
        self.color_metallic = [
            material.color[0],
            material.color[1],
            material.color[2],
            material.metallic.clamp(0.0, 1.0),
        ];
        self.material_params[0] = material.roughness.clamp(0.04, 1.0);
        self.material_params[1] = material.rim.clamp(0.0, 2.0);
        self.pos_emissive[3] = material.emissive.max(0.0);
        self
    }

    /// Sets the metallic factor (`0.0..=1.0`).
    #[inline]
    #[must_use]
    pub fn with_metallic(mut self, metallic: f32) -> Self {
        self.color_metallic[3] = metallic.clamp(0.0, 1.0);
        self
    }

    /// Sets perceptual roughness (`0.04..=1.0`).
    #[inline]
    #[must_use]
    pub fn with_roughness(mut self, roughness: f32) -> Self {
        self.material_params[0] = roughness.clamp(0.04, 1.0);
        self
    }

    /// Sets grazing-angle rim intensity (`0.0..=2.0`).
    #[inline]
    #[must_use]
    pub fn with_rim(mut self, rim: f32) -> Self {
        self.material_params[1] = rim.clamp(0.0, 2.0);
        self
    }

    /// Draws flat unlit at full base color.
    #[inline]
    #[must_use]
    pub fn emissive(mut self) -> Self {
        self.pos_emissive[3] = -1.0;
        self
    }

    /// Adds self-illumination / glow boost (`0` = none). Ignored if flat [`Self::emissive`].
    #[inline]
    #[must_use]
    pub fn with_glow(mut self, glow: f32) -> Self {
        if self.pos_emissive[3] >= 0.0 {
            self.pos_emissive[3] = glow.max(0.0);
        }
        self
    }

    /// Excludes this instance from distance fog.
    #[inline]
    #[must_use]
    pub fn unfogged(mut self) -> Self {
        self.scale_fog[3] = 0.0;
        self
    }

    /// World position of the instance origin.
    #[inline]
    pub fn position(&self) -> Vec3 {
        Vec3::new(
            self.pos_emissive[0],
            self.pos_emissive[1],
            self.pos_emissive[2],
        )
    }
}

/// Scene-wide key light, studio reflection intensity, optional face-edge bevel, and linear fog
/// for an [`InstancedMeshPass`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lighting {
    /// Direction *towards* the primary key light (normalized in the shader).
    pub sun_dir: Vec3,
    /// **Linear** RGB tint of the primary key light (`[1.0, 1.0, 1.0]` = neutral white).
    pub sun_color: [f32; 3],
    /// Ambient / studio fill intensity.
    pub ambient: f32,
    /// **Linear** RGB tint of the ambient hemisphere fill (`[1.0, 1.0, 1.0]` = neutral white).
    pub ambient_color: [f32; 3],
    /// Key light radiance multiplier.
    pub diffuse: f32,
    /// Studio reflection & GGX specular intensity multiplier (`1.0` = standard PBR studio).
    pub specular: f32,
    /// Cool rim / counter-fill light intensity (`0.0` disables counter-fill).
    pub rim_light: f32,
    /// Face-UV edge bevel highlight (`0.0` for smooth spheres/planes; `0.06..0.2` for beveled boxes).
    pub bevel: f32,
    /// **Linear** fog color (usually matches the target clear color).
    pub fog_color: [f32; 3],
    /// Distance from the camera where fog begins.
    pub fog_near: f32,
    /// Distance where fog reaches 100%; `fog_far <= fog_near` disables fog.
    pub fog_far: f32,
}

impl Default for Lighting {
    fn default() -> Self {
        Self {
            sun_dir: Vec3::new(-0.45, 0.78, 0.72),
            sun_color: [1.0, 1.0, 1.0],
            ambient: 0.36,
            ambient_color: [1.0, 1.0, 1.0],
            diffuse: 1.15,
            specular: 1.0,
            rim_light: 0.42,
            bevel: 0.0,
            fog_color: [0.0, 0.0, 0.0],
            fog_near: 0.0,
            fog_far: 0.0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MeshUniforms {
    view_proj: [[f32; 4]; 4],
    camera_pos: [f32; 4],
    fog_color: [f32; 4],
    /// `xyz` key light direction, `w` bevel strength.
    sun_dir: [f32; 4],
    /// `x` fog near, `y` fog range, `z` ambient, `w` key radiance.
    params: [f32; 4],
    /// `x` specular/reflection scale, `y` rim/fill intensity, `zw` reserved.
    extra: [f32; 4],
    /// `xyz` linear key light RGB tint, `w` reserved.
    sun_color: [f32; 4],
    /// `xyz` linear ambient fill RGB tint, `w` reserved.
    ambient_color: [f32; 4],
}

const VERTEX_ATTRS: [wgpu::VertexAttribute; 3] =
    wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x2];
const INSTANCE_ATTRS: [wgpu::VertexAttribute; 5] = wgpu::vertex_attr_array![
    3 => Float32x4,
    4 => Float32x4,
    5 => Float32x4,
    6 => Float32x4,
    7 => Float32x4
];

const MESH_WGSL: &str = r#"
const PI: f32 = 3.14159265359;

struct Uniforms {
    view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    fog_color: vec4<f32>,
    sun_dir: vec4<f32>,
    params: vec4<f32>,
    extra: vec4<f32>,
    sun_color: vec4<f32>,
    ambient_color: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: Uniforms;

struct VertIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) inst_pos_emissive: vec4<f32>,
    @location(4) inst_scale_fog: vec4<f32>,
    @location(5) inst_rot: vec4<f32>,
    @location(6) inst_color_metallic: vec4<f32>,
    @location(7) inst_material: vec4<f32>,
};

struct VertOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) color_metallic: vec4<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) emissive_fog: vec2<f32>,
    @location(5) mat_params: vec2<f32>,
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
    out.color_metallic = v.inst_color_metallic;
    out.uv = v.uv;
    out.emissive_fog = vec2<f32>(v.inst_pos_emissive.w, v.inst_scale_fog.w);
    out.mat_params = v.inst_material.xy;
    return out;
}

fn d_ggx(ndoth: f32, alpha: f32) -> f32 {
    let a2 = alpha * alpha;
    let denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
    return a2 / max(PI * denom * denom, 1e-5);
}

fn g_schlick_ggx(ndotv: f32, roughness: f32) -> f32 {
    let r = roughness + 1.0;
    let k = (r * r) * 0.125;
    return ndotv / max(ndotv * (1.0 - k) + k, 1e-5);
}

fn g_smith(ndotv: f32, ndotl: f32, roughness: f32) -> f32 {
    return g_schlick_ggx(ndotv, roughness) * g_schlick_ggx(ndotl, roughness);
}

fn f_schlick(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
    return f0 + (vec3<f32>(1.0) - f0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}

fn f_schlick_roughness(cos_theta: f32, f0: vec3<f32>, roughness: f32) -> vec3<f32> {
    let max_f = max(vec3<f32>(1.0 - roughness), f0);
    return f0 + (max_f - f0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}

fn studio_env(refl: vec3<f32>, key_dir: vec3<f32>, key_tint: vec3<f32>, roughness: f32) -> vec3<f32> {
    let sky_t = smoothstep(-0.2, 0.9, refl.y);
    let ground = vec3<f32>(0.025, 0.022, 0.02);
    let zenith = vec3<f32>(0.24, 0.27, 0.34);
    let horizon = vec3<f32>(0.42, 0.40, 0.38) * exp(-abs(refl.y) * 5.0);

    // Overhead studio softbox + secondary cool rim panel, blurred as roughness rises.
    let soft_sharp = mix(28.0, 2.5, roughness);
    let softbox = pow(max(dot(refl, normalize(key_dir + vec3<f32>(0.0, 0.45, 0.0))), 0.0), soft_sharp)
        * (1.6 - 1.05 * roughness) * vec3<f32>(1.0, 0.96, 0.88) * key_tint;
    let cool_panel = pow(max(dot(refl, normalize(vec3<f32>(0.7, 0.35, -0.6))), 0.0), mix(18.0, 2.0, roughness))
        * (0.75 - 0.45 * roughness) * vec3<f32>(0.68, 0.82, 1.0);

    return mix(ground, zenith, sky_t) + horizon * (1.0 - 0.5 * roughness) + softbox + cool_panel;
}

fn brdf_light(
    n: vec3<f32>,
    v: vec3<f32>,
    l: vec3<f32>,
    radiance: vec3<f32>,
    albedo: vec3<f32>,
    f0: vec3<f32>,
    metallic: f32,
    roughness: f32,
    spec_scale: f32,
) -> vec3<f32> {
    let ndotl = max(dot(n, l), 0.0);
    if ndotl <= 0.0 {
        return vec3<f32>(0.0);
    }
    let ndotv = max(dot(n, v), 1e-4);
    let h = normalize(v + l);
    let ndoth = max(dot(n, h), 0.0);
    let vdoth = max(dot(v, h), 0.0);

    let alpha = max(roughness * roughness, 0.002);
    let d = d_ggx(ndoth, alpha);
    let g = g_smith(ndotv, ndotl, roughness);
    let f = f_schlick(vdoth, f0);

    let spec = (d * g * f) / max(4.0 * ndotv * ndotl, 1e-4) * spec_scale;
    let kd = (vec3<f32>(1.0) - f) * (1.0 - metallic);
    return (kd * albedo / PI + spec) * radiance * ndotl;
}

@fragment
fn fs_main(in: VertOut) -> @location(0) vec4<f32> {
    let albedo = in.color_metallic.rgb;
    let glow = in.emissive_fog.x;
    var shaded = albedo;

    if glow >= 0.0 {
        let metallic = clamp(in.color_metallic.w, 0.0, 1.0);
        let roughness = clamp(in.mat_params.x, 0.04, 1.0);
        let rim_strength = max(in.mat_params.y, 0.0);

        let n = normalize(in.world_normal);
        let v = normalize(u.camera_pos.xyz - in.world_pos);
        let ndotv = max(dot(n, v), 1e-4);
        let key_dir = normalize(u.sun_dir.xyz);
        let fill_dir = normalize(vec3<f32>(-key_dir.x * 0.8, 0.35, -key_dir.z * 0.9));

        let f0 = mix(vec3<f32>(0.045), albedo, metallic);
        let spec_scale = max(u.extra.x, 0.0);

        // Key light (tinted studio sun) + counter-fill light (cool slate rim).
        let key_tint = u.sun_color.rgb;
        let amb_tint = u.ambient_color.rgb;
        let key_rad = vec3<f32>(1.0, 0.97, 0.92) * key_tint * (u.params.w * 2.35);
        let fill_rad = vec3<f32>(0.72, 0.82, 1.0) * (u.extra.y * 1.45);
        var lo = brdf_light(n, v, key_dir, key_rad, albedo, f0, metallic, roughness, spec_scale)
            + brdf_light(n, v, fill_dir, fill_rad, albedo, f0, metallic, roughness, spec_scale);

        // Analytic studio IBL (hemisphere diffuse + softbox environment reflection).
        let f_env = f_schlick_roughness(ndotv, f0, roughness);
        let kd_env = (vec3<f32>(1.0) - f_env) * (1.0 - metallic);
        let hemi = mix(vec3<f32>(0.32, 0.30, 0.28), vec3<f32>(0.88, 0.92, 1.0), n.y * 0.5 + 0.5);
        let ambient_diff = kd_env * albedo * hemi * amb_tint * u.params.z;

        let refl = reflect(-v, n);
        let env_spec = studio_env(refl, key_dir, key_tint, roughness) * f_env * spec_scale;

        // Subtle grazing rim + optional box-face UV bevel highlight.
        let fresnel_rim = pow(1.0 - ndotv, 3.5) * rim_strength * u.extra.y
            * mix(vec3<f32>(0.55, 0.65, 0.8), albedo, metallic * 0.75);

        var bevel = vec3<f32>(0.0);
        if u.sun_dir.w > 0.0001 {
            let edge = min(min(in.uv.x, 1.0 - in.uv.x), min(in.uv.y, 1.0 - in.uv.y));
            let ndl = max(dot(n, key_dir), 0.0);
            let b = (1.0 - smoothstep(0.0, 0.07, edge)) * u.sun_dir.w * (0.35 + 0.65 * ndl);
            bevel = mix(albedo, vec3<f32>(1.0, 0.97, 0.9), 0.45) * b;
        }

        let hdr = ambient_diff + env_spec + lo + fresnel_rim + bevel + albedo * (glow * 1.15);
        // Gentle filmic highlight rolloff keeps blazing GGX metallic glints rich without clipping.
        shaded = hdr / (vec3<f32>(1.0) + hdr * 0.22);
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

/// Draws up to `capacity` [`InstanceData`] transforms of a [`MeshData`] in one instanced draw call.
#[derive(Debug)]
pub struct InstancedMeshPass {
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

impl InstancedMeshPass {
    /// Builds an instanced pass over `mesh` for `formats` with room for `capacity` instances.
    pub fn new(
        device: &wgpu::Device,
        formats: TargetFormats,
        mesh: &MeshData,
        capacity: usize,
    ) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-mesh-shader"),
            source: wgpu::ShaderSource::Wgsl(MESH_WGSL.into()),
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-mesh-bgl"),
            entries: &[uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT)],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-mesh-pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let buffers = [
            Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<GpuVertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &VERTEX_ATTRS,
            }),
            Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<InstanceData>() as u64,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &INSTANCE_ATTRS,
            }),
        ];
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("relic-mesh-pipeline"),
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

        let gpu_verts: Vec<GpuVertex> = if mesh.vertices.is_empty() {
            vec![GpuVertex::zeroed()]
        } else {
            mesh.vertices
                .iter()
                .map(|v| GpuVertex {
                    pos: v.pos,
                    normal: v.normal,
                    uv: v.uv,
                })
                .collect()
        };
        let indices: &[u16] = if mesh.indices.is_empty() {
            &[0, 0, 0]
        } else {
            &mesh.indices
        };

        let vertex_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-mesh-vb"),
            contents: bytemuck::cast_slice(&gpu_verts),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let index_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-mesh-ib"),
            contents: bytemuck::cast_slice(indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        let capacity = capacity.max(1);
        let instance_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-mesh-instances"),
            size: (capacity * std::mem::size_of::<InstanceData>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-mesh-uniforms"),
            contents: bytemuck::bytes_of(&MeshUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-mesh-bg"),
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
            index_count: mesh.indices.len() as u32,
            instance_buf,
            uniform_buf,
            bind_group,
            capacity,
            count: 0,
        }
    }

    /// Convenience constructor for instanced unit boxes ([`MeshData::unit_box`]).
    pub fn boxes(device: &wgpu::Device, formats: TargetFormats, capacity: usize) -> Self {
        Self::new(device, formats, &MeshData::unit_box(), capacity)
    }

    /// Convenience constructor for instanced unit-radius spheres ([`MeshData::unit_sphere`]).
    pub fn spheres(
        device: &wgpu::Device,
        formats: TargetFormats,
        stacks: u32,
        slices: u32,
        capacity: usize,
    ) -> Self {
        Self::new(
            device,
            formats,
            &MeshData::unit_sphere(stacks, slices),
            capacity,
        )
    }

    /// Convenience constructor for instanced unit horizontal planes ([`MeshData::unit_plane`]).
    pub fn planes(device: &wgpu::Device, formats: TargetFormats, capacity: usize) -> Self {
        Self::new(device, formats, &MeshData::unit_plane(), capacity)
    }

    /// Maximum instances per frame.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Grows the GPU instance buffer (rounding up to the next power of two) when `needed`
    /// exceeds [`Self::capacity`], so dynamic scenes never silently drop instances.
    pub fn ensure_capacity(&mut self, device: &wgpu::Device, needed: usize) {
        if needed <= self.capacity {
            return;
        }
        let new_cap = needed.next_power_of_two().max(1);
        self.instance_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-mesh-instances"),
            size: (new_cap * std::mem::size_of::<InstanceData>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.capacity = new_cap;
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
        lighting: &Lighting,
        instances: &[InstanceData],
    ) -> u32 {
        let fog_range = (lighting.fog_far - lighting.fog_near).max(0.0);
        let uniforms = MeshUniforms {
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
            extra: [lighting.specular, lighting.rim_light, 0.0, 0.0],
            sun_color: [
                lighting.sun_color[0],
                lighting.sun_color[1],
                lighting.sun_color[2],
                0.0,
            ],
            ambient_color: [
                lighting.ambient_color[0],
                lighting.ambient_color[1],
                lighting.ambient_color[2],
                0.0,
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
        if self.count == 0 || self.index_count == 0 {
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
    fn instance_and_uniform_layouts_are_16_byte_aligned_and_materials_compose() {
        assert_eq!(std::mem::size_of::<InstanceData>(), 80);
        assert_eq!(std::mem::size_of::<InstanceData>() % 16, 0);
        assert_eq!(std::mem::size_of::<MeshUniforms>() % 16, 0);

        let gold = Material::metal([0.9, 0.7, 0.2], 0.08).with_rim(0.4);
        let inst = InstanceData::sphere(Vec3::ONE, 0.75, [0.0; 3])
            .with_material(gold)
            .with_glow(0.3)
            .unfogged();
        assert!((inst.color_metallic[3] - 1.0).abs() < 1e-6);
        assert!((inst.material_params[0] - 0.08).abs() < 1e-6);
        assert!((inst.pos_emissive[3] - 0.3).abs() < 1e-6);
        assert!(inst.scale_fog[3].abs() < 1e-6);

        let e = inst.emissive().with_glow(2.0);
        assert!(
            e.pos_emissive[3] < 0.0,
            "glow must not cancel flat emissive"
        );
        assert_eq!(e.position(), Vec3::ONE);
    }
}
