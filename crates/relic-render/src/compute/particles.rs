//! Zero-copy 1,000,000+ GPU compute particle simulator and hardware-instanced billboard renderer
//! ([`GpuParticleSystem`], [`GpuParticleParams`], [`GpuSimParticle`]).

use std::num::NonZeroU64;
use std::sync::OnceLock;
use std::sync::atomic::AtomicU32;

use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use relic_core::{Camera, Film, IrradianceVolume, MeshData};
use relic_physics::PhysicsWorld;
use wgpu::util::DeviceExt;

use crate::context::{DEPTH_FORMAT, TargetFormats, color_target, supports_compute};
use crate::film::{FilmUniforms, film_wgsl};
use crate::irradiance_volume::probe_variant_wgsl;

use super::colliders::{
    COLLIDER_COMMON_FUNCS_WGSL, COLLIDER_COMMON_STRUCTS_WGSL, GpuBvhNode, GpuBvhTri,
    GpuColliderBody, GpuColliderState, GpuPrimitiveBank,
};
use super::particle_probe_light::{PROBE_SHADER, ParticleProbeLight};
use super::taa_mask::reactive_mask_pipeline;
use super::{
    UNIFORM_RING_SLOTS, dynamic_uniform_entry, next_ring_offset, static_uniform_entry,
    storage_entry, uniform_ring_stride,
};

const PARTICLE_WORKGROUP_SIZE: u32 = 256;
const FLOOR_RESTITUTION: f32 = 0.55;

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
struct UnitQuadVertex {
    quad: [f32; 2],
}

const UNIT_QUAD_VERTICES: [UnitQuadVertex; 4] = [
    UnitQuadVertex { quad: [-1.0, -1.0] },
    UnitQuadVertex { quad: [1.0, -1.0] },
    UnitQuadVertex { quad: [1.0, 1.0] },
    UnitQuadVertex { quad: [-1.0, 1.0] },
];

const UNIT_QUAD_INDICES: [u16; 6] = [0, 1, 2, 0, 2, 3];

const UNIT_QUAD_ATTRS: [wgpu::VertexAttribute; 1] = wgpu::vertex_attr_array![0 => Float32x2];
const PARTICLE_INSTANCE_ATTRS: [wgpu::VertexAttribute; 3] = wgpu::vertex_attr_array![
    1 => Float32x4,
    2 => Float32x4,
    3 => Float32x4
];

#[inline]
fn pcg_hash(input: u32) -> u32 {
    let state = input.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let word = ((state >> ((state >> 28).wrapping_add(4))) ^ state).wrapping_mul(277_803_737);
    (word >> 22) ^ word
}

#[inline]
fn pcg_f32(seed: &mut u32) -> f32 {
    *seed = pcg_hash(*seed);
    (*seed as f32) * (1.0 / (1u64 << 32) as f32)
}

#[inline]
fn cosmic_palette(u: f32, brightness: f32) -> [f32; 4] {
    let gold = Vec3::new(1.00, 0.66, 0.16);
    let cyan = Vec3::new(0.14, 0.82, 1.00);
    let magenta = Vec3::new(0.96, 0.22, 0.78);
    let rgb = if u < 0.5 {
        gold.lerp(cyan, u * 2.0)
    } else {
        cyan.lerp(magenta, (u - 0.5) * 2.0)
    } * brightness;
    [rgb.x, rgb.y, rgb.z, 0.9]
}

/// Packed GPU state for one simulated particle (48 bytes, 16-byte aligned).
///
/// Stored inside a single `STORAGE | VERTEX` GPU buffer updated in place by the compute pass and
/// bound directly as per-instance vertex attributes (`@location(1..=3)`) during rendering —
/// eliminating CPU readback and vertex-stage storage-buffer indirection.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuSimParticle {
    /// `xyz` = world-space position; `w` = remaining lifetime in seconds (`<= 0.0` triggers respawn).
    pub pos_life: [f32; 4],
    /// `xyz` = world-space velocity; `w` = world-space particle radius.
    pub vel_size: [f32; 4],
    /// **Linear** RGBA particle color and opacity.
    pub color: [f32; 4],
}

impl GpuSimParticle {
    /// Constructs a particle from world `position`, remaining `lifetime` (seconds), world
    /// `velocity`, world `radius`, and **linear** RGBA `color`.
    #[inline]
    pub const fn new(
        position: Vec3,
        lifetime: f32,
        velocity: Vec3,
        radius: f32,
        color: [f32; 4],
    ) -> Self {
        Self {
            pos_life: [position.x, position.y, position.z, lifetime],
            vel_size: [velocity.x, velocity.y, velocity.z, radius],
            color,
        }
    }

    /// World-space particle center.
    #[inline]
    pub fn position(&self) -> Vec3 {
        Vec3::new(self.pos_life[0], self.pos_life[1], self.pos_life[2])
    }

    /// Remaining lifetime in seconds.
    #[inline]
    pub fn lifetime(&self) -> f32 {
        self.pos_life[3]
    }

    /// World-space particle velocity.
    #[inline]
    pub fn velocity(&self) -> Vec3 {
        Vec3::new(self.vel_size[0], self.vel_size[1], self.vel_size[2])
    }

    /// World-space billboard radius.
    #[inline]
    pub fn radius(&self) -> f32 {
        self.vel_size[3]
    }
}

/// Physical and rendering parameters governing a [`GpuParticleSystem`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GpuParticleParams {
    /// Center of the spherical emission volume in world space (default [`Vec3::ZERO`]).
    pub emitter_origin: Vec3,
    /// Radius of the spherical emission volume in world units (default `2.5`).
    pub emitter_radius: f32,
    /// World-space point attractor / repulsor center (default [`Vec3::ZERO`]).
    pub attractor_pos: Vec3,
    /// Signed radial acceleration towards [`Self::attractor_pos`] (`> 0.0` attracts, `< 0.0` repels;
    /// default `4.5`).
    pub attractor_strength: f32,
    /// Magnitude of 3D divergence-free curl-noise turbulence acceleration (default `2.8`).
    pub curl_strength: f32,
    /// Spatial frequency of the 3D curl-noise potential field (default `0.45`).
    pub curl_frequency: f32,
    /// Exponential velocity drag coefficient in `1/s` (default `0.85`).
    pub drag: f32,
    /// Constant world-space gravitational acceleration (default `Vec3::new(0.0, -0.4, 0.0)`).
    pub gravity: Vec3,
    /// Base world-space particle radius (default `0.032`).
    pub point_size: f32,
    /// Optional horizontal floor plane height `y`; particles bounce above `y` with restitution
    /// `0.55` (default `None`).
    pub floor_y: Option<f32>,
    /// When `true` and a `1×` or `4×` `Depth32Float` scene depth view is supplied to
    /// [`GpuParticleSystem::step`], projects predicted world positions by `view_proj`, samples
    /// `textureLoad(scene_depth, px, 0)`, and reflects velocities off 3D scene depth surfaces
    /// (default `false`).
    pub depth_collision: bool,
    /// When `true`, renders with additive glow blending (`src * alpha + dst`); when `false`, uses
    /// standard straight-alpha blending (default `true`).
    pub additive: bool,
    /// When `true`, each particle's colour is multiplied by the baked light of the probes around
    /// it, from the volume given to [`GpuParticleSystem::set_irradiance_volume`]. Without a
    /// volume the particles keep their own colour (default `false`).
    pub probe_light: bool,
}

impl Default for GpuParticleParams {
    fn default() -> Self {
        Self::new()
    }
}

impl GpuParticleParams {
    /// Default cosmic curl-noise + central-attractor preset.
    #[inline]
    pub const fn new() -> Self {
        Self {
            emitter_origin: Vec3::ZERO,
            emitter_radius: 2.5,
            attractor_pos: Vec3::ZERO,
            attractor_strength: 4.5,
            curl_strength: 2.8,
            curl_frequency: 0.45,
            drag: 0.85,
            gravity: Vec3::new(0.0, -0.4, 0.0),
            point_size: 0.032,
            floor_y: None,
            depth_collision: false,
            additive: true,
            probe_light: false,
        }
    }

    /// Sets [`Self::emitter_origin`] and [`Self::emitter_radius`].
    #[inline]
    #[must_use]
    pub const fn with_emitter(mut self, origin: Vec3, radius: f32) -> Self {
        self.emitter_origin = origin;
        self.emitter_radius = radius;
        self
    }

    /// Sets [`Self::attractor_pos`] and signed [`Self::attractor_strength`].
    #[inline]
    #[must_use]
    pub const fn with_attractor(mut self, pos: Vec3, strength: f32) -> Self {
        self.attractor_pos = pos;
        self.attractor_strength = strength;
        self
    }

    /// Sets [`Self::curl_strength`] and [`Self::curl_frequency`].
    #[inline]
    #[must_use]
    pub const fn with_curl(mut self, strength: f32, frequency: f32) -> Self {
        self.curl_strength = strength;
        self.curl_frequency = frequency;
        self
    }

    /// Sets [`Self::drag`].
    #[inline]
    #[must_use]
    pub const fn with_drag(mut self, drag: f32) -> Self {
        self.drag = drag;
        self
    }

    /// Sets [`Self::gravity`].
    #[inline]
    #[must_use]
    pub const fn with_gravity(mut self, gravity: Vec3) -> Self {
        self.gravity = gravity;
        self
    }

    /// Sets [`Self::point_size`].
    #[inline]
    #[must_use]
    pub const fn with_point_size(mut self, point_size: f32) -> Self {
        self.point_size = point_size;
        self
    }

    /// Sets [`Self::floor_y`] analytic floor collision plane (`Some(y)` enables bounce with
    /// restitution `0.55`).
    #[inline]
    #[must_use]
    pub const fn with_floor_y(mut self, floor_y: Option<f32>) -> Self {
        self.floor_y = floor_y;
        self
    }

    /// Enables or disables screen-space 3D scene depth collision.
    #[inline]
    #[must_use]
    pub const fn with_depth_collision(mut self, enabled: bool) -> Self {
        self.depth_collision = enabled;
        self
    }

    /// Selects additive glow (`true`) or straight-alpha (`false`) blending.
    #[inline]
    #[must_use]
    pub const fn with_additive(mut self, additive: bool) -> Self {
        self.additive = additive;
        self
    }

    /// Lights the particles by the baked probes around them ([`Self::probe_light`]).
    #[inline]
    #[must_use]
    pub const fn with_probe_light(mut self, probe_light: bool) -> Self {
        self.probe_light = probe_light;
        self
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(super) struct ParticleSimUniforms {
    pub(super) view_proj: [[f32; 4]; 4],
    pub(super) inv_view_proj: [[f32; 4]; 4],
    pub(super) camera_pos: [f32; 4],
    pub(super) emitter_origin_radius: [f32; 4],
    pub(super) attractor_pos_strength: [f32; 4],
    pub(super) gravity_drag: [f32; 4],
    pub(super) curl_time_dt: [f32; 4],
    pub(super) size_floor: [f32; 4],
    pub(super) counts_flags: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(super) struct ParticleDrawUniforms {
    pub(super) view_proj: [[f32; 4]; 4],
    pub(super) camera_right_scale: [f32; 4],
    pub(super) camera_up: [f32; 4],
    pub(super) camera_pos: [f32; 4],
    pub(super) film: FilmUniforms,
}

const PARTICLE_DEPTH_1X_DECL: &str = r#"
@group(1) @binding(0) var scene_depth: texture_depth_2d;

fn load_scene_depth(px: vec2<i32>) -> f32 {
    return textureLoad(scene_depth, px, 0);
}

fn scene_depth_dims() -> vec2<u32> {
    return textureDimensions(scene_depth);
}
"#;

const PARTICLE_DEPTH_MSAA_DECL: &str = r#"
@group(1) @binding(0) var scene_depth: texture_depth_multisampled_2d;

fn load_scene_depth(px: vec2<i32>) -> f32 {
    return textureLoad(scene_depth, px, 0);
}

fn scene_depth_dims() -> vec2<u32> {
    return textureDimensions(scene_depth);
}
"#;

const PARTICLE_COMPUTE_BINDINGS_WGSL: &str = r#"
const TAU: f32 = 6.28318530718;

struct SimParticle {
    pos_life: vec4<f32>,
    vel_size: vec4<f32>,
    color: vec4<f32>,
};

struct SimUniforms {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    emitter_origin_radius: vec4<f32>,
    attractor_pos_strength: vec4<f32>,
    gravity_drag: vec4<f32>,
    curl_time_dt: vec4<f32>,
    size_floor: vec4<f32>,
    counts_flags: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var<storage, read_write> particles: array<SimParticle>;
@group(0) @binding(4) var<storage, read> bvh_nodes: array<BvhNode>;
@group(0) @binding(5) var<storage, read> bvh_tris: array<BvhTri>;
@group(0) @binding(6) var<uniform> colliders: GpuPrimitiveBank;
"#;

const PARTICLE_COMPUTE_BODY_WGSL: &str = r#"
fn pcg_hash(v: u32) -> u32 {
    let state = v * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn rand01(state: ptr<function, u32>) -> f32 {
    let next = pcg_hash(*state);
    *state = next;
    return f32(next) * (1.0 / 4294967296.0);
}

fn lattice_potential(cell: vec3<i32>) -> vec3<f32> {
    let hx = (u32(cell.x) * 73856093u) ^ (u32(cell.y) * 19349663u) ^ (u32(cell.z) * 83492791u);
    let h0 = pcg_hash(hx);
    let h1 = pcg_hash(h0 ^ 0x9e3779b9u);
    let h2 = pcg_hash(h1 ^ 0x85ebca6bu);
    return vec3<f32>(
        f32(h0) * (2.0 / 4294967296.0) - 1.0,
        f32(h1) * (2.0 / 4294967296.0) - 1.0,
        f32(h2) * (2.0 / 4294967296.0) - 1.0,
    );
}

fn curl_noise_3d(p: vec3<f32>) -> vec3<f32> {
    let i0 = vec3<i32>(floor(p));
    let f = p - floor(p);
    let w = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    let dw = 30.0 * f * f * (f - vec3<f32>(1.0)) * (f - vec3<f32>(1.0));

    let c000 = lattice_potential(i0 + vec3<i32>(0, 0, 0));
    let c100 = lattice_potential(i0 + vec3<i32>(1, 0, 0));
    let c010 = lattice_potential(i0 + vec3<i32>(0, 1, 0));
    let c110 = lattice_potential(i0 + vec3<i32>(1, 1, 0));
    let c001 = lattice_potential(i0 + vec3<i32>(0, 0, 1));
    let c101 = lattice_potential(i0 + vec3<i32>(1, 0, 1));
    let c011 = lattice_potential(i0 + vec3<i32>(0, 1, 1));
    let c111 = lattice_potential(i0 + vec3<i32>(1, 1, 1));

    let x00 = mix(c000, c100, w.x);
    let x10 = mix(c010, c110, w.x);
    let x01 = mix(c001, c101, w.x);
    let x11 = mix(c011, c111, w.x);

    let dx00 = c100 - c000;
    let dx10 = c110 - c010;
    let dx01 = c101 - c001;
    let dx11 = c111 - c011;

    let dpsi_dx = mix(mix(dx00, dx10, w.y), mix(dx01, dx11, w.y), w.z) * dw.x;
    let dpsi_dy = mix(x10 - x00, x11 - x01, w.z) * dw.y;
    let y0 = mix(x00, x10, w.y);
    let y1 = mix(x01, x11, w.y);
    let dpsi_dz = (y1 - y0) * dw.z;

    return vec3<f32>(
        dpsi_dz.y - dpsi_dy.z,
        dpsi_dx.z - dpsi_dz.x,
        dpsi_dy.x - dpsi_dx.y,
    );
}

fn cosmic_color(u_pal: f32, bright: f32) -> vec4<f32> {
    let gold = vec3<f32>(1.00, 0.66, 0.16);
    let cyan = vec3<f32>(0.14, 0.82, 1.00);
    let magenta = vec3<f32>(0.96, 0.22, 0.78);
    var rgb: vec3<f32>;
    if u_pal < 0.5 {
        rgb = mix(gold, cyan, u_pal * 2.0);
    } else {
        rgb = mix(cyan, magenta, (u_pal - 0.5) * 2.0);
    }
    return vec4<f32>(rgb * bright, 0.9);
}

fn unproject_world(uv: vec2<f32>, depth: f32) -> vec3<f32> {
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
    let w = u.inv_view_proj * ndc;
    return w.xyz / max(abs(w.w), 1e-6);
}

fn respawn_particle(idx: u32, epoch: u32) -> SimParticle {
    var rng = pcg_hash(idx ^ (epoch * 2654435761u + 1013904223u));
    let u1 = rand01(&rng);
    let u2 = rand01(&rng);
    let u3 = rand01(&rng);
    let u_life = rand01(&rng);
    let u_size = rand01(&rng);
    let u_pal = rand01(&rng);
    let u_br = rand01(&rng);

    let cos_t = 2.0 * u1 - 1.0;
    let sin_t = sqrt(max(1.0 - cos_t * cos_t, 0.0));
    let phi = TAU * u2;
    let dir = vec3<f32>(sin_t * cos(phi), cos_t, sin_t * sin(phi));
    let rad = max(u.emitter_origin_radius.w, 0.0) * pow(max(u3, 1e-6), 0.33333334);
    var pos = u.emitter_origin_radius.xyz + dir * rad;
    let p_radius = max(u.size_floor.x, 1e-4) * (0.75 + 0.5 * u_size);

    if u.counts_flags.y != 0u {
        pos.y = max(pos.y, u.size_floor.y + p_radius);
    }

    let tangent = vec3<f32>(-dir.z, 0.25 * dir.y, dir.x);
    let vel = tangent * 0.65;
    let life = 1.2 + u_life * 4.8;
    let col = cosmic_color(u_pal, 0.8 + 0.45 * u_br);

    var out: SimParticle;
    out.pos_life = vec4<f32>(pos, life);
    out.vel_size = vec4<f32>(vel, p_radius);
    out.color = col;
    return out;
}

@compute @workgroup_size(256)
fn cs_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if idx >= u.counts_flags.x {
        return;
    }

    let dt = clamp(u.curl_time_dt.w, 0.0, 0.1);
    let time = u.curl_time_dt.z;
    var p = particles[idx];

    var life = p.pos_life.w - dt;
    if life <= 0.0 {
        particles[idx] = respawn_particle(idx, u.counts_flags.w + 1u);
        return;
    }

    let pos = p.pos_life.xyz;
    var vel = p.vel_size.xyz;
    let radius = max(p.vel_size.w, 1e-4);

    let curl_q = pos * u.curl_time_dt.y + vec3<f32>(0.0, time * 0.22, time * 0.15);
    let curl_acc = curl_noise_3d(curl_q) * u.curl_time_dt.x;

    let to_attr = u.attractor_pos_strength.xyz - pos;
    let dist2 = dot(to_attr, to_attr) + 0.12;
    let inv_dist = inverseSqrt(dist2);
    let attr_acc = to_attr * (inv_dist * u.attractor_pos_strength.w / max(dist2 * 0.25 + 1.0, 0.25));

    let acc = curl_acc + attr_acc + u.gravity_drag.xyz;
    let damping = exp(-max(u.gravity_drag.w, 0.0) * dt);
    vel = (vel + acc * dt) * damping;

    var next_pos = pos + vel * dt;
    let restitution = u.size_floor.z;

    let p_skin = max(radius, 0.008);
    var col_state = CollideState(next_pos, vel, vec3<f32>(0.0), 0u, 0.0);
    col_state = resolve_collider_primitives(col_state, p_skin, false);
    col_state = resolve_trimesh_bvh(pos, col_state, p_skin, false);
    next_pos = col_state.pos;
    vel = col_state.vel;

    if u.counts_flags.z != 0u {
        let clip = u.view_proj * vec4<f32>(next_pos, 1.0);
        if clip.w > 1e-4 {
            let ndc = clip.xyz / clip.w;
            if abs(ndc.x) < 0.995 && abs(ndc.y) < 0.995 && ndc.z > 0.0 && ndc.z < 1.0 {
                let dims_u = scene_depth_dims();
                let dims = vec2<f32>(max(dims_u, vec2<u32>(1u)));
                let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
                let max_px = max(vec2<i32>(dims_u) - vec2<i32>(1), vec2<i32>(0));
                let px = clamp(vec2<i32>(uv * dims), vec2<i32>(0), max_px);
                let scene_d = load_scene_depth(px);

                if scene_d < 0.9999 && ndc.z >= scene_d {
                    let uv_c = (vec2<f32>(px) + vec2<f32>(0.5)) / dims;
                    let surf_c = unproject_world(uv_c, scene_d);
                    let pen = length(next_pos - surf_c);
                    let thickness = max(length(vel) * dt * 4.0 + radius * 4.0, 0.55);

                    if pen <= thickness {
                        let px_r = clamp(px + vec2<i32>(1, 0), vec2<i32>(0), max_px);
                        let px_l = clamp(px + vec2<i32>(-1, 0), vec2<i32>(0), max_px);
                        let px_d = clamp(px + vec2<i32>(0, 1), vec2<i32>(0), max_px);
                        let px_u = clamp(px + vec2<i32>(0, -1), vec2<i32>(0), max_px);

                        let d_r = load_scene_depth(px_r);
                        let d_l = load_scene_depth(px_l);
                        let d_d = load_scene_depth(px_d);
                        let d_u = load_scene_depth(px_u);

                        let use_r = abs(d_r - scene_d) <= abs(d_l - scene_d);
                        let use_d = abs(d_d - scene_d) <= abs(d_u - scene_d);

                        let px_h = select(px_l, px_r, use_r);
                        let d_h = select(d_l, d_r, use_r);
                        let px_v = select(px_u, px_d, use_d);
                        let d_v = select(d_u, d_d, use_d);

                        let surf_h = unproject_world((vec2<f32>(px_h) + vec2<f32>(0.5)) / dims, d_h);
                        let surf_v = unproject_world((vec2<f32>(px_v) + vec2<f32>(0.5)) / dims, d_v);

                        let dh = select(surf_c - surf_h, surf_h - surf_c, use_r);
                        let dv = select(surf_c - surf_v, surf_v - surf_c, use_d);
                        var n = cross(dv, dh);
                        let n_len2 = dot(n, n);
                        let to_cam = u.camera_pos.xyz - surf_c;
                        if n_len2 > 1e-10 {
                            n = n * inverseSqrt(n_len2);
                            if dot(n, to_cam) < 0.0 {
                                n = -n;
                            }
                        } else {
                            n = normalize(select(vec3<f32>(0.0, 0.0, 1.0), to_cam, dot(to_cam, to_cam) > 1e-8));
                        }

                        next_pos = surf_c + n * (radius + 0.006);
                        let vn = dot(vel, n);
                        if vn < 0.0 {
                            vel = vel - (1.0 + restitution) * vn * n;
                        }
                    }
                }
            }
        }
    }

    if u.counts_flags.y != 0u {
        let min_y = u.size_floor.y + radius;
        if next_pos.y < min_y {
            next_pos.y = min_y;
            if vel.y < 0.0 {
                vel.y = -vel.y * restitution;
                vel.x = vel.x * 0.92;
                vel.z = vel.z * 0.92;
            }
        }
    }

    p.pos_life = vec4<f32>(next_pos, life);
    p.vel_size = vec4<f32>(vel, p.vel_size.w);
    particles[idx] = p;
}
"#;

const PARTICLE_RENDER_WGSL: &str = r#"
struct DrawUniforms {
    view_proj: mat4x4<f32>,
    camera_right_scale: vec4<f32>,
    camera_up: vec4<f32>,
    camera_pos: vec4<f32>,
    film: array<vec4<f32>, 19>,
};

@group(0) @binding(0) var<uniform> u: DrawUniforms;

struct VertIn {
    @location(0) quad: vec2<f32>,
    @location(1) pos_life: vec4<f32>,
    @location(2) vel_size: vec4<f32>,
    @location(3) color: vec4<f32>,
};

struct VertOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) local_xy: vec2<f32>,
    @location(1) color: vec4<f32>,
    //PROBE_VARYINGS
    @location(4) @interpolate(flat) center: vec3<f32>,
};

@vertex
fn vs_main(v: VertIn) -> VertOut {
    let radius = max(v.vel_size.w * u.camera_right_scale.w, 1e-4);
    let world_pos = v.pos_life.xyz
        + (u.camera_right_scale.xyz * v.quad.x + u.camera_up.xyz * v.quad.y) * radius;
    let life_fade = clamp(v.pos_life.w * 2.5, 0.0, 1.0);

    var out: VertOut;
    out.clip_pos = u.view_proj * vec4<f32>(world_pos, 1.0);
    out.local_xy = v.quad;
    out.color = vec4<f32>(v.color.rgb, v.color.a * life_fade);
    out.center = v.pos_life.xyz;
    //PROBE_VERTEX
    return out;
}

@fragment
fn fs_main(in: VertOut) -> @location(0) vec4<f32> {
    let r2 = dot(in.local_xy, in.local_xy);
    if r2 > 1.0 {
        discard;
    }
    let falloff = exp(-r2 * 3.0) * (1.0 - r2);
    let core = exp(-r2 * 9.5) * 0.45;
    let alpha = clamp(in.color.a * (falloff + core), 0.0, 1.0);
    if alpha < 0.003 {
        discard;
    }
    let rgb = in.color.rgb/*PROBE_SURFACE*/ * (1.0 + core);
    return vec4<f32>(film(rgb, in.center), alpha);
}

/// TAA reactive mask: the whole disc a particle may cover.
@fragment
fn fs_mask(in: VertOut) -> @location(0) vec4<f32> {
    if dot(in.local_xy, in.local_xy) > 1.0 {
        discard;
    }
    return vec4<f32>(1.0);
}
"#;

/// Zero-copy GPU compute particle simulator and hardware-instanced billboard renderer capable of
/// stepping and drawing **1,000,000+** particles in a single draw call.
///
/// Particle state lives permanently inside one `STORAGE | VERTEX` [`wgpu::Buffer`]:
/// * [`Self::step`] dispatches a `@workgroup_size(256)` compute shader integrating 3D
///   divergence-free curl noise, signed point attraction/repulsion, gravity, exponential drag,
///   analytic floor bounce, optional `1×`/`4×` MSAA scene depth collision, and deterministic PCG
///   respawn.
/// * [`Self::draw`] binds that exact buffer directly as `@location(1..=3)` (`VertexStepMode::Instance`)
///   alongside a 4-vertex unit quad — zero CPU readback and zero vertex-shader storage-buffer
///   reads.
#[derive(Debug)]
pub struct GpuParticleSystem {
    device: wgpu::Device,
    particle_buf: wgpu::Buffer,
    quad_vb: wgpu::Buffer,
    quad_ib: wgpu::Buffer,
    sim_uniform_buf: wgpu::Buffer,
    sim_uniform_stride: u64,
    sim_slot_cursor: AtomicU32,
    sim_bgl: wgpu::BindGroupLayout,
    sim_bg: wgpu::BindGroup,
    colliders: GpuColliderState,
    depth_1x_bgl: wgpu::BindGroupLayout,
    depth_msaa_bgl: wgpu::BindGroupLayout,
    dummy_depth_1x_bg: wgpu::BindGroup,
    compute_pipeline_1x: wgpu::ComputePipeline,
    compute_pipeline_msaa: wgpu::ComputePipeline,
    draw_uniform_buf: wgpu::Buffer,
    draw_uniform_stride: u64,
    film: Option<Film>,
    draw_slot_cursor: AtomicU32,
    draw_bg: wgpu::BindGroup,
    /// Indexed by `[probe as usize][additive as usize]`, where `probe` is the shader variant
    /// that reads the probe volume.
    render_pipelines: [[wgpu::RenderPipeline; 2]; 2],
    /// Shader and layout of the plain render variant, for the TAA reactive mask pipeline.
    mask_source: (wgpu::ShaderModule, wgpu::PipelineLayout),
    /// Built on the first [`Self::draw_taa_mask`].
    mask_pipeline: OnceLock<wgpu::RenderPipeline>,
    probe_light: ParticleProbeLight,
    capacity: u32,
    active_count: u32,
    step_counter: u32,
    seed_point_size: f32,
    params: GpuParticleParams,
}

impl GpuParticleSystem {
    /// Allocates and deterministically seeds a GPU compute particle system for `formats`.
    ///
    /// Returns `None` gracefully when `!supports_compute(device)` or when the device cannot
    /// execute `@workgroup_size(256)` compute shaders. Otherwise clamps `requested_count` to
    /// `(max_storage_buffer_binding_size / 48).min(max_buffer_size / 48).min(max_compute_workgroups_per_dimension * 256)`.
    pub fn try_new(
        device: &wgpu::Device,
        formats: TargetFormats,
        requested_count: u32,
        params: GpuParticleParams,
    ) -> Option<Self> {
        if !supports_compute(device) {
            return None;
        }
        let limits = device.limits();
        if limits.max_compute_workgroup_size_x < PARTICLE_WORKGROUP_SIZE
            || limits.max_compute_invocations_per_workgroup < PARTICLE_WORKGROUP_SIZE
        {
            return None;
        }

        let stride = std::mem::size_of::<GpuSimParticle>() as u64;
        let max_by_storage = limits.max_storage_buffer_binding_size / stride;
        let max_by_buffer = limits.max_buffer_size / stride;
        let max_by_dispatch = u64::from(limits.max_compute_workgroups_per_dimension)
            * u64::from(PARTICLE_WORKGROUP_SIZE);
        let max_supported = max_by_storage
            .min(max_by_buffer)
            .min(max_by_dispatch)
            .min(u64::from(u32::MAX)) as u32;
        if max_supported == 0 {
            return None;
        }

        let active_count = requested_count.min(max_supported);
        let capacity = active_count.max(1);
        let seed_point_size = params.point_size.max(1e-4);

        let initial = seed_initial_particles(capacity, &params, seed_point_size);
        let particle_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-compute-particles"),
            contents: bytemuck::cast_slice(&initial),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::VERTEX
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        });

        let quad_vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-compute-particle-quad-vb"),
            contents: bytemuck::cast_slice(&UNIT_QUAD_VERTICES),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let quad_ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-compute-particle-quad-ib"),
            contents: bytemuck::cast_slice(&UNIT_QUAD_INDICES),
            usage: wgpu::BufferUsages::INDEX,
        });

        let sim_struct_size = std::mem::size_of::<ParticleSimUniforms>();
        let sim_uniform_stride = uniform_ring_stride(device, sim_struct_size);
        let sim_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-compute-particle-sim-uniforms"),
            size: sim_uniform_stride * u64::from(UNIFORM_RING_SLOTS),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let colliders = GpuColliderState::new(device);

        let sim_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-compute-particle-sim-bgl"),
            entries: &[
                dynamic_uniform_entry(0, wgpu::ShaderStages::COMPUTE, sim_struct_size),
                storage_entry(
                    1,
                    wgpu::ShaderStages::COMPUTE,
                    false,
                    std::mem::size_of::<GpuSimParticle>(),
                ),
                storage_entry(
                    4,
                    wgpu::ShaderStages::COMPUTE,
                    true,
                    std::mem::size_of::<GpuBvhNode>(),
                ),
                storage_entry(
                    5,
                    wgpu::ShaderStages::COMPUTE,
                    true,
                    std::mem::size_of::<GpuBvhTri>(),
                ),
                static_uniform_entry(
                    6,
                    wgpu::ShaderStages::COMPUTE,
                    std::mem::size_of::<GpuPrimitiveBank>(),
                ),
            ],
        });
        let sim_bg = Self::build_sim_bind_group(
            device,
            &sim_bgl,
            &sim_uniform_buf,
            sim_struct_size,
            &particle_buf,
            &colliders,
        );

        let make_depth_bgl = |label: &str, multisampled: bool| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(label),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled,
                    },
                    count: None,
                }],
            })
        };
        let depth_1x_bgl = make_depth_bgl("relic-compute-particle-depth-1x-bgl", false);
        let depth_msaa_bgl = make_depth_bgl("relic-compute-particle-depth-msaa-bgl", true);

        let dummy_depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("relic-compute-particle-dummy-depth"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let dummy_depth_view = dummy_depth_tex.create_view(&Default::default());
        let dummy_depth_1x_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-compute-particle-dummy-depth-bg"),
            layout: &depth_1x_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&dummy_depth_view),
            }],
        });

        let make_compute_pipeline = |label: &str, decl: &str, depth_bgl: &wgpu::BindGroupLayout| {
            let wgsl = format!(
                "{decl}\n{COLLIDER_COMMON_STRUCTS_WGSL}\n{PARTICLE_COMPUTE_BINDINGS_WGSL}\n{COLLIDER_COMMON_FUNCS_WGSL}\n{PARTICLE_COMPUTE_BODY_WGSL}"
            );
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(wgsl.into()),
            });
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(&sim_bgl), Some(depth_bgl)],
                immediate_size: 0,
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                module: &module,
                entry_point: Some("cs_step"),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let compute_pipeline_1x = make_compute_pipeline(
            "relic-compute-particle-cs-1x",
            PARTICLE_DEPTH_1X_DECL,
            &depth_1x_bgl,
        );
        let compute_pipeline_msaa = make_compute_pipeline(
            "relic-compute-particle-cs-msaa",
            PARTICLE_DEPTH_MSAA_DECL,
            &depth_msaa_bgl,
        );

        let draw_struct_size = std::mem::size_of::<ParticleDrawUniforms>();
        let draw_uniform_stride = uniform_ring_stride(device, draw_struct_size);
        let draw_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-compute-particle-draw-uniforms"),
            size: draw_uniform_stride * u64::from(UNIFORM_RING_SLOTS),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let draw_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-compute-particle-draw-bgl"),
            entries: &[dynamic_uniform_entry(
                0,
                wgpu::ShaderStages::VERTEX_FRAGMENT,
                draw_struct_size,
            )],
        });
        let draw_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-compute-particle-draw-bg"),
            layout: &draw_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &draw_uniform_buf,
                    offset: 0,
                    size: NonZeroU64::new(draw_struct_size as u64),
                }),
            }],
        });

        let probe_light = ParticleProbeLight::new(device);
        let render_shaders = [false, true].map(|probe| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("relic-compute-particle-render-shader"),
                source: wgpu::ShaderSource::Wgsl(
                    format!(
                        "{}\n{}",
                        probe_variant_wgsl(PARTICLE_RENDER_WGSL, probe, PROBE_SHADER),
                        film_wgsl("u.film")
                    )
                    .into(),
                ),
            })
        });
        let render_pls = [None, Some(probe_light.layout())].map(|probe_bgl| {
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("relic-compute-particle-render-pl"),
                bind_group_layouts: &[Some(&draw_bgl), probe_bgl]
                    [..if probe_bgl.is_some() { 2 } else { 1 }],
                immediate_size: 0,
            })
        });
        let vertex_buffers = particle_vertex_buffers();
        let make_render_pipeline = |probe: bool, additive: bool| {
            let render_shader = &render_shaders[usize::from(probe)];
            let blend = if additive {
                ADDITIVE_BLENDING
            } else {
                wgpu::BlendState::ALPHA_BLENDING
            };
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("relic-compute-particle-render-pipeline"),
                layout: Some(&render_pls[usize::from(probe)]),
                vertex: wgpu::VertexState {
                    module: render_shader,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &vertex_buffers,
                },
                fragment: Some(wgpu::FragmentState {
                    module: render_shader,
                    entry_point: Some("fs_main"),
                    compilation_options: Default::default(),
                    targets: &color_target(formats.color, Some(blend)),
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
            })
        };
        let render_pipelines = [false, true]
            .map(|probe| [false, true].map(|additive| make_render_pipeline(probe, additive)));
        let [plain_shader, _] = render_shaders;
        let [plain_pl, _] = render_pls;

        Some(Self {
            device: device.clone(),
            particle_buf,
            quad_vb,
            quad_ib,
            sim_uniform_buf,
            sim_uniform_stride,
            sim_slot_cursor: AtomicU32::new(0),
            sim_bgl,
            sim_bg,
            colliders,
            depth_1x_bgl,
            depth_msaa_bgl,
            dummy_depth_1x_bg,
            compute_pipeline_1x,
            compute_pipeline_msaa,
            draw_uniform_buf,
            draw_uniform_stride,
            film: None,
            draw_slot_cursor: AtomicU32::new(0),
            draw_bg,
            render_pipelines,
            mask_source: (plain_shader, plain_pl),
            mask_pipeline: OnceLock::new(),
            probe_light,
            capacity,
            active_count,
            step_counter: 0,
            seed_point_size,
            params,
        })
    }

    /// Maximum number of particles allocated in the GPU storage/vertex buffer.
    #[inline]
    pub fn capacity(&self) -> u32 {
        self.capacity
    }

    /// Number of active particles currently simulated and drawn (`0..=self.capacity()`).
    #[inline]
    pub fn active_count(&self) -> u32 {
        self.active_count
    }

    /// Dynamically adjusts the active particle count without reallocating GPU memory (clamped to
    /// `0..=self.capacity()`).
    #[inline]
    pub fn set_active_count(&mut self, count: u32) {
        self.active_count = count.min(self.capacity);
    }

    /// Read-only view of the current [`GpuParticleParams`].
    #[inline]
    pub fn params(&self) -> &GpuParticleParams {
        &self.params
    }

    /// Mutable access to [`GpuParticleParams`] for live force, floor, collision, or blend tuning.
    #[inline]
    pub fn params_mut(&mut self) -> &mut GpuParticleParams {
        &mut self.params
    }

    /// Underlying zero-copy `STORAGE | VERTEX` buffer storing [`Self::capacity`] [`GpuSimParticle`]
    /// records.
    #[inline]
    pub fn particle_buffer(&self) -> &wgpu::Buffer {
        &self.particle_buf
    }

    fn build_sim_bind_group(
        device: &wgpu::Device,
        sim_bgl: &wgpu::BindGroupLayout,
        sim_uniform_buf: &wgpu::Buffer,
        sim_struct_size: usize,
        particle_buf: &wgpu::Buffer,
        colliders: &GpuColliderState,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-compute-particle-sim-bg"),
            layout: sim_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: sim_uniform_buf,
                        offset: 0,
                        size: NonZeroU64::new(sim_struct_size as u64),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: particle_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: colliders.bvh_nodes_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: colliders.bvh_tris_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: colliders.primitive_bank_buf.as_entire_binding(),
                },
            ],
        })
    }

    fn rebuild_sim_bind_group(&mut self, device: &wgpu::Device) {
        self.sim_bg = Self::build_sim_bind_group(
            device,
            &self.sim_bgl,
            &self.sim_uniform_buf,
            std::mem::size_of::<ParticleSimUniforms>(),
            &self.particle_buf,
            &self.colliders,
        );
    }

    /// Builds and uploads a flat pre-order SAH `TriMesh` BVH from `mesh` in world space so GPU
    /// particles collide and bounce off concave triangle geometry in `O(log N)`.
    pub fn set_collider_mesh(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mesh: &MeshData,
    ) {
        if self.colliders.set_collider_mesh(device, queue, mesh) {
            self.rebuild_sim_bind_group(device);
        }
    }

    /// Uploads up to [`super::MAX_GPU_COLLIDER_PRIMITIVES`] (`128`) world-space primitive rigid bodies
    /// (`Sphere`, `Box`, `Capsule`) into the hardware-broadcast uniform collider bank.
    pub fn set_collider_bodies(
        &mut self,
        _device: &wgpu::Device,
        queue: &wgpu::Queue,
        bodies: &[GpuColliderBody],
    ) {
        self.colliders.set_collider_bodies(queue, bodies);
    }

    /// Removes all `TriMesh` BVH triangles and primitive rigid-body colliders.
    pub fn clear_colliders(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        if self.colliders.clear_colliders(device, queue) {
            self.rebuild_sim_bind_group(device);
        }
    }

    /// Synchronizes all `PhysicsShape::TriMesh` and primitive (`Sphere`, `Box`, `Capsule`) rigid
    /// bodies from `world`.
    ///
    /// `TriMesh` bodies are fingerprinted by `(mesh handle, vertex/index counts, pose, scale,
    /// material)`: the unified world-space SAH BVH and compute bind group are rebuilt **only**
    /// when a `TriMesh` changes, while moving primitive rigid bodies stream every frame via
    /// `queue.write_buffer` with zero allocations.
    ///
    /// The fingerprint holds the `TriMesh` meshes of the last sync, so they stay alive until the
    /// next call or [`Self::clear_colliders`], even if `world` is dropped first.
    pub fn sync_physics_world(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        world: &PhysicsWorld,
    ) {
        if self.colliders.sync_physics_world(device, queue, world) {
            self.rebuild_sim_bind_group(device);
        }
    }

    /// Encodes one `@workgroup_size(256)` GPU compute integration step over `0..self.active_count`.
    ///
    /// Pass `Some((camera, depth_view, sample_count))` (for example
    /// `Some((&camera, depth_view, target.samples()))` from [`crate::OffscreenTarget::depth_view`]) when
    /// [`GpuParticleParams::depth_collision`] is `true` so particles collide and reflect off `1×`
    /// or `4×` MSAA `Depth32Float` scene geometry.
    pub fn step(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        dt: f32,
        time: f32,
        camera: Option<(&Camera, &wgpu::TextureView, u32)>,
    ) {
        if self.active_count == 0 {
            return;
        }
        self.step_counter = self.step_counter.wrapping_add(1);

        let (view_proj, inv_view_proj, cam_pos, depth_collision_on) = match camera {
            Some((cam, _, _)) if self.params.depth_collision => {
                let vp = cam.view_proj();
                (
                    vp.to_cols_array_2d(),
                    vp.inverse().to_cols_array_2d(),
                    [cam.eye.x, cam.eye.y, cam.eye.z, 1.0],
                    1_u32,
                )
            }
            _ => (
                glam::Mat4::IDENTITY.to_cols_array_2d(),
                glam::Mat4::IDENTITY.to_cols_array_2d(),
                [0.0, 0.0, 0.0, 1.0],
                0_u32,
            ),
        };
        let (has_floor, floor_y) = match self.params.floor_y {
            Some(y) => (1_u32, y),
            None => (0_u32, 0.0),
        };

        let uniforms = ParticleSimUniforms {
            view_proj,
            inv_view_proj,
            camera_pos: cam_pos,
            emitter_origin_radius: [
                self.params.emitter_origin.x,
                self.params.emitter_origin.y,
                self.params.emitter_origin.z,
                self.params.emitter_radius.max(0.0),
            ],
            attractor_pos_strength: [
                self.params.attractor_pos.x,
                self.params.attractor_pos.y,
                self.params.attractor_pos.z,
                self.params.attractor_strength,
            ],
            gravity_drag: [
                self.params.gravity.x,
                self.params.gravity.y,
                self.params.gravity.z,
                self.params.drag.max(0.0),
            ],
            curl_time_dt: [
                self.params.curl_strength,
                self.params.curl_frequency,
                time,
                dt.max(0.0),
            ],
            size_floor: [
                self.params.point_size.max(1e-4),
                floor_y,
                FLOOR_RESTITUTION,
                0.0,
            ],
            counts_flags: [
                self.active_count,
                has_floor,
                depth_collision_on,
                self.step_counter,
            ],
        };

        let dyn_offset = next_ring_offset(&self.sim_slot_cursor, self.sim_uniform_stride);
        queue.write_buffer(
            &self.sim_uniform_buf,
            u64::from(dyn_offset),
            bytemuck::bytes_of(&uniforms),
        );

        let custom_depth_bg = match camera {
            Some((_, depth_view, samples)) if self.params.depth_collision => {
                let layout = if samples > 1 {
                    &self.depth_msaa_bgl
                } else {
                    &self.depth_1x_bgl
                };
                let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("relic-compute-particle-scene-depth-bg"),
                    layout,
                    entries: &[wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(depth_view),
                    }],
                });
                Some((bg, samples > 1))
            }
            _ => None,
        };

        let workgroups = self.active_count.div_ceil(PARTICLE_WORKGROUP_SIZE);
        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("relic-compute-particle-step"),
            timestamp_writes: None,
        });
        match &custom_depth_bg {
            Some((bg, true)) => {
                cpass.set_pipeline(&self.compute_pipeline_msaa);
                cpass.set_bind_group(0, &self.sim_bg, &[dyn_offset]);
                cpass.set_bind_group(1, bg, &[]);
            }
            Some((bg, false)) => {
                cpass.set_pipeline(&self.compute_pipeline_1x);
                cpass.set_bind_group(0, &self.sim_bg, &[dyn_offset]);
                cpass.set_bind_group(1, bg, &[]);
            }
            None => {
                cpass.set_pipeline(&self.compute_pipeline_1x);
                cpass.set_bind_group(0, &self.sim_bg, &[dyn_offset]);
                cpass.set_bind_group(1, &self.dummy_depth_1x_bg, &[]);
            }
        }
        cpass.dispatch_workgroups(workgroups, 1, 1);
    }

    /// Takes `volume` (usually the scene's [`relic_core::Scene::irradiance_volume`]) as the baked
    /// light of particles that opt in with [`GpuParticleParams::with_probe_light`]; `None`
    /// leaves them their own colour. The probes are uploaded only when they change, so this is
    /// cheap to call every frame.
    pub fn set_irradiance_volume(
        &mut self,
        queue: &wgpu::Queue,
        volume: Option<&IrradianceVolume>,
    ) {
        self.probe_light.set(&self.device, queue, volume);
    }

    /// Grades the particles with `film`, each at its own position. The caller draws them, so hand
    /// them the [`relic_core::Scene::film`] of the scene they fly in.
    pub fn set_film(&mut self, film: Option<Film>) {
        self.film = film;
    }

    /// Zero-copy instanced billboard draw of `0..self.active_count` directly from the GPU storage
    /// buffer in a single indexed draw call (`draw_indexed(0..6, 0, 0..self.active_count)`).
    pub fn draw(&self, queue: &wgpu::Queue, pass: &mut wgpu::RenderPass<'_>, camera: &Camera) {
        if self.active_count == 0 {
            return;
        }
        let dyn_offset = self.write_draw_uniforms(queue, camera);
        let probe = self.params.probe_light && self.probe_light.applies();
        let pipeline =
            &self.render_pipelines[usize::from(probe)][usize::from(self.params.additive)];
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &self.draw_bg, &[dyn_offset]);
        if probe {
            self.probe_light.bind_for_draw(pass);
        }
        self.draw_quads(pass);
    }

    /// Marks the pixels the particles cover, as [`Self::draw`] with the same `camera` places
    /// them, in TAA's reactive mask pass (`reactive_draws` of
    /// [`crate::Renderer::encode_with_composer_and_reactive_draws`]), so the TAA resolve takes
    /// them as drawn this frame rather than blending in where they were. Returns whether any
    /// particle was drawn. The mask is not depth tested, so particles hidden behind geometry mark
    /// it too. The mask pipeline is built on the first call.
    pub fn draw_taa_mask(
        &self,
        queue: &wgpu::Queue,
        pass: &mut wgpu::RenderPass<'_>,
        camera: &Camera,
    ) -> bool {
        if self.active_count == 0 {
            return false;
        }
        let dyn_offset = self.write_draw_uniforms(queue, camera);
        let pipeline = self.mask_pipeline.get_or_init(|| {
            let (shader, layout) = &self.mask_source;
            reactive_mask_pipeline(
                &self.device,
                "relic-compute-particle-taa-mask-pipeline",
                shader,
                layout,
                &particle_vertex_buffers(),
                "fs_mask",
            )
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &self.draw_bg, &[dyn_offset]);
        self.draw_quads(pass);
        true
    }

    /// Binds the quad and the particle buffer and draws every active particle.
    fn draw_quads(&self, pass: &mut wgpu::RenderPass<'_>) {
        pass.set_vertex_buffer(0, self.quad_vb.slice(..));
        pass.set_vertex_buffer(1, self.particle_buf.slice(..));
        pass.set_index_buffer(self.quad_ib.slice(..), wgpu::IndexFormat::Uint16);
        pass.draw_indexed(0..6, 0, 0..self.active_count);
    }

    /// Writes the billboard uniforms for `camera` into the next ring slot, returning its offset.
    fn write_draw_uniforms(&self, queue: &wgpu::Queue, camera: &Camera) -> u32 {
        let view = camera.view_matrix();
        let right = Vec3::new(view.x_axis.x, view.y_axis.x, view.z_axis.x).normalize_or(Vec3::X);
        let up = Vec3::new(view.x_axis.y, view.y_axis.y, view.z_axis.y).normalize_or(Vec3::Y);
        let size_scale = self.params.point_size.max(1e-4) / self.seed_point_size;

        let uniforms = ParticleDrawUniforms {
            view_proj: camera.view_proj().to_cols_array_2d(),
            camera_right_scale: [right.x, right.y, right.z, size_scale],
            camera_up: [up.x, up.y, up.z, 0.0],
            camera_pos: [camera.eye.x, camera.eye.y, camera.eye.z, 1.0],
            film: FilmUniforms::new(self.film.as_ref(), camera.eye),
        };
        let dyn_offset = next_ring_offset(&self.draw_slot_cursor, self.draw_uniform_stride);
        queue.write_buffer(
            &self.draw_uniform_buf,
            u64::from(dyn_offset),
            bytemuck::bytes_of(&uniforms),
        );
        dyn_offset
    }
}

/// The unit quad per vertex and one [`GpuSimParticle`] per instance.
fn particle_vertex_buffers() -> [Option<wgpu::VertexBufferLayout<'static>>; 2] {
    [
        Some(wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<UnitQuadVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &UNIT_QUAD_ATTRS,
        }),
        Some(wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<GpuSimParticle>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &PARTICLE_INSTANCE_ATTRS,
        }),
    ]
}

fn seed_initial_particles(
    count: u32,
    params: &GpuParticleParams,
    base_size: f32,
) -> Vec<GpuSimParticle> {
    let mut out = Vec::with_capacity(count as usize);
    let radius_max = params.emitter_radius.max(0.0);
    for i in 0..count {
        let mut rng = pcg_hash(i ^ 0x9e37_79b9);
        let u1 = pcg_f32(&mut rng);
        let u2 = pcg_f32(&mut rng);
        let u3 = pcg_f32(&mut rng);
        let u_life = pcg_f32(&mut rng);
        let u_size = pcg_f32(&mut rng);
        let u_pal = pcg_f32(&mut rng);
        let u_br = pcg_f32(&mut rng);

        let cos_t = 2.0 * u1 - 1.0;
        let sin_t = (1.0 - cos_t * cos_t).max(0.0).sqrt();
        let phi = std::f32::consts::TAU * u2;
        let dir = Vec3::new(sin_t * phi.cos(), cos_t, sin_t * phi.sin());
        let r = radius_max * u3.max(1e-6).cbrt();
        let p_radius = base_size * (0.75 + 0.5 * u_size);

        let mut pos = params.emitter_origin + dir * r;
        if let Some(fy) = params.floor_y {
            pos.y = pos.y.max(fy + p_radius);
        }

        let vel = Vec3::new(-dir.z, 0.25 * dir.y, dir.x) * 0.65;
        let life = 0.4 + u_life * 5.6;
        let color = cosmic_palette(u_pal, 0.8 + 0.45 * u_br);
        out.push(GpuSimParticle::new(pos, life, vel, p_radius, color));
    }
    out
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use relic_core::{Mesh, PerspectiveCamera, Scene, SphereGeometry, StandardMaterial};
    use relic_physics::{PhysicsShape, RigidBody};

    use super::*;
    use crate::compute::{
        build_test_curled_basin_mesh, curled_basin_height_at, read_gpu_pod_slice,
    };
    use crate::{GpuContext, OffscreenTarget, RenderError, Renderer};

    #[test]
    fn million_gpu_particles_step_curl_attractor_and_render_zero_copy() -> Result<(), RenderError> {
        let Ok(gpu) = GpuContext::headless_compute() else {
            return Ok(());
        };
        assert!(supports_compute(&gpu.device));
        assert_eq!(gpu.device.features(), wgpu::Features::empty());

        let error_scope = gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);

        let formats = TargetFormats::default();
        let target = OffscreenTarget::new(&gpu.device, 256, 256, formats);
        let params = GpuParticleParams::new()
            .with_emitter(Vec3::ZERO, 2.6)
            .with_attractor(Vec3::ZERO, 5.0)
            .with_curl(2.8, 0.45)
            .with_point_size(0.025)
            .with_additive(true);

        let requested = 1_048_576_u32;
        let Some(mut particles) =
            GpuParticleSystem::try_new(&gpu.device, formats, requested, params)
        else {
            return Ok(());
        };
        assert_eq!(particles.capacity(), requested);
        assert_eq!(particles.active_count(), requested);

        let camera = PerspectiveCamera::new(0.85, target.aspect(), 0.1, 80.0)
            .look_at(Vec3::new(0.0, 1.2, 6.2), Vec3::ZERO);

        for frame in 0..10_u32 {
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            particles.step(
                &gpu.queue,
                &mut enc,
                1.0 / 60.0,
                (frame as f32) / 60.0,
                None,
            );
            gpu.queue.submit([enc.finish()]);
        }

        let mut render_enc = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = target.begin(&mut render_enc, wgpu::Color::BLACK);
            particles.draw(&gpu.queue, &mut pass, &camera);
        }
        gpu.queue.submit([render_enc.finish()]);

        let rgba = target.read_rgba(&gpu.device, &gpu.queue)?;
        let lit_pixels = rgba
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| u16::from(px[0]) + u16::from(px[1]) + u16::from(px[2]) > 45)
            .count();
        let saturated_core_pixels = rgba
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| px[0] > 200 || px[1] > 200 || px[2] > 200)
            .count();

        assert!(
            lit_pixels > 8_000 && saturated_core_pixels > 1_500,
            "1M additive cosmic particles should illuminate a rich nebula (lit={lit_pixels}, core={saturated_core_pixels})"
        );

        particles.set_active_count(512);
        assert_eq!(particles.active_count(), 512);
        let mut sub_enc = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = target.begin(&mut sub_enc, wgpu::Color::BLACK);
            particles.draw(&gpu.queue, &mut pass, &camera);
        }
        gpu.queue.submit([sub_enc.finish()]);
        let sub_rgba = target.read_rgba(&gpu.device, &gpu.queue)?;
        let sub_lit = sub_rgba
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| u16::from(px[0]) + u16::from(px[1]) + u16::from(px[2]) > 45)
            .count();
        assert!(
            sub_lit > 0 && sub_lit * 3 < lit_pixels,
            "512 active particles must light far fewer pixels than 1,048,576 (sub={sub_lit}, full={lit_pixels})"
        );

        let validation_err = pollster::block_on(error_scope.pop());
        assert!(
            validation_err.is_none(),
            "expected zero WebGPU validation errors on 1M particle sim + render, got {validation_err:?}"
        );
        Ok(())
    }

    #[test]
    fn gpu_particles_respect_floor_y_and_3d_scene_depth_collision() -> Result<(), RenderError> {
        let Ok(gpu) = GpuContext::headless_compute() else {
            return Ok(());
        };
        let error_scope = gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);

        let floor_y = -0.25_f32;
        let formats = TargetFormats::default();
        let floor_params = GpuParticleParams::new()
            .with_emitter(Vec3::new(0.0, 0.6, 0.0), 0.9)
            .with_attractor(Vec3::ZERO, 0.0)
            .with_curl(0.4, 0.5)
            .with_gravity(Vec3::new(0.0, -22.0, 0.0))
            .with_point_size(0.03)
            .with_floor_y(Some(floor_y));

        let count = 4_096_u32;
        let Some(mut floor_sys) =
            GpuParticleSystem::try_new(&gpu.device, formats, count, floor_params)
        else {
            return Ok(());
        };

        let mut enc = gpu.device.create_command_encoder(&Default::default());
        for step_i in 0..30_u32 {
            floor_sys.step(
                &gpu.queue,
                &mut enc,
                1.0 / 60.0,
                (step_i as f32) / 60.0,
                None,
            );
        }
        gpu.queue.submit([enc.finish()]);

        let readback = read_gpu_pod_slice::<GpuSimParticle>(
            &gpu.device,
            &gpu.queue,
            floor_sys.particle_buffer(),
            count as usize,
        )?;
        for (idx, p) in readback.iter().enumerate() {
            assert!(
                p.pos_life[1] >= floor_y - 1e-5,
                "particle {idx} fell below floor_y ({floor_y}): y = {}",
                p.pos_life[1]
            );
        }

        for samples in [1_u32, 4_u32] {
            let depth_formats = TargetFormats {
                samples,
                ..TargetFormats::default()
            };
            let target = OffscreenTarget::new(&gpu.device, 128, 128, depth_formats);
            let mut renderer = Renderer::new(&gpu.device, depth_formats);
            let mut scene = Scene::new();
            scene.add_mesh(Mesh::new(
                SphereGeometry::new(1.15, 32),
                StandardMaterial::gold(),
            ));
            let camera = PerspectiveCamera::new(0.8, target.aspect(), 0.1, 40.0)
                .look_at(Vec3::new(0.0, 0.0, 5.0), Vec3::ZERO);
            renderer.render(&gpu.device, &gpu.queue, &scene, &camera, &target);

            let collide_params = GpuParticleParams::new()
                .with_emitter(Vec3::new(0.0, 0.0, 1.8), 0.25)
                .with_attractor(Vec3::ZERO, 28.0)
                .with_curl(0.0, 0.5)
                .with_gravity(Vec3::ZERO)
                .with_drag(0.2)
                .with_depth_collision(true);

            let n_probe = 1_024_u32;
            let Some(mut depth_sys) =
                GpuParticleSystem::try_new(&gpu.device, depth_formats, n_probe, collide_params)
            else {
                return Ok(());
            };
            let Some(mut free_sys) = GpuParticleSystem::try_new(
                &gpu.device,
                depth_formats,
                n_probe,
                collide_params.with_depth_collision(false),
            ) else {
                return Ok(());
            };

            let mut sim_enc = gpu.device.create_command_encoder(&Default::default());
            for step_i in 0..32_u32 {
                let t = (step_i as f32) / 60.0;
                depth_sys.step(
                    &gpu.queue,
                    &mut sim_enc,
                    1.0 / 60.0,
                    t,
                    target
                        .depth_view()
                        .map(|dv| (&*camera, dv, target.samples())),
                );
                free_sys.step(&gpu.queue, &mut sim_enc, 1.0 / 60.0, t, None);
            }
            gpu.queue.submit([sim_enc.finish()]);

            let collided = read_gpu_pod_slice::<GpuSimParticle>(
                &gpu.device,
                &gpu.queue,
                depth_sys.particle_buffer(),
                n_probe as usize,
            )?;
            let uncollided = read_gpu_pod_slice::<GpuSimParticle>(
                &gpu.device,
                &gpu.queue,
                free_sys.particle_buffer(),
                n_probe as usize,
            )?;

            let mean_z_collided: f32 =
                collided.iter().map(|p| p.pos_life[2]).sum::<f32>() / (n_probe as f32);
            let mean_z_free: f32 =
                uncollided.iter().map(|p| p.pos_life[2]).sum::<f32>() / (n_probe as f32);
            assert!(
                mean_z_collided > 1.10 && mean_z_collided > mean_z_free + 0.5,
                "{samples}x MSAA depth collision should deflect particles in front of the sphere (collided_z={mean_z_collided}, free_z={mean_z_free})"
            );
        }

        let validation_err = pollster::block_on(error_scope.pop());
        assert!(
            validation_err.is_none(),
            "expected zero validation errors in floor & depth collision test, got {validation_err:?}"
        );
        Ok(())
    }

    #[test]
    fn gpu_particles_sync_physics_world_bounces_above_raised_curled_trimesh_rim()
    -> Result<(), RenderError> {
        let Ok(gpu) = GpuContext::headless_compute() else {
            return Ok(());
        };
        let error_scope = gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);

        let (flat_r, outer_r, floor_y, rim_y) = (1.60_f32, 4.20_f32, -1.75_f32, 0.15_f32);
        let basin = Arc::new(build_test_curled_basin_mesh(
            flat_r, outer_r, floor_y, rim_y, 32,
        ));
        let mut world = PhysicsWorld::new();
        world.add_body(
            RigidBody::fixed(PhysicsShape::trimesh(basin))
                .with_friction(0.35)
                .with_restitution(0.65),
        );

        let emitter_x = 3.72_f32;
        let params = GpuParticleParams::new()
            .with_emitter(Vec3::new(emitter_x, 0.55, 0.0), 0.22)
            .with_attractor(Vec3::ZERO, 0.0)
            .with_curl(0.0, 0.5)
            .with_drag(0.15)
            .with_gravity(Vec3::new(0.0, -14.0, 0.0))
            .with_point_size(0.024)
            .with_floor_y(None);

        let count = 2_048_u32;
        let Some(mut particles) =
            GpuParticleSystem::try_new(&gpu.device, TargetFormats::default(), count, params)
        else {
            return Ok(());
        };

        particles.sync_physics_world(&gpu.device, &gpu.queue, &world);
        for frame in 0..32_u32 {
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            particles.step(
                &gpu.queue,
                &mut enc,
                1.0 / 60.0,
                (frame as f32) / 60.0,
                None,
            );
            gpu.queue.submit([enc.finish()]);
        }

        let readback = read_gpu_pod_slice::<GpuSimParticle>(
            &gpu.device,
            &gpu.queue,
            particles.particle_buffer(),
            count as usize,
        )?;
        let mut sum_x = 0.0_f64;
        let mut sum_y = 0.0_f64;
        let mut raised_rim_count = 0_usize;

        for (idx, p) in readback.iter().enumerate() {
            let pos = p.position();
            assert!(pos.is_finite(), "particle {idx} non-finite: {pos:?}");
            let r = pos.x.hypot(pos.z);
            let ramp_y = curled_basin_height_at(r, flat_r, outer_r, floor_y, rim_y);
            assert!(
                pos.y >= ramp_y - 1e-2,
                "particle {idx} tunnelled below curled TriMesh rim at r={r:.3}: y={:.4} < ramp_y={ramp_y:.4}",
                pos.y
            );
            if pos.y > floor_y + 0.65 {
                raised_rim_count += 1;
            }
            sum_x += f64::from(pos.x);
            sum_y += f64::from(pos.y);
        }

        let mean_x = sum_x / f64::from(count);
        let mean_y = sum_y / f64::from(count);
        assert!(
            raised_rim_count > (count as usize * 3 / 4) && mean_y > f64::from(floor_y) + 0.85,
            "particles dropped on raised outer TriMesh ramp must stay well above flat floor_y ({floor_y}): mean_y={mean_y:.3}, raised={raised_rim_count}"
        );
        assert!(
            mean_x < f64::from(emitter_x) - 0.15,
            "sloped TriMesh rim normal must deflect bouncing particles inward (-X) toward basin center: mean_x={mean_x:.3}, emitter_x={emitter_x}"
        );

        let validation_err = pollster::block_on(error_scope.pop());
        assert!(
            validation_err.is_none(),
            "expected zero WebGPU validation errors in particle TriMesh rim bounce test, got {validation_err:?}"
        );
        Ok(())
    }
}
