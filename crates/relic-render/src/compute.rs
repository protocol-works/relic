//! Opt-in WebGPU compute simulation and zero-copy rendering (`#[cfg(feature = "compute")]`):
//! [`GpuParticleSystem`] for 1,000,000+ curl-noise / attractor / depth- and rigid-body-colliding
//! particles and [`GpuSpringCloth`] for zero-copy 3D Position-Based Dynamics (PBD) cloth simulation
//! synchronized with [`relic_physics::PhysicsWorld`] swept rigid bodies and `O(log N)` concave
//! `TriMesh` hierarchies.
//!
//! Both systems require **zero** optional [`wgpu::Features`] (`wgpu::Features::empty()`), relying
//! solely on baseline WebGPU compute and `<= 4` storage-buffer [`wgpu::Limits`]. On downlevel
//! adapters without compute support ([`supports_compute`] returns `false`),
//! [`GpuParticleSystem::try_new`] and [`GpuSpringCloth::try_new`] return `None` without panicking.

use std::num::NonZeroU64;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use bytemuck::{Pod, Zeroable};
use glam::{Mat3, Quat, Vec2, Vec3};
use relic_core::{Camera, MeshData};
use relic_physics::{BodyType, CachedTriangle, PhysicsShape, PhysicsWorld, RigidBody, TriMeshBvh};
use wgpu::util::DeviceExt;

use crate::context::{DEPTH_FORMAT, TargetFormats, color_target, supports_compute};
use crate::mesh::Lighting;

const PARTICLE_WORKGROUP_SIZE: u32 = 256;
const CLOTH_WORKGROUP_SIZE: u32 = 64;
const UNIFORM_RING_SLOTS: u32 = 512;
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
const CLOTH_VERTEX_ATTRS: [wgpu::VertexAttribute; 4] = wgpu::vertex_attr_array![
    0 => Float32x4,
    1 => Float32x4,
    2 => Float32x4,
    3 => Float32x4
];

fn dynamic_uniform_entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
    min_size: usize,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: true,
            min_binding_size: NonZeroU64::new(min_size as u64),
        },
        count: None,
    }
}

fn static_uniform_entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
    min_size: usize,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: NonZeroU64::new(min_size as u64),
        },
        count: None,
    }
}

fn storage_entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
    read_only: bool,
    min_size: usize,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: NonZeroU64::new(min_size as u64),
        },
        count: None,
    }
}

fn uniform_ring_stride(device: &wgpu::Device, struct_size: usize) -> u64 {
    let align = u64::from(device.limits().min_uniform_buffer_offset_alignment.max(256));
    (struct_size as u64).div_ceil(align) * align
}

fn next_ring_offset(cursor: &AtomicU32, stride: u64) -> u32 {
    let slot = cursor.fetch_add(1, Ordering::Relaxed) % UNIFORM_RING_SLOTS;
    slot * (stride as u32)
}

#[inline]
fn pcg_hash(input: u32) -> u32 {
    let state = input.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let word = ((state >> ((state >> 28).wrapping_add(4))) ^ state).wrapping_mul(277_803_737);
    (word >> 22) ^ word
}

#[inline]
fn pcg_f32(seed: &mut u32) -> f32 {
    *seed = pcg_hash(*seed);
    (*seed as f32) * (1.0 / 4_294_967_296.0)
}

#[inline]
fn cosmic_palette(u: f32, brightness: f32) -> [f32; 4] {
    // Golden amber, electric cyan, and cosmic magenta in linear RGB.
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

// ============================================================================
// Shared GPU Rigid-Body & Concave TriMesh BVH Collider Synchronization
// ============================================================================

/// Maximum number of rigid-body primitive colliders (`Sphere`, `Box`, `Capsule`) packed into the
/// hardware-broadcast `<= 16 KiB` uniform collider bank per compute dispatch (`10,288` bytes).
pub const MAX_GPU_COLLIDER_PRIMITIVES: usize = 128;

const GPU_PRIMITIVE_SPHERE: f32 = 1.0;
const GPU_PRIMITIVE_BOX: f32 = 2.0;
const GPU_PRIMITIVE_CAPSULE: f32 = 3.0;

#[inline]
fn safe_unit_quat(q: Quat) -> Quat {
    let len_sq = q.length_squared();
    if len_sq.is_finite() && len_sq > 1e-12 {
        q / len_sq.sqrt()
    } else {
        Quat::IDENTITY
    }
}

/// Analytic rigid-body primitive collision shape uploaded to [`GpuSpringCloth`] and
/// [`GpuParticleSystem`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum GpuColliderShape {
    /// Sphere centered at the body's local origin.
    Sphere {
        /// Sphere radius in world units (`> 0.0`).
        radius: f32,
    },
    /// Oriented box spanning `-half_extents..=+half_extents` around the body's local origin.
    Box {
        /// Local half-dimensions `(hx, hy, hz)`.
        half_extents: Vec3,
    },
    /// Capsule aligned with local `+Y` spanning `(0, -half_height, 0)..=(0, +half_height, 0)`
    /// swept by `radius`.
    Capsule {
        /// Hemisphere cap and cylindrical shaft radius in world units (`> 0.0`).
        radius: f32,
        /// Half-length of the interior `+Y` line segment (`>= 0.0`).
        half_height: f32,
    },
}

impl GpuColliderShape {
    /// Creates a [`Self::Sphere`] with positive radius.
    #[inline]
    pub fn sphere(radius: f32) -> Self {
        Self::Sphere {
            radius: radius.abs().max(1e-5),
        }
    }

    /// Creates a [`Self::Box`] from local half-extents `(hx, hy, hz)`.
    #[inline]
    pub fn box_shape(half_extents: Vec3) -> Self {
        Self::Box {
            half_extents: half_extents.abs().max(Vec3::splat(1e-5)),
        }
    }

    /// Creates a local-`+Y` [`Self::Capsule`] with `radius` and interior `half_height`.
    #[inline]
    pub fn capsule(radius: f32, half_height: f32) -> Self {
        Self::Capsule {
            radius: radius.abs().max(1e-5),
            half_height: half_height.abs(),
        }
    }
}

/// World-space pose, velocity, and surface material of one rigid-body collider synchronized with
/// [`GpuSpringCloth`] or [`GpuParticleSystem`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GpuColliderBody {
    /// Primitive collision geometry (`Sphere`, `Box`, or `Capsule`).
    pub shape: GpuColliderShape,
    /// World-space center-of-mass position.
    pub position: Vec3,
    /// World-space unit orientation quaternion.
    pub rotation: Quat,
    /// World-space linear velocity in units per second.
    pub linear_velocity: Vec3,
    /// World-space angular velocity in radians per second.
    pub angular_velocity: Vec3,
    /// Tangential Coulomb friction coefficient (`>= 0.0`, default `0.55`).
    pub friction: f32,
    /// Normal bounce restitution coefficient (`0.0..=1.0`, default `0.25`).
    pub restitution: f32,
}

impl GpuColliderBody {
    /// Constructs a stationary collider at [`Vec3::ZERO`] with identity rotation, `friction = 0.55`,
    /// and `restitution = 0.25`.
    #[inline]
    pub const fn new(shape: GpuColliderShape) -> Self {
        Self {
            shape,
            position: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            linear_velocity: Vec3::ZERO,
            angular_velocity: Vec3::ZERO,
            friction: 0.55,
            restitution: 0.25,
        }
    }

    /// Constructs a [`GpuColliderShape::Sphere`] collider centered at `position`.
    #[inline]
    pub fn sphere(position: Vec3, radius: f32) -> Self {
        Self::new(GpuColliderShape::sphere(radius)).with_position(position)
    }

    /// Constructs an axis-aligned [`GpuColliderShape::Box`] collider centered at `position`.
    #[inline]
    pub fn box_shape(position: Vec3, half_extents: Vec3) -> Self {
        Self::new(GpuColliderShape::box_shape(half_extents)).with_position(position)
    }

    /// Constructs a local-`+Y` [`GpuColliderShape::Capsule`] collider centered at `position`.
    #[inline]
    pub fn capsule(position: Vec3, radius: f32, half_height: f32) -> Self {
        Self::new(GpuColliderShape::capsule(radius, half_height)).with_position(position)
    }

    /// Converts a primitive (`Sphere`, `Box`, or `Capsule`) [`RigidBody`] into a
    /// [`GpuColliderBody`], returning `None` for [`PhysicsShape::TriMesh`] bodies.
    pub fn from_rigid_body(body: &RigidBody) -> Option<Self> {
        let shape = match &body.shape {
            PhysicsShape::Sphere { radius } => GpuColliderShape::sphere(*radius),
            PhysicsShape::Box { half_extents } => GpuColliderShape::box_shape(*half_extents),
            PhysicsShape::Capsule {
                radius,
                half_height,
            } => GpuColliderShape::capsule(*radius, *half_height),
            PhysicsShape::TriMesh { .. } => return None,
        };
        let stationary = body.sleeping || body.body_type == BodyType::Static;
        let linear_velocity = if stationary {
            Vec3::ZERO
        } else {
            body.linear_velocity
        };
        let angular_velocity = if stationary {
            Vec3::ZERO
        } else {
            body.angular_velocity
        };
        Some(Self {
            shape,
            position: body.position,
            rotation: safe_unit_quat(body.rotation),
            linear_velocity,
            angular_velocity,
            friction: body.friction.max(0.0),
            restitution: body.restitution.clamp(0.0, 1.0),
        })
    }

    /// Sets [`Self::position`].
    #[inline]
    #[must_use]
    pub const fn with_position(mut self, position: Vec3) -> Self {
        self.position = position;
        self
    }

    /// Sets [`Self::rotation`] (normalized defensively).
    #[inline]
    #[must_use]
    pub fn with_rotation(mut self, rotation: Quat) -> Self {
        self.rotation = safe_unit_quat(rotation);
        self
    }

    /// Sets [`Self::linear_velocity`].
    #[inline]
    #[must_use]
    pub const fn with_linear_velocity(mut self, linear_velocity: Vec3) -> Self {
        self.linear_velocity = linear_velocity;
        self
    }

    /// Alias for [`Self::with_linear_velocity`].
    #[inline]
    #[must_use]
    pub const fn with_velocity(self, linear_velocity: Vec3) -> Self {
        self.with_linear_velocity(linear_velocity)
    }

    /// Sets [`Self::angular_velocity`] in world-space radians per second.
    #[inline]
    #[must_use]
    pub const fn with_angular_velocity(mut self, angular_velocity: Vec3) -> Self {
        self.angular_velocity = angular_velocity;
        self
    }

    /// Sets [`Self::friction`] (`>= 0.0`).
    #[inline]
    #[must_use]
    pub const fn with_friction(mut self, friction: f32) -> Self {
        self.friction = if friction > 0.0 { friction } else { 0.0 };
        self
    }

    /// Sets [`Self::restitution`] (`0.0..=1.0`).
    #[inline]
    #[must_use]
    pub const fn with_restitution(mut self, restitution: f32) -> Self {
        self.restitution = restitution.clamp(0.0, 1.0);
        self
    }
}

/// 32-byte 16-byte-aligned flat pre-order SAH BVH node uploaded to GPU read-only storage.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct GpuBvhNode {
    /// `xyz` = `aabb.min`; `w` = `f32::from_bits(right_or_first)`.
    min_right: [f32; 4],
    /// `xyz` = `aabb.max`; `w` = `f32::from_bits(tri_count)`.
    max_count: [f32; 4],
}

/// 64-byte 16-byte-aligned world-space triangle record uploaded to GPU read-only storage.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct GpuBvhTri {
    /// `xyz` = world vertex `a`; `w` = surface friction.
    a_friction: [f32; 4],
    /// `xyz` = world vertex `b`; `w` = surface restitution.
    b_restitution: [f32; 4],
    /// `xyz` = world vertex `c`; `w` = `0.0`.
    c_pad: [f32; 4],
    /// `xyz` = precomputed unit outward triangle normal; `w` = `0.0`.
    normal_pad: [f32; 4],
}

/// 80-byte 16-byte-aligned primitive collider slot inside [`GpuPrimitiveBank`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct GpuPrimitiveSlot {
    /// `xyz` = world center; `w` = shape kind (`1.0` = Sphere, `2.0` = Box, `3.0` = Capsule).
    pos_kind: [f32; 4],
    /// Unit orientation quaternion `(x, y, z, w)`.
    rot: [f32; 4],
    /// `xyz` = shape dimensions (`[r, 0, 0]`, `[hx, hy, hz]`, or `[r, hh, 0]`); `w` = friction.
    extents_friction: [f32; 4],
    /// `xyz` = linear velocity; `w` = restitution.
    lin_vel_rest: [f32; 4],
    /// `xyz` = angular velocity; `w` = `0.0`.
    ang_vel_pad: [f32; 4],
}

/// `10,288`-byte (`<= 16,384` WebGPU uniform limit) hardware-broadcast primitive collider bank.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct GpuPrimitiveBank {
    /// `[primitive_count, bvh_node_count, bvh_tri_count, 0]`.
    counts_pad: [u32; 4],
    /// World-space union AABB minimum of active primitives (`w = 0.0`).
    union_min: [f32; 4],
    /// World-space union AABB maximum of active primitives (`w = 0.0`).
    union_max: [f32; 4],
    /// Fixed array of [`MAX_GPU_COLLIDER_PRIMITIVES`] (`128`) primitive collider slots.
    slots: [GpuPrimitiveSlot; MAX_GPU_COLLIDER_PRIMITIVES],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TriMeshBodyStamp {
    mesh_ptr: usize,
    vertex_count: usize,
    index_count: usize,
    pos_bits: [u32; 3],
    rot_bits: [u32; 4],
    scale_bits: [u32; 3],
    friction_bits: u32,
    restitution_bits: u32,
}

#[derive(Debug)]
struct GpuColliderState {
    bvh_nodes_buf: wgpu::Buffer,
    bvh_tris_buf: wgpu::Buffer,
    primitive_bank_buf: wgpu::Buffer,
    bvh_node_count: u32,
    bvh_tri_count: u32,
    primitive_count: u32,
    bank_shadow: Box<GpuPrimitiveBank>,
    trimesh_fingerprint: Option<Vec<TriMeshBodyStamp>>,
    stamps_scratch: Vec<TriMeshBodyStamp>,
    bvh_upload_generations: u64,
}

impl GpuColliderState {
    fn new(device: &wgpu::Device) -> Self {
        let (bvh_nodes_buf, bvh_tris_buf) = Self::create_sentinel_bvh_buffers(device);
        let bank_shadow = Box::new(GpuPrimitiveBank::zeroed());
        let primitive_bank_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-compute-collider-primitive-bank"),
            contents: bytemuck::bytes_of(&*bank_shadow),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        Self {
            bvh_nodes_buf,
            bvh_tris_buf,
            primitive_bank_buf,
            bvh_node_count: 0,
            bvh_tri_count: 0,
            primitive_count: 0,
            bank_shadow,
            trimesh_fingerprint: None,
            stamps_scratch: Vec::new(),
            bvh_upload_generations: 0,
        }
    }

    fn create_sentinel_bvh_buffers(device: &wgpu::Device) -> (wgpu::Buffer, wgpu::Buffer) {
        let dummy_node = [GpuBvhNode::zeroed()];
        let dummy_tri = [GpuBvhTri::zeroed()];
        let nodes = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-compute-bvh-nodes-sentinel"),
            contents: bytemuck::cast_slice(&dummy_node),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let tris = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-compute-bvh-tris-sentinel"),
            contents: bytemuck::cast_slice(&dummy_tri),
            usage: wgpu::BufferUsages::STORAGE,
        });
        (nodes, tris)
    }

    fn upload_world_bvh(
        &mut self,
        device: &wgpu::Device,
        world_tris: Vec<CachedTriangle>,
        tri_materials: &[(f32, f32)],
    ) {
        let limits = device.limits();
        let max_nodes = (limits.max_storage_buffer_binding_size
            / (std::mem::size_of::<GpuBvhNode>() as u64))
            .min(limits.max_buffer_size / (std::mem::size_of::<GpuBvhNode>() as u64));
        let max_tris = (limits.max_storage_buffer_binding_size
            / (std::mem::size_of::<GpuBvhTri>() as u64))
            .min(limits.max_buffer_size / (std::mem::size_of::<GpuBvhTri>() as u64));

        let bvh = TriMeshBvh::from_triangles(world_tris);
        if bvh.is_empty()
            || (bvh.nodes().len() as u64) > max_nodes
            || (bvh.triangles().len() as u64) > max_tris
        {
            let (nodes_buf, tris_buf) = Self::create_sentinel_bvh_buffers(device);
            self.bvh_nodes_buf = nodes_buf;
            self.bvh_tris_buf = tris_buf;
            self.bvh_node_count = 0;
            self.bvh_tri_count = 0;
        } else {
            let gpu_nodes: Vec<GpuBvhNode> = bvh
                .nodes()
                .iter()
                .map(|n| GpuBvhNode {
                    min_right: [
                        n.aabb.min.x,
                        n.aabb.min.y,
                        n.aabb.min.z,
                        f32::from_bits(n.right_or_first),
                    ],
                    max_count: [
                        n.aabb.max.x,
                        n.aabb.max.y,
                        n.aabb.max.z,
                        f32::from_bits(n.tri_count),
                    ],
                })
                .collect();

            let gpu_tris: Vec<GpuBvhTri> = bvh
                .triangles()
                .iter()
                .map(|t| {
                    let (friction, restitution) = tri_materials
                        .get(t.face_index as usize)
                        .copied()
                        .unwrap_or((0.65, 0.22));
                    let tri_n = (t.b - t.a).cross(t.c - t.a).normalize_or(Vec3::Y);
                    GpuBvhTri {
                        a_friction: [t.a.x, t.a.y, t.a.z, friction],
                        b_restitution: [t.b.x, t.b.y, t.b.z, restitution],
                        c_pad: [t.c.x, t.c.y, t.c.z, 0.0],
                        normal_pad: [tri_n.x, tri_n.y, tri_n.z, 0.0],
                    }
                })
                .collect();

            self.bvh_nodes_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("relic-compute-bvh-nodes"),
                contents: bytemuck::cast_slice(&gpu_nodes),
                usage: wgpu::BufferUsages::STORAGE,
            });
            self.bvh_tris_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("relic-compute-bvh-tris"),
                contents: bytemuck::cast_slice(&gpu_tris),
                usage: wgpu::BufferUsages::STORAGE,
            });
            self.bvh_node_count = gpu_nodes.len() as u32;
            self.bvh_tri_count = gpu_tris.len() as u32;
        }
        self.bvh_upload_generations = self.bvh_upload_generations.wrapping_add(1);
    }

    fn flush_bank(&mut self, queue: &wgpu::Queue) {
        self.bank_shadow.counts_pad = [
            self.primitive_count,
            self.bvh_node_count,
            self.bvh_tri_count,
            0,
        ];
        let active_bytes =
            48 + (self.primitive_count as usize) * std::mem::size_of::<GpuPrimitiveSlot>();
        let raw = bytemuck::bytes_of(&*self.bank_shadow);
        queue.write_buffer(&self.primitive_bank_buf, 0, &raw[..active_bytes]);
    }

    fn pack_primitives(
        &mut self,
        queue: &wgpu::Queue,
        bodies: impl IntoIterator<Item = GpuColliderBody>,
    ) {
        let mut u_min = Vec3::splat(f32::INFINITY);
        let mut u_max = Vec3::splat(f32::NEG_INFINITY);
        let mut count = 0_usize;

        for body in bodies {
            if count >= MAX_GPU_COLLIDER_PRIMITIVES {
                break;
            }
            if !(body.position.is_finite()
                && body.linear_velocity.is_finite()
                && body.angular_velocity.is_finite())
            {
                continue;
            }
            let q = safe_unit_quat(body.rotation);
            let friction = body.friction.max(0.0);
            let rest = body.restitution.clamp(0.0, 1.0);
            let (kind, ext, bound_r, b_min, b_max) = match body.shape {
                GpuColliderShape::Sphere { radius } => {
                    let r = radius.abs().max(1e-5);
                    let rv = Vec3::splat(r);
                    (
                        GPU_PRIMITIVE_SPHERE,
                        [r, 0.0, 0.0, friction],
                        r,
                        body.position - rv,
                        body.position + rv,
                    )
                }
                GpuColliderShape::Box { half_extents } => {
                    let he = half_extents.abs().max(Vec3::splat(1e-5));
                    let m = Mat3::from_quat(q);
                    let wh = m.x_axis.abs() * he.x + m.y_axis.abs() * he.y + m.z_axis.abs() * he.z;
                    (
                        GPU_PRIMITIVE_BOX,
                        [he.x, he.y, he.z, friction],
                        he.length(),
                        body.position - wh,
                        body.position + wh,
                    )
                }
                GpuColliderShape::Capsule {
                    radius,
                    half_height,
                } => {
                    let r = radius.abs().max(1e-5);
                    let hh = half_height.abs();
                    let offset = (q * Vec3::Y) * hh;
                    let p0 = body.position - offset;
                    let p1 = body.position + offset;
                    let rv = Vec3::splat(r);
                    (
                        GPU_PRIMITIVE_CAPSULE,
                        [r, hh, 0.0, friction],
                        r + hh,
                        p0.min(p1) - rv,
                        p0.max(p1) + rv,
                    )
                }
            };

            // Expand union broadphase bounds backward along `-linear_velocity * 0.1` so fast
            // moving rigid bodies reconstructed at substep start (`end_pos - lin_vel * frame_dt`)
            // are never culled before continuous swept collision checks.
            let sweep_back = -body.linear_velocity * 0.1;
            let b_min_swept = b_min + sweep_back.min(Vec3::ZERO);
            let b_max_swept = b_max + sweep_back.max(Vec3::ZERO);
            u_min = u_min.min(b_min_swept);
            u_max = u_max.max(b_max_swept);
            self.bank_shadow.slots[count] = GpuPrimitiveSlot {
                pos_kind: [body.position.x, body.position.y, body.position.z, kind],
                rot: [q.x, q.y, q.z, q.w],
                extents_friction: ext,
                lin_vel_rest: [
                    body.linear_velocity.x,
                    body.linear_velocity.y,
                    body.linear_velocity.z,
                    rest,
                ],
                ang_vel_pad: [
                    body.angular_velocity.x,
                    body.angular_velocity.y,
                    body.angular_velocity.z,
                    bound_r,
                ],
            };
            count += 1;
        }

        self.primitive_count = count as u32;
        if count > 0 {
            self.bank_shadow.union_min = [u_min.x, u_min.y, u_min.z, 0.0];
            self.bank_shadow.union_max = [u_max.x, u_max.y, u_max.z, 0.0];
        } else {
            self.bank_shadow.union_min = [0.0; 4];
            self.bank_shadow.union_max = [0.0; 4];
        }
        self.flush_bank(queue);
    }

    fn set_collider_mesh(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mesh: &MeshData,
    ) -> bool {
        self.trimesh_fingerprint = None;
        let tri_cap = mesh.indices.len() / 3;
        let mut world_tris = Vec::with_capacity(tri_cap);
        let mut tri_materials = Vec::with_capacity(tri_cap);
        for idx_tri in mesh.indices.as_chunks::<3>().0 {
            let (Some(va), Some(vb), Some(vc)) = (
                mesh.vertices.get(idx_tri[0] as usize),
                mesh.vertices.get(idx_tri[1] as usize),
                mesh.vertices.get(idx_tri[2] as usize),
            ) else {
                continue;
            };
            let a = Vec3::from(va.pos);
            let b = Vec3::from(vb.pos);
            let c = Vec3::from(vc.pos);
            if !(a.is_finite() && b.is_finite() && c.is_finite()) {
                continue;
            }
            if (b - a).cross(c - a).length_squared() <= 1e-12 {
                continue;
            }
            let face_index = world_tris.len() as u32;
            world_tris.push(CachedTriangle {
                face_index,
                a,
                b,
                c,
            });
            tri_materials.push((0.65_f32, 0.22_f32));
        }
        self.upload_world_bvh(device, world_tris, &tri_materials);
        self.flush_bank(queue);
        true
    }

    fn set_collider_bodies(&mut self, queue: &wgpu::Queue, bodies: &[GpuColliderBody]) {
        self.pack_primitives(queue, bodies.iter().copied());
    }

    fn clear_colliders(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> bool {
        self.trimesh_fingerprint = None;
        self.primitive_count = 0;
        self.bank_shadow.union_min = [0.0; 4];
        self.bank_shadow.union_max = [0.0; 4];
        let had_bvh = self.bvh_node_count > 0 || self.bvh_tri_count > 0;
        if had_bvh {
            let (nodes_buf, tris_buf) = Self::create_sentinel_bvh_buffers(device);
            self.bvh_nodes_buf = nodes_buf;
            self.bvh_tris_buf = tris_buf;
            self.bvh_node_count = 0;
            self.bvh_tri_count = 0;
        }
        self.flush_bank(queue);
        had_bvh
    }

    fn sync_physics_world(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        world: &PhysicsWorld,
    ) -> bool {
        self.stamps_scratch.clear();
        for (_id, body) in world.bodies() {
            if let PhysicsShape::TriMesh { mesh, scale } = &body.shape {
                self.stamps_scratch.push(TriMeshBodyStamp {
                    mesh_ptr: Arc::as_ptr(mesh) as usize,
                    vertex_count: mesh.vertices.len(),
                    index_count: mesh.indices.len(),
                    pos_bits: [
                        body.position.x.to_bits(),
                        body.position.y.to_bits(),
                        body.position.z.to_bits(),
                    ],
                    rot_bits: [
                        body.rotation.x.to_bits(),
                        body.rotation.y.to_bits(),
                        body.rotation.z.to_bits(),
                        body.rotation.w.to_bits(),
                    ],
                    scale_bits: [scale.x.to_bits(), scale.y.to_bits(), scale.z.to_bits()],
                    friction_bits: body.friction.to_bits(),
                    restitution_bits: body.restitution.to_bits(),
                });
            }
        }

        let mut reallocated_bvh = false;
        if self.trimesh_fingerprint.as_deref() != Some(self.stamps_scratch.as_slice()) {
            if self.stamps_scratch.is_empty() && self.bvh_node_count == 0 && self.bvh_tri_count == 0
            {
                self.trimesh_fingerprint = Some(Vec::new());
            } else {
                let mut world_tris = Vec::new();
                let mut tri_materials = Vec::new();
                for (_id, body) in world.bodies() {
                    let PhysicsShape::TriMesh { mesh, scale } = &body.shape else {
                        continue;
                    };
                    if !(body.position.is_finite() && scale.is_finite()) {
                        continue;
                    }
                    let rot = safe_unit_quat(body.rotation);
                    let flip_winding = scale.x * scale.y * scale.z < 0.0;
                    let friction = body.friction.max(0.0);
                    let restitution = body.restitution.clamp(0.0, 1.0);

                    for idx_tri in mesh.indices.as_chunks::<3>().0 {
                        let (Some(va), Some(vb), Some(vc)) = (
                            mesh.vertices.get(idx_tri[0] as usize),
                            mesh.vertices.get(idx_tri[1] as usize),
                            mesh.vertices.get(idx_tri[2] as usize),
                        ) else {
                            continue;
                        };
                        let wa = body.position + rot * (Vec3::from(va.pos) * *scale);
                        let raw_b = body.position + rot * (Vec3::from(vb.pos) * *scale);
                        let raw_c = body.position + rot * (Vec3::from(vc.pos) * *scale);
                        let (wb, wc) = if flip_winding {
                            (raw_c, raw_b)
                        } else {
                            (raw_b, raw_c)
                        };
                        if !(wa.is_finite() && wb.is_finite() && wc.is_finite()) {
                            continue;
                        }
                        if (wb - wa).cross(wc - wa).length_squared() <= 1e-12 {
                            continue;
                        }
                        let face_index = world_tris.len() as u32;
                        world_tris.push(CachedTriangle {
                            face_index,
                            a: wa,
                            b: wb,
                            c: wc,
                        });
                        tri_materials.push((friction, restitution));
                    }
                }
                let new_fingerprint = self.stamps_scratch.clone();
                self.upload_world_bvh(device, world_tris, &tri_materials);
                self.trimesh_fingerprint = Some(new_fingerprint);
                reallocated_bvh = true;
            }
        }

        self.pack_primitives(
            queue,
            world
                .bodies()
                .filter_map(|(_id, body)| GpuColliderBody::from_rigid_body(body)),
        );
        reallocated_bvh
    }
}

const COLLIDER_COMMON_STRUCTS_WGSL: &str = r#"
struct BvhNode {
    min_v: vec3<f32>,
    right_or_first: u32,
    max_v: vec3<f32>,
    tri_count: u32,
};

struct BvhTri {
    a_friction: vec4<f32>,
    b_restitution: vec4<f32>,
    c_pad: vec4<f32>,
    normal_pad: vec4<f32>,
};

struct GpuPrimitiveSlot {
    pos_kind: vec4<f32>,
    rot: vec4<f32>,
    extents_friction: vec4<f32>,
    lin_vel_rest: vec4<f32>,
    ang_vel_pad: vec4<f32>,
};

struct GpuPrimitiveBank {
    counts_pad: vec4<u32>,
    union_min: vec4<f32>,
    union_max: vec4<f32>,
    slots: array<GpuPrimitiveSlot, 128>,
};

struct CollideState {
    pos: vec3<f32>,
    vel: vec3<f32>,
    support_n: vec3<f32>,
    has_support: u32,
    hit_friction: f32,
};
"#;

const COLLIDER_COMMON_FUNCS_WGSL: &str = r#"
fn quat_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

fn quat_rotate_inv(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let nq = -q.xyz;
    let t = 2.0 * cross(nq, v);
    return v + q.w * t + cross(nq, t);
}

fn aabb_overlap(a_min: vec3<f32>, a_max: vec3<f32>, b_min: vec3<f32>, b_max: vec3<f32>) -> bool {
    return a_min.x <= b_max.x && a_max.x >= b_min.x
        && a_min.y <= b_max.y && a_max.y >= b_min.y
        && a_min.z <= b_max.z && a_max.z >= b_min.z;
}

fn closest_point_on_triangle(p: vec3<f32>, a: vec3<f32>, b: vec3<f32>, c: vec3<f32>) -> vec3<f32> {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }

    let bp = p - b;
    let d3 = dot(ab, bp);
    let d4 = dot(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / max(d1 - d3, 1e-12);
        return a + ab * v;
    }

    let cp = p - c;
    let d5 = dot(ab, cp);
    let d6 = dot(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / max(d2 - d6, 1e-12);
        return a + ac * w;
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / max((d4 - d3) + (d5 - d6), 1e-12);
        return b + (c - b) * w;
    }

    let sum = va + vb + vc;
    if abs(sum) <= 1e-12 {
        return (a + b + c) * 0.33333334;
    }
    let inv = 1.0 / sum;
    return a + ab * (vb * inv) + ac * (vc * inv);
}

fn apply_contact_velocity(
    vel: vec3<f32>,
    push_n: vec3<f32>,
    v_body: vec3<f32>,
    friction: f32,
    restitution: f32,
    is_cloth: bool,
) -> vec3<f32> {
    let v_rel = vel - v_body;
    let vn = dot(v_rel, push_n);
    if vn >= 0.0 {
        return vel;
    }
    let v_t = v_rel - push_n * vn;
    let damp_t = clamp(1.0 - friction * 0.40, 0.20, 0.96);
    let eff_rest = select(max(0.45, restitution), 0.05 * restitution, is_cloth);
    return v_body + v_t * damp_t - push_n * (vn * eff_rest);
}

fn pick_box_interior_face(
    local_p: vec3<f32>,
    ext: vec3<f32>,
    skin: f32,
    rot: vec4<f32>,
    constrain_support: bool,
    support_n: vec3<f32>,
) -> vec4<f32> {
    let dirs = array<vec3<f32>, 6>(
        vec3<f32>(1.0, 0.0, 0.0),
        vec3<f32>(-1.0, 0.0, 0.0),
        vec3<f32>(0.0, 1.0, 0.0),
        vec3<f32>(0.0, -1.0, 0.0),
        vec3<f32>(0.0, 0.0, 1.0),
        vec3<f32>(0.0, 0.0, -1.0),
    );
    let pens = array<f32, 6>(
        (ext.x + skin) - local_p.x,
        (ext.x + skin) + local_p.x,
        (ext.y + skin) - local_p.y,
        (ext.y + skin) + local_p.y,
        (ext.z + skin) - local_p.z,
        (ext.z + skin) + local_p.z,
    );
    var best_n = vec3<f32>(0.0, 1.0, 0.0);
    var best_pen = 1e9;
    for (var fi: u32 = 0u; fi < 6u; fi = fi + 1u) {
        let ln = dirs[fi];
        let wn = quat_rotate(rot, ln);
        if constrain_support && dot(wn, support_n) < -0.1 {
            continue;
        }
        let pen = max(pens[fi], 0.0);
        if pen < best_pen {
            best_pen = pen;
            best_n = ln;
        }
    }
    return vec4<f32>(best_n, best_pen);
}

fn resolve_collider_primitives_swept(
    prev_pos: vec3<f32>,
    in_state: CollideState,
    skin: f32,
    is_cloth: bool,
    alpha_0: f32,
    alpha_1: f32,
    frame_dt: f32,
    sub_dt: f32,
) -> CollideState {
    var pos = in_state.pos;
    var vel = in_state.vel;
    var support_n = in_state.support_n;
    var has_support = in_state.has_support;
    var hit_f = in_state.hit_friction;
    let prim_count = colliders.counts_pad.x;
    if prim_count == 0u {
        return CollideState(pos, vel, support_n, has_support, hit_f);
    }

    let u_min = colliders.union_min.xyz - vec3<f32>(skin);
    let u_max = colliders.union_max.xyz + vec3<f32>(skin);
    if pos.x < u_min.x || pos.y < u_min.y || pos.z < u_min.z
        || pos.x > u_max.x || pos.y > u_max.y || pos.z > u_max.z
    {
        return CollideState(pos, vel, support_n, has_support, hit_f);
    }

    // Order-independent support-surface proximity check for Box-on-Box / body-on-body stacks when
    // no TriMesh support was already recorded.
    if is_cloth && has_support == 0u {
        let probe_skin = skin * 1.35;
        let t_back_1 = (1.0 - alpha_1) * frame_dt;
        for (var si: u32 = 0u; si < prim_count; si = si + 1u) {
            let s_pos_kind = colliders.slots[si].pos_kind;
            let s_lin_vel = colliders.slots[si].lin_vel_rest.xyz;
            let s_p1 = s_pos_kind.xyz - s_lin_vel * t_back_1;
            let s_bound_r = colliders.slots[si].ang_vel_pad.w + probe_skin;
            let s_delta = pos - s_p1;
            if dot(s_delta, s_delta) >= s_bound_r * s_bound_r {
                continue;
            }
            let s_kind = u32(s_pos_kind.w + 0.5);
            let s_rot = colliders.slots[si].rot;
            let s_ext = colliders.slots[si].extents_friction.xyz;
            if s_kind == 2u {
                let lp = quat_rotate_inv(s_rot, s_delta);
                let he_p = s_ext + vec3<f32>(probe_skin);
                if abs(lp.x) < he_p.x && abs(lp.y) < he_p.y && abs(lp.z) < he_p.z {
                    let cl = clamp(lp, -s_ext, s_ext);
                    let dl = lp - cl;
                    let d2 = dot(dl, dl);
                    if d2 > 1e-10 && d2 < probe_skin * probe_skin {
                        let wn = quat_rotate(s_rot, dl * inverseSqrt(d2));
                        if wn.y > 0.35 {
                            support_n = wn;
                            has_support = 1u;
                            break;
                        }
                    }
                }
            } else if s_kind == 1u {
                let r_p = s_ext.x + probe_skin;
                let d2 = dot(s_delta, s_delta);
                if d2 > 1e-10 && d2 < r_p * r_p {
                    let wn = s_delta * inverseSqrt(d2);
                    if wn.y > 0.35 {
                        support_n = wn;
                        has_support = 1u;
                        break;
                    }
                }
            } else if s_kind == 3u {
                let lp = quat_rotate_inv(s_rot, s_delta);
                let seg_pt = vec3<f32>(0.0, clamp(lp.y, -s_ext.y, s_ext.y), 0.0);
                let dl = lp - seg_pt;
                let r_p = s_ext.x + probe_skin;
                let d2 = dot(dl, dl);
                if d2 > 1e-10 && d2 < r_p * r_p {
                    let wn = quat_rotate(s_rot, dl * inverseSqrt(d2));
                    if wn.y > 0.35 {
                        support_n = wn;
                        has_support = 1u;
                        break;
                    }
                }
            }
        }
    }

    let t_back_0 = (1.0 - alpha_0) * frame_dt;
    let t_back_1 = (1.0 - alpha_1) * frame_dt;
    for (var i: u32 = 0u; i < prim_count; i = i + 1u) {
        let pos_kind = colliders.slots[i].pos_kind;
        let lin_vel_rest = colliders.slots[i].lin_vel_rest;
        let ang_vel_bound = colliders.slots[i].ang_vel_pad;
        let end_pos = pos_kind.xyz;
        let lin_vel = lin_vel_rest.xyz;

        let body_p0 = end_pos - lin_vel * t_back_0;
        let body_p1 = end_pos - lin_vel * t_back_1;
        let bound_r = ang_vel_bound.w + skin;
        let seg_min = min(body_p0, body_p1) - vec3<f32>(bound_r);
        let seg_max = max(body_p0, body_p1) + vec3<f32>(bound_r);
        if pos.x < seg_min.x || pos.y < seg_min.y || pos.z < seg_min.z
            || pos.x > seg_max.x || pos.y > seg_max.y || pos.z > seg_max.z
        {
            continue;
        }

        let kind = u32(pos_kind.w + 0.5);
        let rot = colliders.slots[i].rot;
        let ext_fric = colliders.slots[i].extents_friction;
        let ext = ext_fric.xyz;
        let friction = ext_fric.w;
        let rest = lin_vel_rest.w;
        let ang_vel = ang_vel_bound.xyz;

        if kind == 1u {
            let r = ext.x + skin;
            let ab = body_p1 - body_p0;
            let ab_len2 = dot(ab, ab);
            let t_seg = select(1.0, clamp(dot(pos - body_p0, ab) / ab_len2, 0.0, 1.0), ab_len2 > 1e-8);
            let seg_c = body_p0 + ab * t_seg;
            let diff_seg = pos - seg_c;
            let d2_seg = dot(diff_seg, diff_seg);
            if d2_seg < r * r {
                let pos_before = pos;
                let speed = length(lin_vel);
                let d_seg = sqrt(d2_seg);
                let fallback_n = select(
                    vec3<f32>(0.0, 1.0, 0.0),
                    lin_vel / max(speed, 1e-5),
                    speed > 1e-3,
                );
                var push_n = select(fallback_n, diff_seg / max(d_seg, 1e-5), d_seg > 1e-5);
                if is_cloth && ab_len2 > 1e-8 && dot(pos - body_p1, ab) < 0.0 {
                    let m = body_p0 - pos;
                    let b_half = dot(m, ab);
                    let c_quad = dot(m, m) - r * r;
                    var t_hit = 0.0;
                    if c_quad > 0.0 {
                        let disc = max(b_half * b_half - ab_len2 * c_quad, 0.0);
                        t_hit = clamp((-b_half - sqrt(disc)) / ab_len2, 0.0, 1.0);
                    }
                    let c_hit = body_p0 + ab * t_hit;
                    let hit_vec = pos - c_hit;
                    let hit_d = length(hit_vec);
                    push_n = select(fallback_n, hit_vec / max(hit_d, 1e-5), hit_d > 1e-5);
                    let normal_advance = max(dot(body_p1 - c_hit, push_n), 0.0);
                    pos = c_hit + push_n * (r + normal_advance);
                } else {
                    pos = seg_c + push_n * r;
                }

                let diff_end = pos - body_p1;
                let d2_end = dot(diff_end, diff_end);
                if d2_end < r * r {
                    let d_end = sqrt(d2_end);
                    let end_n = select(push_n, diff_end / max(d_end, 1e-5), d_end > 1e-5);
                    pos = body_p1 + end_n * r;
                    push_n = end_n;
                }

                if is_cloth && has_support != 0u && dot(push_n, support_n) < -0.1 {
                    let slide = push_n - support_n * dot(push_n, support_n);
                    let slide_len = length(slide);
                    if slide_len > 1e-4 {
                        push_n = slide / slide_len;
                        let pen = max(r - d_seg, 0.0);
                        pos = pos_before + push_n * min(pen, 0.045);
                    } else {
                        pos = pos_before;
                    }
                } else if is_cloth && has_support == 0u && push_n.y > 0.35 {
                    support_n = push_n;
                    has_support = 1u;
                }

                let v_body = lin_vel + cross(ang_vel, pos - body_p1);
                vel = apply_contact_velocity(vel, push_n, v_body, friction, rest, is_cloth);
                hit_f = max(hit_f, friction);
            }
        } else if kind == 2u {
            let sweep_vec = body_p1 - body_p0;
            let sweep_dist = length(sweep_vec);
            let min_he = min(ext.x, min(ext.y, ext.z)) + skin;
            let n_samples = select(
                1u,
                clamp(u32(ceil(sweep_dist / max(min_he, 0.04))), 1u, 4u),
                is_cloth && sweep_dist > min_he * 0.75,
            );
            for (var si: u32 = 1u; si <= n_samples; si = si + 1u) {
                let body_p = mix(body_p0, body_p1, f32(si) / f32(n_samples));
                let local_p = quat_rotate_inv(rot, pos - body_p);
                let he_skin = ext + vec3<f32>(skin);
                if abs(local_p.x) < he_skin.x && abs(local_p.y) < he_skin.y && abs(local_p.z) < he_skin.z {
                    let closest = clamp(local_p, -ext, ext);
                    let diff_local = local_p - closest;
                    let d2 = dot(diff_local, diff_local);
                    if d2 > 1e-10 {
                        if d2 < skin * skin {
                            let d = sqrt(d2);
                            let local_n = diff_local / d;
                            let push_n = quat_rotate(rot, local_n);
                            let push_vec = push_n * (skin - d);
                            if is_cloth && has_support != 0u && dot(push_n, support_n) < -0.1 {
                                let tangent_push = push_vec - support_n * min(dot(push_vec, support_n), 0.0);
                                pos = pos + tangent_push;
                            } else {
                                pos = pos + push_vec;
                                let v_body = lin_vel + cross(ang_vel, pos - body_p);
                                vel = apply_contact_velocity(vel, push_n, v_body, friction, rest, is_cloth);
                                if is_cloth && has_support == 0u && push_n.y > 0.35 {
                                    support_n = push_n;
                                    has_support = 1u;
                                }
                            }
                            hit_f = max(hit_f, friction);
                        }
                    } else {
                        let face = pick_box_interior_face(
                            local_p,
                            ext,
                            skin,
                            rot,
                            is_cloth && has_support != 0u,
                            support_n,
                        );
                        let local_n = face.xyz;
                        let push_n = quat_rotate(rot, local_n);
                        let step_pen = select(face.w, min(face.w, 0.045), is_cloth);
                        pos = pos + push_n * step_pen;
                        let v_body = lin_vel + cross(ang_vel, pos - body_p);
                        vel = apply_contact_velocity(vel, push_n, v_body, friction, rest, is_cloth);
                        if is_cloth && has_support == 0u && push_n.y > 0.35 {
                            support_n = push_n;
                            has_support = 1u;
                        }
                        hit_f = max(hit_f, friction);
                    }
                }
            }
        } else if kind == 3u {
            let r = ext.x + skin;
            let hh = ext.y;
            let sweep_vec = body_p1 - body_p0;
            let sweep_dist = length(sweep_vec);
            let n_samples = select(
                1u,
                clamp(u32(ceil(sweep_dist / max(r, 0.04))), 1u, 4u),
                is_cloth && sweep_dist > r * 0.75,
            );
            for (var si: u32 = 1u; si <= n_samples; si = si + 1u) {
                let body_p = mix(body_p0, body_p1, f32(si) / f32(n_samples));
                let local_p = quat_rotate_inv(rot, pos - body_p);
                let seg_pt = vec3<f32>(0.0, clamp(local_p.y, -hh, hh), 0.0);
                let diff_local = local_p - seg_pt;
                let d2 = dot(diff_local, diff_local);
                if d2 < r * r {
                    let d = sqrt(d2);
                    let local_n = select(vec3<f32>(1.0, 0.0, 0.0), diff_local / max(d, 1e-5), d > 1e-5);
                    var push_n = quat_rotate(rot, local_n);
                    let pen = r - d;
                    if is_cloth && has_support != 0u && dot(push_n, support_n) < -0.1 {
                        let slide = push_n - support_n * dot(push_n, support_n);
                        let slide_len = length(slide);
                        if slide_len > 1e-4 {
                            push_n = slide / slide_len;
                            pos = pos + push_n * min(pen, 0.045);
                        }
                    } else {
                        let resolved_local = seg_pt + local_n * r;
                        pos = body_p + quat_rotate(rot, resolved_local);
                        if is_cloth && has_support == 0u && push_n.y > 0.35 {
                            support_n = push_n;
                            has_support = 1u;
                        }
                    }
                    let v_body = lin_vel + cross(ang_vel, pos - body_p);
                    vel = apply_contact_velocity(vel, push_n, v_body, friction, rest, is_cloth);
                    hit_f = max(hit_f, friction);
                }
            }
        }
    }

    return CollideState(pos, vel, support_n, has_support, hit_f);
}

fn resolve_collider_primitives(in_state: CollideState, skin: f32, is_cloth: bool) -> CollideState {
    return resolve_collider_primitives_swept(in_state.pos, in_state, skin, is_cloth, 1.0, 1.0, 0.0, 0.0);
}

fn resolve_trimesh_bvh(
    prev_pos: vec3<f32>,
    in_state: CollideState,
    skin: f32,
    is_cloth: bool,
) -> CollideState {
    var next_pos = in_state.pos;
    var vel = in_state.vel;
    var support_n = in_state.support_n;
    var has_support = in_state.has_support;
    var hit_f = in_state.hit_friction;
    let node_count = colliders.counts_pad.y;
    let total_tris = colliders.counts_pad.z;
    if node_count == 0u || total_tris == 0u {
        return CollideState(next_pos, vel, support_n, has_support, hit_f);
    }

    let pad = vec3<f32>(skin + 0.25);
    let q_min = min(prev_pos, next_pos) - pad;
    let q_max = max(prev_pos, next_pos) + pad;

    let root = bvh_nodes[0u];
    if !aabb_overlap(root.min_v, root.max_v, q_min, q_max) {
        return CollideState(next_pos, vel, support_n, has_support, hit_f);
    }

    var stack: array<u32, 32>;
    stack[0] = 0u;
    var sp: u32 = 1u;
    var iter: u32 = 0u;

    while sp > 0u && iter < 256u {
        iter = iter + 1u;
        sp = sp - 1u;
        let node_idx = stack[sp];
        if node_idx >= node_count {
            continue;
        }
        let node = bvh_nodes[node_idx];
        if node.tri_count > 0u {
            let first = node.right_or_first;
            let end = min(first + node.tri_count, total_tris);
            for (var ti: u32 = first; ti < end; ti = ti + 1u) {
                let tri = bvh_tris[ti];
                let a = tri.a_friction.xyz;
                let b = tri.b_restitution.xyz;
                let c = tri.c_pad.xyz;
                let tri_n = tri.normal_pad.xyz;

                let t_min = min(a, min(b, c));
                let t_max = max(a, max(b, c));
                if !aabb_overlap(t_min, t_max, q_min, q_max) {
                    continue;
                }

                let cp = closest_point_on_triangle(next_pos, a, b, c);
                let rel = next_pos - cp;
                let sh = dot(rel, tri_n);
                let lat_d = length(rel - tri_n * sh);

                var hit = false;
                var push_n = tri_n;
                var push_dist = 0.0;

                if sh >= 0.0 {
                    let d = length(rel);
                    if d < skin {
                        push_n = select(tri_n, rel / max(d, 1e-5), d > 1e-5);
                        push_dist = skin - d;
                        hit = true;
                    } else if is_cloth && d < skin * 1.35 {
                        support_n = select(tri_n, rel / max(d, 1e-5), d > 1e-5);
                        has_support = 1u;
                    }
                } else if sh > -0.25
                    && lat_d <= (skin + 0.03 + abs(sh) * 0.5)
                    && dot(prev_pos - cp, tri_n) >= -0.15
                {
                    push_n = tri_n;
                    push_dist = skin - sh;
                    hit = true;
                }

                if hit {
                    next_pos = next_pos + push_n * push_dist;
                    vel = apply_contact_velocity(
                        vel,
                        push_n,
                        vec3<f32>(0.0),
                        tri.a_friction.w,
                        tri.b_restitution.w,
                        is_cloth,
                    );
                    support_n = push_n;
                    has_support = 1u;
                    hit_f = max(hit_f, tri.a_friction.w);
                }
            }
        } else {
            let left_idx = node_idx + 1u;
            let right_idx = node.right_or_first;
            if right_idx < node_count && sp < 32u {
                let rn = bvh_nodes[right_idx];
                if aabb_overlap(rn.min_v, rn.max_v, q_min, q_max) {
                    stack[sp] = right_idx;
                    sp = sp + 1u;
                }
            }
            if left_idx < node_count && sp < 32u {
                let ln = bvh_nodes[left_idx];
                if aabb_overlap(ln.min_v, ln.max_v, q_min, q_max) {
                    stack[sp] = left_idx;
                    sp = sp + 1u;
                }
            }
        }
    }

    return CollideState(next_pos, vel, support_n, has_support, hit_f);
}
"#;

// ============================================================================
// A. GpuParticleSystem (1,000,000+ Zero-Copy GPU Compute Particles)
// ============================================================================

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
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct ParticleSimUniforms {
    view_proj: [[f32; 4]; 4],
    inv_view_proj: [[f32; 4]; 4],
    camera_pos: [f32; 4],
    emitter_origin_radius: [f32; 4],
    attractor_pos_strength: [f32; 4],
    gravity_drag: [f32; 4],
    curl_time_dt: [f32; 4],
    size_floor: [f32; 4],
    counts_flags: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct ParticleDrawUniforms {
    view_proj: [[f32; 4]; 4],
    camera_right_scale: [f32; 4],
    camera_up: [f32; 4],
    camera_pos: [f32; 4],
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
    let hx = u32(cell.x) * 73856093u ^ u32(cell.y) * 19349663u ^ u32(cell.z) * 83492791u;
    let h0 = pcg_hash(hx);
    let h1 = pcg_hash(h0 ^ 0x9e3779b9u);
    let h2 = pcg_hash(h1 ^ 0x85ebca6bu);
    return vec3<f32>(
        f32(h0) * (2.0 / 4294967296.0) - 1.0,
        f32(h1) * (2.0 / 4294967296.0) - 1.0,
        f32(h2) * (2.0 / 4294967296.0) - 1.0,
    );
}

// Analytic divergence-free 3D curl of a C^2 quintic-interpolated 3-vector potential:
// div(curl(psi)) == 0 identically with only 8 lattice evaluations per particle.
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

    // Synchronized PhysicsWorld primitive rigid bodies + O(log N) concave TriMesh BVH.
    let p_skin = max(radius, 0.008);
    var col_state = CollideState(next_pos, vel, vec3<f32>(0.0), 0u, 0.0);
    col_state = resolve_collider_primitives(col_state, p_skin, false);
    col_state = resolve_trimesh_bvh(pos, col_state, p_skin, false);
    next_pos = col_state.pos;
    vel = col_state.vel;

    // Screen-space 3D depth collision against 1x or 4x MSAA Depth32Float scene targets.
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

    // Analytic horizontal floor bounce with restitution 0.55.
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
    let rgb = in.color.rgb * (1.0 + core);
    return vec4<f32>(rgb, alpha);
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
    draw_slot_cursor: AtomicU32,
    draw_bg: wgpu::BindGroup,
    /// `[alpha_pipeline, additive_pipeline]`.
    render_pipelines: [wgpu::RenderPipeline; 2],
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
                wgpu::ShaderStages::VERTEX,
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

        let render_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-compute-particle-render-shader"),
            source: wgpu::ShaderSource::Wgsl(PARTICLE_RENDER_WGSL.into()),
        });
        let render_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-compute-particle-render-pl"),
            bind_group_layouts: &[Some(&draw_bgl)],
            immediate_size: 0,
        });
        let vertex_buffers = [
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
        ];
        let make_render_pipeline = |additive: bool| {
            let blend = if additive {
                ADDITIVE_BLENDING
            } else {
                wgpu::BlendState::ALPHA_BLENDING
            };
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("relic-compute-particle-render-pipeline"),
                layout: Some(&render_pl),
                vertex: wgpu::VertexState {
                    module: &render_shader,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &vertex_buffers,
                },
                fragment: Some(wgpu::FragmentState {
                    module: &render_shader,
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
        let render_pipelines = [make_render_pipeline(false), make_render_pipeline(true)];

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
            draw_slot_cursor: AtomicU32::new(0),
            draw_bg,
            render_pipelines,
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

    /// Uploads up to [`MAX_GPU_COLLIDER_PRIMITIVES`] (`128`) world-space primitive rigid bodies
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
    /// `TriMesh` bodies are fingerprinted by `(Arc pointer, vertex/index counts, pose, scale,
    /// material)`: the unified world-space SAH BVH and compute bind group are rebuilt **only**
    /// when a `TriMesh` changes, while moving primitive rigid bodies stream every frame via
    /// `queue.write_buffer` with zero allocations.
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
    /// `Some((&camera, target.depth_view(), target.samples()))`) when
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

    /// Zero-copy instanced billboard draw of `0..self.active_count` directly from the GPU storage
    /// buffer in a single indexed draw call (`draw_indexed(0..6, 0, 0..self.active_count)`).
    pub fn draw(&self, queue: &wgpu::Queue, pass: &mut wgpu::RenderPass<'_>, camera: &Camera) {
        if self.active_count == 0 {
            return;
        }
        let view = camera.view_matrix();
        let right = Vec3::new(view.x_axis.x, view.y_axis.x, view.z_axis.x).normalize_or(Vec3::X);
        let up = Vec3::new(view.x_axis.y, view.y_axis.y, view.z_axis.y).normalize_or(Vec3::Y);
        let size_scale = self.params.point_size.max(1e-4) / self.seed_point_size;

        let uniforms = ParticleDrawUniforms {
            view_proj: camera.view_proj().to_cols_array_2d(),
            camera_right_scale: [right.x, right.y, right.z, size_scale],
            camera_up: [up.x, up.y, up.z, 0.0],
            camera_pos: [camera.eye.x, camera.eye.y, camera.eye.z, 1.0],
        };
        let dyn_offset = next_ring_offset(&self.draw_slot_cursor, self.draw_uniform_stride);
        queue.write_buffer(
            &self.draw_uniform_buf,
            u64::from(dyn_offset),
            bytemuck::bytes_of(&uniforms),
        );

        let pipeline = &self.render_pipelines[usize::from(self.params.additive)];
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &self.draw_bg, &[dyn_offset]);
        pass.set_vertex_buffer(0, self.quad_vb.slice(..));
        pass.set_vertex_buffer(1, self.particle_buf.slice(..));
        pass.set_index_buffer(self.quad_ib.slice(..), wgpu::IndexFormat::Uint16);
        pass.draw_indexed(0..6, 0, 0..self.active_count);
    }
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

// ============================================================================
// B. GpuSpringCloth (Zero-Copy GPU Mass-Spring Cloth Simulation)
// ============================================================================

/// Packed GPU vertex & simulation record for one [`GpuSpringCloth`] grid node
/// (64 bytes, 16-byte aligned).
///
/// Ping-ponged between two `STORAGE | VERTEX` GPU buffers during compute substeps and bound
/// directly as `VertexStepMode::Vertex` during 3D lit rendering with zero CPU readback.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuClothVertex {
    /// `xyz` = world-space vertex position; `w` = inverse mass (`0.0` = pinned, `1.0` = free).
    pub pos_inv_mass: [f32; 4],
    /// `xyz` = world-space vertex velocity; `w` = reserved (`0.0`).
    pub prev_or_vel: [f32; 4],
    /// `xyz` = smooth area-weighted unit world normal; `w` = `u` texture coordinate (`0.0..=1.0`).
    pub normal_u: [f32; 4],
    /// `xyz` = **linear** RGB vertex color tint; `w` = `v` texture coordinate (`0.0..=1.0`).
    pub color_v: [f32; 4],
}

impl GpuClothVertex {
    /// World-space vertex position.
    #[inline]
    pub fn position(&self) -> Vec3 {
        Vec3::new(
            self.pos_inv_mass[0],
            self.pos_inv_mass[1],
            self.pos_inv_mass[2],
        )
    }

    /// Inverse mass (`0.0` when pinned).
    #[inline]
    pub fn inv_mass(&self) -> f32 {
        self.pos_inv_mass[3]
    }

    /// Smooth unit world normal.
    #[inline]
    pub fn normal(&self) -> Vec3 {
        Vec3::new(self.normal_u[0], self.normal_u[1], self.normal_u[2])
    }
}

/// Boundary pinning constraint mode for [`GpuSpringCloth`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ClothPins {
    /// Pins every vertex along the top edge (`row == 0`), forming a hanging curtain.
    #[default]
    TopEdge,
    /// Pins only the top-left `(0, 0)` and top-right `(cols - 1, 0)` corners, forming a draped
    /// canopy or cape.
    TopCorners,
    /// Pins every vertex along the vertical left edge (`col == 0`), forming a banner waving
    /// horizontally from a flagpole.
    LeftFlagpole,
}

/// Physical simulation, world placement, collision skin, and Cook-Torrance PBR material settings
/// for [`GpuSpringCloth`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClothParams {
    /// World-space translation offset applied when seeding initial cloth vertices
    /// (default [`Vec3::ZERO`]).
    pub origin: Vec3,
    /// Constant world-space gravitational acceleration (default `Vec3::new(0.0, -9.81, 0.0)`).
    pub gravity: Vec3,
    /// Mean world-space wind velocity driving aerodynamic pressure and drag
    /// (default `Vec3::new(4.5, 0.0, 0.6)`).
    pub wind: Vec3,
    /// Amplitude of traveling sinusoidal wind-gust turbulence (default `1.25`).
    pub wind_turbulence: f32,
    /// Structural Hooke spring stiffness coefficient (shear uses `0.75×`, bend uses `0.45×`;
    /// default `380.0`).
    pub stiffness: f32,
    /// Exponential velocity damping coefficient in `1/s` (default `2.8`).
    pub damping: f32,
    /// Surface collision skin offset in world units maintained above `TriMesh` triangles and
    /// rigid-body primitives so cloth triangle edges never poke through curved facets
    /// (default `0.035`).
    pub collision_margin: f32,
    /// Optional 3D sphere obstacle `(center, radius)` around which the cloth drapes smoothly
    /// (default `None`).
    pub sphere_collider: Option<(Vec3, f32)>,
    /// **Linear** RGB surface albedo for double-sided Cook-Torrance GGX shading
    /// (default `[0.82, 0.16, 0.22]`).
    pub albedo: [f32; 3],
    /// Metallic factor in `[0.0, 1.0]` (default `0.08`).
    pub metallic: f32,
    /// Perceptual roughness in `[0.04, 1.0]` (default `0.42`).
    pub roughness: f32,
}

impl Default for ClothParams {
    fn default() -> Self {
        Self::new()
    }
}

impl ClothParams {
    /// Default crimson fabric preset under Earth gravity and gentle breeze.
    #[inline]
    pub const fn new() -> Self {
        Self {
            origin: Vec3::ZERO,
            gravity: Vec3::new(0.0, -9.81, 0.0),
            wind: Vec3::new(4.5, 0.0, 0.6),
            wind_turbulence: 1.25,
            stiffness: 380.0,
            damping: 2.8,
            collision_margin: 0.035,
            sphere_collider: None,
            albedo: [0.82, 0.16, 0.22],
            metallic: 0.08,
            roughness: 0.42,
        }
    }

    /// Sets [`Self::origin`] world-space initial translation offset.
    #[inline]
    #[must_use]
    pub const fn with_origin(mut self, origin: Vec3) -> Self {
        self.origin = origin;
        self
    }

    /// Sets [`Self::gravity`].
    #[inline]
    #[must_use]
    pub const fn with_gravity(mut self, gravity: Vec3) -> Self {
        self.gravity = gravity;
        self
    }

    /// Sets [`Self::wind`] and [`Self::wind_turbulence`].
    #[inline]
    #[must_use]
    pub const fn with_wind(mut self, wind: Vec3, turbulence: f32) -> Self {
        self.wind = wind;
        self.wind_turbulence = turbulence;
        self
    }

    /// Sets [`Self::stiffness`] and [`Self::damping`].
    #[inline]
    #[must_use]
    pub const fn with_springs(mut self, stiffness: f32, damping: f32) -> Self {
        self.stiffness = stiffness;
        self.damping = damping;
        self
    }

    /// Sets [`Self::collision_margin`] surface skin offset above `TriMesh` and rigid-body
    /// colliders.
    #[inline]
    #[must_use]
    pub const fn with_collision_margin(mut self, collision_margin: f32) -> Self {
        self.collision_margin = collision_margin;
        self
    }

    /// Sets [`Self::sphere_collider`] (`Some((center, radius))` enables smooth 3D sphere repulsion).
    #[inline]
    #[must_use]
    pub const fn with_sphere_collider(mut self, collider: Option<(Vec3, f32)>) -> Self {
        self.sphere_collider = collider;
        self
    }

    /// Sets PBR [`Self::albedo`], [`Self::metallic`], and [`Self::roughness`].
    #[inline]
    #[must_use]
    pub const fn with_material(mut self, albedo: [f32; 3], metallic: f32, roughness: f32) -> Self {
        self.albedo = albedo;
        self.metallic = metallic;
        self.roughness = roughness;
        self
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct ClothSimUniforms {
    grid_counts: [u32; 4],
    rest_stiff_damp: [f32; 4],
    gravity_dt: [f32; 4],
    wind_turb: [f32; 4],
    sphere: [f32; 4],
    time_sweep: [f32; 4],
    origin_frame_dt: [f32; 4],
    extent_pins: [f32; 4],
}

const fn cloth_pins_code(pins: ClothPins) -> f32 {
    match pins {
        ClothPins::TopEdge => 0.0,
        ClothPins::TopCorners => 1.0,
        ClothPins::LeftFlagpole => 2.0,
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct ClothDrawUniforms {
    view_proj: [[f32; 4]; 4],
    camera_pos: [f32; 4],
    sun_dir_diffuse: [f32; 4],
    sun_color_spec: [f32; 4],
    ambient_rim: [f32; 4],
    albedo_metallic: [f32; 4],
    mat_fog: [f32; 4],
    fog_color: [f32; 4],
}

const CLOTH_COMPUTE_BINDINGS_WGSL: &str = r#"
struct ClothVertex {
    pos_inv_mass: vec4<f32>,
    prev_or_vel: vec4<f32>,
    normal_u: vec4<f32>,
    color_v: vec4<f32>,
};

struct ClothSimUniforms {
    grid_counts: vec4<u32>,
    rest_stiff_damp: vec4<f32>,
    gravity_dt: vec4<f32>,
    wind_turb: vec4<f32>,
    sphere: vec4<f32>,
    time_sweep: vec4<f32>,
    origin_frame_dt: vec4<f32>,
    extent_pins: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: ClothSimUniforms;
@group(0) @binding(1) var<storage, read> src_verts: array<ClothVertex>;
@group(0) @binding(2) var<storage, read_write> dst_verts: array<ClothVertex>;
@group(0) @binding(3) var<storage, read> bvh_nodes: array<BvhNode>;
@group(0) @binding(4) var<storage, read> bvh_tris: array<BvhTri>;
@group(0) @binding(5) var<uniform> colliders: GpuPrimitiveBank;
"#;

const CLOTH_COMPUTE_BODY_WGSL: &str = r#"
fn pbd_accum_neighbor(
    pos: vec3<f32>,
    cols: i32,
    rows: i32,
    nc: i32,
    nr: i32,
    rest_len: f32,
    k_w: f32,
    is_structural: bool,
    corr_sum: ptr<function, vec3<f32>>,
    weight_sum: ptr<function, f32>,
) {
    if nc < 0 || nc >= cols || nr < 0 || nr >= rows {
        return;
    }
    let nb = src_verts[u32(nr * cols + nc)];
    let delta = nb.pos_inv_mass.xyz - pos;
    let d = length(delta);
    if d <= 1e-6 {
        return;
    }
    let share = select(0.5, 1.0, nb.pos_inv_mass.w <= 0.0);
    let err = d - rest_len;
    var eff_w = k_w;
    if is_structural && d > rest_len * 1.02 {
        let strain_excess = (d / max(rest_len, 1e-5)) - 1.02;
        eff_w = k_w * (1.0 + clamp(strain_excess * 24.0, 0.0, 8.0));
    }
    *corr_sum = *corr_sum + (delta / d) * (err * share * eff_w);
    *weight_sum = *weight_sum + eff_w;
}

fn provot_accum_overstretched(
    pos: vec3<f32>,
    cols: i32,
    rows: i32,
    nc: i32,
    nr: i32,
    max_len: f32,
    weight: f32,
    pin_full_share: bool,
    corr_sum: ptr<function, vec3<f32>>,
    over_weight: ptr<function, f32>,
) {
    if nc < 0 || nc >= cols || nr < 0 || nr >= rows {
        return;
    }
    let nb = src_verts[u32(nr * cols + nc)];
    let delta = nb.pos_inv_mass.xyz - pos;
    let d = length(delta);
    if d <= max_len || d <= 1e-6 {
        return;
    }
    let share = select(0.5, 1.0, pin_full_share && nb.pos_inv_mass.w <= 0.0);
    let strain_excess = max((d / max(max_len, 1e-5)) - 1.02, 0.0);
    let eff_w = weight * (1.0 + clamp(strain_excess * 28.0 + strain_excess * strain_excess * 480.0, 0.0, 32.0));
    *corr_sum = *corr_sum + (delta / d) * ((d - max_len) * share * eff_w);
    *over_weight = *over_weight + eff_w;
}

fn clamp_tether_to_pin(pos: vec3<f32>, pin: vec3<f32>, max_dist: f32) -> vec3<f32> {
    let to_pos = pos - pin;
    let d = length(to_pos);
    if d > max_dist && d > 1e-6 {
        return pin + to_pos * (max_dist / d);
    }
    return pos;
}

fn apply_provot_pin_tether(
    in_pos: vec3<f32>,
    c: i32,
    r: i32,
    cols: i32,
    rows: i32,
    slack: f32,
) -> vec3<f32> {
    var pos = in_pos;
    let u_coord = f32(c) / f32(max(cols - 1, 1));
    let v_coord = f32(r) / f32(max(rows - 1, 1));
    let origin = u.origin_frame_dt.xyz;
    let width = u.extent_pins.x;
    let height = u.extent_pins.y;
    let pins_kind = u32(u.extent_pins.z + 0.5);

    if pins_kind == 2u {
        let eff_slack = slack + u_coord * u_coord * 0.17;
        let pin_r = origin + vec3<f32>(-0.5 * width, (0.5 - v_coord) * height, 0.0);
        let max_d = max(u_coord * width * eff_slack, 0.02);
        pos = clamp_tether_to_pin(pos, pin_r, max_d);
    } else if pins_kind == 0u {
        let eff_slack = slack + v_coord * v_coord * 0.17;
        let pin_c = origin + vec3<f32>((u_coord - 0.5) * width, 0.5 * height, 0.0);
        let max_d = max(v_coord * height * eff_slack, 0.02);
        pos = clamp_tether_to_pin(pos, pin_c, max_d);
    } else {
        let span = sqrt(width * width + height * height) * (slack + 0.02);
        let pin_tl = origin + vec3<f32>(-0.5 * width, 0.5 * height, 0.0);
        let pin_tr = origin + vec3<f32>(0.5 * width, 0.5 * height, 0.0);
        let max_tl = max(min((u_coord * width + v_coord * height) * slack, span), 0.02);
        let max_tr = max(min(((1.0 - u_coord) * width + v_coord * height) * slack, span), 0.02);
        pos = clamp_tether_to_pin(pos, pin_tl, max_tl);
        pos = clamp_tether_to_pin(pos, pin_tr, max_tr);
    }
    return pos;
}

// Pass 1 (A -> B): external wind + gravity prediction, storing substep start position in prev_or_vel.xyz.
@compute @workgroup_size(64)
fn cs_predict(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let count = u.grid_counts.z;
    if idx >= count {
        return;
    }

    var v = src_verts[idx];
    let inv_mass = v.pos_inv_mass.w;
    if inv_mass <= 0.0 {
        dst_verts[idx] = v;
        return;
    }

    let cols = i32(u.grid_counts.x);
    let c = i32(idx) % cols;

    let pos = v.pos_inv_mass.xyz;
    var vel = v.prev_or_vel.xyz;
    let n = normalize(select(
        vec3<f32>(0.0, 0.0, 1.0),
        v.normal_u.xyz,
        dot(v.normal_u.xyz, v.normal_u.xyz) > 1e-8,
    ));

    // Traveling sinusoidal wind wave with clamped relative wind speed so aerodynamic pressure never runs away.
    let time = u.time_sweep.x;
    let phase = dot(pos, vec3<f32>(2.1, 1.4, 1.7)) - time * 4.5;
    let gust = vec3<f32>(
        sin(phase),
        cos(phase * 0.87 + f32(c) * 0.11),
        sin(phase * 1.23 + 1.1),
    ) * u.wind_turb.w;
    let wind_vel = u.wind_turb.xyz + gust;
    let rel_wind = clamp(wind_vel - vel, vec3<f32>(-16.0), vec3<f32>(16.0));
    let n_proj = dot(rel_wind, n);
    let wind_acc = n * (n_proj * abs(n_proj) * 0.7) + rel_wind * 2.2;

    let sub_dt = clamp(u.gravity_dt.w, 0.0, 0.02);
    let acc = u.gravity_dt.xyz + wind_acc;
    let damp = exp(-max(u.rest_stiff_damp.w, 0.0) * sub_dt);
    vel = clamp((vel + acc * sub_dt) * damp, vec3<f32>(-15.0), vec3<f32>(15.0));
    let step_pred = vel * sub_dt;
    let pred_pos = pos + step_pred;
    // Encode exact PBD strain-damping reference (`alpha = 0.68`) so free wind/gravity motion is
    // 100% undamped when `p == pred_pos`, while impulsive constraint shocks absorb 32% per substep.
    let ref_pos = pos - step_pred * ((1.0 - 0.68) / 0.68);

    v.pos_inv_mass = vec4<f32>(pred_pos, inv_mass);
    v.prev_or_vel = vec4<f32>(ref_pos, 0.0);
    dst_verts[idx] = v;
}

// Passes 2..=5 (4x Jacobi PBD 12-neighbor distance constraints + Provot anchor tether + swept rigid-body CCD).
@compute @workgroup_size(64)
fn cs_project(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let count = u.grid_counts.z;
    if idx >= count {
        return;
    }

    var v = src_verts[idx];
    let inv_mass = v.pos_inv_mass.w;
    if inv_mass <= 0.0 {
        dst_verts[idx] = v;
        return;
    }

    let cols = i32(u.grid_counts.x);
    let rows = i32(u.grid_counts.y);
    let c = i32(idx) % cols;
    let r = i32(idx) / cols;

    let dx = u.rest_stiff_damp.x;
    let dy = u.rest_stiff_damp.y;
    let diag = sqrt(dx * dx + dy * dy);
    let w_s = clamp(u.rest_stiff_damp.z / 450.0, 0.15, 1.0);
    let w_shear = w_s * 0.45;
    let w_bend = w_s * 0.18;

    var pos = v.pos_inv_mass.xyz;
    var substep_start_pos = v.prev_or_vel.xyz;
    var contact_f = v.prev_or_vel.w;

    var corr_sum = vec3<f32>(0.0);
    var weight_sum = 0.0;

    // 4 structural distance constraints (±1) with Provot strain-excess weight boost
    pbd_accum_neighbor(pos, cols, rows, c - 1, r, dx, w_s, true, &corr_sum, &weight_sum);
    pbd_accum_neighbor(pos, cols, rows, c + 1, r, dx, w_s, true, &corr_sum, &weight_sum);
    pbd_accum_neighbor(pos, cols, rows, c, r - 1, dy, w_s, true, &corr_sum, &weight_sum);
    pbd_accum_neighbor(pos, cols, rows, c, r + 1, dy, w_s, true, &corr_sum, &weight_sum);

    // 4 shear distance constraints (±1, ±1)
    pbd_accum_neighbor(pos, cols, rows, c - 1, r - 1, diag, w_shear, false, &corr_sum, &weight_sum);
    pbd_accum_neighbor(pos, cols, rows, c + 1, r - 1, diag, w_shear, false, &corr_sum, &weight_sum);
    pbd_accum_neighbor(pos, cols, rows, c - 1, r + 1, diag, w_shear, false, &corr_sum, &weight_sum);
    pbd_accum_neighbor(pos, cols, rows, c + 1, r + 1, diag, w_shear, false, &corr_sum, &weight_sum);

    // 4 bend distance constraints (±2)
    pbd_accum_neighbor(pos, cols, rows, c - 2, r, dx * 2.0, w_bend, false, &corr_sum, &weight_sum);
    pbd_accum_neighbor(pos, cols, rows, c + 2, r, dx * 2.0, w_bend, false, &corr_sum, &weight_sum);
    pbd_accum_neighbor(pos, cols, rows, c, r - 2, dy * 2.0, w_bend, false, &corr_sum, &weight_sum);
    pbd_accum_neighbor(pos, cols, rows, c, r + 2, dy * 2.0, w_bend, false, &corr_sum, &weight_sum);

    if weight_sum > 1e-6 {
        let omega = 1.35 / max(weight_sum, 1.0);
        pos = pos + corr_sum * omega;
    }

    // Undiluted stride-12 long-range tension propagation (4 reads, zero multi-stencil weight dilution).
    var span_corr = vec3<f32>(0.0);
    var span_w = 0.0;
    let cl12 = max(c - 12, 0);
    let cr12 = min(c + 12, cols - 1);
    let ru12 = max(r - 12, 0);
    let rd12 = min(r + 12, rows - 1);
    if cl12 < c {
        provot_accum_overstretched(pos, cols, rows, cl12, r, dx * f32(c - cl12) * 1.005, 1.0, false, &span_corr, &span_w);
    }
    if cr12 > c {
        provot_accum_overstretched(pos, cols, rows, cr12, r, dx * f32(cr12 - c) * 1.005, 1.0, false, &span_corr, &span_w);
    }
    if ru12 < r {
        provot_accum_overstretched(pos, cols, rows, c, ru12, dy * f32(r - ru12) * 1.005, 1.0, false, &span_corr, &span_w);
    }
    if rd12 > r {
        provot_accum_overstretched(pos, cols, rows, c, rd12, dy * f32(rd12 - r) * 1.005, 1.0, false, &span_corr, &span_w);
    }
    let before_span = pos;
    if span_w > 0.0 {
        pos = pos + span_corr / span_w;
    }

    // Hard Provot anchor / span envelope guaranteeing 100% spike-proof physical inextensibility.
    pos = apply_provot_pin_tether(pos, c, r, cols, rows, 1.045);
    substep_start_pos = substep_start_pos + (pos - before_span);

    // Smooth interactive 3D sphere obstacle projection.
    if u.grid_counts.w != 0u {
        let center = u.sphere.xyz;
        let min_r = u.sphere.w + 0.02;
        let to_vert = pos - center;
        let dist = length(to_vert);
        if dist < min_r {
            let push_n = select(vec3<f32>(0.0, 1.0, 0.0), to_vert / max(dist, 1e-5), dist > 1e-5);
            pos = center + push_n * min_r;
            contact_f = max(contact_f, 0.35);
        }
    }

    // 1) Resolve concave TriMesh BVH support first to record `support_n`, 2) resolve continuous
    //    swept PhysicsWorld primitives constrained by `dot(push_n, support_n) >= -0.1` so no body
    //    can pinch cloth through a supporting surface, and 3) re-check TriMesh if laterally shifted.
    let skin = max(u.time_sweep.y, 0.002);
    let prim_skin = min(skin, 0.015);
    let alpha_0 = u.time_sweep.z;
    let alpha_1 = u.time_sweep.w;
    let frame_dt = u.origin_frame_dt.w;
    let sub_dt = clamp(u.gravity_dt.w, 0.0, 0.02);

    var col_state = CollideState(pos, vec3<f32>(0.0), vec3<f32>(0.0), 0u, contact_f);
    col_state = resolve_trimesh_bvh(substep_start_pos, col_state, skin, true);
    let after_bvh = col_state.pos;
    col_state = resolve_collider_primitives_swept(
        substep_start_pos,
        col_state,
        prim_skin,
        true,
        alpha_0,
        alpha_1,
        frame_dt,
        sub_dt,
    );
    if any(col_state.pos != after_bvh) {
        col_state = resolve_trimesh_bvh(after_bvh, col_state, skin, true);
    }
    pos = col_state.pos;
    contact_f = col_state.hit_friction;

    v.pos_inv_mass = vec4<f32>(pos, inv_mass);
    v.prev_or_vel = vec4<f32>(substep_start_pos, contact_f);
    dst_verts[idx] = v;
}

// Post-collision unit-edge Provot (1995) strain-limiting relaxation with excess-strain focus,
// equalizing local edge stretch over curved colliders while preserving exterior non-penetration.
@compute @workgroup_size(64)
fn cs_relax_edges(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let count = u.grid_counts.z;
    if idx >= count {
        return;
    }

    var v = src_verts[idx];
    let inv_mass = v.pos_inv_mass.w;
    if inv_mass <= 0.0 {
        dst_verts[idx] = v;
        return;
    }

    let cols = i32(u.grid_counts.x);
    let rows = i32(u.grid_counts.y);
    let c = i32(idx) % cols;
    let r = i32(idx) / cols;

    let max_dx = u.rest_stiff_damp.x * 0.99;
    let max_dy = u.rest_stiff_damp.y * 0.99;
    let span_dx = u.rest_stiff_damp.x * 1.005;
    let span_dy = u.rest_stiff_damp.y * 1.005;

    var pos = v.pos_inv_mass.xyz;
    var substep_start_pos = v.prev_or_vel.xyz;
    var contact_f = v.prev_or_vel.w;

    let aspect_wy = clamp((max_dx / max(max_dy, 1e-4)) * 1.01, 0.7, 1.6);
    var corr_sum = vec3<f32>(0.0);
    var over_weight = 0.0;

    provot_accum_overstretched(pos, cols, rows, c - 1, r, max_dx, 1.0, true, &corr_sum, &over_weight);
    provot_accum_overstretched(pos, cols, rows, c + 1, r, max_dx, 1.0, true, &corr_sum, &over_weight);
    provot_accum_overstretched(pos, cols, rows, c, r - 1, max_dy, aspect_wy, true, &corr_sum, &over_weight);
    provot_accum_overstretched(pos, cols, rows, c, r + 1, max_dy, aspect_wy, true, &corr_sum, &over_weight);

    var span_corr = vec3<f32>(0.0);
    var span_w = 0.0;
    let cl6 = max(c - 6, 0);
    let cr6 = min(c + 6, cols - 1);
    let ru6 = max(r - 6, 0);
    let rd6 = min(r + 6, rows - 1);
    if cl6 < c {
        provot_accum_overstretched(pos, cols, rows, cl6, r, span_dx * f32(c - cl6), 1.0, false, &span_corr, &span_w);
    }
    if cr6 > c {
        provot_accum_overstretched(pos, cols, rows, cr6, r, span_dx * f32(cr6 - c), 1.0, false, &span_corr, &span_w);
    }
    if ru6 < r {
        provot_accum_overstretched(pos, cols, rows, c, ru6, span_dy * f32(r - ru6), aspect_wy, false, &span_corr, &span_w);
    }
    if rd6 > r {
        provot_accum_overstretched(pos, cols, rows, c, rd6, span_dy * f32(rd6 - r), aspect_wy, false, &span_corr, &span_w);
    }

    let before_strain = pos;
    if over_weight > 0.0 && span_w > 0.0 {
        pos = pos + (corr_sum / over_weight) * 0.58 + (span_corr / span_w) * 0.38;
    } else if over_weight > 0.0 {
        pos = pos + corr_sum * (0.96 / over_weight);
    } else if span_w > 0.0 {
        pos = pos + span_corr * (0.92 / span_w);
    }
    pos = apply_provot_pin_tether(pos, c, r, cols, rows, 1.055);
    // Split-impulse inelastic strain limiting: shift velocity reference along with taut thread
    // projection so inextensibility never injects rubber-band slingshot/bullwhip ghost velocity.
    substep_start_pos = substep_start_pos + (pos - before_strain);

    if u.grid_counts.w != 0u {
        let center = u.sphere.xyz;
        let min_r = u.sphere.w + 0.022;
        let to_vert = pos - center;
        let dist = length(to_vert);
        if dist < min_r {
            let push_n = select(vec3<f32>(0.0, 1.0, 0.0), to_vert / max(dist, 1e-5), dist > 1e-5);
            pos = center + push_n * min_r;
            contact_f = max(contact_f, 0.35);
        }
    }

    let bare_tri_skin = min(max(u.time_sweep.y * 0.72, 0.025), max(u.time_sweep.y, 0.025));
    let bare_prim_skin = min(max(u.time_sweep.y * 0.24, 0.0085), max(u.time_sweep.y, 0.0085));
    let alpha_1 = u.time_sweep.w;
    let frame_dt = u.origin_frame_dt.w;
    var col_state = CollideState(pos, vec3<f32>(0.0), vec3<f32>(0.0), 0u, contact_f);
    col_state = resolve_trimesh_bvh(substep_start_pos, col_state, bare_tri_skin, true);
    let after_bvh = col_state.pos;
    col_state = resolve_collider_primitives_swept(
        substep_start_pos,
        col_state,
        bare_prim_skin,
        true,
        alpha_1,
        alpha_1,
        frame_dt,
        0.0,
    );
    if any(col_state.pos != after_bvh) {
        col_state = resolve_trimesh_bvh(after_bvh, col_state, bare_tri_skin, true);
    }
    pos = col_state.pos;
    contact_f = col_state.hit_friction;

    v.pos_inv_mass = vec4<f32>(pos, inv_mass);
    v.prev_or_vel = vec4<f32>(substep_start_pos, contact_f);
    dst_verts[idx] = v;
}

var<workgroup> polish_tile_a: array<vec4<f32>, 324>;
var<workgroup> polish_tile_b: array<vec4<f32>, 324>;

fn provot_tile_accum(
    pos: vec3<f32>,
    nb: vec4<f32>,
    max_len: f32,
    weight: f32,
    corr_sum: ptr<function, vec3<f32>>,
    over_weight: ptr<function, f32>,
) {
    if nb.w < -0.5 {
        return;
    }
    let delta = nb.xyz - pos;
    let d = length(delta);
    if d <= max_len || d <= 1e-6 {
        return;
    }
    let share = select(0.5, 1.0, nb.w == 0.0);
    let strain_excess = max((d / max(max_len, 1e-5)) - 1.02, 0.0);
    let eff_w = weight * (1.0 + clamp(strain_excess * 28.0 + strain_excess * strain_excess * 480.0, 0.0, 32.0));
    *corr_sum = *corr_sum + (delta / d) * ((d - max_len) * share * eff_w);
    *over_weight = *over_weight + eff_w;
}

fn polish_tile_eval(
    self_v: vec4<f32>,
    nb_l: vec4<f32>,
    nb_r: vec4<f32>,
    nb_u: vec4<f32>,
    nb_d: vec4<f32>,
    max_dx: f32,
    max_dy: f32,
    aspect_wy: f32,
) -> vec4<f32> {
    if self_v.w <= 0.0 {
        return self_v;
    }
    let pos = self_v.xyz;
    var corr_sum = vec3<f32>(0.0);
    var over_weight = 0.0;
    provot_tile_accum(pos, nb_l, max_dx, 1.0, &corr_sum, &over_weight);
    provot_tile_accum(pos, nb_r, max_dx, 1.0, &corr_sum, &over_weight);
    provot_tile_accum(pos, nb_u, max_dy, aspect_wy, &corr_sum, &over_weight);
    provot_tile_accum(pos, nb_d, max_dy, aspect_wy, &corr_sum, &over_weight);
    if over_weight > 0.0 {
        var step = corr_sum * (0.96 / over_weight);
        let step_len = length(step);
        if self_v.w > 1.5 && step_len > 0.0014 {
            step = step * (0.0014 / step_len);
        }
        return vec4<f32>(pos + step, self_v.w);
    }
    return self_v;
}

// Shared-memory 5-iteration fused Provot polish (`8x8` output tile with `5`-vertex halo = `18x18`
// workgroup tile in 10.1 KiB SRAM), collapsing 20 global storage-buffer dispatches into 4 exact passes.
@compute @workgroup_size(8, 8, 1)
fn cs_polish_edges(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let cols = i32(u.grid_counts.x);
    let rows = i32(u.grid_counts.y);
    let base_c = i32(wg_id.x) * 8;
    let base_r = i32(wg_id.y) * 8;
    let flat_tid = lid.y * 8u + lid.x;

    let max_dx = u.rest_stiff_damp.x * 1.01;
    let max_dy = u.rest_stiff_damp.y * 1.01;
    let aspect_wy = clamp((max_dx / max(max_dy, 1e-4)) * 1.015, 0.7, 1.6);

    for (var slot: u32 = flat_tid; slot < 324u; slot = slot + 64u) {
        let lx = i32(slot % 18u);
        let ly = i32(slot / 18u);
        let gc = base_c - 5 + lx;
        let gr = base_r - 5 + ly;
        if gc >= 0 && gc < cols && gr >= 0 && gr < rows {
            let sv = src_verts[u32(gr * cols + gc)];
            let code = select(
                select(1.0, 2.0, sv.prev_or_vel.w > 0.0),
                0.0,
                sv.pos_inv_mass.w <= 0.0,
            );
            polish_tile_a[slot] = vec4<f32>(sv.pos_inv_mass.xyz, code);
        } else {
            polish_tile_a[slot] = vec4<f32>(0.0, 0.0, 0.0, -1.0);
        }
    }
    workgroupBarrier();

    for (var slot: u32 = flat_tid; slot < 324u; slot = slot + 64u) {
        let lx = i32(slot % 18u);
        let ly = i32(slot / 18u);
        if lx >= 1 && lx < 17 && ly >= 1 && ly < 17 {
            polish_tile_b[slot] = polish_tile_eval(
                polish_tile_a[slot],
                polish_tile_a[slot - 1u],
                polish_tile_a[slot + 1u],
                polish_tile_a[slot - 18u],
                polish_tile_a[slot + 18u],
                max_dx,
                max_dy,
                aspect_wy,
            );
        }
    }
    workgroupBarrier();

    for (var slot: u32 = flat_tid; slot < 324u; slot = slot + 64u) {
        let lx = i32(slot % 18u);
        let ly = i32(slot / 18u);
        if lx >= 2 && lx < 16 && ly >= 2 && ly < 16 {
            polish_tile_a[slot] = polish_tile_eval(
                polish_tile_b[slot],
                polish_tile_b[slot - 1u],
                polish_tile_b[slot + 1u],
                polish_tile_b[slot - 18u],
                polish_tile_b[slot + 18u],
                max_dx,
                max_dy,
                aspect_wy,
            );
        }
    }
    workgroupBarrier();

    for (var slot: u32 = flat_tid; slot < 324u; slot = slot + 64u) {
        let lx = i32(slot % 18u);
        let ly = i32(slot / 18u);
        if lx >= 3 && lx < 15 && ly >= 3 && ly < 15 {
            polish_tile_b[slot] = polish_tile_eval(
                polish_tile_a[slot],
                polish_tile_a[slot - 1u],
                polish_tile_a[slot + 1u],
                polish_tile_a[slot - 18u],
                polish_tile_a[slot + 18u],
                max_dx,
                max_dy,
                aspect_wy,
            );
        }
    }
    workgroupBarrier();

    for (var slot: u32 = flat_tid; slot < 324u; slot = slot + 64u) {
        let lx = i32(slot % 18u);
        let ly = i32(slot / 18u);
        if lx >= 4 && lx < 14 && ly >= 4 && ly < 14 {
            polish_tile_a[slot] = polish_tile_eval(
                polish_tile_b[slot],
                polish_tile_b[slot - 1u],
                polish_tile_b[slot + 1u],
                polish_tile_b[slot - 18u],
                polish_tile_b[slot + 18u],
                max_dx,
                max_dy,
                aspect_wy,
            );
        }
    }
    workgroupBarrier();

    let out_c = base_c + i32(lid.x);
    let out_r = base_r + i32(lid.y);
    if out_c < cols && out_r < rows {
        let out_slot = (lid.y + 5u) * 18u + (lid.x + 5u);
        let final_v = polish_tile_eval(
            polish_tile_a[out_slot],
            polish_tile_a[out_slot - 1u],
            polish_tile_a[out_slot + 1u],
            polish_tile_a[out_slot - 18u],
            polish_tile_a[out_slot + 18u],
            max_dx,
            max_dy,
            aspect_wy,
        );
        let g_idx = u32(out_r * cols + out_c);
        var out_vert = src_verts[g_idx];
        if out_vert.pos_inv_mass.w > 0.0 {
            let total_delta = final_v.xyz - out_vert.pos_inv_mass.xyz;
            out_vert.pos_inv_mass = vec4<f32>(final_v.xyz, out_vert.pos_inv_mass.w);
            out_vert.prev_or_vel = vec4<f32>(
                out_vert.prev_or_vel.xyz + total_delta,
                out_vert.prev_or_vel.w,
            );
        }
        dst_verts[g_idx] = out_vert;
    }
}

fn recover_raw_pbd_vel(vert: ClothVertex, inv_sub_dt: f32) -> vec3<f32> {
    if vert.pos_inv_mass.w <= 0.0 {
        return vec3<f32>(0.0);
    }
    return ((vert.pos_inv_mass.xyz - vert.prev_or_vel.xyz) * inv_sub_dt) * 0.68;
}

// Final substep pass (B -> A): PBD velocity recovery + momentum-conserving XSPH viscosity + smooth vertex normals.
@compute @workgroup_size(64)
fn cs_finalize_normals(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let count = u.grid_counts.z;
    if idx >= count {
        return;
    }

    let cols = i32(u.grid_counts.x);
    let rows = i32(u.grid_counts.y);
    let c = i32(idx) % cols;
    let r = i32(idx) / cols;

    var v = src_verts[idx];
    let p = v.pos_inv_mass.xyz;
    let inv_sub_dt = 1.0 / max(u.gravity_dt.w, 1e-5);

    let has_l = c > 0;
    let has_r = (c + 1) < cols;
    let has_u = r > 0;
    let has_d = (r + 1) < rows;

    var e_l = vec3<f32>(0.0);
    var e_r = vec3<f32>(0.0);
    var e_u = vec3<f32>(0.0);
    var e_d = vec3<f32>(0.0);
    var nb_vel_sum = vec3<f32>(0.0);
    var nb_count = 0.0;

    if has_l {
        let nb = src_verts[u32(r * cols + (c - 1))];
        e_l = nb.pos_inv_mass.xyz - p;
        nb_vel_sum += recover_raw_pbd_vel(nb, inv_sub_dt);
        nb_count += 1.0;
    }
    if has_r {
        let nb = src_verts[u32(r * cols + (c + 1))];
        e_r = nb.pos_inv_mass.xyz - p;
        nb_vel_sum += recover_raw_pbd_vel(nb, inv_sub_dt);
        nb_count += 1.0;
    }
    if has_u {
        let nb = src_verts[u32((r - 1) * cols + c)];
        e_u = nb.pos_inv_mass.xyz - p;
        nb_vel_sum += recover_raw_pbd_vel(nb, inv_sub_dt);
        nb_count += 1.0;
    }
    if has_d {
        let nb = src_verts[u32((r + 1) * cols + c)];
        e_d = nb.pos_inv_mass.xyz - p;
        nb_vel_sum += recover_raw_pbd_vel(nb, inv_sub_dt);
        nb_count += 1.0;
    }

    if v.pos_inv_mass.w > 0.0 {
        let contact_friction = v.prev_or_vel.w;
        var raw_vel = recover_raw_pbd_vel(v, inv_sub_dt);
        if nb_count > 0.0 {
            raw_vel = mix(raw_vel, nb_vel_sum / nb_count, 0.32);
        }
        if contact_friction > 0.0 {
            raw_vel = raw_vel * clamp(1.0 - contact_friction * 0.18, 0.65, 0.98);
        }
        let vel = clamp(raw_vel, vec3<f32>(-15.0), vec3<f32>(15.0));
        v.prev_or_vel = vec4<f32>(vel, 0.0);
    } else {
        v.prev_or_vel = vec4<f32>(0.0);
    }

    var n_sum = vec3<f32>(0.0);
    if has_r && has_u { n_sum += cross(e_r, e_u); }
    if has_u && has_l { n_sum += cross(e_u, e_l); }
    if has_l && has_d { n_sum += cross(e_l, e_d); }
    if has_d && has_r { n_sum += cross(e_d, e_r); }

    let len2 = dot(n_sum, n_sum);
    let unit_n = select(vec3<f32>(0.0, 0.0, 1.0), n_sum * inverseSqrt(max(len2, 1e-12)), len2 > 1e-12);
    v.normal_u = vec4<f32>(unit_n, v.normal_u.w);
    dst_verts[idx] = v;
}
"#;

const CLOTH_RENDER_WGSL: &str = r#"
const PI: f32 = 3.14159265359;

struct ClothDrawUniforms {
    view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    sun_dir_diffuse: vec4<f32>,
    sun_color_spec: vec4<f32>,
    ambient_rim: vec4<f32>,
    albedo_metallic: vec4<f32>,
    mat_fog: vec4<f32>,
    fog_color: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: ClothDrawUniforms;

struct VertIn {
    @location(0) pos_inv_mass: vec4<f32>,
    @location(1) prev_or_vel: vec4<f32>,
    @location(2) normal_u: vec4<f32>,
    @location(3) color_v: vec4<f32>,
};

struct VertOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color: vec3<f32>,
};

@vertex
fn vs_main(v: VertIn) -> VertOut {
    let world_pos = v.pos_inv_mass.xyz;
    var out: VertOut;
    out.clip_pos = u.view_proj * vec4<f32>(world_pos, 1.0);
    out.world_pos = world_pos;
    out.world_normal = v.normal_u.xyz;
    out.uv = vec2<f32>(v.normal_u.w, v.color_v.w);
    out.color = v.color_v.rgb;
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

@fragment
fn fs_main(in: VertOut, @builtin(front_facing) front_facing: bool) -> @location(0) vec4<f32> {
    let raw_n = normalize(select(vec3<f32>(0.0, 0.0, 1.0), in.world_normal, dot(in.world_normal, in.world_normal) > 1e-8));
    let n = select(-raw_n, raw_n, front_facing);
    let v = normalize(u.camera_pos.xyz - in.world_pos);
    let l = normalize(u.sun_dir_diffuse.xyz);
    let h = normalize(v + l);

    let ndotv = max(dot(n, v), 1e-4);
    let ndotl = max(dot(n, l), 0.0);
    let ndoth = max(dot(n, h), 0.0);
    let vdoth = max(dot(v, h), 0.0);

    // Subtle procedural fabric weave modulation from grid UV.
    let weave = 0.96 + 0.04 * sin(in.uv.x * 96.0) * sin(in.uv.y * 96.0);
    let albedo = u.albedo_metallic.rgb * in.color * weave;
    let metallic = clamp(u.albedo_metallic.w, 0.0, 1.0);
    let roughness = clamp(u.mat_fog.x, 0.04, 1.0);
    let f0 = mix(vec3<f32>(0.045), albedo, metallic);

    let alpha = max(roughness * roughness, 0.002);
    let d = d_ggx(ndoth, alpha);
    let g = g_smith(ndotv, ndotl, roughness);
    let f = f_schlick(vdoth, f0);
    let spec = (d * g * f) / max(4.0 * ndotv * ndotl, 1e-4) * u.sun_color_spec.w;
    let kd = (vec3<f32>(1.0) - f) * (1.0 - metallic);

    let key_radiance = u.sun_color_spec.rgb * (u.sun_dir_diffuse.w * 2.2);
    let direct = (kd * albedo / PI + spec) * key_radiance * ndotl;

    let hemi_t = n.y * 0.5 + 0.5;
    let ambient = albedo * u.ambient_rim.rgb * mix(0.55, 1.15, hemi_t);
    let sheen = pow(1.0 - ndotv, 3.0) * u.ambient_rim.w * mix(albedo, vec3<f32>(0.78, 0.88, 1.0), 0.45);

    var color = ambient + direct + sheen;
    // Smooth studio highlight rolloff into LDR targets.
    color = color / (vec3<f32>(1.0) + color * 0.35);

    if u.mat_fog.z > 1e-4 {
        let dist = length(in.world_pos - u.camera_pos.xyz);
        let fog_t = clamp((dist - u.mat_fog.y) / u.mat_fog.z, 0.0, 1.0);
        color = mix(color, u.fog_color.rgb, fog_t);
    }

    return vec4<f32>(color, 1.0);
}
"#;

/// Zero-copy GPU Position-Based Dynamics (PBD) cloth simulator and double-sided Cook-Torrance GGX
/// 3D renderer.
///
/// Ping-pongs two `STORAGE | VERTEX` [`wgpu::Buffer`]s across `@workgroup_size(64)` compute passes
/// per substep (ending in `buffers[0]` with zero extra storage buffers):
/// 1. **External force prediction (`A -> B`)**: integrates gravity and clamped sinusoidal wind
///    waves while storing the substep start position in `prev_or_vel.xyz`.
/// 2. **4× Jacobi PBD distance-constraint, Provot tether & swept CCD projections
///    (`B -> A -> B -> A -> B`)**: solves 12-neighbor structural (`±1`), shear (`±1, ±1`), and
///    bend (`±2`) inextensibility constraints, enforces hard Provot anchor tether envelopes, and
///    projects continuous swept [`PhysicsWorld`] rigid-body primitives and `O(log N)` concave
///    `TriMesh` BVH surfaces.
/// 3. **Velocity recovery & smooth normal reconstruction (`B -> A`)**: recovers damped PBD
///    velocities, computes area-weighted unit vertex normals from 4 adjacent grid neighbors, and
///    writes the render-ready mesh back to buffer `A`.
///
/// [`Self::draw`] binds buffer `A` directly as `VertexStepMode::Vertex` with a triangle-grid index
/// buffer (`cull_mode: None` with `select(-n, n, front_facing)` two-sided normal flip) — rendering
/// billowing 3D cloth into any [`crate::OffscreenTarget`] with zero CPU readback.
#[derive(Debug)]
pub struct GpuSpringCloth {
    buffers: [wgpu::Buffer; 2],
    index_buf: wgpu::Buffer,
    sim_uniform_buf: wgpu::Buffer,
    sim_uniform_stride: u64,
    sim_slot_cursor: AtomicU32,
    sim_bgl: wgpu::BindGroupLayout,
    bg_a_to_b: wgpu::BindGroup,
    bg_b_to_a: wgpu::BindGroup,
    colliders: GpuColliderState,
    predict_pipeline: wgpu::ComputePipeline,
    project_pipeline: wgpu::ComputePipeline,
    relax_pipeline: wgpu::ComputePipeline,
    polish_pipeline: wgpu::ComputePipeline,
    finalize_pipeline: wgpu::ComputePipeline,
    draw_uniform_buf: wgpu::Buffer,
    draw_uniform_stride: u64,
    draw_slot_cursor: AtomicU32,
    draw_bg: wgpu::BindGroup,
    render_pipeline: wgpu::RenderPipeline,
    cols: u32,
    rows: u32,
    vertex_count: u32,
    index_count: u32,
    width: f32,
    height: f32,
    seed_origin: Vec3,
    rest_dx: f32,
    rest_dy: f32,
    pins: ClothPins,
    params: ClothParams,
}

impl GpuSpringCloth {
    /// Allocates a `(cols × rows)` zero-copy GPU mass-spring cloth sheet of world dimensions
    /// `size` (`x` = width, `y` = height) for `formats`.
    ///
    /// Returns `None` gracefully when `!supports_compute(device)`, when `cols < 2` or `rows < 2`,
    /// or when the requested grid exceeds `device.limits()`.
    pub fn try_new(
        device: &wgpu::Device,
        formats: TargetFormats,
        cols: u32,
        rows: u32,
        size: Vec2,
        pins: ClothPins,
        params: ClothParams,
    ) -> Option<Self> {
        if !supports_compute(device) || cols < 2 || rows < 2 {
            return None;
        }
        let limits = device.limits();
        if limits.max_compute_invocations_per_workgroup < CLOTH_WORKGROUP_SIZE
            || limits.max_compute_workgroup_storage_size < 10_368
        {
            return None;
        }

        let vertex_count_u64 = u64::from(cols) * u64::from(rows);
        let vert_stride = std::mem::size_of::<GpuClothVertex>() as u64;
        let max_by_storage = limits.max_storage_buffer_binding_size / vert_stride;
        let max_by_buffer = limits.max_buffer_size / vert_stride;
        let max_by_dispatch = u64::from(limits.max_compute_workgroups_per_dimension)
            * u64::from(CLOTH_WORKGROUP_SIZE);
        if vertex_count_u64 > max_by_storage
            || vertex_count_u64 > max_by_buffer
            || vertex_count_u64 > max_by_dispatch
            || vertex_count_u64 > u64::from(u32::MAX)
        {
            return None;
        }
        let vertex_count = vertex_count_u64 as u32;

        let width = size.x.abs().max(0.05);
        let height = size.y.abs().max(0.05);
        let rest_dx = width / ((cols - 1) as f32);
        let rest_dy = height / ((rows - 1) as f32);

        let seed_origin = params.origin;
        let initial_verts =
            build_initial_cloth_vertices(cols, rows, width, height, seed_origin, pins);
        let indices = build_cloth_grid_indices(cols, rows);
        let index_count = indices.len() as u32;

        let buf_usage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::VERTEX
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC;
        let buf_a = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-compute-cloth-vb-a"),
            contents: bytemuck::cast_slice(&initial_verts),
            usage: buf_usage,
        });
        let buf_b = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-compute-cloth-vb-b"),
            contents: bytemuck::cast_slice(&initial_verts),
            usage: buf_usage,
        });
        let index_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-compute-cloth-ib"),
            contents: bytemuck::cast_slice(&indices),
            usage: wgpu::BufferUsages::INDEX,
        });

        let sim_struct_size = std::mem::size_of::<ClothSimUniforms>();
        let sim_uniform_stride = uniform_ring_stride(device, sim_struct_size);
        let sim_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-compute-cloth-sim-uniforms"),
            size: sim_uniform_stride * u64::from(UNIFORM_RING_SLOTS),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let colliders = GpuColliderState::new(device);

        let sim_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-compute-cloth-sim-bgl"),
            entries: &[
                dynamic_uniform_entry(0, wgpu::ShaderStages::COMPUTE, sim_struct_size),
                storage_entry(
                    1,
                    wgpu::ShaderStages::COMPUTE,
                    true,
                    std::mem::size_of::<GpuClothVertex>(),
                ),
                storage_entry(
                    2,
                    wgpu::ShaderStages::COMPUTE,
                    false,
                    std::mem::size_of::<GpuClothVertex>(),
                ),
                storage_entry(
                    3,
                    wgpu::ShaderStages::COMPUTE,
                    true,
                    std::mem::size_of::<GpuBvhNode>(),
                ),
                storage_entry(
                    4,
                    wgpu::ShaderStages::COMPUTE,
                    true,
                    std::mem::size_of::<GpuBvhTri>(),
                ),
                static_uniform_entry(
                    5,
                    wgpu::ShaderStages::COMPUTE,
                    std::mem::size_of::<GpuPrimitiveBank>(),
                ),
            ],
        });
        let bg_a_to_b = Self::build_sim_bind_group(
            device,
            "relic-compute-cloth-bg-ab",
            &sim_bgl,
            (&sim_uniform_buf, sim_struct_size),
            (&buf_a, &buf_b),
            &colliders,
        );
        let bg_b_to_a = Self::build_sim_bind_group(
            device,
            "relic-compute-cloth-bg-ba",
            &sim_bgl,
            (&sim_uniform_buf, sim_struct_size),
            (&buf_b, &buf_a),
            &colliders,
        );

        let cloth_wgsl = format!(
            "{COLLIDER_COMMON_STRUCTS_WGSL}\n{CLOTH_COMPUTE_BINDINGS_WGSL}\n{COLLIDER_COMMON_FUNCS_WGSL}\n{CLOTH_COMPUTE_BODY_WGSL}"
        );
        let compute_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-compute-cloth-cs"),
            source: wgpu::ShaderSource::Wgsl(cloth_wgsl.into()),
        });
        let compute_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-compute-cloth-cs-pl"),
            bind_group_layouts: &[Some(&sim_bgl)],
            immediate_size: 0,
        });
        let predict_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("relic-compute-cloth-predict"),
            layout: Some(&compute_pl),
            module: &compute_shader,
            entry_point: Some("cs_predict"),
            compilation_options: Default::default(),
            cache: None,
        });
        let project_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("relic-compute-cloth-project"),
            layout: Some(&compute_pl),
            module: &compute_shader,
            entry_point: Some("cs_project"),
            compilation_options: Default::default(),
            cache: None,
        });
        let relax_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("relic-compute-cloth-relax"),
            layout: Some(&compute_pl),
            module: &compute_shader,
            entry_point: Some("cs_relax_edges"),
            compilation_options: Default::default(),
            cache: None,
        });
        let polish_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("relic-compute-cloth-polish"),
            layout: Some(&compute_pl),
            module: &compute_shader,
            entry_point: Some("cs_polish_edges"),
            compilation_options: Default::default(),
            cache: None,
        });
        let finalize_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("relic-compute-cloth-finalize"),
            layout: Some(&compute_pl),
            module: &compute_shader,
            entry_point: Some("cs_finalize_normals"),
            compilation_options: Default::default(),
            cache: None,
        });

        let draw_struct_size = std::mem::size_of::<ClothDrawUniforms>();
        let draw_uniform_stride = uniform_ring_stride(device, draw_struct_size);
        let draw_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-compute-cloth-draw-uniforms"),
            size: draw_uniform_stride * u64::from(UNIFORM_RING_SLOTS),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let draw_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-compute-cloth-draw-bgl"),
            entries: &[dynamic_uniform_entry(
                0,
                wgpu::ShaderStages::VERTEX_FRAGMENT,
                draw_struct_size,
            )],
        });
        let draw_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-compute-cloth-draw-bg"),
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

        let render_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-compute-cloth-render-shader"),
            source: wgpu::ShaderSource::Wgsl(CLOTH_RENDER_WGSL.into()),
        });
        let render_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-compute-cloth-render-pl"),
            bind_group_layouts: &[Some(&draw_bgl)],
            immediate_size: 0,
        });
        let render_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("relic-compute-cloth-render-pipeline"),
            layout: Some(&render_pl),
            vertex: wgpu::VertexState {
                module: &render_shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<GpuClothVertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &CLOTH_VERTEX_ATTRS,
                })],
            },
            fragment: Some(wgpu::FragmentState {
                module: &render_shader,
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

        Some(Self {
            buffers: [buf_a, buf_b],
            index_buf,
            sim_uniform_buf,
            sim_uniform_stride,
            sim_slot_cursor: AtomicU32::new(0),
            sim_bgl,
            bg_a_to_b,
            bg_b_to_a,
            colliders,
            predict_pipeline,
            project_pipeline,
            relax_pipeline,
            polish_pipeline,
            finalize_pipeline,
            draw_uniform_buf,
            draw_uniform_stride,
            draw_slot_cursor: AtomicU32::new(0),
            draw_bg,
            render_pipeline,
            cols,
            rows,
            vertex_count,
            index_count,
            width,
            height,
            seed_origin,
            rest_dx,
            rest_dy,
            pins,
            params,
        })
    }

    /// Number of horizontal grid columns (`>= 2`).
    #[inline]
    pub fn cols(&self) -> u32 {
        self.cols
    }

    /// Number of vertical grid rows (`>= 2`).
    #[inline]
    pub fn rows(&self) -> u32 {
        self.rows
    }

    /// Total simulated vertex count (`cols * rows`).
    #[inline]
    pub fn vertex_count(&self) -> u32 {
        self.vertex_count
    }

    /// Total triangle index count (`(cols - 1) * (rows - 1) * 6`).
    #[inline]
    pub fn index_count(&self) -> u32 {
        self.index_count
    }

    /// Active [`ClothPins`] boundary constraint preset.
    #[inline]
    pub fn pins(&self) -> ClothPins {
        self.pins
    }

    /// Read-only view of [`ClothParams`].
    #[inline]
    pub fn params(&self) -> &ClothParams {
        &self.params
    }

    /// Mutable access to [`ClothParams`] for interactive wind, sphere-collider, or material tuning.
    #[inline]
    pub fn params_mut(&mut self) -> &mut ClothParams {
        &mut self.params
    }

    /// Zero-copy `STORAGE | VERTEX` buffer holding the latest simulated [`GpuClothVertex`] state.
    #[inline]
    pub fn current_vertex_buffer(&self) -> &wgpu::Buffer {
        &self.buffers[0]
    }

    fn build_sim_bind_group(
        device: &wgpu::Device,
        label: &str,
        sim_bgl: &wgpu::BindGroupLayout,
        (sim_uniform_buf, sim_struct_size): (&wgpu::Buffer, usize),
        (src, dst): (&wgpu::Buffer, &wgpu::Buffer),
        colliders: &GpuColliderState,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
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
                    resource: src.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: dst.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: colliders.bvh_nodes_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: colliders.bvh_tris_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: colliders.primitive_bank_buf.as_entire_binding(),
                },
            ],
        })
    }

    fn rebuild_sim_bind_groups(&mut self, device: &wgpu::Device) {
        let sim_struct_size = std::mem::size_of::<ClothSimUniforms>();
        self.bg_a_to_b = Self::build_sim_bind_group(
            device,
            "relic-compute-cloth-bg-ab",
            &self.sim_bgl,
            (&self.sim_uniform_buf, sim_struct_size),
            (&self.buffers[0], &self.buffers[1]),
            &self.colliders,
        );
        self.bg_b_to_a = Self::build_sim_bind_group(
            device,
            "relic-compute-cloth-bg-ba",
            &self.sim_bgl,
            (&self.sim_uniform_buf, sim_struct_size),
            (&self.buffers[1], &self.buffers[0]),
            &self.colliders,
        );
    }

    /// Builds and uploads a flat pre-order SAH `TriMesh` BVH from `mesh` in world space so cloth
    /// vertices drape smoothly over concave triangle geometry in `O(log N)`.
    pub fn set_collider_mesh(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mesh: &MeshData,
    ) {
        if self.colliders.set_collider_mesh(device, queue, mesh) {
            self.rebuild_sim_bind_groups(device);
        }
    }

    /// Uploads up to [`MAX_GPU_COLLIDER_PRIMITIVES`] (`128`) world-space primitive rigid bodies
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
            self.rebuild_sim_bind_groups(device);
        }
    }

    /// Synchronizes all `PhysicsShape::TriMesh` and primitive (`Sphere`, `Box`, `Capsule`) rigid
    /// bodies from `world`.
    ///
    /// `TriMesh` bodies are fingerprinted by `(Arc pointer, vertex/index counts, pose, scale,
    /// material)`: the unified world-space SAH BVH and compute bind groups are rebuilt **only**
    /// when a `TriMesh` changes, while moving primitive rigid bodies stream every frame via
    /// `queue.write_buffer` with zero allocations.
    pub fn sync_physics_world(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        world: &PhysicsWorld,
    ) {
        if self.colliders.sync_physics_world(device, queue, world) {
            self.rebuild_sim_bind_groups(device);
        }
    }

    /// Advances the cloth simulation by `dt` seconds at simulation clock `time`, automatically
    /// subdividing into framerate-independent `480 Hz` (`6..=16`) Position-Based Dynamics (PBD) +
    /// swept-collision substeps.
    pub fn step(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        dt: f32,
        time: f32,
    ) {
        let clamped_dt = dt.clamp(0.0, 0.1);
        let substeps = ((clamped_dt * 480.0).ceil() as u32).clamp(6, 16);
        self.step_substeps(queue, encoder, clamped_dt, time, substeps);
    }

    /// Advances the cloth simulation by `dt` seconds split across `substeps` (`1..=32`) PBD
    /// `@workgroup_size(64)` substeps (`cs_predict`, `4 × cs_project`, and `cs_finalize_normals`).
    pub fn step_substeps(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        dt: f32,
        time: f32,
        substeps: u32,
    ) {
        let clamped_dt = dt.clamp(0.0, 0.1);
        if clamped_dt <= 0.0 {
            return;
        }
        let n_sub = substeps.clamp(1, 32);
        let sub_dt = clamped_dt / (n_sub as f32);
        let (has_sphere, sphere) = match self.params.sphere_collider {
            Some((center, radius)) => (1_u32, [center.x, center.y, center.z, radius.max(0.0)]),
            None => (0_u32, [0.0; 4]),
        };
        let pins_code = cloth_pins_code(self.pins);

        let workgroups = self.vertex_count.div_ceil(CLOTH_WORKGROUP_SIZE);
        let polish_wg_x = self.cols.div_ceil(8);
        let polish_wg_y = self.rows.div_ceil(8);
        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("relic-compute-cloth-step"),
            timestamp_writes: None,
        });

        for s in 0..n_sub {
            let sub_time = time + (s as f32) * sub_dt;
            let alpha_0 = (s as f32) / (n_sub as f32);
            let alpha_1 = ((s + 1) as f32) / (n_sub as f32);
            let uniforms = ClothSimUniforms {
                grid_counts: [self.cols, self.rows, self.vertex_count, has_sphere],
                rest_stiff_damp: [
                    self.rest_dx,
                    self.rest_dy,
                    self.params.stiffness.max(0.0),
                    self.params.damping.max(0.0),
                ],
                gravity_dt: [
                    self.params.gravity.x,
                    self.params.gravity.y,
                    self.params.gravity.z,
                    sub_dt,
                ],
                wind_turb: [
                    self.params.wind.x,
                    self.params.wind.y,
                    self.params.wind.z,
                    self.params.wind_turbulence,
                ],
                sphere,
                time_sweep: [
                    sub_time,
                    self.params.collision_margin.max(0.002),
                    alpha_0,
                    alpha_1,
                ],
                origin_frame_dt: [
                    self.seed_origin.x,
                    self.seed_origin.y,
                    self.seed_origin.z,
                    clamped_dt,
                ],
                extent_pins: [self.width, self.height, pins_code, 0.0],
            };
            let dyn_offset = next_ring_offset(&self.sim_slot_cursor, self.sim_uniform_stride);
            queue.write_buffer(
                &self.sim_uniform_buf,
                u64::from(dyn_offset),
                bytemuck::bytes_of(&uniforms),
            );

            let project_pairs = 4;
            let relax_pairs = 6;
            // Each tiled `polish_pipeline` dispatch executes 5 Provot iterations in workgroup
            // SRAM, so 2 pairs (4 dispatches) = 20 exact Provot polish iterations (5x fewer dispatches).
            let polish_pairs = 2;

            // Pass 1 (A -> B): external wind + gravity prediction.
            cpass.set_pipeline(&self.predict_pipeline);
            cpass.set_bind_group(0, &self.bg_a_to_b, &[dyn_offset]);
            cpass.dispatch_workgroups(workgroups, 1, 1);

            // Jacobi PBD distance + stride-12 + swept CCD projections (B -> A -> ... -> B).
            cpass.set_pipeline(&self.project_pipeline);
            for _ in 0..project_pairs {
                cpass.set_bind_group(0, &self.bg_b_to_a, &[dyn_offset]);
                cpass.dispatch_workgroups(workgroups, 1, 1);
                cpass.set_bind_group(0, &self.bg_a_to_b, &[dyn_offset]);
                cpass.dispatch_workgroups(workgroups, 1, 1);
            }

            // Post-collision Provot structural strain-limiting passes (B -> A -> ... -> B).
            cpass.set_pipeline(&self.relax_pipeline);
            for _ in 0..relax_pairs {
                cpass.set_bind_group(0, &self.bg_b_to_a, &[dyn_offset]);
                cpass.dispatch_workgroups(workgroups, 1, 1);
                cpass.set_bind_group(0, &self.bg_a_to_b, &[dyn_offset]);
                cpass.dispatch_workgroups(workgroups, 1, 1);
            }

            // Fused 4-iteration shared-memory Provot polish passes (B -> A -> ... -> B).
            cpass.set_pipeline(&self.polish_pipeline);
            for _ in 0..polish_pairs {
                cpass.set_bind_group(0, &self.bg_b_to_a, &[dyn_offset]);
                cpass.dispatch_workgroups(polish_wg_x, polish_wg_y, 1);
                cpass.set_bind_group(0, &self.bg_a_to_b, &[dyn_offset]);
                cpass.dispatch_workgroups(polish_wg_x, polish_wg_y, 1);
            }

            // Pass 22 (B -> A): PBD velocity recovery + contact friction damping + smooth vertex normals.
            cpass.set_pipeline(&self.finalize_pipeline);
            cpass.set_bind_group(0, &self.bg_b_to_a, &[dyn_offset]);
            cpass.dispatch_workgroups(workgroups, 1, 1);
        }
    }

    /// Zero-copy double-sided Cook-Torrance GGX draw of the cloth mesh using [`Lighting::default`].
    pub fn draw(&self, queue: &wgpu::Queue, pass: &mut wgpu::RenderPass<'_>, camera: &Camera) {
        self.draw_with_lighting(queue, pass, camera, &Lighting::default());
    }

    /// Zero-copy double-sided Cook-Torrance GGX draw of the cloth mesh using custom [`Lighting`].
    pub fn draw_with_lighting(
        &self,
        queue: &wgpu::Queue,
        pass: &mut wgpu::RenderPass<'_>,
        camera: &Camera,
        lighting: &Lighting,
    ) {
        let sun = lighting.sun_dir.normalize_or(Vec3::Y);
        let fog_range = (lighting.fog_far - lighting.fog_near).max(0.0);
        let uniforms = ClothDrawUniforms {
            view_proj: camera.view_proj().to_cols_array_2d(),
            camera_pos: [camera.eye.x, camera.eye.y, camera.eye.z, 1.0],
            sun_dir_diffuse: [sun.x, sun.y, sun.z, lighting.diffuse.max(0.0)],
            sun_color_spec: [
                lighting.sun_color[0],
                lighting.sun_color[1],
                lighting.sun_color[2],
                lighting.specular.max(0.0),
            ],
            ambient_rim: [
                lighting.ambient_color[0] * lighting.ambient.max(0.0),
                lighting.ambient_color[1] * lighting.ambient.max(0.0),
                lighting.ambient_color[2] * lighting.ambient.max(0.0),
                lighting.rim_light.max(0.0),
            ],
            albedo_metallic: [
                self.params.albedo[0],
                self.params.albedo[1],
                self.params.albedo[2],
                self.params.metallic.clamp(0.0, 1.0),
            ],
            mat_fog: [
                self.params.roughness.clamp(0.04, 1.0),
                lighting.fog_near,
                fog_range,
                0.0,
            ],
            fog_color: [
                lighting.fog_color[0],
                lighting.fog_color[1],
                lighting.fog_color[2],
                1.0,
            ],
        };
        let dyn_offset = next_ring_offset(&self.draw_slot_cursor, self.draw_uniform_stride);
        queue.write_buffer(
            &self.draw_uniform_buf,
            u64::from(dyn_offset),
            bytemuck::bytes_of(&uniforms),
        );

        pass.set_pipeline(&self.render_pipeline);
        pass.set_bind_group(0, &self.draw_bg, &[dyn_offset]);
        pass.set_vertex_buffer(0, self.buffers[0].slice(..));
        pass.set_index_buffer(self.index_buf.slice(..), wgpu::IndexFormat::Uint32);
        pass.draw_indexed(0..self.index_count, 0, 0..1);
    }
}

fn build_initial_cloth_vertices(
    cols: u32,
    rows: u32,
    width: f32,
    height: f32,
    origin: Vec3,
    pins: ClothPins,
) -> Vec<GpuClothVertex> {
    let mut verts = Vec::with_capacity((cols * rows) as usize);
    // For LeftFlagpole, angle the banner 60 degrees forward from the flagpole at x = -0.5 * width
    // so every spring begins at its exact natural rest length, the sheet is visible face-on at
    // frame 0, and +X wind unfurls and billows the banner cleanly towards +X.
    let flag_cos = 0.5_f32;
    let flag_sin = 0.866_025_4_f32;
    let flag_normal = Vec3::new(flag_sin, 0.0, -flag_cos);

    for r in 0..rows {
        let v = (r as f32) / ((rows - 1) as f32);
        for c in 0..cols {
            let u = (c as f32) / ((cols - 1) as f32);
            let pinned = match pins {
                ClothPins::TopEdge => r == 0,
                ClothPins::TopCorners => r == 0 && (c == 0 || c + 1 == cols),
                ClothPins::LeftFlagpole => c == 0,
            };
            let inv_mass = if pinned { 0.0 } else { 1.0 };

            let (local_pos, normal) = match pins {
                ClothPins::LeftFlagpole => {
                    let x = -0.5 * width + u * width * flag_cos;
                    let y = (0.5 - v) * height;
                    let z = u * width * flag_sin;
                    (Vec3::new(x, y, z), flag_normal)
                }
                ClothPins::TopEdge | ClothPins::TopCorners => {
                    let x = (u - 0.5) * width;
                    let y = (0.5 - v) * height;
                    (Vec3::new(x, y, 0.0), Vec3::Z)
                }
            };
            let pos = local_pos + origin;

            // Subtle banner trim gradient near borders for rich visual depth.
            let border = (u.min(1.0 - u).min(v.min(1.0 - v)) * 14.0).clamp(0.0, 1.0);
            let tint = 0.88 + 0.12 * border;

            verts.push(GpuClothVertex {
                pos_inv_mass: [pos.x, pos.y, pos.z, inv_mass],
                prev_or_vel: [0.0, 0.0, 0.0, 0.0],
                normal_u: [normal.x, normal.y, normal.z, u],
                color_v: [tint, tint, tint, v],
            });
        }
    }
    verts
}

fn build_cloth_grid_indices(cols: u32, rows: u32) -> Vec<u32> {
    let quads = ((cols - 1) * (rows - 1)) as usize;
    let mut indices = Vec::with_capacity(quads * 6);
    for r in 0..(rows - 1) {
        for c in 0..(cols - 1) {
            let i00 = r * cols + c;
            let i10 = i00 + 1;
            let i01 = i00 + cols;
            let i11 = i01 + 1;
            indices.extend_from_slice(&[i00, i01, i10, i10, i01, i11]);
        }
    }
    indices
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc;

    use relic_core::{Mesh, PerspectiveCamera, Scene, SphereGeometry, StandardMaterial};

    use super::*;
    use crate::{GpuContext, OffscreenTarget, RenderError, Renderer};

    fn read_gpu_pod_slice<T: Pod>(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        src: &wgpu::Buffer,
        count: usize,
    ) -> Result<Vec<T>, RenderError> {
        let byte_len = (count * std::mem::size_of::<T>()) as u64;
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test-compute-readback"),
            size: byte_len,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(src, 0, &staging, 0, byte_len);
        queue.submit([enc.finish()]);

        let (tx, rx) = mpsc::channel();
        staging.map_async(wgpu::MapMode::Read, .., move |res| {
            let _ = tx.send(res);
        });
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| RenderError::Readback(e.to_string()))?;
        rx.recv()
            .map_err(|e| RenderError::Readback(e.to_string()))?
            .map_err(|e| RenderError::Readback(e.to_string()))?;

        let out = {
            let mapped = staging
                .get_mapped_range(..)
                .map_err(|e| RenderError::Readback(e.to_string()))?;
            bytemuck::cast_slice::<u8, T>(&mapped).to_vec()
        };
        staging.unmap();
        Ok(out)
    }

    #[test]
    fn compute_gpu_structs_are_16_byte_aligned_and_downlevel_falls_back_gracefully() {
        assert_eq!(std::mem::size_of::<GpuSimParticle>(), 48);
        assert_eq!(std::mem::size_of::<GpuSimParticle>() % 16, 0);
        assert_eq!(std::mem::size_of::<ParticleSimUniforms>(), 240);
        assert_eq!(std::mem::size_of::<ParticleSimUniforms>() % 16, 0);
        assert_eq!(std::mem::size_of::<ParticleDrawUniforms>(), 112);
        assert_eq!(std::mem::size_of::<ParticleDrawUniforms>() % 16, 0);

        assert_eq!(std::mem::size_of::<GpuClothVertex>(), 64);
        assert_eq!(std::mem::size_of::<GpuClothVertex>() % 16, 0);
        assert_eq!(std::mem::size_of::<ClothSimUniforms>(), 128);
        assert_eq!(std::mem::size_of::<ClothSimUniforms>() % 16, 0);
        assert_eq!(std::mem::size_of::<ClothDrawUniforms>(), 176);
        assert_eq!(std::mem::size_of::<ClothDrawUniforms>() % 16, 0);

        assert_eq!(std::mem::size_of::<GpuBvhNode>(), 32);
        assert_eq!(std::mem::size_of::<GpuBvhNode>() % 16, 0);
        assert_eq!(std::mem::align_of::<GpuBvhNode>(), 4);
        assert_eq!(std::mem::size_of::<GpuBvhTri>(), 64);
        assert_eq!(std::mem::size_of::<GpuBvhTri>() % 16, 0);
        assert_eq!(std::mem::align_of::<GpuBvhTri>(), 4);
        assert_eq!(std::mem::size_of::<GpuPrimitiveSlot>(), 80);
        assert_eq!(std::mem::size_of::<GpuPrimitiveSlot>() % 16, 0);
        assert_eq!(std::mem::align_of::<GpuPrimitiveSlot>(), 4);
        assert_eq!(
            std::mem::size_of::<GpuPrimitiveBank>(),
            48 + MAX_GPU_COLLIDER_PRIMITIVES * 80
        );
        assert_eq!(std::mem::size_of::<GpuPrimitiveBank>(), 10_288);
        assert_eq!(std::mem::size_of::<GpuPrimitiveBank>() % 16, 0);
        assert!(std::mem::size_of::<GpuPrimitiveBank>() <= 16_384);

        // Request an explicit WebGL2-style downlevel device with 0 storage buffers and verify
        // graceful None fallback with zero panics.
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let Ok(adapter) =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
        else {
            return;
        };
        let Ok((downlevel_device, _queue)) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("test-downlevel-no-compute"),
                required_features: wgpu::Features::empty(),
                required_limits:
                    wgpu::Limits::downlevel_webgl2_defaults().using_resolution(adapter.limits()),
                ..Default::default()
            }))
        else {
            return;
        };

        assert!(!supports_compute(&downlevel_device));
        assert!(
            GpuParticleSystem::try_new(
                &downlevel_device,
                TargetFormats::default(),
                1_024,
                GpuParticleParams::default(),
            )
            .is_none()
        );
        assert!(
            GpuSpringCloth::try_new(
                &downlevel_device,
                TargetFormats::default(),
                16,
                16,
                Vec2::new(2.0, 2.0),
                ClothPins::TopEdge,
                ClothParams::default(),
            )
            .is_none()
        );

        // Request an explicit `wgpu::Limits::downlevel_defaults()` device (4 storage buffers/stage,
        // 16 KiB max uniform buffer binding) and verify both compute systems + PhysicsWorld sync
        // compile and execute within the strict 4-storage-buffer + 16 KiB uniform budget.
        if let Ok((dl4_device, dl4_queue)) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("test-downlevel-4-storage-buffers"),
                required_features: wgpu::Features::empty(),
                required_limits:
                    wgpu::Limits::downlevel_defaults().using_resolution(adapter.limits()),
                ..Default::default()
            }))
        {
            assert_eq!(dl4_device.limits().max_storage_buffers_per_shader_stage, 4);
            assert!(supports_compute(&dl4_device));
            let err_scope = dl4_device.push_error_scope(wgpu::ErrorFilter::Validation);
            let mut world = PhysicsWorld::new();
            world.add_body(RigidBody::fixed(PhysicsShape::sphere(0.4)));
            let mut ps = GpuParticleSystem::try_new(
                &dl4_device,
                TargetFormats::default(),
                512,
                GpuParticleParams::default(),
            )
            .expect("GpuParticleSystem fits 4-storage-buffer downlevel limits");
            let mut cl = GpuSpringCloth::try_new(
                &dl4_device,
                TargetFormats::default(),
                16,
                16,
                Vec2::new(1.5, 1.5),
                ClothPins::TopEdge,
                ClothParams::default(),
            )
            .expect("GpuSpringCloth fits 4-storage-buffer downlevel limits");
            ps.sync_physics_world(&dl4_device, &dl4_queue, &world);
            cl.sync_physics_world(&dl4_device, &dl4_queue, &world);
            let mut enc = dl4_device.create_command_encoder(&Default::default());
            ps.step(&dl4_queue, &mut enc, 1.0 / 60.0, 0.0, None);
            cl.step(&dl4_queue, &mut enc, 1.0 / 60.0, 0.0);
            dl4_queue.submit([enc.finish()]);
            assert!(pollster::block_on(err_scope.pop()).is_none());
        }
    }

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

        // Step 10 compute frames on all 1,048,576 particles.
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

        // Render all 1,048,576 particles zero-copy in 1 instanced draw call.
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

        // Dynamic active-count scaling draws a small subset without reallocation.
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

        // 1. Analytic floor bounce: strong downward gravity over 30 frames must keep every single
        //    particle >= floor_y.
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

        // 2. 3D scene depth collision against a rendered sphere obstacle in a 4x MSAA Depth32Float
        //    OffscreenTarget (plus 1x Depth32Float verification).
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
                    Some((&camera, target.depth_view(), target.samples())),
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
    fn gpu_spring_cloth_flagpole_waves_rightward_over_sphere_collider() -> Result<(), RenderError> {
        let Ok(gpu) = GpuContext::headless_compute() else {
            return Ok(());
        };
        let error_scope = gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);

        let (w, h) = (256_u32, 192_u32);
        let formats = TargetFormats::default();
        let target = OffscreenTarget::new(&gpu.device, w, h, formats);

        let sphere_center = Vec3::new(0.25, -0.15, 0.55);
        let sphere_radius = 0.48_f32;
        let cloth_params = ClothParams::new()
            .with_gravity(Vec3::new(0.0, -3.5, 0.0))
            .with_wind(Vec3::new(11.0, 0.6, -1.5), 1.4)
            .with_springs(420.0, 2.6)
            .with_sphere_collider(Some((sphere_center, sphere_radius)))
            .with_material([0.90, 0.20, 0.24], 0.08, 0.38);

        let Some(mut cloth) = GpuSpringCloth::try_new(
            &gpu.device,
            formats,
            48,
            32,
            Vec2::new(2.4, 1.5),
            ClothPins::LeftFlagpole,
            cloth_params,
        ) else {
            return Ok(());
        };
        assert_eq!(cloth.cols(), 48);
        assert_eq!(cloth.rows(), 32);
        assert_eq!(cloth.vertex_count(), 48 * 32);

        let camera = PerspectiveCamera::new(0.75, target.aspect(), 0.1, 50.0)
            .look_at(Vec3::new(0.0, 0.0, 4.6), Vec3::ZERO);

        let measure_centroid_x = |rgba: &[u8]| -> (usize, f64) {
            let mut count = 0_usize;
            let mut weighted_x = 0.0_f64;
            let mut total_w = 0.0_f64;
            for (i, px) in rgba.as_chunks::<4>().0.iter().enumerate() {
                let lum = f64::from(px[0]) + f64::from(px[1]) + f64::from(px[2]);
                if lum > 30.0 {
                    let x = (i % (w as usize)) as f64;
                    weighted_x += x * lum;
                    total_w += lum;
                    count += 1;
                }
            }
            let mean_x = if total_w > 0.0 {
                weighted_x / total_w
            } else {
                0.0
            };
            (count, mean_x)
        };

        // Frame 0 zero-copy render & centroid measurement.
        let mut enc0 = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = target.begin(&mut enc0, wgpu::Color::BLACK);
            cloth.draw(&gpu.queue, &mut pass, &camera);
        }
        gpu.queue.submit([enc0.finish()]);
        let rgba0 = target.read_rgba(&gpu.device, &gpu.queue)?;
        let (lit0, centroid_x0) = measure_centroid_x(&rgba0);
        assert!(
            lit0 > 1_500,
            "frame 0 cloth banner must render visible lit triangles, got {lit0} pixels"
        );

        // Simulate 30 steps in +X wind draped over the 3D sphere collider.
        for step_i in 0..30_u32 {
            let mut step_enc = gpu.device.create_command_encoder(&Default::default());
            cloth.step(
                &gpu.queue,
                &mut step_enc,
                1.0 / 60.0,
                (step_i as f32) / 60.0,
            );
            gpu.queue.submit([step_enc.finish()]);
        }

        // Frame 30 zero-copy render & centroid measurement.
        let mut enc30 = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = target.begin(&mut enc30, wgpu::Color::BLACK);
            cloth.draw(&gpu.queue, &mut pass, &camera);
        }
        gpu.queue.submit([enc30.finish()]);
        let rgba30 = target.read_rgba(&gpu.device, &gpu.queue)?;
        let (lit30, centroid_x30) = measure_centroid_x(&rgba30);

        assert!(
            lit30 > 1_500,
            "frame 30 cloth banner must remain visibly lit, got {lit30} pixels"
        );
        assert!(
            centroid_x30 > centroid_x0 + 12.0,
            "lit cloth pixels must shift rightward (+X) under +X wind (frame0_x={centroid_x0:.2}, frame30_x={centroid_x30:.2})"
        );

        // Verify GPU vertex invariants: flagpole pins stayed locked, sphere collider repelled all
        // vertices outside sphere_radius, and reconstructed normals are finite unit vectors.
        let verts = read_gpu_pod_slice::<GpuClothVertex>(
            &gpu.device,
            &gpu.queue,
            cloth.current_vertex_buffer(),
            cloth.vertex_count() as usize,
        )?;
        for (idx, v) in verts.iter().enumerate() {
            let col = (idx as u32) % cloth.cols();
            let pos = v.position();
            let n = v.normal();
            assert!(
                pos.is_finite() && n.is_finite(),
                "vertex {idx} produced non-finite state: pos={pos:?}, n={n:?}"
            );
            assert!(
                (n.length() - 1.0).abs() < 1e-2,
                "vertex {idx} normal must be unit length, got {}",
                n.length()
            );
            if col == 0 {
                assert!(
                    v.inv_mass().abs() < 1e-6 && (pos.x + 1.2).abs() < 1e-5 && pos.z.abs() < 1e-5,
                    "flagpole column 0 vertex {idx} must stay pinned at (-1.2, y, 0.0), got {pos:?}"
                );
            } else {
                let dist_to_sphere = pos.distance(sphere_center);
                assert!(
                    dist_to_sphere >= sphere_radius - 1e-3,
                    "free cloth vertex {idx} penetrated sphere collider (dist={dist_to_sphere}, radius={sphere_radius})"
                );
            }
        }

        let validation_err = pollster::block_on(error_scope.pop());
        assert!(
            validation_err.is_none(),
            "expected zero WebGPU validation errors in cloth sim + render, got {validation_err:?}"
        );
        Ok(())
    }

    fn curled_basin_height_at(r: f32, flat_r: f32, outer_r: f32, floor_y: f32, rim_y: f32) -> f32 {
        if r <= flat_r {
            floor_y
        } else {
            let t = ((r - flat_r) / (outer_r - flat_r).max(1e-4)).clamp(0.0, 1.0);
            floor_y + (rim_y - floor_y) * t * t
        }
    }

    fn build_test_curled_basin_mesh(
        flat_r: f32,
        outer_r: f32,
        floor_y: f32,
        rim_y: f32,
        slices: u32,
    ) -> MeshData {
        use relic_core::Vertex;

        let n_slices = slices.clamp(8, 64);
        let rings = [
            0.0,
            flat_r,
            flat_r + (outer_r - flat_r) * 0.35,
            flat_r + (outer_r - flat_r) * 0.70,
            outer_r,
        ];
        let mut vertices = Vec::with_capacity(1 + 4 * n_slices as usize);
        let mut indices = Vec::with_capacity((n_slices * 21) as usize);

        vertices.push(Vertex::new(
            [0.0, floor_y, 0.0],
            [0.0, 1.0, 0.0],
            [0.5, 0.5],
        ));
        for &r in &rings[1..] {
            let y = curled_basin_height_at(r, flat_r, outer_r, floor_y, rim_y);
            for s in 0..n_slices {
                let theta = (s as f32 / n_slices as f32) * std::f32::consts::TAU;
                let (sin_t, cos_t) = theta.sin_cos();
                vertices.push(Vertex::new(
                    [r * cos_t, y, r * sin_t],
                    [0.0, 1.0, 0.0],
                    [0.5, 0.5],
                ));
            }
        }
        for s in 0..n_slices {
            let next = (s + 1) % n_slices;
            indices.extend_from_slice(&[0, 1 + next as u16, 1 + s as u16]);
        }
        for ring_idx in 0..3_u16 {
            let base_in = 1 + ring_idx * (n_slices as u16);
            let base_out = 1 + (ring_idx + 1) * (n_slices as u16);
            for s in 0..(n_slices as u16) {
                let next = (s + 1) % (n_slices as u16);
                let a = base_in + s;
                let b = base_in + next;
                let c = base_out + next;
                let d = base_out + s;
                indices.extend_from_slice(&[a, b, c, a, c, d]);
            }
        }
        MeshData::new(vertices, indices)
    }

    #[test]
    fn gpu_cloth_zero_wind_freefall_drapes_above_curled_trimesh_rotated_box_and_capsule()
    -> Result<(), RenderError> {
        let Ok(gpu) = GpuContext::headless_compute() else {
            return Ok(());
        };
        let error_scope = gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);

        let (flat_r, outer_r, floor_y, rim_y) = (1.80_f32, 4.20_f32, -1.75_f32, -0.25_f32);
        let basin = Arc::new(build_test_curled_basin_mesh(
            flat_r, outer_r, floor_y, rim_y, 32,
        ));

        let mut world = PhysicsWorld::new();
        world.add_body(
            RigidBody::fixed(PhysicsShape::trimesh(Arc::clone(&basin)))
                .with_friction(0.70)
                .with_restitution(0.15),
        );

        let box_pos = Vec3::new(-0.65, floor_y + 0.36, 1.15);
        let box_he = Vec3::new(0.42, 0.36, 0.34);
        let box_rot = safe_unit_quat(Quat::from_rotation_y(0.62) * Quat::from_rotation_z(0.14));
        world.add_body(
            RigidBody::fixed(PhysicsShape::box_shape(box_he))
                .with_position(box_pos)
                .with_rotation(box_rot)
                .with_friction(0.68),
        );

        let cap_pos = Vec3::new(-0.15, floor_y + 0.38, 2.05);
        let cap_radius = 0.28_f32;
        let cap_hh = 0.44_f32;
        let cap_rot = safe_unit_quat(
            Quat::from_rotation_z(std::f32::consts::FRAC_PI_2 * 0.85) * Quat::from_rotation_y(0.40),
        );
        world.add_body(
            RigidBody::fixed(PhysicsShape::capsule(cap_radius, cap_hh))
                .with_position(cap_pos)
                .with_rotation(cap_rot)
                .with_friction(0.62),
        );

        let skin = 0.035_f32;
        let cloth_params = ClothParams::new()
            .with_origin(Vec3::new(0.60, -0.55, 0.0))
            .with_gravity(Vec3::new(0.0, -9.81, 0.0))
            .with_wind(Vec3::ZERO, 0.0)
            .with_springs(400.0, 2.8)
            .with_collision_margin(skin);

        let Some(mut cloth) = GpuSpringCloth::try_new(
            &gpu.device,
            TargetFormats::default(),
            48,
            32,
            Vec2::new(4.2, 1.5),
            ClothPins::LeftFlagpole,
            cloth_params,
        ) else {
            return Ok(());
        };

        // Exercise direct mesh/body/clear API before switching to PhysicsWorld sync.
        cloth.set_collider_mesh(&gpu.device, &gpu.queue, &basin);
        cloth.set_collider_bodies(
            &gpu.device,
            &gpu.queue,
            &[GpuColliderBody::sphere(Vec3::new(0.0, 2.0, 0.0), 0.25)],
        );
        cloth.clear_colliders(&gpu.device, &gpu.queue);
        let gens_after_clear = cloth.colliders.bvh_upload_generations;

        // Step 180 frames (3.0s) under -9.81 gravity and 0.0 wind, syncing PhysicsWorld every frame.
        for frame in 0..180_u32 {
            cloth.sync_physics_world(&gpu.device, &gpu.queue, &world);
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            cloth.step(&gpu.queue, &mut enc, 1.0 / 60.0, (frame as f32) / 60.0);
            gpu.queue.submit([enc.finish()]);
        }

        // Unchanged TriMesh topology/pose must trigger exactly 1 BVH upload across all 180 frames.
        assert_eq!(
            cloth.colliders.bvh_upload_generations - gens_after_clear,
            1,
            "unchanged TriMesh bodies must not rebuild BVH or reallocate buffers across frames"
        );

        let verts = read_gpu_pod_slice::<GpuClothVertex>(
            &gpu.device,
            &gpu.queue,
            cloth.current_vertex_buffer(),
            cloth.vertex_count() as usize,
        )?;

        let mut elevated_ramp_vertices = 0_usize;
        let mut draped_on_bodies = 0_usize;

        for (idx, v) in verts.iter().enumerate() {
            let pos = v.position();
            assert!(pos.is_finite(), "vertex {idx} non-finite: {pos:?}");

            let r = pos.x.hypot(pos.z);
            let local_floor = curled_basin_height_at(r, flat_r, outer_r, floor_y, rim_y);
            assert!(
                pos.y >= local_floor + 0.005,
                "vertex {idx} clipped through curled TriMesh floor at r={r:.3}: y={:.4} < floor={local_floor:.4}",
                pos.y
            );
            if r > 2.35 && pos.y > floor_y + 0.08 {
                elevated_ramp_vertices += 1;
            }

            // Rotated Box OBB exterior check.
            let local_box = box_rot.conjugate() * (pos - box_pos);
            let box_signed_axes = local_box.abs() - box_he;
            let box_outside_margin = box_signed_axes
                .x
                .max(box_signed_axes.y)
                .max(box_signed_axes.z);
            assert!(
                box_outside_margin >= -5e-3,
                "vertex {idx} penetrated rotated Box OBB: local={local_box:?}, he={box_he:?}"
            );
            if box_outside_margin < 0.08 && pos.y > floor_y + 0.30 {
                draped_on_bodies += 1;
            }

            // Tilted +Y Capsule exterior check.
            let local_cap = cap_rot.conjugate() * (pos - cap_pos);
            let seg_pt = Vec3::new(0.0, local_cap.y.clamp(-cap_hh, cap_hh), 0.0);
            let cap_dist = local_cap.distance(seg_pt);
            assert!(
                cap_dist >= cap_radius - 5e-3,
                "vertex {idx} penetrated tilted Capsule: dist={cap_dist:.4} < radius={cap_radius:.4}"
            );
            if cap_dist < cap_radius + 0.08 && pos.y > floor_y + 0.30 {
                draped_on_bodies += 1;
            }
        }

        assert!(
            elevated_ramp_vertices >= 40,
            "outer cloth must rest on raised quadratic TriMesh ramp, got {elevated_ramp_vertices} vertices"
        );
        assert!(
            draped_on_bodies >= 10,
            "cloth must drape directly over rotated Box and Capsule bodies, got {draped_on_bodies} vertices"
        );

        let validation_err = pollster::block_on(error_scope.pop());
        assert!(
            validation_err.is_none(),
            "expected zero WebGPU validation errors in curled TriMesh cloth test, got {validation_err:?}"
        );
        Ok(())
    }

    #[test]
    fn dynamic_moving_cannonball_deflects_gpu_cloth_along_travel_direction_without_penetration()
    -> Result<(), RenderError> {
        let Ok(gpu) = GpuContext::headless_compute() else {
            return Ok(());
        };
        let error_scope = gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);

        let formats = TargetFormats::default();
        let params = ClothParams::new()
            .with_gravity(Vec3::new(0.0, -3.0, 0.0))
            .with_wind(Vec3::ZERO, 0.0)
            .with_springs(360.0, 2.4)
            .with_collision_margin(0.035);

        let (cols, rows) = (32_u32, 24_u32);
        let Some(mut cloth) = GpuSpringCloth::try_new(
            &gpu.device,
            formats,
            cols,
            rows,
            Vec2::new(2.0, 1.8),
            ClothPins::TopEdge,
            params,
        ) else {
            return Ok(());
        };
        let Some(mut control_cloth) = GpuSpringCloth::try_new(
            &gpu.device,
            formats,
            cols,
            rows,
            Vec2::new(2.0, 1.8),
            ClothPins::TopEdge,
            params,
        ) else {
            return Ok(());
        };

        let mut world = PhysicsWorld::new().with_gravity(Vec3::ZERO);
        let ball_radius = 0.42_f32;
        let ball_id = world.add_body(
            RigidBody::dynamic(PhysicsShape::sphere(ball_radius), 8.0)
                .with_position(Vec3::new(0.0, -0.15, -1.15))
                .with_velocity(Vec3::new(0.0, 0.0, 7.2))
                .with_damping(0.0, 0.0)
                .with_can_sleep(false),
        );

        let mut peak_center_z = 0.0_f32;

        for frame in 0..24_u32 {
            let dt = 1.0 / 60.0;
            let t = (frame as f32) * dt;
            let _ = world.step(dt);
            cloth.sync_physics_world(&gpu.device, &gpu.queue, &world);

            let mut enc = gpu.device.create_command_encoder(&Default::default());
            cloth.step(&gpu.queue, &mut enc, dt, t);
            control_cloth.step(&gpu.queue, &mut enc, dt, t);
            gpu.queue.submit([enc.finish()]);

            let Some(ball) = world.body(ball_id) else {
                continue;
            };
            let ball_pos = ball.position;
            let verts = read_gpu_pod_slice::<GpuClothVertex>(
                &gpu.device,
                &gpu.queue,
                cloth.current_vertex_buffer(),
                cloth.vertex_count() as usize,
            )?;
            for (idx, v) in verts.iter().enumerate() {
                if v.inv_mass() <= 0.0 {
                    continue;
                }
                let pos = v.position();
                let dist = pos.distance(ball_pos);
                assert!(
                    dist >= ball_radius - 1e-2,
                    "frame {frame}: dynamic cannonball at {ball_pos:?} penetrated cloth vertex {idx} at {pos:?} (dist={dist:.4} < r={ball_radius})"
                );
                let r = (idx as u32) / cols;
                let c = (idx as u32) % cols;
                if (12..=20).contains(&c) && (8..=18).contains(&r) {
                    peak_center_z = peak_center_z.max(pos.z);
                }
            }
        }

        let control_verts = read_gpu_pod_slice::<GpuClothVertex>(
            &gpu.device,
            &gpu.queue,
            control_cloth.current_vertex_buffer(),
            control_cloth.vertex_count() as usize,
        )?;
        let control_max_z = control_verts
            .iter()
            .map(|v| v.position().z)
            .fold(f32::NEG_INFINITY, f32::max);

        assert!(
            peak_center_z > 0.35 && peak_center_z > control_max_z + 0.30,
            "moving cannonball must deflect central cloth vertices forward along +Z (peak_z={peak_center_z:.3}, control_z={control_max_z:.3})"
        );

        let validation_err = pollster::block_on(error_scope.pop());
        assert!(
            validation_err.is_none(),
            "expected zero WebGPU validation errors in dynamic cannonball cloth test, got {validation_err:?}"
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

        // Drop 2,048 particles onto the raised outer ramp (`x = 3.72`, where `ramp_y ~= -0.49`,
        // over `1.25 m` above flat `floor_y = -1.75`) with `floor_y: None`.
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

    fn assert_cloth_structural_edges_and_bounds(
        verts: &[GpuClothVertex],
        cols: u32,
        rows: u32,
        rest_dx: f32,
        rest_dy: f32,
        max_stretch_ratio: f32,
        context: &str,
    ) {
        assert_eq!(verts.len(), (cols * rows) as usize);
        for (idx, v) in verts.iter().enumerate() {
            let p = v.position();
            assert!(
                p.is_finite() && p.abs().max_element() < 5.0,
                "{context}: vertex {idx} out of bounds or non-finite: {p:?}"
            );
        }
        let cols_usize = cols as usize;
        let rows_usize = rows as usize;
        for r in 0..rows_usize {
            for c in 0..cols_usize {
                let p = verts[r * cols_usize + c].position();
                if c + 1 < cols_usize {
                    let pr = verts[r * cols_usize + (c + 1)].position();
                    let d = p.distance(pr);
                    assert!(
                        d <= rest_dx * max_stretch_ratio,
                        "{context}: horizontal edge ({c},{r})->({},{r}) stretched to {d:.4} > {:.4} (rest_dx={rest_dx:.4})",
                        c + 1,
                        rest_dx * max_stretch_ratio
                    );
                }
                if r + 1 < rows_usize {
                    let pd = verts[(r + 1) * cols_usize + c].position();
                    let d = p.distance(pd);
                    assert!(
                        d <= rest_dy * max_stretch_ratio,
                        "{context}: vertical edge ({c},{r})->({c},{}) stretched to {d:.5} > {:.5} (rest_dy={rest_dy:.5}, p0={p:?}, p1={pd:?})",
                        r + 1,
                        rest_dy * max_stretch_ratio
                    );
                }
            }
        }
    }

    #[test]
    fn fast_cannonball_at_30_fps_deflects_pbd_cloth_without_tunneling_or_glitch_spikes()
    -> Result<(), RenderError> {
        let Ok(gpu) = GpuContext::headless_compute() else {
            return Ok(());
        };
        let error_scope = gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);

        let floor_y = -1.75_f32;
        let basin = Arc::new(build_test_curled_basin_mesh(3.05, 5.65, floor_y, -0.38, 24));
        let mut world = PhysicsWorld::new();
        world.add_body(
            RigidBody::fixed(PhysicsShape::trimesh(basin))
                .with_friction(0.68)
                .with_restitution(0.22),
        );
        world.add_body(
            RigidBody::fixed(PhysicsShape::box_shape(Vec3::new(12.0, 0.5, 12.0))).with_xyz(
                0.0,
                floor_y - 0.501,
                0.0,
            ),
        );

        let (cols, rows) = (48_u32, 32_u32);
        let size = Vec2::new(2.50, 1.46);
        let rest_dx = size.x / ((cols - 1) as f32);
        let rest_dy = size.y / ((rows - 1) as f32);
        let params = ClothParams::new()
            .with_gravity(Vec3::new(0.0, -9.81, 0.0))
            .with_wind(Vec3::ZERO, 0.0)
            .with_springs(420.0, 2.55)
            .with_collision_margin(0.035);

        let Some(mut cloth) = GpuSpringCloth::try_new(
            &gpu.device,
            TargetFormats::default(),
            cols,
            rows,
            size,
            ClothPins::LeftFlagpole,
            params,
        ) else {
            return Ok(());
        };
        let Some(mut control_cloth) = GpuSpringCloth::try_new(
            &gpu.device,
            TargetFormats::default(),
            cols,
            rows,
            size,
            ClothPins::LeftFlagpole,
            params,
        ) else {
            return Ok(());
        };

        // Fire a 0.27m dynamic cannonball at 21.5 m/s perpendicular to the initial 60-degree
        // LeftFlagpole sheet at 30 FPS (`dt = 1/30s`, `0.717m` jump per frame), placing the
        // initial distance at `2.5 * step_dist` so discrete end-of-frame positions straddle the
        // sheet at `±0.358m` (`> 0.27 + 0.035 = 0.305m`) and ONLY continuous swept CCD can hit!
        let dt = 1.0 / 30.0_f32;
        let speed = 21.5_f32;
        let flight_dir = Vec3::new(0.866_025_4, 0.0, -0.5);
        let impact_pt = Vec3::new(-0.625, 0.0, 1.082_531_7);
        let start_dist = 2.5 * speed * dt;
        let t_impact = start_dist / speed;
        let start_pos = impact_pt - flight_dir * start_dist;
        let launch_vel = flight_dir * speed - 0.5 * world.gravity * t_impact;

        world.add_body(
            RigidBody::dynamic(PhysicsShape::sphere(0.27), 5.2)
                .with_position(start_pos)
                .with_velocity(launch_vel)
                .with_damping(0.0, 0.0)
                .with_can_sleep(false),
        );

        let mut control_world = PhysicsWorld::new();
        control_world.add_body(
            RigidBody::fixed(PhysicsShape::box_shape(Vec3::new(0.1, 0.1, 0.1)))
                .with_xyz(0.0, -9.0, 0.0),
        );
        control_cloth.sync_physics_world(&gpu.device, &gpu.queue, &control_world);

        let mut peak_deflection = 0.0_f32;
        for frame in 0..30_u32 {
            let t = (frame as f32) * dt;
            let _ = world.step(dt);
            cloth.sync_physics_world(&gpu.device, &gpu.queue, &world);

            let mut enc = gpu.device.create_command_encoder(&Default::default());
            cloth.step(&gpu.queue, &mut enc, dt, t);
            control_cloth.step(&gpu.queue, &mut enc, dt, t);
            gpu.queue.submit([enc.finish()]);

            let verts = read_gpu_pod_slice::<GpuClothVertex>(
                &gpu.device,
                &gpu.queue,
                cloth.current_vertex_buffer(),
                cloth.vertex_count() as usize,
            )?;
            let ctrl_verts = read_gpu_pod_slice::<GpuClothVertex>(
                &gpu.device,
                &gpu.queue,
                control_cloth.current_vertex_buffer(),
                control_cloth.vertex_count() as usize,
            )?;

            assert_cloth_structural_edges_and_bounds(
                &verts,
                cols,
                rows,
                rest_dx,
                rest_dy,
                1.20,
                &format!("30fps cannonball frame {frame}"),
            );

            for (v, cv) in verts.iter().zip(ctrl_verts.iter()) {
                let defl = (v.position() - cv.position()).dot(flight_dir);
                peak_deflection = peak_deflection.max(defl);
            }
        }

        assert!(
            peak_deflection >= 0.22,
            "21.5 m/s cannonball at 30 FPS must deflect PBD cloth >= 0.22m without tunneling, got {peak_deflection:.4}m"
        );

        let validation_err = pollster::block_on(error_scope.pop());
        assert!(
            validation_err.is_none(),
            "expected zero WebGPU validation errors in 30 FPS swept cannonball cloth test, got {validation_err:?}"
        );
        Ok(())
    }

    #[test]
    fn masonry_blocks_dropped_on_settled_trimesh_floor_cloth_produce_zero_sandwich_spikes()
    -> Result<(), RenderError> {
        let Ok(gpu) = GpuContext::headless_compute() else {
            return Ok(());
        };
        let error_scope = gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);

        let floor_y = -1.75_f32;
        let basin = Arc::new(build_test_curled_basin_mesh(3.05, 5.65, floor_y, -0.38, 24));
        let mut world = PhysicsWorld::new();
        world.add_body(
            RigidBody::fixed(PhysicsShape::trimesh(basin))
                .with_friction(0.70)
                .with_restitution(0.15),
        );
        // Include Tier4Arena's buried 12x0.5x12 safety slab below the TriMesh floor.
        world.add_body(
            RigidBody::fixed(PhysicsShape::box_shape(Vec3::new(12.0, 0.5, 12.0)))
                .with_xyz(0.0, floor_y - 0.501, 0.0)
                .with_friction(0.75),
        );

        let (cols, rows) = (48_u32, 32_u32);
        let size = Vec2::new(2.50, 1.46);
        let rest_dx = size.x / ((cols - 1) as f32);
        let rest_dy = size.y / ((rows - 1) as f32);
        // Mount flagpole with bottom pin just above the floor (`origin.y = floor_y + 0.78`, so
        // `pin_y` spans `floor_y + 0.05 .. floor_y + 1.51`) so 1.8m of the 2.5m banner settles
        // flat across the TriMesh floor before heavy masonry blocks drop onto it.
        let params = ClothParams::new()
            .with_origin(Vec3::new(0.45, floor_y + 0.78, 0.0))
            .with_gravity(Vec3::new(0.0, -9.81, 0.0))
            .with_wind(Vec3::ZERO, 0.0)
            .with_springs(420.0, 2.8)
            .with_collision_margin(0.035);

        let Some(mut cloth) = GpuSpringCloth::try_new(
            &gpu.device,
            TargetFormats::default(),
            cols,
            rows,
            size,
            ClothPins::LeftFlagpole,
            params,
        ) else {
            return Ok(());
        };

        let dt = 1.0 / 60.0_f32;
        // 1. Settle cloth onto the TriMesh floor for 60 frames with 0 wind.
        for frame in 0..60_u32 {
            cloth.sync_physics_world(&gpu.device, &gpu.queue, &world);
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            cloth.step(&gpu.queue, &mut enc, dt, (frame as f32) * dt);
            gpu.queue.submit([enc.finish()]);
        }

        // 2. Drop heavy masonry Box blocks directly onto the settled cloth resting on the floor.
        for (pos, he, rot) in [
            (
                Vec3::new(-0.15, floor_y + 0.62, 0.65),
                Vec3::new(0.52, 0.10, 0.22),
                Quat::from_rotation_y(0.25),
            ),
            (
                Vec3::new(0.25, floor_y + 0.95, 1.05),
                Vec3::new(0.38, 0.12, 0.24),
                Quat::from_rotation_y(-0.48),
            ),
            (
                Vec3::new(0.05, floor_y + 1.32, 0.85),
                Vec3::new(0.22, 0.18, 0.22),
                Quat::from_rotation_y(0.75),
            ),
        ] {
            world.add_body(
                RigidBody::dynamic(PhysicsShape::box_shape(he), 4.8)
                    .with_position(pos)
                    .with_rotation(rot)
                    .with_friction(0.74)
                    .with_restitution(0.08),
            );
        }

        for frame in 0..180_u32 {
            let t = ((60 + frame) as f32) * dt;
            let _ = world.step(dt);
            cloth.sync_physics_world(&gpu.device, &gpu.queue, &world);
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            cloth.step(&gpu.queue, &mut enc, dt, t);
            gpu.queue.submit([enc.finish()]);
        }

        let verts = read_gpu_pod_slice::<GpuClothVertex>(
            &gpu.device,
            &gpu.queue,
            cloth.current_vertex_buffer(),
            cloth.vertex_count() as usize,
        )?;
        assert_cloth_structural_edges_and_bounds(
            &verts,
            cols,
            rows,
            rest_dx,
            rest_dy,
            1.20,
            "180-frame masonry blocks on TriMesh floor cloth",
        );
        for (idx, v) in verts.iter().enumerate() {
            let pos = v.position();
            assert!(
                pos.y >= floor_y - 0.01,
                "vertex {idx} pushed below TriMesh floor ({floor_y}) under masonry blocks: y={:.4}",
                pos.y
            );
        }

        // 3. Also verify pure Box-on-Box anti-pinch (zero TriMesh!) when heavy dynamic Box blocks
        //    drop onto cloth resting on a static floor Box slab.
        let mut box_world = PhysicsWorld::new();
        box_world.add_body(
            RigidBody::fixed(PhysicsShape::box_shape(Vec3::new(6.0, 0.5, 6.0)))
                .with_xyz(0.0, floor_y - 0.5, 0.0)
                .with_friction(0.72),
        );
        let Some(mut box_cloth) = GpuSpringCloth::try_new(
            &gpu.device,
            TargetFormats::default(),
            cols,
            rows,
            size,
            ClothPins::LeftFlagpole,
            params,
        ) else {
            return Ok(());
        };
        for frame in 0..60_u32 {
            box_cloth.sync_physics_world(&gpu.device, &gpu.queue, &box_world);
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            box_cloth.step(&gpu.queue, &mut enc, dt, (frame as f32) * dt);
            gpu.queue.submit([enc.finish()]);
        }
        box_world.add_body(
            RigidBody::dynamic(PhysicsShape::box_shape(Vec3::new(0.46, 0.11, 0.24)), 5.0)
                .with_xyz(-0.05, floor_y + 0.60, 0.75)
                .with_rotation(Quat::from_rotation_y(0.35)),
        );
        for frame in 0..90_u32 {
            let t = ((60 + frame) as f32) * dt;
            let _ = box_world.step(dt);
            box_cloth.sync_physics_world(&gpu.device, &gpu.queue, &box_world);
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            box_cloth.step(&gpu.queue, &mut enc, dt, t);
            gpu.queue.submit([enc.finish()]);
        }
        let box_verts = read_gpu_pod_slice::<GpuClothVertex>(
            &gpu.device,
            &gpu.queue,
            box_cloth.current_vertex_buffer(),
            box_cloth.vertex_count() as usize,
        )?;
        assert_cloth_structural_edges_and_bounds(
            &box_verts,
            cols,
            rows,
            rest_dx,
            rest_dy,
            1.20,
            "90-frame Box-on-Box floor cloth",
        );
        for (idx, v) in box_verts.iter().enumerate() {
            let pos = v.position();
            assert!(
                pos.y >= floor_y - 0.01,
                "Box-on-Box vertex {idx} pushed below static floor Box ({floor_y}): y={:.4}",
                pos.y
            );
        }

        let validation_err = pollster::block_on(error_scope.pop());
        assert!(
            validation_err.is_none(),
            "expected zero WebGPU validation errors in masonry block sandwich test, got {validation_err:?}"
        );
        Ok(())
    }
}
