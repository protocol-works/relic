//! Shared GPU rigid-body primitive bank (`<= 16 KiB` uniform) and world-space concave `TriMesh`
//! SAH BVH collider synchronization for [`super::GpuParticleSystem`] and [`super::GpuSpringCloth`].

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use glam::{Mat3, Quat, Vec3};
use relic_core::MeshData;
use relic_physics::{BodyType, CachedTriangle, PhysicsShape, PhysicsWorld, RigidBody, TriMeshBvh};
use wgpu::util::DeviceExt;

/// Maximum number of rigid-body primitive colliders (`Sphere`, `Box`, `Capsule`) packed into the
/// hardware-broadcast `<= 16 KiB` uniform collider bank per compute dispatch (`10,288` bytes).
pub const MAX_GPU_COLLIDER_PRIMITIVES: usize = 128;

const GPU_PRIMITIVE_SPHERE: f32 = 1.0;
const GPU_PRIMITIVE_BOX: f32 = 2.0;
const GPU_PRIMITIVE_CAPSULE: f32 = 3.0;

#[inline]
pub(super) fn safe_unit_quat(q: Quat) -> Quat {
    let len_sq = q.length_squared();
    if len_sq.is_finite() && len_sq > 1e-12 {
        q / len_sq.sqrt()
    } else {
        Quat::IDENTITY
    }
}

/// Analytic rigid-body primitive collision shape uploaded to [`super::GpuSpringCloth`] and
/// [`super::GpuParticleSystem`].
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
/// [`super::GpuSpringCloth`] or [`super::GpuParticleSystem`].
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
pub(super) struct GpuBvhNode {
    /// `xyz` = `aabb.min`; `w` = `f32::from_bits(right_or_first)`.
    pub(super) min_right: [f32; 4],
    /// `xyz` = `aabb.max`; `w` = `f32::from_bits(tri_count)`.
    pub(super) max_count: [f32; 4],
}

/// 64-byte 16-byte-aligned world-space triangle record uploaded to GPU read-only storage.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(super) struct GpuBvhTri {
    /// `xyz` = world vertex `a`; `w` = surface friction.
    pub(super) a_friction: [f32; 4],
    /// `xyz` = world vertex `b`; `w` = surface restitution.
    pub(super) b_restitution: [f32; 4],
    /// `xyz` = world vertex `c`; `w` = `0.0`.
    pub(super) c_pad: [f32; 4],
    /// `xyz` = precomputed unit outward triangle normal; `w` = `0.0`.
    pub(super) normal_pad: [f32; 4],
}

/// 80-byte 16-byte-aligned primitive collider slot inside [`GpuPrimitiveBank`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(super) struct GpuPrimitiveSlot {
    /// `xyz` = world center; `w` = shape kind (`1.0` = Sphere, `2.0` = Box, `3.0` = Capsule).
    pub(super) pos_kind: [f32; 4],
    /// Unit orientation quaternion `(x, y, z, w)`.
    pub(super) rot: [f32; 4],
    /// `xyz` = shape dimensions (`[r, 0, 0]`, `[hx, hy, hz]`, or `[r, hh, 0]`); `w` = friction.
    pub(super) extents_friction: [f32; 4],
    /// `xyz` = linear velocity; `w` = restitution.
    pub(super) lin_vel_rest: [f32; 4],
    /// `xyz` = angular velocity; `w` = bounding radius.
    pub(super) ang_vel_pad: [f32; 4],
}

/// `10,288`-byte (`<= 16,384` WebGPU uniform limit) hardware-broadcast primitive collider bank.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(super) struct GpuPrimitiveBank {
    /// `[primitive_count, bvh_node_count, bvh_tri_count, 0]`.
    pub(super) counts_pad: [u32; 4],
    /// World-space union AABB minimum of active primitives (`w = 0.0`).
    pub(super) union_min: [f32; 4],
    /// World-space union AABB maximum of active primitives (`w = 0.0`).
    pub(super) union_max: [f32; 4],
    /// Fixed array of [`MAX_GPU_COLLIDER_PRIMITIVES`] (`128`) primitive collider slots.
    pub(super) slots: [GpuPrimitiveSlot; MAX_GPU_COLLIDER_PRIMITIVES],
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
pub(super) struct GpuColliderState {
    pub(super) bvh_nodes_buf: wgpu::Buffer,
    pub(super) bvh_tris_buf: wgpu::Buffer,
    pub(super) primitive_bank_buf: wgpu::Buffer,
    pub(super) bvh_node_count: u32,
    pub(super) bvh_tri_count: u32,
    pub(super) primitive_count: u32,
    bank_shadow: Box<GpuPrimitiveBank>,
    trimesh_fingerprint: Option<Vec<TriMeshBodyStamp>>,
    stamps_scratch: Vec<TriMeshBodyStamp>,
    pub(super) bvh_upload_generations: u64,
}

impl GpuColliderState {
    pub(super) fn new(device: &wgpu::Device) -> Self {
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

    pub(super) fn set_collider_mesh(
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

    pub(super) fn set_collider_bodies(&mut self, queue: &wgpu::Queue, bodies: &[GpuColliderBody]) {
        self.pack_primitives(queue, bodies.iter().copied());
    }

    pub(super) fn clear_colliders(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> bool {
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

    pub(super) fn sync_physics_world(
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
                    };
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

pub(super) const COLLIDER_COMMON_STRUCTS_WGSL: &str = r#"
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

pub(super) const COLLIDER_COMMON_FUNCS_WGSL: &str = r#"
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
