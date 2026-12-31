//! Shared GPU rigid-body primitive bank (`<= 16 KiB` uniform) and world-space concave `TriMesh`
//! SAH BVH collider synchronization for [`super::GpuParticleSystem`] and [`super::GpuSpringCloth`].

use bytemuck::{Pod, Zeroable};
use glam::{Mat3, Quat, Vec3};
use relic_core::MeshData;
use relic_physics::{BodyType, CachedTriangle, PhysicsShape, PhysicsWorld, RigidBody, TriMeshBvh};
use wgpu::util::DeviceExt;

use super::trimesh_stamp::TriMeshFingerprint;

#[path = "colliders_wgsl.rs"]
mod colliders_wgsl;

pub(super) use colliders_wgsl::{COLLIDER_COMMON_FUNCS_WGSL, COLLIDER_COMMON_STRUCTS_WGSL};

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

#[derive(Debug)]
pub(super) struct GpuColliderState {
    pub(super) bvh_nodes_buf: wgpu::Buffer,
    pub(super) bvh_tris_buf: wgpu::Buffer,
    pub(super) primitive_bank_buf: wgpu::Buffer,
    pub(super) bvh_node_count: u32,
    pub(super) bvh_tri_count: u32,
    pub(super) primitive_count: u32,
    bank_shadow: Box<GpuPrimitiveBank>,
    uploaded_bank_bytes: Vec<u8>,
    trimesh_fingerprint: TriMeshFingerprint,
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
        let uploaded_bank_bytes = bytemuck::bytes_of(&*bank_shadow)[..48].to_vec();
        Self {
            bvh_nodes_buf,
            bvh_tris_buf,
            primitive_bank_buf,
            bvh_node_count: 0,
            bvh_tri_count: 0,
            primitive_count: 0,
            bank_shadow,
            uploaded_bank_bytes,
            trimesh_fingerprint: TriMeshFingerprint::default(),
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
        let raw = &bytemuck::bytes_of(&*self.bank_shadow)[..active_bytes];
        if raw != self.uploaded_bank_bytes.as_slice() {
            queue.write_buffer(&self.primitive_bank_buf, 0, raw);
            self.uploaded_bank_bytes.clear();
            self.uploaded_bank_bytes.extend_from_slice(raw);
        }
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
        self.trimesh_fingerprint.clear();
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
        self.trimesh_fingerprint.clear();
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
        let mut reallocated_bvh = false;
        // Nothing to rebuild when there is no trimesh body and no BVH left over from earlier ones.
        if self.trimesh_fingerprint.changed(world)
            && !(self.trimesh_fingerprint.is_empty()
                && self.bvh_node_count == 0
                && self.bvh_tri_count == 0)
        {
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
            self.upload_world_bvh(device, world_tris, &tri_materials);
            reallocated_bvh = true;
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
