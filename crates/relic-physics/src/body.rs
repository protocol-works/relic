//! Rigid-body handles, body motion types, surface materials, collision shapes, and mass/inertia
//! computation ([`RigidBodyId`], [`BodyType`], [`ColliderMaterial`], [`PhysicsShape`], [`RigidBody`]).

use std::f32::consts::PI;
use std::sync::Arc;

use glam::{Mat3, Mat4, Quat, Vec3};
use relic_core::{Aabb, MeshData, NodeId, transform_aabb};

use crate::bvh::TriMeshBvh;

/// Stable generational handle identifying a [`RigidBody`] inside a [`crate::PhysicsWorld`].
///
/// Recycled arena slots increment their generation counter so stale handles never alias newly
/// spawned bodies.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct RigidBodyId {
    index: u32,
    generation: u32,
}

impl RigidBodyId {
    /// Sentinel handle guaranteed never to match any live body slot.
    pub(crate) const SENTINEL: Self = Self {
        index: u32::MAX,
        generation: u32::MAX,
    };

    /// Constructs a handle from raw `(index, generation)` components.
    #[inline]
    pub(crate) const fn from_parts(index: u32, generation: u32) -> Self {
        Self { index, generation }
    }

    /// Raw zero-based arena slot index of this rigid body.
    #[inline]
    pub const fn raw(self) -> u32 {
        self.index
    }

    /// Arena slot index converted to `usize`.
    #[inline]
    pub const fn index(self) -> usize {
        self.index as usize
    }

    /// Monotonic generation counter for the arena slot referenced by this handle.
    #[inline]
    pub const fn generation(self) -> u32 {
        self.generation
    }
}

/// Simulation mobility class of a [`RigidBody`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum BodyType {
    /// Fully simulated under gravity, forces, impulses, contacts, and joints (`mass > 0`).
    #[default]
    Dynamic,
    /// Moved explicitly via velocity or pose updates with infinite effective mass (`inv_mass == 0`).
    Kinematic,
    /// Immovable world geometry with infinite effective mass (`inv_mass == 0`) and zero velocity.
    Static,
}

/// Physical surface and density properties shared when constructing [`RigidBody`] instances.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ColliderMaterial {
    /// Coefficient of restitution (`0.0` = completely inelastic, `1.0` = perfectly elastic).
    pub restitution: f32,
    /// Coulomb friction coefficient (`>= 0.0`).
    pub friction: f32,
    /// Uniform mass density (`mass / volume`) used by [`RigidBody::dynamic_with_density`].
    pub density: f32,
}

impl Default for ColliderMaterial {
    fn default() -> Self {
        Self {
            restitution: 0.25,
            friction: 0.55,
            density: 1.0,
        }
    }
}

impl ColliderMaterial {
    /// Creates a material with `restitution`, `friction`, and unit density (`1.0`).
    #[inline]
    pub const fn new(restitution: f32, friction: f32) -> Self {
        Self {
            restitution,
            friction,
            density: 1.0,
        }
    }

    /// Elastic bouncy rubber preset (`restitution = 0.85, friction = 0.75`).
    #[inline]
    pub const fn bouncy() -> Self {
        Self::new(0.85, 0.75)
    }

    /// Low-friction ice preset (`restitution = 0.1, friction = 0.03`).
    #[inline]
    pub const fn ice() -> Self {
        Self::new(0.1, 0.03)
    }

    /// Heavy inelastic stone preset (`restitution = 0.05, friction = 0.7, density = 2.5`).
    #[inline]
    pub const fn stone() -> Self {
        Self {
            restitution: 0.05,
            friction: 0.7,
            density: 2.5,
        }
    }

    /// Replaces the uniform density.
    #[inline]
    #[must_use]
    pub const fn with_density(mut self, density: f32) -> Self {
        self.density = density;
        self
    }
}

/// Geometric collision shape attached to a [`RigidBody`].
#[derive(Clone, Debug, PartialEq)]
pub enum PhysicsShape {
    /// Sphere centered at the body's local origin.
    Sphere {
        /// Sphere radius in world/local units (`> 0.0`).
        radius: f32,
    },
    /// Oriented box spanning `-half_extents..=+half_extents` around the body's local origin.
    Box {
        /// Local half-dimensions `(hx, hy, hz)`.
        half_extents: Vec3,
    },
    /// Capsule aligned with local `+Y`: a line segment from `(0, -half_height, 0)` to
    /// `(0, +half_height, 0)` swept by `radius` (total height `2 * (half_height + radius)`).
    Capsule {
        /// Hemisphere cap and cylindrical shaft radius.
        radius: f32,
        /// Half-length of the interior `+Y` line segment between hemisphere centers.
        half_height: f32,
    },
    /// Arbitrary concave or convex indexed triangle mesh (intended for [`BodyType::Static`] and
    /// [`BodyType::Kinematic`] bodies) accelerated in `O(log N)` by a bounding volume hierarchy.
    TriMesh {
        /// Shared CPU triangle mesh.
        mesh: Arc<MeshData>,
        /// Non-uniform local scale applied to mesh vertex positions.
        scale: Vec3,
    },
}

impl PhysicsShape {
    /// Creates a [`Self::Sphere`] with positive radius.
    #[inline]
    pub fn sphere(radius: f32) -> Self {
        Self::Sphere {
            radius: radius.abs().max(1e-5),
        }
    }

    /// Creates a [`Self::Box`] from half-extents `(hx, hy, hz)`.
    #[inline]
    pub fn box_shape(half_extents: Vec3) -> Self {
        Self::Box {
            half_extents: half_extents.abs().max(Vec3::splat(1e-5)),
        }
    }

    /// Creates a uniform cube [`Self::Box`] with `half_extents = Vec3::splat(half_extent)`.
    #[inline]
    pub fn cube(half_extent: f32) -> Self {
        Self::box_shape(Vec3::splat(half_extent))
    }

    /// Creates a local-`+Y` [`Self::Capsule`] of `radius` and interior segment `half_height`.
    #[inline]
    pub fn capsule(radius: f32, half_height: f32) -> Self {
        Self::Capsule {
            radius: radius.abs().max(1e-5),
            half_height: half_height.abs(),
        }
    }

    /// Creates an unscaled (`Vec3::ONE`) [`Self::TriMesh`].
    #[inline]
    pub fn trimesh(mesh: Arc<MeshData>) -> Self {
        Self::TriMesh {
            mesh,
            scale: Vec3::ONE,
        }
    }

    /// Creates a scaled [`Self::TriMesh`].
    #[inline]
    pub fn trimesh_scaled(mesh: Arc<MeshData>, scale: Vec3) -> Self {
        Self::TriMesh { mesh, scale }
    }

    /// Analytic enclosed volume of the shape (`0.0` for surface [`Self::TriMesh`]).
    pub fn volume(&self) -> f32 {
        match self {
            Self::Sphere { radius } => {
                let r = radius.abs().max(1e-5);
                (4.0 / 3.0) * PI * r * r * r
            }
            Self::Box { half_extents } => {
                let he = half_extents.abs().max(Vec3::splat(1e-5));
                8.0 * he.x * he.y * he.z
            }
            Self::Capsule {
                radius,
                half_height,
            } => {
                let r = radius.abs().max(1e-5);
                let h = 2.0 * half_height.abs();
                PI * r * r * h + (4.0 / 3.0) * PI * r * r * r
            }
            Self::TriMesh { .. } => 0.0,
        }
    }

    /// Analytic diagonal local principal moment of inertia `(Ixx, Iyy, Izz)` about the center of
    /// mass for a body of total `mass`.
    pub fn local_inertia(&self, mass: f32) -> Vec3 {
        if !mass.is_finite() || mass <= 0.0 {
            return Vec3::ZERO;
        }
        match self {
            Self::Sphere { radius } => {
                let r = radius.abs().max(1e-5);
                Vec3::splat(0.4 * mass * r * r)
            }
            Self::Box { half_extents } => {
                let he = half_extents.abs().max(Vec3::splat(1e-5));
                let hx2 = he.x * he.x;
                let hy2 = he.y * he.y;
                let hz2 = he.z * he.z;
                let k = mass / 3.0;
                Vec3::new(k * (hy2 + hz2), k * (hx2 + hz2), k * (hx2 + hy2))
            }
            Self::Capsule {
                radius,
                half_height,
            } => {
                let r = radius.abs().max(1e-5);
                let hh = half_height.abs();
                let h = 2.0 * hh;
                let r2 = r * r;
                let v_cyl = PI * r2 * h;
                let v_sph = (4.0 / 3.0) * PI * r2 * r;
                let v_tot = (v_cyl + v_sph).max(1e-12);
                let m_cyl = mass * (v_cyl / v_tot);
                let m_caps = mass * (v_sph / v_tot);

                let i_yy = 0.5 * m_cyl * r2 + 0.4 * m_caps * r2;
                let cap_com_offset = hh + 0.375 * r;
                let i_xx = m_cyl * ((h * h) / 12.0 + 0.25 * r2)
                    + m_caps * ((83.0 / 320.0) * r2 + cap_com_offset * cap_com_offset);
                Vec3::new(i_xx, i_yy, i_xx)
            }
            Self::TriMesh { mesh, scale } => {
                let he = mesh
                    .local_aabb()
                    .map_or(Vec3::splat(0.5), |b| b.half_extents() * scale.abs())
                    .max(Vec3::splat(1e-3));
                let k = mass / 3.0;
                Vec3::new(
                    k * (he.y * he.y + he.z * he.z),
                    k * (he.x * he.x + he.z * he.z),
                    k * (he.x * he.x + he.y * he.y),
                )
            }
        }
    }

    /// Computes `(mass, local_inertia)` from a uniform `density` (`mass = density * volume`).
    pub fn mass_properties_from_density(&self, density: f32) -> (f32, Vec3) {
        let d = density.max(0.0);
        let mass = d * self.volume();
        (mass, self.local_inertia(mass))
    }

    /// Computes `(mass, local_inertia)` for an explicit total `mass`.
    #[inline]
    pub fn mass_properties_from_mass(&self, mass: f32) -> (f32, Vec3) {
        let m = if mass.is_finite() { mass.max(0.0) } else { 0.0 };
        (m, self.local_inertia(m))
    }

    /// Tight world-space [`Aabb`] enclosing this shape at `(position, rotation)`.
    pub fn world_aabb(&self, position: Vec3, rotation: Quat) -> Aabb {
        self.world_aabb_with_bvh(position, rotation, None)
    }

    /// Tight world-space [`Aabb`] enclosing this shape at `(position, rotation)`, reusing a
    /// precomputed [`TriMeshBvh`] root AABB in `O(1)` for [`Self::TriMesh`] when available.
    pub(crate) fn world_aabb_with_bvh(
        &self,
        position: Vec3,
        rotation: Quat,
        cached_bvh: Option<&TriMeshBvh>,
    ) -> Aabb {
        match self {
            Self::Sphere { radius } => {
                let r = radius.abs();
                Aabb::from_center_half(position, Vec3::splat(r))
            }
            _ => self.world_aabb_prenorm(position, normalize_quat_safe(rotation), cached_bvh),
        }
    }

    /// Tight world-space [`Aabb`] when `norm_rot` has already been normalized via [`normalize_quat_safe`].
    #[inline]
    pub(crate) fn world_aabb_prenorm(
        &self,
        position: Vec3,
        norm_rot: Quat,
        cached_bvh: Option<&TriMeshBvh>,
    ) -> Aabb {
        match self {
            Self::Sphere { radius } => {
                let r = radius.abs();
                Aabb::from_center_half(position, Vec3::splat(r))
            }
            Self::Box { half_extents } => {
                let m = Mat3::from_quat(norm_rot);
                let he = half_extents.abs();
                let world_half =
                    m.x_axis.abs() * he.x + m.y_axis.abs() * he.y + m.z_axis.abs() * he.z;
                Aabb::from_center_half(position, world_half)
            }
            Self::Capsule {
                radius,
                half_height,
            } => {
                let axis = norm_rot * Vec3::Y;
                let offset = axis * half_height.abs();
                let p0 = position - offset;
                let p1 = position + offset;
                let r = Vec3::splat(radius.abs());
                Aabb {
                    min: p0.min(p1) - r,
                    max: p0.max(p1) + r,
                }
            }
            Self::TriMesh { mesh, scale } => {
                let local = match cached_bvh {
                    Some(bvh) => bvh.root_aabb(),
                    None => mesh.local_aabb(),
                };
                match local {
                    Some(local) => {
                        let world =
                            Mat4::from_scale_rotation_translation(*scale, norm_rot, position);
                        transform_aabb(local, world)
                    }
                    None => Aabb::from_center_half(position, Vec3::ZERO),
                }
            }
        }
    }
}

#[inline]
pub(crate) fn world_inv_inertia_prenorm(norm_rot: Quat, inv_i: Vec3) -> Mat3 {
    if inv_i.x.to_bits() == inv_i.y.to_bits() && inv_i.y.to_bits() == inv_i.z.to_bits() {
        return Mat3::from_diagonal(inv_i);
    }
    let r = Mat3::from_quat(norm_rot);
    let (rx, ry, rz) = (r.x_axis, r.y_axis, r.z_axis);
    let (sx, sy, sz) = (rx * inv_i.x, ry * inv_i.y, rz * inv_i.z);
    let m01 = sx.x * rx.y + sy.x * ry.y + sz.x * rz.y;
    let m02 = sx.x * rx.z + sy.x * ry.z + sz.x * rz.z;
    let m12 = sx.y * rx.z + sy.y * ry.z + sz.y * rz.z;
    Mat3::from_cols(
        Vec3::new(sx.x * rx.x + sy.x * ry.x + sz.x * rz.x, m01, m02),
        Vec3::new(m01, sx.y * rx.y + sy.y * ry.y + sz.y * rz.y, m12),
        Vec3::new(m02, m12, sx.z * rx.z + sy.z * ry.z + sz.z * rz.z),
    )
}

#[inline]
pub(crate) fn normalize_quat_safe(q: Quat) -> Quat {
    let len_sq = q.length_squared();
    if len_sq.is_finite() && len_sq > 1e-12 {
        q / len_sq.sqrt()
    } else {
        Quat::IDENTITY
    }
}

#[inline]
fn invert_positive(v: f32) -> f32 {
    if v.is_finite() && v > 1e-12 {
        1.0 / v
    } else {
        0.0
    }
}

/// A 3D rigid body simulated inside a [`crate::PhysicsWorld`].
#[derive(Clone, Debug, PartialEq)]
pub struct RigidBody {
    /// Simulation mobility class (`Dynamic`, `Kinematic`, or `Static`).
    pub body_type: BodyType,
    /// Collision geometry.
    pub shape: PhysicsShape,
    /// Center-of-mass position in world space.
    pub position: Vec3,
    /// Unit orientation quaternion in world space.
    pub rotation: Quat,
    /// Linear velocity in world units per second.
    pub linear_velocity: Vec3,
    /// Angular velocity in world-space radians per second.
    pub angular_velocity: Vec3,
    /// Accumulated world-space force cleared at the end of each [`crate::PhysicsWorld::step`].
    pub force_accum: Vec3,
    /// Accumulated world-space torque cleared at the end of each [`crate::PhysicsWorld::step`].
    pub torque_accum: Vec3,
    /// Coefficient of restitution (`0.25` by default).
    pub restitution: f32,
    /// Coulomb friction coefficient (`0.55` by default).
    pub friction: f32,
    /// Exponential linear velocity damping rate (`0.04` by default).
    pub linear_damping: f32,
    /// Exponential angular velocity damping rate (`0.06` by default).
    pub angular_damping: f32,
    /// Multiplier applied to world gravity for this body (`1.0` by default).
    pub gravity_scale: f32,
    /// Whether this body is allowed to enter the sleeping state when at rest (`true` by default).
    pub can_sleep: bool,
    /// Whether this body is currently sleeping (`false` by default).
    pub sleeping: bool,
    /// Whether Continuous Collision Detection (CCD) time-of-impact sweeping is enabled for this
    /// body (`false` by default) to prevent high-speed tunneling through thin colliders.
    pub ccd: bool,
    /// Optional [`relic_core::Scene`] node synchronized by [`crate::PhysicsWorld::sync_to_scene`].
    pub scene_node: Option<NodeId>,

    mass: f32,
    inv_mass: f32,
    local_inv_inertia: Vec3,
    pub(crate) sleep_timer: f32,
}

impl RigidBody {
    fn base(body_type: BodyType, shape: PhysicsShape, mass: f32) -> Self {
        let (mass, inv_mass, local_inv_inertia) = if body_type == BodyType::Dynamic && mass > 0.0 {
            let (m, inertia) = shape.mass_properties_from_mass(mass);
            let inv_m = invert_positive(m);
            let inv_i = Vec3::new(
                invert_positive(inertia.x),
                invert_positive(inertia.y),
                invert_positive(inertia.z),
            );
            (m, inv_m, inv_i)
        } else {
            (0.0, 0.0, Vec3::ZERO)
        };
        Self {
            body_type,
            shape,
            position: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            linear_velocity: Vec3::ZERO,
            angular_velocity: Vec3::ZERO,
            force_accum: Vec3::ZERO,
            torque_accum: Vec3::ZERO,
            restitution: 0.25,
            friction: 0.55,
            linear_damping: 0.04,
            angular_damping: 0.06,
            gravity_scale: 1.0,
            can_sleep: body_type == BodyType::Dynamic,
            sleeping: false,
            ccd: false,
            scene_node: None,
            mass,
            inv_mass,
            local_inv_inertia,
            sleep_timer: 0.0,
        }
    }

    /// Creates a [`BodyType::Dynamic`] body with analytic inertia computed from `shape` and `mass`.
    pub fn dynamic(shape: PhysicsShape, mass: f32) -> Self {
        Self::base(BodyType::Dynamic, shape, mass.max(1e-6))
    }

    /// Creates a [`BodyType::Dynamic`] body whose mass and inertia are derived from `shape.volume() * density`.
    pub fn dynamic_with_density(shape: PhysicsShape, density: f32) -> Self {
        let vol = shape.volume();
        let mass = (vol * density.max(1e-6)).max(1e-6);
        Self::dynamic(shape, mass)
    }

    /// Creates an immovable [`BodyType::Static`] body with infinite mass (`inv_mass == 0.0`).
    pub fn fixed(shape: PhysicsShape) -> Self {
        Self::base(BodyType::Static, shape, 0.0)
    }

    /// Alias for [`Self::fixed`]: creates an immovable [`BodyType::Static`] body.
    pub fn static_body(shape: PhysicsShape) -> Self {
        Self::fixed(shape)
    }

    /// Creates a velocity-driven [`BodyType::Kinematic`] body with infinite effective mass.
    pub fn kinematic(shape: PhysicsShape) -> Self {
        Self::base(BodyType::Kinematic, shape, 0.0)
    }

    /// Sets the initial world-space position.
    #[inline]
    #[must_use]
    pub fn with_position(mut self, position: Vec3) -> Self {
        self.position = position;
        self
    }

    /// Sets the initial world-space `(x, y, z)` coordinates.
    #[inline]
    #[must_use]
    pub fn with_xyz(mut self, x: f32, y: f32, z: f32) -> Self {
        self.position = Vec3::new(x, y, z);
        self
    }

    /// Sets the initial world-space rotation quaternion (normalized defensively).
    #[inline]
    #[must_use]
    pub fn with_rotation(mut self, rotation: Quat) -> Self {
        self.rotation = normalize_quat_safe(rotation);
        self
    }

    /// Sets the initial linear velocity.
    #[inline]
    #[must_use]
    pub fn with_velocity(mut self, linear_velocity: Vec3) -> Self {
        self.linear_velocity = linear_velocity;
        self
    }

    /// Sets the initial angular velocity in radians per second.
    #[inline]
    #[must_use]
    pub fn with_angular_velocity(mut self, angular_velocity: Vec3) -> Self {
        self.angular_velocity = angular_velocity;
        self
    }

    /// Sets the restitution coefficient (`0.0..=1.0`).
    #[inline]
    #[must_use]
    pub fn with_restitution(mut self, restitution: f32) -> Self {
        self.restitution = restitution.clamp(0.0, 1.0);
        self
    }

    /// Sets the Coulomb friction coefficient (`>= 0.0`).
    #[inline]
    #[must_use]
    pub fn with_friction(mut self, friction: f32) -> Self {
        self.friction = friction.max(0.0);
        self
    }

    /// Sets linear and angular exponential damping rates (`>= 0.0`).
    #[inline]
    #[must_use]
    pub fn with_damping(mut self, linear_damping: f32, angular_damping: f32) -> Self {
        self.linear_damping = linear_damping.max(0.0);
        self.angular_damping = angular_damping.max(0.0);
        self
    }

    /// Sets the gravity multiplier for this body.
    #[inline]
    #[must_use]
    pub fn with_gravity_scale(mut self, gravity_scale: f32) -> Self {
        self.gravity_scale = gravity_scale;
        self
    }

    /// Configures whether this body is permitted to fall asleep when stationary.
    #[inline]
    #[must_use]
    pub fn with_can_sleep(mut self, can_sleep: bool) -> Self {
        self.can_sleep = can_sleep;
        if !can_sleep {
            self.sleeping = false;
            self.sleep_timer = 0.0;
        }
        self
    }

    /// Enables or disables Continuous Collision Detection (CCD) time-of-impact advancement so
    /// high-speed projectiles or fast-falling bodies never tunnel through thin walls or floors.
    #[inline]
    #[must_use]
    pub const fn with_ccd(mut self, ccd: bool) -> Self {
        self.ccd = ccd;
        self
    }

    /// Applies [`ColliderMaterial`] surface coefficients (and recomputes dynamic mass if `density > 0.0`
    /// and the shape has positive volume).
    #[must_use]
    pub fn with_material(mut self, material: ColliderMaterial) -> Self {
        self.restitution = material.restitution.clamp(0.0, 1.0);
        self.friction = material.friction.max(0.0);
        if self.body_type == BodyType::Dynamic && material.density > 0.0 {
            let vol = self.shape.volume();
            if vol > 0.0 {
                self.set_mass((vol * material.density).max(1e-6));
            }
        }
        self
    }

    /// Links this rigid body to `node` so [`crate::PhysicsWorld::sync_to_scene`] updates its transform.
    #[inline]
    #[must_use]
    pub fn with_scene_node(mut self, node: NodeId) -> Self {
        self.scene_node = Some(node);
        self
    }

    /// Updates this dynamic body's mass and recomputes its analytic local inertia tensor.
    pub fn set_mass(&mut self, mass: f32) {
        if self.body_type == BodyType::Dynamic && mass > 0.0 && mass.is_finite() {
            let (m, inertia) = self.shape.mass_properties_from_mass(mass);
            self.mass = m;
            self.inv_mass = invert_positive(m);
            self.local_inv_inertia = Vec3::new(
                invert_positive(inertia.x),
                invert_positive(inertia.y),
                invert_positive(inertia.z),
            );
        } else {
            self.mass = 0.0;
            self.inv_mass = 0.0;
            self.local_inv_inertia = Vec3::ZERO;
        }
    }

    /// Mass of the body (`0.0` for static and kinematic bodies).
    #[inline]
    pub fn mass(&self) -> f32 {
        if self.body_type == BodyType::Dynamic {
            self.mass
        } else {
            0.0
        }
    }

    /// Effective inverse mass (`0.0` when static or kinematic).
    #[inline]
    pub fn inv_mass(&self) -> f32 {
        if self.body_type == BodyType::Dynamic {
            self.inv_mass
        } else {
            0.0
        }
    }

    /// Effective inverse mass used during constraint solving (`0.0` when static, kinematic, or sleeping).
    #[inline]
    pub(crate) fn solver_inv_mass(&self) -> f32 {
        if self.body_type == BodyType::Dynamic && !self.sleeping {
            self.inv_mass
        } else {
            0.0
        }
    }

    /// Diagonal local-space inverse inertia tensor (`Vec3::ZERO` for static and kinematic bodies).
    #[inline]
    pub fn local_inv_inertia(&self) -> Vec3 {
        if self.body_type == BodyType::Dynamic {
            self.local_inv_inertia
        } else {
            Vec3::ZERO
        }
    }

    /// World-space `3×3` inverse inertia tensor `R · I_local⁻¹ · Rᵀ` (`Mat3::ZERO` for static or
    /// kinematic bodies).
    #[inline]
    pub fn world_inv_inertia(&self) -> Mat3 {
        if self.body_type != BodyType::Dynamic || self.inv_mass <= 0.0 {
            return Mat3::ZERO;
        }
        world_inv_inertia_prenorm(normalize_quat_safe(self.rotation), self.local_inv_inertia)
    }

    #[inline]
    pub(crate) fn solver_world_inv_inertia(&self) -> Mat3 {
        if self.sleeping {
            Mat3::ZERO
        } else {
            self.world_inv_inertia()
        }
    }

    /// World-space `3×3` inverse inertia tensor when `self.rotation` has already been normalized.
    #[inline]
    pub(crate) fn solver_world_inv_inertia_prenorm(&self) -> Mat3 {
        if self.sleeping || self.body_type != BodyType::Dynamic || self.inv_mass <= 0.0 {
            return Mat3::ZERO;
        }
        world_inv_inertia_prenorm(self.rotation, self.local_inv_inertia)
    }

    /// Wakes a dynamic body from sleep and resets its rest timer.
    #[inline]
    pub fn wake_up(&mut self) {
        if self.body_type == BodyType::Dynamic {
            self.sleeping = false;
            self.sleep_timer = 0.0;
        }
    }

    /// Accumulates a continuous world-space force at the center of mass.
    #[inline]
    pub fn apply_force(&mut self, force: Vec3) {
        if self.body_type == BodyType::Dynamic && force.length_squared() > 0.0 {
            self.wake_up();
            self.force_accum += force;
        }
    }

    /// Accumulates a continuous world-space force at `world_point`, generating torque too.
    #[inline]
    pub fn apply_force_at_point(&mut self, force: Vec3, world_point: Vec3) {
        if self.body_type == BodyType::Dynamic && force.length_squared() > 0.0 {
            self.wake_up();
            self.force_accum += force;
            self.torque_accum += (world_point - self.position).cross(force);
        }
    }

    /// Accumulates a continuous world-space torque.
    #[inline]
    pub fn apply_torque(&mut self, torque: Vec3) {
        if self.body_type == BodyType::Dynamic && torque.length_squared() > 0.0 {
            self.wake_up();
            self.torque_accum += torque;
        }
    }

    /// Applies an instantaneous linear impulse (`Δv = impulse * inv_mass`) at the center of mass.
    #[inline]
    pub fn apply_impulse(&mut self, impulse: Vec3) {
        if self.body_type == BodyType::Dynamic && self.inv_mass > 0.0 {
            if impulse.length_squared() > 0.0 {
                self.wake_up();
            }
            self.linear_velocity += impulse * self.inv_mass;
        }
    }

    /// Applies an instantaneous world-space impulse at `world_point`, updating both linear and
    /// angular velocity.
    #[inline]
    pub fn apply_impulse_at_point(&mut self, impulse: Vec3, world_point: Vec3) {
        if self.body_type == BodyType::Dynamic && self.inv_mass > 0.0 {
            if impulse.length_squared() > 0.0 {
                self.wake_up();
            }
            let r = world_point - self.position;
            self.linear_velocity += impulse * self.inv_mass;
            self.angular_velocity += self.world_inv_inertia() * r.cross(impulse);
        }
    }

    /// Applies an instantaneous angular torque impulse (`Δω = I_world⁻¹ · torque_impulse`).
    #[inline]
    pub fn apply_torque_impulse(&mut self, torque_impulse: Vec3) {
        if self.body_type == BodyType::Dynamic && self.inv_mass > 0.0 {
            if torque_impulse.length_squared() > 0.0 {
                self.wake_up();
            }
            self.angular_velocity += self.world_inv_inertia() * torque_impulse;
        }
    }

    /// World-space linear velocity of a point rigidly attached to this body at `world_point`.
    #[inline]
    pub fn velocity_at_point(&self, world_point: Vec3) -> Vec3 {
        self.linear_velocity + self.angular_velocity.cross(world_point - self.position)
    }

    /// Tight world-space [`Aabb`] enclosing this body at its current pose.
    #[inline]
    pub fn world_aabb(&self) -> Aabb {
        self.shape.world_aabb(self.position, self.rotation)
    }
}
