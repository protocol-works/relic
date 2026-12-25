//! Deterministic rigid-body simulation container ([`PhysicsWorld`]): fixed-substep semi-implicit
//! Euler integration, sweep-and-prune broadphase, PGS contact & joint solving, spatial queries,
//! collide-and-slide character movement, raycast vehicle suspension, and [`relic_core::Scene`] sync.

use std::sync::Arc;

use glam::{Mat3, Mat3A, Quat, Vec3, Vec4};
use relic_core::{Aabb, MeshData, Ray, Scene};

use crate::body::{BodyType, PhysicsShape, RigidBody, RigidBodyId, normalize_quat_safe};
use crate::broadphase::{BroadphaseProxy, BroadphaseSoa};
use crate::bvh::TriMeshBvh;
use crate::collide::{
    ContactManifold, ShapeQueryRef, TriContactScratch, collide_shapes_into_with_scratch,
};
use crate::joints::{DistanceJoint, HingeJoint, JointId, StoredJoint};
use crate::query::{
    CharacterMoveResult, PhysicsRayHit, SweepHit, WheelSuspensionSample, raycast_shape,
    sweep_sphere_shape,
};
use crate::solver::{
    BodyArenaAccess, PreparedContacts, SolverMass, SolverPosBody, SolverVel, WarmStartCache,
    pre_step_contacts_into, propagate_wake_across_links_with_scratch, refresh_warm_cache,
    reset_position_solver_epochs, solve_contacts_position_iteration,
    solve_contacts_velocity_iteration, update_island_sleeping_with_scratch,
};

mod body_bvh;
mod detect;

use body_bvh::{QUERY_BVH_MIN_BODIES, QueryBvhCache};
use detect::{DetectScope, PairSpan};

#[derive(Clone, Debug)]
struct BodySlot {
    body: RigidBody,
    trimesh_cache: Option<(Arc<MeshData>, usize, usize, Arc<TriMeshBvh>)>,
    aabb_cache: Option<(Vec3, Quat, Aabb)>,
}

#[derive(Clone, Debug)]
struct BodyArenaEntry {
    generation: u32,
    slot: Option<BodySlot>,
}

#[derive(Clone, Debug)]
struct JointArenaEntry {
    generation: u32,
    joint: Option<StoredJoint>,
}

impl BodySlot {
    fn new(mut body: RigidBody) -> Self {
        body.rotation = normalize_quat_safe(body.rotation);
        let trimesh_cache = build_slot_bvh(&body.shape);
        let aabb = body.shape.world_aabb_with_bvh(
            body.position,
            body.rotation,
            trimesh_cache.as_ref().map(|(_, _, _, bvh)| bvh.as_ref()),
        );
        Self {
            aabb_cache: Some((body.position, body.rotation, aabb)),
            body,
            trimesh_cache,
        }
    }

    #[inline]
    fn world_aabb(&mut self) -> Aabb {
        let pos = self.body.position;
        let rot = self.body.rotation;
        if let Some((cp, cr, aabb)) = self.aabb_cache
            && cp == pos
            && cr == rot
        {
            return aabb;
        }
        let aabb = self
            .body
            .shape
            .world_aabb_with_bvh(pos, rot, self.valid_cached_bvh());
        self.aabb_cache = Some((pos, rot, aabb));
        aabb
    }

    #[inline]
    fn world_aabb_readonly(&self) -> Aabb {
        if let Some(aabb) = self.cached_unpadded_aabb() {
            return aabb;
        }
        self.body.shape.world_aabb_with_bvh(
            self.body.position,
            self.body.rotation,
            self.valid_cached_bvh(),
        )
    }

    #[inline]
    fn cached_unpadded_aabb(&self) -> Option<Aabb> {
        let (cp, cr, aabb) = self.aabb_cache?;
        (cp == self.body.position && cr == self.body.rotation).then_some(aabb)
    }

    fn refresh_bvh_if_needed(&mut self) {
        match &self.body.shape {
            PhysicsShape::TriMesh { mesh, .. } => {
                let valid = self
                    .trimesh_cache
                    .as_ref()
                    .is_some_and(|(m, vlen, ilen, _)| {
                        Arc::ptr_eq(m, mesh)
                            && *vlen == mesh.vertices.len()
                            && *ilen == mesh.indices.len()
                    });
                if !valid {
                    self.aabb_cache = None;
                    self.trimesh_cache = Some((
                        Arc::clone(mesh),
                        mesh.vertices.len(),
                        mesh.indices.len(),
                        Arc::new(TriMeshBvh::from_mesh(mesh)),
                    ));
                }
            }
            _ => {
                if self.trimesh_cache.is_some() {
                    self.aabb_cache = None;
                    self.trimesh_cache = None;
                }
            }
        }
    }

    #[inline]
    fn valid_cached_bvh(&self) -> Option<&TriMeshBvh> {
        let PhysicsShape::TriMesh { mesh, .. } = &self.body.shape else {
            return None;
        };
        let (cached_mesh, vlen, ilen, bvh) = self.trimesh_cache.as_ref()?;
        if Arc::ptr_eq(cached_mesh, mesh)
            && *vlen == mesh.vertices.len()
            && *ilen == mesh.indices.len()
        {
            Some(bvh.as_ref())
        } else {
            None
        }
    }
}

fn build_slot_bvh(shape: &PhysicsShape) -> Option<(Arc<MeshData>, usize, usize, Arc<TriMeshBvh>)> {
    if let PhysicsShape::TriMesh { mesh, .. } = shape {
        Some((
            Arc::clone(mesh),
            mesh.vertices.len(),
            mesh.indices.len(),
            Arc::new(TriMeshBvh::from_mesh(mesh)),
        ))
    } else {
        None
    }
}

struct SlotArena<'a>(&'a mut [BodyArenaEntry]);

impl BodyArenaAccess for SlotArena<'_> {
    #[inline]
    fn get_body(&self, id: RigidBodyId) -> Option<&RigidBody> {
        let entry = self.0.get(id.index())?;
        if entry.generation != id.generation() {
            return None;
        }
        entry.slot.as_ref().map(|s| &s.body)
    }

    #[inline]
    fn get_slot_body(&self, index: usize) -> Option<&RigidBody> {
        self.0.get(index)?.slot.as_ref().map(|s| &s.body)
    }

    #[inline]
    fn get_slot_body_mut(&mut self, index: usize) -> Option<&mut RigidBody> {
        self.0.get_mut(index)?.slot.as_mut().map(|s| &mut s.body)
    }

    #[inline]
    fn get_pair_mut(
        &mut self,
        a: RigidBodyId,
        b: RigidBodyId,
    ) -> Option<(&mut RigidBody, &mut RigidBody)> {
        let ia = a.index();
        let ib = b.index();
        if ia == ib {
            return None;
        }
        if ia < ib {
            let (left, right) = self.0.split_at_mut(ib);
            let ea = left.get_mut(ia)?;
            let eb = right.first_mut()?;
            if ea.generation != a.generation() || eb.generation != b.generation() {
                return None;
            }
            let sa = ea.slot.as_mut()?;
            let sb = eb.slot.as_mut()?;
            Some((&mut sa.body, &mut sb.body))
        } else {
            let (left, right) = self.0.split_at_mut(ia);
            let eb = left.get_mut(ib)?;
            let ea = right.first_mut()?;
            if ea.generation != a.generation() || eb.generation != b.generation() {
                return None;
            }
            let sa = ea.slot.as_mut()?;
            let sb = eb.slot.as_mut()?;
            Some((&mut sa.body, &mut sb.body))
        }
    }
}

#[derive(Default)]
struct PhysicsScratch {
    proxies: Vec<BroadphaseProxy>,
    broadphase_soa: BroadphaseSoa,
    candidate_pairs: Vec<(RigidBodyId, RigidBodyId)>,
    disabled_joint_pairs: Vec<(RigidBodyId, RigidBodyId)>,
    tri_scratch: TriContactScratch,
    contact_pairs: Vec<(RigidBodyId, RigidBodyId)>,
    joint_pairs: Vec<(RigidBodyId, RigidBodyId)>,
    vel_bodies: Vec<SolverVel>,
    mass_bodies: Vec<SolverMass>,
    pos_bodies: Vec<SolverPosBody>,
    pos_inertia_cache: Vec<(Quat, Mat3)>,
    prepared_contacts: PreparedContacts,
    uf_parent: Vec<usize>,
    uf_awake_dynamic: Vec<bool>,
    uf_island_can_sleep: Vec<bool>,
    /// Per body slot: distance travelled since the body's contacts were last detected.
    travel: Vec<f32>,
    /// Per body slot: distance the body is about to travel in the substep being solved.
    expected_travel: Vec<f32>,
    /// Per body slot: pose before position projection, to measure how far projection moved it.
    pre_projection: Vec<(Vec3, Quat)>,
    /// Per body slot: how far the body reaches from its origin, for travel due to rotation.
    bound_radius: Vec<f32>,
    /// Per body slot: pre-normalized orientation for the current detect pass.
    norm_rots: Vec<Quat>,
    /// Per body slot: whether the body exceeded `CONTACT_REFRESH_TRAVEL` in `MovedBodies`.
    body_moved: Vec<bool>,
    /// Manifolds of the previous detection pass, and which pair each run of them belongs to.
    prev_manifolds: Vec<ContactManifold>,
    pair_spans: Vec<PairSpan>,
    prev_pair_spans: Vec<PairSpan>,
    /// Pairs handed to the narrowphase since the world was created.
    #[cfg(test)]
    narrowphase_pairs: u64,
}

impl Clone for PhysicsScratch {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl std::fmt::Debug for PhysicsScratch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PhysicsScratch").finish_non_exhaustive()
    }
}

/// How often [`PhysicsWorld::step`] detects contacts within a step.
///
/// Every step starts with a full detection pass. The setting decides what the later substeps do.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ContactRefresh {
    /// Later substeps detect a body's contacts again only once it is about to have moved more
    /// than a centimetre since they were last detected, and reuse the rest, carrying each contact
    /// point along with its bodies. Resting piles skip most collision detection. A body that
    /// covers more than half a centimetre per substep is still checked every substep, so a
    /// contact that begins mid-step goes unseen for at most a centimetre plus one substep of
    /// travel. Geometry thinner than about a centimetre can therefore be passed at low speed
    /// where [`Self::EverySubstep`] would stop the body.
    #[default]
    MovedBodies,
    /// Every substep detects all contacts again. The most accurate setting and the costliest:
    /// the broadphase and narrowphase run once per substep whether or not anything moved.
    EverySubstep,
}

/// Deterministic 3D rigid-body physics world.
///
/// Stepping with identical `dt` sequences produces bit-identical positions, orientations, and
/// velocities on every run (no wall-clock reads, no global state, no randomized hash iteration).
#[derive(Clone, Debug)]
pub struct PhysicsWorld {
    /// Uniform world gravity acceleration in units/s² (`(0.0, -9.81, 0.0)` by default).
    pub gravity: Vec3,
    /// Target maximum integration substep duration in seconds (`1.0 / 240.0` by default).
    pub fixed_dt: f32,
    /// Maximum number of substeps executed in a single [`Self::step`] call (`8` by default).
    pub max_substeps: u32,
    /// Number of sequential-impulse velocity solver iterations per substep (`10` by default).
    pub velocity_iterations: u32,
    /// Number of nonlinear position-projection iterations per substep (`4` by default).
    pub position_iterations: u32,
    /// How often contacts are detected within a step ([`ContactRefresh::MovedBodies`] by default).
    pub contact_refresh: ContactRefresh,

    slots: Vec<BodyArenaEntry>,
    free_body_slots: Vec<u32>,
    live_bodies: usize,
    joints: Vec<JointArenaEntry>,
    free_joint_slots: Vec<u32>,
    live_joints: usize,
    manifolds: Vec<ContactManifold>,
    warm_cache: WarmStartCache,
    scratch: PhysicsScratch,
    query_bvh: QueryBvhCache,
}

impl Default for PhysicsWorld {
    fn default() -> Self {
        Self::new()
    }
}

impl PhysicsWorld {
    /// Creates an empty physics world with Earth gravity `(0.0, -9.81, 0.0)`, `fixed_dt = 1/240 s`,
    /// `max_substeps = 8`, `velocity_iterations = 10`, and `position_iterations = 4`.
    pub fn new() -> Self {
        Self {
            gravity: Vec3::new(0.0, -9.81, 0.0),
            fixed_dt: 1.0 / 240.0,
            max_substeps: 8,
            velocity_iterations: 10,
            position_iterations: 4,
            contact_refresh: ContactRefresh::default(),
            slots: Vec::new(),
            free_body_slots: Vec::new(),
            live_bodies: 0,
            joints: Vec::new(),
            free_joint_slots: Vec::new(),
            live_joints: 0,
            manifolds: Vec::new(),
            warm_cache: WarmStartCache::new(),
            scratch: PhysicsScratch::default(),
            query_bvh: QueryBvhCache::default(),
        }
    }

    /// Replaces world gravity acceleration.
    #[inline]
    #[must_use]
    pub fn with_gravity(mut self, gravity: Vec3) -> Self {
        self.gravity = gravity;
        self
    }

    /// Replaces the target fixed substep duration (`> 0.0`).
    #[inline]
    #[must_use]
    pub fn with_fixed_dt(mut self, fixed_dt: f32) -> Self {
        self.fixed_dt = fixed_dt.max(1e-5);
        self
    }

    /// Replaces the maximum substep cap per [`Self::step`] call (`>= 1`).
    #[inline]
    #[must_use]
    pub fn with_max_substeps(mut self, max_substeps: u32) -> Self {
        self.max_substeps = max_substeps.max(1);
        self
    }

    /// Replaces `(velocity_iterations, position_iterations)` per substep.
    #[inline]
    #[must_use]
    pub fn with_solver_iterations(
        mut self,
        velocity_iterations: u32,
        position_iterations: u32,
    ) -> Self {
        self.velocity_iterations = velocity_iterations.max(1);
        self.position_iterations = position_iterations;
        self
    }

    /// Sets how often contacts are detected within a step; see [`ContactRefresh`].
    #[must_use]
    pub fn with_contact_refresh(mut self, contact_refresh: ContactRefresh) -> Self {
        self.contact_refresh = contact_refresh;
        self
    }

    #[inline]
    fn slot_ref(&self, id: RigidBodyId) -> Option<&BodySlot> {
        let entry = self.slots.get(id.index())?;
        if entry.generation != id.generation() {
            return None;
        }
        entry.slot.as_ref()
    }

    #[inline]
    fn slot_mut(&mut self, id: RigidBodyId) -> Option<&mut BodySlot> {
        let entry = self.slots.get_mut(id.index())?;
        if entry.generation != id.generation() {
            return None;
        }
        entry.slot.as_mut()
    }

    /// Inserts a [`RigidBody`] into the world and returns its generational [`RigidBodyId`].
    pub fn add_body(&mut self, body: RigidBody) -> RigidBodyId {
        self.query_bvh.invalidate();
        let slot = BodySlot::new(body);
        self.live_bodies += 1;
        if let Some(index) = self.free_body_slots.pop() {
            let entry = &mut self.slots[index as usize];
            entry.slot = Some(slot);
            RigidBodyId::from_parts(index, entry.generation)
        } else {
            let index = self.slots.len() as u32;
            self.slots.push(BodyArenaEntry {
                generation: 0,
                slot: Some(slot),
            });
            RigidBodyId::from_parts(index, 0)
        }
    }

    /// Looks up a [`RigidBody`] by [`RigidBodyId`].
    #[inline]
    pub fn body(&self, id: RigidBodyId) -> Option<&RigidBody> {
        self.slot_ref(id).map(|s| &s.body)
    }

    /// Mutable access to a [`RigidBody`] by [`RigidBodyId`].
    #[inline]
    pub fn body_mut(&mut self, id: RigidBodyId) -> Option<&mut RigidBody> {
        self.query_bvh.invalidate();
        let slot = self.slot_mut(id)?;
        slot.aabb_cache = None;
        Some(&mut slot.body)
    }

    /// Removes a [`RigidBody`] (along with any joints or cached contacts attached to it), waking
    /// neighbors that were resting against it.
    pub fn remove_body(&mut self, id: RigidBodyId) -> Option<RigidBody> {
        self.query_bvh.invalidate();
        let entry = self.slots.get_mut(id.index())?;
        if entry.generation != id.generation() {
            return None;
        }
        let slot = entry.slot.take()?;
        entry.generation = entry.generation.wrapping_add(1);
        self.free_body_slots.push(id.raw());
        self.live_bodies = self.live_bodies.saturating_sub(1);
        // The empty slot must not look like a body in flight, which has contacts detected again.
        if let Some(expected) = self.scratch.expected_travel.get_mut(id.index()) {
            *expected = 0.0;
        }

        // Wake any neighbor that had a cached or active contact/joint with `id`.
        let mut neighbors_to_wake = Vec::new();
        for &(a, b) in self.warm_cache.keys() {
            if a == id {
                neighbors_to_wake.push(b);
            } else if b == id {
                neighbors_to_wake.push(a);
            }
        }
        for m in &self.manifolds {
            if m.body_a == id {
                neighbors_to_wake.push(m.body_b);
            } else if m.body_b == id {
                neighbors_to_wake.push(m.body_a);
            }
        }
        for (j_idx, j_entry) in self.joints.iter_mut().enumerate() {
            if let Some(j) = j_entry.joint {
                let (ja, jb) = j.bodies();
                if ja == id || jb == id {
                    let other = if ja == id { jb } else { ja };
                    neighbors_to_wake.push(other);
                    j_entry.joint = None;
                    j_entry.generation = j_entry.generation.wrapping_add(1);
                    self.free_joint_slots.push(j_idx as u32);
                    self.live_joints = self.live_joints.saturating_sub(1);
                }
            }
        }
        for nid in neighbors_to_wake {
            if let Some(ns) = self.slot_mut(nid) {
                ns.body.wake_up();
            }
        }

        self.manifolds.retain(|m| m.body_a != id && m.body_b != id);
        self.warm_cache.retain_without_body(id);

        Some(slot.body)
    }

    /// Iterates `(id, &RigidBody)` over all live bodies in deterministic ascending [`RigidBodyId`] order.
    pub fn bodies(&self) -> impl Iterator<Item = (RigidBodyId, &RigidBody)> + '_ {
        self.slots.iter().enumerate().filter_map(|(i, entry)| {
            entry
                .slot
                .as_ref()
                .map(|s| (RigidBodyId::from_parts(i as u32, entry.generation), &s.body))
        })
    }

    /// Iterates `(id, &mut RigidBody)` over all live bodies in deterministic ascending [`RigidBodyId`] order.
    pub fn bodies_mut(&mut self) -> impl Iterator<Item = (RigidBodyId, &mut RigidBody)> + '_ {
        self.query_bvh.invalidate();
        self.slots.iter_mut().enumerate().filter_map(|(i, entry)| {
            let generation = entry.generation;
            entry.slot.as_mut().map(|s| {
                s.aabb_cache = None;
                (RigidBodyId::from_parts(i as u32, generation), &mut s.body)
            })
        })
    }

    /// Number of live rigid bodies currently in the world.
    #[inline]
    pub fn body_count(&self) -> usize {
        self.live_bodies
    }

    fn insert_joint(&mut self, stored: StoredJoint) -> JointId {
        self.live_joints += 1;
        if let Some(index) = self.free_joint_slots.pop() {
            let entry = &mut self.joints[index as usize];
            entry.joint = Some(stored);
            JointId::from_parts(index, entry.generation)
        } else {
            let index = self.joints.len() as u32;
            self.joints.push(JointArenaEntry {
                generation: 0,
                joint: Some(stored),
            });
            JointId::from_parts(index, 0)
        }
    }

    /// Attaches a [`DistanceJoint`] between two bodies and returns its generational [`JointId`].
    pub fn add_distance_joint(&mut self, joint: DistanceJoint) -> JointId {
        if let Some(s) = self.slot_mut(joint.body_a) {
            s.body.wake_up();
        }
        if let Some(s) = self.slot_mut(joint.body_b) {
            s.body.wake_up();
        }
        self.insert_joint(StoredJoint::new_distance(joint))
    }

    /// Attaches a [`HingeJoint`] between two bodies (capturing their current relative orientation
    /// as `0.0` twist angle) and returns its generational [`JointId`].
    pub fn add_hinge_joint(&mut self, joint: HingeJoint) -> JointId {
        let rot_a = self
            .body(joint.body_a)
            .map_or(Quat::IDENTITY, |b| b.rotation);
        let rot_b = self
            .body(joint.body_b)
            .map_or(Quat::IDENTITY, |b| b.rotation);
        if let Some(s) = self.slot_mut(joint.body_a) {
            s.body.wake_up();
        }
        if let Some(s) = self.slot_mut(joint.body_b) {
            s.body.wake_up();
        }
        self.insert_joint(StoredJoint::new_hinge(joint, rot_a, rot_b))
    }

    /// Removes a joint by [`JointId`], returning `true` if it was present.
    pub fn remove_joint(&mut self, id: JointId) -> bool {
        let Some(entry) = self.joints.get_mut(id.index()) else {
            return false;
        };
        if entry.generation != id.generation() {
            return false;
        }
        if let Some(j) = entry.joint.take() {
            entry.generation = entry.generation.wrapping_add(1);
            self.free_joint_slots.push(id.raw());
            self.live_joints = self.live_joints.saturating_sub(1);
            let (a, b) = j.bodies();
            if let Some(sa) = self.slot_mut(a) {
                sa.body.wake_up();
            }
            if let Some(sb) = self.slot_mut(b) {
                sb.body.wake_up();
            }
            true
        } else {
            false
        }
    }

    /// Number of live joints currently in the world.
    #[inline]
    pub fn joint_count(&self) -> usize {
        self.live_joints
    }

    /// Total number of contact points in [`Self::contact_manifolds`].
    #[inline]
    pub fn active_contact_count(&self) -> usize {
        self.manifolds.iter().map(|m| m.points.len()).sum()
    }

    /// The [`ContactManifold`]s the last substep solved.
    ///
    /// With [`ContactRefresh::MovedBodies`] a manifold may have been detected earlier in the
    /// step than that substep: its points and penetration then describe the bodies as they were
    /// when it was detected, not where they are now.
    #[inline]
    pub fn contact_manifolds(&self) -> &[ContactManifold] {
        &self.manifolds
    }

    /// Advances the simulation by `dt` seconds using fixed substeps (`<= self.fixed_dt`, capped at
    /// `self.max_substeps`) and returns the number of substeps executed.
    pub fn step(&mut self, dt: f32) -> u32 {
        if !dt.is_finite() || dt <= 0.0 {
            return 0;
        }
        self.query_bvh.invalidate();
        let fixed_dt = self.fixed_dt.max(1e-5);
        let max_substeps = self.max_substeps.max(1);
        let max_total_dt = fixed_dt * (max_substeps as f32);
        let clamped_dt = dt.min(max_total_dt);
        let substeps = (((clamped_dt / fixed_dt) - 1e-5).ceil().max(1.0) as u32).min(max_substeps);
        let h = clamped_dt / (substeps as f32);

        for entry in &mut self.slots {
            if let Some(slot) = &mut entry.slot {
                slot.refresh_bvh_if_needed();
            }
        }

        // New slots start with no reach; the full pass below measures it before it is used.
        let slot_count = self.slots.len();
        self.scratch.travel.resize(slot_count, 0.0);
        self.scratch.expected_travel.resize(slot_count, 0.0);
        self.scratch.bound_radius.resize(slot_count, 0.0);

        let mut detect_all = true;
        for _ in 0..substeps {
            let woke_a_body = self.step_substep(h, detect_all);
            detect_all = woke_a_body || self.contact_refresh == ContactRefresh::EverySubstep;
        }

        // Clear external force and torque accumulators after integrating across all substeps of `dt`.
        for entry in &mut self.slots {
            if let Some(slot) = &mut entry.slot {
                slot.body.force_accum = Vec3::ZERO;
                slot.body.torque_accum = Vec3::ZERO;
            }
        }

        substeps
    }

    /// Advances one substep of `h` seconds. With `detect_all`, every contact is found afresh
    /// first; otherwise only bodies about to move far enough are detected again. Returns whether
    /// a sleeping body woke, which means the pairs the broadphase skipped while it slept (with
    /// static bodies and with other sleepers) need detecting.
    fn step_substep(&mut self, h: f32, detect_all: bool) -> bool {
        // 1. Semi-implicit Euler velocity integration & exponential damping, noting how far each
        //    body is about to move.
        for (i, entry) in self.slots.iter_mut().enumerate() {
            let Some(slot) = &mut entry.slot else {
                continue;
            };
            let b = &mut slot.body;
            b.rotation = normalize_quat_safe(b.rotation);
            if b.body_type == BodyType::Dynamic && !b.sleeping {
                let inv_m = b.inv_mass();
                if inv_m > 0.0 {
                    let lin_acc = self.gravity * b.gravity_scale + b.force_accum * inv_m;
                    b.linear_velocity += lin_acc * h;
                    if b.torque_accum != Vec3::ZERO {
                        b.angular_velocity += (b.world_inv_inertia() * b.torque_accum) * h;
                    }

                    let lin_damp = (-b.linear_damping.max(0.0) * h).exp();
                    let ang_damp = (-b.angular_damping.max(0.0) * h).exp();
                    b.linear_velocity *= lin_damp;
                    b.angular_velocity *= ang_damp;
                }
            }
            let moves = match b.body_type {
                BodyType::Dynamic => !b.sleeping,
                BodyType::Kinematic => true,
                BodyType::Static => false,
            };
            if let Some(expected) = self.scratch.expected_travel.get_mut(i) {
                let reach = self.scratch.bound_radius.get(i).copied().unwrap_or(0.0);
                let speed = b.linear_velocity.length() + b.angular_velocity.length() * reach;
                *expected = if moves { speed * h } else { 0.0 };
            }
        }

        // 2. Deterministic sweep-and-prune broadphase + narrowphase contact generation.
        if detect_all {
            self.detect_contacts(DetectScope::AllPairs);
        } else if self.any_body_needs_contact_refresh() {
            self.detect_contacts(DetectScope::MovedBodies);
        }

        // 3. Propagate wake across active contacts and joints.
        let woke_a_body = {
            let mut arena = SlotArena(&mut self.slots);
            propagate_wake_across_links_with_scratch(
                arena.0.len(),
                &self.scratch.contact_pairs,
                &self.scratch.joint_pairs,
                &mut arena,
                &mut self.scratch.uf_parent,
                &mut self.scratch.uf_awake_dynamic,
                &mut self.scratch.uf_island_can_sleep,
            )
        };

        self.solve_substep(h, detect_all);
        woke_a_body
    }

    /// Solves and integrates one substep against the current manifolds. `fresh_contacts` says
    /// all of them were detected at the bodies' current positions.
    fn solve_substep(&mut self, h: f32, fresh_contacts: bool) {
        // 4. Precompute flat body velocity & world inverse-inertia state once per substep, then
        //    pre-step contacts (warm-starting) and joints.
        let vel_cap = self.slots.len().next_power_of_two();
        self.scratch.vel_bodies.clear();
        self.scratch.vel_bodies.reserve(vel_cap);
        self.scratch.mass_bodies.clear();
        self.scratch.mass_bodies.reserve(self.slots.len());
        for entry in &self.slots {
            if let Some(slot) = &entry.slot {
                let b = &slot.body;
                let inv_mass = b.solver_inv_mass();
                let inv_inertia = if inv_mass > 0.0 {
                    Mat3A::from(b.solver_world_inv_inertia())
                } else {
                    Mat3A::ZERO
                };
                self.scratch.vel_bodies.push(SolverVel {
                    lin_vel: Vec4::from((b.linear_velocity, 0.0)),
                    ang_vel: Vec4::from((b.angular_velocity, 0.0)),
                });
                self.scratch.mass_bodies.push(SolverMass {
                    position: b.position,
                    inv_mass,
                    rotation: b.rotation,
                    restitution: b.restitution,
                    friction: b.friction,
                    sleeping_or_non_dynamic: b.sleeping || b.body_type != BodyType::Dynamic,
                    alive: true,
                    inv_inertia,
                });
            } else {
                self.scratch.vel_bodies.push(SolverVel::default());
                self.scratch.mass_bodies.push(SolverMass::default());
            }
        }
        self.scratch
            .vel_bodies
            .resize(vel_cap, SolverVel::default());

        pre_step_contacts_into(
            &self.manifolds,
            fresh_contacts,
            &self.warm_cache,
            &self.scratch.mass_bodies,
            &mut self.scratch.vel_bodies,
            &mut self.scratch.prepared_contacts,
        );

        if self.live_joints > 0 {
            for joint in self.joints.iter_mut().filter_map(|e| e.joint.as_mut()) {
                let (ja, jb) = joint.bodies();
                let ia = ja.index();
                let ib = jb.index();
                if let Some(ea) = self.slots.get_mut(ia)
                    && ea.generation == ja.generation()
                    && let Some(sa) = &mut ea.slot
                    && let Some(va) = self.scratch.vel_bodies.get(ia)
                {
                    sa.body.linear_velocity = va.lin_vel.truncate();
                    sa.body.angular_velocity = va.ang_vel.truncate();
                }
                if let Some(eb) = self.slots.get_mut(ib)
                    && eb.generation == jb.generation()
                    && let Some(sb) = &mut eb.slot
                    && let Some(vb) = self.scratch.vel_bodies.get(ib)
                {
                    sb.body.linear_velocity = vb.lin_vel.truncate();
                    sb.body.angular_velocity = vb.ang_vel.truncate();
                }
                let (Some(sa), Some(sb)) = (
                    self.slots
                        .get(ia)
                        .filter(|e| e.generation == ja.generation())
                        .and_then(|e| e.slot.as_ref()),
                    self.slots
                        .get(ib)
                        .filter(|e| e.generation == jb.generation())
                        .and_then(|e| e.slot.as_ref()),
                ) else {
                    continue;
                };
                joint.pre_step(&sa.body, &sb.body);
            }
        }

        // 5. Iterative Projected Gauss-Seidel velocity solver.
        let vel_iters = self.velocity_iterations.max(1);
        for iter in 0..vel_iters {
            if self.live_joints > 0 {
                let mut arena = SlotArena(&mut self.slots);
                for joint in self.joints.iter_mut().filter_map(|e| e.joint.as_mut()) {
                    let (ja, jb) = joint.bodies();
                    let ia = ja.index();
                    let ib = jb.index();
                    if let Some((ba, bb)) = arena.get_pair_mut(ja, jb) {
                        if let Some(va) = self.scratch.vel_bodies.get(ia) {
                            ba.linear_velocity = va.lin_vel.truncate();
                            ba.angular_velocity = va.ang_vel.truncate();
                        }
                        if let Some(vb) = self.scratch.vel_bodies.get(ib) {
                            bb.linear_velocity = vb.lin_vel.truncate();
                            bb.angular_velocity = vb.ang_vel.truncate();
                        }
                        joint.solve_velocity(ba, bb, h);
                        if let Some(va) = self.scratch.vel_bodies.get_mut(ia) {
                            va.lin_vel = Vec4::from((ba.linear_velocity, 0.0));
                            va.ang_vel = Vec4::from((ba.angular_velocity, 0.0));
                        }
                        if let Some(vb) = self.scratch.vel_bodies.get_mut(ib) {
                            vb.lin_vel = Vec4::from((bb.linear_velocity, 0.0));
                            vb.ang_vel = Vec4::from((bb.angular_velocity, 0.0));
                        }
                    }
                }
            }
            solve_contacts_velocity_iteration(
                &mut self.scratch.prepared_contacts,
                &mut self.scratch.vel_bodies,
                iter % 2 == 1,
            );
        }

        for (entry, vb) in self.slots.iter_mut().zip(self.scratch.vel_bodies.iter()) {
            if let Some(slot) = &mut entry.slot {
                slot.body.linear_velocity = vb.lin_vel.truncate();
                slot.body.angular_velocity = vb.ang_vel.truncate();
            }
        }

        refresh_warm_cache(
            &self.scratch.prepared_contacts,
            &self.manifolds,
            &mut self.warm_cache,
            &self.scratch.mass_bodies,
        );

        // 6. Position and quaternion orientation integration (`dq = 0.5 * Quat(w, 0) * q`),
        //    noting how far each body's surface can have moved.
        for (i, entry) in self.slots.iter_mut().enumerate() {
            let Some(slot) = &mut entry.slot else {
                continue;
            };
            let b = &mut slot.body;
            let moves = match b.body_type {
                BodyType::Dynamic => !b.sleeping,
                BodyType::Kinematic => true,
                BodyType::Static => false,
            };
            if moves {
                b.position += b.linear_velocity * h;
                let w = b.angular_velocity;
                let dq = Quat::from_xyzw(w.x, w.y, w.z, 0.0) * b.rotation;
                b.rotation = normalize_quat_safe(b.rotation + dq * (0.5 * h));

                let reach = self.scratch.bound_radius.get(i).copied().unwrap_or(0.0);
                let speed = b.linear_velocity.length() + w.length() * reach;
                Self::add_travel(&mut self.scratch.travel, i, speed * h);
            }
        }

        // 7. Split-impulse / Baumgarte nonlinear position projection (`slop = 0.005`, `beta = 0.22`).
        //    Projection moves bodies too, which counts toward their travel.
        if self.position_iterations > 0
            && (!self.scratch.prepared_contacts.is_empty() || self.live_joints > 0)
        {
            let track_projection = self.contact_refresh == ContactRefresh::MovedBodies;
            if track_projection && self.live_joints > 0 {
                self.scratch.pre_projection.clear();
                self.scratch
                    .pre_projection
                    .extend(self.slots.iter().map(|entry| {
                        entry
                            .slot
                            .as_ref()
                            .map_or((Vec3::ZERO, Quat::IDENTITY), |slot| {
                                (slot.body.position, slot.body.rotation)
                            })
                    }));
            }

            let invalid_quat = Quat::from_xyzw(f32::NAN, 0.0, 0.0, 0.0);
            self.scratch.pos_bodies.clear();
            self.scratch.pos_bodies.reserve(self.slots.len());
            self.scratch.pos_inertia_cache.clear();
            self.scratch
                .pos_inertia_cache
                .resize(self.slots.len(), (invalid_quat, Mat3::ZERO));
            for entry in &self.slots {
                if let Some(slot) = &entry.slot {
                    let b = &slot.body;
                    self.scratch.pos_bodies.push(SolverPosBody {
                        position: b.position,
                        epoch: 1,
                        rotation: b.rotation,
                        local_inv_inertia: b.local_inv_inertia(),
                    });
                } else {
                    self.scratch.pos_bodies.push(SolverPosBody::default());
                }
            }
            reset_position_solver_epochs(&mut self.scratch.prepared_contacts);

            for iter in 0..self.position_iterations {
                if self.live_joints > 0 {
                    let mut arena = SlotArena(&mut self.slots);
                    for joint in self.joints.iter().filter_map(|e| e.joint.as_ref()) {
                        let (ja, jb) = joint.bodies();
                        let ia = ja.index();
                        let ib = jb.index();
                        if let Some((ba, bb)) = arena.get_pair_mut(ja, jb) {
                            if let Some(pa) = self.scratch.pos_bodies.get(ia) {
                                ba.position = pa.position;
                                ba.rotation = pa.rotation;
                            }
                            if let Some(pb) = self.scratch.pos_bodies.get(ib) {
                                bb.position = pb.position;
                                bb.rotation = pb.rotation;
                            }
                            joint.solve_position(ba, bb);
                            if let Some(pa) = self.scratch.pos_bodies.get_mut(ia)
                                && (pa.position != ba.position || pa.rotation != ba.rotation)
                            {
                                pa.position = ba.position;
                                pa.rotation = ba.rotation;
                                pa.epoch = pa.epoch.wrapping_add(1);
                            }
                            if let Some(pb) = self.scratch.pos_bodies.get_mut(ib)
                                && (pb.position != bb.position || pb.rotation != bb.rotation)
                            {
                                pb.position = bb.position;
                                pb.rotation = bb.rotation;
                                pb.epoch = pb.epoch.wrapping_add(1);
                            }
                        }
                    }
                }
                solve_contacts_position_iteration(
                    &mut self.scratch.prepared_contacts,
                    &self.manifolds,
                    &mut self.scratch.pos_bodies,
                    &mut self.scratch.pos_inertia_cache,
                    iter % 2 == 1,
                );
            }

            for (i, (entry, pb)) in self
                .slots
                .iter_mut()
                .zip(self.scratch.pos_bodies.iter())
                .enumerate()
            {
                if pb.epoch == 1 {
                    continue;
                }
                let Some(slot) = &mut entry.slot else {
                    continue;
                };
                if track_projection {
                    let (pre_pos, pre_rot) = if self.live_joints > 0 {
                        self.scratch
                            .pre_projection
                            .get(i)
                            .copied()
                            .unwrap_or((slot.body.position, slot.body.rotation))
                    } else {
                        (slot.body.position, slot.body.rotation)
                    };
                    if pb.position != pre_pos || pb.rotation != pre_rot {
                        let now = pb.rotation;
                        let turn = 2.0 * (now - pre_rot).length().min((now + pre_rot).length());
                        let reach = self.scratch.bound_radius.get(i).copied().unwrap_or(0.0);
                        let moved = (pb.position - pre_pos).length() + turn * reach;
                        Self::add_travel(&mut self.scratch.travel, i, moved);
                    }
                }
                slot.body.position = pb.position;
                slot.body.rotation = pb.rotation;
            }
        }

        // 8. Connected-island sleep detection.
        let slot_len = self.slots.len();
        let mut arena = SlotArena(&mut self.slots);
        update_island_sleeping_with_scratch(
            slot_len,
            &self.scratch.contact_pairs,
            &self.scratch.joint_pairs,
            h,
            &mut arena,
            &mut self.scratch.uf_parent,
            &mut self.scratch.uf_awake_dynamic,
            &mut self.scratch.uf_island_can_sleep,
        );
    }

    /// Casts `ray` up to `max_distance` against all rigid bodies (optionally skipping `exclude`),
    /// returning the closest [`PhysicsRayHit`].
    pub fn raycast(
        &self,
        ray: &Ray,
        max_distance: f32,
        exclude: Option<RigidBodyId>,
    ) -> Option<PhysicsRayHit> {
        if !max_distance.is_finite() || max_distance < 0.0 || ray.dir.length_squared() < 1e-12 {
            return None;
        }
        let unit_ray = Ray::new(ray.origin, ray.dir);
        let mut best_limit = max_distance;
        let mut best: Option<PhysicsRayHit> = None;

        if self.live_bodies >= QUERY_BVH_MIN_BODIES {
            return self.raycast_bvh(&unit_ray, max_distance, exclude);
        }

        for (i, entry) in self.slots.iter().enumerate() {
            let Some(slot) = &entry.slot else {
                continue;
            };
            let id = RigidBodyId::from_parts(i as u32, entry.generation);
            if exclude == Some(id) {
                continue;
            }
            if let Some((dist, point, normal)) = raycast_shape(
                &unit_ray,
                best_limit,
                &slot.body.shape,
                slot.body.position,
                slot.body.rotation,
                slot.valid_cached_bvh(),
                slot.cached_unpadded_aabb(),
            ) {
                let wins = match best {
                    None => true,
                    Some(prev) => dist < prev.distance || (dist <= prev.distance && id < prev.body),
                };
                if wins {
                    best_limit = dist;
                    best = Some(PhysicsRayHit {
                        body: id,
                        distance: dist,
                        point,
                        normal,
                    });
                }
            }
        }

        best
    }

    /// Continuously sweeps a sphere of `radius` from `origin` along `dir` up to `max_distance`
    /// (optionally skipping `exclude`), returning the earliest time-of-impact [`SweepHit`].
    pub fn sweep_sphere(
        &self,
        origin: Vec3,
        radius: f32,
        dir: Vec3,
        max_distance: f32,
        exclude: Option<RigidBodyId>,
    ) -> Option<SweepHit> {
        if !max_distance.is_finite() || max_distance < 0.0 {
            return None;
        }
        let dir_len = dir.length();
        if dir_len <= 1e-12 {
            return None;
        }
        let unit_dir = dir / dir_len;
        let r = radius.abs();

        let mut best_limit = max_distance;
        let mut best: Option<SweepHit> = None;

        if self.live_bodies >= QUERY_BVH_MIN_BODIES {
            return self.sweep_sphere_bvh(origin, r, unit_dir, max_distance, exclude);
        }

        for (i, entry) in self.slots.iter().enumerate() {
            let Some(slot) = &entry.slot else {
                continue;
            };
            let id = RigidBodyId::from_parts(i as u32, entry.generation);
            if exclude == Some(id) {
                continue;
            }
            if let Some((dist, point, normal)) = sweep_sphere_shape(
                origin,
                r,
                unit_dir,
                best_limit,
                &slot.body.shape,
                slot.body.position,
                slot.body.rotation,
                slot.valid_cached_bvh(),
                slot.cached_unpadded_aabb(),
            ) {
                let wins = match best {
                    None => true,
                    Some(prev) => dist < prev.distance || (dist <= prev.distance && id < prev.body),
                };
                if wins {
                    best_limit = dist;
                    let toi = if max_distance > 1e-8 {
                        (dist / max_distance).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    best = Some(SweepHit {
                        body: id,
                        distance: dist,
                        toi,
                        point,
                        normal,
                        center_at_hit: origin + unit_dir * dist,
                    });
                }
            }
        }

        best
    }

    /// Executes a kinematic collide-and-slide character movement step for an upright `+Y` capsule of
    /// `(radius, half_height)` starting at `position` with `desired_displacement`.
    ///
    /// Surfaces whose outward normal satisfies `normal.y >= max_slope_cos` mark the character
    /// `grounded` and update `ground_normal`.
    pub fn move_character(
        &self,
        position: Vec3,
        radius: f32,
        half_height: f32,
        desired_displacement: Vec3,
        max_slope_cos: f32,
    ) -> CharacterMoveResult {
        const SKIN_WIDTH: f32 = 0.002;
        const MAX_SLIDE_BOUNCES: usize = 3;

        let r = radius.abs().max(1e-4);
        let hh = half_height.abs();
        let mut pos = position;
        let mut grounded = false;
        let mut ground_normal = Vec3::Y;

        // 1. Initial overlap depenetration at starting pose.
        self.depenetrate_character_capsule(
            &mut pos,
            r,
            hh,
            SKIN_WIDTH,
            max_slope_cos,
            &mut grounded,
            &mut ground_normal,
        );

        // 2. Iterative collide-and-slide along `desired_displacement`.
        let mut remaining = desired_displacement;
        let mut prev_slide_normal: Option<Vec3> = None;
        let sample_count = if hh <= 1e-5 {
            1_usize
        } else {
            (((2.0 * hh) / r).ceil() as usize + 1).clamp(2, 7)
        };

        for _ in 0..MAX_SLIDE_BOUNCES {
            let dist = remaining.length();
            if dist <= 1e-6 {
                break;
            }
            let unit_dir = remaining / dist;

            // Sweep multi-sphere cover of the upright capsule shaft + hemispheres.
            let mut earliest: Option<SweepHit> = None;
            let search_dist = dist + SKIN_WIDTH;
            for s_idx in 0..sample_count {
                let frac = if sample_count == 1 {
                    0.5
                } else {
                    s_idx as f32 / (sample_count - 1) as f32
                };
                let y_off = -hh + 2.0 * hh * frac;
                let limit = earliest.map_or(search_dist, |h| h.distance);
                if let Some(hit) =
                    self.sweep_sphere(pos + Vec3::Y * y_off, r, unit_dir, limit, None)
                    && earliest.is_none_or(|prev| hit.distance < prev.distance)
                {
                    earliest = Some(hit);
                }
            }

            let Some(hit) = earliest else {
                pos += remaining;
                break;
            };

            let safe_advance = (hit.distance - SKIN_WIDTH).max(0.0).min(dist);
            pos += unit_dir * safe_advance;

            let mut slide_n = hit.normal.normalize_or(-unit_dir);
            if slide_n.y >= max_slope_cos {
                grounded = true;
                ground_normal = slide_n;
            } else if grounded && slide_n.y < max_slope_cos && slide_n.y > -0.2 {
                // Keep steep walls purely horizontal when grounded so the player doesn't climb unwalkable walls.
                let horiz = Vec3::new(slide_n.x, 0.0, slide_n.z);
                if horiz.length_squared() > 1e-6 {
                    slide_n = horiz.normalize();
                }
            }

            let leftover = unit_dir * (dist - safe_advance);
            let inward = leftover.dot(slide_n).min(0.0);
            let mut next_rem = leftover - slide_n * inward;

            // Two-plane crease handling to prevent acute-corner oscillation.
            if let Some(n_prev) = prev_slide_normal
                && next_rem.dot(n_prev) < -1e-4
            {
                let crease = n_prev.cross(slide_n).normalize_or_zero();
                next_rem = crease * leftover.dot(crease);
            }
            prev_slide_normal = Some(slide_n);
            remaining = next_rem;
        }

        // 3. Final exact capsule depenetration & downward ground contact probe.
        self.depenetrate_character_capsule(
            &mut pos,
            r,
            hh,
            SKIN_WIDTH * 0.5,
            max_slope_cos,
            &mut grounded,
            &mut ground_normal,
        );

        if !grounded {
            let probe_dist = 0.03 + SKIN_WIDTH * 2.0;
            if let Some(floor_hit) =
                self.sweep_sphere(pos - Vec3::Y * hh, r * 0.98, Vec3::NEG_Y, probe_dist, None)
                && floor_hit.normal.y >= max_slope_cos
            {
                grounded = true;
                ground_normal = floor_hit.normal;
            }
        }

        CharacterMoveResult {
            position: pos,
            eye_position: pos,
            grounded,
            ground_normal,
            stepped: false,
        }
    }

    fn depenetrate_character_capsule(
        &self,
        pos: &mut Vec3,
        r: f32,
        hh: f32,
        skin: f32,
        max_slope_cos: f32,
        grounded: &mut bool,
        ground_normal: &mut Vec3,
    ) {
        let cap_shape = PhysicsShape::Capsule {
            radius: r + skin,
            half_height: hh,
        };
        let sentinel_id = RigidBodyId::SENTINEL;
        let mut manifolds = Vec::new();
        let mut tri_scratch = TriContactScratch::default();
        let mut candidates = Vec::new();
        let use_bvh = self.live_bodies >= QUERY_BVH_MIN_BODIES;
        let bvh = use_bvh.then(|| self.query_bvh.get_or_build(&self.slots));

        for _ in 0..4 {
            let query_aabb = Aabb {
                min: *pos - Vec3::new(r + skin, hh + r + skin, r + skin),
                max: *pos + Vec3::new(r + skin, hh + r + skin, r + skin),
            };
            manifolds.clear();
            if let Some(bvh) = bvh {
                candidates.clear();
                bvh.query_aabb(&query_aabb, |entry| candidates.push(entry));
                candidates.sort_unstable_by_key(|e| e.slot_index);
                for bvh_entry in &candidates {
                    let Some(slot) = self
                        .slots
                        .get(bvh_entry.slot_index as usize)
                        .and_then(|e| e.slot.as_ref())
                    else {
                        continue;
                    };
                    collide_shapes_into_with_scratch(
                        ShapeQueryRef {
                            id: sentinel_id,
                            shape: &cap_shape,
                            pos: *pos,
                            rot: Quat::IDENTITY,
                            bvh: None,
                            world_aabb: Some(query_aabb),
                        },
                        ShapeQueryRef {
                            id: RigidBodyId::from_parts(bvh_entry.slot_index, bvh_entry.generation),
                            shape: &slot.body.shape,
                            pos: slot.body.position,
                            rot: slot.body.rotation,
                            bvh: slot.valid_cached_bvh(),
                            world_aabb: Some(bvh_entry.aabb),
                        },
                        &mut manifolds,
                        &mut tri_scratch,
                    );
                }
            } else {
                for (i, entry) in self.slots.iter().enumerate() {
                    let Some(slot) = &entry.slot else {
                        continue;
                    };
                    let b_aabb = slot.world_aabb_readonly();
                    if query_aabb.min.x > b_aabb.max.x
                        || query_aabb.max.x < b_aabb.min.x
                        || query_aabb.min.y > b_aabb.max.y
                        || query_aabb.max.y < b_aabb.min.y
                        || query_aabb.min.z > b_aabb.max.z
                        || query_aabb.max.z < b_aabb.min.z
                    {
                        continue;
                    }
                    collide_shapes_into_with_scratch(
                        ShapeQueryRef {
                            id: sentinel_id,
                            shape: &cap_shape,
                            pos: *pos,
                            rot: Quat::IDENTITY,
                            bvh: None,
                            world_aabb: Some(query_aabb),
                        },
                        ShapeQueryRef {
                            id: RigidBodyId::from_parts(i as u32, entry.generation),
                            shape: &slot.body.shape,
                            pos: slot.body.position,
                            rot: slot.body.rotation,
                            bvh: slot.valid_cached_bvh(),
                            world_aabb: Some(b_aabb),
                        },
                        &mut manifolds,
                        &mut tri_scratch,
                    );
                }
            }

            if manifolds.is_empty() {
                break;
            }
            let mut moved = false;
            for m in &manifolds {
                let max_pen = m
                    .points
                    .iter()
                    .map(|p| p.penetration)
                    .fold(0.0_f32, f32::max);
                if max_pen > 1e-5 {
                    // `m.normal` points Character (`A`) -> Obstacle (`B`), so `-m.normal` pushes out!
                    let push_out_n = -m.normal;
                    *pos += push_out_n * max_pen;
                    if push_out_n.y >= max_slope_cos {
                        *grounded = true;
                        *ground_normal = push_out_n;
                    }
                    moved = true;
                }
            }
            if !moved {
                break;
            }
        }
    }

    /// Samples a single raycast vehicle suspension wheel mounted on `chassis_id` at `attach_world`
    /// casting along `down_world` for up to `rest_length + wheel_radius`.
    pub fn sample_vehicle_wheel(
        &self,
        chassis_id: RigidBodyId,
        attach_world: Vec3,
        down_world: Vec3,
        rest_length: f32,
        wheel_radius: f32,
        stiffness: f32,
        damping: f32,
        chassis_vel_at_wheel: Vec3,
    ) -> WheelSuspensionSample {
        let rest = rest_length.max(0.0);
        let radius = wheel_radius.max(0.0);
        let down = down_world.normalize_or(Vec3::NEG_Y);
        let max_ray = rest + radius;
        let ray = Ray::new(attach_world, down);

        let Some(hit) = self.raycast(&ray, max_ray, Some(chassis_id)) else {
            return WheelSuspensionSample {
                grounded: false,
                contact_body: None,
                contact_point: attach_world + down * max_ray,
                contact_normal: -down,
                suspension_length: rest,
                compression: 0.0,
                force_magnitude: 0.0,
                force: Vec3::ZERO,
            };
        };

        let suspension_length = (hit.distance - radius).clamp(0.0, rest);
        let compression = (rest - suspension_length).max(0.0);
        let ground_vel = self
            .body(hit.body)
            .map_or(Vec3::ZERO, |b| b.velocity_at_point(hit.point));
        let rel_vel_n = (chassis_vel_at_wheel - ground_vel).dot(hit.normal);
        let force_magnitude =
            (stiffness.max(0.0) * compression - damping.max(0.0) * rel_vel_n).max(0.0);

        WheelSuspensionSample {
            grounded: true,
            contact_body: Some(hit.body),
            contact_point: hit.point,
            contact_normal: hit.normal,
            suspension_length,
            compression,
            force_magnitude,
            force: hit.normal * force_magnitude,
        }
    }

    /// Synchronizes `transform.position` and `transform.rotation` in `scene` for every live
    /// [`RigidBody`] whose [`RigidBody::scene_node`] is `Some(node_id)`.
    pub fn sync_to_scene(&self, scene: &mut Scene) {
        for entry in &self.slots {
            if let Some(slot) = &entry.slot
                && let Some(node_id) = slot.body.scene_node
                && let Some(transform) = scene.transform_mut(node_id)
            {
                transform.position = slot.body.position;
                transform.rotation = slot.body.rotation;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::f32::consts::{FRAC_PI_4, TAU};
    use std::sync::Arc;

    use glam::{Quat, Vec3};
    use relic_core::{BoxGeometry, Mesh, MeshData, Ray, Scene, StandardMaterial, Vertex};

    use crate::{
        BodyType, ColliderMaterial, DistanceJoint, HingeJoint, PhysicsShape, PhysicsWorld,
        RigidBody, RigidBodyId, collide_shapes,
    };

    /// Builds a concave parabolic bowl `MeshData` (`y = 0.35 * (x² + z²)`, radius `0..=2.4`)
    /// with upward-facing interior counter-clockwise triangles.
    fn build_concave_bowl_mesh(rings: u32, slices: u32) -> Arc<MeshData> {
        let max_r = 2.4_f32;
        let mut vertices = Vec::new();
        let mut indices = Vec::new();

        // Center bottom vertex at (0, 0, 0).
        vertices.push(Vertex::new([0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.5, 0.5]));

        for ring in 1..=rings {
            let r = max_r * (ring as f32 / rings as f32);
            let y = 0.35 * r * r;
            for s in 0..slices {
                let theta = (s as f32 / slices as f32) * TAU;
                let (sin_t, cos_t) = theta.sin_cos();
                let x = r * cos_t;
                let z = r * sin_t;
                // Inward/upward normal of `y - 0.35*(x^2 + z^2) = 0` is `(-0.7x, 1, -0.7z)`.
                let n = Vec3::new(-0.7 * x, 1.0, -0.7 * z).normalize();
                vertices.push(Vertex::new(
                    [x, y, z],
                    n.to_array(),
                    [0.5 + 0.5 * cos_t, 0.5 + 0.5 * sin_t],
                ));
            }
        }

        // Inner fan around vertex 0 (CCW looking down -Y so front normal points +Y).
        for s in 0..slices {
            let curr = 1 + s as u16;
            let next = 1 + ((s + 1) % slices) as u16;
            indices.extend_from_slice(&[0, next, curr]);
        }

        // Quad rings 1..rings.
        for ring in 1..rings {
            let inner_base = 1 + (ring - 1) * slices;
            let outer_base = 1 + ring * slices;
            for s in 0..slices {
                let s_next = (s + 1) % slices;
                let i0 = (inner_base + s) as u16;
                let i1 = (inner_base + s_next) as u16;
                let o0 = (outer_base + s) as u16;
                let o1 = (outer_base + s_next) as u16;
                indices.extend_from_slice(&[i0, i1, o1, i0, o1, o0]);
            }
        }

        Arc::new(MeshData::new(vertices, indices))
    }

    fn build_chaotic_world() -> (PhysicsWorld, Vec<RigidBodyId>) {
        let mut world = PhysicsWorld::new();

        // Arena floor and 4 containment walls.
        world.add_body(
            RigidBody::fixed(PhysicsShape::box_shape(Vec3::new(8.0, 0.5, 8.0)))
                .with_xyz(0.0, -0.5, 0.0),
        );
        world.add_body(
            RigidBody::fixed(PhysicsShape::box_shape(Vec3::new(0.5, 4.0, 8.0)))
                .with_xyz(-6.5, 3.5, 0.0),
        );
        world.add_body(
            RigidBody::fixed(PhysicsShape::box_shape(Vec3::new(0.5, 4.0, 8.0)))
                .with_xyz(6.5, 3.5, 0.0),
        );
        world.add_body(
            RigidBody::fixed(PhysicsShape::box_shape(Vec3::new(8.0, 4.0, 0.5)))
                .with_xyz(0.0, 3.5, -6.5),
        );
        world.add_body(
            RigidBody::fixed(PhysicsShape::box_shape(Vec3::new(8.0, 4.0, 0.5)))
                .with_xyz(0.0, 3.5, 6.5),
        );

        let mut dynamic_ids = Vec::with_capacity(20);
        for i in 0..20_u32 {
            let fi = i as f32;
            let shape = match i % 3 {
                0 => PhysicsShape::sphere(0.35 + 0.03 * ((i % 4) as f32)),
                1 => PhysicsShape::box_shape(Vec3::new(0.38, 0.32, 0.42)),
                _ => PhysicsShape::capsule(0.26, 0.32),
            };
            let angle = fi * 0.73;
            let r = 1.2 + (i % 5) as f32 * 0.65;
            let pos = Vec3::new(
                r * angle.cos(),
                1.0 + (i / 4) as f32 * 0.95,
                r * angle.sin(),
            );
            let vel = Vec3::new(
                -pos.x * 1.4 + (fi * 1.1).sin() * 2.0,
                -0.5,
                -pos.z * 1.4 + (fi * 1.7).cos() * 2.0,
            );
            let ang_vel = Vec3::new((fi * 0.9).sin(), (fi * 1.3).cos(), -0.6) * 2.5;
            let rot = Quat::from_euler(glam::EulerRot::YXZ, fi * 0.4, fi * 0.25, fi * 0.15);

            let id = world.add_body(
                RigidBody::dynamic(shape, 1.0 + 0.2 * ((i % 3) as f32))
                    .with_position(pos)
                    .with_rotation(rot)
                    .with_velocity(vel)
                    .with_angular_velocity(ang_vel)
                    .with_restitution(0.2 + 0.15 * ((i % 4) as f32))
                    .with_friction(0.45),
            );
            dynamic_ids.push(id);
        }

        // Link two pairs with joints so joints participate in the determinism check too.
        world.add_distance_joint(DistanceJoint::rope(
            dynamic_ids[0],
            Vec3::ZERO,
            dynamic_ids[1],
            Vec3::ZERO,
            2.2,
        ));
        world.add_hinge_joint(HingeJoint::new(
            dynamic_ids[2],
            Vec3::new(0.4, 0.0, 0.0),
            Vec3::Y,
            dynamic_ids[3],
            Vec3::new(-0.4, 0.0, 0.0),
            Vec3::Y,
        ));

        (world, dynamic_ids)
    }

    fn vec3_bits(v: Vec3) -> [u32; 3] {
        [v.x.to_bits(), v.y.to_bits(), v.z.to_bits()]
    }

    fn quat_bits(q: Quat) -> [u32; 4] {
        [q.x.to_bits(), q.y.to_bits(), q.z.to_bits(), q.w.to_bits()]
    }

    #[test]
    fn twenty_body_chaotic_world_is_bit_exact_deterministic_over_300_steps() {
        let (mut world_a, ids_a) = build_chaotic_world();
        let (mut world_b, ids_b) = build_chaotic_world();
        assert_eq!(ids_a, ids_b);

        for step_idx in 0..300_u32 {
            let dt = match step_idx % 4 {
                0 => 1.0 / 60.0,
                1 => 1.0 / 75.0,
                2 => 1.0 / 50.0,
                _ => 1.0 / 120.0,
            };
            let sub_a = world_a.step(dt);
            let sub_b = world_b.step(dt);
            assert_eq!(sub_a, sub_b);
        }

        for id in ids_a {
            let ba = world_a.body(id).expect("body in world_a");
            let bb = world_b.body(id).expect("body in world_b");
            assert_eq!(
                vec3_bits(ba.position),
                vec3_bits(bb.position),
                "position bit mismatch on {id:?}: {:?} vs {:?}",
                ba.position,
                bb.position
            );
            assert_eq!(
                quat_bits(ba.rotation),
                quat_bits(bb.rotation),
                "rotation bit mismatch on {id:?}: {:?} vs {:?}",
                ba.rotation,
                bb.rotation
            );
            assert_eq!(
                vec3_bits(ba.linear_velocity),
                vec3_bits(bb.linear_velocity),
                "linear_velocity bit mismatch on {id:?}"
            );
            assert_eq!(
                vec3_bits(ba.angular_velocity),
                vec3_bits(bb.angular_velocity),
                "angular_velocity bit mismatch on {id:?}"
            );
            assert!(ba.position.is_finite());
            assert!(ba.position.y > -0.2, "body {id:?} tunneled below floor");
        }
    }

    #[test]
    fn five_box_vertical_stack_settles_stably_within_tolerance() {
        let mut world = PhysicsWorld::new();
        // Static floor with top surface at y = 0.0.
        world.add_body(
            RigidBody::fixed(PhysicsShape::box_shape(Vec3::new(10.0, 0.5, 10.0)))
                .with_xyz(0.0, -0.5, 0.0)
                .with_restitution(0.0)
                .with_friction(0.8),
        );

        // Stack 5 unit 1x1x1 dynamic boxes slightly separated above y = 0.5..4.5 so they fall into contact.
        let mut boxes = Vec::new();
        for i in 0..5_usize {
            let start_y = 0.52 + (i as f32) * 1.03;
            let id = world.add_body(
                RigidBody::dynamic(PhysicsShape::cube(0.5), 1.0)
                    .with_xyz(0.0, start_y, 0.0)
                    .with_restitution(0.0)
                    .with_friction(0.8),
            );
            boxes.push(id);
        }

        // Step 3.0 simulated seconds (180 frames at 60 Hz).
        for _ in 0..180 {
            world.step(1.0 / 60.0);
        }

        for (i, &id) in boxes.iter().enumerate() {
            let b = world.body(id).expect("stacked box");
            let expected_y = 0.5 + (i as f32);
            assert!(
                (b.position.y - expected_y).abs() <= 0.05,
                "box {i} settled at y = {}, expected {expected_y} ± 0.05",
                b.position.y
            );
            assert!(
                b.position.x.abs() < 0.03 && b.position.z.abs() < 0.03,
                "box {i} drifted laterally: {:?}",
                b.position
            );
            let up = b.rotation * Vec3::Y;
            assert!(
                up.y > 0.995,
                "box {i} tilted away from upright: up = {up:?}"
            );
            assert!(
                b.linear_velocity.length() < 0.05,
                "box {i} failed to settle: vel = {:?}",
                b.linear_velocity
            );
        }
    }

    #[test]
    fn restitution_bounces_elastic_sphere_vs_inelastic_and_friction_halts_sliding_box() {
        // 1. Elastic (e = 0.9) vs inelastic (e = 0.0) sphere drop from y = 3.0 (radius 0.5 -> fall 2.5m).
        let run_drop = |restitution: f32| -> (f32, f32) {
            let mut world = PhysicsWorld::new();
            world.add_body(
                RigidBody::fixed(PhysicsShape::box_shape(Vec3::new(5.0, 0.5, 5.0)))
                    .with_xyz(0.0, -0.5, 0.0)
                    .with_restitution(restitution),
            );
            let ball = world.add_body(
                RigidBody::dynamic(PhysicsShape::sphere(0.5), 1.0)
                    .with_xyz(0.0, 3.0, 0.0)
                    .with_restitution(restitution)
                    .with_damping(0.0, 0.0),
            );
            let mut touched_ground = false;
            let mut peak_after_bounce = 0.5_f32;
            for _ in 0..180 {
                world.step(1.0 / 60.0);
                let b = world.body(ball).expect("ball");
                if b.position.y <= 0.6 && b.linear_velocity.y >= 0.0 {
                    touched_ground = true;
                }
                if touched_ground {
                    peak_after_bounce = peak_after_bounce.max(b.position.y);
                }
            }
            let final_y = world.body(ball).expect("ball").position.y;
            (peak_after_bounce, final_y)
        };

        let (elastic_peak, _) = run_drop(0.9);
        let (inelastic_peak, inelastic_final_y) = run_drop(0.0);
        assert!(
            elastic_peak > 2.1,
            "expected elastic sphere (e=0.9) to rebound above 2.1, got {elastic_peak}"
        );
        assert!(
            inelastic_peak < 0.56 && (inelastic_final_y - 0.5).abs() < 0.03,
            "expected inelastic sphere (e=0.0) not to bounce, peak={inelastic_peak}, final={inelastic_final_y}"
        );

        // 2. Frictional flat slide vs frictionless slide + static friction on an incline.
        let run_slide = |friction: f32| -> (f32, f32) {
            let mut world = PhysicsWorld::new();
            world.add_body(
                RigidBody::fixed(PhysicsShape::box_shape(Vec3::new(50.0, 0.5, 5.0)))
                    .with_xyz(0.0, -0.5, 0.0)
                    .with_friction(friction)
                    .with_restitution(0.0),
            );
            let slider = world.add_body(
                RigidBody::dynamic(PhysicsShape::cube(0.5), 1.0)
                    .with_xyz(0.0, 0.5, 0.0)
                    .with_velocity(Vec3::new(4.0, 0.0, 0.0))
                    .with_friction(friction)
                    .with_restitution(0.0)
                    .with_damping(0.0, 0.0),
            );
            for _ in 0..150 {
                world.step(1.0 / 60.0);
            }
            let b = world.body(slider).expect("slider");
            (b.position.x, b.linear_velocity.length())
        };

        let (rough_x, rough_speed) = run_slide(0.75);
        let (ice_x, ice_speed) = run_slide(0.0);
        assert!(
            rough_speed < 1e-3 && rough_x > 0.5 && rough_x < 2.5,
            "frictional box must slide to a clean halt: x={rough_x}, speed={rough_speed}"
        );
        assert!(
            ice_x > 9.0 && ice_speed > 3.9,
            "frictionless box must maintain velocity: x={ice_x}, speed={ice_speed}"
        );

        // Inclined plane (`15 deg` about Z): high friction holds, low friction slides down.
        let tilt = Quat::from_rotation_z(-15.0_f32.to_radians());
        let ramp_up = tilt * Vec3::Y;
        let box_start = ramp_up * 1.0; // ramp thickness half=0.5 + cube half=0.5
        let mut ramp_world = PhysicsWorld::new();
        ramp_world.add_body(
            RigidBody::fixed(PhysicsShape::box_shape(Vec3::new(10.0, 0.5, 4.0)))
                .with_rotation(tilt)
                .with_friction(0.85)
                .with_restitution(0.0),
        );
        let grippy = ramp_world.add_body(
            RigidBody::dynamic(PhysicsShape::cube(0.5), 1.0)
                .with_position(box_start)
                .with_rotation(tilt)
                .with_friction(0.85)
                .with_restitution(0.0),
        );
        for _ in 0..90 {
            ramp_world.step(1.0 / 60.0);
        }
        let grippy_b = ramp_world.body(grippy).expect("grippy");
        assert!(
            grippy_b.position.distance(box_start) < 0.06,
            "high-friction box should hold on 15-deg ramp, moved to {:?}",
            grippy_b.position
        );
    }

    #[test]
    fn concave_trimesh_bowl_cradles_sphere_and_capsule() {
        let bowl_mesh = build_concave_bowl_mesh(12, 28);
        assert!(bowl_mesh.triangle_count() > 500);

        let mut world = PhysicsWorld::new();
        world.add_body(
            RigidBody::fixed(PhysicsShape::trimesh(bowl_mesh))
                .with_friction(0.6)
                .with_restitution(0.15),
        );

        let sphere = world.add_body(
            RigidBody::dynamic(PhysicsShape::sphere(0.32), 1.0)
                .with_xyz(1.2, 2.2, -0.4)
                .with_restitution(0.2)
                .with_friction(0.6),
        );
        let capsule = world.add_body(
            RigidBody::dynamic(PhysicsShape::capsule(0.24, 0.35), 1.2)
                .with_xyz(-1.1, 2.5, 0.6)
                .with_rotation(Quat::from_rotation_z(0.6))
                .with_restitution(0.2)
                .with_friction(0.6),
        );

        for _ in 0..240 {
            world.step(1.0 / 60.0);
        }

        let sb = world.body(sphere).expect("sphere in bowl");
        let cb = world.body(capsule).expect("capsule in bowl");

        // Both bodies must stay cradled near the bottom interior of the bowl without tunneling (`y > 0.0`).
        assert!(
            sb.position.y > 0.15 && sb.position.y < 1.2,
            "sphere escaped or tunneled bowl: {:?}",
            sb.position
        );
        assert!(
            Vec3::new(sb.position.x, 0.0, sb.position.z).length() < 1.1,
            "sphere did not roll into concave bowl center: {:?}",
            sb.position
        );

        assert!(
            cb.position.y > 0.15 && cb.position.y < 1.4,
            "capsule escaped or tunneled bowl: {:?}",
            cb.position
        );
        assert!(
            Vec3::new(cb.position.x, 0.0, cb.position.z).length() < 1.2,
            "capsule did not cradle inside concave bowl: {:?}",
            cb.position
        );

        // Also drop a dynamic Box into the concave TriMesh bowl and verify O(log N) TriMeshBvh pruning.
        let crate_in_bowl = world.add_body(
            RigidBody::dynamic(PhysicsShape::cube(0.22), 1.0)
                .with_xyz(0.8, 1.8, 0.7)
                .with_rotation(Quat::from_rotation_x(0.4)),
        );
        for _ in 0..150 {
            world.step(1.0 / 60.0);
        }
        let bx = world.body(crate_in_bowl).expect("box in bowl");
        assert!(
            bx.position.y > 0.1 && bx.position.y < 1.5,
            "box escaped or tunneled concave bowl: {:?}",
            bx.position
        );

        // Verify O(log N) AABB overlap pruning on a 9,216-triangle torus mesh.
        let dense_torus = relic_core::TorusGeometry::new(2.0, 0.45, 48, 96).to_mesh_data();
        assert_eq!(dense_torus.triangle_count(), 9_216);
        let bvh = crate::TriMeshBvh::from_mesh(&dense_torus);
        let probe =
            relic_core::Aabb::from_center_half(Vec3::new(2.0, 0.0, 0.45), Vec3::splat(0.08));
        let mut visited = 0_usize;
        bvh.query_aabb(&probe, |_| visited += 1);
        assert!(
            visited > 0 && visited < 80,
            "expected O(log N) triangle pruning (< 80 of 9,216), visited {visited}"
        );
    }

    #[test]
    fn distance_joint_pendulum_and_hinge_joint_swinging_door_hold_constraints() {
        // 1. DistanceJoint pendulum under gravity.
        let mut world = PhysicsWorld::new();
        let pivot =
            world.add_body(RigidBody::fixed(PhysicsShape::sphere(0.1)).with_xyz(0.0, 4.0, 0.0));
        let bob = world.add_body(
            RigidBody::dynamic(PhysicsShape::sphere(0.25), 1.5)
                .with_xyz(2.0, 4.0, 0.0)
                .with_damping(0.01, 0.01)
                .with_can_sleep(false),
        );
        let rod_len = 2.0_f32;
        world.add_distance_joint(DistanceJoint::rod(
            pivot,
            Vec3::ZERO,
            bob,
            Vec3::ZERO,
            rod_len,
        ));

        let mut min_y = 4.0_f32;
        for _ in 0..240 {
            world.step(1.0 / 60.0);
            let p_pos = world.body(pivot).expect("pivot").position;
            let b_pos = world.body(bob).expect("bob").position;
            min_y = min_y.min(b_pos.y);
            let dist_err = (b_pos.distance(p_pos) - rod_len).abs();
            assert!(
                dist_err < 0.01,
                "pendulum rod separation error {dist_err} exceeded 0.01"
            );
        }
        assert!(
            min_y < 2.2,
            "pendulum bob must swing downward through bottom of arc, min_y={min_y}"
        );

        // 2. HingeJoint swinging door with off-axis disturbance, angular limits, and anchor check.
        let mut h_world = PhysicsWorld::new();
        let frame = h_world.add_body(
            RigidBody::fixed(PhysicsShape::box_shape(Vec3::new(0.1, 1.0, 0.1)))
                .with_xyz(0.0, 2.0, 0.0),
        );
        // Door panel of half-width 0.6 hinged at its left edge `local_anchor_b = (-0.6, 0, 0)` around `+Y`.
        let door = h_world.add_body(
            RigidBody::dynamic(PhysicsShape::box_shape(Vec3::new(0.6, 0.9, 0.08)), 3.0)
                .with_xyz(0.6, 2.0, 0.0)
                .with_can_sleep(false),
        );
        h_world.add_hinge_joint(
            HingeJoint::new(
                frame,
                Vec3::ZERO,
                Vec3::Y,
                door,
                Vec3::new(-0.6, 0.0, 0.0),
                Vec3::Y,
            )
            .with_limits(-1.2, 1.2),
        );

        // Kick the door both tangentially (`+Z`, swinging it open) AND vertically/twistingly to test axis lock!
        h_world
            .body_mut(door)
            .expect("door")
            .apply_impulse_at_point(Vec3::new(0.0, 1.5, 8.0), Vec3::new(1.1, 2.4, 0.0));

        let mut max_yaw_swing = 0.0_f32;
        for _ in 0..180 {
            h_world.step(1.0 / 60.0);
            let fb = h_world.body(frame).expect("frame");
            let db = h_world.body(door).expect("door");

            let wa = fb.position;
            let wb = db.position + db.rotation * Vec3::new(-0.6, 0.0, 0.0);
            let anchor_sep = wa.distance(wb);
            assert!(
                anchor_sep < 0.01,
                "hinge anchor separation {anchor_sep} exceeded 0.01"
            );

            let door_hinge_axis = db.rotation * Vec3::Y;
            let axis_alignment = door_hinge_axis.dot(Vec3::Y);
            assert!(
                axis_alignment > 0.998,
                "hinge rotation drifted off +Y axis: {door_hinge_axis:?}"
            );

            let door_arm = db.rotation * Vec3::X;
            let yaw = door_arm.z.atan2(door_arm.x).abs();
            max_yaw_swing = max_yaw_swing.max(yaw);
            assert!(
                yaw <= 1.25,
                "hinge exceeded angular limit 1.2 rad: yaw={yaw}"
            );
        }
        assert!(
            max_yaw_swing > 0.4,
            "door failed to swing around hinge axis: max_yaw={max_yaw_swing}"
        );
    }

    #[test]
    fn raycast_sweep_sphere_move_character_vehicle_wheel_and_scene_sync() {
        let mut scene = Scene::new();
        let mesh_node = scene.add_mesh(
            Mesh::new(BoxGeometry::cube(1.0), StandardMaterial::default()).with_xyz(0.0, 5.0, 0.0),
        );

        let bowl_mesh = build_concave_bowl_mesh(8, 16);
        let mut world = PhysicsWorld::new();

        // Floor at y = 0.
        let floor = world.add_body(
            RigidBody::fixed(PhysicsShape::box_shape(Vec3::new(20.0, 0.5, 20.0)))
                .with_xyz(0.0, -0.5, 0.0),
        );
        // Angled 45-degree wall on XZ blocking `+X` travel and deflecting toward `+Z`.
        let wall_rot = Quat::from_rotation_y(FRAC_PI_4);
        let wall = world.add_body(
            RigidBody::fixed(PhysicsShape::box_shape(Vec3::new(0.25, 2.0, 4.0)))
                .with_xyz(3.0, 2.0, 0.0)
                .with_rotation(wall_rot),
        );
        // Capsule pillar and concave TriMesh prop for raycast & sweep tests.
        let pillar = world
            .add_body(RigidBody::fixed(PhysicsShape::capsule(0.4, 1.0)).with_xyz(-4.0, 1.4, 0.0));
        let bowl_id = world.add_body(
            RigidBody::fixed(PhysicsShape::trimesh_scaled(
                bowl_mesh,
                Vec3::new(1.0, 0.5, 1.0),
            ))
            .with_xyz(0.0, 0.0, -8.0),
        );
        // Dynamic crate bound to `mesh_node`.
        let crate_id = world.add_body(
            RigidBody::dynamic(PhysicsShape::cube(0.5), 2.0)
                .with_xyz(-2.0, 2.5, 3.0)
                .with_rotation(Quat::from_rotation_y(0.5))
                .with_scene_node(mesh_node),
        );

        // 1. Raycasts against Box, Capsule, and scaled TriMesh (plus `exclude`).
        let hit_pillar = world
            .raycast(&Ray::new(Vec3::new(-7.0, 1.4, 0.0), Vec3::X), 10.0, None)
            .expect("raycast capsule pillar");
        assert_eq!(hit_pillar.body, pillar);
        assert!((hit_pillar.distance - 2.6).abs() < 1e-4);
        assert!((hit_pillar.normal - Vec3::NEG_X).length() < 1e-4);

        // Excluding `pillar` lets the ray continue past x = -4 and hit `wall` near x = 3!
        let hit_wall = world
            .raycast(
                &Ray::new(Vec3::new(-7.0, 1.4, 0.0), Vec3::X),
                20.0,
                Some(pillar),
            )
            .expect("raycast wall excluding pillar");
        assert_eq!(hit_wall.body, wall);

        let hit_bowl = world
            .raycast(
                &Ray::new(Vec3::new(0.5, 4.0, -8.0), Vec3::NEG_Y),
                10.0,
                None,
            )
            .expect("raycast concave trimesh");
        assert_eq!(hit_bowl.body, bowl_id);
        assert!(hit_bowl.normal.y > 0.7);

        // 2. Continuous `sweep_sphere` TOI against capsule pillar (`r_pillar = 0.4`, `r_sweep = 0.25`).
        // Center starts at x = -7.0 -> impacts at x = -4.65 -> travel distance = 2.35!
        let sweep = world
            .sweep_sphere(Vec3::new(-7.0, 1.4, 0.0), 0.25, Vec3::X, 10.0, None)
            .expect("sweep_sphere hit");
        assert_eq!(sweep.body, pillar);
        assert!((sweep.distance - 2.35).abs() < 1e-4, "{sweep:?}");
        assert!((sweep.point.x - (-4.4)).abs() < 1e-4);

        // 3. `move_character` collide-and-slide: stand on floor (`y = 0.9` for `r = 0.3, hh = 0.6`)
        // and push `+X` by `3.5m` into the 45-degree angled wall at `x = 3.0` -> must slide along `+Z`
        // while staying grounded!
        let char_res = world.move_character(
            Vec3::new(1.0, 0.9, 0.0),
            0.3,
            0.6,
            Vec3::new(3.0, -0.05, 0.0),
            0.7, // ~45 deg walkable threshold
        );
        assert!(
            char_res.grounded,
            "character should be grounded: {char_res:?}"
        );
        assert!((char_res.ground_normal - Vec3::Y).length() < 1e-3);
        assert!(
            char_res.position.z > 0.35,
            "character should slide along 45-deg wall in +Z: {char_res:?}"
        );
        assert!(
            (char_res.position.y - 0.9).abs() < 0.02,
            "character height should stay on floor: {}",
            char_res.position.y
        );

        // 4. `sample_vehicle_wheel`: chassis suspended above `floor` (`y = 0`).
        // Mount at `y = 0.75`, `rest_length = 0.5`, `wheel_radius = 0.35` -> hit distance `0.75`,
        // suspension_length = `0.75 - 0.35 = 0.40`, compression = `0.10`.
        let wheel = world.sample_vehicle_wheel(
            crate_id,
            Vec3::new(0.0, 0.75, 3.0),
            Vec3::NEG_Y,
            0.5,
            0.35,
            10_000.0,
            500.0,
            Vec3::new(0.0, -0.4, 0.0),
        );
        assert!(wheel.grounded);
        assert_eq!(wheel.contact_body, Some(floor));
        assert!((wheel.compression - 0.10).abs() < 1e-4);
        // `10_000 * 0.10 - 500 * (-0.4) = 1_000 + 200 = 1_200 N` upward!
        assert!((wheel.force_magnitude - 1_200.0).abs() < 1e-2);
        assert!((wheel.force - Vec3::new(0.0, 1_200.0, 0.0)).length() < 1e-2);

        // 5. Step world & `sync_to_scene`.
        for _ in 0..90 {
            world.step(1.0 / 60.0);
        }
        world.sync_to_scene(&mut scene);
        let crate_body = world.body(crate_id).expect("crate");
        let synced_pos = scene.world_position(mesh_node);
        assert!(
            synced_pos.distance(crate_body.position) < 1e-5,
            "scene transform failed to sync: {synced_pos:?} vs {:?}",
            crate_body.position
        );
        assert!((synced_pos.y - 0.5).abs() < 0.03);
    }

    #[test]
    fn deep_interior_sphere_box_inertia_material_and_remove_body_wake() {
        // Capsule inertia with `half_height = 0` must match Sphere inertia analytically.
        let m = 3.5_f32;
        let i_sph = PhysicsShape::sphere(0.6).local_inertia(m);
        let i_cap0 = PhysicsShape::capsule(0.6, 0.0).local_inertia(m);
        assert!(i_sph.distance(i_cap0) < 1e-5, "{i_sph:?} vs {i_cap0:?}");

        // Deep-interior sphere inside box generates outward exit manifold with `penetration = r + face_dist`.
        let manifolds = collide_shapes(
            RigidBodyId::from_parts(0, 0),
            &PhysicsShape::sphere(0.4),
            Vec3::new(0.0, 0.7, 0.0),
            Quat::IDENTITY,
            RigidBodyId::from_parts(1, 0),
            &PhysicsShape::cube(1.0),
            Vec3::ZERO,
            Quat::IDENTITY,
        );
        assert_eq!(manifolds.len(), 1);
        assert!((manifolds[0].normal - Vec3::NEG_Y).length() < 1e-5);
        assert!((manifolds[0].points[0].penetration - 0.7).abs() < 1e-5);

        // Removing a supporting box wakes a sleeping dynamic body resting on top of it.
        let mut world = PhysicsWorld::new();
        world.add_body(
            RigidBody::fixed(PhysicsShape::box_shape(Vec3::new(5.0, 0.5, 5.0)))
                .with_xyz(0.0, -0.5, 0.0),
        );
        let pedestal = world.add_body(
            RigidBody::dynamic(PhysicsShape::cube(0.5), 2.0)
                .with_xyz(0.0, 0.5, 0.0)
                .with_material(ColliderMaterial::stone()),
        );
        let top = world.add_body(
            RigidBody::dynamic(PhysicsShape::cube(0.5), 1.0)
                .with_xyz(0.0, 1.5, 0.0)
                .with_material(ColliderMaterial::stone()),
        );
        assert_eq!(world.body(top).expect("top").body_type, BodyType::Dynamic);

        // Settle until both dynamic bodies enter sleep.
        for _ in 0..150 {
            world.step(1.0 / 60.0);
        }
        assert!(world.body(top).expect("top").sleeping);

        // Remove pedestal -> top must wake up and fall to y = 0.5!
        let removed = world.remove_body(pedestal);
        assert!(removed.is_some());
        assert!(!world.body(top).expect("top").sleeping);

        for _ in 0..90 {
            world.step(1.0 / 60.0);
        }
        let top_y = world.body(top).expect("top").position.y;
        assert!(
            (top_y - 0.5).abs() < 0.04,
            "woken top box should drop onto floor at y=0.5, got {top_y}"
        );
    }

    #[test]
    fn compliant_spring_joint_motorized_hinge_and_rotated_box_capsule_contacts() {
        // 1. Compliant spring DistanceJoint settles to mg / k extension below rest length.
        let mut s_world = PhysicsWorld::new();
        let anchor =
            s_world.add_body(RigidBody::fixed(PhysicsShape::sphere(0.1)).with_xyz(0.0, 5.0, 0.0));
        let weight = s_world.add_body(
            RigidBody::dynamic(PhysicsShape::sphere(0.2), 1.0)
                .with_xyz(0.0, 4.0, 0.0)
                .with_damping(0.2, 0.2)
                .with_can_sleep(false),
        );
        // Rest length = 1.0, stiffness k = 98.1 N/m -> equilibrium stretch = mg/k = 9.81/98.1 = 0.1m -> len = 1.1m -> y = 3.9!
        s_world.add_distance_joint(DistanceJoint::spring(
            anchor,
            Vec3::ZERO,
            weight,
            Vec3::ZERO,
            1.0,
            98.1,
            18.0,
        ));
        for _ in 0..240 {
            s_world.step(1.0 / 60.0);
        }
        let wy = s_world.body(weight).expect("spring weight").position.y;
        assert!(
            (wy - 3.9).abs() < 0.03,
            "spring distance joint should settle near y = 3.9, got {wy}"
        );

        // 2. Motorized HingeJoint spins rotor around +Y at target angular velocity.
        let mut m_world = PhysicsWorld::new().with_gravity(Vec3::ZERO);
        let hub = m_world.add_body(RigidBody::fixed(PhysicsShape::sphere(0.1)));
        let blade = m_world.add_body(
            RigidBody::dynamic(PhysicsShape::box_shape(Vec3::new(0.8, 0.1, 0.1)), 1.0)
                .with_xyz(0.8, 0.0, 0.0)
                .with_damping(0.0, 0.0)
                .with_can_sleep(false),
        );
        m_world.add_hinge_joint(
            HingeJoint::new(
                hub,
                Vec3::ZERO,
                Vec3::Y,
                blade,
                Vec3::new(-0.8, 0.0, 0.0),
                Vec3::Y,
            )
            .with_motor(3.0, 5.0),
        );
        for _ in 0..60 {
            m_world.step(1.0 / 60.0);
        }
        let blade_b = m_world.body(blade).expect("motorized blade");
        assert!(
            (blade_b.angular_velocity.y - 3.0).abs() < 0.15,
            "hinge motor failed to reach 3.0 rad/s: {:?}",
            blade_b.angular_velocity
        );
        let blade_pivot = blade_b.position + blade_b.rotation * Vec3::new(-0.8, 0.0, 0.0);
        assert!(blade_pivot.length() < 0.005);

        // 3. Horizontal capsule and 45-deg rotated cube resting stably on a box table.
        let mut c_world = PhysicsWorld::new();
        c_world.add_body(
            RigidBody::fixed(PhysicsShape::box_shape(Vec3::new(6.0, 0.5, 6.0)))
                .with_xyz(0.0, -0.5, 0.0),
        );
        let horiz_cap = c_world.add_body(
            RigidBody::dynamic(PhysicsShape::capsule(0.25, 0.6), 1.0)
                .with_xyz(-1.5, 0.8, 0.0)
                .with_rotation(Quat::from_rotation_z(std::f32::consts::FRAC_PI_2)),
        );
        let rot_cube = c_world.add_body(
            RigidBody::dynamic(PhysicsShape::cube(0.5), 1.0)
                .with_xyz(1.5, 0.6, 0.0)
                .with_rotation(Quat::from_rotation_y(FRAC_PI_4)),
        );
        for _ in 0..120 {
            c_world.step(1.0 / 60.0);
        }
        assert!(
            (c_world.body(horiz_cap).expect("horiz_cap").position.y - 0.25).abs() < 0.03,
            "horizontal capsule should rest at radius 0.25"
        );
        assert!(
            (c_world.body(rot_cube).expect("rot_cube").position.y - 0.5).abs() < 0.03,
            "rotated cube should rest at half_extent 0.5"
        );
        assert!(c_world.active_contact_count() <= 16);
    }

    #[test]
    fn generational_slot_recycling_bounds_arenas_and_rejects_stale_handles() {
        let mut world = PhysicsWorld::new();
        let anchor =
            world.add_body(RigidBody::fixed(PhysicsShape::sphere(0.2)).with_xyz(0.0, 5.0, 0.0));
        let mut stale_bodies = Vec::new();
        let mut stale_joints = Vec::new();

        for i in 0..10_000_u32 {
            let b = world.add_body(
                RigidBody::dynamic(PhysicsShape::sphere(0.25), 1.0).with_xyz(
                    0.0,
                    3.0 + (i % 3) as f32 * 0.1,
                    0.0,
                ),
            );
            let j = world.add_distance_joint(DistanceJoint::rod(
                anchor,
                Vec3::ZERO,
                b,
                Vec3::ZERO,
                2.0,
            ));
            if i < 16 || i == 9_999 {
                stale_bodies.push(b);
                stale_joints.push(j);
            }
            if i % 2 == 0 {
                assert!(world.remove_joint(j));
                assert!(!world.remove_joint(j));
                assert!(world.remove_body(b).is_some());
            } else {
                // Removing body must also cascade-delete & recycle its joint slot.
                assert!(world.remove_body(b).is_some());
                assert!(!world.remove_joint(j));
            }
            assert!(world.remove_body(b).is_none());
        }

        assert_eq!(world.body_count(), 1);
        assert_eq!(world.joint_count(), 0);
        assert!(
            world.slots.len() <= 2,
            "body arena leaked slots: {}",
            world.slots.len()
        );
        assert!(
            world.joints.len() <= 2,
            "joint arena leaked slots: {}",
            world.joints.len()
        );

        // Spawn a fresh body + joint into the recycled slots and verify stale IDs never alias them.
        let live_b = world
            .add_body(RigidBody::dynamic(PhysicsShape::sphere(0.3), 2.0).with_xyz(1.0, 3.0, 0.0));
        let live_j = world.add_distance_joint(DistanceJoint::rod(
            anchor,
            Vec3::ZERO,
            live_b,
            Vec3::ZERO,
            2.0,
        ));
        assert!(live_b.generation() >= 10_000);
        assert!(live_j.generation() >= 10_000);

        for &old_b in &stale_bodies {
            assert_eq!(old_b.raw(), live_b.raw());
            assert_ne!(old_b, live_b);
            assert!(world.body(old_b).is_none());
            assert!(world.body_mut(old_b).is_none());
            assert!(world.remove_body(old_b).is_none());
        }
        for &old_j in &stale_joints {
            assert_eq!(old_j.raw(), live_j.raw());
            assert_ne!(old_j, live_j);
            assert!(!world.remove_joint(old_j));
        }

        // The live recycled body & joint must remain intact and simulate cleanly.
        assert_eq!(world.body_count(), 2);
        assert_eq!(world.joint_count(), 1);
        for _ in 0..30 {
            world.step(1.0 / 60.0);
        }
        let pos_a = world.body(anchor).expect("anchor").position;
        let pos_b = world.body(live_b).expect("recycled body").position;
        assert!((pos_a.distance(pos_b) - 2.0).abs() < 0.02);
    }

    #[test]
    fn high_vertex_terrain_trimesh_preserves_cached_aabb_across_step_and_queries() {
        // Build a 128x128 heightfield terrain (16,641 vertices, 32,768 triangles).
        let grid = 128_u32;
        let stride = grid + 1;
        let mut vertices = Vec::with_capacity((stride * stride) as usize);
        for z in 0..=grid {
            for x in 0..=grid {
                let fx = (x as f32 / grid as f32) * 32.0 - 16.0;
                let fz = (z as f32 / grid as f32) * 32.0 - 16.0;
                let fy = 0.25 * (fx * 0.25).sin() * (fz * 0.25).cos();
                vertices.push(Vertex::new([fx, fy, fz], [0.0, 1.0, 0.0], [0.0, 0.0]));
            }
        }
        let mut indices = Vec::with_capacity((grid * grid * 6) as usize);
        for z in 0..grid {
            for x in 0..grid {
                let i0 = (z * stride + x) as u16;
                let i1 = i0 + 1;
                let i2 = i0 + stride as u16;
                let i3 = i2 + 1;
                indices.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
            }
        }
        let terrain = Arc::new(MeshData::new(vertices, indices));
        assert_eq!(terrain.vertices.len(), 16_641);
        assert_eq!(terrain.triangle_count(), 32_768);

        let mut world = PhysicsWorld::new();
        let terrain_id = world.add_body(RigidBody::fixed(PhysicsShape::trimesh(Arc::clone(
            &terrain,
        ))));
        let ball = world
            .add_body(RigidBody::dynamic(PhysicsShape::sphere(0.35), 1.0).with_xyz(0.0, 2.0, 0.0));

        // Static TriMesh slot must start with valid BVH & cached AABB matching `local_aabb()`.
        let slot0 = world.slot_ref(terrain_id).expect("terrain slot");
        let bvh_ptr_before = Arc::as_ptr(&slot0.trimesh_cache.as_ref().expect("bvh").3);
        let aabb_before = slot0.cached_unpadded_aabb().expect("initial cached aabb");
        assert_eq!(aabb_before, terrain.local_aabb().expect("mesh local aabb"));

        // Stepping must NOT clear static `aabb_cache` or rebuild `TriMeshBvh`.
        for _ in 0..60 {
            world.step(1.0 / 60.0);
        }
        let slot1 = world.slot_ref(terrain_id).expect("terrain slot");
        let bvh_ptr_after = Arc::as_ptr(&slot1.trimesh_cache.as_ref().expect("bvh").3);
        assert_eq!(bvh_ptr_before, bvh_ptr_after);
        assert_eq!(slot1.cached_unpadded_aabb(), Some(aabb_before));
        assert!(world.body(ball).expect("ball").position.y > -0.3);

        // `raycast`, `sweep_sphere`, and `move_character` all hit terrain via O(1) cached AABB + BVH.
        let ray_hit = world
            .raycast(
                &Ray::new(Vec3::new(1.5, 5.0, -2.0), Vec3::NEG_Y),
                10.0,
                Some(ball),
            )
            .expect("terrain raycast hit");
        assert_eq!(ray_hit.body, terrain_id);
        assert!(ray_hit.normal.y > 0.8);

        let sweep_hit = world
            .sweep_sphere(
                Vec3::new(-2.0, 4.0, 1.5),
                0.3,
                Vec3::NEG_Y,
                10.0,
                Some(ball),
            )
            .expect("terrain sweep_sphere hit");
        assert_eq!(sweep_hit.body, terrain_id);
        assert!(sweep_hit.normal.y > 0.8);

        let move_res = world.move_character(
            Vec3::new(3.0, 1.2, 3.0),
            0.3,
            0.6,
            Vec3::new(1.5, -1.5, -1.0),
            0.7,
        );
        assert!(move_res.grounded);
        assert!(move_res.ground_normal.y >= 0.7);

        // Mutating shape scale via `body_mut` must invalidate `aabb_cache` and update query bounds.
        world.body_mut(terrain_id).expect("terrain mut").shape =
            PhysicsShape::trimesh_scaled(Arc::clone(&terrain), Vec3::new(1.0, 1.0, 1.0) * 2.0);
        assert!(
            world
                .slot_ref(terrain_id)
                .expect("terrain")
                .aabb_cache
                .is_none()
        );
        let scaled_hit = world
            .raycast(
                &Ray::new(Vec3::new(24.0, 5.0, 0.0), Vec3::NEG_Y),
                10.0,
                None,
            )
            .expect("scaled terrain raycast hit at x=24");
        assert_eq!(scaled_hit.body, terrain_id);
        world.step(1.0 / 60.0);
        let scaled_aabb = world
            .slot_ref(terrain_id)
            .expect("terrain")
            .cached_unpadded_aabb()
            .expect("recomputed scaled aabb");
        assert!((scaled_aabb.max.x - 32.0).abs() < 1e-4);
    }
}
