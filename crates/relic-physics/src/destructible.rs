//! Structural destruction, bond-stress evaluation, BFS support-island detachment, and dynamic
//! Voronoi shard spawning ([`DestructibleBody`], [`DestructibleConfig`], [`DestructibleState`],
//! [`ShardState`], [`ImpactOutcome`]).
//!
//! Pairs a [`relic_core::FracturePattern`] with [`PhysicsWorld`]: intact monuments rest as a
//! single static collider until localized impacts cleave structural [`relic_core::FractureBond`]s
//! or ground anchors. A deterministic breadth-first connectivity search from surviving anchored
//! bottom-support shards automatically detaches unsupported upper islands into dynamic
//! [`RigidBody`] shards that scatter under radial blast impulses, collide, and settle into
//! sleeping islands.
//!
//! ```
//! use glam::{Quat, Vec3};
//! use relic_core::{FractureConfig, VoronoiFracturer};
//! use relic_physics::{
//!     DestructibleBody, DestructibleConfig, DestructibleState, PhysicsShape, PhysicsWorld,
//!     RigidBody,
//! };
//!
//! let mut world = PhysicsWorld::new();
//! world.add_body(
//!     RigidBody::fixed(PhysicsShape::box_shape(Vec3::new(10.0, 0.5, 10.0)))
//!         .with_xyz(0.0, -0.5, 0.0),
//! );
//!
//! let pattern = VoronoiFracturer::fracture_box(
//!     Vec3::new(0.4, 1.2, 0.4),
//!     &FractureConfig::new(16).with_seed(7),
//! );
//! let mut pillar = DestructibleBody::new(
//!     &mut world,
//!     pattern,
//!     Vec3::new(0.0, 1.2, 0.0),
//!     Quat::IDENTITY,
//!     DestructibleConfig::limestone(),
//! );
//! assert_eq!(pillar.state(), DestructibleState::Intact);
//!
//! let outcome = pillar.apply_impact(
//!     &mut world,
//!     Vec3::new(0.0, 0.3, 0.4),
//!     Vec3::new(0.0, 4.0, -65.0),
//!     1.4,
//! );
//! assert!(outcome.any_damage());
//! assert_ne!(pillar.state(), DestructibleState::Intact);
//! ```

mod graph;

use std::sync::Arc;

use glam::{Quat, Vec3};
use relic_core::{FracturePattern, MeshData, NodeId, Scene, Vertex};

use crate::body::{ColliderMaterial, PhysicsShape, RigidBody, RigidBodyId, normalize_quat_safe};
use crate::world::PhysicsWorld;

use graph::{AnchorState, BondState, WholeColliderState};

/// Macroscopic structural state of a [`DestructibleBody`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum DestructibleState {
    /// Zero structural bonds or ground anchors have broken; all shards remain rigidly unified.
    #[default]
    Intact,
    /// At least one bond or shard has broken free while one or more anchored support shards
    /// remain structurally attached.
    PartiallyFractured,
    /// Every shard has detached from ground support and is simulated as a dynamic rigid body.
    Shattered,
}

/// Structural attachment phase of an individual Voronoi shard inside a [`DestructibleBody`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ShardState {
    /// Rigidly attached to the anchored support base; carries an optional static collider
    /// [`RigidBodyId`] once the parent body enters [`DestructibleState::PartiallyFractured`].
    Attached {
        /// Per-shard static collider body in [`PhysicsWorld`], when split from the whole collider.
        static_body: Option<RigidBodyId>,
    },
    /// Detached from all ground anchors and simulated dynamically in [`PhysicsWorld`].
    Detached {
        /// Dynamic [`RigidBodyId`] handle in [`PhysicsWorld`].
        body_id: RigidBodyId,
    },
}

/// Physical material, structural bond toughness, ground-anchoring, and blast-response settings for
/// a [`DestructibleBody`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DestructibleConfig {
    /// Surface restitution, friction, and uniform mass density (`mass = density * shard.volume`).
    pub material: ColliderMaterial,
    /// Characteristic impact impulse (`N·s`) required to cleave an average-area structural bond
    /// at the impact epicenter (`> 0.0`).
    pub break_impulse: f32,
    /// Elastic threshold fraction (`0.0..=1.0`) of bond capacity below which weak impacts cause
    /// zero micro-fracture fatigue damage.
    pub elastic_limit_ratio: f32,
    /// Whether shards touching the bottom face (`pattern.bounds.min.y`) start anchored to static
    /// world support (`true` by default).
    pub anchor_bottom: bool,
    /// Height tolerance above `pattern.bounds.min.y` classifying bottom support shards.
    pub anchor_tolerance: f32,
    /// Strength multiplier applied to bottom ground-support anchors relative to [`Self::break_impulse`].
    pub anchor_strength_scale: f32,
    /// Fraction of delivered blast momentum converted into radial outward shard separation.
    pub radial_impulse_scale: f32,
    /// Fraction of delivered blast momentum carried along the incoming impact vector.
    pub directional_impulse_scale: f32,
    /// Linear and angular exponential velocity damping `(linear, angular)` on spawned dynamic shards.
    pub shard_damping: (f32, f32),
    /// Whether spawned dynamic shard [`RigidBody`]s enable continuous collision detection.
    pub ccd_shards: bool,
}

impl Default for DestructibleConfig {
    fn default() -> Self {
        Self::limestone()
    }
}

impl DestructibleConfig {
    /// Warm travertine limestone preset: medium structural toughness and heavy inelastic masonry bounce.
    #[inline]
    pub const fn limestone() -> Self {
        Self {
            material: ColliderMaterial {
                restitution: 0.08,
                friction: 0.72,
                density: 2.3,
            },
            break_impulse: 18.0,
            elastic_limit_ratio: 0.35,
            anchor_bottom: true,
            anchor_tolerance: 0.025,
            anchor_strength_scale: 1.15,
            radial_impulse_scale: 0.72,
            directional_impulse_scale: 0.55,
            shard_damping: (0.22, 0.30),
            ccd_shards: false,
        }
    }

    /// Dense veined Carrara marble preset: high bond toughness and heavy structural blocks.
    #[inline]
    pub const fn marble() -> Self {
        Self {
            material: ColliderMaterial {
                restitution: 0.12,
                friction: 0.65,
                density: 2.7,
            },
            break_impulse: 28.0,
            elastic_limit_ratio: 0.40,
            anchor_bottom: true,
            anchor_tolerance: 0.025,
            anchor_strength_scale: 1.25,
            radial_impulse_scale: 0.65,
            directional_impulse_scale: 0.52,
            shard_damping: (0.20, 0.28),
            ccd_shards: false,
        }
    }

    /// Brittle architectural glass preset: low cleavage threshold, lively crystal bounce, and brisk
    /// radial shatter dispersion.
    #[inline]
    pub const fn glass() -> Self {
        Self {
            material: ColliderMaterial {
                restitution: 0.32,
                friction: 0.38,
                density: 2.5,
            },
            break_impulse: 7.5,
            elastic_limit_ratio: 0.25,
            anchor_bottom: true,
            anchor_tolerance: 0.025,
            anchor_strength_scale: 0.95,
            radial_impulse_scale: 0.92,
            directional_impulse_scale: 0.65,
            shard_damping: (0.18, 0.26),
            ccd_shards: false,
        }
    }

    /// Replaces the physical [`ColliderMaterial`].
    #[inline]
    #[must_use]
    pub const fn with_material(mut self, material: ColliderMaterial) -> Self {
        self.material = material;
        self
    }

    /// Sets the characteristic bond breaking impulse (`> 0.0`).
    #[inline]
    #[must_use]
    pub fn with_break_impulse(mut self, break_impulse: f32) -> Self {
        if break_impulse.is_finite() && break_impulse > 0.0 {
            self.break_impulse = break_impulse;
        }
        self
    }

    /// Sets the elastic threshold ratio (`0.0..=1.0`) below which impacts cause zero damage.
    #[inline]
    #[must_use]
    pub fn with_elastic_limit_ratio(mut self, ratio: f32) -> Self {
        if ratio.is_finite() {
            self.elastic_limit_ratio = ratio.clamp(0.0, 1.0);
        }
        self
    }

    /// Enables or disables automatic ground anchoring of bottom-face shards.
    #[inline]
    #[must_use]
    pub const fn with_anchor_bottom(mut self, anchor_bottom: bool) -> Self {
        self.anchor_bottom = anchor_bottom;
        self
    }

    /// Sets the bottom-face height tolerance classifying anchored support shards (`>= 0.0`).
    #[inline]
    #[must_use]
    pub fn with_anchor_tolerance(mut self, tolerance: f32) -> Self {
        if tolerance.is_finite() && tolerance >= 0.0 {
            self.anchor_tolerance = tolerance;
        }
        self
    }

    /// Sets the ground-anchor strength multiplier relative to [`Self::break_impulse`].
    #[inline]
    #[must_use]
    pub fn with_anchor_strength_scale(mut self, scale: f32) -> Self {
        if scale.is_finite() && scale > 0.0 {
            self.anchor_strength_scale = scale;
        }
        self
    }

    /// Sets `(radial_impulse_scale, directional_impulse_scale)` governing shard blast velocities.
    #[inline]
    #[must_use]
    pub fn with_impulse_scales(mut self, radial: f32, directional: f32) -> Self {
        if radial.is_finite() && radial >= 0.0 {
            self.radial_impulse_scale = radial;
        }
        if directional.is_finite() && directional >= 0.0 {
            self.directional_impulse_scale = directional;
        }
        self
    }

    /// Sets `(linear_damping, angular_damping)` applied to spawned dynamic shards.
    #[inline]
    #[must_use]
    pub fn with_shard_damping(mut self, linear: f32, angular: f32) -> Self {
        if linear.is_finite() && linear >= 0.0 && angular.is_finite() && angular >= 0.0 {
            self.shard_damping = (linear, angular);
        }
        self
    }

    /// Enables or disables continuous collision detection (`ccd`) on spawned dynamic shards.
    #[inline]
    #[must_use]
    pub const fn with_ccd_shards(mut self, ccd: bool) -> Self {
        self.ccd_shards = ccd;
        self
    }
}

/// Summary returned by [`DestructibleBody::apply_impact`].
#[derive(Clone, Debug, PartialEq)]
pub struct ImpactOutcome {
    /// Number of structural [`relic_core::FractureBond`]s newly cleaved by this impact.
    pub broken_bonds: usize,
    /// Number of ground-support anchors newly broken by this impact.
    pub broken_anchors: usize,
    /// Pairs of `(shard_index, dynamic_body_id)` newly detached and spawned into [`PhysicsWorld`]
    /// during this impact, ordered deterministically by ascending `shard_index`.
    pub spawned_shards: Vec<(usize, RigidBodyId)>,
    /// Macroscopic structural state immediately after resolving the impact.
    pub state: DestructibleState,
}

impl ImpactOutcome {
    /// Whether any bond broke, any ground anchor broke, or any shard detached.
    #[inline]
    pub fn any_damage(&self) -> bool {
        self.broken_bonds > 0 || self.broken_anchors > 0 || !self.spawned_shards.is_empty()
    }

    /// Number of shards newly detached into dynamic rigid bodies by this impact.
    #[inline]
    pub fn detached_count(&self) -> usize {
        self.spawned_shards.len()
    }
}

/// Pre-fractured structural 3D body managing Voronoi bond cleavage, BFS support connectivity, and
/// on-demand dynamic shard spawning inside a [`PhysicsWorld`].
#[derive(Clone, Debug)]
pub struct DestructibleBody {
    pattern: FracturePattern,
    position: Vec3,
    rotation: Quat,
    config: DestructibleConfig,
    state: DestructibleState,
    whole_collider: WholeColliderState,
    shard_states: Vec<ShardState>,
    shard_anchors: Vec<AnchorState>,
    shard_nodes: Vec<Option<NodeId>>,
    shard_meshes: Vec<Arc<MeshData>>,
    bond_states: Vec<BondState>,
    adjacency: Vec<Vec<(usize, usize)>>,
    total_mass: f32,
}

impl DestructibleBody {
    /// Registers a new intact [`DestructibleBody`] at world pose `(position, rotation)` inside
    /// `world`.
    pub fn new(
        world: &mut PhysicsWorld,
        pattern: FracturePattern,
        position: Vec3,
        rotation: Quat,
        config: DestructibleConfig,
    ) -> Self {
        let rotation = normalize_quat_safe(rotation);
        let shard_count = pattern.shard_count();
        let bond_count = pattern.bond_count();

        let mean_area = if bond_count > 0 {
            (pattern.bonds.iter().map(|b| b.contact_area).sum::<f32>() / (bond_count as f32))
                .max(1e-5)
        } else {
            1.0
        };

        let bond_states: Vec<BondState> = pattern
            .bonds
            .iter()
            .map(|b| {
                let area_scale = (b.contact_area / mean_area).clamp(0.35, 2.5);
                BondState::Intact {
                    capacity: config.break_impulse * area_scale,
                    remaining_impulse: config.break_impulse * area_scale,
                }
            })
            .collect();

        let mut adjacency: Vec<Vec<(usize, usize)>> = vec![Vec::new(); shard_count];
        for (bond_idx, bond) in pattern.bonds.iter().enumerate() {
            if bond.shard_a < shard_count && bond.shard_b < shard_count {
                adjacency[bond.shard_a].push((bond.shard_b, bond_idx));
                adjacency[bond.shard_b].push((bond.shard_a, bond_idx));
            }
        }

        let support_set = if config.anchor_bottom {
            pattern.bottom_support_shards(config.anchor_tolerance)
        } else {
            Vec::new()
        };
        let anchor_cap = (config.break_impulse * config.anchor_strength_scale).max(1e-4);
        let mut shard_anchors = vec![AnchorState::Unanchored; shard_count];
        for idx in support_set {
            if let Some(slot) = shard_anchors.get_mut(idx) {
                *slot = AnchorState::Anchored {
                    capacity: anchor_cap,
                    remaining_impulse: anchor_cap,
                };
            }
        }

        let shard_meshes: Vec<Arc<MeshData>> = pattern
            .shards
            .iter()
            .map(|s| Arc::new(s.mesh.clone()))
            .collect();
        let total_mass = (pattern.original_volume * config.material.density.max(0.05)).max(1e-3);

        let whole_collider = if shard_count > 0 {
            let whole_mesh = assemble_whole_parent_mesh(&pattern);
            let static_id = world.add_body(
                RigidBody::fixed(PhysicsShape::trimesh(Arc::new(whole_mesh)))
                    .with_position(position)
                    .with_rotation(rotation)
                    .with_restitution(config.material.restitution)
                    .with_friction(config.material.friction),
            );
            WholeColliderState::Active(static_id)
        } else {
            WholeColliderState::Split
        };

        Self {
            pattern,
            position,
            rotation,
            config,
            state: if shard_count == 0 {
                DestructibleState::Shattered
            } else {
                DestructibleState::Intact
            },
            whole_collider,
            shard_states: vec![ShardState::Attached { static_body: None }; shard_count],
            shard_anchors,
            shard_nodes: vec![None; shard_count],
            shard_meshes,
            bond_states,
            adjacency,
            total_mass,
        }
    }

    /// Current macroscopic structural state (`Intact`, `PartiallyFractured`, or `Shattered`).
    #[inline]
    pub const fn state(&self) -> DestructibleState {
        self.state
    }

    /// Underlying 3D Voronoi [`FracturePattern`].
    #[inline]
    pub const fn pattern(&self) -> &FracturePattern {
        &self.pattern
    }

    /// Structural and physical configuration of this destructible body.
    #[inline]
    pub const fn config(&self) -> &DestructibleConfig {
        &self.config
    }

    /// World-space origin of the parent destructible solid.
    #[inline]
    pub const fn position(&self) -> Vec3 {
        self.position
    }

    /// World-space orientation of the parent destructible solid.
    #[inline]
    pub const fn rotation(&self) -> Quat {
        self.rotation
    }

    /// Total number of Voronoi shards in [`Self::pattern`].
    #[inline]
    pub fn shard_count(&self) -> usize {
        self.shard_states.len()
    }

    /// Number of shards still rigidly attached to anchored support.
    pub fn attached_shard_count(&self) -> usize {
        self.shard_states
            .iter()
            .filter(|s| matches!(s, ShardState::Attached { .. }))
            .count()
    }

    /// Number of shards detached as dynamic rigid bodies in [`PhysicsWorld`].
    pub fn detached_shard_count(&self) -> usize {
        self.shard_states
            .iter()
            .filter(|s| matches!(s, ShardState::Detached { .. }))
            .count()
    }

    /// Number of unbroken structural [`relic_core::FractureBond`]s remaining.
    pub fn intact_bond_count(&self) -> usize {
        self.bond_states
            .iter()
            .filter(|b| matches!(b, BondState::Intact { .. }))
            .count()
    }

    /// Number of broken structural [`relic_core::FractureBond`]s.
    pub fn broken_bond_count(&self) -> usize {
        self.bond_states
            .iter()
            .filter(|b| matches!(b, BondState::Broken))
            .count()
    }

    /// Returns the [`ShardState`] of `shard_index`.
    #[inline]
    pub fn shard_state(&self, shard_index: usize) -> Option<ShardState> {
        self.shard_states.get(shard_index).copied()
    }

    /// Iterates `(shard_index, dynamic_body_id)` for all detached shards in deterministic ascending
    /// shard order.
    pub fn dynamic_shards(&self) -> impl Iterator<Item = (usize, RigidBodyId)> + '_ {
        self.shard_states
            .iter()
            .enumerate()
            .filter_map(|(i, st)| match *st {
                ShardState::Detached { body_id } => Some((i, body_id)),
                ShardState::Attached { .. } => None,
            })
    }

    /// Checks whether `body_id` belongs to this destructible body (either its intact static
    /// collider, an attached stump shard collider, or a detached dynamic shard).
    pub fn owns_body(&self, body_id: RigidBodyId) -> bool {
        if matches!(self.whole_collider, WholeColliderState::Active(id) if id == body_id) {
            return true;
        }
        self.shard_states.iter().any(|st| match *st {
            ShardState::Attached {
                static_body: Some(id),
            } => id == body_id,
            ShardState::Detached { body_id: id } => id == body_id,
            ShardState::Attached { static_body: None } => false,
        })
    }

    /// Returns `true` when all currently spawned dynamic shard bodies in `world` are sleeping.
    pub fn is_all_sleeping(&self, world: &PhysicsWorld) -> bool {
        self.dynamic_shards()
            .all(|(_, id)| world.body(id).is_none_or(|b| b.sleeping))
    }

    /// Binds one [`Scene`] [`NodeId`] per shard (`nodes.len() == self.shard_count()`) so attached
    /// shards hold their home world transforms and newly detached dynamic shards automatically sync
    /// through [`PhysicsWorld::sync_to_scene`].
    pub fn bind_shard_nodes(
        &mut self,
        world: &mut PhysicsWorld,
        scene: &mut Scene,
        nodes: &[NodeId],
    ) {
        for (i, &node) in nodes.iter().take(self.shard_states.len()).enumerate() {
            self.shard_nodes[i] = Some(node);
            let shard_world_pos = self.position + self.rotation * self.pattern.shards[i].centroid;
            if let Some(tf) = scene.transform_mut(node) {
                tf.position = shard_world_pos;
                tf.rotation = self.rotation;
            }
            if let ShardState::Detached { body_id } = self.shard_states[i]
                && let Some(body) = world.body_mut(body_id)
            {
                body.scene_node = Some(node);
            }
        }
    }

    /// Applies a localized world-space impact of `impulse` (`N·s`) centered at `world_point`
    /// across `blast_radius`, breaking overloaded structural bonds and ground anchors, detaching
    /// unsupported shard islands via BFS connectivity, and spawning dynamic [`RigidBody`] shards.
    pub fn apply_impact(
        &mut self,
        world: &mut PhysicsWorld,
        world_point: Vec3,
        impulse: Vec3,
        blast_radius: f32,
    ) -> ImpactOutcome {
        graph::apply_impact_impl(self, world, world_point, impulse, blast_radius)
    }

    /// Removes all static and dynamic [`RigidBody`]s owned by this [`DestructibleBody`] from `world`.
    pub fn remove_from_world(&mut self, world: &mut PhysicsWorld) {
        if let WholeColliderState::Active(id) = self.whole_collider {
            world.remove_body(id);
            self.whole_collider = WholeColliderState::Split;
        }
        for st in &mut self.shard_states {
            match *st {
                ShardState::Attached {
                    static_body: Some(id),
                }
                | ShardState::Detached { body_id: id } => {
                    world.remove_body(id);
                }
                ShardState::Attached { static_body: None } => {}
            }
            *st = ShardState::Attached { static_body: None };
        }
    }
}

/// Concatenates exterior triangles of all shards in parent-local coordinates to form an exact
/// static [`PhysicsShape::TriMesh`] collider while [`DestructibleState::Intact`].
fn assemble_whole_parent_mesh(pattern: &FracturePattern) -> MeshData {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();

    for shard in &pattern.shards {
        if !shard.is_exterior {
            continue;
        }
        if vertices.len() + shard.mesh.vertices.len() >= usize::from(u16::MAX) {
            break;
        }
        let base = vertices.len() as u16;
        let offset = shard.centroid;
        for v in &shard.mesh.vertices {
            let p = Vec3::from(v.pos) + offset;
            vertices.push(Vertex::new(p.to_array(), v.normal, v.uv));
        }
        for &idx in &shard.mesh.indices {
            indices.push(base + idx);
        }
    }

    MeshData::new(vertices, indices)
}
