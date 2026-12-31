//! Feature scene `destruction`: *3D Voronoi Fracturing & Destruction* — a sunlit classical
//! courtyard gallery housing shatterable travertine columns, a veined Carrara marble obelisk, a
//! refractive ruby-glass monolith, and a configurable central specimen pillar driven by
//! [`relic_core::VoronoiFracturer`] and [`DestructibleBody`].

#[path = "destruction_stage.rs"]
mod stage;

use relic_core::glam::{Quat, Vec3};
use relic_core::{ConvexPolyhedron, Mesh, NodeId, Ray, Scene, SphereGeometry};
use relic_physics::{
    DestructibleBody, DestructibleConfig, DestructibleState, PhysicsShape, PhysicsWorld, RigidBody,
    RigidBodyId,
};

use self::stage::{
    CANNON_PIVOT, COURTYARD_MONUMENTS, SpawnMonumentDesc, StageMaterials, add_pedestal,
    add_stage_colliders, build_destruction_stage, spawn_fractured_monument,
};
use super::{
    Control, ControlInput, Detail, FeatureInfo, FeatureScene, FeatureSsao, FeatureToneMapping,
    Readout,
};
use crate::perf::CameraPreset;

pub(super) const BACKGROUND_HEX: u32 = 0x181f2b;

const SHARD_COUNT_RANGE: (f32, f32) = (8.0, 48.0);
const DEFAULT_SHARD_COUNT: f32 = 24.0;
const BLAST_FORCE_RANGE: (f32, f32) = (12.0, 120.0);
const DEFAULT_BLAST_FORCE: f32 = 62.0;
const MAX_STEP_DT: f32 = 1.0 / 60.0;

/// Opening demonstration volley schedule `(fire_time_secs, target_monument_index, aim_height_frac)`
/// so `t = 0.0` renders pristine intact monuments while `t = 1.8` captures an active multi-material
/// Voronoi shatter cascade, settling to `0%` GPU idle afterward.
const DEMO_SALVO: [(f32, usize, f32); 3] = [
    (0.46, 0, 0.16), // West travertine column base -> unsupported upper shaft collapse
    (1.10, 1, 0.56), // Marble obelisk mid-shaft -> partial fracture leaving standing base stump
    (1.42, 3, 0.48), // Ruby-glass monolith -> tight mid-air crimson crystal starburst at `t = 1.8`
];

/// Material and structural fracture preset selectable in [`VoronoiDestruction`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum DestructionMaterial {
    /// Warm porous travertine limestone (`break_impulse = 18 N·s`, medium masonry chunks).
    #[default]
    Limestone,
    /// Dense veined Carrara marble (`break_impulse = 28 N·s`, heavy high-toughness blocks).
    Marble,
    /// Brittle refractive ruby glass (`break_impulse = 7.5 N·s`, sharp concentrated splinters).
    Glass,
}

impl DestructionMaterial {
    /// Option labels displayed in the host control panel.
    pub const LABELS: &'static [&'static str] = &["Limestone", "Marble", "Glass"];

    /// Zero-based option index.
    #[inline]
    pub const fn index(self) -> usize {
        match self {
            Self::Limestone => 0,
            Self::Marble => 1,
            Self::Glass => 2,
        }
    }

    /// Parses a choice index into a [`DestructionMaterial`].
    #[inline]
    pub const fn from_index(index: usize) -> Option<Self> {
        match index {
            0 => Some(Self::Limestone),
            1 => Some(Self::Marble),
            2 => Some(Self::Glass),
            _ => None,
        }
    }

    pub(super) fn destructible_config(self) -> DestructibleConfig {
        match self {
            Self::Limestone => DestructibleConfig::limestone(),
            Self::Marble => DestructibleConfig::marble(),
            Self::Glass => DestructibleConfig::glass(),
        }
    }

    pub(super) const fn impact_concentration(self) -> f32 {
        match self {
            Self::Limestone => 0.55,
            Self::Marble => 0.42,
            Self::Glass => 0.80,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum MonumentShape {
    TravertineColumn,
    MarbleObelisk,
    HeroSpecimen,
    RubyMonolith,
}

impl MonumentShape {
    pub(super) fn polyhedron(self) -> ConvexPolyhedron {
        match self {
            Self::TravertineColumn => ConvexPolyhedron::from_frustum(0.46, 0.39, 2.95, 14),
            Self::MarbleObelisk => ConvexPolyhedron::from_obelisk(0.46, 0.29, 2.55, 0.65),
            Self::HeroSpecimen => ConvexPolyhedron::from_box(Vec3::new(0.42, 1.32, 0.42)),
            Self::RubyMonolith => ConvexPolyhedron::from_box(Vec3::new(0.50, 1.44, 0.24)),
        }
    }

    const fn half_height(self) -> f32 {
        match self {
            Self::TravertineColumn => 1.475,
            Self::MarbleObelisk => 1.60,
            Self::HeroSpecimen => 1.32,
            Self::RubyMonolith => 1.44,
        }
    }
}

#[derive(Clone, Debug)]
struct MonumentSlot {
    shape: MonumentShape,
    material_kind: DestructionMaterial,
    xz: (f32, f32),
    yaw: f32,
    seed: u32,
    body: DestructibleBody,
    intact_node: NodeId,
    shard_nodes: Vec<NodeId>,
    pedestal_nodes: Vec<NodeId>,
    visuals_split: bool,
}

#[derive(Clone, Copy, Debug)]
struct Projectile {
    body_id: RigidBodyId,
    node: NodeId,
    prev_velocity: Vec3,
    impacts_delivered: u8,
}

/// Interactive feature scene showcasing 3D Voronoi mesh fracturing ([`relic_core::VoronoiFracturer`])
/// and structural BFS island destruction ([`DestructibleBody`]).
#[derive(Clone, Debug)]
pub struct VoronoiDestruction {
    scene: Scene,
    physics: PhysicsWorld,
    materials: StageMaterials,
    cannon_turret: NodeId,
    monuments: Vec<MonumentSlot>,
    projectiles: Vec<Projectile>,
    material: DestructionMaterial,
    shard_count_slider: f32,
    baked_shard_count: usize,
    blast_force: f32,
    elapsed: f32,
    demo_salvo_index: usize,
    cannon_cursor: usize,
}

impl Default for VoronoiDestruction {
    fn default() -> Self {
        Self::new()
    }
}

impl VoronoiDestruction {
    /// Static registry metadata for `"destruction"`.
    pub const INFO: FeatureInfo = FeatureInfo {
        id: "destruction",
        title: "3D Voronoi Destruction",
        summary: "Real-time 3D Voronoi convex fracturing and structural bond-graph destruction \
                  across travertine columns, a veined marble obelisk, and a refractive ruby-glass \
                  monolith. Click any monument to shatter at the ray hit or fire the siege cannon.",
        background_hex: BACKGROUND_HEX,
        home: CameraPreset {
            focus: Vec3::new(0.0, 1.42, -0.35),
            yaw: 0.16,
            pitch: 0.30,
            distance: 12.2,
            fov_y: 0.54,
        },
    };

    /// Constructs the sunlit courtyard plinth and fractures its five architectural monuments.
    pub fn new() -> Self {
        let setup = build_destruction_stage();
        let baked_shard_count = DEFAULT_SHARD_COUNT.round() as usize;
        let mut demo = Self {
            scene: setup.scene,
            physics: PhysicsWorld::new(),
            materials: setup.materials,
            cannon_turret: setup.cannon_turret,
            monuments: Vec::new(),
            projectiles: Vec::new(),
            material: DestructionMaterial::Limestone,
            shard_count_slider: DEFAULT_SHARD_COUNT,
            baked_shard_count,
            blast_force: DEFAULT_BLAST_FORCE,
            elapsed: 0.0,
            demo_salvo_index: 0,
            cannon_cursor: 0,
        };
        demo.rebuild_courtyard(true);
        demo
    }

    fn target_shard_count(&self) -> usize {
        (self.shard_count_slider.round() as usize)
            .clamp(SHARD_COUNT_RANGE.0 as usize, SHARD_COUNT_RANGE.1 as usize)
    }

    fn rebuild_courtyard(&mut self, run_demo_salvo: bool) {
        // Remove previous dynamic/static monument & projectile nodes from `Scene`.
        for proj in self.projectiles.drain(..) {
            self.scene.remove_node(proj.node);
        }
        for mon in self.monuments.drain(..) {
            self.scene.remove_node(mon.intact_node);
            for node in mon.shard_nodes {
                self.scene.remove_node(node);
            }
            for pnode in mon.pedestal_nodes {
                self.scene.remove_node(pnode);
            }
        }

        self.physics = PhysicsWorld::new();
        add_stage_colliders(&mut self.physics);

        let shard_count = self.target_shard_count();
        self.baked_shard_count = shard_count;
        self.elapsed = 0.0;
        self.demo_salvo_index = if run_demo_salvo { 0 } else { DEMO_SALVO.len() };
        self.cannon_cursor = 0;

        for (idx, spec) in COURTYARD_MONUMENTS.into_iter().enumerate() {
            let mat_kind = if spec.is_hero_specimen {
                self.material
            } else {
                spec.default_material
            };
            let (pedestal_nodes, top_y) = add_pedestal(
                &mut self.scene,
                &mut self.physics,
                &self.materials,
                spec.xz,
                spec.pedestal_half_width,
                spec.pedestal_height,
                spec.gold_ring,
            );
            let origin = Vec3::new(spec.xz.0, top_y + spec.shape.half_height(), spec.xz.1);
            let rotation = Quat::from_rotation_y(spec.yaw);
            let (body, intact_node, shard_nodes) = spawn_fractured_monument(
                &mut self.scene,
                &mut self.physics,
                &self.materials,
                SpawnMonumentDesc {
                    idx,
                    shape: spec.shape,
                    mat_kind,
                    origin,
                    rotation,
                    shard_count,
                    seed: spec.seed,
                },
            );
            self.monuments.push(MonumentSlot {
                shape: spec.shape,
                material_kind: mat_kind,
                xz: spec.xz,
                yaw: spec.yaw,
                seed: spec.seed,
                body,
                intact_node,
                shard_nodes,
                pedestal_nodes,
                visuals_split: false,
            });
        }

        self.aim_cannon_at(Vec3::new(0.15, 1.5, -0.5));
    }

    /// Rebuilds only the central Hero Specimen pillar (`index 2`) when the user switches `Material`
    /// so any ongoing or settled rubble on neighboring monuments remains undisturbed.
    fn update_hero_specimen_material(&mut self) {
        let Some(old) = self.monuments.get_mut(2) else {
            return;
        };
        old.body.remove_from_world(&mut self.physics);
        self.scene.remove_node(old.intact_node);
        for &s_node in &old.shard_nodes {
            self.scene.remove_node(s_node);
        }

        let (shape, xz, yaw, seed, mat_kind) =
            (old.shape, old.xz, old.yaw, old.seed, self.material);
        let origin = Vec3::new(xz.0, 0.28 + shape.half_height(), xz.1);
        let rotation = Quat::from_rotation_y(yaw);
        let (body, intact_node, shard_nodes) = spawn_fractured_monument(
            &mut self.scene,
            &mut self.physics,
            &self.materials,
            SpawnMonumentDesc {
                idx: 2,
                shape,
                mat_kind,
                origin,
                rotation,
                shard_count: self.baked_shard_count,
                seed,
            },
        );

        if let Some(slot) = self.monuments.get_mut(2) {
            slot.material_kind = mat_kind;
            slot.body = body;
            slot.intact_node = intact_node;
            slot.shard_nodes = shard_nodes;
            slot.visuals_split = false;
        }
    }

    fn reveal_fractured_visuals(&mut self, mon_idx: usize) {
        let Some(mon) = self.monuments.get_mut(mon_idx) else {
            return;
        };
        if mon.visuals_split || mon.body.state() == DestructibleState::Intact {
            return;
        }
        mon.visuals_split = true;
        self.scene.set_visible(mon.intact_node, false);
        for &s_node in &mon.shard_nodes {
            self.scene.set_visible(s_node, true);
        }
    }

    fn aim_cannon_at(&mut self, target: Vec3) {
        let dir = (target - CANNON_PIVOT).normalize_or(Vec3::NEG_Z);
        let yaw = (-dir.x).atan2(-dir.z);
        let horiz = (dir.x * dir.x + dir.z * dir.z).sqrt().max(1e-4);
        let pitch = dir.y.atan2(horiz).clamp(-0.35, 0.55);
        let rot = Quat::from_rotation_y(yaw) * Quat::from_rotation_x(pitch);
        if let Some(tf) = self.scene.transform_mut(self.cannon_turret) {
            tf.rotation = rot;
        }
    }

    fn fire_cannon_at_target(&mut self, target: Vec3, blast_impulse_override: Option<f32>) {
        self.aim_cannon_at(target);
        let to_target = target - CANNON_PIVOT;
        let dist = to_target.length().max(0.5);
        let speed = (18.0 + 0.14 * self.blast_force).clamp(19.0, 32.0);
        let flight_t = dist / speed;
        // Ballistic gravity-compensated launch velocity (`+0.5 * g * t^2`).
        let vel = to_target / flight_t + Vec3::Y * (0.5 * 9.81 * flight_t);
        let muzzle = CANNON_PIVOT + vel.normalize_or(Vec3::NEG_Z) * 1.25;

        let radius = 0.21;
        let ball_mass = 1.6 + 0.015 * (blast_impulse_override.unwrap_or(self.blast_force));
        let node = self.scene.add(
            Mesh::new(SphereGeometry::new(radius, 20), self.materials.iron)
                .with_name("SiegeCannonball")
                .with_position(muzzle),
        );
        let body_id = self.physics.add_body(
            RigidBody::dynamic(PhysicsShape::sphere(radius), ball_mass)
                .with_position(muzzle)
                .with_velocity(vel)
                .with_restitution(0.22)
                .with_friction(0.65)
                .with_damping(0.55, 0.85)
                .with_ccd(true)
                .with_scene_node(node),
        );
        self.projectiles.push(Projectile {
            body_id,
            node,
            prev_velocity: vel,
            impacts_delivered: 0,
        });
    }

    /// Selects the next intact (or partially standing) monument prioritizing `self.material`, and
    /// fires a siege cannonball into it.
    pub fn fire_cannon(&mut self) {
        if self.monuments.is_empty() {
            return;
        }
        // Prefer intact or partially-fractured monuments matching `self.material`, then any standing
        // monument, then cycle across rubble piles.
        let count = self.monuments.len();
        let mut chosen = None;
        for pass in 0..3 {
            for offset in 0..count {
                let idx = (self.cannon_cursor + offset) % count;
                let mon = &self.monuments[idx];
                let ok = match pass {
                    0 => {
                        mon.material_kind == self.material
                            && mon.body.state() != DestructibleState::Shattered
                    }
                    1 => mon.body.state() != DestructibleState::Shattered,
                    _ => true,
                };
                if ok {
                    chosen = Some(idx);
                    break;
                }
            }
            if chosen.is_some() {
                break;
            }
        }
        let target_idx = chosen.unwrap_or(2);
        self.cannon_cursor = (target_idx + 1) % count;

        let mon = &self.monuments[target_idx];
        let half_h = mon.shape.half_height();
        let aim_y = if mon.shape == MonumentShape::TravertineColumn {
            mon.body.position().y - half_h * 0.55
        } else {
            mon.body.position().y - half_h * 0.10
        };
        let target = Vec3::new(mon.xz.0, aim_y.max(0.55), mon.xz.1);
        self.fire_cannon_at_target(target, None);
    }

    fn step_substep(&mut self, sub_dt: f32) {
        self.elapsed += sub_dt;

        while let Some(&(fire_t, mon_idx, height_frac)) = DEMO_SALVO.get(self.demo_salvo_index) {
            if self.elapsed < fire_t {
                break;
            }
            self.demo_salvo_index += 1;
            if let Some(mon) = self.monuments.get(mon_idx) {
                let half_h = mon.shape.half_height();
                let base_y = mon.body.position().y - half_h;
                let target_y = base_y + (2.0 * half_h) * height_frac;
                let target = Vec3::new(mon.xz.0, target_y, mon.xz.1);
                self.fire_cannon_at_target(target, Some(68.0));
            }
        }

        // Continuous sphere-sweep lookahead so high-speed cannonballs cleave intact monuments
        // right as they arrive (across all internal `1/240 s` substeps) and plow naturally through
        // the newly spawned dynamic Voronoi shards during `self.physics.step(sub_dt)`.
        let mut pre_impacts: Vec<(usize, usize, Vec3, Vec3)> = Vec::new();
        for (p_idx, proj) in self.projectiles.iter_mut().enumerate() {
            let Some(b) = self.physics.body(proj.body_id) else {
                continue;
            };
            proj.prev_velocity = b.linear_velocity;
            if proj.impacts_delivered >= 2 {
                continue;
            }
            let speed = b.linear_velocity.length();
            if speed < 3.0 {
                continue;
            }
            let dir = b.linear_velocity / speed;
            let reach = speed * sub_dt + 0.06;
            if let Some(hit) =
                self.physics
                    .sweep_sphere(b.position, 0.21, dir, reach, Some(proj.body_id))
                && let Some(mon_idx) = self
                    .monuments
                    .iter()
                    .position(|m| m.body.owns_body(hit.body))
            {
                pre_impacts.push((p_idx, mon_idx, hit.point, b.linear_velocity));
            }
        }

        for (p_idx, mon_idx, hit_pt, vel) in pre_impacts {
            self.deliver_projectile_impact(p_idx, mon_idx, hit_pt, vel, false);
        }

        self.physics.step(sub_dt);

        // Secondary contact-manifold check for oblique / secondary grazing impacts.
        let mut post_impacts: Vec<(usize, usize, Vec3, Vec3)> = Vec::new();
        for manifold in self.physics.contact_manifolds() {
            for (p_idx, proj) in self.projectiles.iter().enumerate() {
                if proj.impacts_delivered >= 2 || proj.prev_velocity.length_squared() < 9.0 {
                    continue;
                }
                let other_id = if manifold.body_a == proj.body_id {
                    manifold.body_b
                } else if manifold.body_b == proj.body_id {
                    manifold.body_a
                } else {
                    continue;
                };
                if let Some(mon_idx) = self
                    .monuments
                    .iter()
                    .position(|m| m.body.owns_body(other_id))
                {
                    let contact_pt = manifold.points.first().map_or_else(
                        || self.monuments[mon_idx].body.position(),
                        |cp| 0.5 * (cp.world_a + cp.world_b),
                    );
                    post_impacts.push((p_idx, mon_idx, contact_pt, proj.prev_velocity));
                    break;
                }
            }
        }

        for (p_idx, mon_idx, contact_pt, pre_vel) in post_impacts {
            self.deliver_projectile_impact(p_idx, mon_idx, contact_pt, pre_vel, true);
        }

        // Clamp/sleep any stray body that ever leaves the outer terrace bounds without dirtying
        // `PhysicsWorld` topology when all bodies are already in bounds.
        let escaped: Vec<RigidBodyId> = self
            .physics
            .bodies()
            .filter_map(|(id, body)| {
                (!body.sleeping
                    && (body.position.y < -2.5
                        || body.position.x.abs() > 26.0
                        || body.position.z.abs() > 26.0))
                    .then_some(id)
            })
            .collect();
        for id in escaped {
            if let Some(body) = self.physics.body_mut(id) {
                body.position = body
                    .position
                    .clamp(Vec3::new(-24.0, -0.3, -24.0), Vec3::new(24.0, 12.0, 24.0));
                body.linear_velocity = Vec3::ZERO;
                body.angular_velocity = Vec3::ZERO;
                body.sleeping = true;
            }
        }

        self.physics.sync_to_scene(&mut self.scene);
    }

    fn deliver_projectile_impact(
        &mut self,
        p_idx: usize,
        mon_idx: usize,
        contact_pt: Vec3,
        pre_vel: Vec3,
        restore_follow_through: bool,
    ) {
        if self.projectiles[p_idx].impacts_delivered >= 2 {
            return;
        }
        self.projectiles[p_idx].impacts_delivered += 1;
        let dir = pre_vel.normalize_or(Vec3::NEG_Z);
        let blast_radius = match self.monuments[mon_idx].shape {
            MonumentShape::TravertineColumn => 1.25,
            MonumentShape::MarbleObelisk => 1.15,
            MonumentShape::HeroSpecimen => 1.45,
            MonumentShape::RubyMonolith => 1.85,
        };
        let impulse = dir * self.blast_force;
        let outcome = self.monuments[mon_idx].body.apply_impact(
            &mut self.physics,
            contact_pt,
            impulse,
            blast_radius,
        );
        if outcome.any_damage() {
            self.reveal_fractured_visuals(mon_idx);
            let ball_id = self.projectiles[p_idx].body_id;
            if let Some(ball) = self.physics.body_mut(ball_id) {
                let scale = if restore_follow_through { 0.48 } else { 0.58 };
                ball.linear_velocity = pre_vel * scale;
            }
        }
    }

    fn total_shards(&self) -> usize {
        self.monuments.iter().map(|m| m.body.shard_count()).sum()
    }

    fn detached_shards(&self) -> usize {
        self.monuments
            .iter()
            .map(|m| m.body.detached_shard_count())
            .sum()
    }

    fn intact_bonds(&self) -> usize {
        self.monuments
            .iter()
            .map(|m| m.body.intact_bond_count())
            .sum()
    }

    fn any_dynamic_body_awake(&self) -> bool {
        self.physics
            .bodies()
            .any(|(_, b)| b.inv_mass() > 0.0 && !b.sleeping)
    }
}

impl FeatureScene for VoronoiDestruction {
    fn scene(&self) -> &Scene {
        &self.scene
    }

    fn step(&mut self, dt: f32) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        let mut remaining = dt.min(0.25);
        while remaining > 1e-6 {
            let sub = remaining.min(MAX_STEP_DT);
            self.step_substep(sub);
            remaining -= sub;
        }
    }

    fn is_animating(&self) -> bool {
        self.demo_salvo_index < DEMO_SALVO.len() || self.any_dynamic_body_awake()
    }

    fn set_detail(&mut self, detail: Detail) {
        let default_shards = match detail {
            Detail::Low => 12.0,
            Detail::Balanced => 18.0,
            Detail::High => DEFAULT_SHARD_COUNT,
        };
        if (self.shard_count_slider - DEFAULT_SHARD_COUNT).abs() < 1e-3 {
            self.shard_count_slider = default_shards;
            if self.target_shard_count() != self.baked_shard_count {
                self.rebuild_courtyard(true);
            }
        }
    }

    fn controls(&self) -> Vec<Control> {
        vec![
            Control::choice(
                "material",
                "Material",
                DestructionMaterial::LABELS,
                self.material.index(),
            )
            .with_hint("Central specimen & cannon priority"),
            Control::slider(
                "shard-count",
                "Shard Count",
                self.shard_count_slider,
                SHARD_COUNT_RANGE.0,
                SHARD_COUNT_RANGE.1,
            ),
            Control::slider(
                "blast-force",
                "Blast Force",
                self.blast_force,
                BLAST_FORCE_RANGE.0,
                BLAST_FORCE_RANGE.1,
            ),
            Control::action("fire-cannon", "Fire Cannon"),
            Control::action("rebuild", "Rebuild"),
        ]
    }

    fn apply(&mut self, control: &str, input: ControlInput<'_>) {
        match (control, input) {
            ("material", ControlInput::Choice(idx)) => {
                if let Some(mat) = DestructionMaterial::from_index(idx)
                    && mat != self.material
                {
                    self.material = mat;
                    self.update_hero_specimen_material();
                }
            }
            ("shard-count", ControlInput::Slider(v)) if v.is_finite() => {
                self.shard_count_slider = v.clamp(SHARD_COUNT_RANGE.0, SHARD_COUNT_RANGE.1);
                if self.target_shard_count() != self.baked_shard_count {
                    self.rebuild_courtyard(false);
                }
            }
            ("blast-force", ControlInput::Slider(v)) if v.is_finite() => {
                self.blast_force = v.clamp(BLAST_FORCE_RANGE.0, BLAST_FORCE_RANGE.1);
            }
            ("fire-cannon", ControlInput::Action) => {
                self.fire_cannon();
            }
            ("rebuild", ControlInput::Action) => {
                self.rebuild_courtyard(false);
            }
            _ => {}
        }
    }

    fn readouts(&self) -> Vec<Readout> {
        let state_str = if self
            .monuments
            .iter()
            .all(|m| m.body.state() == DestructibleState::Intact)
        {
            "Intact"
        } else if self.any_dynamic_body_awake() {
            "Shattering"
        } else {
            "Settled"
        };
        vec![
            Readout::new(
                "Shards",
                format!("{}/{}", self.detached_shards(), self.total_shards()),
            ),
            Readout::new("Bonds", self.intact_bonds().to_string()),
            Readout::new("State", state_str),
        ]
    }

    fn click(&mut self, ray: &Ray) -> bool {
        if !ray.origin.is_finite() || !ray.dir.is_finite() || ray.dir.length_squared() < 1e-8 {
            return false;
        }
        let dir = ray.dir.normalize();
        // Raycast directly against `Scene` so clicking any visible monument (including translucent
        // ruby glass or standing/fallen Voronoi shards) shatters at the exact 3D hit point!
        let Some(hit) = self.scene.pick(ray) else {
            return false;
        };
        let hit_node = hit.tag;
        let hit_mon = self
            .monuments
            .iter()
            .position(|m| m.intact_node == hit_node || m.shard_nodes.contains(&hit_node));
        let Some(mon_idx) = hit_mon else {
            return false;
        };

        let radius = 1.45;
        let impulse = dir * self.blast_force;
        let outcome = self.monuments[mon_idx].body.apply_impact(
            &mut self.physics,
            hit.point,
            impulse,
            radius,
        );
        if outcome.any_damage() {
            self.reveal_fractured_visuals(mon_idx);
        }
        true
    }

    fn key(&mut self, key: &str) -> bool {
        if key == " " {
            self.fire_cannon();
            true
        } else {
            false
        }
    }

    fn tone_mapping(&self) -> Option<FeatureToneMapping> {
        Some(FeatureToneMapping::AgX)
    }

    fn ssao(&self) -> Option<FeatureSsao> {
        Some(FeatureSsao {
            enabled: true,
            radius: 0.52,
            intensity: 1.12,
            bent_normals: true,
            specular_occlusion: 0.65,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn destruction_courtyard_click_raycast_cannon_controls_and_idle_settling_work() {
        let mut demo = VoronoiDestruction::new();
        assert_eq!(demo.detached_shards(), 0);
        assert!(demo.intact_bonds() > 0);

        // 1. Click-to-shatter raycast against the central specimen pillar (`x = 0.15, z = 0.05`).
        let ray = Ray::new(Vec3::new(0.15, 1.35, 5.0), Vec3::NEG_Z);
        assert!(
            demo.click(&ray),
            "ray toward central specimen must hit and shatter"
        );
        assert!(
            demo.detached_shards() > 0,
            "click-to-shatter raycast must cleave Voronoi shards"
        );

        // 2. Rebuild resets all monuments to intact, then Fire Cannon launches a projectile that
        //    shatters its target and settles to `is_animating() == false`.
        demo.apply("rebuild", ControlInput::Action);
        assert_eq!(demo.detached_shards(), 0);
        assert!(!demo.is_animating(), "fresh manual rebuild starts at rest");

        demo.apply(
            "material",
            ControlInput::Choice(DestructionMaterial::Glass.index()),
        );
        demo.apply("blast-force", ControlInput::Slider(85.0));
        demo.apply("fire-cannon", ControlInput::Action);
        assert!(
            demo.is_animating(),
            "cannonball in flight keeps scene animating"
        );

        for _ in 0..90 {
            demo.step(1.0 / 60.0);
        }
        assert!(
            demo.detached_shards() > 0,
            "cannonball impact must shatter the ruby-glass target"
        );

        for _ in 0..1200 {
            demo.step(1.0 / 60.0);
            if !demo.is_animating() {
                break;
            }
        }
        assert!(
            !demo.is_animating(),
            "all dynamic Voronoi shards and cannonballs must settle to 0% idle GPU"
        );
    }
}
