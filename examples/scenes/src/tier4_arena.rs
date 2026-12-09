//! Unified Scene 6 (`Physics`) composition shared 1:1 across `examples/demo` and
//! `examples/rune-embed`.
//!
//! Combines deterministic CPU rigid-body simulation ([`PhysicsWorld`]) with pure-CPU state
//! controllers for opt-in zero-copy WebGPU compute (`1,048,576` curl-noise particles + `48×32`
//! flagpole Position-Based Dynamics cloth):
//! * **Concave `TriMesh` Amphitheater Basin**: 24-sided dished octagonal arena (`O(log N)` BVH
//!   triangle contact manifolds) with flat central masonry floor (`y = -1.75`) and sloped concave
//!   retaining bowl.
//! * **4-Point SAT `Box–Box` Masonry Towers**: 5-tier Gold & Obsidian Citadel tower (`15` rigid
//!   blocks) plus a 4-tier Copper & Gold target tower (`8` rigid blocks).
//! * **`DistanceJoint` Wrecking-Ball Pendulum & `HingeJoint` Swinging Gate**: overhead bronze
//!   gantry suspending a heavy wrecking ball on an exact [`DistanceJoint::rod`] (with live cable
//!   [`LineSegments`]), plus a motorized revolute [`HingeJoint`] gate with `[-1.25, +1.25]` rad
//!   angular limits.
//! * **Dynamic `Sphere`s, `Capsule`s, & Click-to-Fire Physical Cannon**: rolling chrome/clearcoat
//!   spheres and velvet/emerald capsules, [`Tier4Arena::fire_cannon`] launching high-velocity
//!   physical cannonballs along any 3D picking ray, and deterministic [`Tier4Arena::reset`].
//! * **Zero-Copy Compute Alignment & Controls**: golden flagpole mast at `(-1.25, -1.75..0.98, 0.0)`
//!   and 3D repulsion sphere at `(-0.28, -0.16, 0.36)` aligned 1:1 with `relic-render`'s
//!   `ClothPins::LeftFlagpole` `GpuSpringCloth`, plus `0..=1,048,576` (`1.05M`) particle count and
//!   `0.0..=2.5×` wind controls.

use std::collections::VecDeque;
use std::f32::consts::{PI, TAU};
use std::sync::Arc;

use relic_core::glam::{Quat, Vec2, Vec3};
use relic_core::{
    AmbientLight, BoxGeometry, CapsuleGeometry, CylinderGeometry, DirectionalLight,
    EnvironmentConfig, EnvironmentMap, HemisphereLight, LineSegments, LineVertexData, Mesh,
    MeshData, NodeId, PhysicalMaterial, PointLight, Ray, Scene, SphereGeometry, StandardMaterial,
    Texture2D, TorusGeometry, Transform, Vertex,
};
use relic_physics::{
    ColliderMaterial, DistanceJoint, HingeJoint, JointId, PhysicsShape, PhysicsWorld, RigidBody,
    RigidBodyId,
};

/// Deep cosmic obsidian fallback clear color (`0x04060c`) for [`Tier4Arena`].
pub const TIER4_BG_HEX: u32 = 0x04060c;

/// Vertical world-space `Y` coordinate of the flat inner amphitheater floor (`-1.75`), placing
/// `GpuSpringCloth` (`y = -0.73..+0.73`) cleanly elevated on its flagpole above the arena floor.
pub const ARENA_FLOOR_Y: f32 = -1.75;

/// Maximum zero-copy WebGPU compute particle count (`1,048,576` = `2^20` = `1.05M`).
pub const MAX_COMPUTE_PARTICLES: u32 = 1_048_576;

/// Default active WebGPU compute particle count (`1,048,576`).
pub const DEFAULT_COMPUTE_PARTICLES: u32 = 1_048_576;

/// World-space `(width, height)` dimensions of the flagpole `GpuSpringCloth` banner.
pub const TIER4_CLOTH_SIZE: Vec2 = Vec2::new(2.50, 1.46);

/// Grid resolution `(cols, rows)` of the flagpole `GpuSpringCloth` (`48 × 32` = `2,914` tris).
pub const TIER4_CLOTH_GRID: (u32, u32) = (48, 32);

/// World-space center of the glowing 3D sphere collider repelling the `GpuSpringCloth` banner.
pub const TIER4_CLOTH_COLLIDER_CENTER: Vec3 = Vec3::new(-0.28, -0.16, 0.36);

/// World-space radius of the glowing 3D sphere collider repelling the `GpuSpringCloth` banner.
pub const TIER4_CLOTH_COLLIDER_RADIUS: f32 = 0.38;

/// Maximum number of active player-fired cannonballs retained before recycling the oldest shot.
const MAX_ACTIVE_CANNONBALLS: usize = 20;

/// Stepper ladder for `[-]` / `[=]` compute particle count adjustments in `demo` and `rune-embed`.
pub const COMPUTE_PARTICLE_LADDER: &[u32] = &[
    0, 16_384, 65_536, 131_072, 262_144, 524_288, 786_432, 1_048_576,
];

/// Steps `current` up or down along [`COMPUTE_PARTICLE_LADDER`] (or by `±32,768` when `fine`).
pub fn step_compute_particle_count(current: u32, up: bool, fine: bool) -> u32 {
    if fine {
        let delta = 32_768_u32;
        return if up {
            current.saturating_add(delta).min(MAX_COMPUTE_PARTICLES)
        } else {
            current.saturating_sub(delta)
        };
    }
    if up {
        for &step in COMPUTE_PARTICLE_LADDER {
            if step > current {
                return step;
            }
        }
        MAX_COMPUTE_PARTICLES
    } else {
        for &step in COMPUTE_PARTICLE_LADDER.iter().rev() {
            if step < current {
                return step;
            }
        }
        0
    }
}

/// Maps a `[0.0, 1.0]` UI slider fraction onto `0..=MAX_COMPUTE_PARTICLES` (`1,048,576`),
/// snapping near `0` and `MAX_COMPUTE_PARTICLES` and quantizing to 256-particle workgroups.
pub fn compute_particles_from_slider_frac(frac: f32) -> u32 {
    let t = frac.clamp(0.0, 1.0);
    if t <= 0.005 {
        return 0;
    }
    if t >= 0.992 {
        return MAX_COMPUTE_PARTICLES;
    }
    // Quadratic curve gives fine control across 16k..250k while reaching 1,048,576 at 1.0.
    let raw = (t * t * MAX_COMPUTE_PARTICLES as f32).round() as u32;
    ((raw.max(256) + 128) / 256 * 256).min(MAX_COMPUTE_PARTICLES)
}

/// Inverse of [`compute_particles_from_slider_frac`], returning a `[0.0, 1.0]` slider thumb fraction.
pub fn slider_frac_from_compute_particles(count: u32) -> f32 {
    if count == 0 {
        return 0.0;
    }
    let clamped = count.min(MAX_COMPUTE_PARTICLES) as f32;
    (clamped / MAX_COMPUTE_PARTICLES as f32)
        .sqrt()
        .clamp(0.0, 1.0)
}

/// Unified Scene 6 (`Tier 4 Arena`) rigid-body & compute showcase controller.
pub struct Tier4Arena {
    /// Live 3D [`Scene`] synchronized with [`Self::physics`].
    pub scene: Scene,
    /// Deterministic fixed-substep rigid-body world.
    pub physics: PhysicsWorld,
    env_map: Arc<EnvironmentMap>,
    basin_mesh: Arc<MeshData>,
    basin_node: NodeId,
    citadel_blocks: Vec<RigidBodyId>,
    pendulum_blocks: Vec<RigidBodyId>,
    gantry_anchor_pos: Vec3,
    wrecking_ball_body: RigidBodyId,
    pendulum_joint: JointId,
    pendulum_cable_node: NodeId,
    hinge_gate_body: RigidBodyId,
    hinge_joint: JointId,
    cloth_collider_node: NodeId,
    cannonballs: VecDeque<(RigidBodyId, NodeId)>,
    shots_fired: u32,
    sim_time: f32,
    compute_particles_enabled: bool,
    compute_cloth_enabled: bool,
    compute_particle_count: u32,
    wind_strength: f32,
}

impl Default for Tier4Arena {
    fn default() -> Self {
        Self::new()
    }
}

impl Tier4Arena {
    /// Constructs the deterministic Tier 4 Arena with concave `TriMesh` amphitheater, two stacked
    /// masonry towers, `DistanceJoint` wrecking-ball pendulum, `HingeJoint` gate, rolling spheres &
    /// capsules, flagpole cloth mount, and `1,048,576` compute particle defaults.
    pub fn new() -> Self {
        let env_map = Arc::new(EnvironmentMap::nebula_studio(128, 64));
        let basin_mesh = Arc::new(build_concave_arena_basin_mesh(
            3.05,
            5.65,
            ARENA_FLOOR_Y,
            -0.38,
            24,
        ));
        let mut init_scene = Scene::new();
        let dummy_node = init_scene.add_group("placeholder", Transform::IDENTITY);
        let mut arena = Self {
            scene: init_scene,
            physics: PhysicsWorld::new(),
            env_map,
            basin_mesh,
            basin_node: dummy_node,
            citadel_blocks: Vec::new(),
            pendulum_blocks: Vec::new(),
            gantry_anchor_pos: Vec3::new(2.55, 1.68, 0.58),
            wrecking_ball_body: RigidBodyId::default_placeholder(),
            pendulum_joint: JointId::default_placeholder(),
            pendulum_cable_node: dummy_node,
            hinge_gate_body: RigidBodyId::default_placeholder(),
            hinge_joint: JointId::default_placeholder(),
            cloth_collider_node: dummy_node,
            cannonballs: VecDeque::new(),
            shots_fired: 0,
            sim_time: 0.0,
            compute_particles_enabled: true,
            compute_cloth_enabled: true,
            compute_particle_count: DEFAULT_COMPUTE_PARTICLES,
            wind_strength: 1.0,
        };
        arena.rebuild_world();
        arena
    }

    /// Resets all rigid bodies, masonry towers, joints, and fired cannonballs to their exact
    /// deterministic initial state while preserving current compute particle & wind settings.
    pub fn reset(&mut self) {
        self.shots_fired = 0;
        self.sim_time = 0.0;
        self.cannonballs.clear();
        self.citadel_blocks.clear();
        self.pendulum_blocks.clear();
        self.rebuild_world();
    }

    fn rebuild_world(&mut self) {
        let env_cfg = EnvironmentConfig::from_arc(Arc::clone(&self.env_map))
            .with_intensity(1.05)
            .with_skybox(true)
            .with_background_blur(0.32)
            .with_background_intensity(0.24);

        let mut scene = Scene::new()
            .with_background(TIER4_BG_HEX)
            .with_ambient_light(AmbientLight::new(0x182032, 0.10))
            .with_hemisphere_light(HemisphereLight::new(0x8bb8ff, 0x241812, 0.18))
            .with_directional_light(
                DirectionalLight::new(Vec3::new(-0.48, 0.82, 0.32), 2.15)
                    .with_color_hex(0xfff0d4)
                    .with_csm(3, 46.0),
            )
            .with_environment(env_cfg);

        // Warm gold arena key light + electric cyan compute-vortex accent light.
        scene.add_point_light(PointLight::new(
            Vec3::new(1.45, 2.25, 1.35),
            0xffb84d,
            4.2,
            14.0,
        ));
        scene.add_point_light(PointLight::new(
            Vec3::new(-1.65, 1.45, -1.35),
            0x38bdf8,
            3.4,
            13.0,
        ));

        let arena_tex = scene.add_texture(build_arena_grid_texture(256));
        let mut physics = PhysicsWorld::new().with_solver_iterations(12, 5);

        // 1. Concave `TriMesh` octagonal amphitheater basin + sub-floor tunneling safety slab.
        let basin_node = scene.add_mesh(
            Mesh::new(
                relic_core::Geometry::Custom(Arc::clone(&self.basin_mesh)),
                StandardMaterial::new([0.085, 0.105, 0.150], 0.24, 0.34).with_albedo_map(arena_tex),
            )
            .with_name("Concave TriMesh Arena Basin")
            .with_pickable(true),
        );
        physics.add_body(
            RigidBody::fixed(PhysicsShape::trimesh(Arc::clone(&self.basin_mesh)))
                .with_restitution(0.22)
                .with_friction(0.68),
        );
        physics.add_body(
            RigidBody::fixed(PhysicsShape::box_shape(Vec3::new(12.0, 0.5, 12.0)))
                .with_xyz(0.0, ARENA_FLOOR_Y - 0.501, 0.0)
                .with_friction(0.75),
        );

        // Golden octagonal inner ring inlay at `r = 3.05`.
        scene.add_mesh(
            Mesh::new(
                TorusGeometry::new(3.05, 0.035, 12, 64),
                StandardMaterial::gold(),
            )
            .with_xyz(0.0, ARENA_FLOOR_Y + 0.01, 0.0)
            .with_rotation(Quat::from_rotation_x(std::f32::consts::FRAC_PI_2))
            .with_pickable(false),
        );

        // 2. Flagpole mast (`x = -1.25, z = 0.0`) & glowing 3D cloth collider sphere (`(-0.28, -0.16, 0.36)`).
        let pole_x = -0.5 * TIER4_CLOTH_SIZE.x;
        let pole_top = 0.98_f32;
        let pole_h = pole_top - ARENA_FLOOR_Y;
        scene.add_mesh(
            Mesh::new(
                CylinderGeometry::new(0.055, 0.075, pole_h, 20),
                StandardMaterial::gold(),
            )
            .with_name("Cloth Flagpole Mast")
            .with_xyz(pole_x, ARENA_FLOOR_Y + pole_h * 0.5, 0.0)
            .with_pickable(false),
        );
        scene.add_mesh(
            Mesh::new(
                SphereGeometry::new(0.11, 18),
                StandardMaterial::emissive_hex(0xffcf66, 2.4),
            )
            .with_xyz(pole_x, pole_top + 0.08, 0.0)
            .with_cast_shadow(false)
            .with_pickable(false),
        );
        for ring_y in [-0.5 * TIER4_CLOTH_SIZE.y, 0.5 * TIER4_CLOTH_SIZE.y] {
            scene.add_mesh(
                Mesh::new(
                    TorusGeometry::new(0.08, 0.018, 10, 24),
                    StandardMaterial::chrome(),
                )
                .with_xyz(pole_x, ring_y, 0.0)
                .with_rotation(Quat::from_rotation_x(std::f32::consts::FRAC_PI_2))
                .with_pickable(false),
            );
        }

        let col_c = TIER4_CLOTH_COLLIDER_CENTER;
        let col_r = TIER4_CLOTH_COLLIDER_RADIUS;
        let stem_h = (col_c.y - col_r) - ARENA_FLOOR_Y;
        if stem_h > 0.05 {
            scene.add_mesh(
                Mesh::new(
                    CylinderGeometry::new(0.05, 0.09, stem_h, 16),
                    StandardMaterial::obsidian(),
                )
                .with_xyz(col_c.x, ARENA_FLOOR_Y + stem_h * 0.5, col_c.z)
                .with_pickable(false),
            );
        }
        let cloth_collider_node = scene.add_mesh(
            Mesh::new(
                SphereGeometry::new(col_r, 28),
                PhysicalMaterial::clearcoat_paint(0x0ea5e9, 0.25, 0.05).with_emissive(0.28),
            )
            .with_name("Cloth Repulsion Sphere")
            .with_position(col_c)
            .with_pickable(false),
        );
        physics.add_body(RigidBody::fixed(PhysicsShape::sphere(col_r)).with_position(col_c));

        // 3. Tower A: 5-Tier Gold & Obsidian Citadel (`15` dynamic Box bodies, 4-point SAT stacks).
        let citadel_center = Vec3::new(1.28, ARENA_FLOOR_Y, -0.82);
        self.citadel_blocks = build_masonry_tower(
            &mut scene,
            &mut physics,
            citadel_center,
            5,
            true,
            "Citadel Block",
        );

        // 4. Tower B: 4-Tier Copper & Gold Pendulum Target Stack (`12` dynamic Box bodies).
        let target_center = Vec3::new(2.55, ARENA_FLOOR_Y, 0.58);
        self.pendulum_blocks = build_masonry_tower(
            &mut scene,
            &mut physics,
            target_center,
            4,
            false,
            "Target Block",
        );

        // 5. `DistanceJoint::rod` Wrecking-Ball Gantry & Heavy Pendulum Bob aimed at Tower B!
        let gantry_pos = Vec3::new(2.55, 1.68, 0.58);
        self.gantry_anchor_pos = gantry_pos;
        build_wrecking_gantry(&mut scene, gantry_pos, ARENA_FLOOR_Y);

        let gantry_anchor = physics
            .add_body(RigidBody::fixed(PhysicsShape::sphere(0.08)).with_position(gantry_pos));
        let rod_len = 1.96_f32;
        let swing_angle = 0.92_f32;
        let ball_start = gantry_pos
            + Vec3::new(
                rod_len * swing_angle.sin(),
                -rod_len * swing_angle.cos(),
                0.0,
            );
        let ball_node = scene.add_mesh(
            Mesh::new(
                SphereGeometry::new(0.36, 28),
                StandardMaterial::gold().with_emissive(0.18),
            )
            .with_name("Wrecking Ball")
            .with_position(ball_start),
        );
        let wrecking_ball_body = physics.add_body(
            RigidBody::dynamic(PhysicsShape::sphere(0.36), 9.5)
                .with_position(ball_start)
                .with_velocity(Vec3::new(-1.85, -0.65, 0.0))
                .with_restitution(0.35)
                .with_friction(0.55)
                .with_can_sleep(false)
                .with_scene_node(ball_node),
        );
        let pendulum_joint = physics.add_distance_joint(
            DistanceJoint::rod(
                gantry_anchor,
                Vec3::ZERO,
                wrecking_ball_body,
                Vec3::ZERO,
                rod_len,
            )
            .with_collide_connected(false),
        );
        let pendulum_cable_node = scene.add_lines(
            LineSegments::from_colored_vertices(vec![
                LineVertexData::new(gantry_pos, [0.95, 0.78, 0.36, 1.0]),
                LineVertexData::new(ball_start, [0.95, 0.78, 0.36, 1.0]),
            ])
            .with_name("pendulum_rod_cable"),
        );

        // 6. Motorized Revolute `HingeJoint` Swinging Armored Gate.
        let post_pos = Vec3::new(-0.35, ARENA_FLOOR_Y + 0.56, 1.52);
        let post_half = Vec3::new(0.11, 0.56, 0.11);
        let post_node = scene.add_mesh(
            Mesh::new(
                BoxGeometry::new(post_half.x * 2.0, post_half.y * 2.0, post_half.z * 2.0),
                StandardMaterial::obsidian(),
            )
            .with_name("Hinge Gate Post")
            .with_position(post_pos),
        );
        let post_body = physics.add_body(
            RigidBody::fixed(PhysicsShape::box_shape(post_half))
                .with_position(post_pos)
                .with_scene_node(post_node),
        );

        let leaf_half = Vec3::new(0.56, 0.44, 0.07);
        let leaf_pos = post_pos + Vec3::new(post_half.x + leaf_half.x + 0.02, 0.02, 0.0);
        let leaf_node = scene.add_mesh(
            Mesh::new(
                BoxGeometry::new(leaf_half.x * 2.0, leaf_half.y * 2.0, leaf_half.z * 2.0),
                StandardMaterial::copper(),
            )
            .with_name("Swinging Hinge Gate")
            .with_position(leaf_pos),
        );
        let hinge_gate_body = physics.add_body(
            RigidBody::dynamic(PhysicsShape::box_shape(leaf_half), 2.8)
                .with_position(leaf_pos)
                .with_damping(0.12, 0.18)
                .with_can_sleep(false)
                .with_scene_node(leaf_node),
        );
        let hinge_joint = physics.add_hinge_joint(
            HingeJoint::new(
                post_body,
                Vec3::new(post_half.x + 0.01, 0.02, 0.0),
                Vec3::Y,
                hinge_gate_body,
                Vec3::new(-leaf_half.x - 0.01, 0.0, 0.0),
                Vec3::Y,
            )
            .with_limits(-1.22, 1.22)
            .with_motor(2.1, 0.85),
        );

        // 7. Dynamic `Sphere`s & `Capsule`s rolling down the concave `TriMesh` slopes!
        let sphere_specs = [
            (
                Vec3::new(-3.65, -0.55, 1.45),
                Vec3::new(2.2, 0.0, -0.9),
                0.28_f32,
                StandardMaterial::chrome(),
            ),
            (
                Vec3::new(-2.95, -0.62, -2.35),
                Vec3::new(1.8, 0.0, 1.6),
                0.26,
                PhysicalMaterial::clearcoat_paint(0xe11d48, 0.34, 0.05),
            ),
            (
                Vec3::new(0.15, -0.45, -3.55),
                Vec3::new(0.6, 0.0, 2.4),
                0.25,
                StandardMaterial::emissive_hex(0x38bdf8, 1.8),
            ),
        ];
        for (i, (pos, vel, r, mat)) in sphere_specs.into_iter().enumerate() {
            let node = scene.add_mesh(
                Mesh::new(SphereGeometry::new(r, 24), mat)
                    .with_name(format!("Arena Sphere {i}"))
                    .with_position(pos),
            );
            physics.add_body(
                RigidBody::dynamic(PhysicsShape::sphere(r), 1.8)
                    .with_position(pos)
                    .with_velocity(vel)
                    .with_material(ColliderMaterial::new(0.55, 0.45))
                    .with_scene_node(node),
            );
        }

        let capsule_specs = [
            (
                Vec3::new(-2.15, -0.45, 2.55),
                Quat::from_rotation_z(0.55) * Quat::from_rotation_x(0.35),
                0.19_f32,
                0.24_f32,
                PhysicalMaterial::velvet(0x581c87, 0xf5d0fe, 0.44),
            ),
            (
                Vec3::new(3.45, -0.42, -1.85),
                Quat::from_rotation_x(-0.62),
                0.18,
                0.24,
                PhysicalMaterial::clearcoat_paint(0x10b981, 0.30, 0.05),
            ),
        ];
        for (i, (pos, rot, r, hh, mat)) in capsule_specs.into_iter().enumerate() {
            let node = scene.add_mesh(
                Mesh::new(CapsuleGeometry::new(r, hh * 2.0, 12, 24), mat)
                    .with_name(format!("Arena Capsule {i}"))
                    .with_position(pos)
                    .with_rotation(rot),
            );
            physics.add_body(
                RigidBody::dynamic(PhysicsShape::capsule(r, hh), 1.6)
                    .with_position(pos)
                    .with_rotation(rot)
                    .with_restitution(0.38)
                    .with_friction(0.52)
                    .with_scene_node(node),
            );
        }

        physics.sync_to_scene(&mut scene);

        self.scene = scene;
        self.physics = physics;
        self.basin_node = basin_node;
        self.wrecking_ball_body = wrecking_ball_body;
        self.pendulum_joint = pendulum_joint;
        self.pendulum_cable_node = pendulum_cable_node;
        self.hinge_gate_body = hinge_gate_body;
        self.hinge_joint = hinge_joint;
        self.cloth_collider_node = cloth_collider_node;
    }

    /// Launches a gravity-compensated physical cannonball sphere along `ray`, recycling the oldest
    /// shot once more than `20` cannonballs are active, and returns its [`RigidBodyId`].
    pub fn fire_cannon(&mut self, ray: Ray) -> RigidBodyId {
        let dir = ray.dir.normalize_or(Vec3::NEG_Z);
        let spawn_pos = ray.origin + dir * 1.45;
        let radius = 0.27_f32;
        let speed = 21.5_f32;

        let center_d = (Vec3::ZERO - ray.origin).dot(dir).clamp(4.0, 20.0);
        let hit_d = self
            .scene
            .pick(&Ray::new(ray.origin, dir))
            .filter(|h| h.distance > 0.5)
            .map(|h| {
                if h.tag == self.basin_node {
                    h.distance.min(center_d)
                } else {
                    h.distance
                }
            })
            .unwrap_or(center_d)
            .clamp(2.5, 24.0);
        let target_pt = ray.origin + dir * hit_d;
        let delta = target_pt - spawn_pos;
        let flight_dist = delta.length().max(0.5);
        let t_flight = flight_dist / speed;
        let launch_vel = delta / t_flight - 0.5 * self.physics.gravity * t_flight;

        if self.cannonballs.len() >= MAX_ACTIVE_CANNONBALLS
            && let Some((old_body, old_node)) = self.cannonballs.pop_front()
        {
            let _ = self.physics.remove_body(old_body);
            self.scene.set_visible(old_node, false);
        }

        let shot_idx = self.shots_fired;
        self.shots_fired = self.shots_fired.saturating_add(1);

        let mat = if shot_idx.is_multiple_of(2) {
            StandardMaterial::amber_core()
        } else {
            StandardMaterial::gold().with_emissive(0.45)
        };
        let node = self.scene.add_mesh(
            Mesh::new(SphereGeometry::new(radius, 22), mat)
                .with_name(format!("Cannonball #{shot_idx}"))
                .with_position(spawn_pos),
        );
        let body_id = self.physics.add_body(
            RigidBody::dynamic(PhysicsShape::sphere(radius), 5.2)
                .with_position(spawn_pos)
                .with_velocity(launch_vel)
                .with_restitution(0.42)
                .with_friction(0.52)
                .with_can_sleep(false)
                .with_scene_node(node),
        );
        self.cannonballs.push_back((body_id, node));
        self.physics.sync_to_scene(&mut self.scene);
        body_id
    }

    /// Fires a cannonball from `camera_eye` directly into the mid-section of the 5-tier Citadel
    /// tower (`[Space]` / `Fire Cannon` button action).
    pub fn fire_cannon_at_citadel(&mut self, camera_eye: Vec3) -> RigidBodyId {
        let aim_target = Vec3::new(1.28, ARENA_FLOOR_Y + 0.92, -0.82);
        let dir = (aim_target - camera_eye).normalize_or(Vec3::NEG_Z);
        self.fire_cannon(Ray::new(camera_eye, dir))
    }

    /// Advances [`Self::physics`] by `dt`, synchronizes all rigid-body transforms into
    /// [`Self::scene`], and updates the live wrecking-ball cable [`LineSegments`].
    pub fn step(&mut self, dt: f32) {
        if !dt.is_finite() || dt <= 0.0 {
            self.physics.sync_to_scene(&mut self.scene);
            return;
        }
        let clamped = dt.min(0.05);
        self.sim_time += clamped;

        // Periodically nudge the hinge gate with an oscillating breeze torque so it keeps swinging.
        let gate_wave = (self.sim_time * 2.1).sin();
        if let Some(gate) = self.physics.body_mut(self.hinge_gate_body) {
            gate.torque_accum += Vec3::Y * (gate_wave * 3.4);
            gate.sleeping = false;
        }

        let _ = self.physics.step(clamped);
        self.physics.sync_to_scene(&mut self.scene);

        if let Some(ball) = self.physics.body(self.wrecking_ball_body)
            && let Some(entry) = self.scene.lines_mut(self.pendulum_cable_node)
        {
            let col = [0.96, 0.79, 0.38, 1.0];
            entry.vertices = vec![
                LineVertexData::new(self.gantry_anchor_pos, col),
                LineVertexData::new(ball.position, col),
            ];
        }
    }

    /// Number of live rigid bodies currently in [`Self::physics`].
    #[inline]
    pub fn body_count(&self) -> usize {
        self.physics.body_count()
    }

    /// Number of active contact points solved in the latest substep.
    #[inline]
    pub fn active_contact_count(&self) -> usize {
        self.physics.active_contact_count()
    }

    /// Number of live joints (`DistanceJoint` + `HingeJoint`) in [`Self::physics`].
    #[inline]
    pub fn joint_count(&self) -> usize {
        self.physics.joint_count()
    }

    /// Total number of cannonballs fired since creation or the last [`Self::reset`].
    #[inline]
    pub const fn shots_fired(&self) -> u32 {
        self.shots_fired
    }

    /// `RigidBodyId`s of the 5-tier Gold & Obsidian Citadel tower blocks.
    #[inline]
    pub fn citadel_blocks(&self) -> &[RigidBodyId] {
        &self.citadel_blocks
    }

    /// `RigidBodyId`s of the 4-tier pendulum target tower blocks.
    #[inline]
    pub fn pendulum_blocks(&self) -> &[RigidBodyId] {
        &self.pendulum_blocks
    }

    /// `RigidBodyId` of the `DistanceJoint::rod` wrecking ball.
    #[inline]
    pub const fn wrecking_ball_body(&self) -> RigidBodyId {
        self.wrecking_ball_body
    }

    /// World-space overhead gantry pivot of the wrecking-ball pendulum.
    #[inline]
    pub const fn gantry_anchor_pos(&self) -> Vec3 {
        self.gantry_anchor_pos
    }

    /// `JointId` of the `DistanceJoint::rod` wrecking-ball constraint.
    #[inline]
    pub const fn pendulum_joint(&self) -> JointId {
        self.pendulum_joint
    }

    /// `JointId` of the `HingeJoint` swinging gate constraint.
    #[inline]
    pub const fn hinge_joint(&self) -> JointId {
        self.hinge_joint
    }

    /// Whether the opt-in `1,048,576` zero-copy WebGPU compute particle vortex is enabled.
    #[inline]
    pub const fn compute_particles_enabled(&self) -> bool {
        self.compute_particles_enabled
    }

    /// Enables or disables the opt-in WebGPU compute particle vortex.
    pub fn set_compute_particles_enabled(&mut self, enabled: bool) {
        self.compute_particles_enabled = enabled;
    }

    /// Toggles [`Self::compute_particles_enabled`] and returns the new state.
    pub fn toggle_compute_particles(&mut self) -> bool {
        self.compute_particles_enabled = !self.compute_particles_enabled;
        self.compute_particles_enabled
    }

    /// Whether the opt-in zero-copy `GpuSpringCloth` banner is enabled.
    #[inline]
    pub const fn compute_cloth_enabled(&self) -> bool {
        self.compute_cloth_enabled
    }

    /// Enables or disables the opt-in `GpuSpringCloth` banner (and its repulsion-sphere highlight).
    pub fn set_compute_cloth_enabled(&mut self, enabled: bool) {
        self.compute_cloth_enabled = enabled;
        self.scene.set_visible(self.cloth_collider_node, enabled);
    }

    /// Toggles [`Self::compute_cloth_enabled`] and returns the new state.
    pub fn toggle_compute_cloth(&mut self) -> bool {
        let next = !self.compute_cloth_enabled;
        self.set_compute_cloth_enabled(next);
        next
    }

    /// Active WebGPU compute particle count (`0..=1,048,576`).
    #[inline]
    pub const fn compute_particle_count(&self) -> u32 {
        self.compute_particle_count
    }

    /// Sets the active WebGPU compute particle count (clamped to `0..=1,048,576`).
    pub fn set_compute_particle_count(&mut self, count: u32) {
        self.compute_particle_count = count.min(MAX_COMPUTE_PARTICLES);
    }

    /// Effective compute particle count drawn this frame (`0` when disabled).
    #[inline]
    pub const fn effective_compute_particles(&self) -> u32 {
        if self.compute_particles_enabled {
            self.compute_particle_count
        } else {
            0
        }
    }

    /// Wind multiplier (`0.0..=2.5`) driving `GpuSpringCloth` aerodynamic billowing.
    #[inline]
    pub const fn wind_strength(&self) -> f32 {
        self.wind_strength
    }

    /// Sets [`Self::wind_strength`] clamped to `0.0..=2.5`.
    pub fn set_wind_strength(&mut self, strength: f32) {
        if strength.is_finite() {
            self.wind_strength = strength.clamp(0.0, 2.5);
        }
    }

    /// World-space wind velocity vector fed into `ClothParams::with_wind`.
    #[inline]
    pub fn cloth_wind_vector(&self) -> Vec3 {
        Vec3::new(6.8, 0.65, -1.65) * self.wind_strength
    }
}

trait PlaceholderHandle {
    fn default_placeholder() -> Self;
}

impl PlaceholderHandle for RigidBodyId {
    fn default_placeholder() -> Self {
        let mut tmp = PhysicsWorld::new();
        tmp.add_body(RigidBody::fixed(PhysicsShape::sphere(0.1)))
    }
}

impl PlaceholderHandle for JointId {
    fn default_placeholder() -> Self {
        let mut tmp = PhysicsWorld::new();
        let a = tmp.add_body(RigidBody::fixed(PhysicsShape::sphere(0.1)));
        let b = tmp.add_body(RigidBody::dynamic(PhysicsShape::sphere(0.1), 1.0));
        tmp.add_distance_joint(DistanceJoint::rod(a, Vec3::ZERO, b, Vec3::ZERO, 1.0))
    }
}

/// Builds a multi-tier Kapla/citadel masonry tower (`2` pillars + `1` cross-lintel per tier,
/// rotating `90°` each tier for authentic 3D architectural interlocking & 4-point SAT contacts).
fn build_masonry_tower(
    scene: &mut Scene,
    physics: &mut PhysicsWorld,
    base_center: Vec3,
    tiers: usize,
    gold_and_obsidian: bool,
    label_prefix: &str,
) -> Vec<RigidBodyId> {
    let mut ids = Vec::with_capacity(tiers * 3);
    let pillar_half = Vec3::new(0.16, 0.22, 0.16);
    let lintel_half = Vec3::new(0.52, 0.09, 0.22);
    let tier_h = pillar_half.y * 2.0 + lintel_half.y * 2.0;

    for tier in 0..tiers {
        let y_base = base_center.y + tier as f32 * tier_h;
        let rotated = !tier.is_multiple_of(2);
        let rot = if rotated {
            Quat::from_rotation_y(std::f32::consts::FRAC_PI_2)
        } else {
            Quat::IDENTITY
        };
        let span_axis = if rotated { Vec3::Z } else { Vec3::X };

        let pillar_mat = if gold_and_obsidian {
            if tier.is_multiple_of(2) {
                StandardMaterial::obsidian()
            } else {
                StandardMaterial::gold()
            }
        } else if tier.is_multiple_of(2) {
            StandardMaterial::copper()
        } else {
            StandardMaterial::obsidian()
        };

        for side in [-0.32_f32, 0.32] {
            let p_pos =
                Vec3::new(base_center.x, y_base + pillar_half.y, base_center.z) + span_axis * side;
            let p_node = scene.add_mesh(
                Mesh::new(
                    BoxGeometry::new(
                        pillar_half.x * 2.0,
                        pillar_half.y * 2.0,
                        pillar_half.z * 2.0,
                    ),
                    pillar_mat,
                )
                .with_name(format!("{label_prefix} T{tier} Pillar"))
                .with_position(p_pos)
                .with_rotation(rot),
            );
            let id = physics.add_body(
                RigidBody::dynamic(PhysicsShape::box_shape(pillar_half), 1.45)
                    .with_position(p_pos)
                    .with_rotation(rot)
                    .with_restitution(0.08)
                    .with_friction(0.74)
                    .with_damping(0.06, 0.10)
                    .with_scene_node(p_node),
            );
            ids.push(id);
        }

        let lintel_y = y_base + pillar_half.y * 2.0 + lintel_half.y;
        let l_pos = Vec3::new(base_center.x, lintel_y, base_center.z);
        let lintel_mat = if gold_and_obsidian {
            StandardMaterial::gold()
        } else {
            StandardMaterial::gold().with_roughness(0.14)
        };
        let l_node = scene.add_mesh(
            Mesh::new(
                BoxGeometry::new(
                    lintel_half.x * 2.0,
                    lintel_half.y * 2.0,
                    lintel_half.z * 2.0,
                ),
                lintel_mat,
            )
            .with_name(format!("{label_prefix} T{tier} Lintel"))
            .with_position(l_pos)
            .with_rotation(rot),
        );
        let lid = physics.add_body(
            RigidBody::dynamic(PhysicsShape::box_shape(lintel_half), 1.65)
                .with_position(l_pos)
                .with_rotation(rot)
                .with_restitution(0.08)
                .with_friction(0.74)
                .with_damping(0.06, 0.10)
                .with_scene_node(l_node),
        );
        ids.push(lid);
    }

    ids
}

fn build_wrecking_gantry(scene: &mut Scene, pivot: Vec3, floor_y: f32) {
    let leg_h = (pivot.y + 0.12) - floor_y;
    let leg_y = floor_y + leg_h * 0.5;
    for dz in [-0.92_f32, 0.92] {
        scene.add_mesh(
            Mesh::new(
                CylinderGeometry::new(0.06, 0.085, leg_h, 16),
                StandardMaterial::obsidian(),
            )
            .with_xyz(pivot.x, leg_y, pivot.z + dz)
            .with_pickable(false),
        );
    }
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(0.16, 0.14, 2.04),
            StandardMaterial::copper(),
        )
        .with_xyz(pivot.x, pivot.y + 0.10, pivot.z)
        .with_pickable(false),
    );
    scene.add_mesh(
        Mesh::new(SphereGeometry::new(0.10, 16), StandardMaterial::gold())
            .with_position(pivot)
            .with_pickable(false),
    );
}

/// Builds a concave 24-sided amphitheater [`MeshData`] with a flat inner floor (`r <= flat_r` at
/// `floor_y`) and an upward-curving outer retaining ramp (`flat_r..=outer_r` rising to `rim_y`).
fn build_concave_arena_basin_mesh(
    flat_r: f32,
    outer_r: f32,
    floor_y: f32,
    rim_y: f32,
    slices: u32,
) -> MeshData {
    let n_slices = slices.clamp(8, 64);
    let rings: [f32; 5] = [
        0.0,
        flat_r,
        flat_r + (outer_r - flat_r) * 0.35,
        flat_r + (outer_r - flat_r) * 0.70,
        outer_r,
    ];

    let height_at = |r: f32| -> (f32, f32) {
        if r <= flat_r {
            (floor_y, 0.0)
        } else {
            let t = ((r - flat_r) / (outer_r - flat_r).max(1e-4)).clamp(0.0, 1.0);
            let y = floor_y + (rim_y - floor_y) * t * t;
            let dy_dr = 2.0 * (rim_y - floor_y) * t / (outer_r - flat_r).max(1e-4);
            (y, dy_dr)
        }
    };

    let mut vertices = Vec::with_capacity(1 + 4 * n_slices as usize);
    let mut indices = Vec::with_capacity((n_slices * 21) as usize);

    // Center vertex 0.
    vertices.push(Vertex::new(
        [0.0, floor_y, 0.0],
        [0.0, 1.0, 0.0],
        [0.5, 0.5],
    ));

    for &r in &rings[1..] {
        let (y, slope) = height_at(r);
        for s in 0..n_slices {
            let theta = (s as f32 / n_slices as f32) * TAU;
            let (sin_t, cos_t) = theta.sin_cos();
            let x = r * cos_t;
            let z = r * sin_t;
            let nrm = Vec3::new(-slope * cos_t, 1.0, -slope * sin_t).normalize_or(Vec3::Y);
            let u = 0.5 + 0.5 * (x / outer_r);
            let v = 0.5 + 0.5 * (z / outer_r);
            vertices.push(Vertex::new([x, y, z], nrm.to_array(), [u, v]));
        }
    }

    // Inner flat disc triangles (`0` -> ring 1): upward +Y CCW winding!
    for s in 0..n_slices {
        let next = (s + 1) % n_slices;
        let i0 = 1 + s as u16;
        let i1 = 1 + next as u16;
        // (x = r cos θ, z = r sin θ): as θ increases, `(p_s - center) × (p_next - center)` has
        // Y component `r^2 (cos θ_s (-sin θ_n) - (-sin θ_s) cos θ_n)` -> wait:
        // In right-handed (X, Y, Z), `(cos0, 0, sin0) × (cos1, 0, sin1) = (0, sin0 cos1 - cos0 sin1, 0) = (0, -sin(dθ), 0)`!
        // Therefore `(0, i1, i0)` has outward `+Y` normal!
        indices.extend_from_slice(&[0, i1, i0]);
    }

    // Annular rings 1..4 with upward `+Y` CCW winding.
    for ring_idx in 0..3_u16 {
        let base_inner = 1 + ring_idx * (n_slices as u16);
        let base_outer = 1 + (ring_idx + 1) * (n_slices as u16);
        for s in 0..(n_slices as u16) {
            let next = (s + 1) % (n_slices as u16);
            let a = base_inner + s;
            let b = base_inner + next;
            let c = base_outer + next;
            let d = base_outer + s;
            indices.extend_from_slice(&[a, b, c, a, c, d]);
        }
    }

    // Fix annular winding check: at θ=0 (`+X`) to θ=dθ (`+X, +Z`), `d - a = +X`, `b - a = +Z`,
    // `(b - a) × (d - a) = (+Z) × (+X) = +Y`! Wait: `[a, b, c]` has `(b - a) × (c - a) = (+Z) × (+X + +Z) = +Y`!
    // Yes! Both `[0, i1, i0]` (`(p_next) × (p_s) = +Y`) and `[a, b, c, a, c, d]` have exact `+Y` normals!
    MeshData::new(vertices, indices)
}

fn build_arena_grid_texture(size: u32) -> Texture2D {
    let mut rgba = Vec::with_capacity((size * size * 4) as usize);
    let inv = 1.0 / size.max(1) as f32;
    for y in 0..size {
        let v = (y as f32 + 0.5) * inv - 0.5;
        for x in 0..size {
            let u = (x as f32 + 0.5) * inv - 0.5;
            let r = (u * u + v * v).sqrt() * 2.0;
            let gx = (u * 16.0).rem_euclid(1.0);
            let gy = (v * 16.0).rem_euclid(1.0);
            let grid = !(0.035..=0.965).contains(&gx) || !(0.035..=0.965).contains(&gy);
            let radial_ring = ((r * 6.0 * PI).cos().abs() > 0.965) && r < 0.98;
            if radial_ring {
                rgba.extend_from_slice(&[235, 188, 86, 255]);
            } else if grid {
                rgba.extend_from_slice(&[72, 92, 126, 255]);
            } else {
                let shade = (38.0 + 18.0 * (1.0 - r.clamp(0.0, 1.0))) as u8;
                rgba.extend_from_slice(&[shade, shade + 4, shade + 12, 255]);
            }
        }
    }
    Texture2D::from_rgba8(size, size, rgba)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tier4_arena_is_deterministic_maintains_joints_smashes_towers_and_resets_cleanly() {
        let mut a = Tier4Arena::new();
        let mut b = Tier4Arena::new();

        // Verify upward-facing CCW normals on the concave TriMesh amphitheater basin.
        for tri in a.basin_mesh.indices.as_chunks::<3>().0 {
            let p0 = Vec3::from(a.basin_mesh.vertices[tri[0] as usize].pos);
            let p1 = Vec3::from(a.basin_mesh.vertices[tri[1] as usize].pos);
            let p2 = Vec3::from(a.basin_mesh.vertices[tri[2] as usize].pos);
            assert!(
                (p1 - p0).cross(p2 - p0).y > 0.0,
                "concave basin triangle must face upward (+Y)"
            );
        }

        let initial_bodies = a.body_count();
        assert!(initial_bodies >= 34);
        assert_eq!(a.joint_count(), 2);
        assert_eq!(a.effective_compute_particles(), DEFAULT_COMPUTE_PARTICLES);

        // 1. Step 45 frames identically: bit-identical positions + DistanceJoint rod invariance
        //    + wrecking ball strikes the 4-tier pendulum target stack!
        let target_top = *a.pendulum_blocks().last().expect("top target lintel");
        let target_top_before = a.physics.body(target_top).expect("body").position;

        for _ in 0..45 {
            a.step(1.0 / 60.0);
            b.step(1.0 / 60.0);
        }

        for ((id_a, body_a), (id_b, body_b)) in a.physics.bodies().zip(b.physics.bodies()) {
            assert_eq!(id_a, id_b);
            assert_eq!(body_a.position, body_b.position);
            assert_eq!(body_a.rotation, body_b.rotation);
        }

        let ball_pos = a
            .physics
            .body(a.wrecking_ball_body())
            .expect("wrecking ball")
            .position;
        let rod_dist = ball_pos.distance(a.gantry_anchor_pos());
        assert!(
            (rod_dist - 1.96).abs() < 0.03,
            "DistanceJoint::rod must preserve 1.96m length, got {rod_dist}"
        );
        let target_top_after = a.physics.body(target_top).expect("body").position;
        assert!(
            target_top_after.distance(target_top_before) > 0.20,
            "wrecking ball pendulum must displace target tower blocks"
        );

        // 2. Fire a high-velocity cannonball into the 5-tier Citadel tower and verify topple + Scene sync!
        let citadel_top = *a.citadel_blocks().last().expect("citadel top lintel");
        let citadel_before = a.physics.body(citadel_top).expect("citadel").position;
        let shot_id = a.fire_cannon_at_citadel(Vec3::new(1.28, -0.20, 5.5));
        assert_eq!(a.shots_fired(), 1);
        assert!(a.physics.body(shot_id).is_some());

        for _ in 0..45 {
            a.step(1.0 / 60.0);
        }
        let citadel_after = a.physics.body(citadel_top).expect("citadel").position;
        assert!(
            citadel_after.distance(citadel_before) > 0.25,
            "cannonball impact must displace 5-tier Citadel tower (before={citadel_before:?}, after={citadel_after:?})"
        );
        let synced_node = a
            .physics
            .body(citadel_top)
            .and_then(|body| body.scene_node)
            .expect("citadel scene node");
        assert!(
            a.scene.world_position(synced_node).distance(citadel_after) < 1e-4,
            "PhysicsWorld::sync_to_scene must update Scene node transform"
        );

        // 3. Test compute particle ladder/slider and reset().
        a.set_compute_particle_count(compute_particles_from_slider_frac(0.5));
        assert!(a.compute_particle_count() > 100_000 && a.compute_particle_count() < 400_000);
        assert!(!a.toggle_compute_particles());
        assert_eq!(a.effective_compute_particles(), 0);
        assert!(a.toggle_compute_particles());

        a.reset();
        assert_eq!(a.shots_fired(), 0);
        assert_eq!(a.body_count(), initial_bodies);

        // 4. Ballistic gravity compensation in `fire_cannon(ray)` delivers a long-range 13.8m
        //    camera shot accurately onto the picked 3D target instead of dropping 1.4m below it.
        let cam_eye = Vec3::new(3.39, 3.19, 13.14);
        let aim_pt = Vec3::new(-0.85, ARENA_FLOOR_Y, -1.20);
        let aim_ray = Ray::new(cam_eye, (aim_pt - cam_eye).normalize());
        let picked_pt = a.scene.pick(&aim_ray).expect("picks basin floor").point;
        let floor_shot = a.fire_cannon(aim_ray);
        let mut closest_dist = f32::INFINITY;
        for _ in 0..55 {
            a.step(1.0 / 60.0);
            let pos = a.physics.body(floor_shot).expect("floor shot").position;
            closest_dist = closest_dist.min(pos.distance(picked_pt));
        }
        assert!(
            closest_dist < 0.35,
            "ballistic-compensated cannonball must strike picked target {picked_pt:?}, min_dist={closest_dist:.3}"
        );
    }
}
