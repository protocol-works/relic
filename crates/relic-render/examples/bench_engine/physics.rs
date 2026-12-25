//! Benchmark 5: CPU rigid-body worlds. The mixed `200`-body world, worlds that are mostly at rest
//! and synced to a scene, a level with thousands of static props on one floor, and hanging chains
//! of joints. Each row prints a checksum of the simulated poses, so two builds can be compared bit
//! for bit.

use super::*;
use relic_physics::RigidBodyId;

const PHYSICS_STEPS_PER_TRIAL: usize = 300;
const PHYSICS_TRIALS: usize = 7;
const LARGE_WORLD_TRIALS: usize = 5;
const LARGE_WORLD_STEPS: usize = 120;
const RESTING_BODIES: u32 = 5_000;
const FRAME_DT: f32 = 1.0 / 60.0;

fn build_synthetic_200_body_physics_world(bowl: &Arc<MeshData>) -> (PhysicsWorld, RigidBodyId) {
    let mut world = PhysicsWorld::new().with_solver_iterations(10, 4);

    // 1. Static concave TriMesh bowl + safety floor + 4 perimeter static walls (`6` static bodies).
    world.add_body(RigidBody::fixed(PhysicsShape::trimesh(Arc::clone(bowl))));
    world.add_body(
        RigidBody::fixed(PhysicsShape::box_shape(Vec3::new(14.0, 0.5, 14.0)))
            .with_position(Vec3::new(0.0, -2.25, 0.0)),
    );
    for (wx, wz, hx, hz) in [
        (7.5, 0.0, 0.4, 7.5),
        (-7.5, 0.0, 0.4, 7.5),
        (0.0, 7.5, 7.5, 0.4),
        (0.0, -7.5, 7.5, 0.4),
    ] {
        world.add_body(
            RigidBody::fixed(PhysicsShape::box_shape(Vec3::new(hx, 2.5, hz)))
                .with_position(Vec3::new(wx, 0.0, wz)),
        );
    }

    // 2. 16 stacked 6-tier box columns (`96` dynamic boxes with persistent 4-point SAT contacts).
    for col in 0..16_u32 {
        let ring = (col / 8) as f32;
        let a = ((col % 8) as f32 / 8.0) * TAU + ring * 0.39;
        let r = 1.35 + ring * 1.15;
        let bx = a.cos() * r;
        let bz = a.sin() * r;
        for tier in 0..6_u32 {
            let y = -1.52 + (tier as f32) * 0.46;
            let rot = Quat::from_rotation_y((tier as f32) * 0.25 + a);
            world.add_body(
                RigidBody::dynamic(PhysicsShape::box_shape(Vec3::new(0.26, 0.22, 0.26)), 1.8)
                    .with_position(Vec3::new(bx, y, bz))
                    .with_rotation(rot)
                    .with_friction(0.62)
                    .with_restitution(0.12),
            );
        }
    }

    // 3. 56 dynamic spheres + 38 dynamic capsules raining and colliding (`94` dynamic bodies).
    for i in 0..56_u32 {
        let a = (i as f32) * 2.399_963_1;
        let r = 0.4 + 2.4 * ((i as f32) / 56.0).sqrt();
        let y = 0.4 + ((i % 7) as f32) * 0.42;
        let vel = Vec3::new(-a.cos() * 3.2, -1.5, -a.sin() * 3.2);
        world.add_body(
            RigidBody::dynamic(PhysicsShape::sphere(0.21), 1.4)
                .with_position(Vec3::new(a.cos() * r, y, a.sin() * r))
                .with_velocity(vel)
                .with_restitution(0.45)
                .with_friction(0.48),
        );
    }
    for i in 0..38_u32 {
        let a = (i as f32) * 1.91;
        let r = 0.7 + 2.3 * ((i as f32) / 38.0);
        let y = 1.2 + ((i % 5) as f32) * 0.48;
        world.add_body(
            RigidBody::dynamic(PhysicsShape::capsule(0.16, 0.22), 1.6)
                .with_position(Vec3::new(a.cos() * r, y, a.sin() * r))
                .with_rotation(Quat::from_rotation_x(0.5 * (i as f32)))
                .with_restitution(0.32)
                .with_friction(0.52),
        );
    }

    // 4. Jointed pendulum + motorized hinge (`4` bodies -> `6 + 96 + 94 + 4 = 200` bodies total!).
    let anchor = world.add_body(
        RigidBody::fixed(PhysicsShape::sphere(0.12)).with_position(Vec3::new(0.0, 2.8, 0.0)),
    );
    let bob = world.add_body(
        RigidBody::dynamic(PhysicsShape::sphere(0.36), 8.5)
            .with_position(Vec3::new(1.85, 2.1, 0.2))
            .with_can_sleep(false),
    );
    world.add_distance_joint(DistanceJoint::rod(anchor, Vec3::ZERO, bob, Vec3::ZERO, 2.0));

    let post = world.add_body(
        RigidBody::fixed(PhysicsShape::box_shape(Vec3::new(0.12, 0.8, 0.12)))
            .with_position(Vec3::new(-1.8, -0.95, 0.0)),
    );
    let paddle = world.add_body(
        RigidBody::dynamic(PhysicsShape::box_shape(Vec3::new(0.65, 0.35, 0.10)), 3.0)
            .with_position(Vec3::new(-1.03, -0.95, 0.0))
            .with_can_sleep(false),
    );
    world.add_hinge_joint(
        HingeJoint::new(
            post,
            Vec3::new(0.12, 0.0, 0.0),
            Vec3::Y,
            paddle,
            Vec3::new(-0.65, 0.0, 0.0),
            Vec3::Y,
        )
        .with_motor(2.2, 8.0),
    );

    (world, bob)
}

fn bench_cpu_physics_world(contact_refresh: ContactRefresh) -> (Stats, usize, u64) {
    let dt = FRAME_DT;
    let bowl = Arc::new(build_synthetic_concave_bowl(3.4, 6.8, -1.75, 32));

    // Warmup run.
    let (mut warm_world, _) = build_synthetic_200_body_physics_world(&bowl);
    warm_world.contact_refresh = contact_refresh;
    let body_count = warm_world.body_count();
    for _ in 0..PHYSICS_STEPS_PER_TRIAL {
        black_box(warm_world.step(black_box(dt)));
    }

    let mut trial_us_per_step = Vec::with_capacity(PHYSICS_TRIALS);
    let mut checksum = 0_u64;

    for trial in 0..PHYSICS_TRIALS {
        let (mut world, bob) = build_synthetic_200_body_physics_world(&bowl);
        world.contact_refresh = contact_refresh;
        let t0 = Instant::now();
        for _ in 0..PHYSICS_STEPS_PER_TRIAL {
            black_box(world.step(black_box(dt)));
        }
        let elapsed_us = t0.elapsed().as_secs_f64() * 1_000_000.0;
        trial_us_per_step.push(elapsed_us / (PHYSICS_STEPS_PER_TRIAL as f64));

        if trial == 0
            && let Some(b) = world.body(bob)
        {
            checksum = u64::from(b.position.x.to_bits())
                ^ (u64::from(b.position.y.to_bits()) << 16)
                ^ (u64::from(b.position.z.to_bits()) << 32);
        }
    }

    (
        Stats::from_samples(&trial_us_per_step),
        body_count,
        checksum,
    )
}

/// Folds the pose of every body into one number that changes with any bit of any of them.
fn pose_checksum(world: &PhysicsWorld) -> u64 {
    let mut sum = 0xcbf2_9ce4_8422_2325_u64;
    for (_, body) in world.bodies() {
        let (p, r) = (body.position, body.rotation);
        for v in [p.x, p.y, p.z, r.x, r.y, r.z, r.w] {
            sum = (sum ^ u64::from(v.to_bits())).wrapping_mul(0x0100_0000_01b3);
        }
    }
    sum
}

/// Position of cell `i` in a square grid of `count` cells centered on the origin.
fn grid(i: u32, count: u32, spacing: f32) -> (f32, f32) {
    let side = (count as f32).sqrt().ceil() as u32;
    let half = side as f32 * 0.5;
    (
        ((i % side) as f32 - half) * spacing,
        ((i / side) as f32 - half) * spacing,
    )
}

fn floor(half_extent: f32) -> RigidBody {
    RigidBody::fixed(PhysicsShape::box_shape(Vec3::new(
        half_extent,
        0.5,
        half_extent,
    )))
    .with_position(Vec3::new(0.0, -0.5, 0.0))
}

/// Adds `body` to `world` with a mesh in `scene` that follows it.
fn add_bound(
    world: &mut PhysicsWorld,
    scene: &mut Scene,
    geometry: &Arc<MeshData>,
    body: RigidBody,
) {
    let mesh = Mesh::new(
        relic_core::Geometry::Custom(Arc::clone(geometry)),
        StandardMaterial::default(),
    );
    let node = scene.add_mesh(mesh);
    world.add_body(body.with_scene_node(node));
}

/// `5,000` boxes on a floor, stepped until every one of them sleeps.
fn sleeping_world() -> (PhysicsWorld, Scene) {
    let (mut world, mut scene) = (PhysicsWorld::new(), Scene::new());
    let geometry = Arc::new(BoxGeometry::new(0.5, 0.5, 0.5).to_mesh_data());
    world.add_body(floor(80.0));
    for i in 0..RESTING_BODIES {
        let (x, z) = grid(i, RESTING_BODIES, 1.5);
        let body = RigidBody::dynamic(PhysicsShape::cube(0.25), 1.0)
            .with_position(Vec3::new(x, 0.25, z))
            .with_rotation(Quat::from_rotation_y(i as f32 * 0.37));
        add_bound(&mut world, &mut scene, &geometry, body);
    }
    for _ in 0..PHYSICS_STEPS_PER_TRIAL {
        world.step(FRAME_DT);
        if world.bodies().skip(1).all(|(_, b)| b.sleeping) {
            break;
        }
    }
    (world, scene)
}

/// `5,000` static props with a mesh each, and `50` spheres rolling among them.
fn mostly_static_world() -> (PhysicsWorld, Scene) {
    let (mut world, mut scene) = (PhysicsWorld::new(), Scene::new());
    let geometry = Arc::new(BoxGeometry::new(0.5, 0.5, 0.5).to_mesh_data());
    world.add_body(floor(80.0));
    for i in 0..RESTING_BODIES {
        let (x, z) = grid(i, RESTING_BODIES, 1.5);
        let body = RigidBody::fixed(PhysicsShape::cube(0.25)).with_position(Vec3::new(x, 0.25, z));
        add_bound(&mut world, &mut scene, &geometry, body);
    }
    for i in 0..50 {
        let (x, z) = grid(i, 50, 9.0);
        let body = RigidBody::dynamic(PhysicsShape::sphere(0.2), 1.0)
            .with_position(Vec3::new(x + 0.7, 0.6, z + 0.7))
            .with_velocity(Vec3::new(1.3, 0.0, 0.9))
            .with_can_sleep(false);
        add_bound(&mut world, &mut scene, &geometry, body);
    }
    (world, scene)
}

/// `1,000` bodies kept awake over `5,000` static props, all on one floor.
fn crowded_level() -> PhysicsWorld {
    let mut world = PhysicsWorld::new();
    world.add_body(floor(80.0));
    for i in 0..5_000 {
        let (x, z) = grid(i, 5_000, 2.0);
        world.add_body(
            RigidBody::fixed(PhysicsShape::cube(0.3)).with_position(Vec3::new(x, 0.3, z)),
        );
    }
    for i in 0..1_000 {
        let (x, z) = grid(i, 1_000, 4.4);
        let angle = i as f32 * 2.399_963;
        let body = RigidBody::dynamic(PhysicsShape::sphere(0.25), 1.0)
            .with_position(Vec3::new(x + 0.9, 0.5, z + 0.9))
            .with_velocity(Vec3::new(angle.cos(), 0.0, angle.sin()) * 1.5)
            .with_can_sleep(false);
        world.add_body(body);
    }
    world
}

/// `100` swinging chains of `10` hinges, some limited or motorized, each with a rope, a spring and
/// two rods below it.
fn hanging_chains() -> PhysicsWorld {
    let mut world = PhysicsWorld::new();
    for i in 0..100 {
        let (x, z) = grid(i, 100, 9.0);
        let mut above = world.add_body(
            RigidBody::fixed(PhysicsShape::cube(0.1)).with_position(Vec3::new(x, 12.0, z)),
        );
        for link in 0..10_u32 {
            let body = RigidBody::dynamic(PhysicsShape::box_shape(Vec3::new(0.08, 0.2, 0.05)), 1.0)
                .with_position(Vec3::new(x, 11.75 - 0.5 * link as f32, z))
                .with_velocity(Vec3::new(0.25 * (link + 1) as f32, 0.0, 0.0))
                .with_can_sleep(false);
            let below = world.add_body(body);
            let drop = if link == 0 { 0.0 } else { -0.25 };
            let mut hinge = HingeJoint::new(
                above,
                Vec3::new(0.0, drop, 0.0),
                Vec3::Z,
                below,
                Vec3::new(0.0, 0.25, 0.0),
                Vec3::Z,
            );
            match link % 4 {
                1 => hinge = hinge.with_limits(-0.35, 0.35),
                3 => hinge = hinge.with_motor(0.8, 0.02),
                _ => {}
            }
            world.add_hinge_joint(hinge);
            above = below;
        }
        for bead in 0..4_u32 {
            let body = RigidBody::dynamic(PhysicsShape::sphere(0.08), 0.5)
                .with_position(Vec3::new(x, 6.7 - 0.3 * bead as f32, z))
                .with_can_sleep(false);
            let below = world.add_body(body);
            let anchor = Vec3::new(0.0, if bead == 0 { -0.25 } else { 0.0 }, 0.0);
            let joint = match bead {
                0 => DistanceJoint::rope(above, anchor, below, Vec3::ZERO, 0.3),
                1 => DistanceJoint::spring(above, anchor, below, Vec3::ZERO, 0.3, 80.0, 1.0),
                _ => DistanceJoint::rod(above, anchor, below, Vec3::ZERO, 0.3),
            };
            world.add_distance_joint(joint);
            above = below;
        }
    }
    world
}

/// Times whole frames of a world bound to a scene: step, sync, and the world matrices a renderer
/// would read.
fn bench_synced_frames(mut world: PhysicsWorld, mut scene: Scene) -> (Stats, usize, u64) {
    let mut samples = Vec::with_capacity(LARGE_WORLD_STEPS);
    world.sync_to_scene(&mut scene);
    black_box(scene.graph().world_matrices_slice());
    for _ in 0..LARGE_WORLD_STEPS {
        let t0 = Instant::now();
        black_box(world.step(black_box(FRAME_DT)));
        world.sync_to_scene(&mut scene);
        black_box(scene.graph().world_matrices_slice());
        samples.push(t0.elapsed().as_secs_f64() * 1_000_000.0);
    }
    (
        Stats::from_samples(&samples),
        world.body_count(),
        pose_checksum(&world),
    )
}

/// Times `steps` steps of a fresh world, several times over.
fn bench_steps(build: fn() -> PhysicsWorld, steps: usize) -> (Stats, usize, u64) {
    let mut samples = Vec::with_capacity(LARGE_WORLD_TRIALS);
    let mut world = build();
    for trial in 0..LARGE_WORLD_TRIALS {
        if trial > 0 {
            world = build();
        }
        let t0 = Instant::now();
        for _ in 0..steps {
            black_box(world.step(black_box(FRAME_DT)));
        }
        samples.push(t0.elapsed().as_secs_f64() * 1_000_000.0 / steps as f64);
    }
    (
        Stats::from_samples(&samples),
        world.body_count(),
        pose_checksum(&world),
    )
}

/// Runs and prints the rows of benchmark 5, or only those that start with `--row=<text>`.
pub(super) fn bench_physics(bench_report: &mut report::BenchReport) {
    let filter = std::env::args()
        .find_map(|arg| arg.strip_prefix("--row=").map(str::to_owned))
        .unwrap_or_default();
    let mut matched = false;
    let mut print_row = |label: &str, bench: &dyn Fn() -> (Stats, usize, u64)| {
        if !label.starts_with(&filter) {
            return;
        }
        matched = true;
        let (us, body_count, checksum) = bench();
        bench_report.push(report::BenchRow::scalar(label, "us/step", us));
        println!(
            "{label} ({body_count} bodies): median {:8.2} us/step | mean {:8.2} us/step | p90 {:8.2} us/step | min {:8.2} us (checksum={checksum:#018x})",
            us.median, us.mean, us.p90, us.min
        );
    };
    print_row("5. CPU PhysicsWorld", &|| {
        bench_cpu_physics_world(ContactRefresh::MovedBodies)
    });
    print_row("5b. ..contacts every substep", &|| {
        bench_cpu_physics_world(ContactRefresh::EverySubstep)
    });
    print_row("5c. ..all asleep, step + scene sync", &|| {
        let (world, scene) = sleeping_world();
        bench_synced_frames(world, scene)
    });
    print_row("5d. ..50 awake among statics + sync", &|| {
        let (world, scene) = mostly_static_world();
        bench_synced_frames(world, scene)
    });
    print_row("5e. ..1,000 awake over 5,000 props", &|| {
        bench_steps(crowded_level, LARGE_WORLD_STEPS)
    });
    print_row("5f. ..1,400 joints in 100 chains", &|| {
        bench_steps(hanging_chains, PHYSICS_STEPS_PER_TRIAL)
    });
    if !matched {
        println!("no row of benchmark 5 starts with --row={filter}");
    }
}
