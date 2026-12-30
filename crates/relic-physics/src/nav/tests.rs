use std::f32::consts::TAU;

use glam::{Mat4, Quat, Vec2, Vec3};
use relic_core::{box_mesh, plane_mesh};

use super::*;

/// Helper building an axis-aligned horizontal rectangle `[x0..x1] × [z0..z1]` at height `y`
/// as two upward-facing (`+Y`) CCW triangles.
fn flat_quad_tris(x0: f32, z0: f32, x1: f32, z1: f32, y: f32) -> [[Vec3; 3]; 2] {
    let p00 = Vec3::new(x0, y, z1);
    let p10 = Vec3::new(x1, y, z1);
    let p11 = Vec3::new(x1, y, z0);
    let p01 = Vec3::new(x0, y, z0);
    [[p00, p10, p11], [p00, p11, p01]]
}

/// Helper building an inclined ramp along `+X` from `(x0, y0)` to `(x1, y1)` spanning `[z0..z1]`.
fn ramp_x_tris(x0: f32, y0: f32, x1: f32, y1: f32, z0: f32, z1: f32) -> [[Vec3; 3]; 2] {
    let p00 = Vec3::new(x0, y0, z1);
    let p10 = Vec3::new(x1, y1, z1);
    let p11 = Vec3::new(x1, y1, z0);
    let p01 = Vec3::new(x0, y0, z0);
    [[p00, p10, p11], [p00, p11, p01]]
}

#[test]
fn slope_filtering_accepts_walkable_ramps_and_rejects_steep_walls_and_undersides() {
    let mut builder = NavMeshBuilder::with_config(
        NavMeshConfig::default().with_max_slope_rad(35.0_f32.to_radians()),
    );

    // 1. Solid 3D floor box (`top = y: 0.0`, plus 4 vertical walls and 1 `-Y` underside).
    //    Only the 2 top-face triangles should survive slope filtering!
    let floor_box = box_mesh(Vec3::new(10.0, 1.0, 10.0));
    builder.add_mesh_transformed(
        &floor_box,
        Mat4::from_translation(Vec3::new(0.0, -0.5, 0.0)),
    );

    // 2. Walkable 25-degree ramp attached at `x = 5.0` (25° < 35° -> accepted).
    let len_25 = 4.0_f32;
    let rise_25 = len_25 * 25.0_f32.to_radians().tan();
    builder.add_triangles(&ramp_x_tris(5.0, 0.0, 5.0 + len_25, rise_25, -2.0, 2.0));

    // 3. Too-steep 50-degree cliff ramp attached at `x = -5.0` (50° > 35° -> rejected).
    let len_50 = 4.0_f32;
    let rise_50 = len_50 * 50.0_f32.to_radians().tan();
    builder.add_triangles(&ramp_x_tris(-5.0 - len_50, rise_50, -5.0, 0.0, -2.0, 2.0));

    // 4. Steep rotated MeshData plane tilted 60° around Z (60° > 35° -> rejected).
    let steep_plane = plane_mesh(4.0, 4.0);
    builder.add_mesh_transformed(
        &steep_plane,
        Mat4::from_rotation_translation(
            Quat::from_rotation_z(60.0_f32.to_radians()),
            Vec3::new(0.0, 3.0, -8.0),
        ),
    );

    let navmesh = builder.build();
    assert!(!navmesh.is_empty());

    // Every accepted polygon must satisfy `normal.y >= cos(35°)` and never lie in the steep x < -5 region.
    let min_ny = 35.0_f32.to_radians().cos() - 1e-4;
    for poly in navmesh.polygons() {
        assert!(
            poly.normal.y >= min_ny,
            "unexpected steep polygon normal {:?}",
            poly.normal
        );
        assert!(
            poly.centroid.x > -5.01,
            "50-degree ramp should have been filtered out"
        );
    }

    // Nearest point offset along the 25° ramp's outward normal projects orthogonally back onto
    // the exact ramp midpoint; query near the rejected 50° ramp snaps back to x = -5.0.
    let ramp_center = Vec3::new(5.0 + len_25 * 0.5, rise_25 * 0.5, 0.0);
    let ramp_angle = 25.0_f32.to_radians();
    let ramp_normal = Vec3::new(-ramp_angle.sin(), ramp_angle.cos(), 0.0);
    let hit_ramp = navmesh
        .nearest_point(ramp_center + ramp_normal * 2.0)
        .expect("nearest point on ramp");
    assert!(
        hit_ramp.point.distance(ramp_center) < 1e-3 && (hit_ramp.distance - 2.0).abs() < 1e-3,
        "expected exact projection onto ramp center {ramp_center:?}, got {hit_ramp:?}"
    );

    let hit_cliff = navmesh
        .nearest_point(Vec3::new(-8.0, 2.0, 0.0))
        .expect("nearest point clamps to floor edge");
    assert!(
        (hit_cliff.point.x - (-5.0)).abs() < 1e-3 && hit_cliff.point.y.abs() < 1e-3,
        "expected snap to floor boundary x = -5, got {:?}",
        hit_cliff.point
    );

    //Path reaches the top of the walkable 25° ramp seamlessly across the T-junction at x = 5.0.
    let path = navmesh
        .find_path(
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(5.0 + len_25 - 0.2, rise_25, 0.0),
        )
        .expect("floor to walkable ramp path");
    assert!(path.waypoints.last().expect("goal").x > 8.5);
}

#[test]
fn open_grid_funnel_collapses_to_two_waypoints_and_drapes_3d_ramp_creases() {
    // 1. 8x8 grid (128 triangles) on flat ground: diagonal path must collapse to 2 waypoints.
    let mut tris = Vec::new();
    for gx in 0..8 {
        for gz in 0..8 {
            let x0 = gx as f32 * 2.0;
            let z0 = gz as f32 * 2.0;
            tris.extend_from_slice(&flat_quad_tris(x0, z0, x0 + 2.0, z0 + 2.0, 0.0));
        }
    }
    let flat_nav = NavMesh::from_triangles(&tris, NavMeshConfig::default());
    assert_eq!(flat_nav.poly_count(), 128);

    let start = Vec3::new(0.5, 0.0, 0.5);
    let goal = Vec3::new(15.5, 0.0, 15.5);
    let path = flat_nav.find_path(start, goal).expect("diagonal path");
    assert_eq!(
        path.waypoints,
        vec![start, goal],
        "SSFA across flat 128-triangle room must collapse to exact [start, goal]"
    );
    assert!((path.total_length - start.distance(goal)).abs() < 1e-4);

    // Even with `agent_radius = 0.4`, interior grid vertices are NOT wall boundaries, so an open
    // floor path stays a perfectly straight 2-waypoint line!
    let cleared_path = flat_nav
        .find_path_with_radius(start, goal, 0.4)
        .expect("radius path on open grid");
    assert_eq!(cleared_path.waypoints, vec![start, goal]);

    // 2. 3D Floor (y = 0) -> Ramp (x: 4..10, y: 0..3) -> Upper Platform (x: 10..14, y: 3):
    //    Horizontally straight line along z = 0 must preserve exact 3D ramp bottom & top creases.
    let mut multi_level = Vec::new();
    multi_level.extend_from_slice(&flat_quad_tris(0.0, -2.0, 4.0, 2.0, 0.0));
    multi_level.extend_from_slice(&ramp_x_tris(4.0, 0.0, 7.0, 1.5, -2.0, 2.0));
    multi_level.extend_from_slice(&ramp_x_tris(7.0, 1.5, 10.0, 3.0, -2.0, 2.0));
    multi_level.extend_from_slice(&flat_quad_tris(10.0, -2.0, 14.0, 2.0, 3.0));

    let ramp_nav = NavMesh::from_triangles(&multi_level, NavMeshConfig::default());
    let p3d = ramp_nav
        .find_path(Vec3::new(1.0, 0.0, 0.0), Vec3::new(13.0, 3.0, 0.0))
        .expect("3D ramp path");

    // Must contain 4 points: start (1,0,0), bottom crease (4,0,0), top crease (10,3,0), goal (13,3,0)
    // — dropping the coplanar mid-ramp seam at x = 7!
    assert_eq!(p3d.waypoints.len(), 4, "waypoints: {:?}", p3d.waypoints);
    assert!(p3d.waypoints[1].distance(Vec3::new(4.0, 0.0, 0.0)) < 1e-3);
    assert!(p3d.waypoints[2].distance(Vec3::new(10.0, 3.0, 0.0)) < 1e-3);
}

#[test]
fn multi_room_maze_astar_and_funnel_find_exact_euclidean_shortest_path() {
    // Three-room chicane maze with T-junction doorways AND a longer outer detour hallway:
    // - Room A: x in [0, 8], z in [0, 10]
    // - Doorway 1 (top): x in [8, 10], z in [7, 9]   (corners at z = 7, z = 9)
    // - Room B: x in [10, 18], z in [0, 10]          (single large asymmetric quad!)
    // - Doorway 2 (bottom): x in [18, 20], z in [1, 3] (corners at z = 1, z = 3)
    // - Room C: x in [20, 28], z in [0, 10]
    // - Long outer detour loop around z in [10..22] connecting Room A to Room C (much longer!).
    let mut tris = Vec::new();
    tris.extend_from_slice(&flat_quad_tris(0.0, 0.0, 8.0, 10.0, 0.0));
    tris.extend_from_slice(&flat_quad_tris(8.0, 7.0, 10.0, 9.0, 0.0));
    tris.extend_from_slice(&flat_quad_tris(10.0, 0.0, 18.0, 10.0, 0.0));
    tris.extend_from_slice(&flat_quad_tris(18.0, 1.0, 20.0, 3.0, 0.0));
    tris.extend_from_slice(&flat_quad_tris(20.0, 0.0, 28.0, 10.0, 0.0));

    // Outer bypass corridor: up from Room A (`x: 2..4, z: 10..20`), across (`x: 2..26, z: 20..22`),
    // down into Room C (`x: 24..26, z: 10..20`).
    tris.extend_from_slice(&flat_quad_tris(2.0, 10.0, 4.0, 20.0, 0.0));
    tris.extend_from_slice(&flat_quad_tris(2.0, 20.0, 26.0, 22.0, 0.0));
    tris.extend_from_slice(&flat_quad_tris(24.0, 10.0, 26.0, 20.0, 0.0));

    let navmesh = NavMesh::from_triangles(&tris, NavMeshConfig::default());

    let start = Vec3::new(2.0, 0.0, 2.0);
    let goal = Vec3::new(26.0, 0.0, 8.0);
    let path = navmesh.find_path(start, goal).expect("maze path");

    // Exact Euclidean shortest path hugs the 4 inner chicane doorway corners:
    // (2, 0, 2) -> (8, 0, 7) -> (10, 0, 7) -> (18, 0, 3) -> (20, 0, 3) -> (26, 0, 8)
    let expected = [
        start,
        Vec3::new(8.0, 0.0, 7.0),
        Vec3::new(10.0, 0.0, 7.0),
        Vec3::new(18.0, 0.0, 3.0),
        Vec3::new(20.0, 0.0, 3.0),
        goal,
    ];
    let expected_len: f32 = expected.windows(2).map(|w| w[0].distance(w[1])).sum();

    assert_eq!(
        path.waypoints.len(),
        expected.len(),
        "got waypoints {:?}",
        path.waypoints
    );
    for (got, exp) in path.waypoints.iter().zip(expected.iter()) {
        assert!(
            got.distance(*exp) < 1e-3,
            "expected corner {exp:?}, got {got:?}"
        );
    }
    assert!(
        (path.total_length - expected_len).abs() < 1e-3,
        "expected optimal length {expected_len}, got {}",
        path.total_length
    );

    // Verify boundary clearance inset (`agent_radius = 0.35`) pushes waypoints away from wall corners.
    let cleared = navmesh
        .find_path_with_radius(start, goal, 0.35)
        .expect("cleared maze path");
    for wp in &cleared.waypoints[1..cleared.waypoints.len() - 1] {
        for corner in &expected[1..expected.len() - 1] {
            assert!(
                wp.distance(*corner) >= 0.34,
                "waypoint {wp:?} came too close to sharp wall corner {corner:?}"
            );
        }
    }
}

#[test]
fn off_mesh_links_support_one_way_jumps_teleporter_shortcuts_and_crowd_traversal() {
    // Disconnected lower island (`x: 0..6, y: 0`) and upper island (`x: 12..18, y: 4`).
    let mut tris = Vec::new();
    tris.extend_from_slice(&flat_quad_tris(0.0, -3.0, 6.0, 3.0, 0.0));
    tris.extend_from_slice(&flat_quad_tris(12.0, -3.0, 18.0, 3.0, 4.0));

    // Without links, islands are unreachable.
    let unlinked = NavMesh::from_triangles(&tris, NavMeshConfig::default());
    assert!(
        unlinked
            .find_path(Vec3::new(1.0, 0.0, 0.0), Vec3::new(17.0, 4.0, 0.0))
            .is_none()
    );

    // Add a one-way jump pad from lower `(5.5, 0.0, 0.0)` to upper `(12.5, 4.0, 0.0)`.
    let mut builder = NavMeshBuilder::new().with_triangles(&tris);
    let jump_id = builder.add_off_mesh_link(
        OffMeshLink::one_way(Vec3::new(5.5, 0.0, 0.0), Vec3::new(12.5, 4.0, 0.0)).with_user_tag(7),
    );
    let one_way_nav = builder.build();
    assert_eq!(one_way_nav.active_off_mesh_link_count(), 1);

    let fwd = one_way_nav
        .find_path(Vec3::new(1.0, 0.0, 0.0), Vec3::new(17.0, 4.0, 0.0))
        .expect("forward jump pad path");
    assert!(
        fwd.waypoint_kinds
            .contains(&NavWaypointKind::OffMeshEntry(jump_id))
    );
    assert!(
        fwd.waypoint_kinds
            .contains(&NavWaypointKind::OffMeshExit(jump_id))
    );
    assert!(
        one_way_nav
            .find_path(Vec3::new(17.0, 4.0, 0.0), Vec3::new(1.0, 0.0, 0.0))
            .is_none(),
        "one-way link must not allow reverse traversal"
    );

    // Drive a CrowdSimulator agent across the off-mesh jump link onto the upper island.
    let mut crowd = CrowdSimulator::new();
    let agent = crowd.add_agent(Vec3::new(1.0, 0.0, 0.0), CrowdAgentConfig::default());
    assert!(crowd.plan_agent_path(agent, &one_way_nav, Vec3::new(17.0, 4.0, 0.0)));
    for _ in 0..420 {
        crowd.step_on_navmesh(&one_way_nav, 1.0 / 60.0);
    }
    let a_state = crowd.agent(agent).expect("agent");
    assert!(
        a_state.has_reached_goal(),
        "agent should finish off-mesh traversal and reach goal, state: {:?}",
        a_state.state()
    );
    assert!(a_state.position().distance(Vec3::new(17.0, 4.0, 0.0)) <= 0.2);

    // Discounted teleporter admissibility test: long 50m hallway vs 0.5-cost teleporter.
    let hall = flat_quad_tris(0.0, -2.0, 50.0, 2.0, 0.0);
    let mut tp_builder = NavMeshBuilder::new().with_triangles(&hall);
    let tp_id = tp_builder.add_off_mesh_link(
        OffMeshLink::new(Vec3::new(2.0, 0.0, 0.0), Vec3::new(48.0, 0.0, 0.0))
            .with_cost_override(0.5),
    );
    let tp_nav = tp_builder.build();
    let tp_path = tp_nav
        .find_path(Vec3::new(0.5, 0.0, 0.0), Vec3::new(49.5, 0.0, 0.0))
        .expect("teleporter path");
    assert!(
        tp_path
            .waypoint_kinds
            .contains(&NavWaypointKind::OffMeshEntry(tp_id)),
        "A* with shortcut-admissible heuristic must take discounted teleporter"
    );
}

#[test]
fn navmesh_raycast_detects_walls_doorways_vertex_crossings_and_multistory_cliffs() {
    // Two rooms connected by a central doorway `z in [-1.5, 1.5]` at `x = 5.0`, plus an upper
    // overpass bridge at `y = 6.0` covering `x in [0, 4], z in [-2, 2]`.
    let mut tris = Vec::new();
    for gx in 0..5 {
        for gz in -2..2 {
            let x0 = gx as f32;
            let z0 = gz as f32 * 1.5;
            tris.extend_from_slice(&flat_quad_tris(x0, z0, x0 + 1.0, z0 + 1.5, 0.0));
        }
    }
    tris.extend_from_slice(&flat_quad_tris(5.0, -1.5, 7.0, 1.5, 0.0));
    tris.extend_from_slice(&flat_quad_tris(7.0, -3.0, 12.0, 3.0, 0.0));
    // Upper overpass at y = 6.0 ending at a cliff x = 4.0.
    tris.extend_from_slice(&flat_quad_tris(0.0, -2.0, 4.0, 2.0, 6.0));

    let navmesh = NavMesh::from_triangles(&tris, NavMeshConfig::default());

    // 1. Straight line through the open doorway (and across grid vertices) is unobstructed.
    assert!(navmesh.has_line_of_sight(Vec3::new(0.5, 0.0, 0.0), Vec3::new(11.0, 0.0, 0.0)));
    assert!(
        navmesh
            .raycast_navmesh(Vec3::new(0.5, 0.0, -1.5), Vec3::new(4.5, 0.0, 1.5))
            .is_none(),
        "diagonal ray crossing interior shared grid vertices must not hit false boundaries"
    );

    // 2. Ray aimed at the solid wall beside the doorway (`z = 2.2` at `x = 5.0`) hits `x = 5.0`.
    let wall_hit = navmesh
        .raycast_navmesh(Vec3::new(1.0, 0.0, 2.2), Vec3::new(9.0, 0.0, 2.2))
        .expect("must hit wall beside doorway");
    assert!((wall_hit.point.x - 5.0).abs() < 1e-3);
    assert!((wall_hit.point.z - 2.2).abs() < 1e-3);
    assert!((wall_hit.t - 0.5).abs() < 1e-3);
    assert!(
        wall_hit.normal.dot(Vec3::NEG_X) > 0.99,
        "expected inward normal -X, got {:?}",
        wall_hit.normal
    );

    // 3. Ray on the upper overpass (`y = 6.0`) stops at the cliff `x = 4.0, y = 6.0` rather than
    //    falling onto the ground floor underneath.
    let cliff_hit = navmesh
        .raycast_navmesh(Vec3::new(1.0, 6.0, 0.0), Vec3::new(7.0, 6.0, 0.0))
        .expect("must hit upper overpass cliff");
    assert!((cliff_hit.point.x - 4.0).abs() < 1e-3);
    assert!((cliff_hit.point.y - 6.0).abs() < 1e-3);
    assert!((cliff_hit.t - 0.5).abs() < 1e-3);
}

#[test]
fn antipodal_200_agent_circle_swap_has_zero_collisions_and_all_reach_goals_deterministically() {
    const AGENT_COUNT: usize = 200;
    const CIRCLE_RADIUS: f32 = 26.0;
    const AGENT_RADIUS: f32 = 0.35;
    const DT: f32 = 1.0 / 60.0;
    const MAX_STEPS: usize = 3600;

    let run_simulation = || -> (CrowdSimulator, Vec<CrowdAgentId>, Vec<Vec3>, usize) {
        let mut sim = CrowdSimulator::with_capacity(AGENT_COUNT);
        let cfg = CrowdAgentConfig::default()
            .with_radius(AGENT_RADIUS)
            .with_max_speed(3.5)
            .with_max_accel(24.0)
            .with_neighbor_dist(6.0)
            .with_max_neighbors(14)
            .with_time_horizon(2.0)
            .with_goal_reach_radius(0.22);

        let mut ids = Vec::with_capacity(AGENT_COUNT);
        let mut goals = Vec::with_capacity(AGENT_COUNT);

        for i in 0..AGENT_COUNT {
            let angle = TAU * (i as f32) / (AGENT_COUNT as f32);
            let start = Vec3::new(
                CIRCLE_RADIUS * angle.cos(),
                0.0,
                CIRCLE_RADIUS * angle.sin(),
            );
            let goal = -start;
            let id = sim.add_agent(start, cfg);
            sim.set_agent_target(id, goal);
            ids.push(id);
            goals.push(goal);
        }

        let min_allowed_dist = 2.0 * AGENT_RADIUS - 1e-4;
        let min_allowed_sq = min_allowed_dist * min_allowed_dist;
        let mut finished_step = MAX_STEPS;

        for step_idx in 0..MAX_STEPS {
            sim.step(DT);

            // Verify strictly zero pairwise overlaps across all 19,900 agent pairs every step!
            let positions: Vec<Vec2> = ids
                .iter()
                .map(|&id| {
                    let p = sim.agent(id).expect("live agent").position();
                    Vec2::new(p.x, p.z)
                })
                .collect();

            for a in 0..AGENT_COUNT {
                for b in (a + 1)..AGENT_COUNT {
                    let d2 = positions[a].distance_squared(positions[b]);
                    assert!(
                        d2 >= min_allowed_sq,
                        "collision at step {step_idx} between agents {a} and {b}: dist = {} < {}",
                        d2.sqrt(),
                        2.0 * AGENT_RADIUS
                    );
                }
            }

            let all_arrived = ids.iter().zip(goals.iter()).all(|(&id, &goal)| {
                let ag = sim.agent(id).expect("live agent");
                ag.has_reached_goal() && ag.position().distance(goal) <= 0.25
            });
            if all_arrived {
                finished_step = step_idx + 1;
                break;
            }
        }

        assert!(
            finished_step < MAX_STEPS,
            "not all 200 agents reached their antipodal goals within {MAX_STEPS} steps ({}/{AGENT_COUNT} arrived)",
            ids.iter()
                .filter(|&&id| sim.agent(id).expect("agent").has_reached_goal())
                .count()
        );

        (sim, ids, goals, finished_step)
    };

    let (sim_a, ids_a, _goals, steps_a) = run_simulation();
    let (sim_b, ids_b, _, steps_b) = run_simulation();

    // Exact bit-identical determinism across independent runs.
    assert_eq!(steps_a, steps_b);
    for (&id_a, &id_b) in ids_a.iter().zip(ids_b.iter()) {
        let pa = sim_a.agent(id_a).expect("a").position();
        let pb = sim_b.agent(id_b).expect("b").position();
        let va = sim_a.agent(id_a).expect("a").velocity();
        let vb = sim_b.agent(id_b).expect("b").velocity();
        assert_eq!(
            [pa.x.to_bits(), pa.y.to_bits(), pa.z.to_bits()],
            [pb.x.to_bits(), pb.y.to_bits(), pb.z.to_bits()]
        );
        assert_eq!(
            [va.x.to_bits(), va.y.to_bits(), va.z.to_bits()],
            [vb.x.to_bits(), vb.y.to_bits(), vb.z.to_bits()]
        );
    }
}

#[test]
fn crowd_navmesh_doorway_squeeze_generational_handles_and_hostile_input_safety() {
    // 1. Two rooms separated by a 2.0m doorway: 12 opposing agents (6 left->right, 6 right->left)
    //    plan paths and respect navmesh wall obstacles without overlapping or penetrating walls.
    let mut tris = Vec::new();
    tris.extend_from_slice(&flat_quad_tris(-8.0, -4.0, -1.0, 4.0, 0.0));
    tris.extend_from_slice(&flat_quad_tris(-1.0, -1.0, 1.0, 1.0, 0.0));
    tris.extend_from_slice(&flat_quad_tris(1.0, -4.0, 8.0, 4.0, 0.0));
    let navmesh = NavMesh::from_triangles(&tris, NavMeshConfig::default());

    let mut crowd = CrowdSimulator::new();
    crowd.add_navmesh_obstacles(&navmesh);
    assert!(!crowd.obstacles().is_empty());

    let cfg = CrowdAgentConfig::default()
        .with_radius(0.32)
        .with_max_speed(3.0)
        .with_goal_reach_radius(0.2);

    let mut agents = Vec::new();
    for k in 0..6 {
        let z = -2.5 + (k as f32) * 1.0;
        let a = crowd.add_agent(Vec3::new(-6.0, 0.0, z), cfg);
        let b = crowd.add_agent(Vec3::new(6.0, 0.0, -z), cfg);
        assert!(crowd.plan_agent_path(a, &navmesh, Vec3::new(6.0, 0.0, z)));
        assert!(crowd.plan_agent_path(b, &navmesh, Vec3::new(-6.0, 0.0, -z)));
        agents.push(a);
        agents.push(b);
    }

    for _ in 0..900 {
        crowd.step_on_navmesh(&navmesh, 1.0 / 60.0);
        for (i, &ia) in agents.iter().enumerate() {
            let pa = crowd.agent(ia).expect("a").position();
            // In the narrow doorway neck (`|x| < 0.9`), agent center stays inside `|z| <= 1.0 - 0.31`.
            if pa.x.abs() < 0.9 {
                assert!(
                    pa.z.abs() <= 0.72,
                    "agent {i} encroached doorway wall: {pa:?}"
                );
            }
            for &ib in &agents[(i + 1)..] {
                let pb = crowd.agent(ib).expect("b").position();
                assert!(pa.distance(pb) >= 0.64 - 1e-4);
            }
        }
    }
    for &id in &agents {
        assert!(
            crowd.agent(id).expect("agent").has_reached_goal(),
            "doorway agent failed to reach goal"
        );
    }

    // 2. Generational handle safety: removed agent handle is invalidated and recycled slot gets new generation.
    let stale = agents[0];
    assert!(crowd.remove_agent(stale));
    assert!(!crowd.remove_agent(stale));
    assert!(crowd.agent(stale).is_none());
    let fresh = crowd.add_agent(Vec3::ZERO, cfg);
    assert_eq!(fresh.raw(), stale.raw());
    assert_ne!(fresh.generation(), stale.generation());
    assert!(crowd.agent(stale).is_none());

    // 3. Double-sided flipped triangle & NaN/empty safety.
    let flipped = [[
        Vec3::new(-2.0, 0.0, -2.0),
        Vec3::new(2.0, 0.0, -2.0),
        Vec3::new(2.0, 0.0, 2.0),
    ]];
    assert!(NavMesh::from_triangles(&flipped, NavMeshConfig::default()).is_empty());
    let ds = NavMesh::from_triangles(&flipped, NavMeshConfig::default().with_double_sided(true));
    assert_eq!(ds.poly_count(), 1);
    assert!(ds.polygons()[0].normal.y > 0.99);

    let empty = NavMesh::default();
    assert!(empty.nearest_point(Vec3::ZERO).is_none());
    assert!(empty.find_path(Vec3::ZERO, Vec3::X).is_none());
    assert!(empty.raycast_navmesh(Vec3::ZERO, Vec3::X).is_none());
    assert!(ds.nearest_point(Vec3::NAN).is_none());
    crowd.step(f32::NAN);
    crowd.step(-1.0);
}
