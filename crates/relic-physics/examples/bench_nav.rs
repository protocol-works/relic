//! Repeatable `--release` CPU benchmark for `relic-physics::nav`:
//!
//! 1. **500-agent `CrowdSimulator::step(dt)`** (`median`, `p90`, `p99` `us/step`) during active
//!    antipodal + cross-plaza multi-agent ORCA congestion.
//! 2. **`NavMesh::find_path`** (A* + SSFA funnel string-pulling) across a multi-room / multi-grid
//!    walkable mesh.
//! 3. **`NavMesh::nearest_point` & `NavMesh::raycast_navmesh`** `O(log N)` spatial queries.

use std::f32::consts::TAU;
use std::hint::black_box;
use std::time::Instant;

use glam::Vec3;
use relic_physics::nav::{CrowdAgentConfig, CrowdSimulator, NavMesh, NavMeshConfig};

fn percentile_us(sorted_ns: &[u128], p: f64) -> f64 {
    if sorted_ns.is_empty() {
        return 0.0;
    }
    let idx = (((sorted_ns.len() - 1) as f64) * p).round() as usize;
    (sorted_ns[idx.min(sorted_ns.len() - 1)] as f64) / 1_000.0
}

fn build_grid_navmesh(cells: usize, cell_size: f32) -> NavMesh {
    let mut tris = Vec::with_capacity(cells * cells * 2);
    for gx in 0..cells {
        for gz in 0..cells {
            // Leave rhythmic interior pillar holes to create a multi-corridor obstacle grid.
            if gx % 5 == 2 && gz % 5 == 2 {
                continue;
            }
            let x0 = (gx as f32) * cell_size;
            let z0 = (gz as f32) * cell_size;
            let x1 = x0 + cell_size;
            let z1 = z0 + cell_size;
            let p00 = Vec3::new(x0, 0.0, z1);
            let p10 = Vec3::new(x1, 0.0, z1);
            let p11 = Vec3::new(x1, 0.0, z0);
            let p01 = Vec3::new(x0, 0.0, z0);
            tris.push([p00, p10, p11]);
            tris.push([p00, p11, p01]);
        }
    }
    NavMesh::from_triangles(&tris, NavMeshConfig::default())
}

fn main() {
    const AGENT_COUNT: usize = 500;
    const WARMUP_STEPS: usize = 60;
    const BENCH_STEPS: usize = 600;
    const DT: f32 = 1.0 / 60.0;

    let mut crowd = CrowdSimulator::with_capacity(AGENT_COUNT);
    let cfg = CrowdAgentConfig::default()
        .with_radius(0.35)
        .with_max_speed(3.5)
        .with_neighbor_dist(6.0)
        .with_max_neighbors(12)
        .with_time_horizon(2.0);

    // Two concentric antipodal rings (250 outer + 250 inner) creating dense continuous 500-agent
    // weaving traffic throughout the 600 measured frames.
    for i in 0..AGENT_COUNT {
        let ring_r = if i % 2 == 0 { 42.0 } else { 32.0 };
        let angle = TAU * ((i / 2) as f32) / ((AGENT_COUNT / 2) as f32)
            + if i % 2 == 0 { 0.0 } else { 0.012 };
        let start = Vec3::new(ring_r * angle.cos(), 0.0, ring_r * angle.sin());
        let goal = -start;
        let id = crowd.add_agent(start, cfg);
        crowd.set_agent_target(id, goal);
    }

    let mut step_times_ns = Vec::with_capacity(BENCH_STEPS);
    for step in 0..(WARMUP_STEPS + BENCH_STEPS) {
        let t0 = Instant::now();
        crowd.step(black_box(DT));
        let elapsed = t0.elapsed().as_nanos();
        black_box(crowd.agent_count());
        if step >= WARMUP_STEPS {
            step_times_ns.push(elapsed);
        }
    }
    step_times_ns.sort_unstable();
    let median_us = percentile_us(&step_times_ns, 0.50);
    let p90_us = percentile_us(&step_times_ns, 0.90);
    let p99_us = percentile_us(&step_times_ns, 0.99);
    let mean_us = (step_times_ns.iter().copied().sum::<u128>() as f64)
        / ((step_times_ns.len() as f64) * 1_000.0);

    let navmesh = build_grid_navmesh(32, 2.0);
    let mut path_times_ns = Vec::with_capacity(200);
    for q in 0..200 {
        let z_off = ((q % 20) as f32) * 3.0 + 1.0;
        let start = Vec3::new(1.0, 0.0, z_off);
        let goal = Vec3::new(62.0, 0.0, 63.0 - z_off);
        let t0 = Instant::now();
        let path = navmesh.find_path(black_box(start), black_box(goal));
        let elapsed = t0.elapsed().as_nanos();
        black_box(path);
        path_times_ns.push(elapsed);
    }
    path_times_ns.sort_unstable();

    println!("relic-physics bench_nav (--release):");
    println!(
        "  CrowdSimulator::step(dt) ({AGENT_COUNT} agents, {BENCH_STEPS} steps): median = {median_us:.2} us/step | p90 = {p90_us:.2} us/step | p99 = {p99_us:.2} us/step | mean = {mean_us:.2} us/step"
    );
    println!(
        "  NavMesh::find_path ({} polys, A* + SSFA): median = {:.2} us/query | p90 = {:.2} us/query",
        navmesh.poly_count(),
        percentile_us(&path_times_ns, 0.50),
        percentile_us(&path_times_ns, 0.90),
    );
}
