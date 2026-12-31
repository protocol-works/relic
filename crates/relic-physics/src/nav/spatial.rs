//! Waypoint / [`super::OffMeshLink`] state-machine guidance, flat intrusive spatial-hash neighbor
//! lookup, and deterministic hard non-overlap disk/wall projection for [`super::CrowdSimulator`].

use std::f32::consts::TAU;

use glam::{Vec2, Vec3};
use relic_core::math::hash;

use super::crowd::{CrowdAgent, CrowdAgentState, CrowdObstacleSegment};
use super::mesh::NavMesh;
use super::orca::OrcaLine;
use super::path::NavWaypointKind;

pub(crate) const HASH_BUCKETS: usize = 2048;
const HASH_MASK: u32 = (HASH_BUCKETS as u32) - 1;
pub(crate) const EMPTY_CELL: u32 = u32::MAX;
const GRID_CELL_SIZE: f32 = 2.0;
const INV_GRID_CELL_SIZE: f32 = 1.0 / GRID_CELL_SIZE;
const SEPARATION_ITERS: usize = 8;

/// Pre-allocated scratch buffers eliminating per-step heap churn inside [`super::CrowdSimulator::step`].
#[derive(Clone, Debug, Default)]
pub(crate) struct CrowdScratch {
    pub(crate) active_slots: Vec<u32>,
    pub(crate) is_off_mesh: Vec<bool>,
    pub(crate) pos_xz: Vec<Vec2>,
    pub(crate) pos_y: Vec<f32>,
    pub(crate) vel_xz: Vec<Vec2>,
    pub(crate) opt_vel_xz: Vec<Vec2>,
    pub(crate) new_vel_xz: Vec<Vec2>,
    pub(crate) new_vel_y: Vec<f32>,
    pub(crate) radii: Vec<f32>,
    pub(crate) plan_radii: Vec<f32>,
    pub(crate) cell_coords: Vec<(i32, i32)>,
    pub(crate) cell_heads: Vec<u32>,
    pub(crate) cell_next: Vec<u32>,
    pub(crate) neighbors: Vec<(f32, usize)>,
    pub(crate) orca_lines: Vec<OrcaLine>,
    pub(crate) proj_lines: Vec<OrcaLine>,
}

impl CrowdScratch {
    pub(crate) fn with_capacity(capacity: usize) -> Self {
        Self {
            active_slots: Vec::with_capacity(capacity),
            is_off_mesh: Vec::with_capacity(capacity),
            pos_xz: Vec::with_capacity(capacity),
            pos_y: Vec::with_capacity(capacity),
            vel_xz: Vec::with_capacity(capacity),
            opt_vel_xz: Vec::with_capacity(capacity),
            new_vel_xz: Vec::with_capacity(capacity),
            new_vel_y: Vec::with_capacity(capacity),
            radii: Vec::with_capacity(capacity),
            plan_radii: Vec::with_capacity(capacity),
            cell_coords: Vec::with_capacity(capacity),
            cell_heads: vec![EMPTY_CELL; HASH_BUCKETS],
            cell_next: Vec::with_capacity(capacity),
            neighbors: Vec::with_capacity(32),
            orca_lines: Vec::with_capacity(64),
            proj_lines: Vec::with_capacity(64),
        }
    }
}

#[inline]
pub(crate) fn xz_dist(a: Vec3, b: Vec3) -> f32 {
    Vec2::new(a.x - b.x, a.z - b.z).length()
}

pub(crate) fn shortcut_passed_waypoints(agent: &mut CrowdAgent, navmesh: &NavMesh) {
    let CrowdAgentState::FollowingPath {
        ref path,
        ref mut waypoint_index,
    } = agent.state
    else {
        return;
    };
    while *waypoint_index + 1 < path.waypoints.len() {
        let kind = path
            .waypoint_kinds
            .get(*waypoint_index)
            .copied()
            .unwrap_or(NavWaypointKind::Surface);
        if kind != NavWaypointKind::Surface {
            break;
        }
        let curr_wp = path.waypoints[*waypoint_index];
        let next_wp = path.waypoints[*waypoint_index + 1];
        let fwd = Vec2::new(next_wp.x - curr_wp.x, next_wp.z - curr_wp.z);
        let rel = Vec2::new(agent.position.x - curr_wp.x, agent.position.z - curr_wp.z);
        if rel.dot(fwd) >= 0.0 && navmesh.has_line_of_sight(agent.position, next_wp) {
            *waypoint_index += 1;
        } else {
            break;
        }
    }
}

/// Evaluates waypoint progression / off-mesh link stepping and returns `(preferred_vel_3d,
/// Option<(direct_off_mesh_pos, direct_off_mesh_vel)>)`.
pub(crate) fn update_agent_guidance(
    slot_idx: u32,
    agent: &mut CrowdAgent,
    dt: f32,
    inv_dt: f32,
) -> (Vec3, Option<(Vec3, Vec3)>) {
    match &mut agent.state {
        CrowdAgentState::Idle => (Vec3::ZERO, None),

        CrowdAgentState::Arrived { goal } => {
            let goal_pos = *goal;
            let to_goal = Vec2::new(goal_pos.x - agent.position.x, goal_pos.z - agent.position.z);
            let dist = to_goal.length();
            if dist <= 1e-4 {
                return (Vec3::ZERO, None);
            }
            let slow_dist = (agent.config.max_speed * 0.35).max(agent.config.goal_reach_radius);
            let speed = (agent.config.max_speed * (dist / slow_dist))
                .min(agent.config.max_speed)
                .min(dist * inv_dt);
            let v2 = (to_goal / dist) * speed;
            let vy = ((goal_pos.y - agent.position.y) * inv_dt)
                .clamp(-agent.config.max_speed, agent.config.max_speed);
            (Vec3::new(v2.x, vy, v2.y), None)
        }

        CrowdAgentState::TraversingOffMeshLink {
            path,
            exit_waypoint_index,
            start,
            end,
            progress,
            ..
        } => {
            let link_start = *start;
            let link_end = *end;
            let exit_idx = *exit_waypoint_index;
            let link_dist = link_start.distance(link_end);
            let step_prog = if link_dist <= 1e-5 {
                1.0
            } else {
                (agent.config.max_speed.max(0.5) * dt) / link_dist
            };
            let next_prog = (*progress + step_prog).clamp(0.0, 1.0);
            *progress = next_prog;
            let next_pos = link_start.lerp(link_end, next_prog);
            let next_vel = (next_pos - agent.position) * inv_dt;

            if next_prog >= 1.0 - 1e-6 {
                let resumed = path.clone();
                if exit_idx + 1 < resumed.waypoints.len() {
                    agent.state = CrowdAgentState::FollowingPath {
                        path: resumed,
                        waypoint_index: exit_idx + 1,
                    };
                } else {
                    agent.state = CrowdAgentState::Arrived { goal: link_end };
                }
            }

            (next_vel, Some((next_pos, next_vel)))
        }

        CrowdAgentState::FollowingPath {
            path,
            waypoint_index,
        } => {
            if path.waypoints.is_empty() {
                agent.state = CrowdAgentState::Idle;
                return (Vec3::ZERO, None);
            }

            while *waypoint_index < path.waypoints.len() {
                let wp = path.waypoints[*waypoint_index];
                let kind = path
                    .waypoint_kinds
                    .get(*waypoint_index)
                    .copied()
                    .unwrap_or(NavWaypointKind::Surface);
                let is_last = *waypoint_index + 1 == path.waypoints.len();
                let reach_r = if is_last {
                    agent.config.goal_reach_radius
                } else {
                    agent.config.waypoint_reach_radius
                };

                if xz_dist(agent.position, wp) <= reach_r {
                    if let NavWaypointKind::OffMeshEntry(link_id) = kind
                        && *waypoint_index + 1 < path.waypoints.len()
                    {
                        let exit_idx = *waypoint_index + 1;
                        let exit_pos = path.waypoints[exit_idx];
                        let cloned = path.clone();
                        agent.state = CrowdAgentState::TraversingOffMeshLink {
                            path: cloned,
                            exit_waypoint_index: exit_idx,
                            link: link_id,
                            start: agent.position,
                            end: exit_pos,
                            progress: 0.0,
                        };
                        return update_agent_guidance(slot_idx, agent, dt, inv_dt);
                    }
                    if is_last {
                        agent.state = CrowdAgentState::Arrived { goal: wp };
                        return update_agent_guidance(slot_idx, agent, dt, inv_dt);
                    }
                    *waypoint_index += 1;
                } else {
                    break;
                }
            }

            let idx = (*waypoint_index).min(path.waypoints.len() - 1);
            let target = path.waypoints[idx];
            let is_last = idx + 1 == path.waypoints.len();
            let to_target = Vec2::new(target.x - agent.position.x, target.z - agent.position.z);
            let dist = to_target.length();
            if dist <= 1e-6 {
                return (Vec3::ZERO, None);
            }

            let mut dir = to_target / dist;
            // Subtle deterministic right-hand symmetry-breaking bias at range so symmetric
            // head-on / antipodal crowds immediately form smooth rotary lanes without deadlocking.
            if dist > agent.config.radius * 3.0 {
                let jitter = (hash(slot_idx as i32, 31) - 0.5) * 1e-3;
                let angle = 0.0045 + jitter;
                let (s, c) = angle.sin_cos();
                dir = Vec2::new(dir.x * c - dir.y * s, dir.x * s + dir.y * c);
            }

            let speed = if is_last {
                let slow_dist =
                    (agent.config.max_speed * 0.35).max(agent.config.goal_reach_radius * 2.0);
                let ramped = if dist < slow_dist {
                    agent.config.max_speed * (dist / slow_dist)
                } else {
                    agent.config.max_speed
                };
                ramped.min(dist * inv_dt)
            } else {
                agent.config.max_speed
            };

            let v2 = dir * speed;
            let travel_time = (dist / speed.max(0.1)).max(dt);
            let vy = ((target.y - agent.position.y) / travel_time)
                .clamp(-agent.config.max_speed * 1.5, agent.config.max_speed * 1.5);
            (Vec3::new(v2.x, vy, v2.y), None)
        }
    }
}

#[inline]
fn hash_cell(cx: i32, cz: i32) -> usize {
    (((cx as u32).wrapping_mul(73_856_093) ^ (cz as u32).wrapping_mul(19_349_663)) & HASH_MASK)
        as usize
}

pub(crate) fn rebuild_spatial_hash(
    pos_xz: &[Vec2],
    is_off_mesh: &[bool],
    cell_coords: &mut Vec<(i32, i32)>,
    cell_heads: &mut [u32],
    cell_next: &mut Vec<u32>,
) {
    let n = pos_xz.len();
    cell_coords.clear();
    cell_heads.fill(EMPTY_CELL);
    cell_next.resize(n, EMPTY_CELL);

    for (p, &off) in pos_xz.iter().zip(is_off_mesh.iter()) {
        if off {
            cell_coords.push((i32::MIN, i32::MIN));
        } else {
            cell_coords.push((
                (p.x * INV_GRID_CELL_SIZE).floor() as i32,
                (p.y * INV_GRID_CELL_SIZE).floor() as i32,
            ));
        }
    }

    for i in (0..n).rev() {
        if is_off_mesh[i] {
            continue;
        }
        let (cx, cz) = cell_coords[i];
        let bucket = hash_cell(cx, cz);
        cell_next[i] = cell_heads[bucket];
        cell_heads[bucket] = i as u32;
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal zero-allocation spatial-hash k-NN helper borrows unpacked SoA slices"
)]
pub(crate) fn gather_k_nearest_neighbors(
    self_idx: usize,
    pos: Vec2,
    neighbor_dist: f32,
    max_neighbors: usize,
    pos_xz: &[Vec2],
    is_off_mesh: &[bool],
    cell_coords: &[(i32, i32)],
    cell_heads: &[u32],
    cell_next: &[u32],
    out: &mut Vec<(f32, usize)>,
) {
    out.clear();
    if max_neighbors == 0 || neighbor_dist <= 0.0 {
        return;
    }

    let mut range_sq = neighbor_dist * neighbor_dist;
    let (cx, cz) = cell_coords[self_idx];
    let max_ring = (neighbor_dist * INV_GRID_CELL_SIZE).ceil() as i32;

    for ring in 0..=max_ring {
        if ring >= 2 {
            let min_ring_dist = ((ring - 1) as f32) * GRID_CELL_SIZE;
            if min_ring_dist * min_ring_dist >= range_sq {
                break;
            }
        }

        for dz in -ring..=ring {
            for dx in -ring..=ring {
                if ring > 0 && dx.abs() != ring && dz.abs() != ring {
                    continue;
                }
                let qx = cx + dx;
                let qz = cz + dz;

                let box_min_x = (qx as f32) * GRID_CELL_SIZE;
                let box_min_z = (qz as f32) * GRID_CELL_SIZE;
                let gap_x = (box_min_x - pos.x)
                    .max(0.0)
                    .max(pos.x - (box_min_x + GRID_CELL_SIZE));
                let gap_z = (box_min_z - pos.y)
                    .max(0.0)
                    .max(pos.y - (box_min_z + GRID_CELL_SIZE));
                if gap_x * gap_x + gap_z * gap_z >= range_sq {
                    continue;
                }

                let mut cur = cell_heads[hash_cell(qx, qz)];
                while cur != EMPTY_CELL {
                    let j = cur as usize;
                    cur = cell_next[j];
                    if j == self_idx || is_off_mesh[j] || cell_coords[j] != (qx, qz) {
                        continue;
                    }
                    let d2 = pos.distance_squared(pos_xz[j]);
                    if d2 >= range_sq {
                        continue;
                    }

                    let insert_pos = out.partition_point(|&(od2, oj)| {
                        od2 < d2 || ((od2 - d2).abs() <= 1e-12 && oj < j)
                    });
                    if out.len() < max_neighbors {
                        out.insert(insert_pos, (d2, j));
                    } else if insert_pos < max_neighbors {
                        out.pop();
                        out.insert(insert_pos, (d2, j));
                    }
                    if out.len() == max_neighbors
                        && let Some(&(worst_d2, _)) = out.last()
                    {
                        range_sq = worst_d2;
                    }
                }
            }
        }
    }
}

pub(crate) fn enforce_non_overlap_constraints(
    active_slots: &[u32],
    is_off_mesh: &[bool],
    radii: &[f32],
    obstacles: &[CrowdObstacleSegment],
    pos_xz: &mut [Vec2],
    vel_xz: &mut [Vec2],
    cell_coords: &mut Vec<(i32, i32)>,
    cell_heads: &mut [u32],
    cell_next: &mut Vec<u32>,
) {
    let n = pos_xz.len();
    if n == 0 {
        return;
    }
    let mut max_r = 0.0_f32;
    for &r in radii {
        max_r = max_r.max(r);
    }
    let reach_cells = ((2.0 * max_r + 1e-3) * INV_GRID_CELL_SIZE).ceil() as i32;

    for _iter in 0..SEPARATION_ITERS {
        rebuild_spatial_hash(pos_xz, is_off_mesh, cell_coords, cell_heads, cell_next);
        let mut any_overlap = false;

        for i in 0..n {
            if is_off_mesh[i] {
                continue;
            }
            let (cx, cz) = cell_coords[i];
            for dz in -reach_cells..=reach_cells {
                for dx in -reach_cells..=reach_cells {
                    let qx = cx + dx;
                    let qz = cz + dz;
                    let mut cur = cell_heads[hash_cell(qx, qz)];
                    while cur != EMPTY_CELL {
                        let j = cur as usize;
                        cur = cell_next[j];
                        if j <= i || is_off_mesh[j] || cell_coords[j] != (qx, qz) {
                            continue;
                        }
                        let min_dist = radii[i] + radii[j] + 1e-4;
                        let diff = pos_xz[j] - pos_xz[i];
                        let d2 = diff.length_squared();
                        if d2 < min_dist * min_dist {
                            any_overlap = true;
                            let dist = d2.sqrt();
                            let normal = if dist > 1e-6 {
                                diff / dist
                            } else {
                                let angle =
                                    hash(active_slots[i] as i32, active_slots[j] as i32) * TAU;
                                Vec2::new(angle.cos(), angle.sin())
                            };
                            let corr = 0.5 * (min_dist - dist);
                            pos_xz[i] -= normal * corr;
                            pos_xz[j] += normal * corr;

                            let closing = (vel_xz[i] - vel_xz[j]).dot(normal);
                            if closing > 0.0 {
                                vel_xz[i] -= normal * (0.5 * closing);
                                vel_xz[j] += normal * (0.5 * closing);
                            }
                        }
                    }
                }
            }

            for seg in obstacles {
                let a = Vec2::new(seg.a.x, seg.a.z);
                let b = Vec2::new(seg.b.x, seg.b.z);
                let ab = b - a;
                let ab_len_sq = ab.length_squared();
                let t = if ab_len_sq > 1e-12 {
                    ((pos_xz[i] - a).dot(ab) / ab_len_sq).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let closest = a + ab * t;
                let diff = pos_xz[i] - closest;
                let d2 = diff.length_squared();
                let min_r = radii[i] + 1e-4;
                if d2 < min_r * min_r {
                    any_overlap = true;
                    let dist = d2.sqrt();
                    let normal = if dist > 1e-6 {
                        diff / dist
                    } else {
                        Vec2::new(-ab.y, ab.x).normalize_or(Vec2::Y)
                    };
                    pos_xz[i] += normal * (min_r - dist);
                    let vn = vel_xz[i].dot(normal);
                    if vn < 0.0 {
                        vel_xz[i] -= normal * vn;
                    }
                }
            }
        }

        if !any_overlap {
            break;
        }
    }
}
