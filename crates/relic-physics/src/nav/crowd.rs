//! Deterministic multi-agent crowd steering ([`CrowdSimulator`], [`CrowdAgentConfig`],
//! [`CrowdAgentId`]) combining [`NavPath`] / [`OffMeshLinkId`] path following, zero-allocation
//! intrusive spatial-hash neighbor queries, and Reciprocal Velocity Obstacles (ORCA).

use glam::{Vec2, Vec3};

use super::mesh::{NavMesh, OffMeshLinkId};
use super::orca::{
    AgentOrcaInput, compute_agent_orca_line, compute_obstacle_orca_line, solve_orca_velocity,
};
use super::path::{NavPath, NavWaypointKind};
use super::spatial::{
    CrowdScratch, EMPTY_CELL, HASH_BUCKETS, enforce_non_overlap_constraints,
    gather_k_nearest_neighbors, rebuild_spatial_hash, shortcut_passed_waypoints,
    update_agent_guidance, xz_dist,
};

/// Stable generational handle identifying an agent inside a [`CrowdSimulator`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct CrowdAgentId {
    index: u32,
    generation: u32,
}

impl CrowdAgentId {
    #[inline]
    pub(crate) const fn from_parts(index: u32, generation: u32) -> Self {
        Self { index, generation }
    }

    /// Raw zero-based arena slot index.
    #[inline]
    pub const fn raw(self) -> u32 {
        self.index
    }

    /// Arena slot index converted to `usize`.
    #[inline]
    pub const fn index(self) -> usize {
        self.index as usize
    }

    /// Monotonic generation counter preventing stale handle aliasing.
    #[inline]
    pub const fn generation(self) -> u32 {
        self.generation
    }
}

/// Steering, physical dimensions, and ORCA neighborhood parameters for a crowd agent.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CrowdAgentConfig {
    /// Horizontal collision disk radius in meters (default `0.35`).
    pub radius: f32,
    /// Vertical cylinder height in meters (default `1.8`).
    pub height: f32,
    /// Maximum horizontal movement speed in m/s (default `3.5`).
    pub max_speed: f32,
    /// Maximum horizontal steering acceleration in m/s² (default `20.0`).
    pub max_accel: f32,
    /// Maximum distance in meters to consider neighboring agents for ORCA (default `6.0`).
    pub neighbor_dist: f32,
    /// Maximum number of closest neighbors included in each agent's ORCA solve (default `12`).
    pub max_neighbors: usize,
    /// Predictive collision-avoidance lookahead horizon against other agents in seconds (default `2.0`).
    pub time_horizon: f32,
    /// Predictive collision-avoidance lookahead horizon against static walls in seconds (default `0.8`).
    pub obstacle_time_horizon: f32,
    /// Distance in meters at which intermediate path waypoints advance to the next corner (default `0.35`).
    pub waypoint_reach_radius: f32,
    /// Distance in meters within which the final destination is considered reached (default `0.15`).
    pub goal_reach_radius: f32,
    /// Predictive ORCA radius buffer in meters keeping trajectories smoothly outside contact (default `0.025`).
    pub separation_margin: f32,
}

impl Default for CrowdAgentConfig {
    fn default() -> Self {
        Self {
            radius: 0.35,
            height: 1.8,
            max_speed: 3.5,
            max_accel: 20.0,
            neighbor_dist: 6.0,
            max_neighbors: 12,
            time_horizon: 2.0,
            obstacle_time_horizon: 0.8,
            waypoint_reach_radius: 0.35,
            goal_reach_radius: 0.15,
            separation_margin: 0.025,
        }
    }
}

impl CrowdAgentConfig {
    /// Creates an agent configuration with human-scale defaults.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the horizontal collision radius in meters.
    #[inline]
    #[must_use]
    pub fn with_radius(mut self, radius: f32) -> Self {
        if radius.is_finite() {
            self.radius = radius.max(1e-3);
        }
        self
    }

    /// Sets the agent height in meters.
    #[inline]
    #[must_use]
    pub fn with_height(mut self, height: f32) -> Self {
        if height.is_finite() {
            self.height = height.max(1e-3);
        }
        self
    }

    /// Sets the maximum horizontal travel speed in m/s.
    #[inline]
    #[must_use]
    pub fn with_max_speed(mut self, max_speed: f32) -> Self {
        if max_speed.is_finite() {
            self.max_speed = max_speed.max(0.0);
        }
        self
    }

    /// Sets the maximum steering acceleration in m/s².
    #[inline]
    #[must_use]
    pub fn with_max_accel(mut self, max_accel: f32) -> Self {
        if max_accel.is_finite() {
            self.max_accel = max_accel.max(1e-2);
        }
        self
    }

    /// Sets the neighbor search radius in meters.
    #[inline]
    #[must_use]
    pub fn with_neighbor_dist(mut self, dist: f32) -> Self {
        if dist.is_finite() {
            self.neighbor_dist = dist.max(0.1);
        }
        self
    }

    /// Sets the maximum neighbor count evaluated per ORCA solve.
    #[inline]
    #[must_use]
    pub const fn with_max_neighbors(mut self, max_neighbors: usize) -> Self {
        self.max_neighbors = max_neighbors;
        self
    }

    /// Sets the predictive ORCA time horizon against neighboring agents in seconds.
    #[inline]
    #[must_use]
    pub fn with_time_horizon(mut self, seconds: f32) -> Self {
        if seconds.is_finite() {
            self.time_horizon = seconds.max(1e-2);
        }
        self
    }

    /// Sets the predictive ORCA time horizon against static obstacle segments in seconds.
    #[inline]
    #[must_use]
    pub fn with_obstacle_time_horizon(mut self, seconds: f32) -> Self {
        if seconds.is_finite() {
            self.obstacle_time_horizon = seconds.max(1e-2);
        }
        self
    }

    /// Sets the intermediate waypoint advancement radius in meters.
    #[inline]
    #[must_use]
    pub fn with_waypoint_reach_radius(mut self, radius: f32) -> Self {
        if radius.is_finite() {
            self.waypoint_reach_radius = radius.max(1e-3);
        }
        self
    }

    /// Sets the final destination arrival tolerance in meters.
    #[inline]
    #[must_use]
    pub fn with_goal_reach_radius(mut self, radius: f32) -> Self {
        if radius.is_finite() {
            self.goal_reach_radius = radius.max(1e-3);
        }
        self
    }

    /// Sets the extra predictive ORCA skin buffer in meters.
    #[inline]
    #[must_use]
    pub fn with_separation_margin(mut self, margin: f32) -> Self {
        if margin.is_finite() {
            self.separation_margin = margin.max(0.0);
        }
        self
    }
}

/// Explicit navigation state machine for a [`CrowdAgent`].
#[derive(Clone, Debug, Default, PartialEq)]
pub enum CrowdAgentState {
    /// Agent has no active target and holds position while yielding reciprocally to passersby.
    #[default]
    Idle,
    /// Agent is actively steering along `path` toward `path.waypoints[waypoint_index]`.
    FollowingPath {
        /// Waypoint sequence being followed.
        path: NavPath,
        /// Active target waypoint index (`0..path.waypoints.len()`).
        waypoint_index: usize,
    },
    /// Agent is traversing an [`super::OffMeshLink`] from `start` to `end`.
    TraversingOffMeshLink {
        /// Full path resumed once `end` is reached.
        path: NavPath,
        /// Index of [`NavWaypointKind::OffMeshExit`] in `path`.
        exit_waypoint_index: usize,
        /// Traversed off-mesh link ID.
        link: OffMeshLinkId,
        /// World-space link entry position.
        start: Vec3,
        /// World-space link exit position.
        end: Vec3,
        /// Normalized progress along the link in `0.0..=1.0`.
        progress: f32,
    },
    /// Agent has reached `goal` within [`CrowdAgentConfig::goal_reach_radius`] and holds station.
    Arrived {
        /// World-space destination being held.
        goal: Vec3,
    },
}

/// Live state of an individual agent simulated by [`CrowdSimulator`].
#[derive(Clone, Debug, PartialEq)]
pub struct CrowdAgent {
    pub(crate) position: Vec3,
    pub(crate) velocity: Vec3,
    pub(crate) preferred_velocity: Vec3,
    pub(crate) yaw: f32,
    pub(crate) config: CrowdAgentConfig,
    pub(crate) state: CrowdAgentState,
}

impl CrowdAgent {
    /// Current 3D world-space position.
    #[inline]
    pub const fn position(&self) -> Vec3 {
        self.position
    }

    /// Current 3D world-space velocity in m/s.
    #[inline]
    pub const fn velocity(&self) -> Vec3 {
        self.velocity
    }

    /// Unconstrained desired 3D velocity toward the active waypoint prior to ORCA avoidance.
    #[inline]
    pub const fn preferred_velocity(&self) -> Vec3 {
        self.preferred_velocity
    }

    /// Current horizontal facing angle in radians (`atan2(vx, vz)` convention).
    #[inline]
    pub const fn yaw(&self) -> f32 {
        self.yaw
    }

    /// Physical and steering parameters for this agent.
    #[inline]
    pub const fn config(&self) -> &CrowdAgentConfig {
        &self.config
    }

    /// Current navigation state machine phase.
    #[inline]
    pub const fn state(&self) -> &CrowdAgentState {
        &self.state
    }

    /// Returns `true` when the agent is in [`CrowdAgentState::Arrived`].
    #[inline]
    pub const fn has_reached_goal(&self) -> bool {
        matches!(self.state, CrowdAgentState::Arrived { .. })
    }
}

/// Static wall or boundary segment avoided by agents in [`CrowdSimulator`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CrowdObstacleSegment {
    /// First world-space endpoint of the obstacle segment.
    pub a: Vec3,
    /// Second world-space endpoint of the obstacle segment.
    pub b: Vec3,
}

#[derive(Clone, Debug)]
struct AgentSlot {
    generation: u32,
    agent: Option<CrowdAgent>,
}

/// Deterministic multi-agent local crowd simulator combining [`NavPath`] path following, flat
/// intrusive spatial-hash neighbor queries, and Reciprocal Velocity Obstacles (ORCA).
#[derive(Clone, Debug, Default)]
pub struct CrowdSimulator {
    slots: Vec<AgentSlot>,
    free_slots: Vec<u32>,
    active_count: usize,
    obstacles: Vec<CrowdObstacleSegment>,
    scratch: CrowdScratch,
}

impl CrowdSimulator {
    /// Creates an empty crowd simulator.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an empty crowd simulator with pre-reserved capacity for `capacity` agents.
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            slots: Vec::with_capacity(capacity),
            free_slots: Vec::new(),
            active_count: 0,
            obstacles: Vec::new(),
            scratch: CrowdScratch::with_capacity(capacity),
        }
    }

    /// Spawns a new agent at `position` with `config` and returns its generational [`CrowdAgentId`].
    pub fn add_agent(&mut self, position: Vec3, config: CrowdAgentConfig) -> CrowdAgentId {
        let agent = CrowdAgent {
            position,
            velocity: Vec3::ZERO,
            preferred_velocity: Vec3::ZERO,
            yaw: 0.0,
            config,
            state: CrowdAgentState::Idle,
        };
        self.active_count += 1;

        if let Some(slot_idx) = self.free_slots.pop() {
            let slot = &mut self.slots[slot_idx as usize];
            slot.agent = Some(agent);
            CrowdAgentId::from_parts(slot_idx, slot.generation)
        } else {
            let slot_idx = self.slots.len() as u32;
            self.slots.push(AgentSlot {
                generation: 0,
                agent: Some(agent),
            });
            CrowdAgentId::from_parts(slot_idx, 0)
        }
    }

    /// Removes agent `id` from the simulation, returning `true` if `id` was live.
    pub fn remove_agent(&mut self, id: CrowdAgentId) -> bool {
        let Some(slot) = self.slots.get_mut(id.index()) else {
            return false;
        };
        if slot.generation != id.generation || slot.agent.is_none() {
            return false;
        }
        slot.agent = None;
        slot.generation = slot.generation.wrapping_add(1);
        self.free_slots.push(id.raw());
        self.active_count = self.active_count.saturating_sub(1);
        true
    }

    /// Number of currently active agents in the simulator.
    #[inline]
    pub const fn agent_count(&self) -> usize {
        self.active_count
    }

    /// Borrows an active agent by handle.
    #[inline]
    pub fn agent(&self, id: CrowdAgentId) -> Option<&CrowdAgent> {
        let slot = self.slots.get(id.index())?;
        (slot.generation == id.generation)
            .then_some(slot.agent.as_ref())
            .flatten()
    }

    #[inline]
    fn agent_mut(&mut self, id: CrowdAgentId) -> Option<&mut CrowdAgent> {
        let slot = self.slots.get_mut(id.index())?;
        (slot.generation == id.generation)
            .then_some(slot.agent.as_mut())
            .flatten()
    }

    /// Mutably borrows an agent's [`CrowdAgentConfig`].
    #[inline]
    pub fn agent_config_mut(&mut self, id: CrowdAgentId) -> Option<&mut CrowdAgentConfig> {
        self.agent_mut(id).map(|a| &mut a.config)
    }

    /// Iterates over all active `(CrowdAgentId, &CrowdAgent)` pairs in deterministic slot order.
    pub fn agents(&self) -> impl Iterator<Item = (CrowdAgentId, &CrowdAgent)> + '_ {
        self.slots.iter().enumerate().filter_map(|(idx, slot)| {
            slot.agent
                .as_ref()
                .map(|a| (CrowdAgentId::from_parts(idx as u32, slot.generation), a))
        })
    }

    /// Iterates over all active [`CrowdAgentId`] handles in deterministic slot order.
    pub fn agent_ids(&self) -> impl Iterator<Item = CrowdAgentId> + '_ {
        self.agents().map(|(id, _)| id)
    }

    /// Teleports `id` to `position` without altering its active target or path.
    pub fn set_agent_position(&mut self, id: CrowdAgentId, position: Vec3) -> bool {
        let Some(agent) = self.agent_mut(id) else {
            return false;
        };
        if position.is_finite() {
            agent.position = position;
        }
        true
    }

    /// Overrides `id`'s instantaneous velocity.
    pub fn set_agent_velocity(&mut self, id: CrowdAgentId, velocity: Vec3) -> bool {
        let Some(agent) = self.agent_mut(id) else {
            return false;
        };
        if velocity.is_finite() {
            agent.velocity = velocity;
        }
        true
    }

    /// Assigns a direct single-goal destination `target` to agent `id`.
    pub fn set_agent_target(&mut self, id: CrowdAgentId, target: Vec3) -> bool {
        if !target.is_finite() {
            return false;
        }
        let Some(agent) = self.agent_mut(id) else {
            return false;
        };
        let path = NavPath {
            waypoints: vec![agent.position, target],
            waypoint_kinds: vec![NavWaypointKind::Surface, NavWaypointKind::Surface],
            polygons: Vec::new(),
            total_length: agent.position.distance(target),
        };
        agent.state = CrowdAgentState::FollowingPath {
            path,
            waypoint_index: 1,
        };
        true
    }

    /// Assigns a precomputed multi-waypoint [`NavPath`] (including any off-mesh links) to `id`.
    pub fn set_agent_path(&mut self, id: CrowdAgentId, path: NavPath) -> bool {
        let Some(agent) = self.agent_mut(id) else {
            return false;
        };
        if path.waypoints.is_empty() {
            agent.state = CrowdAgentState::Idle;
            return true;
        }
        let start_idx = usize::from(
            path.waypoints.len() > 1
                && path.waypoint_kinds.first().copied() == Some(NavWaypointKind::Surface)
                && xz_dist(agent.position, path.waypoints[0]) <= agent.config.waypoint_reach_radius,
        );
        agent.state = CrowdAgentState::FollowingPath {
            path,
            waypoint_index: start_idx,
        };
        true
    }

    /// Plans a boundary-cleared [`NavPath`] from `id`'s current position to `goal` on `navmesh`
    /// and begins following it, returning `true` if a path was found.
    pub fn plan_agent_path(&mut self, id: CrowdAgentId, navmesh: &NavMesh, goal: Vec3) -> bool {
        let Some(agent) = self.agent(id) else {
            return false;
        };
        let Some(path) = navmesh.find_path_with_radius(agent.position, goal, agent.config.radius)
        else {
            return false;
        };
        self.set_agent_path(id, path)
    }

    /// Clears `id`'s movement target, returning the agent to [`CrowdAgentState::Idle`].
    pub fn clear_agent_target(&mut self, id: CrowdAgentId) -> bool {
        let Some(agent) = self.agent_mut(id) else {
            return false;
        };
        agent.state = CrowdAgentState::Idle;
        agent.preferred_velocity = Vec3::ZERO;
        true
    }

    /// Appends a static wall/boundary segment `[a, b]` for ORCA obstacle avoidance.
    pub fn add_obstacle_segment(&mut self, a: Vec3, b: Vec3) {
        if a.is_finite() && b.is_finite() && xz_dist(a, b) > 1e-5 {
            self.obstacles.push(CrowdObstacleSegment { a, b });
        }
    }

    /// Extracts and registers all outer/wall boundary edges of `navmesh` as static obstacles.
    pub fn add_navmesh_obstacles(&mut self, navmesh: &NavMesh) {
        for [a, b] in navmesh.boundary_segments() {
            self.add_obstacle_segment(a, b);
        }
    }

    /// Removes all static obstacle segments.
    #[inline]
    pub fn clear_obstacles(&mut self) {
        self.obstacles.clear();
    }

    /// Registered static obstacle segments.
    #[inline]
    pub fn obstacles(&self) -> &[CrowdObstacleSegment] {
        &self.obstacles
    }

    /// Advances all agents deterministically by `dt` seconds, shortcuts passed intermediate
    /// waypoints with clear line-of-sight across `navmesh`, and projects surface agents' 3D `y`
    /// elevation onto `navmesh`.
    pub fn step_on_navmesh(&mut self, navmesh: &NavMesh, dt: f32) {
        if !navmesh.is_empty() {
            for slot in &mut self.slots {
                if let Some(agent) = slot.agent.as_mut() {
                    shortcut_passed_waypoints(agent, navmesh);
                }
            }
        }
        self.step(dt);
        if navmesh.is_empty() {
            return;
        }
        for slot in &mut self.slots {
            let Some(agent) = slot.agent.as_mut() else {
                continue;
            };
            if matches!(agent.state, CrowdAgentState::TraversingOffMeshLink { .. }) {
                continue;
            }
            if let Some(hit) = navmesh.nearest_point(agent.position) {
                agent.position.y = hit.point.y;
            }
        }
    }

    /// Advances all active agents deterministically by explicit time step `dt` seconds.
    pub fn step(&mut self, dt: f32) {
        if !dt.is_finite() || dt <= 0.0 || self.active_count == 0 {
            return;
        }
        let inv_dt = 1.0 / dt;

        let sc = &mut self.scratch;
        sc.active_slots.clear();
        sc.is_off_mesh.clear();
        sc.pos_xz.clear();
        sc.pos_y.clear();
        sc.vel_xz.clear();
        sc.opt_vel_xz.clear();
        sc.new_vel_xz.clear();
        sc.new_vel_y.clear();
        sc.radii.clear();
        sc.plan_radii.clear();

        for (slot_idx, slot) in self.slots.iter_mut().enumerate() {
            let Some(agent) = slot.agent.as_mut() else {
                continue;
            };

            let (pref_vel_3d, off_mesh_step) =
                update_agent_guidance(slot_idx as u32, agent, dt, inv_dt);
            agent.preferred_velocity = pref_vel_3d;

            if let Some((next_pos, next_vel)) = off_mesh_step {
                agent.position = next_pos;
                agent.velocity = next_vel;
                if next_vel.x * next_vel.x + next_vel.z * next_vel.z > 1e-6 {
                    agent.yaw = next_vel.x.atan2(next_vel.z);
                }
                sc.active_slots.push(slot_idx as u32);
                sc.is_off_mesh.push(true);
                sc.pos_xz.push(Vec2::new(next_pos.x, next_pos.z));
                sc.pos_y.push(next_pos.y);
                sc.vel_xz.push(Vec2::ZERO);
                sc.opt_vel_xz.push(Vec2::ZERO);
                sc.new_vel_xz.push(Vec2::ZERO);
                sc.new_vel_y.push(0.0);
                sc.radii.push(agent.config.radius);
                sc.plan_radii
                    .push(agent.config.radius + agent.config.separation_margin);
                continue;
            }

            let cur_v2 = Vec2::new(agent.velocity.x, agent.velocity.z);
            let pref_v2 = Vec2::new(pref_vel_3d.x, pref_vel_3d.z);
            let dv = (pref_v2 - cur_v2).clamp_length_max(agent.config.max_accel * dt);
            let opt_v2 = (cur_v2 + dv).clamp_length_max(agent.config.max_speed);

            sc.active_slots.push(slot_idx as u32);
            sc.is_off_mesh.push(false);
            sc.pos_xz
                .push(Vec2::new(agent.position.x, agent.position.z));
            sc.pos_y.push(agent.position.y);
            sc.vel_xz.push(cur_v2);
            sc.opt_vel_xz.push(opt_v2);
            sc.new_vel_xz.push(opt_v2);
            sc.new_vel_y.push(pref_vel_3d.y);
            sc.radii.push(agent.config.radius);
            sc.plan_radii
                .push(agent.config.radius + agent.config.separation_margin);
        }

        let n = sc.active_slots.len();
        if sc.cell_heads.len() != HASH_BUCKETS {
            sc.cell_heads.resize(HASH_BUCKETS, EMPTY_CELL);
        }
        rebuild_spatial_hash(
            &sc.pos_xz,
            &sc.is_off_mesh,
            &mut sc.cell_coords,
            &mut sc.cell_heads,
            &mut sc.cell_next,
        );

        for i in 0..n {
            if sc.is_off_mesh[i] {
                continue;
            }
            let slot_i = sc.active_slots[i];
            let cfg = self.slots[slot_i as usize]
                .agent
                .as_ref()
                .map_or_else(CrowdAgentConfig::default, |a| a.config);
            if cfg.max_speed <= 0.0 {
                sc.new_vel_xz[i] = Vec2::ZERO;
                continue;
            }

            let pos_i = sc.pos_xz[i];
            let vel_i = sc.vel_xz[i];
            let r_plan_i = sc.plan_radii[i];

            sc.orca_lines.clear();

            for seg in &self.obstacles {
                if let Some(line) = compute_obstacle_orca_line(
                    pos_i,
                    r_plan_i,
                    Vec2::new(seg.a.x, seg.a.z),
                    Vec2::new(seg.b.x, seg.b.z),
                    cfg.max_speed,
                    cfg.obstacle_time_horizon,
                    inv_dt,
                ) {
                    sc.orca_lines.push(line);
                }
            }
            let num_obst_lines = sc.orca_lines.len();

            gather_k_nearest_neighbors(
                i,
                pos_i,
                cfg.neighbor_dist,
                cfg.max_neighbors,
                &sc.pos_xz,
                &sc.is_off_mesh,
                &sc.cell_coords,
                &sc.cell_heads,
                &sc.cell_next,
                &mut sc.neighbors,
            );

            let inv_tau = 1.0 / cfg.time_horizon.max(1e-2);
            for &(_, j) in &sc.neighbors {
                sc.orca_lines.push(compute_agent_orca_line(AgentOrcaInput {
                    id_a: slot_i,
                    pos_a: pos_i,
                    vel_a: vel_i,
                    radius_a: r_plan_i,
                    id_b: sc.active_slots[j],
                    pos_b: sc.pos_xz[j],
                    vel_b: sc.vel_xz[j],
                    radius_b: sc.plan_radii[j],
                    inv_time_horizon: inv_tau,
                    inv_dt,
                    responsibility: 0.5,
                }));
            }

            sc.new_vel_xz[i] = solve_orca_velocity(
                &sc.orca_lines,
                num_obst_lines,
                cfg.max_speed,
                sc.opt_vel_xz[i],
                &mut sc.proj_lines,
            );
        }

        for i in 0..n {
            if sc.is_off_mesh[i] {
                continue;
            }
            sc.pos_xz[i] += sc.new_vel_xz[i] * dt;
            sc.pos_y[i] += sc.new_vel_y[i] * dt;
        }

        enforce_non_overlap_constraints(
            &sc.active_slots,
            &sc.is_off_mesh,
            &sc.radii,
            &self.obstacles,
            &mut sc.pos_xz,
            &mut sc.new_vel_xz,
            &mut sc.cell_coords,
            &mut sc.cell_heads,
            &mut sc.cell_next,
        );

        for i in 0..n {
            if sc.is_off_mesh[i] {
                continue;
            }
            let slot_idx = sc.active_slots[i] as usize;
            let Some(agent) = self.slots[slot_idx].agent.as_mut() else {
                continue;
            };
            let v2 = sc.new_vel_xz[i];
            agent.position = Vec3::new(sc.pos_xz[i].x, sc.pos_y[i], sc.pos_xz[i].y);
            agent.velocity = Vec3::new(v2.x, sc.new_vel_y[i], v2.y);
            if v2.length_squared() > 1e-4 {
                agent.yaw = v2.x.atan2(v2.y);
            }

            if let CrowdAgentState::FollowingPath {
                ref path,
                waypoint_index,
            } = agent.state
                && waypoint_index + 1 == path.waypoints.len()
                && let Some(&goal) = path.waypoints.last()
                && xz_dist(agent.position, goal) <= agent.config.goal_reach_radius
            {
                agent.state = CrowdAgentState::Arrived { goal };
            }
        }
    }
}
