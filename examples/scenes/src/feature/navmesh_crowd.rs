//! Feature scene `navmesh-crowd`: *NavMesh & RVO2 Crowd Courtyard* — an architectural travertine
//! and basalt courtyard with colonnade pillars, sanctuary obelisks, and narrow doorway bottlenecks
//! where 56 color-coded agents (28 Gold vs 28 Azure) navigate opposing routes via deterministic
//! [`NavMesh`] baking, A* + Simple Stupid Funnel Algorithm (SSFA) string-pulling, and Reciprocal
//! Velocity Obstacles (RVO2 / ORCA) local crowd avoidance.

#[path = "navmesh_crowd_stage.rs"]
mod stage;

use std::f32::consts::{FRAC_PI_2, TAU};

use relic_core::color::{hex_rgb, srgb_to_linear};
use relic_core::glam::{Mat4, Quat, Vec3};
use relic_core::math::hash;
use relic_core::{
    CapsuleGeometry, ConeGeometry, InstancedMesh, LineSegments, LineVertexData, NodeId, Scene,
    SphereGeometry, StandardMaterial, TorusGeometry,
};
use relic_physics::nav::{
    CrowdAgent, CrowdAgentConfig, CrowdAgentId, CrowdAgentState, CrowdSimulator, NavMesh,
};

use self::stage::{
    bake_courtyard_navmesh, build_courtyard_stage, build_navmesh_wireframe_vertices,
};
use super::{
    Control, ControlInput, FeatureInfo, FeatureScene, FeatureSsao, FeatureToneMapping, Readout,
};
use crate::perf::CameraPreset;

const BACKGROUND_HEX: u32 = 0x161b24;
const NAVMESH_CLEARANCE: f32 = 0.42;

const COHORT_COLS: usize = 4;
const COHORT_ROWS: usize = 7;
const AGENTS_PER_COHORT: usize = COHORT_COLS * COHORT_ROWS;
const AGENT_COUNT: usize = AGENTS_PER_COHORT * 2;

const AGENT_RADIUS: f32 = 0.30;
const BASE_MAX_SPEED: f32 = 4.35;
const BASE_MAX_ACCEL: f32 = 24.0;
const SPEED_RANGE: (f32, f32) = (0.25, 2.50);
const DEFAULT_SPEED: f32 = 1.0;
const MAX_SUBSTEP_DT: f32 = 1.0 / 60.0;

const GOLD_PATH_HEX: u32 = 0xffcb52;
const AZURE_PATH_HEX: u32 = 0x38bdf8;

/// Selectable crowd-flow and doorway-topology preset in [`NavMeshCrowd`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum CrowdScenario {
    /// Multi-doorway courtyard with a `4 m` central archway and two `2 m` side postern doorways;
    /// opposing 28-agent cohorts swap antipodal positions across all three routes and pillars.
    #[default]
    AntipodalSwap,
    /// Bronze-banded barrier gates seal both side doorways and narrow the central gateway to a
    /// single `2 m` choke-point, re-baking the [`NavMesh`] so all 56 agents funnel through one
    /// bottleneck.
    Bottleneck,
}

impl CrowdScenario {
    /// Option labels shown in the host control panel.
    pub const LABELS: &'static [&'static str] = &["Antipodal Swap", "Doorway Bottleneck"];

    /// Zero-based choice index.
    pub const fn index(self) -> usize {
        match self {
            Self::AntipodalSwap => 0,
            Self::Bottleneck => 1,
        }
    }

    /// Parses a choice index into a scenario preset.
    pub const fn from_index(index: usize) -> Option<Self> {
        match index {
            0 => Some(Self::AntipodalSwap),
            1 => Some(Self::Bottleneck),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct AgentEntry {
    id: CrowdAgentId,
    cohort: u8,
    home_pos: Vec3,
    away_pos: Vec3,
    current_goal: Vec3,
    base_speed: f32,
    facing_yaw: f32,
    walk_phase: f32,
    los_blocked_secs: f32,
}

fn cohort_slot_position(cohort: u8, col: usize, row: usize) -> Vec3 {
    let x_mag = 8.7 + (col as f32) * 0.80;
    let x = if cohort == 0 { -x_mag } else { x_mag };
    let stagger = if (col & 1) == 1 { 0.30 } else { -0.30 };
    let asym = if cohort == 0 { -0.08 } else { 0.08 };
    Vec3::new(x, 0.0, -7.8 + (row as f32) * 2.60 + stagger + asym)
}

fn agent_linear_tint(cohort: u8, index_in_cohort: usize) -> [f32; 3] {
    let shade = hash(index_in_cohort as i32, i32::from(cohort) * 131 + 17);
    let hex = match (cohort == 0, shade < 0.33, shade < 0.66) {
        (true, true, _) => 0xf59e0b,
        (true, false, true) => 0xffbe3b,
        (true, false, false) => 0xffd166,
        (false, true, _) => 0x0ea5e9,
        (false, false, true) => 0x38bdf8,
        (false, false, false) => 0x2dd4bf,
    };
    srgb_to_linear(hex_rgb(hex))
}

/// Interactive feature scene demonstrating deterministic [`NavMesh`] baking, A* + SSFA funnel
/// pathfinding, and RVO2 / ORCA multi-agent crowd avoidance across an architectural courtyard.
#[derive(Clone, Debug)]
pub struct NavMeshCrowd {
    scene: Scene,
    navmesh: NavMesh,
    crowd: CrowdSimulator,
    agents: Vec<AgentEntry>,
    scenario: CrowdScenario,
    show_navmesh: bool,
    show_paths: bool,
    speed: f32,
    animate: bool,
    wave: u32,
    wave_elapsed: f32,
    dwell_timer: f32,
    gate_nodes: Vec<NodeId>,
    navmesh_wire_node: NodeId,
    paths_node: NodeId,
    bodies_node: NodeId,
    heads_node: NodeId,
    pointers_node: NodeId,
    rings_node: NodeId,
}

impl Default for NavMeshCrowd {
    fn default() -> Self {
        Self::new()
    }
}

impl NavMeshCrowd {
    /// Static registry metadata for `"navmesh-crowd"`.
    pub const INFO: FeatureInfo = FeatureInfo {
        id: "navmesh-crowd",
        title: "NavMesh & Crowd AI",
        summary: "Fifty-six opposing crowd agents navigate an architectural courtyard of pillars \
                  and narrow doorway bottlenecks using a deterministically baked NavMesh, A* + \
                  Simple Stupid Funnel string-pulling, and RVO2 / ORCA reciprocal avoidance.",
        background_hex: BACKGROUND_HEX,
        home: CameraPreset {
            focus: Vec3::new(0.0, 0.55, 0.35),
            yaw: 0.20,
            pitch: 0.68,
            distance: 26.5,
            fov_y: 0.58,
        },
    };

    /// Builds the architectural courtyard, bakes its initial [`NavMesh`], and spawns 56 agents.
    pub fn new() -> Self {
        let (mut scene, gate_nodes) = build_courtyard_stage();
        let scenario = CrowdScenario::AntipodalSwap;
        let navmesh = bake_courtyard_navmesh(scenario);
        let navmesh_wire_node = scene.add_lines(
            LineSegments::from_colored_vertices(build_navmesh_wireframe_vertices(&navmesh))
                .with_name("NavMeshWireframe"),
        );
        let paths_node =
            scene.add_lines(LineSegments::from_colored_vertices(Vec::new()).with_name("NavPaths"));

        let body_mat = StandardMaterial::from_hex(0xffffff)
            .with_roughness(0.30)
            .with_metallic(0.16)
            .with_clearcoat(0.45, 0.16);
        let head_mat = StandardMaterial::from_hex(0xf5efe6).with_roughness(0.38);
        let pointer_mat = StandardMaterial::from_hex(0xffffff)
            .with_roughness(0.24)
            .with_metallic(0.76);
        let ring_mat = StandardMaterial::from_hex(0xffffff)
            .with_roughness(0.32)
            .with_metallic(0.45);

        let bodies_node = scene.add_instanced_mesh(
            InstancedMesh::new(
                CapsuleGeometry::new(0.20, 0.64, 6, 16),
                body_mat,
                AGENT_COUNT,
            )
            .with_name("CrowdBodies"),
        );
        let heads_node = scene.add_instanced_mesh(
            InstancedMesh::new(SphereGeometry::new(0.145, 16), head_mat, AGENT_COUNT)
                .with_name("CrowdHeads"),
        );
        let pointers_node = scene.add_instanced_mesh(
            InstancedMesh::new(ConeGeometry::new(0.105, 0.25, 4), pointer_mat, AGENT_COUNT)
                .with_name("CrowdPointers"),
        );
        let rings_node = scene.add_instanced_mesh(
            InstancedMesh::new(
                TorusGeometry::new(AGENT_RADIUS - 0.018, 0.018, 8, 24),
                ring_mat,
                AGENT_COUNT,
            )
            .with_name("CrowdRadiusRings")
            .with_cast_shadow(false),
        );

        let mut demo = Self {
            scene,
            navmesh,
            crowd: CrowdSimulator::with_capacity(AGENT_COUNT),
            agents: Vec::with_capacity(AGENT_COUNT),
            scenario,
            show_navmesh: true,
            show_paths: true,
            speed: DEFAULT_SPEED,
            animate: true,
            wave: 0,
            wave_elapsed: 0.0,
            dwell_timer: 0.0,
            gate_nodes,
            navmesh_wire_node,
            paths_node,
            bodies_node,
            heads_node,
            pointers_node,
            rings_node,
        };
        demo.rebuild_scenario();
        demo
    }

    fn rebuild_scenario(&mut self) {
        let is_bottleneck = self.scenario == CrowdScenario::Bottleneck;
        for &gate in &self.gate_nodes {
            self.scene.set_visible(gate, is_bottleneck);
        }
        self.navmesh = bake_courtyard_navmesh(self.scenario);
        if let Some(entry) = self.scene.lines_mut(self.navmesh_wire_node) {
            entry.vertices = build_navmesh_wireframe_vertices(&self.navmesh);
        }
        self.scene
            .set_visible(self.navmesh_wire_node, self.show_navmesh);
        self.reset_wave();
    }

    fn reset_wave(&mut self) {
        self.crowd = CrowdSimulator::with_capacity(AGENT_COUNT);
        self.crowd.add_navmesh_obstacles(&self.navmesh);
        self.agents.clear();
        self.wave = 0;
        self.wave_elapsed = 0.0;
        self.dwell_timer = 0.0;

        for cohort in 0..2_u8 {
            for col in 0..COHORT_COLS {
                for row in 0..COHORT_ROWS {
                    let idx_in_cohort = col * COHORT_ROWS + row;
                    let slot_idx = usize::from(cohort) * AGENTS_PER_COHORT + idx_in_cohort;
                    let home_pos = cohort_slot_position(cohort, col, row);
                    let target_row = if row == 0 || row + 1 == COHORT_ROWS {
                        row
                    } else {
                        COHORT_ROWS - 1 - row
                    };
                    let away_pos = cohort_slot_position(1 - cohort, col, target_row);
                    let jitter = hash(slot_idx as i32, 733);
                    let base_speed = BASE_MAX_SPEED + (jitter - 0.5) * 0.48;
                    let cfg = CrowdAgentConfig::default()
                        .with_radius(AGENT_RADIUS)
                        .with_max_speed(base_speed * self.speed)
                        .with_max_accel(BASE_MAX_ACCEL * self.speed.max(0.5))
                        .with_neighbor_dist(3.2)
                        .with_max_neighbors(12)
                        .with_time_horizon(1.05)
                        .with_obstacle_time_horizon(0.65)
                        .with_waypoint_reach_radius(0.45)
                        .with_goal_reach_radius(0.24)
                        .with_separation_margin(0.03);

                    let id = self.crowd.add_agent(home_pos, cfg);
                    let _planned = self.crowd.plan_agent_path(id, &self.navmesh, away_pos);
                    let facing_yaw = self.initial_heading_for(id, home_pos, away_pos);

                    let tint = agent_linear_tint(cohort, idx_in_cohort);
                    for (node, boost) in [
                        (self.bodies_node, 1.0_f32),
                        (self.pointers_node, 1.25),
                        (self.rings_node, 1.0),
                    ] {
                        if let Some(m) = self.scene.instanced_mesh_mut(node) {
                            m.set_color_at(slot_idx, tint.map(|c| (c * boost).min(1.5)));
                        }
                    }

                    self.agents.push(AgentEntry {
                        id,
                        cohort,
                        home_pos,
                        away_pos,
                        current_goal: away_pos,
                        base_speed,
                        facing_yaw,
                        walk_phase: jitter * TAU,
                        los_blocked_secs: 0.0,
                    });
                }
            }
        }
        self.sync_visuals();
    }

    fn initial_heading_for(&self, id: CrowdAgentId, from: Vec3, fallback_goal: Vec3) -> f32 {
        let target = match self.crowd.agent(id).map(CrowdAgent::state) {
            Some(CrowdAgentState::FollowingPath {
                path,
                waypoint_index,
            }) => path
                .waypoints
                .get(*waypoint_index)
                .copied()
                .unwrap_or(fallback_goal),
            _ => fallback_goal,
        };
        let (dx, dz) = (target.x - from.x, target.z - from.z);
        if dx * dx + dz * dz > 1e-6 {
            dx.atan2(dz)
        } else {
            0.0
        }
    }

    fn update_agent_speeds(&mut self) {
        for entry in &self.agents {
            if let Some(cfg) = self.crowd.agent_config_mut(entry.id) {
                cfg.max_speed = entry.base_speed * self.speed;
                cfg.max_accel = BASE_MAX_ACCEL * self.speed.max(0.5);
            }
        }
    }

    fn step_substep(&mut self, sub_dt: f32) {
        self.crowd.step_on_navmesh(&self.navmesh, sub_dt);
        self.wave_elapsed += sub_dt;

        let mut arrived_count = 0_usize;
        for entry in &mut self.agents {
            let Some(agent) = self.crowd.agent(entry.id) else {
                continue;
            };
            let (pos, vel) = (agent.position(), agent.velocity());
            let spd_sq = vel.x * vel.x + vel.z * vel.z;
            if spd_sq > 1e-3 {
                entry.facing_yaw = agent.yaw();
                entry.walk_phase += spd_sq.sqrt() * sub_dt * 3.8;
            }
            if agent.has_reached_goal() || pos.distance(entry.current_goal) <= 0.45 {
                arrived_count += 1;
                entry.los_blocked_secs = 0.0;
                continue;
            }
            let occluded = match agent.state() {
                CrowdAgentState::FollowingPath {
                    path,
                    waypoint_index,
                } => path
                    .waypoints
                    .get(*waypoint_index)
                    .is_some_and(|&wp| !self.navmesh.has_line_of_sight(pos, wp)),
                _ => false,
            };
            if occluded {
                entry.los_blocked_secs += sub_dt;
                if entry.los_blocked_secs >= 0.24 {
                    entry.los_blocked_secs = 0.0;
                    let _ok =
                        self.crowd
                            .plan_agent_path(entry.id, &self.navmesh, entry.current_goal);
                }
            } else {
                entry.los_blocked_secs = 0.0;
            }
        }

        let wave_complete = arrived_count == self.agents.len()
            || (arrived_count + 2 >= self.agents.len() && self.wave_elapsed >= 13.0)
            || self.wave_elapsed >= 20.0;
        if wave_complete {
            self.dwell_timer += sub_dt;
            if self.dwell_timer >= 0.70 {
                self.advance_wave();
            }
        }
    }

    fn advance_wave(&mut self) {
        self.wave = self.wave.wrapping_add(1);
        self.wave_elapsed = 0.0;
        self.dwell_timer = 0.0;
        let to_home = (self.wave & 1) == 1;
        for i in 0..self.agents.len() {
            let goal = if to_home {
                self.agents[i].home_pos
            } else {
                self.agents[i].away_pos
            };
            self.agents[i].current_goal = goal;
            self.agents[i].los_blocked_secs = 0.0;
            let id = self.agents[i].id;
            let pos = self
                .crowd
                .agent(id)
                .map_or(self.agents[i].home_pos, CrowdAgent::position);
            let _ok = self.crowd.plan_agent_path(id, &self.navmesh, goal);
            self.agents[i].facing_yaw = self.initial_heading_for(id, pos, goal);
        }
    }

    fn sync_visuals(&mut self) {
        let mut poses = [(Vec3::ZERO, 0.0_f32, 0.0_f32, 0.0_f32); AGENT_COUNT];
        for (i, entry) in self.agents.iter().enumerate() {
            if let Some(agent) = self.crowd.agent(entry.id) {
                let ratio = (agent.velocity().length() / entry.base_speed.max(0.1)).clamp(0.0, 1.0);
                let bob = entry.walk_phase.sin().abs() * 0.035 * ratio;
                poses[i] = (agent.position(), entry.facing_yaw, ratio, bob);
            }
        }

        if let Some(m) = self.scene.instanced_mesh_mut(self.bodies_node) {
            m.update_matrices(|i, mat| {
                let (pos, yaw, ratio, bob) = poses[i];
                let rot = Quat::from_rotation_y(yaw) * Quat::from_rotation_x(0.09 * ratio);
                *mat = Mat4::from_rotation_translation(rot, pos + Vec3::Y * (0.56 + bob));
            });
        }
        if let Some(m) = self.scene.instanced_mesh_mut(self.heads_node) {
            m.update_matrices(|i, mat| {
                let (pos, yaw, ratio, bob) = poses[i];
                let fwd = Vec3::new(yaw.sin(), 0.0, yaw.cos()) * (0.05 * ratio);
                *mat = Mat4::from_translation(pos + fwd + Vec3::Y * (1.24 + bob));
            });
        }
        if let Some(m) = self.scene.instanced_mesh_mut(self.pointers_node) {
            m.update_matrices(|i, mat| {
                let (pos, yaw, _, _) = poses[i];
                let fwd = Vec3::new(yaw.sin(), 0.0, yaw.cos()) * 0.24;
                let rot = Quat::from_rotation_y(yaw) * Quat::from_rotation_x(FRAC_PI_2);
                *mat = Mat4::from_rotation_translation(rot, pos + fwd + Vec3::Y * 0.78);
            });
        }
        let ring_rot = Quat::from_rotation_x(FRAC_PI_2);
        if let Some(m) = self.scene.instanced_mesh_mut(self.rings_node) {
            m.update_matrices(|i, mat| {
                *mat = Mat4::from_rotation_translation(ring_rot, poses[i].0 + Vec3::Y * 0.022);
            });
        }

        self.scene.set_visible(self.paths_node, self.show_paths);
        if !self.show_paths {
            return;
        }
        if let Some(lines) = self.scene.lines_mut(self.paths_node) {
            lines.vertices.clear();
            let lift = Vec3::Y * 0.065;
            for entry in &self.agents {
                let Some(agent) = self.crowd.agent(entry.id) else {
                    continue;
                };
                let CrowdAgentState::FollowingPath {
                    ref path,
                    waypoint_index,
                } = *agent.state()
                else {
                    continue;
                };
                let Some(&first_wp) = path.waypoints.get(waypoint_index) else {
                    continue;
                };
                let hex = if entry.cohort == 0 {
                    GOLD_PATH_HEX
                } else {
                    AZURE_PATH_HEX
                };
                lines
                    .vertices
                    .push(LineVertexData::from_hex(agent.position() + lift, hex, 0.94));
                lines
                    .vertices
                    .push(LineVertexData::from_hex(first_wp + lift, hex, 0.94));
                for seg in path.waypoints[waypoint_index..].windows(2) {
                    lines
                        .vertices
                        .push(LineVertexData::from_hex(seg[0] + lift, hex, 0.74));
                    lines
                        .vertices
                        .push(LineVertexData::from_hex(seg[1] + lift, hex, 0.74));
                }
            }
        }
    }

    fn arrived_agents(&self) -> usize {
        self.agents
            .iter()
            .filter(|e| {
                self.crowd
                    .agent(e.id)
                    .is_some_and(CrowdAgent::has_reached_goal)
            })
            .count()
    }
}

impl FeatureScene for NavMeshCrowd {
    fn scene(&self) -> &Scene {
        &self.scene
    }

    fn step(&mut self, dt: f32) {
        if !self.animate || !dt.is_finite() || dt <= 0.0 {
            return;
        }
        let total_dt = dt.min(0.1);
        self.scene.time += total_dt;
        let substeps = ((total_dt / MAX_SUBSTEP_DT).ceil() as usize).clamp(1, 8);
        let sub_dt = total_dt / (substeps as f32);
        for _ in 0..substeps {
            self.step_substep(sub_dt);
        }
        self.sync_visuals();
    }

    fn is_animating(&self) -> bool {
        self.animate && self.speed > 0.0
    }

    fn tone_mapping(&self) -> Option<FeatureToneMapping> {
        Some(FeatureToneMapping::AgX)
    }

    fn ssao(&self) -> Option<FeatureSsao> {
        Some(FeatureSsao {
            enabled: true,
            radius: 0.55,
            intensity: 1.15,
            bent_normals: true,
            specular_occlusion: 0.65,
        })
    }

    fn controls(&self) -> Vec<Control> {
        vec![
            Control::choice(
                "scenario",
                "Scenario",
                CrowdScenario::LABELS,
                self.scenario.index(),
            )
            .with_hint("3-doorway antipodal swap or single 2 m central bottleneck"),
            Control::toggle("navmesh", "NavMesh wireframe", self.show_navmesh)
                .with_hint("Walkable polygons (emerald) & ORCA boundaries (amber)"),
            Control::toggle("paths", "Target paths", self.show_paths)
                .with_hint("A* + SSFA string-pulled waypoint trails per agent"),
            Control::slider(
                "speed",
                "Crowd speed",
                self.speed,
                SPEED_RANGE.0,
                SPEED_RANGE.1,
            ),
            Control::toggle("animate", "Simulate crowd", self.animate)
                .with_hint("Pause or resume deterministic RVO2 / ORCA stepping"),
            Control::action("restart", "Reset wave"),
        ]
    }

    fn apply(&mut self, control: &str, input: ControlInput<'_>) {
        match (control, input) {
            ("scenario", ControlInput::Choice(idx)) => {
                if let Some(next) = CrowdScenario::from_index(idx)
                    && self.scenario != next
                {
                    self.scenario = next;
                    self.rebuild_scenario();
                }
            }
            ("navmesh", ControlInput::Toggle(on)) => {
                self.show_navmesh = on;
                self.scene.set_visible(self.navmesh_wire_node, on);
            }
            ("paths", ControlInput::Toggle(on)) => {
                self.show_paths = on;
                self.sync_visuals();
            }
            ("speed", ControlInput::Slider(v)) if v.is_finite() => {
                self.speed = v.clamp(SPEED_RANGE.0, SPEED_RANGE.1);
                self.update_agent_speeds();
            }
            ("animate", ControlInput::Toggle(on)) => self.animate = on,
            ("restart", ControlInput::Action) => self.reset_wave(),
            _ => {}
        }
    }

    fn readouts(&self) -> Vec<Readout> {
        vec![
            Readout::new("Agents", format!("{AGENT_COUNT} (28 gold · 28 azure)")),
            Readout::new(
                "NavMesh",
                format!(
                    "{} polys · {} walls",
                    self.navmesh.poly_count(),
                    self.crowd.obstacles().len()
                ),
            ),
            Readout::new(
                "Arrived",
                format!(
                    "{} / {AGENT_COUNT} · wave {}",
                    self.arrived_agents(),
                    self.wave + 1
                ),
            ),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::stage::{
        BOTTLENECK_GATES, COLONNADE_PILLARS, DIVIDING_WALLS, GRID_X_MAX, GRID_X_MIN, GRID_Z_MAX,
        GRID_Z_MIN, OBELISK_PLINTHS,
    };
    use super::*;

    fn assert_no_obstacle_or_agent_clipping(demo: &NavMeshCrowd) {
        let positions: Vec<Vec3> = demo
            .agents
            .iter()
            .map(|e| demo.crowd.agent(e.id).expect("active agent").position())
            .collect();

        for (i, &p) in positions.iter().enumerate() {
            assert!(p.is_finite(), "agent {i} position must stay finite");
            assert!(
                p.x >= GRID_X_MIN as f32 + AGENT_RADIUS - 2e-3
                    && p.x <= GRID_X_MAX as f32 - AGENT_RADIUS + 2e-3
                    && p.z >= GRID_Z_MIN as f32 + AGENT_RADIUS - 2e-3
                    && p.z <= GRID_Z_MAX as f32 - AGENT_RADIUS + 2e-3,
                "agent {i} left courtyard bounds: {p:?}"
            );

            let active_rects = DIVIDING_WALLS
                .iter()
                .chain(&OBELISK_PLINTHS)
                .chain(&COLONNADE_PILLARS)
                .chain(if demo.scenario == CrowdScenario::Bottleneck {
                    BOTTLENECK_GATES.as_slice()
                } else {
                    &[]
                });

            for rect in active_rects {
                let cx = p.x.clamp(rect.gx0 as f32, rect.gx1 as f32);
                let cz = p.z.clamp(rect.gz0 as f32, rect.gz1 as f32);
                let dist = ((p.x - cx).powi(2) + (p.z - cz).powi(2)).sqrt();
                assert!(
                    dist >= AGENT_RADIUS - 3e-3,
                    "agent {i} at {p:?} clipped obstacle {rect:?} (dist = {dist})"
                );
            }

            for (j, &q) in positions.iter().enumerate().skip(i + 1) {
                let dist = ((p.x - q.x).powi(2) + (p.z - q.z).powi(2)).sqrt();
                assert!(
                    dist >= 2.0 * AGENT_RADIUS - 5e-3,
                    "agents {i} and {j} overlapped (dist = {dist})"
                );
            }
        }
    }

    #[test]
    fn antipodal_swap_and_bottleneck_step_deterministically_without_clipping() {
        for scenario_idx in [0_usize, 1_usize] {
            let mut a = NavMeshCrowd::new();
            let mut b = NavMeshCrowd::new();
            a.apply("scenario", ControlInput::Choice(scenario_idx));
            b.apply("scenario", ControlInput::Choice(scenario_idx));

            assert_eq!(a.agents.len(), AGENT_COUNT);
            assert!(a.navmesh.poly_count() > 800);

            for step_idx in 0..240 {
                a.step(1.0 / 60.0);
                b.step(1.0 / 60.0);
                if step_idx % 30 == 0 {
                    assert_no_obstacle_or_agent_clipping(&a);
                }
            }
            assert_no_obstacle_or_agent_clipping(&a);

            for (ea, eb) in a.agents.iter().zip(b.agents.iter()) {
                let pa = a.crowd.agent(ea.id).expect("a").position();
                let pb = b.crowd.agent(eb.id).expect("b").position();
                assert_eq!(
                    pa.to_array().map(f32::to_bits),
                    pb.to_array().map(f32::to_bits)
                );
            }
        }
    }

    #[test]
    fn interactive_controls_toggle_overlays_and_rebake_bottleneck() {
        let mut demo = NavMeshCrowd::new();
        let swap_polys = demo.navmesh.poly_count();
        assert!(demo.is_animating());

        demo.apply("scenario", ControlInput::Choice(1));
        assert!(
            demo.navmesh.poly_count() < swap_polys,
            "sealing bottleneck gates removes walkable doorway polygons"
        );

        demo.apply("navmesh", ControlInput::Toggle(false));
        assert!(!demo.scene.graph().world_visible(demo.navmesh_wire_node));

        demo.apply("paths", ControlInput::Toggle(false));
        assert!(!demo.scene.graph().world_visible(demo.paths_node));

        demo.apply("animate", ControlInput::Toggle(false));
        assert!(!demo.is_animating());
    }
}
