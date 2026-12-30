//! Deterministic 3D walkable [`NavMesh`] baking, A* + Simple Stupid Funnel Algorithm (SSFA)
//! pathfinding ([`NavPath`]), straight-line surface raycasting ([`NavRayHit`]), and Reciprocal
//! Velocity Obstacles (RVO2 / ORCA) multi-agent local crowd avoidance ([`CrowdSimulator`]).
//!
//! Everything in this module is 100% GPU-free, deterministic, and driven by explicit `dt` steps
//! without clocks or global random state.
//!
//! ```
//! use glam::Vec3;
//! use relic_physics::nav::{
//!     CrowdAgentConfig, CrowdSimulator, NavMeshBuilder, NavMeshConfig,
//! };
//!
//! let tris = [
//!     [Vec3::new(-5.0, 0.0, 5.0), Vec3::new(5.0, 0.0, 5.0), Vec3::new(5.0, 0.0, -5.0)],
//!     [Vec3::new(-5.0, 0.0, 5.0), Vec3::new(5.0, 0.0, -5.0), Vec3::new(-5.0, 0.0, -5.0)],
//! ];
//! let navmesh = NavMeshBuilder::with_config(NavMeshConfig::default())
//!     .with_triangles(&tris)
//!     .build();
//!
//! let path = navmesh
//!     .find_path(Vec3::new(-4.0, 0.0, 4.0), Vec3::new(4.0, 0.0, -4.0))
//!     .expect("reachable");
//! assert_eq!(path.waypoints.len(), 2);
//!
//! let mut crowd = CrowdSimulator::new();
//! let a = crowd.add_agent(Vec3::new(-3.0, 0.0, 0.0), CrowdAgentConfig::default());
//! let b = crowd.add_agent(Vec3::new(3.0, 0.0, 0.0), CrowdAgentConfig::default());
//! crowd.set_agent_target(a, Vec3::new(3.0, 0.0, 0.0));
//! crowd.set_agent_target(b, Vec3::new(-3.0, 0.0, 0.0));
//! for _ in 0..240 {
//!     crowd.step(1.0 / 60.0);
//! }
//! assert!(crowd.agent(a).expect("a").has_reached_goal());
//! assert!(crowd.agent(b).expect("b").has_reached_goal());
//! ```

mod bake;
mod crowd;
mod funnel;
mod mesh;
mod orca;
mod path;
mod spatial;

#[cfg(test)]
mod tests;

pub use bake::NavMeshBuilder;
pub use crowd::{
    CrowdAgent, CrowdAgentConfig, CrowdAgentId, CrowdAgentState, CrowdObstacleSegment,
    CrowdSimulator,
};
pub use mesh::{
    NavMesh, NavMeshConfig, NavNearestPoint, NavPoly, NavPolyId, NavRayHit, OffMeshLink,
    OffMeshLinkId,
};
pub use path::{NavPath, NavWaypointKind};
