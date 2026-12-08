//! # Relic
//!
//! A small, portable 3D voxel engine built on [`wgpu`] and
//! [`glam`]. Relic gives you the pieces most 3D UIs and toys actually need —
//! a scene graph, cameras, raycasting, an editable `16³` voxel grid, instanced voxel and
//! glass-orb rendering, and deterministic spring/scatter physics — without an ECS, an asset
//! pipeline, or a window system.
//!
//! This facade re-exports the three member crates:
//!
//! | Module | Crate | GPU? |
//! |--------|-------|------|
//! | [`core`] | `relic-core` — scene graph, cameras, rays, raycasters, voxel grid | no |
//! | [`physics`] | `relic-physics` — springs, spring camera, voxel scatter/regrowth | no |
//! | [`render`] | `relic-render` — wgpu passes, offscreen MSAA targets, blit, readback | yes |
//!
//! Most programs only need the [`prelude`]:
//!
//! ```
//! use relic::prelude::*;
//!
//! // Build a scene graph and place a voxel figure on a turntable.
//! let mut scene = SceneGraph::new();
//! let table = scene.add_root("turntable", Transform::from_xyz(0.0, 0.0, -4.0));
//! let figure = scene.add_child(table, "figure", Transform::IDENTITY.with_uniform_scale(0.1));
//!
//! let mut grid = VoxelGrid::new();
//! grid.set([8, 8, 0], Some(1));
//!
//! // Pick it through the center of a 1280×720 viewport.
//! let target = scene.world_matrix(figure)
//!     .transform_point3(GridOrigin::CENTERED.voxel_position([8, 8, 0], 1.0));
//! let camera = Camera::perspective(Vec3::new(0.0, 1.0, 0.0), target, Vec3::Y,
//!     0.9, 16.0 / 9.0, 0.05, 100.0);
//! let ray = camera.screen_ray(640.0, 360.0, 1280.0, 720.0);
//! let hit = grid.hit(&ray, scene.world_matrix(figure), GridOrigin::CENTERED, 1.0);
//! assert_eq!(hit.and_then(|h| h.voxel), Some([8, 8, 0]));
//! ```

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub use relic_core as core;
pub use relic_physics as physics;
pub use relic_render as render;

pub use relic_core::glam;
pub use relic_render::wgpu;

/// The most commonly used Relic types in one import.
pub mod prelude {
    pub use relic_core::color::{hex_rgb, linear_to_srgb, mix_rgb, srgb_to_linear};
    pub use relic_core::glam::{Mat4, Quat, Vec2, Vec3};
    pub use relic_core::{
        Aabb, Camera, Collider, EditOutcome, GridOrigin, NodeId, Projection, Ray, RayHit,
        Raycaster, SceneGraph, SliceAxis, Transform, Voxel, VoxelGrid, VoxelHit, VoxelTool,
    };
    pub use relic_physics::{
        CubePose, CubeState, Recovery, ScatterConfig, SpringCamera, SpringValue, VoxelScatterSim,
    };
    pub use relic_render::wgpu;
    pub use relic_render::{
        CameraBinding, FloorStyle, GlassOrbPass, GpuContext, GroundRing, InstancedVoxelPass,
        OffscreenTarget, RenderError, RingKind, SceneUniforms, SphereInstance, StudioFloorPass,
        TargetFormats, TubeCurvePass, VoxelInstance, VoxelLighting, append_grid_instances,
        push_ribbon, sort_back_to_front,
    };
}
