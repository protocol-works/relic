//! # relic-core
//!
//! The GPU-free heart of [Relic](https://github.com/protocol-works/relic): everything you
//! need to place, pick, and edit things in 3D, with only [`glam`] as a dependency.
//!
//! * [`SceneGraph`] / [`Transform`] — arena-backed parent → child transforms.
//! * [`Camera`] / [`Ray`] — perspective and orthographic cameras, projection, picking rays.
//! * [`raycast`] — rays vs. boxes, spheres, voxel grids, and tagged [`Raycaster`] sets.
//! * [`VoxelGrid`] — the canonical `16³` voxel grid with a compact hex codec, slicing,
//!   mirroring, and `Add` / `Paint` / `Erase` editing.
//! * [`color`] and [`math`] — small sRGB and easing helpers.
//!
//! ```
//! use relic_core::{Camera, GridOrigin, VoxelGrid, VoxelTool, SliceAxis};
//! use glam::{Mat4, Vec3};
//!
//! let mut grid = VoxelGrid::new();
//! grid.set([7, 7, 0], Some(2));
//!
//! // Aim the camera at the center of cell [7, 7, 0] and click the middle of the viewport.
//! let target = GridOrigin::CENTERED.voxel_position([7, 7, 0], 1.0);
//! let camera = Camera::perspective(Vec3::new(0.0, 12.0, 24.0), target,
//!     Vec3::Y, 0.8, 16.0 / 9.0, 0.1, 100.0);
//! let ray = camera.screen_ray(640.0, 360.0, 1280.0, 720.0);
//! let edit = grid.apply_ray_edit(&ray, Mat4::IDENTITY, GridOrigin::CENTERED, 1.0,
//!     VoxelTool::Add, 3, false, SliceAxis::Front);
//! assert!(edit.is_some_and(|e| e.changed));
//! assert_eq!(grid.len(), 2);
//! assert_eq!(VoxelGrid::decode_hex(&grid.encode_hex()), Ok(grid));
//! ```

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod camera;
pub mod color;
pub mod math;
pub mod raycast;
pub mod scene;
pub mod voxel;

pub use camera::{Camera, Projection, Ray};
pub use raycast::{
    Aabb, AabbHit, Collider, ColliderShape, RayHit, Raycaster, VoxelHit, pick_cube, raycast_aabb,
    raycast_grid_floor, raycast_sphere, raycast_voxel_grid,
};
pub use scene::{NodeId, SceneGraph, SceneNode, Transform};
pub use voxel::{
    EditOutcome, GRID_CELLS, GRID_EDGE, GridFrame, GridOrigin, HexError, MAX_TONE, SliceAxis,
    Voxel, VoxelGrid, VoxelTool,
};

/// Re-export of the math library used throughout Relic's public API.
pub use glam;
