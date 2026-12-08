//! # relic-core
//!
//! The GPU-free core of [Relic](https://github.com/protocol-works/relic): a Three.js-style
//! [`Scene`] hierarchy, perspective and orthographic cameras, picking rays, raycasting,
//! [`StandardMaterial`] presets, lights, fog, and procedural 3D geometry primitives — with only
//! [`glam`] as a dependency.
//!
//! * [`Scene`] / [`Group`] / [`Mesh`] — high-level scene container built on [`SceneGraph`].
//! * [`PerspectiveCamera`] / [`OrthographicCamera`] / [`Camera`] — projection & picking rays.
//! * [`BoxGeometry`] / [`SphereGeometry`] / [`PlaneGeometry`] — procedural [`Geometry`] & [`MeshData`].
//! * [`StandardMaterial`] / [`AmbientLight`] / [`DirectionalLight`] / [`Fog`] — PBR-style appearance.
//! * [`Raycaster`] — rays vs. boxes and spheres with tagged, prioritized [`Collider`] sets.
//! * [`color`] and [`math`] — sRGB ↔ linear helpers, easing, and deterministic hashing.
//!
//! ```
//! use relic_core::{
//!     BoxGeometry, Mesh, PerspectiveCamera, Scene, SphereGeometry, StandardMaterial, Transform,
//! };
//! use glam::Vec3;
//!
//! let mut scene = Scene::new().with_background(0x07080b);
//! let group = scene.add_group("pedestal", Transform::from_xyz(0.0, 0.5, 0.0));
//! let _base = scene.add_mesh_to(
//!     group,
//!     Mesh::new(BoxGeometry::new(1.4, 0.4, 1.4), StandardMaterial::obsidian()),
//! );
//! let orb = scene.add_mesh_to(
//!     group,
//!     Mesh::new(SphereGeometry::new(0.75, 32), StandardMaterial::gold())
//!         .with_xyz(0.0, 1.1, 0.0),
//! );
//!
//! let target = scene.world_matrix(orb).transform_point3(Vec3::ZERO);
//! let camera = PerspectiveCamera::new(0.65, 16.0 / 9.0, 0.1, 100.0)
//!     .look_at(Vec3::new(0.0, 2.2, 7.0), target);
//! let ray = camera.screen_ray(640.0, 360.0, 1280.0, 720.0);
//! assert_eq!(scene.pick(&ray).map(|hit| hit.tag), Some(orb));
//! ```

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod camera;
pub mod color;
pub mod geometry;
pub mod material;
pub mod math;
pub mod raycast;
pub mod scene;
pub mod world;

pub use camera::{Camera, OrthographicCamera, PerspectiveCamera, Projection, Ray};
pub use geometry::{
    BoxGeometry, Geometry, MeshData, PlaneGeometry, SphereGeometry, Vertex, box_mesh, plane_mesh,
    sphere_mesh,
};
pub use material::{AmbientLight, DirectionalLight, Fog, Material, StandardMaterial};
pub use raycast::{
    Aabb, AabbHit, Collider, ColliderShape, RayHit, Raycaster, raycast_aabb, raycast_sphere,
};
pub use scene::{NodeId, SceneGraph, SceneNode, Transform};
pub use world::{Group, Mesh, MeshEntry, RibbonCurve, Scene};

/// Re-export of the math library used throughout Relic's public API.
pub use glam;
