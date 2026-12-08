//! # Relic
//!
//! A small, portable, Three.js-style embeddable 3D engine for Rust built on [`wgpu`] and [`glam`].
//!
//! Relic gives you the pieces 3D viewports, UI compositors, editors, and interactive scenes
//! actually need — a hierarchical [`Scene`](core::Scene), [`PerspectiveCamera`](core::PerspectiveCamera)
//! and [`OrthographicCamera`](core::OrthographicCamera), [`BoxGeometry`](core::BoxGeometry) /
//! [`SphereGeometry`](core::SphereGeometry) / [`PlaneGeometry`](core::PlaneGeometry), PBR-style
//! [`StandardMaterial`](core::StandardMaterial) presets, [`Raycaster`](core::Raycaster) picking,
//! hardware-instanced [`Renderer`](render::Renderer), MSAA [`OffscreenTarget`](render::OffscreenTarget)
//! with [`BlitPass`](render::BlitPass) compositing, and deterministic damped springs — without an
//! ECS, an asset pipeline, or a mandatory window loop.
//!
//! | Module | Crate | GPU? |
//! |--------|-------|------|
//! | [`core`] | `relic-core` — `Scene`, `Mesh`, `Geometry`, `StandardMaterial`, cameras, `Raycaster` | no |
//! | [`physics`] | `relic-physics` — 1D/3D damped springs and `SpringCamera` | no |
//! | [`render`] | `relic-render` — `Renderer`, `EmbeddedViewport`, `InstancedMeshPass`, `RibbonPass`, `OffscreenTarget`, `BlitPass` | yes |
//!
//! Most programs only need the [`prelude`]:
//!
//! ```
//! use relic::prelude::*;
//!
//! let mut scene = Scene::new().with_background(0x07080b);
//! let group = scene.add_group("pedestal", Transform::from_xyz(0.0, 0.4, -4.0));
//! let orb = scene.add_mesh_to(
//!     group,
//!     Mesh::new(SphereGeometry::new(0.6, 32), StandardMaterial::gold())
//!         .with_xyz(1.2, 0.8, 0.0),
//! );
//!
//! let center = scene.world_position(orb);
//! let camera = PerspectiveCamera::new(0.7, 16.0 / 9.0, 0.05, 100.0)
//!     .look_at(Vec3::new(0.0, 1.8, 2.0), center);
//! assert_eq!(
//!     scene.pick_screen(&camera, 640.0, 360.0, 1280.0, 720.0).map(|h| h.tag),
//!     Some(orb),
//! );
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
    pub use relic_core::color::{hex_rgb, linear_to_srgb, mix_rgb, shade_rgb, srgb_to_linear};
    pub use relic_core::glam::{Mat4, Quat, Vec2, Vec3};
    pub use relic_core::{
        Aabb, AabbHit, AmbientLight, BoxGeometry, Camera, Collider, ColliderShape,
        DirectionalLight, Fog, Geometry, Group, Material, Mesh, MeshData, MeshEntry, NodeId,
        OrthographicCamera, PerspectiveCamera, PlaneGeometry, Projection, Ray, RayHit, Raycaster,
        RibbonCurve, Scene, SceneGraph, SceneNode, SphereGeometry, StandardMaterial, Transform,
        Vertex, box_mesh, plane_mesh, raycast_aabb, raycast_sphere, sphere_mesh,
    };
    pub use relic_physics::{SpringCamera, SpringValue, SpringVec3};
    pub use relic_render::wgpu;
    pub use relic_render::{
        BlitPass, BlitSource, CameraBinding, EmbeddedViewport, GpuContext, InstanceData,
        InstancedMeshPass, Lighting, OffscreenTarget, RenderError, Renderer, RibbonPass,
        RibbonVertex, SceneRenderer, SceneUniforms, TargetFormats, push_polyline_ribbon,
        push_ribbon,
    };
}
