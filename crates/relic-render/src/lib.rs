//! # relic-render
//!
//! Portable [`wgpu`] passes for [Relic](https://github.com/protocol-works/relic) scenes.
//! Every pass requires only [`wgpu::Features::empty()`], uses plain uniform buffers, and
//! renders into `Depth32Float` with optional 4× MSAA — the same code runs on Metal, Vulkan,
//! DX12, and WebGPU.
//!
//! | Pass | Draws |
//! |------|-------|
//! | [`InstancedVoxelPass`] | lit, fogged, instanced boxes ([`VoxelInstance`]) |
//! | [`StudioFloorPass`] | an analytic floor with light pools, rings, and a membrane contour |
//! | [`TubeCurvePass`] | glowing camera-facing ribbons ([`push_ribbon`]) |
//! | [`GlassOrbPass`] | Fresnel glass orbs and luminous dots ([`SphereInstance`]) |
//! | [`BlitPass`] | an offscreen texture into any rectangle of another target |
//!
//! [`OffscreenTarget`] owns color/depth (+MSAA) attachments and can read pixels back;
//! [`GpuContext::headless`] creates a device without a window.
//!
//! ```no_run
//! use relic_core::{Camera, glam::{Quat, Vec3}};
//! use relic_render::{GpuContext, InstancedVoxelPass, OffscreenTarget, TargetFormats,
//!     VoxelInstance, VoxelLighting};
//!
//! # fn main() -> Result<(), relic_render::RenderError> {
//! let gpu = GpuContext::headless()?;
//! let target = OffscreenTarget::new(&gpu.device, 640, 360, TargetFormats::default());
//! let mut voxels = InstancedVoxelPass::new(&gpu.device, target.formats(), 1024);
//!
//! let camera = Camera::perspective(Vec3::new(2.0, 2.0, 3.0), Vec3::ZERO, Vec3::Y,
//!     0.8, target.aspect(), 0.1, 50.0);
//! let cube = VoxelInstance::cube(Vec3::ZERO, 1.0, Quat::IDENTITY, [0.8, 0.5, 0.2]);
//! voxels.upload(&gpu.queue, &camera, &VoxelLighting::default(), &[cube]);
//!
//! let mut encoder = gpu.device.create_command_encoder(&Default::default());
//! {
//!     let mut pass = target.begin(&mut encoder, wgpu::Color::BLACK);
//!     voxels.draw(&mut pass);
//! }
//! gpu.queue.submit([encoder.finish()]);
//! let rgba = target.read_rgba(&gpu.device, &gpu.queue)?;
//! assert_eq!(rgba.len(), 640 * 360 * 4);
//! # Ok(())
//! # }
//! ```

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod blit;
pub mod context;
pub mod floor;
pub mod mesh;
pub mod orbs;
pub mod target;
pub mod tubes;
pub mod voxel;

pub use blit::{BlitPass, BlitSource};
pub use context::{
    CameraBinding, DEFAULT_COLOR_FORMAT, DEFAULT_SAMPLES, DEPTH_FORMAT, GpuContext, RenderError,
    SceneUniforms, TargetFormats,
};
pub use floor::{FloorStyle, GroundRing, MAX_GROUND_RINGS, RingKind, StudioFloorPass};
pub use orbs::{GlassOrbPass, SphereInstance, sort_back_to_front};
pub use target::OffscreenTarget;
pub use tubes::{ArcVertex, TubeCurvePass, push_ribbon};
pub use voxel::{InstancedVoxelPass, VoxelInstance, VoxelLighting, append_grid_instances};

/// Re-export of the `wgpu` version Relic is built against.
pub use wgpu;
