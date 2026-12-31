//! Opt-in WebGPU compute simulation and zero-copy rendering (`#[cfg(feature = "compute")]`):
//! [`GpuParticleSystem`] for 1,000,000+ curl-noise / attractor / depth- and rigid-body-colliding
//! particles and [`GpuSpringCloth`] for zero-copy 3D Position-Based Dynamics (PBD) cloth simulation
//! with `32 B` ping-pong compute state, `Rgba32Float` Geometry-Image bicubic subdivision upsampling,
//! analytical vertex-shader tangent normals, and 2D Laplacian out-of-plane anti-kink bending,
//! synchronized with [`relic_physics::PhysicsWorld`] swept rigid bodies and `O(log N)` concave
//! `TriMesh` hierarchies.
//!
//! Both systems require **zero** optional [`wgpu::Features`] (`wgpu::Features::empty()`), relying
//! solely on baseline WebGPU compute (`<= 4` compute storage buffers and **zero** vertex/fragment
//! storage buffers). On downlevel adapters without compute support ([`crate::supports_compute`]
//! returns `false`), [`GpuParticleSystem::try_new`] and [`GpuSpringCloth::try_new`] return `None`
//! without panicking.

mod cloth;
mod cloth_draw;
mod cloth_wgsl;
mod colliders;
pub(crate) mod cull;
mod cull_auto_batch;
mod cull_batch;
pub(crate) mod cull_draw;
mod cull_draw_wgsl;
mod cull_wgsl;
pub mod hiz;
mod particle_draw;
mod particle_probe_light;
mod particles;
mod taa_mask;
mod trimesh_stamp;

#[cfg(test)]
pub(crate) fn cross_backend_wgsl_sources() -> Vec<(&'static str, String)> {
    vec![
        (
            "compute/particles_render",
            particles::PARTICLE_RENDER_WGSL.to_owned(),
        ),
        (
            "compute/particles_render_f16",
            particles::PARTICLE_RENDER_F16_WGSL.to_owned(),
        ),
        (
            "compute/cloth_render_f32",
            cloth_wgsl::cloth_render_wgsl(false),
        ),
        (
            "compute/cloth_render_f16",
            cloth_wgsl::cloth_render_wgsl(true),
        ),
        ("compute/cull_sync", cull_wgsl::CULL_SYNC_WGSL.to_owned()),
        ("compute/cull_pass", cull_wgsl::CULL_PASS_WGSL.to_owned()),
        (
            "compute/cull_compact",
            cull_wgsl::CULL_COMPACT_WGSL.to_owned(),
        ),
    ]
}

use std::num::NonZeroU64;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::mpsc;

use bytemuck::Pod;

use crate::context::RenderError;
#[cfg(test)]
use crate::context::TargetFormats;
use crate::context::supports_compute;

pub use cloth::{ClothParams, ClothPins, GpuClothVertex, GpuSpringCloth};
pub use colliders::{GpuColliderBody, GpuColliderShape, MAX_GPU_COLLIDER_PRIMITIVES};
pub use cull_batch::GpuCullReadback;
pub use hiz::{HIZ_FORMAT, HiZPyramid, MAX_HIZ_MIPS};
pub use particles::{GpuParticleParams, GpuParticleSystem, GpuSimParticle};

pub(super) const UNIFORM_RING_SLOTS: u32 = 512;

pub(super) fn dynamic_uniform_entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
    min_size: usize,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: true,
            min_binding_size: NonZeroU64::new(min_size as u64),
        },
        count: None,
    }
}

pub(super) fn static_uniform_entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
    min_size: usize,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: NonZeroU64::new(min_size as u64),
        },
        count: None,
    }
}

pub(super) fn storage_entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
    read_only: bool,
    min_size: usize,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: NonZeroU64::new(min_size as u64),
        },
        count: None,
    }
}

pub(super) fn uniform_ring_stride(device: &wgpu::Device, struct_size: usize) -> u64 {
    let align = u64::from(device.limits().min_uniform_buffer_offset_alignment.max(256));
    (struct_size as u64).div_ceil(align) * align
}

pub(super) fn next_ring_offset(cursor: &AtomicU32, stride: u64) -> u32 {
    let slot = cursor.fetch_add(1, Ordering::Relaxed) % UNIFORM_RING_SLOTS;
    slot * (stride as u32)
}

pub(crate) fn read_gpu_pod_slice<T: Pod>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    src: &wgpu::Buffer,
    count: usize,
) -> Result<Vec<T>, RenderError> {
    if count == 0 {
        return Ok(Vec::new());
    }
    let byte_len = (count * std::mem::size_of::<T>()) as u64;
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("relic-compute-readback"),
        size: byte_len,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&Default::default());
    enc.copy_buffer_to_buffer(src, 0, &staging, 0, byte_len);
    queue.submit([enc.finish()]);

    let (tx, rx) = mpsc::channel();
    staging.map_async(wgpu::MapMode::Read, .., move |res| {
        #[expect(
            clippy::let_underscore_must_use,
            reason = "receiver outlives poll; send error cannot be acted on inside callback"
        )]
        let _ = tx.send(res);
    });
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .map_err(|e| RenderError::Readback(e.to_string()))?;
    rx.recv()
        .map_err(|e| RenderError::Readback(e.to_string()))?
        .map_err(|e| RenderError::Readback(e.to_string()))?;

    let out = {
        let mapped = staging
            .get_mapped_range(..)
            .map_err(|e| RenderError::Readback(e.to_string()))?;
        bytemuck::cast_slice::<u8, T>(&mapped).to_vec()
    };
    staging.unmap();
    Ok(out)
}

#[cfg(test)]
pub(super) fn curled_basin_height_at(
    r: f32,
    flat_r: f32,
    outer_r: f32,
    floor_y: f32,
    rim_y: f32,
) -> f32 {
    if r <= flat_r {
        floor_y
    } else {
        let t = ((r - flat_r) / (outer_r - flat_r).max(1e-4)).clamp(0.0, 1.0);
        floor_y + (rim_y - floor_y) * t * t
    }
}

#[cfg(test)]
pub(super) fn build_test_curled_basin_mesh(
    flat_r: f32,
    outer_r: f32,
    floor_y: f32,
    rim_y: f32,
    slices: u32,
) -> relic_core::MeshData {
    use relic_core::{MeshData, Vertex};

    let n_slices = slices.clamp(8, 64);
    let rings = [
        0.0,
        flat_r,
        flat_r + (outer_r - flat_r) * 0.35,
        flat_r + (outer_r - flat_r) * 0.70,
        outer_r,
    ];
    let mut vertices = Vec::with_capacity(1 + 4 * n_slices as usize);
    let mut indices = Vec::with_capacity((n_slices * 21) as usize);

    vertices.push(Vertex::new(
        [0.0, floor_y, 0.0],
        [0.0, 1.0, 0.0],
        [0.5, 0.5],
    ));
    for &r in &rings[1..] {
        let y = curled_basin_height_at(r, flat_r, outer_r, floor_y, rim_y);
        for s in 0..n_slices {
            let theta = (s as f32 / n_slices as f32) * std::f32::consts::TAU;
            let (sin_t, cos_t) = theta.sin_cos();
            vertices.push(Vertex::new(
                [r * cos_t, y, r * sin_t],
                [0.0, 1.0, 0.0],
                [0.5, 0.5],
            ));
        }
    }
    for s in 0..n_slices {
        let next = (s + 1) % n_slices;
        indices.extend_from_slice(&[0, 1 + next as u16, 1 + s as u16]);
    }
    for ring_idx in 0..3_u16 {
        let base_in = 1 + ring_idx * (n_slices as u16);
        let base_out = 1 + (ring_idx + 1) * (n_slices as u16);
        for s in 0..(n_slices as u16) {
            let next = (s + 1) % (n_slices as u16);
            let a = base_in + s;
            let b = base_in + next;
            let c = base_out + next;
            let d = base_out + s;
            indices.extend_from_slice(&[a, b, c, a, c, d]);
        }
    }
    MeshData::new(vertices, indices)
}

#[cfg(test)]
mod tests {
    use glam::{Vec2, Vec3};
    use relic_core::PerspectiveCamera;
    use relic_physics::{PhysicsShape, PhysicsWorld, RigidBody};

    use super::cloth::{ClothDrawUniforms, ClothPackUniforms, ClothSimUniforms, GpuClothSimNode};
    use super::colliders::{GpuBvhNode, GpuBvhTri, GpuPrimitiveBank, GpuPrimitiveSlot};
    use super::cull::{CompactUniforms, CullUniforms, GpuLocalInstance, SyncUniforms};
    use super::cull_batch::CullEyeUniforms;
    use super::particles::{ParticleDrawUniforms, ParticleSimUniforms};
    use super::*;
    use crate::OffscreenTarget;

    #[test]
    fn compute_gpu_structs_are_16_byte_aligned_and_downlevel_falls_back_gracefully() {
        assert_eq!(std::mem::size_of::<GpuSimParticle>(), 48);
        assert_eq!(std::mem::size_of::<GpuSimParticle>() % 16, 0);
        assert_eq!(std::mem::size_of::<ParticleSimUniforms>(), 240);
        assert_eq!(std::mem::size_of::<ParticleSimUniforms>() % 16, 0);
        assert_eq!(std::mem::size_of::<ParticleDrawUniforms>(), 112);
        assert_eq!(std::mem::size_of::<ParticleDrawUniforms>() % 16, 0);

        assert_eq!(std::mem::size_of::<GpuClothVertex>(), 64);
        assert_eq!(std::mem::size_of::<GpuClothVertex>() % 16, 0);
        assert_eq!(std::mem::size_of::<GpuClothSimNode>(), 32);
        assert_eq!(std::mem::size_of::<GpuClothSimNode>() % 16, 0);
        assert_eq!(std::mem::size_of::<ClothSimUniforms>(), 128);
        assert_eq!(std::mem::size_of::<ClothSimUniforms>() % 16, 0);
        assert_eq!(std::mem::size_of::<ClothPackUniforms>(), 16);
        assert_eq!(std::mem::size_of::<ClothPackUniforms>() % 16, 0);
        assert_eq!(std::mem::size_of::<ClothDrawUniforms>(), 192);
        assert_eq!(std::mem::size_of::<ClothDrawUniforms>() % 16, 0);

        assert_eq!(std::mem::size_of::<GpuBvhNode>(), 32);
        assert_eq!(std::mem::size_of::<GpuBvhNode>() % 16, 0);
        assert_eq!(std::mem::align_of::<GpuBvhNode>(), 4);
        assert_eq!(std::mem::size_of::<GpuBvhTri>(), 64);
        assert_eq!(std::mem::size_of::<GpuBvhTri>() % 16, 0);
        assert_eq!(std::mem::align_of::<GpuBvhTri>(), 4);
        assert_eq!(std::mem::size_of::<GpuPrimitiveSlot>(), 80);
        assert_eq!(std::mem::size_of::<GpuPrimitiveSlot>() % 16, 0);
        assert_eq!(std::mem::align_of::<GpuPrimitiveSlot>(), 4);
        assert_eq!(
            std::mem::size_of::<GpuPrimitiveBank>(),
            48 + MAX_GPU_COLLIDER_PRIMITIVES * 80
        );
        assert_eq!(std::mem::size_of::<GpuPrimitiveBank>(), 10_288);
        assert_eq!(std::mem::size_of::<GpuPrimitiveBank>() % 16, 0);
        assert!(std::mem::size_of::<GpuPrimitiveBank>() <= 16_384);

        assert_eq!(std::mem::size_of::<GpuLocalInstance>(), 64);
        assert_eq!(std::mem::size_of::<GpuLocalInstance>() % 16, 0);
        assert_eq!(std::mem::size_of::<SyncUniforms>(), 304);
        assert_eq!(std::mem::size_of::<SyncUniforms>() % 16, 0);
        assert_eq!(std::mem::size_of::<CullEyeUniforms>(), 208);
        assert_eq!(std::mem::size_of::<CullEyeUniforms>() % 16, 0);
        assert_eq!(std::mem::size_of::<CullUniforms>(), 448);
        assert_eq!(std::mem::size_of::<CullUniforms>() % 16, 0);
        assert_eq!(std::mem::size_of::<CompactUniforms>(), 16);
        assert_eq!(std::mem::size_of::<CompactUniforms>() % 16, 0);

        // Request an explicit WebGL2-style downlevel device with 0 storage buffers and verify
        // graceful None fallback with zero panics.
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let Ok(adapter) =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
        else {
            return;
        };
        let Ok((downlevel_device, _queue)) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("test-downlevel-no-compute"),
                required_features: wgpu::Features::empty(),
                required_limits:
                    wgpu::Limits::downlevel_webgl2_defaults().using_resolution(adapter.limits()),
                ..Default::default()
            }))
        else {
            return;
        };

        assert!(!supports_compute(&downlevel_device));
        assert!(
            GpuParticleSystem::try_new(
                &downlevel_device,
                TargetFormats::default(),
                1_024,
                GpuParticleParams::default(),
            )
            .is_none()
        );
        assert!(
            GpuSpringCloth::try_new(
                &downlevel_device,
                TargetFormats::default(),
                16,
                16,
                Vec2::new(2.0, 2.0),
                ClothPins::TopEdge,
                ClothParams::default(),
            )
            .is_none()
        );
        assert!(HiZPyramid::try_new(&downlevel_device).is_none());
        assert!(cull::GpuInstanceCuller::try_new(&downlevel_device).is_none());

        // Request an explicit `wgpu::Limits::downlevel_defaults()` device (4 storage buffers/stage,
        // 0 storage buffers in VERTEX/FRAGMENT when strictly limited, 16 KiB max uniform buffer
        // binding) and verify both compute systems + Geometry-Image bicubic rendering execute cleanly.
        if let Ok((dl4_device, dl4_queue)) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("test-downlevel-4-storage-buffers"),
                required_features: wgpu::Features::empty(),
                required_limits:
                    wgpu::Limits::downlevel_defaults().using_resolution(adapter.limits()),
                ..Default::default()
            }))
        {
            assert_eq!(dl4_device.limits().max_storage_buffers_per_shader_stage, 4);
            assert!(supports_compute(&dl4_device));
            let err_scope = dl4_device.push_error_scope(wgpu::ErrorFilter::Validation);
            let formats = TargetFormats::default();
            let target = OffscreenTarget::new(&dl4_device, 64, 64, formats);
            let cam = PerspectiveCamera::new(0.8, 1.0, 0.1, 30.0)
                .look_at(Vec3::new(0.0, 0.0, 3.5), Vec3::ZERO);
            let mut world = PhysicsWorld::new();
            world.add_body(RigidBody::fixed(PhysicsShape::sphere(0.4)));
            let mut ps =
                GpuParticleSystem::try_new(&dl4_device, formats, 512, GpuParticleParams::default())
                    .expect("GpuParticleSystem fits 4-storage-buffer downlevel limits");
            let mut cl = GpuSpringCloth::try_new(
                &dl4_device,
                formats,
                16,
                16,
                Vec2::new(1.5, 1.5),
                ClothPins::TopEdge,
                ClothParams::default(),
            )
            .expect("GpuSpringCloth fits 4-storage-buffer downlevel limits");
            ps.sync_physics_world(&dl4_device, &dl4_queue, &world);
            cl.sync_physics_world(&dl4_device, &dl4_queue, &world);
            let mut enc = dl4_device.create_command_encoder(&Default::default());
            ps.step(&dl4_queue, &mut enc, 1.0 / 60.0, 0.0, None);
            cl.step(&dl4_queue, &mut enc, 1.0 / 60.0, 0.0);
            {
                let mut rpass = target.begin(&mut enc, wgpu::Color::BLACK);
                cl.draw(&dl4_queue, &mut rpass, &cam);
                ps.draw(&dl4_queue, &mut rpass, &cam);
            }
            dl4_queue.submit([enc.finish()]);
            let err = pollster::block_on(err_scope.pop());
            assert!(
                err.is_none(),
                "unexpected validation error on downlevel compute device: {err:?}"
            );
        }
    }
}
