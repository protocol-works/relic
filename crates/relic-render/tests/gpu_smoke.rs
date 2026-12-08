//! End-to-end GPU smoke test: every pass renders into an MSAA target and reads back.
//!
//! Skips (passes) when no GPU adapter is available, e.g. on CI runners or in sandboxes.

use relic_core::color::{hex_rgb, srgb_to_linear};
use relic_core::glam::{Mat4, Quat, Vec3};
use relic_core::{Camera, GridOrigin, VoxelGrid};
use relic_render::{
    CameraBinding, FloorStyle, GlassOrbPass, GpuContext, GroundRing, InstancedVoxelPass,
    OffscreenTarget, RingKind, SceneUniforms, SphereInstance, StudioFloorPass, TargetFormats,
    TubeCurvePass, VoxelInstance, VoxelLighting, append_grid_instances, push_ribbon, wgpu,
};

fn gpu() -> Option<GpuContext> {
    match GpuContext::headless() {
        Ok(gpu) => Some(gpu),
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            None
        }
    }
}

fn lit_pixels(rgba: &[u8], bg: [u8; 3]) -> usize {
    rgba.as_chunks::<4>()
        .0
        .iter()
        .filter(|p| (0..3).any(|c| p[c].abs_diff(bg[c]) > 6))
        .count()
}

#[test]
fn all_passes_render_and_read_back() {
    let Some(gpu) = gpu() else { return };
    let (w, h) = (160, 96);
    for samples in [1, 4] {
        let formats = TargetFormats {
            samples,
            ..TargetFormats::default()
        };
        let target = OffscreenTarget::new(&gpu.device, w, h, formats);
        let camera_binding = CameraBinding::new(&gpu.device);
        let floor = StudioFloorPass::new(&gpu.device, &camera_binding, formats);
        let mut voxels = InstancedVoxelPass::new(&gpu.device, formats, 512);
        let mut orbs = GlassOrbPass::new(&gpu.device, &camera_binding, formats, 8, 8);
        let mut ribbons = TubeCurvePass::new(&gpu.device, &camera_binding, formats, 256);

        let camera = Camera::perspective(
            Vec3::new(3.0, 3.0, 6.0),
            Vec3::new(0.0, 0.6, 0.0),
            Vec3::Y,
            0.8,
            target.aspect(),
            0.1,
            60.0,
        );
        let mut grid = VoxelGrid::new();
        for z in 0..4 {
            grid.set([7, 7, z], Some(z % 2));
        }
        let mut instances = vec![
            VoxelInstance::cube(
                Vec3::new(-1.5, 0.5, 0.0),
                1.0,
                Quat::IDENTITY,
                [0.8, 0.4, 0.1],
            )
            .emissive(),
        ];
        append_grid_instances(
            &mut instances,
            &grid,
            Mat4::from_scale(Vec3::splat(0.3)),
            GridOrigin::CENTERED,
            1.0,
            &[
                srgb_to_linear(hex_rgb(0xb78a48)),
                srgb_to_linear(hex_rgb(0xd9d4c7)),
            ],
            0.05,
        );
        assert_eq!(instances.len(), 5);
        assert_eq!(
            voxels.upload(&gpu.queue, &camera, &VoxelLighting::default(), &instances),
            5
        );

        camera_binding.write(&gpu.queue, &SceneUniforms::new(&camera, [0.0; 3], 0.0));
        floor.upload(
            &gpu.queue,
            &FloorStyle::default(),
            &[GroundRing::new(
                0.0,
                0.0,
                0.8,
                RingKind::Home,
                [0.5, 0.4, 0.2],
            )],
        );
        orbs.upload(
            &gpu.queue,
            &[SphereInstance::dot(
                Vec3::new(1.5, 1.0, 0.0),
                0.1,
                [0.2, 0.8, 0.7],
                1.0,
            )],
            &[SphereInstance::orb(
                Vec3::new(1.5, 1.0, 0.0),
                0.5,
                [0.2, 0.6, 0.6],
            )],
        );
        let mut verts = Vec::new();
        push_ribbon(
            &mut verts,
            Vec3::new(-1.5, 1.0, 0.0),
            Vec3::new(0.0, 2.0, 0.0),
            Vec3::new(1.5, 1.0, 0.0),
            0.1,
            [1.0, 0.8, 0.4, 0.9],
            16,
            camera.eye,
        );
        assert_eq!(ribbons.upload(&gpu.queue, &verts), 96);

        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = target.begin(&mut encoder, wgpu::Color::BLACK);
            floor.draw(&mut pass);
            voxels.draw(&mut pass);
            orbs.draw_dots(&mut pass, &camera_binding);
            ribbons.draw(&mut pass, &camera_binding);
            orbs.draw_glass(&mut pass, &camera_binding);
        }
        gpu.queue.submit([encoder.finish()]);

        let rgba = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");
        assert_eq!(rgba.len(), (w * h * 4) as usize);
        let lit = lit_pixels(&rgba, [0, 0, 0]);
        assert!(
            lit > (w * h / 10) as usize,
            "expected a visibly rendered scene at {samples}x MSAA, got {lit} lit pixels"
        );
        // The emissive cube's center must be its exact color (unlit, unfogged by distance here).
        let [cx, cy] = camera
            .project_to_screen(Vec3::new(-1.5, 0.5, 0.5), w as f32, h as f32)
            .expect("cube projects");
        let i = ((cy as u32 * w + cx as u32) * 4) as usize;
        assert!(
            rgba[i] > rgba[i + 2],
            "emissive orange face expected, got {:?}",
            &rgba[i..i + 4]
        );
    }
}

#[test]
fn readback_rejects_unsupported_formats() {
    let Some(gpu) = gpu() else { return };
    let target = OffscreenTarget::new(
        &gpu.device,
        8,
        8,
        TargetFormats {
            color: wgpu::TextureFormat::Rgba16Float,
            samples: 1,
            ..TargetFormats::default()
        },
    );
    assert!(matches!(
        target.read_rgba(&gpu.device, &gpu.queue),
        Err(relic_render::RenderError::UnsupportedFormat(_))
    ));
}
