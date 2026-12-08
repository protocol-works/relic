//! End-to-end GPU smoke test: high-level Three.js-style `Scene` + `Renderer`, low-level
//! `InstancedMeshPass` + `RibbonPass`, MSAA `OffscreenTarget`, `BlitPass`, and readback.
//!
//! Skips (passes) when no GPU adapter is available, e.g. on CI runners or in sandboxes.

use relic_core::glam::Vec3;
use relic_core::{
    AmbientLight, BoxGeometry, DirectionalLight, Fog, Mesh, PerspectiveCamera, PlaneGeometry,
    RibbonCurve, Scene, SphereGeometry, StandardMaterial, Transform, box_mesh,
};
use relic_render::{BlitPass, GpuContext, OffscreenTarget, Renderer, TargetFormats, wgpu};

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
fn scene_renderer_and_blit_render_and_read_back() {
    let Some(gpu) = gpu() else { return };
    let (w, h) = (160, 96);
    for samples in [1, 4] {
        let formats = TargetFormats {
            samples,
            ..TargetFormats::default()
        };
        let target = OffscreenTarget::new(&gpu.device, w, h, formats);
        let mut renderer = Renderer::new(&gpu.device, formats);

        let mut scene = Scene::new()
            .with_background(0x000000)
            .with_ambient_light(AmbientLight::new(0xffffff, 0.4))
            .with_directional_light(DirectionalLight::new(Vec3::new(-0.4, 0.8, 0.6), 1.2))
            .with_fog(Fog::new(0x000000, 18.0, 48.0));

        scene.add_mesh(Mesh::new(
            PlaneGeometry::new(10.0, 10.0),
            StandardMaterial::obsidian(),
        ));
        let group = scene.add_group("gallery", Transform::from_xyz(0.0, 0.5, 0.0));
        scene.add_mesh_to(
            group,
            Mesh::new(SphereGeometry::new(0.65, 32), StandardMaterial::gold())
                .with_xyz(-1.2, 0.4, 0.0),
        );
        scene.add_mesh_to(
            group,
            Mesh::new(BoxGeometry::new(0.9, 1.1, 0.9), StandardMaterial::copper())
                .with_xyz(0.2, 0.2, 0.0),
        );
        scene.add_mesh_to(
            group,
            Mesh::new(
                relic_core::Geometry::custom(box_mesh(Vec3::splat(0.7))),
                StandardMaterial::amber_core(),
            )
            .with_xyz(1.5, 0.2, 0.0),
        );
        scene.add_ribbon(RibbonCurve::bezier(
            Vec3::new(-1.5, 1.4, 0.0),
            Vec3::new(0.0, 2.2, -0.5),
            Vec3::new(1.5, 1.4, 0.0),
            0.09,
            [1.0, 0.8, 0.35],
            0.85,
            20,
        ));

        let camera = PerspectiveCamera::new(0.75, target.aspect(), 0.1, 60.0)
            .look_at(Vec3::new(0.0, 2.6, 5.8), Vec3::new(0.0, 0.8, 0.0));

        renderer.render(&gpu.device, &gpu.queue, &scene, &camera, &target);

        let rgba = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");
        assert_eq!(rgba.len(), (w * h * 4) as usize);
        let lit = lit_pixels(&rgba, [0, 0, 0]);
        assert!(
            lit > (w * h / 8) as usize,
            "expected a visibly rendered scene at {samples}x MSAA, got {lit} lit pixels"
        );

        // Verify BlitPass composites the resolved view cleanly into a 1x destination target.
        let dst = OffscreenTarget::new(
            &gpu.device,
            w,
            h,
            TargetFormats {
                samples: 1,
                ..TargetFormats::default()
            },
        );
        let mut blit = BlitPass::new(&gpu.device);
        blit.prepare(&gpu.device, dst.formats().color);
        let src = blit.bind(&gpu.device, target.resolve_view());
        let mut blit_enc = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = blit_enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("blit-test-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: dst.resolve_view(),
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            assert!(blit.draw(
                &gpu.queue,
                &mut pass,
                &src,
                [0.0, 0.0, w as f32, h as f32],
                [w as f32, h as f32],
                dst.formats().color,
                false,
            ));
        }
        gpu.queue.submit([blit_enc.finish()]);
        let blitted = dst
            .read_rgba(&gpu.device, &gpu.queue)
            .expect("blit readback");
        assert!(lit_pixels(&blitted, [0, 0, 0]) > (w * h / 8) as usize);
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
