//! Regression tests for [`Renderer`]'s [`wgpu::util::StagingBelt`] dynamic upload lifecycle:
//! multi-frame finish/recall stability, offscreen views (mirrors / render targets), multi-viewport
//! [`ViewportPool`] encoding, target resizing, custom chunk sizes, and standalone `prepare`+`draw`.

use relic_core::{
    BoxGeometry, Camera, Mesh, PerspectiveCamera, PointLight, RenderTarget, Scene, SphereGeometry,
    StandardMaterial, Transform, glam::Vec3,
};
use relic_render::{
    DEFAULT_STAGING_BELT_CHUNK_SIZE, EffectComposer, EmbeddedViewport, GpuContext, OffscreenTarget,
    PostProcessConfig, Renderer, TargetFormats, ViewportPool,
};

fn build_dynamic_scene(frame: u32) -> (Scene, Camera) {
    let mut scene = Scene::new().with_background(0x10141c);
    let angle = frame as f32 * 0.25;
    for i in 0..8 {
        let x = (i as f32 - 3.5) * 1.1;
        let y = (angle + i as f32 * 0.4).sin() * 0.35;
        let mat = if i % 2 == 0 {
            StandardMaterial::gold()
        } else {
            StandardMaterial::obsidian()
        };
        let geom = if i % 2 == 0 {
            SphereGeometry::new(0.4, 24)
        } else {
            BoxGeometry::new(0.7, 0.7, 0.7)
        };
        scene.add_mesh(Mesh::new(geom, mat).with_xyz(x, y, 0.0));
    }
    scene.add_point_light(PointLight::new(
        Vec3::new(angle.cos() * 3.0, 2.5, 2.5),
        0xffe6bf,
        4.0,
        12.0,
    ));
    let camera = *PerspectiveCamera::new(0.75, 16.0 / 9.0, 0.1, 60.0)
        .look_at(Vec3::new(0.0, 1.8, 6.5), Vec3::ZERO);
    (scene, camera)
}

#[test]
fn staging_belt_multi_frame_render_and_composer_finish_recall_stability() {
    let Ok(gpu) = GpuContext::headless() else {
        return;
    };
    let formats = TargetFormats::default();
    let target = OffscreenTarget::new(&gpu.device, 128, 72, formats);
    let mut renderer = Renderer::new(&gpu.device, target.formats());
    assert_eq!(
        renderer.staging_belt_chunk_size(),
        DEFAULT_STAGING_BELT_CHUNK_SIZE
    );
    // Exercise custom chunk sizing (clamped/aligned) and verify multi-frame reuse without panics.
    renderer.set_staging_belt_chunk_size(64 * 1024);
    assert_eq!(renderer.staging_belt_chunk_size(), 64 * 1024);

    let mut composer = EffectComposer::with_config(
        &gpu.device,
        target.width(),
        target.height(),
        target.formats().samples,
        PostProcessConfig::default(),
    );

    for frame in 0..12 {
        let (scene, camera) = build_dynamic_scene(frame);
        if frame % 2 == 0 {
            renderer.render(&gpu.device, &gpu.queue, &scene, &camera, &target);
        } else {
            renderer.render_with_composer(
                &mut composer,
                &gpu.device,
                &gpu.queue,
                &scene,
                &camera,
                &target,
            );
        }
    }
    renderer.recall_staging_belt();

    let rgba = target
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("read_rgba after multi-frame StagingBelt renders");
    assert_eq!(rgba.len(), (128 * 72 * 4) as usize);
    assert!(
        rgba.as_chunks::<4>()
            .0
            .iter()
            .any(|px| px[0] > 0 || px[1] > 0 || px[2] > 0),
        "expected non-black rendered output after multi-frame StagingBelt uploads"
    );
}

#[test]
fn staging_belt_multi_viewport_offscreen_and_resize_stability() {
    let Ok(gpu) = GpuContext::headless() else {
        return;
    };
    let formats = TargetFormats::default();
    let mut pool = ViewportPool::with_formats(formats);
    pool.set_default_post_processing(Some(PostProcessConfig::default()));

    let sizes = [(96, 64), (160, 90), (64, 64), (128, 72)];
    for (idx, &(w, h)) in sizes.iter().enumerate() {
        let (mut scene, camera) = build_dynamic_scene(idx as u32);
        // Include a live offscreen RenderTarget view so offscreen `draw_view` + main view
        // StagingBelt finish/recall paths are exercised together in the same frame.
        let rt = scene.add_render_target(RenderTarget::new(64, 64, camera));
        let screen_mat =
            StandardMaterial::new([1.0, 1.0, 1.0], 0.0, 0.5).with_albedo_map(rt.texture());
        scene.add_mesh(
            Mesh::new(BoxGeometry::new(1.2, 0.8, 0.1), screen_mat)
                .with_transform(Transform::from_xyz(0.0, 1.0, -2.0)),
        );

        pool.begin_frame();
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("staging-belt-multi-viewport-test"),
            });
        // Encode two distinct viewport slots into the same frame CommandEncoder.
        pool.encode_slot(
            1,
            &gpu.device,
            &gpu.queue,
            &mut encoder,
            &scene,
            &camera,
            (w, h),
            formats.color,
        );
        pool.encode_slot(
            2,
            &gpu.device,
            &gpu.queue,
            &mut encoder,
            &scene,
            &camera,
            (w / 2, h / 2),
            formats.color,
        );
        gpu.queue.submit([encoder.finish()]);
        gpu.device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll multi-viewport submission");
    }
    assert_eq!(pool.slot_count(), 2);
}

#[test]
fn staging_belt_standalone_prepare_and_encode_into_interleaved() {
    let Ok(gpu) = GpuContext::headless() else {
        return;
    };
    let formats = TargetFormats::default();
    let target = OffscreenTarget::new(&gpu.device, 96, 54, formats);
    let mut renderer = Renderer::new(&gpu.device, target.formats());

    for frame in 0..6 {
        let (scene, camera) = build_dynamic_scene(frame);
        // Standalone `prepare` (Queue fallback, no encoder) interleaved with `encode_into` (Belt).
        renderer.prepare(&gpu.device, &gpu.queue, &scene, &camera);
        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("staging-belt-interleaved"),
            });
        renderer.encode_into(&gpu.device, &gpu.queue, &mut enc, &scene, &camera, &target);
        gpu.queue.submit([enc.finish()]);
        gpu.device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll multi-viewport submission");
    }
}

#[test]
fn embedded_viewport_postfx_toggle_on_off_on_finishes_staging_belt() {
    let Ok(gpu) = GpuContext::headless() else {
        return;
    };
    let formats = TargetFormats::default();
    let mut viewport = EmbeddedViewport::with_formats(&gpu.device, formats);
    let modes = [
        Some(PostProcessConfig::default()),
        None,
        None,
        Some(PostProcessConfig::default()),
        None,
    ];

    for (frame, post_cfg) in modes.into_iter().enumerate() {
        viewport.set_post_processing(post_cfg);
        let (scene, camera) = build_dynamic_scene(frame as u32);
        let scope = gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("embedded-viewport-postfx-toggle"),
            });
        viewport.encode_frame(
            &gpu.device,
            &gpu.queue,
            &mut encoder,
            &scene,
            &camera,
            128,
            72,
            formats.color,
        );
        gpu.queue.submit([encoder.finish()]);
        gpu.device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll embedded viewport submission");
        let err = pollster::block_on(scope.pop());
        assert!(
            err.is_none(),
            "frame {frame} (postfx={}) triggered validation error: {err:?}",
            post_cfg.is_some()
        );
    }
}
