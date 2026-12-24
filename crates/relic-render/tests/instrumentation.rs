//! Integration tests for opt-in fine-grained GPU timings (`GpuTimingDetail`), zero-alloc CPU
//! frame-phase timings (`CpuFrameTimings`), and `bench_engine --json` round-trip output.

#![forbid(unsafe_code)]

use relic_core::{
    BoxGeometry, DirectionalLight, Mesh, PerspectiveCamera, Scene, StandardMaterial, glam::Vec3,
};
use relic_render::{
    BloomConfig, EffectComposer, GpuContext, GpuContextOptions, GpuTimingDetail, OffscreenTarget,
    PostProcessConfig, Renderer, SsaoConfig, TargetFormats,
};

#[test]
fn detailed_gpu_timings_and_cpu_frame_timings_populate_on_rendered_frames() {
    let options = GpuContextOptions::new().with_gpu_timings(true);
    let Ok(gpu) = GpuContext::headless_with(options) else {
        return;
    };
    let target = OffscreenTarget::new(&gpu.device, 256, 256, TargetFormats::default());
    let mut composer = EffectComposer::with_config(
        &gpu.device,
        target.width(),
        target.height(),
        target.formats().samples,
        PostProcessConfig::new()
            .with_ssao(SsaoConfig::default())
            .with_bloom(BloomConfig::default()),
    );
    let mut renderer = Renderer::new(&gpu.device, composer.hdr_target().formats());

    // Default detail is Coarse; switching to Detailed before enabling timings is remembered.
    assert_eq!(renderer.gpu_timing_detail(), GpuTimingDetail::Coarse);
    assert!(!renderer.set_gpu_timing_detail(&gpu.queue, GpuTimingDetail::Detailed));
    assert_eq!(renderer.gpu_timing_detail(), GpuTimingDetail::Detailed);
    let timings_on = renderer.set_gpu_timings(&gpu.queue, true);

    let mut scene = Scene::new()
        .with_background(0x10141c)
        .with_directional_light(DirectionalLight::new(Vec3::new(-0.4, 0.8, 0.3), 2.0));
    scene.add_mesh(Mesh::new(
        BoxGeometry::new(1.0, 1.0, 1.0),
        StandardMaterial::gold(),
    ));
    let camera = PerspectiveCamera::new(0.7, 1.0, 0.1, 50.0)
        .look_at(Vec3::new(0.0, 1.5, 4.0), Vec3::ZERO)
        .into_camera();

    for _ in 0..8 {
        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("instrumentation-test-frame"),
            });
        renderer.encode_with_composer(
            &mut composer,
            &gpu.device,
            &gpu.queue,
            &mut enc,
            &scene,
            &camera,
            &target,
        );
        gpu.queue.submit([enc.finish()]);
        gpu.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
    }

    let stats = renderer.stats();
    assert!(stats.draw_calls > 0);
    assert!(stats.triangles > 0);
    assert!(
        stats.pipeline_switches > 0,
        "expected pipeline_switches > 0, got {}",
        stats.pipeline_switches
    );
    assert!(
        stats.bind_group_switches > 0,
        "expected bind_group_switches > 0, got {}",
        stats.bind_group_switches
    );
    assert!(
        stats.vertex_buffer_switches > 0,
        "expected vertex_buffer_switches > 0, got {}",
        stats.vertex_buffer_switches
    );
    assert!(
        stats.bytes_uploaded > 0,
        "expected bytes_uploaded > 0, got {}",
        stats.bytes_uploaded
    );
    assert!(
        stats.cpu.compiled_pipelines > 0,
        "expected compiled pipelines > 0, got {}",
        stats.cpu.compiled_pipelines
    );
    assert!(
        stats.cpu.prepare_us >= stats.cpu.cull_us,
        "prepare_us ({}) should cover cull_us ({})",
        stats.cpu.prepare_us,
        stats.cpu.cull_us
    );
    assert!(
        stats.cpu.cull_us
            >= stats
                .cpu
                .graph_us
                .saturating_add(stats.cpu.collect_us)
                .saturating_add(stats.cpu.sort_us)
                .saturating_add(stats.cpu.shadow_cull_us)
                .saturating_sub(4),
        "cull_us ({}) should cover sub-phases (graph={}, collect={}, sort={}, shadow={})",
        stats.cpu.cull_us,
        stats.cpu.graph_us,
        stats.cpu.collect_us,
        stats.cpu.sort_us,
        stats.cpu.shadow_cull_us
    );
    assert!(
        stats.cpu.prepare_us >= stats.cpu.upload_us,
        "prepare_us ({}) should cover upload_us ({})",
        stats.cpu.prepare_us,
        stats.cpu.upload_us
    );

    if timings_on {
        let timings = renderer.gpu_timings();
        assert!(timings.is_some(), "expected GPU timings after 8 frames");
        if let Some(t) = timings {
            let names: Vec<&str> = t.passes().iter().map(|p| p.0).collect();
            assert!(
                names.contains(&"ssao:trace"),
                "expected detailed ssao:trace pass in {names:?}"
            );
            assert!(
                names.contains(&"bloom:prefilter"),
                "expected detailed bloom:prefilter pass in {names:?}"
            );
            assert_eq!(t.untimed_passes(), 0);
        }

        // Switching back to Coarse restores compact stage names.
        assert!(renderer.set_detailed_gpu_timings(&gpu.queue, false));
        assert_eq!(renderer.gpu_timing_detail(), GpuTimingDetail::Coarse);
        for _ in 0..8 {
            let mut enc = gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("instrumentation-test-coarse"),
                });
            renderer.encode_with_composer(
                &mut composer,
                &gpu.device,
                &gpu.queue,
                &mut enc,
                &scene,
                &camera,
                &target,
            );
            gpu.queue.submit([enc.finish()]);
            gpu.device
                .poll(wgpu::PollType::wait_indefinitely())
                .unwrap();
        }
        if let Some(t) = renderer.gpu_timings() {
            let names: Vec<&str> = t.passes().iter().map(|p| p.0).collect();
            assert!(
                names.contains(&"ssao"),
                "expected coarse ssao pass in {names:?}"
            );
            assert!(
                names.contains(&"bloom"),
                "expected coarse bloom pass in {names:?}"
            );
            assert!(!names.contains(&"ssao:trace"));
        }
    }
}
