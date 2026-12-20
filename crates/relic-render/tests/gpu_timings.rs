//! Opt-in per-pass GPU timings ([`GpuTimings`]): nothing exists until a renderer turns them on,
//! they cannot be turned on without the timestamp feature, and with it every pass of a frame
//! comes back named and non-negative. Skips without a GPU, and the timed test skips on adapters
//! without timestamp queries (most browsers, some drivers).

use relic_core::glam::Vec3;
use relic_core::{
    BoxGeometry, DirectionalLight, Mesh, PerspectiveCamera, PlaneGeometry, Scene, SphereGeometry,
    StandardMaterial,
};
use relic_render::{
    EmbeddedViewport, GPU_TIMING_FEATURES, GpuContext, GpuContextOptions, PostProcessConfig,
    TaaConfig, supported_gpu_timing_features, supports_gpu_timings,
};

const W: u32 = 320;
const H: u32 = 180;
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

fn gpu(options: GpuContextOptions) -> Option<GpuContext> {
    match GpuContext::headless_with(options) {
        Ok(gpu) => Some(gpu),
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            None
        }
    }
}

fn scene() -> Scene {
    let mut scene = Scene::new().with_background(0x101418);
    scene.directional_light =
        DirectionalLight::new(Vec3::new(-0.4, -1.0, -0.3), 3.0).with_cast_shadow(true);
    scene.add_mesh(Mesh::new(
        PlaneGeometry::new(8.0, 8.0),
        StandardMaterial::from_hex(0x808890),
    ));
    scene.add_mesh(
        Mesh::new(SphereGeometry::new(0.7, 32), StandardMaterial::gold()).with_xyz(0.0, 0.7, 0.0),
    );
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(0.8, 0.8, 0.8),
            StandardMaterial::obsidian(),
        )
        .with_xyz(1.4, 0.4, 0.3),
    );
    scene
}

fn camera() -> relic_core::Camera {
    PerspectiveCamera::new(0.8, W as f32 / H as f32, 0.1, 50.0)
        .look_at(Vec3::new(0.0, 2.2, 5.0), Vec3::new(0.0, 0.5, 0.0))
        .into_camera()
}

/// Draws `frames` frames, waiting for each, so the timer's readbacks come home.
fn draw(gpu: &GpuContext, viewport: &mut EmbeddedViewport, scene: &Scene, frames: usize) {
    let cam = camera();
    for _ in 0..frames {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        viewport.encode_frame(
            &gpu.device,
            &gpu.queue,
            &mut encoder,
            scene,
            &cam,
            W,
            H,
            FORMAT,
        );
        gpu.queue.submit([encoder.finish()]);
        gpu.device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll");
    }
}

#[test]
fn timings_stay_off_and_allocate_nothing_unless_asked_for_and_supported() {
    let Some(gpu) = gpu(GpuContextOptions::new()) else {
        return;
    };
    assert!(
        !supports_gpu_timings(&gpu.device),
        "the default device asks for no optional feature"
    );
    let mut viewport = EmbeddedViewport::new(&gpu.device);
    viewport.set_post_processing(Some(PostProcessConfig::new().with_taa(TaaConfig::new())));
    draw(&gpu, &mut viewport, &scene(), 3);
    assert!(!viewport.renderer().gpu_timings_enabled());
    assert!(viewport.renderer().gpu_timings().is_none());

    // Without the feature, asking for timings changes nothing.
    assert!(!viewport.renderer_mut().set_gpu_timings(&gpu.queue, true));
    assert!(!viewport.renderer().gpu_timings_enabled());
    draw(&gpu, &mut viewport, &scene(), 2);
    assert!(viewport.renderer().gpu_timings().is_none());
}

#[test]
fn timed_frames_report_every_pass_by_name_with_non_negative_times() {
    let Some(gpu) = gpu(GpuContextOptions::new().with_gpu_timings(true)) else {
        return;
    };
    let offered = supported_gpu_timing_features(&gpu.adapter);
    assert_eq!(
        supports_gpu_timings(&gpu.device),
        offered.contains(GPU_TIMING_FEATURES),
        "the device enables exactly what the adapter offers"
    );
    if !supports_gpu_timings(&gpu.device) {
        eprintln!("skipping: adapter has no timestamp queries");
        return;
    }

    let mut viewport = EmbeddedViewport::new(&gpu.device);
    let post = PostProcessConfig::new()
        .with_taa(TaaConfig::new())
        .without_fxaa();
    viewport.set_post_processing(Some(post));
    assert!(viewport.renderer_mut().set_gpu_timings(&gpu.queue, true));
    assert!(viewport.renderer().gpu_timings_enabled());
    // The scene never changes, so with shadow caching on only the first frame runs the shadow pass.
    viewport.renderer_mut().set_shadow_caching(false);
    draw(&gpu, &mut viewport, &scene(), 6);

    let timings = viewport
        .renderer()
        .gpu_timings()
        .expect("a frame read back within a few frames");
    let names: Vec<&str> = timings.passes().iter().map(|p| p.0).collect();
    for expected in [
        "shadow maps",
        "scene",
        "ssao",
        "taa resolve",
        "bloom",
        "tone map",
    ] {
        assert!(
            names.contains(&expected),
            "{expected:?} missing from {names:?}"
        );
    }
    assert!(!names.contains(&"fxaa"), "FXAA was off: {names:?}");
    let unique: std::collections::HashSet<_> = names.iter().collect();
    assert_eq!(unique.len(), names.len(), "one entry per pass name");
    for &(name, ms) in timings.passes() {
        assert!(ms.is_finite() && ms >= 0.0, "{name}: {ms} ms");
        assert!(ms < 1_000.0, "{name}: {ms} ms is not a plausible pass time");
    }
    let sum: f64 = timings.passes().iter().map(|p| p.1).sum();
    assert!((timings.total_ms() - sum).abs() < 1e-9);
    assert!(timings.span_ms() >= 0.0);
    assert_eq!(timings.untimed_passes(), 0);
    let frame = timings.frame();
    assert!(frame >= 1);

    // Later frames keep coming back; turning timings off drops them.
    draw(&gpu, &mut viewport, &scene(), 3);
    let later = viewport.renderer().gpu_timings().map(|t| t.frame());
    assert!(later > Some(frame), "{later:?} after frame {frame}");
    assert!(!viewport.renderer_mut().set_gpu_timings(&gpu.queue, false));
    assert!(viewport.renderer().gpu_timings().is_none());
}
