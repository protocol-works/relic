//! GPU regression tests for opt-in motion-bounded caching and amortized redraws on planar
//! [`relic_core::Reflector`] mirrors and planar [`relic_core::Water`] reflections.
//!
//! Skips cleanly when no GPU adapter is available.

use relic_core::glam::Vec3;
use relic_core::{
    AmbientLight, BoxGeometry, Camera, DirectionalLight, Mesh, PerspectiveCamera, Reflector, Scene,
    StandardMaterial, Texture2D, Transform, Water, WaterSurface,
};
use relic_render::{GpuContext, OffscreenTarget, Renderer, TargetFormats};

const W: u32 = 256;
const H: u32 = 192;

fn gpu() -> Option<GpuContext> {
    match GpuContext::headless() {
        Ok(gpu) => Some(gpu),
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            None
        }
    }
}

fn camera_at(eye: Vec3, target: Vec3) -> Camera {
    PerspectiveCamera::new(0.8, W as f32 / H as f32, 0.1, 100.0)
        .look_at(eye, target)
        .into_camera()
}

fn render_rgba(
    gpu: &GpuContext,
    renderer: &mut Renderer,
    scene: &Scene,
    cam: &Camera,
    target: &OffscreenTarget,
) -> Vec<u8> {
    renderer.render(&gpu.device, &gpu.queue, scene, cam, target);
    target.read_rgba(&gpu.device, &gpu.queue).expect("readback")
}

fn reflector_scene(reflector: Reflector) -> (Scene, relic_core::NodeId) {
    let mut scene = Scene::new()
        .with_background(0x141824)
        .with_ambient_light(AmbientLight::new(0x666666, 1.0))
        .with_directional_light(DirectionalLight::new(Vec3::new(0.4, 1.0, 0.5), 1.5));
    let cube = scene.add(
        Mesh::new(
            BoxGeometry::new(1.0, 1.0, 1.0),
            StandardMaterial::from_hex(0xe84030),
        )
        .with_transform(Transform::from_xyz(0.0, 1.2, 0.0)),
    );
    // Add several extra meshes so reflection draw-call savings are obvious.
    for i in 0..8 {
        let angle = i as f32 * 0.785;
        scene.add(
            Mesh::new(
                BoxGeometry::new(0.4, 0.8, 0.4),
                StandardMaterial::from_hex(0x3090e0),
            )
            .with_transform(Transform::from_xyz(
                angle.cos() * 2.5,
                0.9,
                angle.sin() * 2.5,
            )),
        );
    }
    scene.add_reflector(reflector);
    (scene, cube)
}

#[test]
fn reflector_default_redraws_every_frame() {
    let Some(gpu) = gpu() else {
        return;
    };
    let (scene, _) = reflector_scene(Reflector::new(10.0, 10.0));
    let cam = camera_at(Vec3::new(0.0, 2.2, 6.0), Vec3::new(0.0, 0.4, 0.0));
    let target = OffscreenTarget::new(&gpu.device, W, H, TargetFormats::default());
    let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());

    for frame in 0..3 {
        renderer.render(&gpu.device, &gpu.queue, &scene, &cam, &target);
        let stats = renderer.stats();
        assert_eq!(
            stats.offscreen_views, 1,
            "default reflector must redraw on frame {frame}"
        );
        assert_eq!(
            stats.cached_reflections, 0,
            "default reflector must not report cache hits on frame {frame}"
        );
    }
}

#[test]
fn reflector_motion_threshold_caches_and_invalidates_cleanly() {
    let Some(gpu) = gpu() else {
        return;
    };
    let reflector = Reflector::new(10.0, 10.0).with_cache_motion_threshold(0.05, 0.01);
    let (mut scene, cube) = reflector_scene(reflector);
    let base_cam = camera_at(Vec3::new(0.0, 2.2, 6.0), Vec3::new(0.0, 0.4, 0.0));
    let target = OffscreenTarget::new(&gpu.device, W, H, TargetFormats::default());
    let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());

    // Frame 0 (cold): must render the reflection pass.
    let frame0 = render_rgba(&gpu, &mut renderer, &scene, &base_cam, &target);
    let cold_stats = renderer.stats();
    assert_eq!(cold_stats.offscreen_views, 1);
    assert_eq!(cold_stats.cached_reflections, 0);

    // Frame 1 (stationary camera, advancing scene.time): cache hit, 0 reflection draws, identical pixels.
    scene.time = 1.5;
    let frame1 = render_rgba(&gpu, &mut renderer, &scene, &base_cam, &target);
    let hit_stats = renderer.stats();
    assert_eq!(hit_stats.offscreen_views, 0);
    assert_eq!(hit_stats.cached_reflections, 1);
    assert!(
        hit_stats.draw_calls < cold_stats.draw_calls,
        "cached frame ({}) must issue fewer draw calls than cold frame ({})",
        hit_stats.draw_calls,
        cold_stats.draw_calls
    );
    assert_eq!(
        frame0, frame1,
        "stationary cache hit must produce identical pixels"
    );

    // Frame 2 (micro-jitter within threshold): still a cache hit.
    let jitter_cam = camera_at(Vec3::new(0.015, 2.205, 6.0), Vec3::new(0.005, 0.4, 0.0));
    renderer.render(&gpu.device, &gpu.queue, &scene, &jitter_cam, &target);
    let jitter_stats = renderer.stats();
    assert_eq!(jitter_stats.offscreen_views, 0);
    assert_eq!(jitter_stats.cached_reflections, 1);

    // Frame 3 (camera moves past 0.05 threshold): invalidates & redraws immediately.
    let moved_cam = camera_at(Vec3::new(0.4, 2.2, 6.0), Vec3::new(0.0, 0.4, 0.0));
    renderer.render(&gpu.device, &gpu.queue, &scene, &moved_cam, &target);
    let moved_stats = renderer.stats();
    assert_eq!(moved_stats.offscreen_views, 1);
    assert_eq!(moved_stats.cached_reflections, 0);

    // Frame 4 (stationary at new camera): cache hit again.
    let before_mesh_move = render_rgba(&gpu, &mut renderer, &scene, &moved_cam, &target);
    assert_eq!(renderer.stats().offscreen_views, 0);
    assert_eq!(renderer.stats().cached_reflections, 1);

    // Frame 5 (reflected mesh moves while camera is stationary): invalidates & redraws.
    if let Some(t) = scene.transform_mut(cube) {
        t.position = Vec3::new(-1.8, 1.2, 0.0);
    }
    let after_mesh_move = render_rgba(&gpu, &mut renderer, &scene, &moved_cam, &target);
    assert_eq!(renderer.stats().offscreen_views, 1);
    assert_eq!(renderer.stats().cached_reflections, 0);
    assert_ne!(
        before_mesh_move, after_mesh_move,
        "moving a reflected mesh must invalidate and update the reflection"
    );

    // Frame 6 (target resize): forces immediate redraw even with stationary camera.
    let resized = OffscreenTarget::new(&gpu.device, W / 2, H / 2, TargetFormats::default());
    renderer.render(&gpu.device, &gpu.queue, &scene, &moved_cam, &resized);
    assert_eq!(renderer.stats().offscreen_views, 1);
    assert_eq!(renderer.stats().cached_reflections, 0);
}

/// A mirror that shows the checkerboard of a missing texture is drawn again once it is back.
#[test]
fn a_missing_texture_that_comes_back_redraws_the_reflection() {
    let Some(gpu) = gpu() else {
        return;
    };
    let reflector = Reflector::new(10.0, 10.0).with_cache_motion_threshold(0.05, 0.01);
    let (mut scene, cube) = reflector_scene(reflector);
    let whole = Texture2D::checkerboard(8, 2, 0x00ff00, 0x00ff00);
    let mut released = whole.clone();
    released.release_pixels();
    let map = scene.add_texture(released);
    if let Some(entry) = scene.mesh_mut(cube) {
        entry.material.albedo_map = Some(map);
    }
    let camera = camera_at(Vec3::new(0.0, 2.2, 6.0), Vec3::new(0.0, 0.4, 0.0));
    let target = OffscreenTarget::new(&gpu.device, W, H, TargetFormats::default());
    let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
    for cached in [0, 1] {
        renderer.render(&gpu.device, &gpu.queue, &scene, &camera, &target);
        assert_eq!(renderer.stats().cached_reflections, cached);
    }

    scene.replace_texture(map, whole);
    renderer.render(&gpu.device, &gpu.queue, &scene, &camera, &target);
    assert_eq!(renderer.missing_textures(), 0);
    assert_eq!(renderer.stats().cached_reflections, 0);
}

#[test]
fn reflector_redraw_interval_alternates_and_cuts_force_redraw() {
    let Some(gpu) = gpu() else {
        return;
    };
    let reflector = Reflector::new(10.0, 10.0).with_redraw_interval(2);
    let (scene, _) = reflector_scene(reflector);
    let target = OffscreenTarget::new(&gpu.device, W, H, TargetFormats::default());
    let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());

    // Smooth camera pan: redraw on even frames (0, 2, 4), reuse on odd frames (1, 3).
    for i in 0..5_u32 {
        let cam = camera_at(
            Vec3::new(i as f32 * 0.08, 2.2, 6.0),
            Vec3::new(0.0, 0.4, 0.0),
        );
        renderer.render(&gpu.device, &gpu.queue, &scene, &cam, &target);
        let stats = renderer.stats();
        let expect_redraw = i.is_multiple_of(2);
        assert_eq!(
            stats.offscreen_views,
            u32::from(expect_redraw),
            "frame {i} redraw mismatch"
        );
        assert_eq!(
            stats.cached_reflections,
            u32::from(!expect_redraw),
            "frame {i} cache hit mismatch"
        );
    }

    // Frame 5 would normally be a skip frame, but a camera teleport/cut forces an immediate redraw.
    let cut_cam = camera_at(Vec3::new(5.0, 2.2, 6.0), Vec3::new(0.0, 0.4, 0.0));
    renderer.render(&gpu.device, &gpu.queue, &scene, &cut_cam, &target);
    let cut_stats = renderer.stats();
    assert_eq!(cut_stats.offscreen_views, 1);
    assert_eq!(cut_stats.cached_reflections, 0);
}

#[test]
fn water_planar_reflection_caching_and_interval_skip_draws() {
    let Some(gpu) = gpu() else {
        return;
    };
    let mut scene = Scene::new()
        .with_background(0x1a2638)
        .with_ambient_light(AmbientLight::new(0x666666, 1.0))
        .with_directional_light(DirectionalLight::new(Vec3::new(0.3, 1.0, 0.4), 1.4));
    let pillar = scene.add(
        Mesh::new(
            BoxGeometry::new(1.0, 2.0, 1.0),
            StandardMaterial::from_hex(0xd96030),
        )
        .with_transform(Transform::from_xyz(0.0, 1.2, -1.0)),
    );
    let surface = WaterSurface::lake()
        .with_planar_reflection(true)
        .with_cache_motion_threshold(0.05, 0.01)
        .with_redraw_interval(2);
    scene.add_water(Water::new(12.0, 12.0).with_surface(surface));

    let cam0 = camera_at(Vec3::new(0.0, 2.2, 6.0), Vec3::new(0.0, 0.2, 0.0));
    let target = OffscreenTarget::new(&gpu.device, W, H, TargetFormats::default());
    let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());

    // Frame 0 (cold): draws planar reflection.
    renderer.render(&gpu.device, &gpu.queue, &scene, &cam0, &target);
    let cold = renderer.stats();
    assert_eq!(cold.offscreen_views, 1);
    assert_eq!(cold.cached_reflections, 0);

    // Frame 1 (stationary, advancing scene.time): cache hit, 0 reflection draws.
    scene.time = 2.0;
    renderer.render(&gpu.device, &gpu.queue, &scene, &cam0, &target);
    let hit = renderer.stats();
    assert_eq!(hit.offscreen_views, 0);
    assert_eq!(hit.cached_reflections, 1);
    assert!(hit.draw_calls < cold.draw_calls);

    // Frame 2 (moving smoothly, frames_since_render reaches interval=2): redraws.
    let cam1 = camera_at(Vec3::new(0.15, 2.2, 6.0), Vec3::new(0.0, 0.2, 0.0));
    renderer.render(&gpu.device, &gpu.queue, &scene, &cam1, &target);
    assert_eq!(renderer.stats().offscreen_views, 1);
    assert_eq!(renderer.stats().cached_reflections, 0);

    // Frame 3 (moving smoothly within cut threshold, frames_since_render=1 < 2): amortized skip.
    let cam2 = camera_at(Vec3::new(0.30, 2.2, 6.0), Vec3::new(0.0, 0.2, 0.0));
    renderer.render(&gpu.device, &gpu.queue, &scene, &cam2, &target);
    assert_eq!(renderer.stats().offscreen_views, 0);
    assert_eq!(renderer.stats().cached_reflections, 1);

    // Frame 4 (pillar moves): redraws.
    if let Some(t) = scene.transform_mut(pillar) {
        t.position = Vec3::new(1.5, 1.2, -1.0);
    }
    renderer.render(&gpu.device, &gpu.queue, &scene, &cam2, &target);
    assert_eq!(renderer.stats().offscreen_views, 1);
    assert_eq!(renderer.stats().cached_reflections, 0);
}

#[test]
fn reflector_cache_dense_scene_draw_and_timing_savings() {
    let Some(gpu) = gpu() else {
        return;
    };
    let mut scene = Scene::new()
        .with_background(0x16202e)
        .with_ambient_light(AmbientLight::new(0x666666, 1.0))
        .with_directional_light(DirectionalLight::new(Vec3::new(0.4, 1.0, 0.5), 1.5));
    // 120 distinct-material meshes to simulate a dense interior reflected in water.
    for i in 0..120_u32 {
        let row = i / 12;
        let col = i % 12;
        let mut mat = StandardMaterial::from_hex(0x305070 + (i * 0x010203) % 0x808080);
        mat.roughness = 0.25 + (i % 7) as f32 * 0.1;
        scene.add(
            Mesh::new(BoxGeometry::new(0.45, 0.9, 0.45), mat).with_transform(Transform::from_xyz(
                col as f32 - 5.5,
                0.7,
                row as f32 - 5.5,
            )),
        );
    }
    let water_node = scene.add_water(
        Water::new(16.0, 16.0).with_surface(
            WaterSurface::lake()
                .with_planar_reflection(true)
                .with_resolution_scale(0.5),
        ),
    );
    let cam = camera_at(Vec3::new(0.0, 3.0, 10.0), Vec3::new(0.0, 0.5, 0.0));
    let target = OffscreenTarget::new(&gpu.device, 640, 360, TargetFormats::default());
    let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());

    // Warm up pipelines.
    renderer.render(&gpu.device, &gpu.queue, &scene, &cam, &target);
    gpu.device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("device poll");

    // Baseline: default (always redraw every frame).
    let iters = 20_u32;
    let t0 = std::time::Instant::now();
    let mut baseline_draws = 0_u64;
    for _ in 0..iters {
        renderer.render(&gpu.device, &gpu.queue, &scene, &cam, &target);
        baseline_draws += u64::from(renderer.stats().draw_calls);
    }
    gpu.device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("device poll");
    let baseline_ms = t0.elapsed().as_secs_f64() * 1000.0 / f64::from(iters);

    // Enable motion-bounded caching + redraw_interval(2).
    if let Some(w) = scene.water_mut(water_node) {
        w.surface = w
            .surface
            .with_cache_motion_threshold(0.05, 0.01)
            .with_redraw_interval(2);
    }
    // Cold frame for cache.
    renderer.render(&gpu.device, &gpu.queue, &scene, &cam, &target);
    gpu.device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("device poll");

    // Stationary cached frames.
    let t1 = std::time::Instant::now();
    let mut cached_draws = 0_u64;
    for f in 0..iters {
        scene.time = f as f32 * 0.016;
        renderer.render(&gpu.device, &gpu.queue, &scene, &cam, &target);
        cached_draws += u64::from(renderer.stats().draw_calls);
        assert_eq!(renderer.stats().cached_reflections, 1);
    }
    gpu.device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("device poll");
    let cached_ms = t1.elapsed().as_secs_f64() * 1000.0 / f64::from(iters);

    // Moving camera with redraw_interval(2).
    let t2 = std::time::Instant::now();
    let mut amortized_draws = 0_u64;
    for f in 0..iters {
        let move_cam = camera_at(
            Vec3::new((f as f32 - 10.0) * 0.08, 3.0, 10.0),
            Vec3::new(0.0, 0.5, 0.0),
        );
        renderer.render(&gpu.device, &gpu.queue, &scene, &move_cam, &target);
        amortized_draws += u64::from(renderer.stats().draw_calls);
    }
    gpu.device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("device poll");
    let amortized_ms = t2.elapsed().as_secs_f64() * 1000.0 / f64::from(iters);

    let base_avg = baseline_draws / u64::from(iters);
    let cached_avg = cached_draws / u64::from(iters);
    let amort_avg = amortized_draws / u64::from(iters);
    eprintln!(
        "reflector_cache_dense_scene (120 meshes): baseline={base_avg} draws ({baseline_ms:.3} ms/f), \
         cached_stationary={cached_avg} draws ({cached_ms:.3} ms/f), \
         amortized_interval2={amort_avg} draws ({amortized_ms:.3} ms/f)"
    );
    assert!(
        cached_avg < base_avg,
        "cached stationary draws ({cached_avg}) must be less than baseline ({base_avg})"
    );
    assert!(
        amort_avg < base_avg,
        "amortized interval=2 draws ({amort_avg}) must be less than baseline ({base_avg})"
    );
}
