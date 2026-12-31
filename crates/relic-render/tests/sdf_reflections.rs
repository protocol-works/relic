//! GPU integration, visual regression, and `--release` pass-timing tests for World-Space SDF +
//! Surface Radiance Cache Specular Reflections (`SdfReflectionsConfig` + `SurfaceCacheVolume`).

use std::time::Instant;

use glam::Vec3;
use relic_core::{
    AmbientLight, BoxGeometry, DirectionalLight, HemisphereLight, Mesh, PerspectiveCamera,
    PlaneGeometry, Scene, SphereGeometry, StandardMaterial, SurfaceCacheConfig,
};
use relic_render::{
    EffectComposer, GpuContext, GpuContextOptions, OffscreenTarget, PostProcessConfig, Renderer,
    SdfReflectionsConfig, SsrConfig, TargetFormats, ToneMapping, supports_gpu_timings,
};

fn minimal_post() -> PostProcessConfig {
    PostProcessConfig::new()
        .without_ssao()
        .without_bloom()
        .without_fxaa()
        .with_tone_mapping(ToneMapping::Aces)
}

fn avg_rgb_rect(rgba: &[u8], w: u32, h: u32, x0: u32, y0: u32, rw: u32, rh: u32) -> [f32; 3] {
    let mut sum = [0.0_f32; 3];
    let mut count = 0_u32;
    for y in y0..(y0 + rh).min(h) {
        for x in x0..(x0 + rw).min(w) {
            let idx = ((y * w + x) * 4) as usize;
            sum[0] += f32::from(rgba[idx]);
            sum[1] += f32::from(rgba[idx + 1]);
            sum[2] += f32::from(rgba[idx + 2]);
            count += 1;
        }
    }
    let inv = 1.0 / count.max(1) as f32;
    sum.map(|v| v * inv)
}

fn luma(rgb: [f32; 3]) -> f32 {
    0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
}

/// Builds a compact gallery with a dark mirror floor, a forward-facing vertical mirror monolith,
/// and two bright off-screen emissive stained-glass arches:
/// - one **overhead** (`Y = 5.4`, above the top of the camera frustum) reflected in the floor;
/// - one **behind the camera** (`Z = +8.5`, outside the view frustum) reflected in the monolith.
fn build_off_screen_reflection_scene(floor_roughness: f32) -> (Scene, relic_core::Camera) {
    let mut scene = Scene::new()
        .with_background(0x04060a)
        .with_surface_cache(
            SurfaceCacheConfig::new()
                .with_grid_dims([64, 32, 64])
                .with_bounds(Vec3::new(-10.0, -1.5, -13.0), Vec3::new(10.0, 8.5, 11.0))
                .with_auto_bounds(false),
        )
        .with_ambient_light(AmbientLight::new(0x0d121c, 0.04))
        .with_hemisphere_light(HemisphereLight::new(0x162238, 0x050608, 0.05))
        .with_directional_light(
            DirectionalLight::new(Vec3::new(-0.4, -0.85, -0.35), 0.25).with_color_hex(0xfff2dc),
        );
    scene.environment_intensity = 0.05;
    scene.studio_fill_intensity = 0.05;

    // Horizontal obsidian mirror floor (`Y = 0`).
    scene.add_mesh(Mesh::new(
        PlaneGeometry::new(16.0, 22.0),
        StandardMaterial::dielectric_hex(0x06080d, floor_roughness).with_metallic(0.25),
    ));

    // Vertical mirror monolith facing `+Z` toward the camera (`Z = -3.8`) so its reflection ray
    // points straight backward behind the camera (`+Z`)!
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(2.4, 2.6, 0.4),
            StandardMaterial::metal_hex(0xd8e0ec, floor_roughness),
        )
        .with_xyz(0.0, 1.3, -3.8),
    );

    // Off-screen high clerestory electric-cyan arch (`Y = 6.1, Z = -9.2`, above the camera's top
    // frustum plane `Y_top = 5.20` at `Z = -9.2`, while its virtual floor mirror image `-6.1` lies
    // inside `Y_virtual_bottom = -7.30`) — reflects onto the foreground mirror floor!
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(9.5, 1.4, 2.0),
            StandardMaterial::emissive_hex(0x14f5e0, 6.5),
        )
        .with_xyz(0.0, 6.1, -9.2),
    );

    // Off-screen rear amber-gold arch behind the camera (`Z = +8.2`, camera at `Z = +5.2` looking
    // `-Z`) — reflects onto the vertical mirror monolith!
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(2.2, 2.2, 0.8),
            StandardMaterial::emissive_hex(0xff9c1e, 4.2),
        )
        .with_xyz(0.0, 1.5, 8.2),
    );

    // Chromed hero sphere flanking the aisle.
    scene.add_mesh(
        Mesh::new(
            SphereGeometry::new(0.65, 32),
            StandardMaterial::chrome().with_roughness(0.03),
        )
        .with_xyz(-1.9, 0.65, -1.4),
    );

    let cam = PerspectiveCamera::new(46.0_f32.to_radians(), 16.0 / 9.0, 0.15, 60.0)
        .look_at(Vec3::new(0.0, 1.35, 5.2), Vec3::new(0.0, 0.25, -2.6))
        .into_camera();
    (scene, cam)
}

#[test]
fn sdf_reflections_disabled_is_zero_cost_noop() {
    let Ok(gpu) = GpuContext::headless() else {
        return;
    };
    let (w, h) = (128_u32, 72_u32);
    let out = OffscreenTarget::new(&gpu.device, w, h, TargetFormats::single_sample());
    let cfg = minimal_post();
    assert!(!cfg.sdf_reflections.enabled);

    let mut composer = EffectComposer::with_config(&gpu.device, w, h, 1, cfg);
    let mut renderer = Renderer::new(&gpu.device, composer.hdr_formats());
    let (scene, cam) = build_off_screen_reflection_scene(0.04);
    let cam = cam.with_aspect(w as f32 / h as f32);

    renderer.render_with_composer(&mut composer, &gpu.device, &gpu.queue, &scene, &cam, &out);
    assert!(!composer.has_sdf_reflections_attachments());
    assert_eq!(composer.sdf_reflections_bake_count(), 0);
}

#[test]
fn sdf_reflections_reflects_off_screen_emissive_arches_where_ssr_only_drops_out() {
    let Ok(gpu) = GpuContext::headless() else {
        return;
    };
    let (w, h) = (240_u32, 135_u32);
    let out = OffscreenTarget::new(&gpu.device, w, h, TargetFormats::single_sample());
    let (scene, cam) = build_off_screen_reflection_scene(0.035);
    let cam = cam.with_aspect(w as f32 / h as f32);

    // 1. SSR Only: off-screen rays behind the camera and above the frustum miss screen space.
    let ssr_only_cfg = minimal_post().with_ssr(SsrConfig::new().with_temporal(false));
    let mut composer = EffectComposer::with_config(&gpu.device, w, h, 1, ssr_only_cfg);
    let mut renderer = Renderer::new(&gpu.device, composer.hdr_formats());
    renderer.render_with_composer(&mut composer, &gpu.device, &gpu.queue, &scene, &cam, &out);
    let ssr_rgba = out
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("SSR readback");

    // 2. Hybrid SSR + World-Space SDF Reflections: seamlessly sphere-traces off-screen arches!
    let hybrid_cfg = ssr_only_cfg.with_sdf_reflections(
        SdfReflectionsConfig::new()
            .with_intensity(1.1)
            .with_temporal(false),
    );
    composer.set_config(hybrid_cfg);
    renderer.render_with_composer(&mut composer, &gpu.device, &gpu.queue, &scene, &cam, &out);
    let hybrid_rgba = out
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("Hybrid SDF readback");

    // Center of vertical monolith (`x ~ 50%, y ~ 36%`) reflects the rear amber arch (`R > B`).
    let mono_ssr = avg_rgb_rect(&ssr_rgba, w, h, w / 2 - 8, h * 34 / 100, 16, 12);
    let mono_hyb = avg_rgb_rect(&hybrid_rgba, w, h, w / 2 - 8, h * 34 / 100, 16, 12);
    assert!(
        luma(mono_hyb) > luma(mono_ssr) + 35.0 && mono_hyb[0] > mono_hyb[2] + 25.0,
        "monolith must reflect rear off-screen amber arch in Hybrid SDF mode: ssr={mono_ssr:?}, hybrid={mono_hyb:?}"
    );

    // Foreground right-aisle obsidian floor (`x ~ 72%, y ~ 86%`, completely unoccluded by the
    // center monolith) reflects the high off-screen clerestory cyan arch (`G/B > R`)!
    let floor_ssr = avg_rgb_rect(&ssr_rgba, w, h, w * 68 / 100, h * 83 / 100, 24, 14);
    let floor_hyb = avg_rgb_rect(&hybrid_rgba, w, h, w * 68 / 100, h * 83 / 100, 24, 14);
    assert!(
        luma(floor_hyb) > luma(floor_ssr) + 12.0 && floor_hyb[1] > floor_hyb[0] + 10.0,
        "floor must reflect overhead off-screen cyan arch in Hybrid SDF mode: ssr={floor_ssr:?}, hybrid={floor_hyb:?}"
    );
}

#[test]
fn sdf_reflections_roughness_broadens_cone_and_fades_at_cutoff() {
    let Ok(gpu) = GpuContext::headless() else {
        return;
    };
    let (w, h) = (192_u32, 108_u32);
    let out = OffscreenTarget::new(&gpu.device, w, h, TargetFormats::single_sample());
    let cfg = minimal_post().with_sdf_reflections(
        SdfReflectionsConfig::new()
            .with_roughness_cutoff(0.55)
            .with_temporal(false),
    );
    let mut composer = EffectComposer::with_config(&gpu.device, w, h, 1, cfg);
    let mut renderer = Renderer::new(&gpu.device, composer.hdr_formats());

    let mut measure_peak = |roughness: f32| -> f32 {
        let (scene, cam) = build_off_screen_reflection_scene(roughness);
        let cam = cam.with_aspect(w as f32 / h as f32);
        renderer.render_with_composer(&mut composer, &gpu.device, &gpu.queue, &scene, &cam, &out);
        let rgba = out.read_rgba(&gpu.device, &gpu.queue).expect("readback");
        luma(avg_rgb_rect(&rgba, w, h, w / 2 - 6, h * 34 / 100, 12, 10))
    };

    let mirror_luma = measure_peak(0.03);
    let glossy_luma = measure_peak(0.36);
    let matte_luma = measure_peak(0.75);
    assert!(
        mirror_luma > glossy_luma + 12.0 && glossy_luma > matte_luma + 12.0,
        "roughness cone + cutoff must monotonically attenuate peak SDF reflection: mirror={mirror_luma:.1}, glossy={glossy_luma:.1}, matte={matte_luma:.1}"
    );
}

#[test]
fn sdf_reflections_caches_volume_without_churn_and_stabilizes_without_flicker() {
    let Ok(gpu) = GpuContext::headless() else {
        return;
    };
    let (w, h) = (160_u32, 90_u32);
    let out = OffscreenTarget::new(&gpu.device, w, h, TargetFormats::single_sample());
    let cfg = minimal_post().with_sdf_reflections(SdfReflectionsConfig::new());
    let mut composer = EffectComposer::with_config(&gpu.device, w, h, 1, cfg);
    let mut renderer = Renderer::new(&gpu.device, composer.hdr_formats());
    let (scene, cam) = build_off_screen_reflection_scene(0.06);
    let cam = cam.with_aspect(w as f32 / h as f32);

    // Warm up temporal history on a still camera.
    for _ in 0..4 {
        renderer.render_with_composer(&mut composer, &gpu.device, &gpu.queue, &scene, &cam, &out);
    }
    let frame_a = out.read_rgba(&gpu.device, &gpu.queue).expect("frame A");
    renderer.render_with_composer(&mut composer, &gpu.device, &gpu.queue, &scene, &cam, &out);
    let frame_b = out.read_rgba(&gpu.device, &gpu.queue).expect("frame B");

    assert!(composer.has_sdf_reflections_attachments());
    assert_eq!(
        composer.sdf_reflections_bake_count(),
        1,
        "static scene must bake 3D SDF volume once with zero per-frame re-bake churn"
    );

    // Camera orbit must also reuse the world-space 3D volume without re-baking!
    let mut orbited = cam;
    orbited.eye.x += 0.75;
    renderer.render_with_composer(
        &mut composer,
        &gpu.device,
        &gpu.queue,
        &scene,
        &orbited,
        &out,
    );
    assert_eq!(composer.sdf_reflections_bake_count(), 1);

    let max_diff = frame_a
        .iter()
        .zip(&frame_b)
        .map(|(&a, &b)| a.abs_diff(b))
        .max()
        .unwrap_or(0);
    assert!(
        max_diff <= 1,
        "still camera must exhibit zero temporal flicker (max RGBA8 diff = {max_diff})"
    );

    // Disabling SDF reflections immediately releases its screen-sized attachments.
    composer.set_config(minimal_post());
    renderer.render_with_composer(&mut composer, &gpu.device, &gpu.queue, &scene, &cam, &out);
    assert!(!composer.has_sdf_reflections_attachments());
}

#[test]
fn sdf_reflections_gpu_pass_timing_stays_under_budget() {
    let Ok(gpu) = GpuContext::headless_with(GpuContextOptions::new().with_gpu_timings(true)) else {
        return;
    };
    let has_timestamps = supports_gpu_timings(&gpu.device);
    let hybrid_cfg = PostProcessConfig::new()
        .with_ssr(SsrConfig::new())
        .with_sdf_reflections(SdfReflectionsConfig::new());

    for (w, h) in [(1600_u32, 900_u32), (2560_u32, 1440_u32)] {
        let out = OffscreenTarget::new(&gpu.device, w, h, TargetFormats::single_sample());
        let mut composer = EffectComposer::with_config(&gpu.device, w, h, 1, hybrid_cfg);
        let mut renderer = Renderer::new(&gpu.device, composer.hdr_formats());
        if has_timestamps {
            renderer.set_gpu_timings(&gpu.queue, true);
        }
        let (scene, cam) = build_off_screen_reflection_scene(0.05);
        let cam = cam.with_aspect(w as f32 / h as f32);

        let mut pass_ms_samples = Vec::new();
        let mut wall_ms_samples = Vec::new();
        let mut last_timed = 0_u64;
        for frame in 0..24 {
            let t0 = Instant::now();
            let mut enc = gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("sdf-refl-bench"),
                });
            renderer.encode_with_composer(
                &mut composer,
                &gpu.device,
                &gpu.queue,
                &mut enc,
                &scene,
                &cam,
                &out,
            );
            gpu.queue.submit([enc.finish()]);
            gpu.device
                .poll(wgpu::PollType::wait_indefinitely())
                .expect("GPU poll succeeded");
            if frame >= 8 {
                wall_ms_samples.push(t0.elapsed().as_secs_f64() * 1000.0);
                if let Some(t) = renderer.gpu_timings().filter(|t| t.frame() > last_timed) {
                    last_timed = t.frame();
                    if let Some(ms) = t.pass_ms("sdf reflections") {
                        pass_ms_samples.push(ms);
                    }
                }
            }
        }
        wall_ms_samples.sort_by(f64::total_cmp);
        let wall_med = wall_ms_samples[wall_ms_samples.len() / 2];
        if !pass_ms_samples.is_empty() {
            pass_ms_samples.sort_by(f64::total_cmp);
            let med = pass_ms_samples[pass_ms_samples.len() / 2];
            let p90 =
                pass_ms_samples[(pass_ms_samples.len() * 9 / 10).min(pass_ms_samples.len() - 1)];
            eprintln!(
                "SDF Reflections GPU pass ({w}x{h}): median = {med:.3} ms, p90 = {p90:.3} ms (full frame = {wall_med:.3} ms)"
            );
            if cfg!(not(debug_assertions)) {
                assert!(
                    med < 1.5,
                    "SDF reflections pass median {med:.3} ms exceeded 1.5 ms budget at {w}x{h}"
                );
            }
        } else {
            eprintln!(
                "SDF Reflections full frame ({w}x{h}, no timestamp query): median = {wall_med:.3} ms"
            );
        }
    }
}
