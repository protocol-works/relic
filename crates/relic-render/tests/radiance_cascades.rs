//! Unit and Metal / WebGPU regression tests for opt-in hierarchical screen-space Radiance Cascades
//! dynamic global illumination ([`RadianceCascadesConfig`]):
//!
//! - `radiance_cascades: None` is a zero-cost, zero-allocation no-op under all builds.
//! - Without `--features compute`, `radiance_cascades: Some(...)` falls back gracefully to a
//!   zero-cost no-op producing bit-identical pixels.
//! - With `--features compute`, `radiance_cascades: Some(...)` transfers clean, deterministic,
//!   noise-free colored bounce light from both emissive and directly-lit colored walls onto
//!   adjacent neutral floors and walls at `1×` and `4×` MSAA without ray-tracing hardware.
//! - Occluder walls block indirect bounce, `cascade_count` (`3..=5`) preserves energy, and
//!   `GpuTimings` reports `"radiance cascades"` GPU pass milliseconds at 1080p and 1440p.

use glam::Vec3;
use relic_core::{AmbientLight, BoxGeometry, Mesh, PerspectiveCamera, Scene, StandardMaterial};
#[cfg(feature = "compute")]
use relic_core::{DirectionalLight, PlaneGeometry, SpotLight};
use relic_render::{
    EffectComposer, GpuContext, MAX_RADIANCE_CASCADES, MIN_RADIANCE_CASCADES, OffscreenTarget,
    PostProcessConfig, RadianceCascadesConfig, Renderer, TargetFormats, ToneMapping,
};
#[cfg(feature = "compute")]
use relic_render::{GpuContextOptions, SsaoConfig, TaaConfig, supports_gpu_timings};

#[cfg(feature = "compute")]
fn avg_rgb(rgba: &[u8], w: u32, h: u32, pt: [f32; 2], radius: i32) -> [f32; 3] {
    let cx = pt[0].floor() as i32;
    let cy = pt[1].floor() as i32;
    let mut sum = [0.0_f32; 3];
    let mut n = 0.0_f32;
    for dy in -radius..=radius {
        for dx in -radius..=radius {
            let x = (cx + dx).clamp(0, w as i32 - 1) as u32;
            let y = (cy + dy).clamp(0, h as i32 - 1) as u32;
            let i = ((y * w + x) * 4) as usize;
            sum[0] += f32::from(rgba[i]);
            sum[1] += f32::from(rgba[i + 1]);
            sum[2] += f32::from(rgba[i + 2]);
            n += 1.0;
        }
    }
    [sum[0] / n, sum[1] / n, sum[2] / n]
}

#[cfg(feature = "compute")]
fn luma(rgb: [f32; 3]) -> f32 {
    0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
}

fn minimal_post() -> PostProcessConfig {
    PostProcessConfig::new()
        .without_ssao()
        .without_bloom()
        .without_fxaa()
        .with_tone_mapping(ToneMapping::Aces)
}

#[test]
fn radiance_cascades_public_api_defaults_and_builders() {
    assert_eq!(MIN_RADIANCE_CASCADES, 3);
    assert_eq!(MAX_RADIANCE_CASCADES, 5);

    let post = PostProcessConfig::default();
    assert!(post.radiance_cascades.is_none());

    let rc = RadianceCascadesConfig::default()
        .with_intensity(1.25)
        .with_cascade_count(5)
        .with_probe_spacing(6.0)
        .with_ray_step_scale(0.8)
        .with_max_distance(18.0)
        .with_sky_intensity(0.25);
    assert!(rc.active());
    assert!((rc.intensity - 1.25).abs() < 1e-6);
    assert_eq!(rc.cascade_count, 5);
    assert!((rc.probe_spacing - 6.0).abs() < 1e-6);
    assert!((rc.ray_step_scale - 0.8).abs() < 1e-6);
    assert!((rc.max_distance - 18.0).abs() < 1e-6);
    assert!((rc.sky_intensity - 0.25).abs() < 1e-6);

    let enabled = post.with_radiance_cascades(rc);
    assert_eq!(enabled.radiance_cascades, Some(rc));
    assert!(
        enabled
            .without_radiance_cascades()
            .radiance_cascades
            .is_none()
    );
}

#[test]
fn radiance_cascades_none_is_zero_cost_noop_and_fallback_is_clean() {
    let cfg = minimal_post();
    assert!(cfg.radiance_cascades.is_none());

    let Ok(gpu) = GpuContext::headless() else {
        return;
    };
    let (w, h) = (128_u32, 96_u32);
    let out = OffscreenTarget::new(
        &gpu.device,
        w,
        h,
        TargetFormats {
            samples: 1,
            ..TargetFormats::default()
        },
    );
    let mut composer = EffectComposer::with_config(&gpu.device, w, h, 1, cfg);
    let mut renderer = Renderer::new(&gpu.device, composer.hdr_formats());

    let mut scene = Scene::new()
        .with_background(0x05070a)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.45));
    scene.add_mesh(
        Mesh::new(BoxGeometry::new(1.4, 1.4, 1.4), StandardMaterial::gold())
            .with_xyz(0.0, 0.0, -4.0),
    );
    let cam = PerspectiveCamera::new(0.8, w as f32 / h as f32, 0.1, 50.0)
        .look_at(Vec3::ZERO, Vec3::new(0.0, 0.0, -4.0));

    renderer.render_with_composer(&mut composer, &gpu.device, &gpu.queue, &scene, &cam, &out);
    let pixels_none = out.read_rgba(&gpu.device, &gpu.queue).expect("readback");

    assert!(!composer.has_radiance_cascades_attachments());
    assert!(!composer.has_lazy_stage_pipelines());
    assert!(!composer.needs_scene_depth());
    assert_eq!(composer.estimated_post_attachment_bytes(), 0);

    // Without `--features compute`, enabling `radiance_cascades` must gracefully fall back to a
    // zero-cost no-op producing bit-identical pixels and zero GPU allocations.
    #[cfg(not(feature = "compute"))]
    {
        composer.set_config(cfg.with_radiance_cascades(RadianceCascadesConfig::new()));
        renderer.render_with_composer(&mut composer, &gpu.device, &gpu.queue, &scene, &cam, &out);
        let pixels_fallback = out.read_rgba(&gpu.device, &gpu.queue).expect("readback");
        assert!(!composer.has_radiance_cascades_attachments());
        assert!(!composer.has_lazy_stage_pipelines());
        assert_eq!(composer.estimated_post_attachment_bytes(), 0);
        assert_eq!(pixels_none, pixels_fallback);
    }
    let _ = pixels_none;
}

#[cfg(feature = "compute")]
#[test]
fn radiance_cascades_transfers_noise_free_colored_bounce_from_emissive_wall_at_1x_and_4x_msaa() {
    let Ok(gpu) = GpuContext::headless_compute() else {
        return;
    };
    let (w, h) = (192_u32, 144_u32);
    let out = OffscreenTarget::new(
        &gpu.device,
        w,
        h,
        TargetFormats {
            samples: 1,
            ..TargetFormats::default()
        },
    );

    // Zero direct/ambient light room: a bright red emissive left wall (`x = -1.3`), a neutral
    // white floor (`y = 0`), and a neutral white right wall (`x = 1.5`).
    let mut scene = Scene::new()
        .with_background(0x000000)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.0))
        .with_directional_light(DirectionalLight::new(Vec3::Y, 0.0))
        .with_environment_intensity(0.0)
        .with_studio_fill_intensity(0.0);

    let neutral = StandardMaterial::dielectric([0.85, 0.85, 0.85], 0.92);
    let red_emissive = StandardMaterial::dielectric([1.0, 0.05, 0.03], 0.9).with_emissive(3.5);

    // Floor (`y = 0`).
    scene.add_mesh(Mesh::new(PlaneGeometry::new(8.0, 8.0), neutral));
    // Left bright red wall (`x = -1.3`, inner face at `x = -1.2`).
    scene.add_mesh(
        Mesh::new(BoxGeometry::new(0.2, 3.0, 6.0), red_emissive).with_xyz(-1.3, 1.5, 0.0),
    );
    // Right neutral wall (`x = 1.5`, inner face at `x = 1.4`) to verify cross-room bounce.
    scene.add_mesh(Mesh::new(BoxGeometry::new(0.2, 3.0, 6.0), neutral).with_xyz(1.5, 1.5, 0.0));

    let cam = PerspectiveCamera::new(0.85, w as f32 / h as f32, 0.1, 40.0)
        .look_at(Vec3::new(0.1, 2.1, 3.8), Vec3::new(0.0, 0.7, -0.4));

    let near_floor_pt = cam
        .project_to_screen(Vec3::new(-0.75, 0.0, -0.2), w as f32, h as f32)
        .expect("near floor in view");
    let mid_floor_pt = cam
        .project_to_screen(Vec3::new(0.15, 0.0, -0.2), w as f32, h as f32)
        .expect("mid floor in view");
    let far_floor_pt = cam
        .project_to_screen(Vec3::new(1.0, 0.0, -0.2), w as f32, h as f32)
        .expect("far floor in view");
    let right_wall_pt = cam
        .project_to_screen(Vec3::new(1.4, 0.9, -0.4), w as f32, h as f32)
        .expect("right wall in view");

    for samples in [1_u32, 4_u32] {
        let base_cfg = minimal_post();
        let mut composer = EffectComposer::with_config(&gpu.device, w, h, samples, base_cfg);
        let mut renderer = Renderer::new(&gpu.device, out.formats());

        renderer.render_with_composer(&mut composer, &gpu.device, &gpu.queue, &scene, &cam, &out);
        let off = out.read_rgba(&gpu.device, &gpu.queue).expect("readback");

        let near_off = avg_rgb(&off, w, h, near_floor_pt, 1);
        let wall_off = avg_rgb(&off, w, h, right_wall_pt, 1);
        assert!(
            luma(near_off) < 1.5 && luma(wall_off) < 1.5,
            "{samples}x MSAA: neutral floor/wall without GI must be dark, got floor={near_off:?}, wall={wall_off:?}"
        );

        let rc_cfg = RadianceCascadesConfig::new()
            .with_intensity(1.2)
            .with_cascade_count(4)
            .with_probe_spacing(4.0)
            .with_max_distance(12.0)
            .with_sky_intensity(0.0);
        composer.set_config(base_cfg.with_radiance_cascades(rc_cfg));

        renderer.render_with_composer(&mut composer, &gpu.device, &gpu.queue, &scene, &cam, &out);
        let on_frame0 = out.read_rgba(&gpu.device, &gpu.queue).expect("readback");
        assert!(composer.has_radiance_cascades_attachments());
        assert!(composer.needs_scene_depth());
        assert!(composer.estimated_post_attachment_bytes() > 0);

        // Stateless determinism: rendering a second frame must match frame 0 bit-for-bit.
        renderer.render_with_composer(&mut composer, &gpu.device, &gpu.queue, &scene, &cam, &out);
        let on_frame1 = out.read_rgba(&gpu.device, &gpu.queue).expect("readback");
        assert_eq!(
            on_frame0, on_frame1,
            "{samples}x MSAA: Radiance Cascades must be 100% deterministic across frames"
        );

        let near_on = avg_rgb(&on_frame0, w, h, near_floor_pt, 1);
        let mid_on = avg_rgb(&on_frame0, w, h, mid_floor_pt, 1);
        let far_on = avg_rgb(&on_frame0, w, h, far_floor_pt, 1);
        let wall_on = avg_rgb(&on_frame0, w, h, right_wall_pt, 1);

        assert!(
            near_on[0] > 35.0 && near_on[0] > near_on[1] * 3.5 && near_on[0] > near_on[2] * 3.5,
            "{samples}x MSAA: neutral floor near red wall must receive strong red bounce, got {near_on:?}"
        );
        assert!(
            near_on[0] > mid_on[0] && mid_on[0] > far_on[0] && far_on[0] > 6.0,
            "{samples}x MSAA: red bounce must decay smoothly across floor (near={:.1}, mid={:.1}, far={:.1})",
            near_on[0],
            mid_on[0],
            far_on[0],
        );
        assert!(
            wall_on[0] > 14.0 && wall_on[0] > wall_on[2] * 3.0,
            "{samples}x MSAA: opposite right wall must receive cross-room red bounce, got {wall_on:?}"
        );

        // Zero-noise check on single frame: measure 2nd-order Laplacian jitter across a 16-pixel
        // horizontal strip on the neutral floor between `near_floor_pt` and `mid_floor_pt`.
        let strip_y = ((near_floor_pt[1] + mid_floor_pt[1]) * 0.5).round() as u32;
        let x_start = (near_floor_pt[0].round() as u32) + 2;
        let x_end = (mid_floor_pt[0].round() as u32).saturating_sub(2);
        assert!(x_end > x_start + 6);
        let mut max_laplacian = 0.0_f32;
        for x in (x_start + 1)..x_end {
            let r_prev = f32::from(on_frame0[((strip_y * w + (x - 1)) * 4) as usize]);
            let r_cur = f32::from(on_frame0[((strip_y * w + x) * 4) as usize]);
            let r_next = f32::from(on_frame0[((strip_y * w + (x + 1)) * 4) as usize]);
            let lap = (r_cur - 0.5 * (r_prev + r_next)).abs();
            max_laplacian = max_laplacian.max(lap);
        }
        assert!(
            max_laplacian <= 4.0,
            "{samples}x MSAA: single-frame Radiance Cascades bounce must be smooth and noise-free (max 2nd-diff={max_laplacian:.2})"
        );

        // Disabling `radiance_cascades` must immediately free all GPU targets and restore dark output.
        composer.set_config(base_cfg.without_radiance_cascades());
        assert!(!composer.has_radiance_cascades_attachments());
        assert_eq!(composer.estimated_post_attachment_bytes(), 0);
        renderer.render_with_composer(&mut composer, &gpu.device, &gpu.queue, &scene, &cam, &out);
        let restored = out.read_rgba(&gpu.device, &gpu.queue).expect("readback");
        assert_eq!(off, restored);
    }
}

#[cfg(feature = "compute")]
#[test]
fn radiance_cascades_bounces_spotlight_lit_non_emissive_wall_and_respects_occluders() {
    let Ok(gpu) = GpuContext::headless_compute() else {
        return;
    };
    let (w, h) = (192_u32, 144_u32);
    let out = OffscreenTarget::new(
        &gpu.device,
        w,
        h,
        TargetFormats {
            samples: 1,
            ..TargetFormats::default()
        },
    );

    // Non-emissive cobalt-blue back wall illuminated by a tight spotlight aimed strictly at the
    // upper wall (`y = 1.6, z = -1.5`), so the neutral floor (`y = 0, z > -1.0`) receives zero
    // direct spotlight illumination. An opaque dark blocker box shields the right side (`x > 0.35`)
    // of the floor while leaving the left side (`x < -0.35`) open to the blue wall.
    let mut scene = Scene::new()
        .with_background(0x000000)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.0))
        .with_directional_light(DirectionalLight::new(Vec3::Y, 0.0))
        .with_environment_intensity(0.0)
        .with_studio_fill_intensity(0.0);

    let neutral_floor = StandardMaterial::dielectric([0.85, 0.85, 0.85], 0.92);
    let blue_wall = StandardMaterial::dielectric([0.05, 0.20, 0.96], 0.85);
    let dark_blocker = StandardMaterial::dielectric([0.02, 0.02, 0.02], 0.95);

    scene.add_mesh(Mesh::new(PlaneGeometry::new(8.0, 8.0), neutral_floor));
    scene.add_mesh(Mesh::new(BoxGeometry::new(5.0, 3.2, 0.2), blue_wall).with_xyz(0.0, 1.6, -1.6));
    // Opaque black shield wall blocking the right half of the floor (`x in [0.1, 2.5]`) from the
    // blue back wall.
    scene.add_mesh(
        Mesh::new(BoxGeometry::new(2.4, 2.2, 0.25), dark_blocker).with_xyz(1.3, 1.1, -0.95),
    );

    // Tight spotlight shining solely onto the left/center upper blue wall (`z = -1.5, y = 1.5`).
    scene.add_spot_light(SpotLight::look_at(
        Vec3::new(-0.6, 1.5, 0.6),
        Vec3::new(-0.6, 1.5, -1.5),
        0xffffff,
        28.0,
        6.0,
        0.42,
    ));

    let cam = PerspectiveCamera::new(0.85, w as f32 / h as f32, 0.1, 40.0)
        .look_at(Vec3::new(0.0, 2.4, 3.2), Vec3::new(0.0, 0.6, -0.6));

    let open_floor_pt = cam
        .project_to_screen(Vec3::new(-0.65, 0.0, -0.35), w as f32, h as f32)
        .expect("open floor in view");
    let shielded_floor_pt = cam
        .project_to_screen(Vec3::new(1.15, 0.0, -0.25), w as f32, h as f32)
        .expect("shielded floor in view");

    let base_cfg = minimal_post();
    let mut composer = EffectComposer::with_config(&gpu.device, w, h, 1, base_cfg);
    let mut renderer = Renderer::new(&gpu.device, out.formats());

    renderer.render_with_composer(&mut composer, &gpu.device, &gpu.queue, &scene, &cam, &out);
    let off = out.read_rgba(&gpu.device, &gpu.queue).expect("readback");
    let open_off = avg_rgb(&off, w, h, open_floor_pt, 1);
    assert!(
        luma(open_off) < 2.0,
        "floor outside spotlight cone must have zero direct illumination, got {open_off:?}"
    );

    for cascades in MIN_RADIANCE_CASCADES..=MAX_RADIANCE_CASCADES {
        let rc_cfg = RadianceCascadesConfig::new()
            .with_intensity(1.4)
            .with_cascade_count(cascades)
            .with_max_distance(10.0)
            .with_sky_intensity(0.0);
        composer.set_config(base_cfg.with_radiance_cascades(rc_cfg));
        renderer.render_with_composer(&mut composer, &gpu.device, &gpu.queue, &scene, &cam, &out);
        let on = out.read_rgba(&gpu.device, &gpu.queue).expect("readback");

        let open_on = avg_rgb(&on, w, h, open_floor_pt, 1);
        let shielded_on = avg_rgb(&on, w, h, shielded_floor_pt, 1);

        assert!(
            open_on[2] > 24.0 && open_on[2] > open_on[0] * 2.5,
            "cascades={cascades}: directly-lit blue wall must bounce blue GI onto shadowed floor, got {open_on:?}"
        );
        assert!(
            shielded_on[2] + 12.0 < open_on[2],
            "cascades={cascades}: dark shield wall must block blue bounce on shielded floor (open_b={:.1}, shielded_b={:.1})",
            open_on[2],
            shielded_on[2],
        );
    }
}

#[cfg(feature = "compute")]
#[test]
fn radiance_cascades_composes_with_ssao_taa_and_warm_pipelines_and_measures_gpu_timings() {
    let options = GpuContextOptions::new()
        .with_compute(true)
        .with_gpu_timings(true);
    let Ok(gpu) = GpuContext::headless_with(options) else {
        return;
    };

    let cfg = PostProcessConfig::new()
        .with_ssao(SsaoConfig::default().with_half_res(true))
        .with_taa(TaaConfig::new())
        .with_radiance_cascades(RadianceCascadesConfig::new());

    // 1. Verify incremental `warm_pipelines` compiles Radiance Cascades without drawing a frame.
    {
        let mut warm_comp = EffectComposer::with_config(&gpu.device, 64, 64, 4, cfg);
        let fmt = wgpu::TextureFormat::Rgba8UnormSrgb;
        let total =
            warm_comp.warm_pipelines(&gpu.device, fmt, relic_render::DEPTH_FORMAT, 4, &cfg, 16);
        assert!(total >= 3);
        assert!(warm_comp.has_lazy_stage_pipelines());
        assert_eq!(
            warm_comp.warm_pipelines(&gpu.device, fmt, relic_render::DEPTH_FORMAT, 4, &cfg, 16),
            0,
            "warm_pipelines must be idempotent once Radiance Cascades is warm"
        );
    }

    // 2. Measure GPU pass timings via `GpuTimings` at 1080p (1920x1080) and 1440p (2560x1440).
    if !supports_gpu_timings(&gpu.device) {
        return;
    }

    let mut scene = Scene::new()
        .with_background(0x0a0d14)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.25))
        .with_directional_light(
            DirectionalLight::new(Vec3::new(-0.5, 0.9, 0.4), 1.6).with_cast_shadow(true),
        );
    scene.add_mesh(Mesh::new(
        PlaneGeometry::new(16.0, 16.0),
        StandardMaterial::dielectric([0.82, 0.82, 0.82], 0.9),
    ));
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(0.4, 3.5, 8.0),
            StandardMaterial::dielectric([0.92, 0.18, 0.10], 0.8).with_emissive(1.5),
        )
        .with_xyz(-2.2, 1.75, 0.0),
    );
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(1.4, 1.8, 1.4),
            StandardMaterial::dielectric([0.85, 0.85, 0.88], 0.7),
        )
        .with_xyz(0.4, 0.9, -0.5),
    );

    for (w, h, label) in [(1920_u32, 1080_u32, "1080p"), (2560_u32, 1440_u32, "1440p")] {
        let out = OffscreenTarget::new(
            &gpu.device,
            w,
            h,
            TargetFormats {
                samples: 1,
                ..TargetFormats::default()
            },
        );
        let mut composer = EffectComposer::with_config(&gpu.device, w, h, 4, cfg);
        let mut renderer = Renderer::new(&gpu.device, out.formats());
        assert!(renderer.set_gpu_timings(&gpu.queue, true));

        let cam = PerspectiveCamera::new(0.75, w as f32 / h as f32, 0.1, 60.0)
            .look_at(Vec3::new(1.8, 2.4, 5.2), Vec3::new(-0.3, 1.0, 0.0));

        let mut samples_ms = Vec::new();
        for _ in 0..10 {
            renderer.render_with_composer(
                &mut composer,
                &gpu.device,
                &gpu.queue,
                &scene,
                &cam,
                &out,
            );
            #[expect(
                clippy::let_underscore_must_use,
                reason = "test waits for GPU submission before reading async timestamp queries"
            )]
            let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
            if let Some(timings) = renderer.gpu_timings()
                && let Some(ms) = timings.pass_ms("radiance cascades")
                && ms > 0.0
            {
                samples_ms.push((ms, timings.total_ms()));
            }
        }
        assert!(
            !samples_ms.is_empty(),
            "{label}: GpuTimings must report `radiance cascades` pass_ms"
        );
        samples_ms.sort_by(|a, b| a.0.total_cmp(&b.0));
        let (rc_median, total_median) = samples_ms[samples_ms.len() / 2];
        eprintln!(
            "[GpuTimings {label} 4x MSAA] radiance cascades median = {rc_median:.3} ms (frame total = {total_median:.3} ms, n={})",
            samples_ms.len()
        );
    }
}
