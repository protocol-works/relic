//! GPU regression and Metal latency tests for the `512 × 512` `R16Float` procedural volumetric
//! cloud shadow map (`clouds:shadow`), cloud-shadowed 3D froxel volumetric god-rays, and
//! Spatiotemporal Blue-Noise (`STBN`) volumetric sampling.

#![cfg(all(feature = "volumetric-clouds", feature = "volumetric-fog"))]

use glam::{Vec2, Vec3};
use relic_core::{
    AmbientLight, BoxGeometry, DirectionalLight, Mesh, PerspectiveCamera, Scene, StandardMaterial,
    VolumetricCloudConfig, VolumetricFogConfig,
};
#[cfg(feature = "postfx-extended")]
use relic_render::LightShaftConfig;
use relic_render::{
    CLOUD_SHADOW_MAP_FORMAT, CLOUD_SHADOW_MAP_SIZE, EffectComposer, GpuContext, GpuContextOptions,
    OffscreenTarget, PostProcessConfig, Renderer, STBN_LUT_SIZE, TargetFormats, ToneMapping,
    stbn_tile_rgba8,
};

fn minimal_post(exposure: f32) -> PostProcessConfig {
    PostProcessConfig::new()
        .without_ssao()
        .without_bloom()
        .without_fxaa()
        .with_exposure(exposure)
        .with_tone_mapping(ToneMapping::None)
}

fn pixel_luma(rgba: &[u8], w: u32, x: u32, y: u32) -> f32 {
    let idx = ((y * w + x) * 4) as usize;
    0.2126 * f32::from(rgba[idx])
        + 0.7152 * f32::from(rgba[idx + 1])
        + 0.0722 * f32::from(rgba[idx + 2])
}

#[test]
fn stbn_constants_and_cloud_shadow_constants_match_contract() {
    assert_eq!(CLOUD_SHADOW_MAP_SIZE, 512);
    assert_eq!(CLOUD_SHADOW_MAP_FORMAT, wgpu::TextureFormat::R16Float);
    assert_eq!(STBN_LUT_SIZE, 64);
    assert_eq!(stbn_tile_rgba8().len(), 64 * 64 * 4);
}

#[test]
fn cloud_shadow_map_carves_crepuscular_god_rays_in_froxel_fog_and_drifts_with_wind() {
    let options = GpuContextOptions::new().with_compute(true);
    let Ok(gpu) = GpuContext::headless_with(options) else {
        return;
    };

    let (w, h) = (192_u32, 128_u32);
    let out = OffscreenTarget::new(&gpu.device, w, h, TargetFormats::single_sample());
    let mut composer = EffectComposer::with_config(&gpu.device, w, h, 1, minimal_post(0.45));
    let mut renderer = Renderer::new(&gpu.device, composer.hdr_formats());

    // Dark matte backdrop wall at z = -55 m so foreground pixels isolate pure 3D froxel fog
    // in-scattering across a 110 m horizontal span without direct sky cloud pixels confounding it.
    let mut scene = Scene::new()
        .with_background(0x020305)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.04))
        .with_directional_light(
            DirectionalLight::new(Vec3::new(0.35, 0.42, 0.84).normalize(), 3.2)
                .with_color_hex(0xffcf88)
                .with_cast_shadow(true),
        )
        .with_volumetric_fog(
            VolumetricFogConfig::new()
                .with_density(0.032)
                .with_height_falloff(0.02)
                .with_base_height(-4.0)
                .with_anisotropy(0.62)
                .with_sun_scatter(2.4)
                .with_ambient_scatter(0.08)
                .with_max_distance(70.0)
                .with_temporal_blend(0.0),
        );
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(180.0, 90.0, 1.0),
            StandardMaterial::new([0.02, 0.02, 0.025], 0.0, 0.95),
        )
        .with_xyz(0.0, 12.0, -56.0)
        .with_cast_shadow(false),
    );

    let cam = PerspectiveCamera::new(0.95, w as f32 / h as f32, 0.2, 120.0)
        .look_at(Vec3::new(0.0, 4.0, 12.0), Vec3::new(0.0, 6.0, -45.0));

    // 1. Render with clouds enabled but `shadow_strength = 0.0` (unshadowed uniform fog baseline).
    scene.set_volumetric_clouds(Some(
        VolumetricCloudConfig::new()
            .with_coverage(0.58)
            .with_density(1.45)
            .with_shadow_strength(0.0)
            .with_surface_shadow(0.0),
    ));
    renderer.render_with_composer(&mut composer, &gpu.device, &gpu.queue, &scene, &cam, &out);
    assert!(composer.cloud_shadow_view().is_none());
    let px_unshadowed = out.read_rgba(&gpu.device, &gpu.queue).expect("readback");

    // 2. Enable `512x512` `R16Float` cloud shadows (`shadow_strength = 0.92`, `shadow_scale = 22.0`).
    let shadowed_clouds = VolumetricCloudConfig::new()
        .with_coverage(0.58)
        .with_density(1.45)
        .with_shadow_strength(0.92)
        .with_shadow_extent(180.0)
        .with_shadow_scale(22.0)
        .with_surface_shadow(0.45)
        .with_wind_direction(Vec2::new(1.0, 0.25))
        .with_wind_speed(18.0);
    scene.set_volumetric_clouds(Some(shadowed_clouds));
    scene.time = 0.0;
    renderer.render_with_composer(&mut composer, &gpu.device, &gpu.queue, &scene, &cam, &out);
    assert!(composer.cloud_shadow_view().is_some());
    let px_shadowed_t0 = out.read_rgba(&gpu.device, &gpu.queue).expect("readback");

    // 3. Advance wind time by 3.5 s: cloud-shadowed god-ray shafts must sweep across the fog.
    scene.time = 3.5;
    renderer.render_with_composer(&mut composer, &gpu.device, &gpu.queue, &scene, &cam, &out);
    let px_shadowed_t1 = out.read_rgba(&gpu.device, &gpu.queue).expect("readback");

    let scanline_stats = |px: &[u8]| -> (f32, f32, f32) {
        let mut vals = Vec::with_capacity((w - 24) as usize);
        for x in 12..(w - 12) {
            vals.push(pixel_luma(px, w, x, h / 2));
        }
        let mean = vals.iter().sum::<f32>() / (vals.len() as f32);
        let var = vals.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / (vals.len() as f32);
        let min_v = vals.iter().copied().fold(f32::INFINITY, f32::min);
        let max_v = vals.iter().copied().fold(0.0_f32, f32::max);
        (mean, var.sqrt(), max_v - min_v)
    };

    let (mean_u, std_u, span_u) = scanline_stats(&px_unshadowed);
    let (mean_s, std_s, span_s) = scanline_stats(&px_shadowed_t0);

    let mut drift_diff = 0.0_f32;
    for y in 20..(h - 20) {
        for x in 12..(w - 12) {
            drift_diff +=
                (pixel_luma(&px_shadowed_t1, w, x, y) - pixel_luma(&px_shadowed_t0, w, x, y)).abs();
        }
    }

    assert!(
        mean_s < mean_u - 4.0,
        "cloud shadows must attenuate mean scattered fog radiance (shadowed={mean_s:.2} vs unshadowed={mean_u:.2})"
    );
    assert!(
        std_s > std_u * 1.6 + 2.0 && span_s > span_u + 8.0,
        "drifting cloud gaps must carve high-contrast god-ray shafts across the fog (std {std_s:.2} vs {std_u:.2}, span {span_s:.2} vs {span_u:.2})"
    );
    assert!(
        drift_diff > 1_200.0,
        "wind advection must sweep cloud-shadowed god-rays across scene.time (drift_diff={drift_diff:.1})"
    );

    // 4. Clearing clouds releases the cloud shadow view cleanly.
    scene.set_volumetric_clouds(None);
    renderer.render_with_composer(&mut composer, &gpu.device, &gpu.queue, &scene, &cam, &out);
    assert!(composer.cloud_shadow_view().is_none());
}

#[cfg(feature = "postfx-extended")]
#[test]
fn stbn_temporal_light_shafts_converge_rapidly_with_reduced_banding_variance() {
    let Ok(gpu) = GpuContext::headless() else {
        return;
    };
    let (w, h) = (192_u32, 128_u32);
    let out = OffscreenTarget::new(&gpu.device, w, h, TargetFormats::single_sample());

    // Low step count (`10` steps) intentionally stresses raymarch start-offset dither across
    // sharp colonnade pillar shadow edges so 1-frame vs 4-frame STBN convergence is clear.
    let shaft_cfg_1f = LightShaftConfig::new()
        .with_density(0.55)
        .with_intensity(2.2)
        .with_steps(10)
        .with_anisotropy(0.60)
        .with_max_distance(42.0)
        .with_temporal(false);
    let shaft_cfg_4f = shaft_cfg_1f.with_temporal(true);

    let mut scene = Scene::new()
        .with_background(0x04060a)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.05))
        .with_directional_light(
            DirectionalLight::new(Vec3::new(0.18, 0.35, -0.92).normalize(), 3.0)
                .with_color_hex(0xffcc80)
                .with_cast_shadow(true),
        );
    let pillar_mat = StandardMaterial::new([0.08, 0.08, 0.09], 0.0, 0.9);
    for i in -3..=3 {
        scene.add_mesh(
            Mesh::new(BoxGeometry::new(0.85, 14.0, 0.85), pillar_mat).with_xyz(
                i as f32 * 2.4,
                4.0,
                -10.0,
            ),
        );
    }
    scene.add_mesh(
        Mesh::new(BoxGeometry::new(40.0, 1.0, 40.0), pillar_mat)
            .with_xyz(0.0, -2.0, -10.0)
            .with_cast_shadow(false),
    );

    let cam = PerspectiveCamera::new(0.82, w as f32 / h as f32, 0.2, 80.0)
        .look_at(Vec3::new(0.0, 2.2, 6.5), Vec3::new(0.0, 3.0, -10.0));

    let mut comp_1f = EffectComposer::with_config(
        &gpu.device,
        w,
        h,
        1,
        minimal_post(0.45).with_light_shafts(shaft_cfg_1f),
    );
    let mut renderer = Renderer::new(&gpu.device, comp_1f.hdr_formats());
    renderer.render_with_composer(&mut comp_1f, &gpu.device, &gpu.queue, &scene, &cam, &out);
    let px_1f = out.read_rgba(&gpu.device, &gpu.queue).expect("read 1f");

    let mut comp_4f = EffectComposer::with_config(
        &gpu.device,
        w,
        h,
        1,
        minimal_post(0.45).with_light_shafts(shaft_cfg_4f),
    );
    for _ in 0..4 {
        renderer.render_with_composer(&mut comp_4f, &gpu.device, &gpu.queue, &scene, &cam, &out);
    }
    let px_4f = out.read_rgba(&gpu.device, &gpu.queue).expect("read 4f");

    // Measure high-frequency 2D discrete Laplacian roughness across the lit shaft region.
    let laplacian_energy = |px: &[u8]| -> f64 {
        let mut sum = 0.0_f64;
        for y in 20..(h - 20) {
            for x in 20..(w - 20) {
                let c = f64::from(pixel_luma(px, w, x, y));
                let neighbors = f64::from(
                    pixel_luma(px, w, x - 1, y)
                        + pixel_luma(px, w, x + 1, y)
                        + pixel_luma(px, w, x, y - 1)
                        + pixel_luma(px, w, x, y + 1),
                ) * 0.25;
                let lap = c - neighbors;
                sum += lap * lap;
            }
        }
        sum / f64::from((w - 40) * (h - 40))
    };

    let e_1f = laplacian_energy(&px_1f);
    let e_4f = laplacian_energy(&px_4f);
    assert!(
        e_4f < e_1f * 0.85,
        "4-frame STBN temporal accumulation must reduce high-frequency shaft noise/banding (4f={e_4f:.4} vs 1f={e_1f:.4})"
    );
}

#[test]
fn cloud_shadow_map_and_froxel_godrays_1600x900_gpu_latency_benchmark() {
    let options = GpuContextOptions::new()
        .with_compute(true)
        .with_gpu_timings(true);
    let Ok(gpu) = GpuContext::headless_with(options) else {
        return;
    };

    let (w, h) = (1600_u32, 900_u32);
    let out = OffscreenTarget::new(&gpu.device, w, h, TargetFormats::single_sample());
    let mut composer = EffectComposer::with_config(&gpu.device, w, h, 1, minimal_post(0.5));
    let mut renderer = Renderer::new(&gpu.device, composer.hdr_formats());
    let timed = renderer.set_gpu_timings(&gpu.queue, true)
        && renderer.set_detailed_gpu_timings(&gpu.queue, true);

    let mut scene = Scene::new()
        .with_background(0x0c1018)
        .with_directional_light(
            DirectionalLight::new(Vec3::new(0.45, 0.32, -0.83).normalize(), 2.8)
                .with_cast_shadow(true),
        )
        .with_volumetric_clouds(
            VolumetricCloudConfig::new()
                .with_coverage(0.58)
                .with_density(1.25)
                .with_shadow_strength(0.88),
        )
        .with_volumetric_fog(
            VolumetricFogConfig::new()
                .with_density(0.024)
                .with_sun_scatter(1.8),
        );
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(30.0, 1.0, 30.0),
            StandardMaterial::from_hex(0x6e6456),
        )
        .with_xyz(0.0, -1.0, -12.0),
    );
    let cam = PerspectiveCamera::new(0.8, w as f32 / h as f32, 0.2, 200.0)
        .look_at(Vec3::new(0.0, 2.5, 8.0), Vec3::new(0.0, 4.0, -18.0));

    let mut shadow_samples = Vec::new();
    let mut fog_samples = Vec::new();
    for frame in 0..24_u32 {
        scene.time = frame as f32 * (1.0 / 60.0);
        renderer.render_with_composer(&mut composer, &gpu.device, &gpu.queue, &scene, &cam, &out);
        gpu.device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll");
        if timed
            && frame >= 6
            && let Some(t) = renderer.gpu_timings()
        {
            if let Some(ms) = t.pass_ms("clouds:shadow") {
                shadow_samples.push(ms);
            }
            let fog_ms = t.pass_ms("froxel fog:inject").unwrap_or(0.0)
                + t.pass_ms("froxel fog:temporal").unwrap_or(0.0)
                + t.pass_ms("froxel fog:integrate").unwrap_or(0.0)
                + t.pass_ms("froxel fog:composite").unwrap_or(0.0);
            if fog_ms > 0.0 {
                fog_samples.push(fog_ms);
            }
        }
    }

    if !shadow_samples.is_empty() {
        shadow_samples.sort_by(f64::total_cmp);
        let med_shadow = shadow_samples[shadow_samples.len() / 2];
        let p90_shadow = shadow_samples[(shadow_samples.len() * 9) / 10];
        fog_samples.sort_by(f64::total_cmp);
        let med_fog = fog_samples
            .get(fog_samples.len() / 2)
            .copied()
            .unwrap_or(0.0);
        eprintln!(
            "[cloud_godrays_stbn 1600x900] 512x512 R16Float cloud_shadow: median={med_shadow:.3} ms, p90={p90_shadow:.3} ms | froxel_fog+STBN: median={med_fog:.3} ms"
        );
        let is_cpu_adapter = gpu.adapter.get_info().device_type == wgpu::DeviceType::Cpu;
        if !is_cpu_adapter {
            let budget_ms = if cfg!(debug_assertions) { 1.0 } else { 0.15 };
            assert!(
                med_shadow < budget_ms,
                "512x512 R16Float cloud shadow map median latency {med_shadow:.3} ms exceeded {budget_ms:.2} ms budget"
            );
        }
    }
}
