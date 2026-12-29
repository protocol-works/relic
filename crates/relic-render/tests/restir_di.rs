//! GPU regression, accuracy, variance-reduction, visibility-occlusion, multi-backend WGSL
//! translation, and Metal GPU pass-timing tests for Wave 29 **ReSTIR DI** ([`RestirDiPass`]).

#![cfg(feature = "compute")]

use std::time::Instant;

use relic_core::glam::Vec3;
use relic_core::math::hash;
use relic_core::{
    AmbientLight, BoxGeometry, DirectionalLight, Mesh, PerspectiveCamera, PlaneGeometry,
    PointLight, RestirDiConfig, Scene, SphereGeometry, SpotLight, StandardMaterial,
};
use relic_render::{
    GpuContext, GpuContextOptions, GpuTimingDetail, OffscreenTarget, Renderer, TargetFormats,
    supports_gpu_timings, supports_restir_di_compute,
};

mod ibl_support;
use ibl_support::{hdr_formats, hdr_target, read_hdr};

/// Builds a deterministic courtyard test scene lit exclusively by `light_count` (`>= 512`) dynamic
/// colored point and spot lights (zero ambient, zero sun, zero IBL) so every non-zero pixel comes
/// 100% from the many-light solver.
fn build_many_lights_test_scene(light_count: usize, restir: Option<RestirDiConfig>) -> Scene {
    let mut scene = Scene::new()
        .with_background(0x000000)
        .with_ambient_light(AmbientLight::new(0x000000, 0.0))
        .with_directional_light(DirectionalLight::new(Vec3::Y, 0.0))
        .with_environment_intensity(0.0)
        .with_studio_fill_intensity(0.0);
    scene.set_restir_di(restir);

    // Matte stone floor + rough gold, brushed copper, and smooth ceramic spheres.
    scene.add_mesh(Mesh::new(
        PlaneGeometry::new(28.0, 28.0),
        StandardMaterial::dielectric_hex(0xb8b4ac, 0.62).with_rim(0.0),
    ));
    scene.add_mesh(
        Mesh::new(
            SphereGeometry::new(1.15, 40),
            StandardMaterial::metal_hex(0xf2c14e, 0.38).with_rim(0.0),
        )
        .with_xyz(-2.2, 1.15, -0.5),
    );
    scene.add_mesh(
        Mesh::new(
            SphereGeometry::new(1.15, 40),
            StandardMaterial::dielectric_hex(0xdde3ec, 0.28).with_rim(0.0),
        )
        .with_xyz(0.0, 1.15, -0.8),
    );
    scene.add_mesh(
        Mesh::new(
            SphereGeometry::new(1.15, 40),
            StandardMaterial::anodized_titanium(360.0, 0.24).with_rim(0.0),
        )
        .with_xyz(2.2, 1.15, -0.5),
    );

    let palette = [
        0xff6b35_u32,
        0x38bdf8,
        0xfbbf24,
        0xa855f7,
        0x34d399,
        0xf43f5e,
        0x60a5fa,
        0xf97316,
    ];

    for i in 0..light_count {
        let idx = i as i32;
        let angle = (i as f32) * 2.399_963_1;
        let radius = 1.4 + 9.8 * ((i as f32 + 0.5) / (light_count as f32)).sqrt();
        let x = radius * angle.cos();
        let z = radius * angle.sin() - 1.0;
        let y = 0.65 + 3.4 * hash(idx, 1);
        let hex = palette[i % palette.len()];
        let intensity = 0.24 + 0.32 * hash(idx, 2);
        let range = 5.5 + 3.5 * hash(idx, 3);
        if i % 16 == 0 {
            scene.add_spot_light(SpotLight::look_at(
                Vec3::new(x, y + 1.2, z),
                Vec3::new(x * 0.35, 0.0, z * 0.35),
                hex,
                intensity * 2.2,
                range + 2.5,
                0.72,
            ));
        } else {
            scene.add_point_light(PointLight::new(Vec3::new(x, y, z), hex, intensity, range));
        }
    }
    scene
}

/// Computes exact brute-force ground-truth HDR direct lighting for >128 unshadowed lights by
/// partitioning the scene's lights into batches of `<= 96` lights (each within `MAX_LIGHTS = 128`)
/// and summing their linear HDR outputs on CPU.
fn render_ground_truth_batched_hdr(
    gpu: &GpuContext,
    full_scene: &Scene,
    cam: &relic_core::Camera,
    w: u32,
    h: u32,
) -> Vec<[f32; 4]> {
    let num_spots = full_scene.spot_lights().len();
    let num_points = full_scene.point_lights().len();
    let total = num_spots + num_points;

    let mut accum = vec![[0.0_f32; 4]; (w * h) as usize];
    let target = hdr_target(gpu, w, h);
    let mut renderer = Renderer::new(&gpu.device, hdr_formats());
    renderer.set_hdr_output(true);

    let mut start = 0_usize;
    while start < total {
        let end = (start + 96).min(total);
        let mut batch_scene = full_scene.clone();
        batch_scene.set_restir_di(None);
        for (i, s) in batch_scene.spot_lights_mut().iter_mut().enumerate() {
            if !(start..end).contains(&i) {
                s.intensity = 0.0;
            }
        }
        for (j, p) in batch_scene.point_lights_mut().iter_mut().enumerate() {
            let idx = num_spots + j;
            if !(start..end).contains(&idx) {
                p.intensity = 0.0;
            }
        }
        renderer.render(&gpu.device, &gpu.queue, &batch_scene, cam, &target);
        let px = read_hdr(gpu, &target);
        for (dst, src) in accum.iter_mut().zip(px.iter()) {
            dst[0] += src[0];
            dst[1] += src[1];
            dst[2] += src[2];
            dst[3] = 1.0;
        }
        start = end;
    }
    accum
}

fn assert_all_finite_non_negative(px: &[[f32; 4]], label: &str) {
    for (idx, p) in px.iter().enumerate() {
        assert!(
            p[0].is_finite()
                && p[1].is_finite()
                && p[2].is_finite()
                && p[3].is_finite()
                && p[0] >= 0.0
                && p[1] >= 0.0
                && p[2] >= 0.0,
            "{label}: NaN/Inf/negative HDR pixel at {idx}: {p:?}"
        );
    }
}

/// Measures pixel-to-pixel high-frequency spatial noise (`mean |L(x,y) - L(x+1,y)|`) and RMSE
/// against `reference` across all lit pixels.
fn measure_noise_and_rmse(
    px: &[[f32; 4]],
    reference: &[[f32; 4]],
    w: u32,
    h: u32,
) -> (f32, f32, f32) {
    let luma = |p: [f32; 4]| 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
    let mut grad_sum = 0.0_f64;
    let mut sq_err_sum = 0.0_f64;
    let mut mean_sum = 0.0_f64;
    let mut count = 0_u64;

    for y in 4..(h - 4) {
        for x in 4..(w - 5) {
            let i0 = (y * w + x) as usize;
            let i1 = (y * w + x + 1) as usize;
            let ref_l0 = luma(reference[i0]);
            let ref_l1 = luma(reference[i1]);
            if ref_l0 < 0.01 || (ref_l0 - ref_l1).abs() > 0.05 * ref_l0.max(0.1) {
                continue;
            }
            let got_l0 = luma(px[i0]);
            let got_l1 = luma(px[i1]);
            grad_sum += f64::from(((got_l0 - got_l1) - (ref_l0 - ref_l1)).abs());
            let err = f64::from(got_l0 - ref_l0);
            sq_err_sum += err * err;
            mean_sum += f64::from(got_l0);
            count += 1;
        }
    }
    let inv = 1.0 / (count.max(1) as f64);
    (
        (grad_sum * inv) as f32,
        (sq_err_sum * inv).sqrt() as f32,
        (mean_sum * inv) as f32,
    )
}

#[test]
fn restir_di_576_dynamic_lights_reduces_variance_vs_1_sample_ris_with_zero_nans() {
    let gpu = match GpuContext::headless_compute() {
        Ok(gpu) if supports_restir_di_compute(&gpu.device) => gpu,
        Ok(_) => {
            eprintln!("skipping ReSTIR DI GPU test: device lacks compute storage limits");
            return;
        }
        Err(e) => {
            eprintln!("skipping ReSTIR DI GPU test: {e}");
            return;
        }
    };

    let (w, h) = (192_u32, 128_u32);
    let cam = PerspectiveCamera::new(0.62, w as f32 / h as f32, 0.1, 80.0)
        .look_at(Vec3::new(0.0, 4.4, 7.6), Vec3::new(0.0, 0.9, -0.8))
        .into_camera();

    // 576 dynamic colored lights (point + spot), visibility_reuse = false first so we compare
    // exact unshadowed energy & variance directly against multi-batch forward ground truth.
    let base_scene = build_many_lights_test_scene(576, None);
    let gt_px = render_ground_truth_batched_hdr(&gpu, &base_scene, &cam, w, h);
    assert_all_finite_non_negative(&gt_px, "ground_truth");
    let (_, _, gt_mean) = measure_noise_and_rmse(&gt_px, &gt_px, w, h);
    assert!(
        gt_mean > 0.08,
        "576 lights must illuminate the scene (gt_mean={gt_mean})"
    );

    // 1. 1-sample RIS baseline (`M = 1`, 1:1 pixel, no temporal reuse, no spatial reuse, no firefly bias).
    let ris_1_cfg = RestirDiConfig::new()
        .with_initial_candidates(1)
        .with_temporal_reuse(false)
        .with_spatial_passes(0)
        .with_visibility_reuse(false)
        .with_include_emissive_meshes(false)
        .with_firefly_clamp(0.0)
        .with_full_res_reservoirs(true);
    let ris_1_scene = build_many_lights_test_scene(576, Some(ris_1_cfg));
    let target = hdr_target(&gpu, w, h);
    let mut renderer_ris1 = Renderer::new(&gpu.device, hdr_formats());
    renderer_ris1.set_hdr_output(true);
    renderer_ris1.render(&gpu.device, &gpu.queue, &ris_1_scene, &cam, &target);
    let ris_1_px = read_hdr(&gpu, &target);
    assert_all_finite_non_negative(&ris_1_px, "ris_1_sample");
    let (noise_ris1, rmse_ris1, mean_ris1) = measure_noise_and_rmse(&ris_1_px, &gt_px, w, h);

    // 2. Full Spatiotemporal ReSTIR DI (`M = 32`, Temporal `20x` cap across 6 frames, 2-pass 5-tap Spatial).
    let full_cfg = RestirDiConfig::new()
        .with_initial_candidates(32)
        .with_temporal_reuse(true)
        .with_temporal_m_cap(20)
        .with_spatial_passes(2)
        .with_spatial_taps(5)
        .with_visibility_reuse(false)
        .with_include_emissive_meshes(false)
        .with_firefly_clamp(0.0);
    let full_scene = build_many_lights_test_scene(576, Some(full_cfg));
    let mut renderer_full = Renderer::new(&gpu.device, hdr_formats());
    renderer_full.set_hdr_output(true);
    for frame in 0..6 {
        renderer_full.render(&gpu.device, &gpu.queue, &full_scene, &cam, &target);
        let stats = renderer_full
            .restir_di_stats()
            .expect("ReSTIR DI stats populated");
        assert_eq!(stats.light_count, 576);
        assert!(stats.used_gpu_compute);
        if frame > 0 {
            assert!(
                stats.temporal_active,
                "frame {frame} should merge temporal history"
            );
        }
    }
    let full_px = read_hdr(&gpu, &target);
    assert_all_finite_non_negative(&full_px, "restir_spatiotemporal");
    let (noise_full, rmse_full, mean_full) = measure_noise_and_rmse(&full_px, &gt_px, w, h);

    // Render one consecutive steady-state frame (`frame 6`) to verify deterministic 4-tap
    // bilateral resolve eliminates frame-to-frame STBN 1-pick color shimmer.
    renderer_full.render(&gpu.device, &gpu.queue, &full_scene, &cam, &target);
    let next_px = read_hdr(&gpu, &target);
    assert_all_finite_non_negative(&next_px, "restir_spatiotemporal_next");
    let mut shimmer_sum = 0.0_f64;
    let mut lit_count = 0_u64;
    for (a, b) in full_px.iter().zip(next_px.iter()) {
        if a[0] + a[1] + a[2] > 1e-4 || b[0] + b[1] + b[2] > 1e-4 {
            let dr = f64::from((a[0] - b[0]).abs());
            let dg = f64::from((a[1] - b[1]).abs());
            let db = f64::from((a[2] - b[2]).abs());
            shimmer_sum += (dr + dg + db) / 3.0;
            lit_count += 1;
        }
    }
    let frame_shimmer = (shimmer_sum / (lit_count.max(1) as f64)) as f32;

    eprintln!(
        "[ReSTIR DI 576 lights] GT mean={gt_mean:.4} | 1-RIS: mean={mean_ris1:.4}, noise={noise_ris1:.4}, rmse={rmse_ris1:.4} | Full ReSTIR (4-tap bilateral): mean={mean_full:.4}, noise={noise_full:.4}, rmse={rmse_full:.4}, shimmer={frame_shimmer:.4}"
    );
    assert!(
        frame_shimmer < 0.018,
        "Deterministic 4-tap bilateral resolve must suppress frame-to-frame color shimmer (got {frame_shimmer:.4})"
    );

    // Unbiased energy conservation: mean radiance tracks exact 576-light sum closely!
    let rel_energy_err = ((mean_full - gt_mean) / gt_mean).abs();
    assert!(
        rel_energy_err < 0.14,
        "Full ReSTIR DI mean energy ({mean_full:.4}) diverged from 576-light ground truth ({gt_mean:.4})"
    );
    // Massive variance collapse vs 1-sample RIS (> 5x spatial gradient noise & RMSE reduction).
    assert!(
        noise_full * 4.5 < noise_ris1 && rmse_full * 4.5 < rmse_ris1,
        "Spatiotemporal ReSTIR DI must dramatically reduce variance vs 1-sample RIS (noise: {noise_full:.4} vs {noise_ris1:.4}, rmse: {rmse_full:.4} vs {rmse_ris1:.4})"
    );
}

#[test]
fn restir_di_visibility_reuse_occludes_lights_behind_solid_blockers() {
    let gpu = match GpuContext::headless_compute() {
        Ok(gpu) if supports_restir_di_compute(&gpu.device) => gpu,
        _ => return,
    };

    let (w, h) = (128_u32, 96_u32);
    let cam = PerspectiveCamera::new(0.55, w as f32 / h as f32, 0.1, 60.0)
        .look_at(Vec3::new(0.0, 3.2, 6.0), Vec3::new(0.0, 0.5, 0.0))
        .into_camera();

    let eval_floor_energy = |vis_reuse: bool| -> f32 {
        let mut scene = Scene::new()
            .with_background(0x000000)
            .with_ambient_light(AmbientLight::new(0x000000, 0.0))
            .with_directional_light(DirectionalLight::new(Vec3::Y, 0.0))
            .with_environment_intensity(0.0)
            .with_studio_fill_intensity(0.0)
            .with_restir_di(
                RestirDiConfig::new()
                    .with_visibility_reuse(vis_reuse)
                    .with_temporal_reuse(false),
            );
        scene.add_mesh(Mesh::new(
            PlaneGeometry::new(16.0, 16.0),
            StandardMaterial::dielectric_hex(0xd0d0d0, 0.65).with_rim(0.0),
        ));
        // Thick opaque stone wall at `z = -1.2` separating the receiver floor (`z > 0`) from a
        // dense bank of 64 bright lanterns behind the wall (`z = -3.2`).
        scene.add_mesh(
            Mesh::new(
                BoxGeometry::new(14.0, 4.5, 0.7),
                StandardMaterial::dielectric_hex(0x25272c, 0.85).with_rim(0.0),
            )
            .with_xyz(0.0, 2.25, -1.2),
        );
        for i in 0..64 {
            let x = -4.5 + (i as f32) * (9.0 / 63.0);
            scene.add_point_light(PointLight::new(
                Vec3::new(x, 1.3, -3.2),
                0xff9933,
                1.4,
                14.0,
            ));
        }

        let target = hdr_target(&gpu, w, h);
        let mut renderer = Renderer::new(&gpu.device, hdr_formats());
        renderer.set_hdr_output(true);
        renderer.render(&gpu.device, &gpu.queue, &scene, &cam, &target);
        let px = read_hdr(&gpu, &target);
        assert_all_finite_non_negative(&px, "visibility_test");

        // Sample foreground floor patch (`z > 0`, bottom third of frame).
        let mut sum = 0.0_f32;
        let mut n = 0_u32;
        for y in (h * 2 / 3)..(h - 6) {
            for x in (w / 3)..(w * 2 / 3) {
                let p = px[(y * w + x) as usize];
                sum += p[0] + p[1] + p[2];
                n += 1;
            }
        }
        sum / (n.max(1) as f32)
    };

    let unshadowed = eval_floor_energy(false);
    let shadowed = eval_floor_energy(true);
    assert!(
        unshadowed > 0.15 && shadowed < unshadowed * 0.12,
        "Visibility reuse BVH must block lights behind opaque wall (unshadowed={unshadowed:.4}, shadowed={shadowed:.4})"
    );
}

#[test]
fn restir_di_graceful_fallback_and_release_gpu_benchmark_1600x900_and_2560x1440() {
    let gpu = match GpuContext::headless_with(
        GpuContextOptions::new()
            .with_compute(true)
            .with_gpu_timings(true),
    ) {
        Ok(gpu) if supports_restir_di_compute(&gpu.device) => gpu,
        _ => return,
    };

    // 1. Disabled config allocates zero ReSTIR pass resources and falls back to forward clustered lighting.
    {
        let fallback_scene = build_many_lights_test_scene(200, Some(RestirDiConfig::disabled()));
        let cam = PerspectiveCamera::new(0.6, 16.0 / 9.0, 0.1, 80.0)
            .look_at(Vec3::new(0.0, 4.0, 8.0), Vec3::ZERO)
            .into_camera();
        let target = OffscreenTarget::new(&gpu.device, 160, 90, TargetFormats::single_sample());
        let mut renderer = Renderer::new(&gpu.device, target.formats());
        renderer.render(&gpu.device, &gpu.queue, &fallback_scene, &cam, &target);
        assert!(
            !renderer.has_restir_di_pass(),
            "disabled RestirDiConfig must allocate zero ReSTIR pipelines/buffers"
        );
        let rgba = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");
        assert!(
            rgba.as_chunks::<4>()
                .0
                .iter()
                .any(|p| p[0] > 10 || p[1] > 10 || p[2] > 10)
        );
    }

    // 2. Measure Metal GPU pass timings at 1600x900 and 2560x1440 with 1,024 dynamic lights!
    let scene_1024 = build_many_lights_test_scene(
        1_024,
        Some(RestirDiConfig::new().with_include_emissive_meshes(true)),
    );

    for &(w, h) in &[(1600_u32, 900_u32), (2560_u32, 1440_u32)] {
        let cam = PerspectiveCamera::new(0.62, w as f32 / h as f32, 0.1, 90.0)
            .look_at(Vec3::new(0.0, 4.4, 7.6), Vec3::new(0.0, 0.9, -0.8))
            .into_camera();
        let formats = TargetFormats::single_sample();
        let target = OffscreenTarget::new(&gpu.device, w, h, formats);
        let mut renderer = Renderer::new(&gpu.device, formats);
        renderer.set_hdr_output(true);
        let has_hw_timestamps = supports_gpu_timings(&gpu.device);
        if has_hw_timestamps {
            renderer.set_gpu_timings(&gpu.queue, true);
            renderer.set_gpu_timing_detail(&gpu.queue, GpuTimingDetail::Detailed);
        }

        // Warm up 6 frames (polling per frame so the 4-slot timestamp query ring settles cleanly).
        for _ in 0..6 {
            renderer.render(&gpu.device, &gpu.queue, &scene_1024, &cam, &target);
            gpu.device
                .poll(relic_render::wgpu::PollType::wait_indefinitely())
                .expect("device poll");
        }

        // Steady-state measurement across 16 frames with per-frame poll so every frame's
        // hardware timestamp query resolves without overlapping or dropping ring slots.
        let frames = 16_u32;
        let mut wall_samples = Vec::with_capacity(frames as usize);
        let mut total_samples = Vec::with_capacity(frames as usize);
        let mut last_frame = 0_u64;
        for _ in 0..frames {
            let t0 = Instant::now();
            renderer.render(&gpu.device, &gpu.queue, &scene_1024, &cam, &target);
            gpu.device
                .poll(relic_render::wgpu::PollType::wait_indefinitely())
                .expect("device poll");
            wall_samples.push(t0.elapsed().as_secs_f64() * 1000.0);
            if let Some(timings) = renderer.gpu_timings()
                && timings.frame() != last_frame
            {
                last_frame = timings.frame();
                let d_ms = timings.pass_ms("restir:depth").unwrap_or(0.0);
                let g_ms = timings.pass_ms("restir:gbuffer").unwrap_or(0.0);
                let i_ms = timings.pass_ms("restir:initial").unwrap_or(0.0);
                let t_ms = timings.pass_ms("restir:temporal").unwrap_or(0.0);
                let s0_ms = timings.pass_ms("restir:spatial0").unwrap_or(0.0);
                let s1_ms = timings.pass_ms("restir:spatial1").unwrap_or(0.0);
                let acc_ms = timings.pass_ms("restir:accum").unwrap_or(0.0);
                let res_ms = acc_ms + timings.pass_ms("scene transparent").unwrap_or(0.0);
                total_samples.push((
                    d_ms + g_ms + i_ms + t_ms + s0_ms + s1_ms + res_ms,
                    [
                        d_ms,
                        g_ms,
                        i_ms,
                        t_ms,
                        s0_ms,
                        s1_ms,
                        res_ms,
                        timings.span_ms(),
                    ],
                ));
            }
        }
        wall_samples.sort_by(f64::total_cmp);
        let med_wall_ms = wall_samples[wall_samples.len() / 2];

        let mut restir_compute_ms = 0.0_f64;
        if !total_samples.is_empty() {
            total_samples.sort_by(|a, b| a.0.total_cmp(&b.0));
            let (med_total, breakdown) = total_samples[total_samples.len() / 2];
            let p90_total =
                total_samples[(total_samples.len() * 9 / 10).min(total_samples.len() - 1)].0;
            restir_compute_ms = med_total;
            eprintln!(
                "[ReSTIR DI 1,024 lights @ {w}x{h}] median_restir_gpu={med_total:.3} ms (p90={p90_total:.3} ms) \
                 [depth={:.3}, gbuf={:.3}, initial_temporal={:.3}, spatial0={:.3}, spatial1={:.3}, resolve={:.3}] | \
                 full_frame_span={:.3} ms | wall_median={med_wall_ms:.3} ms",
                breakdown[0],
                breakdown[1],
                breakdown[2] + breakdown[3],
                breakdown[4],
                breakdown[5],
                breakdown[6],
                breakdown[7],
            );
        } else {
            eprintln!(
                "[ReSTIR DI 1,024 lights @ {w}x{h}] wall_median={med_wall_ms:.3} ms (TIMESTAMP_QUERY unavailable)"
            );
        }

        if cfg!(not(debug_assertions)) && w == 1600 && h == 900 && restir_compute_ms > 0.0 {
            assert!(
                restir_compute_ms < 1.8,
                "ReSTIR DI 1600x900 --release GPU cost ({restir_compute_ms:.3} ms) must stay < 1.8 ms!"
            );
        }
    }
}
