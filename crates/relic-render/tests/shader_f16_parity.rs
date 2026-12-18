//! Opt-in adapter-masked `SHADER_F16` (`enable f16;`) tests: default headless devices keep
//! `wgpu::Features::empty()`, opting in via [`GpuContextOptions::with_shader_f16`] masks cleanly
//! against adapter support, and every `f16` post-processing fast path (SSAO trace/blur/temporal,
//! VBGI mip1/raymarch/blur/temporal, TAA resolve/upscale, and Dual-Kawase bloom + wide prefilter)
//! matches the `f32` reference above `45 dB` PSNR.

#![forbid(unsafe_code)]

use relic_core::glam::Vec3;
use relic_core::{
    AmbientLight, BoxGeometry, Camera, DirectionalLight, EnvironmentConfig, EnvironmentMap, Mesh,
    PerspectiveCamera, PlaneGeometry, PointLight, Scene, SphereGeometry, StandardMaterial,
};
use relic_render::{
    BloomConfig, EffectComposer, GpuContext, GpuContextOptions, OffscreenTarget, PostProcessConfig,
    Renderer, SHADER_F16_FEATURES, SsaoConfig, TaaConfig, TargetFormats, ViewportPool,
    supported_shader_f16_features, supports_shader_f16,
};

const WIDTH: u32 = 320;
const HEIGHT: u32 = 180;

fn gpu_with(options: GpuContextOptions) -> Option<GpuContext> {
    match GpuContext::headless_with(options) {
        Ok(gpu) => Some(gpu),
        Err(err) => {
            eprintln!("skipping GPU test: {err}");
            None
        }
    }
}

fn build_parity_scene() -> (Scene, Camera) {
    let env = EnvironmentMap::sunset_sky(48, 24, Vec3::new(-0.4, 0.45, -0.8).normalize());
    let mut scene = Scene::new()
        .with_background(0x0b0f17)
        .with_ambient_light(AmbientLight::new(0xa8bcff, 0.08))
        .with_directional_light(
            DirectionalLight::new(Vec3::new(-0.5, 0.82, 0.35), 2.4)
                .with_color_hex(0xfff0d8)
                .with_cast_shadow(true),
        )
        .with_environment(EnvironmentConfig::new(env).with_intensity(0.9));

    scene.add_point_light(PointLight::new(
        Vec3::new(1.4, 1.8, 1.2),
        0xff9e4a,
        4.5,
        9.0,
    ));

    // Floor + Cornell-style warm/cool walls for indirect bounce & contact crevices.
    scene.add_mesh(Mesh::new(
        PlaneGeometry::new(10.0, 10.0),
        StandardMaterial::dielectric_hex(0x9aa4b2, 0.72),
    ));
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(0.25, 2.4, 4.0),
            StandardMaterial::dielectric_hex(0xc83a2b, 0.65),
        )
        .with_xyz(-1.6, 1.2, 0.0),
    );
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(0.25, 2.4, 4.0),
            StandardMaterial::dielectric_hex(0x2d6cdf, 0.65),
        )
        .with_xyz(1.6, 1.2, 0.0),
    );
    scene.add_mesh(
        Mesh::new(
            SphereGeometry::new(0.68, 32),
            StandardMaterial::metal_hex(0xe2b254, 0.16),
        )
        .with_xyz(-0.35, 0.68, 0.1),
    );
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(0.75, 1.1, 0.75),
            StandardMaterial::dielectric_hex(0xdce2ec, 0.42),
        )
        .with_xyz(0.65, 0.55, -0.35),
    );
    // Bright HDR emissive beacon above bloom threshold (`> 1.0`).
    scene.add_mesh(
        Mesh::new(
            SphereGeometry::new(0.24, 24),
            StandardMaterial::amber_core().with_emissive(4.8),
        )
        .with_xyz(0.15, 1.45, -0.7),
    );

    let camera = PerspectiveCamera::new(0.78, WIDTH as f32 / HEIGHT as f32, 0.15, 60.0)
        .look_at(Vec3::new(0.0, 1.85, 4.2), Vec3::new(0.0, 0.75, 0.0))
        .into_camera();
    (scene, camera)
}

fn rgb_psnr_db(a: &[u8], b: &[u8]) -> f64 {
    assert_eq!(a.len(), b.len());
    assert!(a.len().is_multiple_of(4) && !a.is_empty());
    let mut sq_err = 0.0_f64;
    let mut count = 0_usize;
    for (pa, pb) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0) {
        for ch in 0..3 {
            let d = f64::from(pa[ch]) - f64::from(pb[ch]);
            sq_err += d * d;
            count += 1;
        }
    }
    if sq_err == 0.0 {
        return 99.0;
    }
    let mse = sq_err / (count as f64);
    10.0 * ((255.0_f64 * 255.0_f64) / mse).log10()
}

fn render_composer_sequence(
    gpu: &GpuContext,
    scene: &Scene,
    base_cam: &Camera,
    samples: u32,
    post: PostProcessConfig,
) -> Vec<u8> {
    let out = OffscreenTarget::new(
        &gpu.device,
        WIDTH,
        HEIGHT,
        TargetFormats {
            samples: 1,
            ..TargetFormats::default()
        },
    );
    let mut composer = EffectComposer::with_config(&gpu.device, WIDTH, HEIGHT, samples, post);
    let mut renderer = Renderer::new(&gpu.device, composer.hdr_formats());

    // Render 4 gentle camera-pan frames followed by 4 settled frames so both motion reprojection
    // (Catmull-Rom + YCoCg clamp + temporal SSAO/VBGI) and converged history are exercised.
    for frame in 0..8_u32 {
        let pan = if frame < 4 {
            (frame as f32) * 0.03
        } else {
            0.09
        };
        let cam = PerspectiveCamera::new(0.78, WIDTH as f32 / HEIGHT as f32, 0.15, 60.0)
            .look_at(Vec3::new(pan, 1.85, 4.2), Vec3::new(0.0, 0.75, 0.0))
            .into_camera();
        let _ = base_cam;
        renderer.render_with_composer(&mut composer, &gpu.device, &gpu.queue, scene, &cam, &out);
    }
    out.read_rgba(&gpu.device, &gpu.queue).expect("readback")
}

fn render_upscaled_pool_sequence(
    gpu: &GpuContext,
    scene: &Scene,
    post: PostProcessConfig,
    scale: f32,
) -> Vec<u8> {
    let surface = OffscreenTarget::new(
        &gpu.device,
        WIDTH,
        HEIGHT,
        TargetFormats {
            samples: 1,
            ..TargetFormats::default()
        },
    );
    let fmt = surface.formats().color;
    let mut pool = ViewportPool::new();
    pool.set_render_scale(scale);
    pool.set_default_post_processing(Some(post));
    pool.prepare_slot_blit(0, &gpu.device, fmt);

    for frame in 0..8_u32 {
        let pan = if frame < 4 {
            (frame as f32) * 0.025
        } else {
            0.075
        };
        let cam = PerspectiveCamera::new(0.78, WIDTH as f32 / HEIGHT as f32, 0.15, 60.0)
            .look_at(Vec3::new(pan, 1.85, 4.2), Vec3::new(0.0, 0.75, 0.0))
            .into_camera();
        pool.begin_frame();
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        pool.encode_slot(
            0,
            &gpu.device,
            &gpu.queue,
            &mut enc,
            scene,
            &cam,
            (WIDTH, HEIGHT),
            fmt,
        );
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("test-upscale-blit"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: surface.resolve_view(),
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
            pool.blit_slot(
                0,
                &gpu.queue,
                &mut pass,
                [0.0, 0.0, WIDTH as f32, HEIGHT as f32],
                [WIDTH as f32, HEIGHT as f32],
                fmt,
                false,
            );
        }
        gpu.queue.submit([enc.finish()]);
        gpu.device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll");
    }
    surface
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("readback")
}

#[test]
fn default_headless_device_keeps_shader_f16_off_until_opted_in() {
    let Some(default_gpu) = gpu_with(GpuContextOptions::new()) else {
        return;
    };
    assert_eq!(default_gpu.device.features(), wgpu::Features::empty());
    assert!(!supports_shader_f16(&default_gpu.device));

    let Some(opt_in_gpu) = gpu_with(GpuContextOptions::new().with_shader_f16(true)) else {
        return;
    };
    let adapter_offers =
        supported_shader_f16_features(&opt_in_gpu.adapter).contains(SHADER_F16_FEATURES);
    assert_eq!(supports_shader_f16(&opt_in_gpu.device), adapter_offers);
}

#[test]
fn shader_f16_postfx_matches_f32_above_45_db_psnr_across_ssao_vbgi_taa_upscale_and_bloom() {
    let Some(gpu_f32) = gpu_with(GpuContextOptions::new()) else {
        return;
    };
    let Some(gpu_f16) = gpu_with(GpuContextOptions::new().with_shader_f16(true)) else {
        return;
    };
    assert!(!supports_shader_f16(&gpu_f32.device));
    if !supports_shader_f16(&gpu_f16.device) {
        eprintln!("skipping f16 parity check: adapter does not support SHADER_F16");
        return;
    }

    let (scene, cam) = build_parity_scene();
    let bloom = BloomConfig::default()
        .with_threshold(0.85)
        .with_intensity(0.4);

    // 1. 1x MSAA + full-res temporal SSAO + Bloom + Native TAA.
    let ssao_temporal_post = PostProcessConfig::new()
        .with_bloom(bloom)
        .with_ssao(
            SsaoConfig::default()
                .with_radius(0.6)
                .with_intensity(1.3)
                .with_temporal(true),
        )
        .with_taa(TaaConfig::new())
        .without_fxaa();
    let f32_ssao_1x = render_composer_sequence(&gpu_f32, &scene, &cam, 1, ssao_temporal_post);
    let f16_ssao_1x = render_composer_sequence(&gpu_f16, &scene, &cam, 1, ssao_temporal_post);
    let psnr_ssao_1x = rgb_psnr_db(&f32_ssao_1x, &f16_ssao_1x);

    // 2. 4x MSAA + classic SSAO + Bloom + Native TAA.
    let ssao_msaa_post = PostProcessConfig::new()
        .with_bloom(bloom)
        .with_ssao(SsaoConfig::default().with_radius(0.6).with_intensity(1.3))
        .with_taa(TaaConfig::new())
        .without_fxaa();
    let f32_ssao_4x = render_composer_sequence(&gpu_f32, &scene, &cam, 4, ssao_msaa_post);
    let f16_ssao_4x = render_composer_sequence(&gpu_f16, &scene, &cam, 4, ssao_msaa_post);
    let psnr_ssao_4x = rgb_psnr_db(&f32_ssao_4x, &f16_ssao_4x);

    // 3. 4x MSAA + half-res temporal VBGI (1-bounce GI + thin-occluder AO + 7+7 blur) + Bloom + TAA.
    let vbgi_post = PostProcessConfig::new()
        .with_bloom(bloom)
        .with_ssao(
            SsaoConfig::default()
                .with_half_res(true)
                .with_vbgi(true)
                .with_temporal(true)
                .with_gi_intensity(1.2)
                .with_intensity(1.25),
        )
        .with_taa(TaaConfig::new())
        .without_fxaa();
    let f32_vbgi = render_composer_sequence(&gpu_f32, &scene, &cam, 4, vbgi_post);
    let f16_vbgi = render_composer_sequence(&gpu_f16, &scene, &cam, 4, vbgi_post);
    let psnr_vbgi = rgb_psnr_db(&f32_vbgi, &f16_vbgi);

    // 4. 50% TAA Temporal Upscaling + wide Dual-Kawase bloom prefilter (`n == 2`) + SSAO.
    let upscale_post = PostProcessConfig::new()
        .with_bloom(bloom)
        .with_ssao(SsaoConfig::default().with_radius(0.6).with_intensity(1.3))
        .with_taa(TaaConfig::new().with_upscaling(true))
        .without_fxaa();
    let f32_upscale = render_upscaled_pool_sequence(&gpu_f32, &scene, upscale_post, 0.5);
    let f16_upscale = render_upscaled_pool_sequence(&gpu_f16, &scene, upscale_post, 0.5);
    let psnr_upscale = rgb_psnr_db(&f32_upscale, &f16_upscale);

    eprintln!(
        "SHADER_F16 parity PSNR (dB): ssao_1x={psnr_ssao_1x:.2} | ssao_4x={psnr_ssao_4x:.2} | vbgi={psnr_vbgi:.2} | upscale_50={psnr_upscale:.2}"
    );
    for (label, psnr) in [
        ("1x SSAO+temporal+Bloom+TAA", psnr_ssao_1x),
        ("4x SSAO+Bloom+TAA", psnr_ssao_4x),
        ("4x VBGI+temporal+Bloom+TAA", psnr_vbgi),
        ("50% TAA Upscale+wide Bloom+SSAO", psnr_upscale),
    ] {
        assert!(
            psnr > 45.0,
            "{label} f16 vs f32 PSNR {psnr:.2} dB fell below 45.0 dB threshold"
        );
    }
}
