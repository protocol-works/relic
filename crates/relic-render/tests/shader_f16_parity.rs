//! Opt-in adapter-masked `SHADER_F16` (`enable f16;`) tests: default headless devices keep
//! `wgpu::Features::empty()`, opting in via [`GpuContextOptions::with_shader_f16`] masks cleanly
//! against adapter support, and every `f16` post-processing fast path (SSAO trace/blur/temporal,
//! VBGI mip1/raymarch/blur/temporal, TAA resolve/upscale, and Dual-Kawase bloom + wide prefilter)
//! matches the `f32` reference above `45 dB` PSNR.

#![forbid(unsafe_code)]

use relic_core::glam::Vec3;
use relic_core::{
    AmbientLight, BoxGeometry, Camera, DetailMap, DirectionalLight, EnvironmentConfig,
    EnvironmentMap, Mesh, PerspectiveCamera, PlaneGeometry, PointLight, Scene, SphereGeometry,
    SpotLight, StandardMaterial, Texture2D,
};
use relic_render::{
    BloomConfig, EffectComposer, GpuContext, GpuContextOptions, OffscreenTarget, PostProcessConfig,
    Renderer, SHADER_F16_FEATURES, SUBGROUP_FEATURES, SsaoConfig, TaaConfig, TargetFormats,
    ViewportPool, supported_shader_f16_features, supported_subgroup_features, supports_shader_f16,
    supports_subgroups,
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
        supported_shader_f16_features(&opt_in_gpu.adapter).intersects(SHADER_F16_FEATURES);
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

#[test]
fn default_headless_device_keeps_subgroups_off_until_opted_in() {
    let Some(default_gpu) = gpu_with(GpuContextOptions::new()) else {
        return;
    };
    assert_eq!(default_gpu.device.features(), wgpu::Features::empty());
    assert!(!supports_subgroups(&default_gpu.device));

    let Some(opt_in_gpu) = gpu_with(GpuContextOptions::new().with_subgroups(true)) else {
        return;
    };
    let adapter_offers =
        supported_subgroup_features(&opt_in_gpu.adapter).contains(SUBGROUP_FEATURES);
    assert_eq!(supports_subgroups(&opt_in_gpu.device), adapter_offers);
}

fn build_all_profiles_128_light_scene() -> (Scene, Camera) {
    let env = EnvironmentMap::sunset_sky(48, 24, Vec3::new(-0.38, 0.52, -0.76).normalize());
    let mut scene = Scene::new()
        .with_background(0x090d14)
        .with_ambient_light(AmbientLight::new(0x9fb4ff, 0.05))
        .with_directional_light(
            DirectionalLight::new(Vec3::new(-0.48, 0.80, 0.36), 2.1)
                .with_color_hex(0xfff1dc)
                .with_cast_shadow(true),
        )
        .with_environment(EnvironmentConfig::new(env).with_intensity(0.85));

    // Procedural tangent-space normal + detail texture (`Rgba8Unorm`) for LeanTextured & CoatedSurface.
    let mut detail_rgba = Vec::with_capacity(16 * 16 * 4);
    for y in 0..16_u32 {
        for x in 0..16_u32 {
            let nx = 128_i32 + (((x * 37 + y * 13) & 15) as i32 - 8) * 3;
            let ny = 128_i32 + (((y * 29 + x * 7) & 15) as i32 - 8) * 3;
            let r = 120_u8 + (((x ^ y) & 7) as u8) * 3;
            detail_rgba.extend_from_slice(&[r, nx as u8, ny as u8, 255]);
        }
    }
    let detail_tex = scene.add_texture(Texture2D::from_linear_rgba8(16, 16, detail_rgba));
    let normal_tex = scene.add_texture(Texture2D::solid_rgba8([134, 122, 252, 255], false));

    // 1. LeanUntextured: mirror-smooth chrome (`roughness = 0.01`, testing `0.045` f16 guard) + matte floor.
    scene.add_mesh(Mesh::new(
        PlaneGeometry::new(14.0, 14.0),
        StandardMaterial::dielectric_hex(0x8892a0, 0.68),
    ));
    scene.add_mesh(
        Mesh::new(
            SphereGeometry::new(0.52, 36),
            StandardMaterial::metal_hex(0xedf2fa, 0.01),
        )
        .with_xyz(-1.95, 0.55, 0.15),
    );

    // 2. LeanTextured: normal-mapped copper sphere.
    scene.add_mesh(
        Mesh::new(
            SphereGeometry::new(0.52, 36),
            StandardMaterial::copper().with_normal_map(normal_tex),
        )
        .with_xyz(-0.98, 0.55, 0.25),
    );

    // 3. CoatedSurface: clearcoat car paint, Charlie velvet, wet dielectric + glints + DetailMap.
    scene.add_mesh(
        Mesh::new(
            SphereGeometry::new(0.52, 36),
            StandardMaterial::clearcoat_paint(0xb81d33, 0.36, 0.05),
        )
        .with_xyz(0.0, 0.55, 0.25),
    );
    scene.add_mesh(
        Mesh::new(
            SphereGeometry::new(0.48, 32),
            StandardMaterial::velvet(0x3a1c5c, 0xd8b4ff, 0.68),
        )
        .with_xyz(0.98, 0.52, 0.22),
    );
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(0.85, 0.72, 0.85),
            StandardMaterial::dielectric_hex(0x5d6774, 0.42)
                .with_wetness(0.55)
                .with_glints(0.55, 140.0)
                .with_detail_map(
                    DetailMap::new(detail_tex)
                        .with_uv_scale(6.0, 6.0)
                        .with_albedo_strength(0.35)
                        .with_normal_strength(0.45),
                ),
        )
        .with_xyz(1.95, 0.36, 0.12),
    );

    // 4. FullPhysical: refractive glass, thin-surface translucency, brushed anisotropy, iridescence.
    scene.add_mesh(
        Mesh::new(
            SphereGeometry::new(0.46, 36),
            StandardMaterial::refractive_glass(0xcff2ff, 1.52, 0.06).with_thickness(0.65),
        )
        .with_xyz(-1.35, 0.50, 1.35),
    );
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(0.68, 0.86, 0.34),
            StandardMaterial::dielectric_hex(0x4f9a58, 0.48).with_translucency(0.75, 0x9ef08a),
        )
        .with_xyz(-0.35, 0.44, 1.25),
    );
    scene.add_mesh(
        Mesh::new(
            SphereGeometry::new(0.46, 36),
            StandardMaterial::brushed_metal(0xd8dee9, 0.22, 0.78),
        )
        .with_xyz(0.62, 0.48, 1.25),
    );
    scene.add_mesh(
        Mesh::new(
            SphereGeometry::new(0.46, 36),
            StandardMaterial::metal_hex(0x9fb2cc, 0.16)
                .with_iridescence(0.9, 1.33)
                .with_iridescence_thickness(200.0, 480.0),
        )
        .with_xyz(1.55, 0.48, 1.25),
    );

    // Shadowed prefix lights (spot + point) + 125 clustered local-range point lights (= 128 total lights).
    scene.add_spot_light(
        SpotLight::look_at(
            Vec3::new(0.2, 3.2, 2.6),
            Vec3::new(0.0, 0.4, 0.6),
            0xffd9a8,
            5.5,
            11.0,
            0.62,
        )
        .with_cast_shadow(true),
    );
    scene.add_point_light(
        PointLight::new(Vec3::new(-1.2, 2.1, -0.6), 0x7cc4ff, 3.6, 8.0).with_cast_shadow(true),
    );
    let palette = [0xff8c42, 0x56b4ff, 0xffe07d, 0x8ef5b5, 0xff7ab8];
    for idx in 0..125_u32 {
        let col = (idx % 13) as f32 - 6.0;
        let row = (idx / 13) as f32 - 4.5;
        let pos = Vec3::new(col * 0.58, 0.38 + ((idx % 4) as f32) * 0.34, row * 0.55);
        let hex = palette[(idx as usize) % palette.len()];
        scene.add_point_light(PointLight::new(pos, hex, 0.42, 1.85));
    }

    let camera = PerspectiveCamera::new(0.76, WIDTH as f32 / HEIGHT as f32, 0.15, 60.0)
        .look_at(Vec3::new(0.0, 2.05, 4.35), Vec3::new(0.0, 0.52, 0.55))
        .into_camera();
    (scene, camera)
}

fn render_direct_forward(gpu: &GpuContext, scene: &Scene, cam: &Camera) -> Vec<u8> {
    let out = OffscreenTarget::new(&gpu.device, WIDTH, HEIGHT, TargetFormats::default());
    let mut renderer = Renderer::new(&gpu.device, out.formats());
    renderer.render(&gpu.device, &gpu.queue, scene, cam, &out);
    out.read_rgba(&gpu.device, &gpu.queue).expect("readback")
}

#[test]
fn pbr_brdf_f16_subgroups_and_coated_surface_match_f32_above_48_db_psnr() {
    let Some(gpu_f32) = gpu_with(GpuContextOptions::new()) else {
        return;
    };
    let Some(gpu_sg) = gpu_with(GpuContextOptions::new().with_subgroups(true)) else {
        return;
    };
    let Some(gpu_f16) = gpu_with(GpuContextOptions::new().with_shader_f16(true)) else {
        return;
    };
    let Some(gpu_f16_sg) = gpu_with(
        GpuContextOptions::new()
            .with_shader_f16(true)
            .with_subgroups(true),
    ) else {
        return;
    };

    let (scene, cam) = build_all_profiles_128_light_scene();
    let ref_direct = render_direct_forward(&gpu_f32, &scene, &cam);

    let post = PostProcessConfig::new()
        .with_bloom(
            BloomConfig::default()
                .with_threshold(0.9)
                .with_intensity(0.3),
        )
        .with_taa(TaaConfig::new())
        .without_fxaa();
    let ref_hdr = render_composer_sequence(&gpu_f32, &scene, &cam, 4, post);

    if supports_subgroups(&gpu_sg.device) {
        let sg_direct = render_direct_forward(&gpu_sg, &scene, &cam);
        let psnr_sg = rgb_psnr_db(&ref_direct, &sg_direct);
        eprintln!("PBR f32+subgroups vs f32 direct PSNR: {psnr_sg:.2} dB");
        assert!(
            psnr_sg > 70.0,
            "f32+subgroups scalarized light loop diverged from f32: {psnr_sg:.2} dB"
        );
    }

    if !supports_shader_f16(&gpu_f16.device) {
        eprintln!("skipping PBR f16 parity check: adapter does not support SHADER_F16");
        return;
    }

    let f16_direct = render_direct_forward(&gpu_f16, &scene, &cam);
    let psnr_f16_direct = rgb_psnr_db(&ref_direct, &f16_direct);
    let f16_hdr = render_composer_sequence(&gpu_f16, &scene, &cam, 4, post);
    let psnr_f16_hdr = rgb_psnr_db(&ref_hdr, &f16_hdr);

    let f16_sg_direct = render_direct_forward(&gpu_f16_sg, &scene, &cam);
    let psnr_f16_sg_direct = rgb_psnr_db(&ref_direct, &f16_sg_direct);
    let f16_sg_hdr = render_composer_sequence(&gpu_f16_sg, &scene, &cam, 4, post);
    let psnr_f16_sg_hdr = rgb_psnr_db(&ref_hdr, &f16_sg_hdr);

    eprintln!(
        "PBR BRDF parity PSNR (dB): f16_direct={psnr_f16_direct:.2} | f16_hdr={psnr_f16_hdr:.2} | f16_sg_direct={psnr_f16_sg_direct:.2} | f16_sg_hdr={psnr_f16_sg_hdr:.2}"
    );
    for (label, psnr) in [
        ("PBR f16 direct 128-light all profiles", psnr_f16_direct),
        ("PBR f16 HDR+TAA 128-light all profiles", psnr_f16_hdr),
        (
            "PBR f16+subgroups direct 128-light all profiles",
            psnr_f16_sg_direct,
        ),
        (
            "PBR f16+subgroups HDR+TAA 128-light all profiles",
            psnr_f16_sg_hdr,
        ),
    ] {
        assert!(
            psnr > 48.0,
            "{label} PSNR {psnr:.2} dB fell below required 48.0 dB threshold"
        );
    }
}

#[test]
fn coated_surface_matches_full_physical_across_clearcoat_velvet_wetness_glints_and_detail() {
    let Some(gpu) = gpu_with(GpuContextOptions::new()) else {
        return;
    };
    let build = |force_full_physical: bool| {
        let env = EnvironmentMap::sunset_sky(48, 24, Vec3::new(-0.38, 0.52, -0.76).normalize());
        let mut scene = Scene::new()
            .with_background(0x090d14)
            .with_ambient_light(AmbientLight::new(0x9fb4ff, 0.06))
            .with_directional_light(
                DirectionalLight::new(Vec3::new(-0.48, 0.80, 0.36), 2.2)
                    .with_color_hex(0xfff1dc)
                    .with_cast_shadow(true),
            )
            .with_environment(EnvironmentConfig::new(env).with_intensity(0.85));

        let mut detail_rgba = Vec::with_capacity(16 * 16 * 4);
        for y in 0..16_u32 {
            for x in 0..16_u32 {
                let nx = 128_i32 + (((x * 37 + y * 13) & 15) as i32 - 8) * 3;
                let ny = 128_i32 + (((y * 29 + x * 7) & 15) as i32 - 8) * 3;
                let r = 120_u8 + (((x ^ y) & 7) as u8) * 3;
                detail_rgba.extend_from_slice(&[r, nx as u8, ny as u8, 255]);
            }
        }
        let detail_tex = scene.add_texture(Texture2D::from_linear_rgba8(16, 16, detail_rgba));
        // `iridescence = 1e-5` routes the draw to `FullPhysical` while staying below the `1e-4`
        // shader activation threshold, giving an exact reference for `CoatedSurface`.
        let route = |mat: StandardMaterial| {
            if force_full_physical {
                mat.with_iridescence(1e-5, 1.3)
            } else {
                mat
            }
        };

        scene.add_mesh(Mesh::new(
            PlaneGeometry::new(10.0, 10.0),
            route(
                StandardMaterial::dielectric_hex(0x5d6774, 0.42)
                    .with_wetness(0.55)
                    .with_ior(1.36)
                    .with_detail_map(
                        DetailMap::new(detail_tex)
                            .with_uv_scale(6.0, 6.0)
                            .with_albedo_strength(0.35)
                            .with_normal_strength(0.45),
                    ),
            ),
        ));
        scene.add_mesh(
            Mesh::new(
                SphereGeometry::new(0.55, 36),
                route(StandardMaterial::clearcoat_paint(0xb81d33, 0.34, 0.05)),
            )
            .with_xyz(-0.85, 0.55, 0.15),
        );
        scene.add_mesh(
            Mesh::new(
                SphereGeometry::new(0.55, 36),
                route(StandardMaterial::velvet(0x3a1c5c, 0xd8b4ff, 0.66).with_glints(0.5, 140.0)),
            )
            .with_xyz(0.85, 0.55, 0.15),
        );
        scene.add_point_light(PointLight::new(
            Vec3::new(1.3, 1.8, 1.4),
            0xff9e4a,
            4.0,
            9.0,
        ));
        scene.add_spot_light(SpotLight::look_at(
            Vec3::new(-1.1, 2.6, 2.2),
            Vec3::new(0.0, 0.4, 0.0),
            0x88ccff,
            4.5,
            10.0,
            0.55,
        ));
        scene
    };

    let cam = PerspectiveCamera::new(0.76, WIDTH as f32 / HEIGHT as f32, 0.15, 60.0)
        .look_at(Vec3::new(0.0, 1.75, 3.6), Vec3::new(0.0, 0.45, 0.0))
        .into_camera();
    let coated_rgba = render_direct_forward(&gpu, &build(false), &cam);
    let full_rgba = render_direct_forward(&gpu, &build(true), &cam);
    let psnr = rgb_psnr_db(&full_rgba, &coated_rgba);
    let max_diff = full_rgba
        .iter()
        .zip(&coated_rgba)
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(0);
    eprintln!("CoatedSurface vs FullPhysical f32 PSNR: {psnr:.2} dB (max_diff={max_diff})");
    assert!(
        psnr > 70.0 && max_diff <= 1,
        "CoatedSurface diverged from FullPhysical: PSNR={psnr:.2} dB, max_diff={max_diff}"
    );
}
