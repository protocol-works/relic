//! Visual parity tests (`PSNR > 50 dB`) between the shared-memory compute TAA resolve / upscale &
//! active-tile selection outline paths (`--features compute`) and their fullscreen fragment
//! fallbacks across `1×`/`4×` MSAA, camera reprojection, moving-object velocity dilation, `50%`
//! and `67%` temporal upscaling, `SHADER_F16`, `Rg11b10Ufloat` compact HDR, specialized
//! `OcclusionStage` (SSAO/VBGI/contact shadows), and depth-packed volumetric light shafts.

#![forbid(unsafe_code)]

use relic_core::glam::Vec3;
use relic_core::{
    AmbientLight, BoxGeometry, Camera, DirectionalLight, EnvironmentConfig, EnvironmentMap, Mesh,
    NodeId, PerspectiveCamera, PlaneGeometry, PointLight, Scene, SphereGeometry, StandardMaterial,
};
use relic_render::{
    BloomConfig, ContactShadowConfig, EffectComposer, GpuContext, GpuContextOptions,
    LightShaftConfig, OffscreenTarget, OutlineConfig, PostProcessConfig, Renderer, SsaoConfig,
    TaaConfig, TargetFormats, ViewportPool,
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

/// Creates a non-compute device (`max_storage_buffers_per_shader_stage = 0`,
/// `max_storage_textures_per_shader_stage = 0`) on `base.adapter` so `EffectComposer` exercises its
/// fragment fallback (`fs_taa`, `fs_taa_upscale`, and fullscreen `fs_outline`) in the same test
/// binary.
fn fragment_fallback_device(base: &GpuContext) -> Option<(wgpu::Device, wgpu::Queue)> {
    let limits = wgpu::Limits {
        max_storage_buffers_per_shader_stage: 0,
        max_storage_textures_per_shader_stage: 0,
        ..wgpu::Limits::downlevel_defaults().using_resolution(base.adapter.limits())
    };
    pollster::block_on(base.adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("test-fragment-fallback-device"),
        required_features: wgpu::Features::empty(),
        required_limits: limits,
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
        memory_hints: wgpu::MemoryHints::Performance,
        trace: wgpu::Trace::Off,
    }))
    .ok()
}

fn build_test_scene() -> (Scene, NodeId) {
    let env = EnvironmentMap::sunset_sky(48, 24, Vec3::new(-0.4, 0.45, -0.8).normalize());
    let mut scene = Scene::new()
        .with_background(0x0b0f17)
        .with_ambient_light(AmbientLight::new(0xa8bcff, 0.08))
        .with_directional_light(
            DirectionalLight::new(Vec3::new(-0.5, 0.82, 0.35), 2.4)
                .with_color_hex(0xfff0d8)
                .with_csm(3, 30.0),
        )
        .with_environment(EnvironmentConfig::new(env).with_intensity(0.9));

    scene.add_point_light(PointLight::new(
        Vec3::new(1.4, 1.8, 1.2),
        0xff9e4a,
        4.5,
        9.0,
    ));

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
    let mover = scene.add_mesh(
        Mesh::new(
            SphereGeometry::new(0.55, 28),
            StandardMaterial::metal_hex(0xe2b254, 0.16),
        )
        .with_xyz(-0.35, 0.68, 0.1),
    );
    let outlined = scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(0.75, 1.1, 0.75),
            StandardMaterial::dielectric_hex(0xdce2ec, 0.42),
        )
        .with_xyz(0.65, 0.55, -0.35),
    );
    scene.set_outlined_nodes([outlined]);
    scene.add_mesh(
        Mesh::new(
            SphereGeometry::new(0.24, 24),
            StandardMaterial::amber_core().with_emissive(4.8),
        )
        .with_xyz(0.15, 1.45, -0.7),
    );
    (scene, mover)
}

fn camera_at(pan: f32) -> Camera {
    PerspectiveCamera::new(0.78, WIDTH as f32 / HEIGHT as f32, 0.15, 60.0)
        .look_at(Vec3::new(pan, 1.85, 4.2), Vec3::new(0.0, 0.75, 0.0))
        .into_camera()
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

fn render_sequence_on(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    samples: u32,
    post: PostProcessConfig,
) -> Vec<u8> {
    let (mut scene, mover) = build_test_scene();
    let out = OffscreenTarget::new(
        device,
        WIDTH,
        HEIGHT,
        TargetFormats {
            samples: 1,
            ..TargetFormats::default()
        },
    );
    let mut composer = EffectComposer::with_config(device, WIDTH, HEIGHT, samples, post);
    let mut renderer = Renderer::new(device, composer.hdr_formats());

    for frame in 0..8_u32 {
        let pan = if frame < 4 {
            (frame as f32) * 0.03
        } else {
            0.09
        };
        if let Some(t) = scene.transform_mut(mover) {
            t.position.y = 0.68 + 0.12 * (frame as f32 * 0.4).sin();
        }
        renderer.render_with_composer(&mut composer, device, queue, &scene, &camera_at(pan), &out);
    }
    out.read_rgba(device, queue).expect("readback")
}

fn render_upscaled_on(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    post: PostProcessConfig,
    scale: f32,
) -> Vec<u8> {
    let (mut scene, mover) = build_test_scene();
    let surface = OffscreenTarget::new(
        device,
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
    pool.prepare_slot_blit(0, device, fmt);

    for frame in 0..8_u32 {
        let pan = if frame < 4 {
            (frame as f32) * 0.025
        } else {
            0.075
        };
        if let Some(t) = scene.transform_mut(mover) {
            t.position.y = 0.68 + 0.10 * (frame as f32 * 0.35).sin();
        }
        pool.begin_frame();
        let mut enc = device.create_command_encoder(&Default::default());
        pool.encode_slot(
            0,
            device,
            queue,
            &mut enc,
            &scene,
            &camera_at(pan),
            (WIDTH, HEIGHT),
            fmt,
        );
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("test-taa-compute-parity-blit"),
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
                queue,
                &mut pass,
                [0.0, 0.0, WIDTH as f32, HEIGHT as f32],
                [WIDTH as f32, HEIGHT as f32],
                fmt,
                false,
            );
        }
        queue.submit([enc.finish()]);
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll");
    }
    surface.read_rgba(device, queue).expect("readback")
}

#[test]
fn compute_taa_and_outline_tiles_match_fragment_fallback_above_50_db_psnr() {
    let Some(gpu_comp_f32) = gpu_with(GpuContextOptions::new()) else {
        return;
    };
    let Some((frag_dev, frag_queue)) = fragment_fallback_device(&gpu_comp_f32) else {
        return;
    };
    let gpu_comp_f16 = gpu_with(
        GpuContextOptions::new()
            .with_shader_f16(true)
            .with_hdr_compact(true),
    );

    let base_post = PostProcessConfig::new()
        .with_bloom(
            BloomConfig::default()
                .with_threshold(0.88)
                .with_intensity(0.35),
        )
        .with_ssao(SsaoConfig::default().with_radius(0.55).with_intensity(1.2))
        .with_outline(OutlineConfig::gold(2.5))
        .with_taa(TaaConfig::new())
        .without_fxaa();

    // 1. 1x MSAA + Full SSAO + Contact Shadows + Light Shafts + Native TAA + Outline.
    let rich_1x = base_post
        .with_contact_shadows(ContactShadowConfig::new())
        .with_light_shafts(LightShaftConfig::new().with_steps(16));
    let frag_1x = render_sequence_on(&frag_dev, &frag_queue, 1, rich_1x);
    let comp_1x = render_sequence_on(&gpu_comp_f32.device, &gpu_comp_f32.queue, 1, rich_1x);
    let psnr_1x = rgb_psnr_db(&frag_1x, &comp_1x);

    // 2. 4x MSAA + Half-res SSAO + Native TAA + Outline.
    let half_ssao_4x = base_post.with_ssao(
        SsaoConfig::default()
            .with_half_res(true)
            .with_radius(0.55)
            .with_intensity(1.2),
    );
    let frag_4x = render_sequence_on(&frag_dev, &frag_queue, 4, half_ssao_4x);
    let comp_4x = render_sequence_on(&gpu_comp_f32.device, &gpu_comp_f32.queue, 4, half_ssao_4x);
    let psnr_4x = rgb_psnr_db(&frag_4x, &comp_4x);

    // 3. 50% TAA Temporal Upscaling + wide Bloom + SSAO + Outline.
    let upscale_post = base_post.with_taa(TaaConfig::new().with_upscaling(true));
    let frag_up50 = render_upscaled_on(&frag_dev, &frag_queue, upscale_post, 0.5);
    let comp_up50 =
        render_upscaled_on(&gpu_comp_f32.device, &gpu_comp_f32.queue, upscale_post, 0.5);
    let psnr_up50 = rgb_psnr_db(&frag_up50, &comp_up50);

    // 4. 67% TAA Temporal Upscaling + Half-res VBGI + Outline.
    let upscale_vbgi = upscale_post.with_ssao(
        SsaoConfig::default()
            .with_half_res(true)
            .with_vbgi(true)
            .with_temporal(true)
            .with_gi_intensity(1.1),
    );
    let frag_up67 = render_upscaled_on(&frag_dev, &frag_queue, upscale_vbgi, 0.67);
    let comp_up67 = render_upscaled_on(
        &gpu_comp_f32.device,
        &gpu_comp_f32.queue,
        upscale_vbgi,
        0.67,
    );
    let psnr_up67 = rgb_psnr_db(&frag_up67, &comp_up67);

    eprintln!(
        "TAA compute vs fragment PSNR (dB): 1x_rich={psnr_1x:.2} | 4x_half_ssao={psnr_4x:.2} | up50={psnr_up50:.2} | up67_vbgi={psnr_up67:.2}"
    );
    for (label, psnr) in [
        ("1x rich TAA+shafts+contact+outline", psnr_1x),
        ("4x half-SSAO TAA+outline", psnr_4x),
        ("50% TAA upscale+outline", psnr_up50),
        ("67% TAA upscale+VBGI+outline", psnr_up67),
    ] {
        assert!(
            psnr > 50.0,
            "{label} compute vs fragment PSNR {psnr:.2} dB fell below 50.0 dB"
        );
    }

    // 5. SHADER_F16 compute TAA & Rg11b10Ufloat compact HDR fragment fallback parity.
    if let Some(gpu_f16) = gpu_comp_f16 {
        let comp_f16_4x = render_sequence_on(&gpu_f16.device, &gpu_f16.queue, 4, half_ssao_4x);
        let psnr_f16_4x = rgb_psnr_db(&frag_4x, &comp_f16_4x);
        let comp_f16_up50 = render_upscaled_on(&gpu_f16.device, &gpu_f16.queue, upscale_post, 0.5);
        let psnr_f16_up50 = rgb_psnr_db(&frag_up50, &comp_f16_up50);
        let compact_4x = render_sequence_on(
            &gpu_f16.device,
            &gpu_f16.queue,
            4,
            half_ssao_4x.with_hdr_compact(true),
        );
        // `Rg11b10Ufloat` (11/11/10-bit) falls back to the fragment TAA path cleanly; compare
        // against the `Rgba16Float` reference allowing for 10-bit blue quantization (~42.5 dB).
        let psnr_compact = rgb_psnr_db(&frag_4x, &compact_4x);
        eprintln!(
            "SHADER_F16 compute & Rg11b10 fallback PSNR (dB): f16_4x={psnr_f16_4x:.2} | f16_up50={psnr_f16_up50:.2} | rg11b10={psnr_compact:.2}"
        );
        assert!(psnr_f16_4x > 50.0, "f16 4x PSNR {psnr_f16_4x:.2} dB");
        assert!(psnr_f16_up50 > 50.0, "f16 up50 PSNR {psnr_f16_up50:.2} dB");
        assert!(
            psnr_compact > 40.0,
            "Rg11b10 fallback PSNR {psnr_compact:.2} dB"
        );
    }
}
