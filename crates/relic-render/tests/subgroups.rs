//! Headless GPU integration tests for opt-in Metal & Vulkan subgroup acceleration
//! (`enable subgroups;` + `subgroupOr` clustered forward light-mask scalarization).

#![forbid(unsafe_code)]

use std::time::Instant;

use relic_core::glam::Vec3;
use relic_core::{
    AmbientLight, BoxGeometry, Camera, DetailMap, DirectionalLight, EnvironmentConfig,
    EnvironmentMap, Mesh, PerspectiveCamera, PlaneGeometry, PointLight, Scene, SphereGeometry,
    SpotLight, StandardMaterial, Texture2D,
};
use relic_render::{
    GpuContext, GpuContextOptions, OffscreenTarget, Renderer, SUBGROUP_FEATURES, TargetFormats,
    supported_subgroup_features, supports_shader_f16, supports_subgroups, wgpu,
};

const WIDTH: u32 = 320;
const HEIGHT: u32 = 180;

fn headless_default() -> Option<GpuContext> {
    match GpuContext::headless() {
        Ok(gpu) => Some(gpu),
        Err(err) => {
            eprintln!("skipping GPU test: {err}");
            None
        }
    }
}

fn headless_with(options: GpuContextOptions) -> Option<GpuContext> {
    match GpuContext::headless_with(options) {
        Ok(gpu) => Some(gpu),
        Err(err) => {
            eprintln!("skipping GPU test: {err}");
            None
        }
    }
}

fn build_clustered_multi_light_scene(aspect: f32, point_grid_side: u32) -> (Scene, Camera) {
    let env = EnvironmentMap::sunset_sky(32, 16, Vec3::new(-0.36, 0.50, -0.78).normalize());
    let mut scene = Scene::new()
        .with_background(0x090d14)
        .with_ambient_light(AmbientLight::new(0x9cb2ff, 0.06))
        .with_directional_light(
            DirectionalLight::new(Vec3::new(-0.46, 0.81, 0.36), 2.1)
                .with_color_hex(0xfff1dc)
                .with_cast_shadow(true),
        )
        .with_environment(EnvironmentConfig::new(env).with_intensity(0.85));

    // Procedural detail + normal + alpha-cutout textures to exercise LeanTextured, CoatedSurface,
    // and alpha-cutout `discard;` uniform control flow after top-of-shader `subgroupOr`.
    let mut detail_rgba = Vec::with_capacity(16 * 16 * 4);
    let mut cutout_rgba = Vec::with_capacity(16 * 16 * 4);
    for y in 0..16_u32 {
        for x in 0..16_u32 {
            let nx = 128_i32 + (((x * 37 + y * 13) & 15) as i32 - 8) * 3;
            let ny = 128_i32 + (((y * 29 + x * 7) & 15) as i32 - 8) * 3;
            let r = 122_u8 + (((x ^ y) & 7) as u8) * 3;
            detail_rgba.extend_from_slice(&[r, nx as u8, ny as u8, 255]);

            let hole = ((x + 2) % 6 < 2) && ((y + 2) % 6 < 2);
            let alpha = if hole { 16_u8 } else { 255_u8 };
            cutout_rgba.extend_from_slice(&[214, 188, 132, alpha]);
        }
    }
    let detail_tex = scene.add_texture(Texture2D::from_linear_rgba8(16, 16, detail_rgba));
    let normal_tex = scene.add_texture(Texture2D::solid_rgba8([134, 122, 252, 255], false));
    let cutout_tex = scene.add_texture(Texture2D::from_rgba8(16, 16, cutout_rgba));

    // 1. LeanUntextured floor + smooth metallic sphere.
    scene.add_mesh(Mesh::new(
        PlaneGeometry::new(16.0, 16.0),
        StandardMaterial::dielectric_hex(0x86909e, 0.66),
    ));
    scene.add_mesh(
        Mesh::new(
            SphereGeometry::new(0.50, 32),
            StandardMaterial::metal_hex(0xe8eef8, 0.08),
        )
        .with_xyz(-1.85, 0.50, 0.15),
    );

    // 2. LeanTextured normal-mapped copper sphere + alpha-cutout lattice panel.
    scene.add_mesh(
        Mesh::new(
            SphereGeometry::new(0.50, 32),
            StandardMaterial::copper().with_normal_map(normal_tex),
        )
        .with_xyz(-0.62, 0.50, 0.22),
    );
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(0.95, 0.95, 0.12),
            StandardMaterial::dielectric_hex(0xffffff, 0.45)
                .with_map(cutout_tex)
                .with_alpha_cutoff(0.5),
        )
        .with_xyz(0.0, 0.62, -0.85),
    );

    // 3. CoatedSurface clearcoat sphere + wet detail-mapped plinth.
    scene.add_mesh(
        Mesh::new(
            SphereGeometry::new(0.50, 32),
            StandardMaterial::clearcoat_paint(0xb81d33, 0.34, 0.05),
        )
        .with_xyz(0.62, 0.50, 0.22),
    );
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(0.84, 0.72, 0.84),
            StandardMaterial::dielectric_hex(0x5c6673, 0.42)
                .with_wetness(0.50)
                .with_detail_map(
                    DetailMap::new(detail_tex)
                        .with_uv_scale(6.0, 6.0)
                        .with_albedo_strength(0.35)
                        .with_normal_strength(0.45),
                ),
        )
        .with_xyz(1.85, 0.36, 0.15),
    );

    // 4. FullPhysical brushed anisotropic + iridescent spheres.
    scene.add_mesh(
        Mesh::new(
            SphereGeometry::new(0.44, 32),
            StandardMaterial::brushed_metal(0xd8dee9, 0.22, 0.78),
        )
        .with_xyz(-1.15, 0.44, 1.25),
    );
    scene.add_mesh(
        Mesh::new(
            SphereGeometry::new(0.44, 32),
            StandardMaterial::metal_hex(0x9fb2cc, 0.16)
                .with_iridescence(0.9, 1.33)
                .with_iridescence_thickness(200.0, 480.0),
        )
        .with_xyz(1.15, 0.44, 1.25),
    );

    // Shadowed spot light + `point_grid_side^2` bounded clustered point lights (clamped <= 125).
    scene.add_spot_light(
        SpotLight::look_at(
            Vec3::new(0.25, 3.3, 2.5),
            Vec3::new(0.0, 0.4, 0.4),
            0xffd9a8,
            5.0,
            11.0,
            0.60,
        )
        .with_cast_shadow(true),
    );
    let palette = [0xff8c42, 0x56b4ff, 0xffe07d, 0x8ef5b5, 0xff7ab8, 0xa892ff];
    let side = point_grid_side.max(5);
    let count = (side * side).min(125);
    let half = (side as f32 - 1.0) * 0.5;
    let step = 6.2 / (side as f32).max(1.0);
    for idx in 0..count {
        let col = (idx % side) as f32 - half;
        let row = (idx / side) as f32 - half;
        let pos = Vec3::new(
            col * step,
            0.38 + ((idx % 3) as f32) * 0.42,
            row * step + 0.25,
        );
        let hex = palette[(idx as usize) % palette.len()];
        scene.add_point_light(PointLight::new(pos, hex, 0.72, 2.15));
    }

    let camera = PerspectiveCamera::new(0.76, aspect, 0.15, 60.0)
        .look_at(Vec3::new(0.0, 2.05, 4.35), Vec3::new(0.0, 0.50, 0.45))
        .into_camera();
    (scene, camera)
}

fn render_direct(gpu: &GpuContext, scene: &Scene, cam: &Camera, samples: u32) -> Vec<u8> {
    let out = OffscreenTarget::new(
        &gpu.device,
        WIDTH,
        HEIGHT,
        TargetFormats {
            samples,
            ..TargetFormats::default()
        },
    );
    let mut renderer = Renderer::new(&gpu.device, out.formats());
    renderer.render(&gpu.device, &gpu.queue, scene, cam, &out);
    out.read_rgba(&gpu.device, &gpu.queue).expect("readback")
}

fn rgb_psnr_and_max_diff(a: &[u8], b: &[u8]) -> (f64, u8) {
    assert_eq!(a.len(), b.len());
    assert!(a.len().is_multiple_of(4) && !a.is_empty());
    let mut sq_err = 0.0_f64;
    let mut count = 0_usize;
    let mut max_diff = 0_u8;
    for (pa, pb) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0) {
        for ch in 0..3 {
            let diff = pa[ch].abs_diff(pb[ch]);
            max_diff = max_diff.max(diff);
            let d = f64::from(diff);
            sq_err += d * d;
            count += 1;
        }
    }
    let psnr = if sq_err == 0.0 {
        99.0
    } else {
        let mse = sq_err / (count as f64);
        10.0 * ((255.0_f64 * 255.0_f64) / mse).log10()
    };
    (psnr, max_diff)
}

#[test]
fn headless_default_has_subgroups_disabled_and_opt_in_enables_on_apple_metal() {
    let Some(default_gpu) = headless_default() else {
        return;
    };
    assert_eq!(default_gpu.device.features(), wgpu::Features::empty());
    assert!(
        !supports_subgroups(&default_gpu.device),
        "GpuContext::headless() must keep supports_subgroups == false"
    );

    let Some(sg_gpu) = headless_with(GpuContextOptions::new().with_subgroups(true)) else {
        return;
    };
    let adapter_supported = supported_subgroup_features(&sg_gpu.adapter);
    assert_eq!(
        adapter_supported,
        sg_gpu.adapter.features() & SUBGROUP_FEATURES
    );
    assert_eq!(
        supports_subgroups(&sg_gpu.device),
        adapter_supported.contains(SUBGROUP_FEATURES)
    );

    let info = sg_gpu.adapter.get_info();
    if cfg!(all(target_os = "macos", target_arch = "aarch64"))
        && info.backend == wgpu::Backend::Metal
    {
        assert!(
            supports_subgroups(&sg_gpu.device),
            "Apple Silicon Metal adapter {:?} must enable Features::SUBGROUP when opted in",
            info.name
        );
    }
}

#[test]
fn clustered_multi_light_scene_matches_pixel_level_between_empty_features_and_subgroups() {
    let Some(base_gpu) = headless_default() else {
        return;
    };
    assert!(!supports_subgroups(&base_gpu.device));

    let Some(sg_gpu) = headless_with(GpuContextOptions::new().with_subgroups(true)) else {
        return;
    };
    let info = sg_gpu.adapter.get_info();
    if cfg!(all(target_os = "macos", target_arch = "aarch64"))
        && info.backend == wgpu::Backend::Metal
    {
        assert!(
            supports_subgroups(&sg_gpu.device),
            "Apple Silicon Metal adapter {:?} must report supports_subgroups == true",
            info.name
        );
    }

    // 36 bounded point lights + directional shadow + spot shadow = 38 lights across all PBR profiles.
    let (scene, cam) = build_clustered_multi_light_scene(WIDTH as f32 / HEIGHT as f32, 6);
    let base_rgba = render_direct(&base_gpu, &scene, &cam, 4);
    let sg_rgba = render_direct(&sg_gpu, &scene, &cam, 4);

    let lit_pixels = base_rgba
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| px[0] > 32 || px[1] > 32 || px[2] > 32)
        .count();
    assert!(
        lit_pixels > (WIDTH * HEIGHT / 4) as usize,
        "clustered multi-light scene rendered too few lit pixels ({lit_pixels})"
    );

    let (psnr, max_diff) = rgb_psnr_and_max_diff(&base_rgba, &sg_rgba);
    eprintln!(
        "4x MSAA clustered forward (36 point lights): subgroups={} | PSNR={psnr:.2} dB | max_channel_diff={max_diff}",
        supports_subgroups(&sg_gpu.device)
    );
    assert!(
        psnr > 70.0 && max_diff <= 1,
        "diverged between Features::empty() and with_subgroups(true): PSNR={psnr:.2} dB, max_diff={max_diff}"
    );

    // Also verify combined `enable f16; + enable subgroups;` compiles and matches the f32 baseline.
    if let Some(f16_sg_gpu) = headless_with(
        GpuContextOptions::new()
            .with_shader_f16(true)
            .with_subgroups(true),
    ) && supports_shader_f16(&f16_sg_gpu.device)
        && supports_subgroups(&f16_sg_gpu.device)
    {
        let f16_sg_rgba = render_direct(&f16_sg_gpu, &scene, &cam, 4);
        let (psnr_f16, _) = rgb_psnr_and_max_diff(&base_rgba, &f16_sg_rgba);
        eprintln!("4x MSAA f16+subgroups vs f32 baseline PSNR: {psnr_f16:.2} dB");
        assert!(
            psnr_f16 > 50.0,
            "f16+subgroups PSNR {psnr_f16:.2} dB fell below 50.0 dB threshold"
        );
    }
}

#[test]
#[ignore = "manual paired --release benchmark comparing Features::empty() vs with_subgroups(true)"]
fn bench_dense_123_light_clustered_forward_empty_vs_subgroups() {
    const BENCH_W: u32 = 2560;
    const BENCH_H: u32 = 1440;
    const WARMUP: usize = 12;
    const SAMPLES: usize = 40;

    let Some(base_gpu) = headless_default() else {
        return;
    };
    let Some(sg_gpu) = headless_with(GpuContextOptions::new().with_subgroups(true)) else {
        return;
    };
    assert_eq!(base_gpu.device.features(), wgpu::Features::empty());

    // 11x11 = 121 bounded point lights + directional shadow + spot shadow = 123 lights,
    // plus dense sphere grid filling the 2560x1440 4x MSAA viewport across tile boundaries.
    let (mut scene, cam) = build_clustered_multi_light_scene(BENCH_W as f32 / BENCH_H as f32, 11);
    for r in 0..8_u32 {
        for c in 0..12_u32 {
            let x = (c as f32 - 5.5) * 0.52;
            let z = (r as f32 - 3.5) * 0.52 + 0.35;
            let mat = if (r + c).is_multiple_of(3) {
                StandardMaterial::clearcoat_paint(0x2b59c3, 0.30, 0.06)
            } else if (r + c).is_multiple_of(2) {
                StandardMaterial::metal_hex(0xd8dee9, 0.18)
            } else {
                StandardMaterial::dielectric_hex(0xc9ced8, 0.46)
            };
            scene.add_mesh(Mesh::new(SphereGeometry::new(0.24, 24), mat).with_xyz(x, 0.26, z));
        }
    }

    let measure = |gpu: &GpuContext| -> (f64, f64) {
        let out = OffscreenTarget::new(&gpu.device, BENCH_W, BENCH_H, TargetFormats::default());
        let mut renderer = Renderer::new(&gpu.device, out.formats());
        for _ in 0..WARMUP {
            renderer.render(&gpu.device, &gpu.queue, &scene, &cam, &out);
            gpu.device
                .poll(wgpu::PollType::wait_indefinitely())
                .expect("poll");
        }
        let mut ms = Vec::with_capacity(SAMPLES);
        for _ in 0..SAMPLES {
            let t0 = Instant::now();
            renderer.render(&gpu.device, &gpu.queue, &scene, &cam, &out);
            gpu.device
                .poll(wgpu::PollType::wait_indefinitely())
                .expect("poll");
            ms.push(t0.elapsed().as_secs_f64() * 1_000.0);
        }
        ms.sort_by(f64::total_cmp);
        let median = 0.5 * (ms[SAMPLES / 2 - 1] + ms[SAMPLES / 2]);
        let p90 = ms[((SAMPLES - 1) * 90) / 100];
        (median, p90)
    };

    // Interleave warmup + two A/B rounds and report the pooled 160-frame statistics.
    let (base_med_1, base_p90_1) = measure(&base_gpu);
    let (sg_med_1, sg_p90_1) = measure(&sg_gpu);
    let (sg_med_2, sg_p90_2) = measure(&sg_gpu);
    let (base_med_2, base_p90_2) = measure(&base_gpu);
    let info = sg_gpu.adapter.get_info();
    eprintln!(
        "Adapter: {} ({:?}) | supports_subgroups={}",
        info.name,
        info.backend,
        supports_subgroups(&sg_gpu.device)
    );
    eprintln!(
        "Features::empty()    (run1/run2): median {:.3} / {:.3} ms/frame | p90 {:.3} / {:.3} ms/frame",
        base_med_1, base_med_2, base_p90_1, base_p90_2
    );
    eprintln!(
        "with_subgroups(true) (run1/run2): median {:.3} / {:.3} ms/frame | p90 {:.3} / {:.3} ms/frame",
        sg_med_1, sg_med_2, sg_p90_1, sg_p90_2
    );
}
