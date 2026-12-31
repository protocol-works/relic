//! Headless GPU integration and performance regression tests for Wave 37B Global 3D Signed
//! Distance Field Soft Shadows (DFSS), Distance Field Ambient Occlusion (DFAO), and the SDF
//! Iso-Slice Debug Overlay ([`relic_render::SdfShadowsPass`], [`relic_core::GlobalSdfVolume`]).

use std::time::Instant;

use glam::Vec3;
use relic_core::{
    AmbientLight, BoxGeometry, CylinderGeometry, DirectionalLight, GlobalSdfConfig,
    GlobalSdfVolume, HemisphereLight, Mesh, PerspectiveCamera, PlaneGeometry, Scene,
    SphereGeometry, StandardMaterial, TorusGeometry,
};
use relic_render::{
    EffectComposer, GpuContext, OffscreenTarget, PostProcessConfig, Renderer, TargetFormats,
    ToneMapping, wgpu,
};

fn minimal_post(exposure: f32) -> PostProcessConfig {
    PostProcessConfig::new()
        .without_ssao()
        .without_bloom()
        .without_fxaa()
        .with_exposure(exposure)
        .with_tone_mapping(ToneMapping::None)
}

fn pixel_rgb(rgba: &[u8], width: u32, x: u32, y: u32) -> [f32; 3] {
    let idx = ((y * width + x) * 4) as usize;
    [
        f32::from(rgba[idx]),
        f32::from(rgba[idx + 1]),
        f32::from(rgba[idx + 2]),
    ]
}

fn pixel_luma(rgba: &[u8], width: u32, x: u32, y: u32) -> f32 {
    let [r, g, b] = pixel_rgb(rgba, width, x, y);
    0.2126 * r + 0.7152 * g + 0.0722 * b
}

fn box_mean_luma(rgba: &[u8], width: u32, x0: u32, y0: u32, w: u32, h: u32) -> f32 {
    let mut sum = 0.0_f32;
    let mut count = 0_u32;
    for y in y0..(y0 + h) {
        for x in x0..(x0 + w) {
            sum += pixel_luma(rgba, width, x, y);
            count += 1;
        }
    }
    sum / (count.max(1) as f32)
}

#[test]
fn global_sdf_disabled_is_zero_vram_noop() {
    let Ok(gpu) = GpuContext::headless() else {
        return;
    };
    assert_eq!(
        gpu.device.features(),
        wgpu::Features::empty(),
        "default headless context must run on portable Features::empty()"
    );

    let (w, h) = (96_u32, 96_u32);
    let out = OffscreenTarget::new(&gpu.device, w, h, TargetFormats::single_sample());
    let mut composer = EffectComposer::with_config(&gpu.device, w, h, 1, minimal_post(0.7));
    let mut renderer = Renderer::new(&gpu.device, composer.hdr_formats());

    let mut scene = Scene::new()
        .with_background(0x0b0e14)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.25))
        .with_directional_light(
            DirectionalLight::new(Vec3::new(0.3, 0.9, 0.2), 1.4).with_cast_shadow(false),
        );
    scene.add_mesh(Mesh::new(
        PlaneGeometry::new(10.0, 10.0),
        StandardMaterial::from_hex(0xd8d2c6),
    ));

    let cam = PerspectiveCamera::new(0.75, 1.0, 0.1, 40.0)
        .look_at(Vec3::new(0.0, 4.2, 3.6), Vec3::ZERO)
        .into_camera();

    renderer.render_with_composer(&mut composer, &gpu.device, &gpu.queue, &scene, &cam, &out);
    assert!(!renderer.has_sdf_shadows_pass());
    assert!(renderer.sdf_shadows_stats().is_none());
    let px_none = out.read_rgba(&gpu.device, &gpu.queue).expect("readback");

    let disabled_cfg = GlobalSdfConfig::new().with_enabled(false);
    scene.global_sdf = Some(GlobalSdfVolume::bake_scene(disabled_cfg, &scene));
    renderer.render_with_composer(&mut composer, &gpu.device, &gpu.queue, &scene, &cam, &out);
    assert!(!renderer.has_sdf_shadows_pass());
    let px_disabled = out.read_rgba(&gpu.device, &gpu.queue).expect("readback");
    assert_eq!(px_none, px_disabled);
}

#[test]
fn gpu_dfss_casts_soft_shadows_and_widens_penumbra_on_features_empty() {
    let Ok(gpu) = GpuContext::headless() else {
        return;
    };
    let (w, h) = (192_u32, 128_u32);
    let out = OffscreenTarget::new(&gpu.device, w, h, TargetFormats::single_sample());
    let mut composer = EffectComposer::with_config(&gpu.device, w, h, 1, minimal_post(0.62));
    let mut renderer = Renderer::new(&gpu.device, composer.hdr_formats());

    // Top-down camera looking straight down onto a bright travertine floor (`y = 0`).
    // A wide occluder wall sits on the left (`x in [-4.0, -0.5]`, `y in [0.0, 4.0]`), and the
    // directional light shines from `-X, +Y` (`direction = (-0.707, 0.707, 0.0)` toward the light),
    // casting a 4.0 m shadow to the right (`x in [-0.5, +3.5]`) across the floor!
    let mut scene = Scene::new()
        .with_background(0x0b0e14)
        .with_ambient_light(AmbientLight::new(0xdbeafe, 0.22))
        .with_directional_light(
            DirectionalLight::new(Vec3::new(-1.0, 1.25, 0.0), 1.65).with_cast_shadow(false),
        );
    let stone = StandardMaterial::dielectric_hex(0xe4dccf, 0.85);
    scene.add_mesh(Mesh::new(BoxGeometry::new(14.0, 0.4, 14.0), stone).with_xyz(0.0, -0.2, 0.0));
    scene.add_mesh(Mesh::new(BoxGeometry::new(2.0, 3.2, 8.0), stone).with_xyz(-2.2, 1.6, 0.0));

    let cam = PerspectiveCamera::new(0.72, w as f32 / h as f32, 0.2, 40.0)
        .look_at(Vec3::new(1.0, 8.0, 0.01), Vec3::new(1.0, 0.0, 0.0))
        .into_camera();

    let base_cfg = GlobalSdfConfig::new()
        .with_bounds(Vec3::new(-7.0, -1.5, -7.0), Vec3::new(7.0, 6.5, 7.0))
        .with_resolution([64, 32, 64])
        .with_penumbra_softness(0.04)
        .with_shadow_intensity(0.92)
        .with_dfao_strength(0.0)
        .with_max_trace_steps(28);
    scene.global_sdf = Some(GlobalSdfVolume::bake_scene(base_cfg, &scene));

    let scope = gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);
    renderer.render_with_composer(&mut composer, &gpu.device, &gpu.queue, &scene, &cam, &out);
    let err = pollster::block_on(scope.pop());
    assert!(err.is_none(), "DFSS GPU validation error: {err:?}");

    let stats_first = renderer.sdf_shadows_stats().expect("sdf stats active");
    assert_eq!(stats_first.volume_resolution, [64, 32, 64]);
    assert_eq!(stats_first.volume_vram_bytes, 64 * 32 * 64 * 2);
    assert_eq!(stats_first.volume_uploads, 1);

    let px_crisp = out.read_rgba(&gpu.device, &gpu.queue).expect("readback");
    // Left-center of floor (`x_px ~ 52`, near wall shadow interior) vs right sunlit floor (`x_px ~ 168`).
    let umbra_luma = box_mean_luma(&px_crisp, w, 46, 58, 10, 12);
    let sunlit_luma = box_mean_luma(&px_crisp, w, 162, 58, 14, 12);
    assert!(
        umbra_luma < sunlit_luma * 0.58,
        "DFSS umbra ({umbra_luma:.1}) must darken significantly below sunlit floor ({sunlit_luma:.1})"
    );

    // Mutate only `penumbra_softness` on `volume.config`: must NOT re-upload the 3D texture, and
    // must widen the intermediate penumbra pixel band along the central scanline!
    if let Some(vol) = &mut scene.global_sdf {
        vol.config.penumbra_softness = 0.28;
    }
    renderer.render_with_composer(&mut composer, &gpu.device, &gpu.queue, &scene, &cam, &out);
    let stats_second = renderer.sdf_shadows_stats().expect("sdf stats active");
    assert_eq!(
        stats_second.volume_uploads, 1,
        "changing penumbra_softness must reuse the cached R16Float 3D volume with zero uploads"
    );
    let px_soft = out.read_rgba(&gpu.device, &gpu.queue).expect("readback");

    let lo_thresh = umbra_luma + (sunlit_luma - umbra_luma) * 0.15;
    let hi_thresh = umbra_luma + (sunlit_luma - umbra_luma) * 0.85;
    let count_penumbra = |rgba: &[u8]| -> usize {
        (36..176)
            .filter(|&x| {
                let l = pixel_luma(rgba, w, x, h / 2);
                l > lo_thresh && l < hi_thresh
            })
            .count()
    };
    let crisp_band_px = count_penumbra(&px_crisp);
    let soft_band_px = count_penumbra(&px_soft);
    assert!(
        soft_band_px > crisp_band_px + 6,
        "wider penumbra_softness must widen GPU penumbra transition band (crisp={crisp_band_px}px, soft={soft_band_px}px)"
    );
}

#[test]
fn gpu_dfao_darkens_beneath_stone_arch_and_iso_slice_renders_cleanly() {
    let Ok(gpu) = GpuContext::headless() else {
        return;
    };
    let (w, h) = (160_u32, 120_u32);
    let out = OffscreenTarget::new(&gpu.device, w, h, TargetFormats::single_sample());
    let mut composer = EffectComposer::with_config(&gpu.device, w, h, 4, minimal_post(0.85));
    let mut renderer = Renderer::new(&gpu.device, composer.hdr_formats());

    // Pure ambient/hemisphere scene (`directional_light.intensity = 0.0`) with a stone arch on the
    // left (`x = -2.0`) and open sky floor on the right (`x = +2.2`).
    let mut scene = Scene::new()
        .with_background(0x10141c)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.55))
        .with_hemisphere_light(HemisphereLight::new(0xdbeafe, 0x7c6f64, 0.45))
        .with_directional_light(DirectionalLight::new(Vec3::Y, 0.0).with_cast_shadow(false));
    let stone = StandardMaterial::dielectric_hex(0xdfd6c7, 0.85);
    scene.add_mesh(Mesh::new(BoxGeometry::new(14.0, 0.4, 12.0), stone).with_xyz(0.0, -0.2, 0.0));
    // Left arch roof + flanking piers enclosing `(x = -2.0, y = 0.0, z = 0.0)`.
    scene.add_mesh(Mesh::new(BoxGeometry::new(0.55, 1.8, 2.8), stone).with_xyz(-3.15, 0.9, 0.0));
    scene.add_mesh(Mesh::new(BoxGeometry::new(0.55, 1.8, 2.8), stone).with_xyz(-0.85, 0.9, 0.0));
    scene.add_mesh(Mesh::new(BoxGeometry::new(2.85, 0.55, 2.8), stone).with_xyz(-2.0, 1.65, 0.0));

    let cam = PerspectiveCamera::new(0.68, w as f32 / h as f32, 0.2, 40.0)
        .look_at(Vec3::new(0.0, 1.15, 6.2), Vec3::new(0.0, 0.35, 0.0))
        .into_camera();

    let cfg = GlobalSdfConfig::new()
        .with_bounds(Vec3::new(-7.0, -1.0, -6.0), Vec3::new(7.0, 4.5, 6.0))
        .with_resolution([64, 32, 64])
        .with_shadow_intensity(0.0)
        .with_dfao_radius(2.8)
        .with_dfao_strength(1.15)
        .with_dfao_steps(5);
    scene.global_sdf = Some(GlobalSdfVolume::bake_scene(cfg, &scene));

    let scope = gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);
    renderer.render_with_composer(&mut composer, &gpu.device, &gpu.queue, &scene, &cam, &out);
    assert!(pollster::block_on(scope.pop()).is_none());

    let px_dfao = out.read_rgba(&gpu.device, &gpu.queue).expect("readback");
    // Floor inside the left arch opening (`x_px ~ 48, y_px ~ 80`) vs open right floor (`x_px ~ 118, y_px ~ 80`).
    let arch_floor = box_mean_luma(&px_dfao, w, 44, 76, 10, 8);
    let open_floor = box_mean_luma(&px_dfao, w, 114, 76, 12, 8);
    assert!(
        arch_floor < open_floor * 0.82,
        "GPU DFAO under stone arch ({arch_floor:.1}) must darken relative to open floor ({open_floor:.1})"
    );

    // Enable the real-time SDF Iso-Slice Debug Overlay and verify vivid contour rendering on 4x MSAA.
    if let Some(vol) = &mut scene.global_sdf {
        vol.config.debug_slice = true;
        vol.config.debug_slice_height = 0.65;
    }
    let scope_dbg = gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);
    renderer.render_with_composer(&mut composer, &gpu.device, &gpu.queue, &scene, &cam, &out);
    assert!(pollster::block_on(scope_dbg.pop()).is_none());
    assert!(
        renderer
            .sdf_shadows_stats()
            .is_some_and(|s| s.debug_slice && s.active)
    );
    let px_slice = out.read_rgba(&gpu.device, &gpu.queue).expect("readback");
    // On the neutral stone scene, `px_dfao` is nearly grayscale (`|R - B| < 12`), whereas the
    // iso-slice overlay paints saturated amber/teal/cobalt distance-field contours!
    let max_chroma = (20..140)
        .map(|x| {
            let [r, _, b] = pixel_rgb(&px_slice, w, x, 72);
            (r - b).abs()
        })
        .fold(0.0_f32, f32::max);
    assert!(
        max_chroma > 35.0,
        "SDF Iso-Slice Debug Overlay must paint vivid chromatic distance contours (max |R-B|={max_chroma:.1})"
    );
}

#[test]
fn paired_gpu_frame_cost_of_dfss_and_dfao_pass() {
    let Ok(gpu) = GpuContext::headless() else {
        return;
    };
    let (w, h) = (1280_u32, 720_u32);
    let out = OffscreenTarget::new(&gpu.device, w, h, TargetFormats::single_sample());
    let post = PostProcessConfig::new();
    let mut composer = EffectComposer::with_config(&gpu.device, w, h, 4, post);
    let mut renderer = Renderer::new(&gpu.device, composer.hdr_formats());

    let mut scene = Scene::new()
        .with_background(0x12161f)
        .with_ambient_light(AmbientLight::new(0xfff4e6, 0.22))
        .with_hemisphere_light(HemisphereLight::new(0x9ec5ff, 0x6b5642, 0.35))
        .with_directional_light(
            DirectionalLight::new(Vec3::new(-0.55, 0.68, 0.48), 2.1).with_cast_shadow(false),
        );
    let stone = StandardMaterial::dielectric_hex(0xdfd3c0, 0.76);
    scene.add_mesh(Mesh::new(BoxGeometry::new(24.0, 0.5, 24.0), stone).with_xyz(0.0, -0.25, 0.0));
    for i in -3..=3 {
        let z = i as f32 * 2.6;
        scene.add_mesh(
            Mesh::new(CylinderGeometry::uniform(0.36, 4.4, 24), stone).with_xyz(-3.2, 2.2, z),
        );
        scene.add_mesh(
            Mesh::new(CylinderGeometry::uniform(0.36, 4.4, 24), stone).with_xyz(3.2, 2.2, z),
        );
    }
    scene.add_mesh(Mesh::new(BoxGeometry::new(7.4, 0.6, 16.5), stone).with_xyz(0.0, 4.7, 0.0));
    scene.add_mesh(
        Mesh::new(
            TorusGeometry::new(1.15, 0.24, 24, 48),
            StandardMaterial::gold(),
        )
        .with_xyz(0.0, 2.3, 0.0),
    );
    scene.add_mesh(Mesh::new(SphereGeometry::new(0.55, 24), stone).with_xyz(0.0, 2.3, 0.0));

    let cam = PerspectiveCamera::new(0.68, w as f32 / h as f32, 0.15, 80.0)
        .look_at(Vec3::new(5.4, 2.8, 9.2), Vec3::new(0.0, 2.0, 0.0))
        .into_camera();

    let measure =
        |renderer: &mut Renderer, composer: &mut EffectComposer, s: &Scene| -> (f64, f64) {
            for _ in 0..8 {
                renderer.render_with_composer(composer, &gpu.device, &gpu.queue, s, &cam, &out);
            }
            gpu.device
                .poll(wgpu::PollType::wait_indefinitely())
                .expect("device poll");
            let mut samples_ms = Vec::with_capacity(32);
            for _ in 0..32 {
                let t0 = Instant::now();
                renderer.render_with_composer(composer, &gpu.device, &gpu.queue, s, &cam, &out);
                gpu.device
                    .poll(wgpu::PollType::wait_indefinitely())
                    .expect("device poll");
                samples_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
            }
            samples_ms.sort_by(f64::total_cmp);
            let median = samples_ms[samples_ms.len() / 2];
            let p90 = samples_ms[(samples_ms.len() * 9) / 10];
            (median, p90)
        };

    let (base_med, base_p90) = measure(&mut renderer, &mut composer, &scene);

    let t_bake = Instant::now();
    let sdf_cfg = GlobalSdfConfig::new()
        .with_bounds(Vec3::new(-13.0, -1.5, -13.0), Vec3::new(13.0, 7.5, 13.0))
        .with_resolution([96, 48, 96])
        .with_penumbra_softness(0.11)
        .with_dfao_radius(3.2)
        .with_dfao_strength(0.85)
        .with_max_trace_steps(24)
        .with_dfao_steps(5);
    let volume = GlobalSdfVolume::bake_scene(sdf_cfg, &scene);
    let bake_ms = t_bake.elapsed().as_secs_f64() * 1000.0;
    scene.global_sdf = Some(volume);

    let (sdf_med, sdf_p90) = measure(&mut renderer, &mut composer, &scene);
    let delta_med = (sdf_med - base_med).max(0.0);
    eprintln!(
        "[Wave 37B DFSS+DFAO 1280x720 4xMSAA, 96x48x96 R16Float (864 KiB)] bake={bake_ms:.2} ms | \
         baseline median={base_med:.3} ms (p90={base_p90:.3} ms) | \
         with DFSS+DFAO median={sdf_med:.3} ms (p90={sdf_p90:.3} ms) | \
         pass delta={delta_med:.3} ms"
    );
    assert!(sdf_med.is_finite() && base_med.is_finite());
}
