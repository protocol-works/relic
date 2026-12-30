//! GPU regression and Metal performance tests for real-time spectral dispersion caustics
//! ([`relic_render::SpectralCausticsPass`], [`relic_core::CausticConfig`],
//! [`relic_core::CausticEmitter`]).

#![cfg(feature = "water")]

#[cfg(feature = "compute")]
use glam::Quat;
use glam::{Vec2, Vec3};
use relic_core::{
    AmbientLight, CausticConfig, CausticEmitter, DirectionalLight, Mesh, PerspectiveCamera,
    PlaneGeometry, Scene, StandardMaterial, Water, WaterSurface, WaveLayer,
};
#[cfg(feature = "compute")]
use relic_core::{BlendMode, BoxGeometry, HemisphereLight};
#[cfg(feature = "compute")]
use relic_render::GpuContextOptions;
use relic_render::{
    EffectComposer, GpuContext, OffscreenTarget, PostProcessConfig, Renderer, TargetFormats,
    ToneMapping,
};

fn minimal_post(exposure: f32) -> PostProcessConfig {
    PostProcessConfig::new()
        .without_ssao()
        .without_bloom()
        .without_fxaa()
        .with_exposure(exposure)
        .with_tone_mapping(ToneMapping::None)
}

fn luma(rgb: [f32; 3]) -> f32 {
    0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
}

fn pixel_rgb(rgba: &[u8], w: u32, x: u32, y: u32) -> [f32; 3] {
    let idx = ((y * w + x) * 4) as usize;
    [
        f32::from(rgba[idx]),
        f32::from(rgba[idx + 1]),
        f32::from(rgba[idx + 2]),
    ]
}

#[test]
fn spectral_caustics_disabled_is_zero_vram_noop() {
    let Ok(gpu) = GpuContext::headless() else {
        return;
    };
    let (w, h) = (96_u32, 96_u32);
    let out = OffscreenTarget::new(&gpu.device, w, h, TargetFormats::single_sample());
    let mut composer = EffectComposer::with_config(&gpu.device, w, h, 1, minimal_post(0.5));
    let mut renderer = Renderer::new(&gpu.device, composer.hdr_formats());

    let mut scene = Scene::new()
        .with_background(0x06080c)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.25))
        .with_directional_light(DirectionalLight::new(Vec3::new(0.25, 0.92, 0.22), 1.4));
    scene.add_mesh(Mesh::new(
        PlaneGeometry::new(8.0, 8.0),
        StandardMaterial::from_hex(0xd8d2c6),
    ));

    let cam =
        PerspectiveCamera::new(0.75, 1.0, 0.1, 40.0).look_at(Vec3::new(0.0, 3.8, 3.2), Vec3::ZERO);

    renderer.render_with_composer(&mut composer, &gpu.device, &gpu.queue, &scene, &cam, &out);
    assert!(!renderer.has_spectral_caustics_pass());
    assert!(renderer.spectral_caustics_stats().is_none());
    let px_none = out.read_rgba(&gpu.device, &gpu.queue).expect("readback");

    scene.set_caustics(Some(CausticConfig::disabled()));
    scene.add_caustic_emitter(CausticEmitter::sphere(Vec3::new(0.0, 0.9, 0.0), 0.45));
    renderer.render_with_composer(&mut composer, &gpu.device, &gpu.queue, &scene, &cam, &out);
    assert!(!renderer.has_spectral_caustics_pass());
    let px_disabled = out.read_rgba(&gpu.device, &gpu.queue).expect("readback");
    assert_eq!(px_none, px_disabled);
}

#[cfg(feature = "compute")]
fn build_lens_and_prism_test_scene(dispersion: f32) -> Scene {
    let mut scene = Scene::new()
        .with_background(0x080a0f)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.18))
        .with_hemisphere_light(HemisphereLight::new(0xdbeafe, 0x3b332b, 0.16))
        .with_directional_light(
            DirectionalLight::new(Vec3::new(-0.34, 0.88, -0.32), 1.6).with_cast_shadow(true),
        );

    // Neutral matte travertine receiver floor at y = 0.0.
    let stone = StandardMaterial::new([0.76, 0.75, 0.73], 0.0, 0.82);
    scene.add_mesh(Mesh::new(PlaneGeometry::new(10.0, 10.0), stone));

    // Elevated opaque shelf ABOVE the refractors at y = 1.65 (visible inside the upper-right
    // quadrant): must receive zero upward caustic bleed.
    scene.add_mesh(
        Mesh::new(BoxGeometry::new(0.75, 0.10, 0.75), stone)
            .with_xyz(0.85, 1.65, -0.35)
            .with_cast_shadow(false),
    );

    // 1. Biconvex flint-glass lens focusing an angled sun beam onto the receiver floor with vivid
    //    radial R/G/B focal chromatic aberration.
    scene.add_caustic_emitter(
        CausticEmitter::biconvex_lens(Vec3::new(-0.75, 0.88, -0.15), 0.56, 0.28, 0.78)
            .with_ior(1.62)
            .with_cauchy_b(0.042)
            .with_intensity(1.5),
    );

    // 2. High-dispersion dense-flint triangular prism throwing a lateral rainbow band across the
    //    stone floor.
    scene.add_caustic_emitter(
        CausticEmitter::prism(Vec3::new(0.85, 0.74, -0.10), Vec3::new(0.42, 0.44, 0.55))
            .with_rotation(Quat::from_rotation_y(0.18))
            .with_ior(1.68)
            .with_cauchy_b(0.048)
            .with_intensity(1.55),
    );

    scene.set_caustics(Some(
        CausticConfig::new()
            .with_focus(Vec3::ZERO)
            .with_extent(6.5)
            .with_photon_grid(256)
            .with_map_resolution(512)
            .with_intensity(1.65)
            .with_dispersion(dispersion)
            .with_refractive_shadow(0.68),
    ));
    scene
}

#[cfg(feature = "compute")]
#[test]
fn compute_photon_splatting_focuses_caustics_produces_rgb_dispersion_and_masks_above() {
    let Ok(gpu) = GpuContext::headless_compute() else {
        return;
    };
    if !relic_render::supports_spectral_caustics_compute(&gpu.device) {
        return;
    }

    let (w, h) = (192_u32, 192_u32);
    let out = OffscreenTarget::new(&gpu.device, w, h, TargetFormats::single_sample());
    // Low linear exposure (`0.22`) with `ToneMapping::None` keeps focused HDR caustic peaks linear
    // inside `0..255` without channel saturation clipping chromatic differences.
    let mut composer = EffectComposer::with_config(&gpu.device, w, h, 1, minimal_post(0.22));
    let mut renderer = Renderer::new(&gpu.device, composer.hdr_formats());

    // Camera looks almost top-down onto the receiver floor (`(-1.8..+1.8, -1.5..+1.8)`) while
    // keeping the elevated `y = 2.4` shelf visible in the top-right corner.
    let cam = PerspectiveCamera::new(0.85, 1.0, 0.1, 40.0)
        .look_at(Vec3::new(0.2, 4.4, 2.5), Vec3::new(0.15, 0.0, 0.1));

    let mut base_scene = build_lens_and_prism_test_scene(0.0);
    base_scene.set_caustics(None);
    renderer.render_with_composer(
        &mut composer,
        &gpu.device,
        &gpu.queue,
        &base_scene,
        &cam,
        &out,
    );
    let px_base = out.read_rgba(&gpu.device, &gpu.queue).expect("readback");

    let mono_scene = build_lens_and_prism_test_scene(0.0);
    renderer.render_with_composer(
        &mut composer,
        &gpu.device,
        &gpu.queue,
        &mono_scene,
        &cam,
        &out,
    );
    let stats_mono = renderer
        .spectral_caustics_stats()
        .expect("caustics stats populated");
    assert!(stats_mono.used_gpu_compute);
    assert_eq!(stats_mono.emitter_count, 2);
    assert_eq!(stats_mono.photon_count, 256 * 256);
    let px_mono = out.read_rgba(&gpu.device, &gpu.queue).expect("readback");

    let disp_scene = build_lens_and_prism_test_scene(2.4);
    renderer.render_with_composer(
        &mut composer,
        &gpu.device,
        &gpu.queue,
        &disp_scene,
        &cam,
        &out,
    );
    let px_disp = out.read_rgba(&gpu.device, &gpu.queue).expect("readback");

    // Analyze floor region (`y in 56..176`, `x in 16..176`):
    let mut max_gain_luma = 0.0_f32;
    let mut min_penumbra_delta = 0.0_f32;
    let mut max_chroma_mono = 0.0_f32;
    let mut max_chroma_disp = 0.0_f32;
    let mut sum_chroma_mono = 0.0_f32;
    let mut sum_chroma_disp = 0.0_f32;
    let mut red_fringe_pixels = 0_u32;
    let mut blue_fringe_pixels = 0_u32;

    for y in 56..176 {
        for x in 16..176 {
            let b = pixel_rgb(&px_base, w, x, y);
            let m = pixel_rgb(&px_mono, w, x, y);
            let d = pixel_rgb(&px_disp, w, x, y);

            let dl = luma(d) - luma(b);
            max_gain_luma = max_gain_luma.max(dl);
            min_penumbra_delta = min_penumbra_delta.min(dl);

            let dm = [m[0] - b[0], m[1] - b[1], m[2] - b[2]];
            let dd = [d[0] - b[0], d[1] - b[1], d[2] - b[2]];
            let cm = (dm[0] - dm[2]).abs().max((dm[0] - dm[1]).abs());
            let cd = (dd[0] - dd[2]).abs().max((dd[0] - dd[1]).abs());
            max_chroma_mono = max_chroma_mono.max(cm);
            max_chroma_disp = max_chroma_disp.max(cd);
            sum_chroma_mono += cm;
            sum_chroma_disp += cd;

            if dd[0] - dd[2] > 8.0 {
                red_fringe_pixels += 1;
            }
            if dd[2] - dd[0] > 8.0 {
                blue_fringe_pixels += 1;
            }
        }
    }

    assert!(
        max_gain_luma > 35.0,
        "focused lens & prism caustics must strongly brighten the receiver floor (max delta luma = {max_gain_luma:.2})"
    );
    assert!(
        min_penumbra_delta < -6.0,
        "refractive glass shadow penumbra must dim unrefracted sun around the focal spot (min delta luma = {min_penumbra_delta:.2})"
    );
    assert!(
        max_chroma_disp > max_chroma_mono + 15.0 && sum_chroma_disp > sum_chroma_mono * 2.5,
        "Cauchy spectral dispersion must produce strong RGB separation across caustic fringes (max disp={max_chroma_disp:.2} vs mono={max_chroma_mono:.2}, sum disp={sum_chroma_disp:.1} vs mono={sum_chroma_mono:.1})"
    );
    assert!(
        red_fringe_pixels >= 8 && blue_fringe_pixels >= 8,
        "dispersed caustic fringe must separate distinct 650nm red ({red_fringe_pixels} px) and 460nm blue ({blue_fringe_pixels} px) bands"
    );

    // Project the elevated shelf top `(0.85, 1.70, -0.35)` into pixel coords and verify zero bleed!
    let clip = cam.into_camera().view_proj() * glam::Vec4::new(0.85, 1.70, -0.35, 1.0);
    let ndc = clip.truncate() / clip.w;
    let sx = ((ndc.x * 0.5 + 0.5) * w as f32).round() as u32;
    let sy = ((0.5 - ndc.y * 0.5) * h as f32).round() as u32;
    assert!(
        sx > 4 && sx < w - 4 && sy > 4 && sy < h - 4,
        "shelf projected out of bounds: ({sx}, {sy})"
    );
    let shelf_base = pixel_rgb(&px_base, w, sx, sy);
    let shelf_disp = pixel_rgb(&px_disp, w, sx, sy);
    assert_eq!(
        shelf_base, shelf_disp,
        "elevated shelf above the glass emitters must receive zero caustic bleed"
    );
}

#[test]
fn gerstner_water_caustics_refract_through_water_and_downlevel_fallback_produces_dispersion() {
    let Ok(gpu) = GpuContext::headless() else {
        return;
    };
    let (w, h) = (160_u32, 120_u32);
    let out = OffscreenTarget::new(&gpu.device, w, h, TargetFormats::single_sample());
    let mut composer = EffectComposer::with_config(&gpu.device, w, h, 1, minimal_post(0.32));
    let mut renderer = Renderer::new(&gpu.device, composer.hdr_formats());

    let mut scene = Scene::new()
        .with_background(0x0c141c)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.22))
        .with_directional_light(DirectionalLight::new(Vec3::new(0.38, 0.86, 0.33), 1.5));

    let bed_mat = StandardMaterial::new([0.72, 0.74, 0.72], 0.0, 0.85);
    scene.add_mesh(Mesh::new(PlaneGeometry::new(12.0, 12.0), bed_mat).with_xyz(0.0, -1.1, 0.0));
    scene.add_water(
        Water::new(10.0, 10.0).with_surface(
            WaterSurface::lake()
                .with_colors_hex(0xc8f7ef, 0x0b3b49)
                .with_clarity(3.5)
                .with_distortion(0.25)
                .with_layer(
                    0,
                    WaveLayer::new(Vec2::new(1.0, 0.35), 1.8, 0.55).with_strength(0.55),
                )
                .with_layer(
                    1,
                    WaveLayer::new(Vec2::new(-0.45, 0.88), 1.1, 0.65).with_strength(0.42),
                ),
        ),
    );

    let cam = PerspectiveCamera::new(0.8, w as f32 / h as f32, 0.1, 40.0)
        .look_at(Vec3::new(0.0, 3.6, 3.2), Vec3::new(0.0, -0.8, 0.0));

    renderer.render_with_composer(&mut composer, &gpu.device, &gpu.queue, &scene, &cam, &out);
    let px_no_caustics = out.read_rgba(&gpu.device, &gpu.queue).expect("readback");

    scene.set_caustics(Some(
        CausticConfig::new()
            .with_extent(10.0)
            .with_intensity(1.8)
            .with_dispersion(3.0)
            .with_water_cauchy_b(0.018),
    ));

    // Verify both the default path AND forced non-compute analytical Cauchy fallback!
    for force_fallback in [false, true] {
        renderer.set_spectral_caustics_force_fallback(force_fallback);
        scene.time = 0.0;
        renderer.render_with_composer(&mut composer, &gpu.device, &gpu.queue, &scene, &cam, &out);
        let stats = renderer
            .spectral_caustics_stats()
            .expect("water caustics active");
        if force_fallback {
            assert!(!stats.used_gpu_compute);
        }
        assert_eq!(stats.emitter_count, 1);
        let px_t0 = out.read_rgba(&gpu.device, &gpu.queue).expect("readback");

        scene.time = 1.35;
        renderer.render_with_composer(&mut composer, &gpu.device, &gpu.queue, &scene, &cam, &out);
        let px_t1 = out.read_rgba(&gpu.device, &gpu.queue).expect("readback");

        let mut peak_boost = 0.0_f32;
        let mut peak_rb_sep = 0.0_f32;
        let mut temporal_diff = 0.0_f32;
        for y in 24..96 {
            for x in 24..136 {
                let c0 = pixel_rgb(&px_no_caustics, w, x, y);
                let a0 = pixel_rgb(&px_t0, w, x, y);
                let a1 = pixel_rgb(&px_t1, w, x, y);
                peak_boost = peak_boost.max(luma(a0) - luma(c0));
                peak_rb_sep = peak_rb_sep.max(((a0[0] - c0[0]) - (a0[2] - c0[2])).abs());
                temporal_diff += (luma(a1) - luma(a0)).abs();
            }
        }

        assert!(
            peak_boost > 14.0,
            "submerged pool bed (fallback={force_fallback}) must brighten along focused caustic webs (peak={peak_boost:.2})"
        );
        assert!(
            peak_rb_sep > 5.0,
            "water caustics (fallback={force_fallback}) must exhibit RGB chromatic separation (peak |dR - dB| = {peak_rb_sep:.2})"
        );
        assert!(
            temporal_diff > 400.0,
            "Gerstner water caustics (fallback={force_fallback}) must animate deterministically with scene.time (diff={temporal_diff:.1})"
        );
    }

    // Also verify live 60 Hz temporal EMA continuity + deterministic cut reset on compute GPUs:
    #[cfg(feature = "compute")]
    if relic_render::supports_spectral_caustics_compute(&gpu.device) {
        renderer.set_spectral_caustics_force_fallback(false);
        // Fresh cut render at t = 2.00 s:
        let mut fresh_renderer = Renderer::new(&gpu.device, composer.hdr_formats());
        scene.time = 2.00;
        fresh_renderer.render_with_composer(
            &mut composer,
            &gpu.device,
            &gpu.queue,
            &scene,
            &cam,
            &out,
        );
        let px_fresh_cut = out.read_rgba(&gpu.device, &gpu.queue).expect("readback");

        // Step 6 consecutive 60 Hz frames (`0.00 ..= 0.0833 s`) so ping-pong EMA history builds,
        // verify bounded smooth frame-to-frame step delta, then jump directly to `t = 2.00 s`
        // (`|dt| > 0.25 s` cut) and verify exact parity with `px_fresh_cut`!
        let mut prev_px = Vec::new();
        for f in 0..6_u32 {
            scene.time = f as f32 * (1.0 / 60.0);
            renderer.render_with_composer(
                &mut composer,
                &gpu.device,
                &gpu.queue,
                &scene,
                &cam,
                &out,
            );
            let cur_px = out.read_rgba(&gpu.device, &gpu.queue).expect("readback");
            if f >= 2 {
                let mut max_step_jump = 0.0_f32;
                for y in 24..96 {
                    for x in 24..136 {
                        let p0 = pixel_rgb(&prev_px, w, x, y);
                        let p1 = pixel_rgb(&cur_px, w, x, y);
                        max_step_jump = max_step_jump.max((luma(p1) - luma(p0)).abs());
                    }
                }
                assert!(
                    max_step_jump < 42.0,
                    "temporal EMA must prevent single-frame photon fold spikes at 60 Hz (frame {f} max_step_jump={max_step_jump:.2})"
                );
            }
            prev_px = cur_px;
        }

        scene.time = 2.00;
        renderer.render_with_composer(&mut composer, &gpu.device, &gpu.queue, &scene, &cam, &out);
        let px_after_cut = out.read_rgba(&gpu.device, &gpu.queue).expect("readback");
        let max_cut_diff = px_fresh_cut
            .iter()
            .zip(&px_after_cut)
            .map(|(a, b)| a.abs_diff(*b))
            .max()
            .unwrap_or(0);
        assert!(
            max_cut_diff <= 2,
            "large scene.time jump (> 0.25 s) must cleanly reset caustic EMA history with zero ghosting (max 8-bit dither diff = {max_cut_diff})"
        );
    }
}

/// Calm water over a wide bed under a low sun, seen by a still camera.
#[cfg(feature = "compute")]
fn build_calm_water_scene(depth: f32, sun_elevation: f32) -> Scene {
    let (sin, cos) = sun_elevation.to_radians().sin_cos();
    let mut scene = Scene::new()
        .with_background(0x0c141c)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.3))
        .with_directional_light(DirectionalLight::new(
            Vec3::new(0.94 * cos, sin, -0.34 * cos),
            2.0,
        ));
    scene.add_mesh(Mesh::new(PlaneGeometry::new(16.0, 30.0), bed_material()));
    scene.add_water(
        Water::new(16.0, 30.0)
            .with_position(Vec3::new(0.0, depth, 0.0))
            .with_surface(
                WaterSurface::lake()
                    .with_layer(
                        0,
                        WaveLayer::new(Vec2::new(1.0, 0.3), 3.2, 0.05).with_strength(0.22),
                    )
                    .with_layer(
                        1,
                        WaveLayer::new(Vec2::new(-0.4, 1.0), 1.1, 0.03).with_strength(0.14),
                    )
                    .with_clarity(3.0)
                    .with_reflectivity(0.0),
            ),
    );
    scene.set_caustics(Some(
        CausticConfig::new()
            .with_extent(28.0)
            .with_intensity(0.65)
            .with_water_wave_amplitude(0.75),
    ));
    scene
}

#[cfg(feature = "compute")]
fn bed_material() -> StandardMaterial {
    StandardMaterial::new([0.6, 0.55, 0.5], 0.0, 0.85)
}

/// The largest jump of a 32-pixel block's mean brightness (of 255) that the very next frame
/// takes back, over 90 frames at 60 Hz with a still camera. Waves that move on do not count.
#[cfg(feature = "compute")]
fn worst_one_frame_jump(gpu: &GpuContext, scene: &mut Scene) -> f32 {
    const BLOCK: usize = 32;
    let (w, h) = (640_u32, 352_u32);
    let out = OffscreenTarget::new(&gpu.device, w, h, TargetFormats::single_sample());
    let mut composer = EffectComposer::with_config(&gpu.device, w, h, 1, minimal_post(0.5));
    let mut renderer = Renderer::new(&gpu.device, composer.hdr_formats());
    let cam = PerspectiveCamera::new(1.257, w as f32 / h as f32, 0.1, 60.0)
        .look_at(Vec3::new(1.6, 1.7, 9.0), Vec3::new(0.0, 0.0, 3.0));

    let columns = w as usize / BLOCK;
    let blocks: Vec<Vec<f32>> = (0..90_u32)
        .map(|frame| {
            scene.time = 1.0 + frame as f32 / 60.0;
            renderer.render_with_composer(
                &mut composer,
                &gpu.device,
                &gpu.queue,
                scene,
                &cam,
                &out,
            );
            let px = out.read_rgba(&gpu.device, &gpu.queue).expect("readback");
            let mut means = vec![0.0_f32; columns * (h as usize / BLOCK)];
            for y in 0..h {
                for x in 0..w {
                    let block = y as usize / BLOCK * columns + x as usize / BLOCK;
                    means[block] += luma(pixel_rgb(&px, w, x, y)) / (BLOCK * BLOCK) as f32;
                }
            }
            means
        })
        .collect();
    let stats = renderer.spectral_caustics_stats().expect("caustics active");
    assert!(stats.used_gpu_compute);

    blocks
        .windows(3)
        .flat_map(|f| (0..f[0].len()).map(move |i| (f[1][i] - f[0][i], f[1][i] - f[2][i])))
        .filter(|(rise, fall)| rise * fall > 0.0)
        .map(|(rise, fall)| rise.abs().min(fall.abs()))
        .fold(0.0, f32::max)
}

/// A film of algae a few millimetres above the water spans the height of the waves: chosen by
/// the passing wave, it would catch the light in one frame and let it through in the next.
#[cfg(feature = "compute")]
#[test]
fn caustics_under_a_floating_sheet_do_not_flicker() {
    let Ok(gpu) = GpuContext::headless_compute() else {
        return;
    };
    if !relic_render::supports_spectral_caustics_compute(&gpu.device) {
        return;
    }
    // Above the water, level with it, and awash just below.
    for height in [0.006, 0.0, -0.006] {
        let mut scene = build_calm_water_scene(0.14, 21.0);
        let film = StandardMaterial::new([0.3, 0.4, 0.3], 0.0, 0.5)
            .with_opacity(0.92)
            .with_blend_mode(BlendMode::Alpha)
            .with_depth_write(false);
        scene.add_mesh(
            Mesh::new(PlaneGeometry::new(16.0, 12.0), film)
                .with_xyz(0.0, 0.14 + height, 0.0)
                .with_cast_shadow(false),
        );
        let jump = worst_one_frame_jump(&gpu, &mut scene);
        assert!(
            jump < 0.5,
            "light under a sheet {height} m from the water's surface must not come and go from frame to frame (worst jump = {jump:.2} of 255)"
        );
    }
}

/// Light that lands beside a step and light that lands on top of it are apart by the height of
/// the step, not because the water focuses it: taken for focus, the edges glow and jitter.
#[cfg(feature = "compute")]
#[test]
fn caustics_beside_steps_on_the_bed_do_not_flicker() {
    let Ok(gpu) = GpuContext::headless_compute() else {
        return;
    };
    if !relic_render::supports_spectral_caustics_compute(&gpu.device) {
        return;
    }
    let mut scene = build_calm_water_scene(1.0, 30.0);
    for i in 0..8 {
        let f = i as f32;
        scene.add_mesh(
            Mesh::new(BoxGeometry::new(0.8, 0.6, 0.64), bed_material()).with_xyz(
                -4.0 + f,
                0.3,
                6.0 - (f * 2.3) % 5.0,
            ),
        );
    }
    let jump = worst_one_frame_jump(&gpu, &mut scene);
    assert!(
        jump < 0.25,
        "the edges of boxes under water must not light up from frame to frame (worst jump = {jump:.2} of 255)"
    );
}

#[cfg(feature = "compute")]
#[test]
fn spectral_caustics_1600x900_gpu_pass_latency_benchmark() {
    let options = GpuContextOptions::new()
        .with_compute(true)
        .with_gpu_timings(true);
    let Ok(gpu) = GpuContext::headless_with(options) else {
        return;
    };
    if !relic_render::supports_spectral_caustics_compute(&gpu.device) {
        return;
    }

    let (w, h) = (1600_u32, 900_u32);
    let out = OffscreenTarget::new(&gpu.device, w, h, TargetFormats::single_sample());
    let mut composer = EffectComposer::with_config(&gpu.device, w, h, 1, minimal_post(0.5));
    let mut renderer = Renderer::new(&gpu.device, composer.hdr_formats());
    let timed = renderer.set_gpu_timings(&gpu.queue, true)
        && renderer.set_detailed_gpu_timings(&gpu.queue, true);

    let mut scene = build_lens_and_prism_test_scene(1.6);
    scene.add_water(
        Water::new(8.0, 8.0)
            .with_surface(WaterSurface::lake().with_clarity(3.2).with_distortion(0.22)),
    );
    let cam = PerspectiveCamera::new(0.8, w as f32 / h as f32, 0.1, 60.0)
        .look_at(Vec3::new(0.0, 3.8, 5.2), Vec3::new(0.0, 0.2, 0.0));

    // Warm pipelines, GPU clocks, and ring buffers for 12 unthrottled frames, then sample 24 timed frames.
    for frame in 0..12_u32 {
        scene.time = frame as f32 * (1.0 / 60.0);
        renderer.render_with_composer(&mut composer, &gpu.device, &gpu.queue, &scene, &cam, &out);
    }
    let mut samples_ms = Vec::new();
    let mut last_breakdown = String::new();
    for frame in 12..36_u32 {
        scene.time = frame as f32 * (1.0 / 60.0);
        renderer.render_with_composer(&mut composer, &gpu.device, &gpu.queue, &scene, &cam, &out);
        gpu.device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll");
        if timed && let Some(t) = renderer.gpu_timings() {
            let trace = t.pass_ms("caustics:trace").unwrap_or(0.0);
            let splat = t.pass_ms("caustics:splat").unwrap_or(0.0);
            let comp = t.pass_ms("spectral caustics").unwrap_or(0.0);
            let ms = trace + splat + comp;
            if ms > 0.0 {
                last_breakdown =
                    format!("trace={trace:.3}ms, splat={splat:.3}ms, composite={comp:.3}ms");
                samples_ms.push(ms);
            }
        }
    }

    if !samples_ms.is_empty() {
        samples_ms.sort_by(f64::total_cmp);
        let median_ms = samples_ms[samples_ms.len() / 2];
        let p90_ms = samples_ms[(samples_ms.len() * 9) / 10];
        eprintln!(
            "[spectral_caustics 1600x900] 256x256 photons -> 512x512 Rgba16Float: median={median_ms:.3} ms, p90={p90_ms:.3} ms ({last_breakdown})"
        );
        // Enforce tight hardware-GPU latency budget only on real GPUs (software adapters like
        // Linux CI Lavapipe rasterize 1600×900 on CPU in ~60 ms).
        let is_cpu_adapter = gpu.adapter.get_info().device_type == wgpu::DeviceType::Cpu;
        if !is_cpu_adapter {
            let budget_ms = if cfg!(debug_assertions) { 4.0 } else { 0.85 };
            assert!(
                median_ms < budget_ms,
                "spectral caustics 1600x900 median GPU latency {median_ms:.3} ms exceeded {budget_ms:.2} ms budget"
            );
        }
    }
}
