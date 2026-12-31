//! Integration tests for Wave 37A: interactive deformable snow/sand/mud trails, raking berm
//! self-shadows, track-cavity AO, and view-dependent crystalline micro-facet glints.

use relic_core::glam::Vec3;
use relic_core::{
    AmbientLight, DeformImprint, DeformableSurfaceConfig, DeformableSurfaceField,
    DeformableSurfacePreset, DirectionalLight, HemisphereLight, PerspectiveCamera, Scene,
};
use relic_render::{
    EffectComposer, GpuContext, OffscreenTarget, PostProcessConfig, Renderer, TargetFormats,
    ToneMapping,
};

fn build_raking_snow_scene(field: DeformableSurfaceField) -> Scene {
    let sun_dir = Vec3::new(-0.82, 0.25, -0.51).normalize();
    let mut scene = Scene::new()
        .with_background(0x101826)
        .with_ambient_light(AmbientLight::new(0x7aa4dc, 0.22))
        .with_hemisphere_light(HemisphereLight::new(0x7ab0f0, 0x243044, 0.50))
        .with_directional_light(
            DirectionalLight::new(sun_dir, 3.2)
                .with_color_hex(0xffca84)
                .with_cast_shadow(true),
        )
        .with_deformable_surface(field);
    scene.studio_fill_intensity = 0.0;
    scene
}

fn pixel_luma(px: &[u8]) -> f32 {
    0.2126 * f32::from(px[0]) + 0.7152 * f32::from(px[1]) + 0.0722 * f32::from(px[2])
}

#[test]
fn unused_deformable_pass_stays_unallocated_and_presets_preserve_determinism() {
    let cfg = DeformableSurfaceConfig::fresh_snow()
        .with_uniform_size(12.0)
        .with_resolution(128)
        .with_recovery_rate(0.12);
    let mut a = DeformableSurfaceField::new(cfg);
    let mut b = DeformableSurfaceField::new(cfg);
    for step in 0..60 {
        let x = -3.0 + (step as f32) * 0.10;
        let z = ((step as f32) * 0.15).sin() * 1.4;
        let imp = DeformImprint::new(Vec3::new(x, 0.0, z), 0.52, 0.24)
            .with_velocity(Vec3::new(2.0, 0.0, 0.5));
        a.stamp_imprint(imp);
        b.stamp_imprint(imp);
        a.step(1.0 / 60.0);
        b.step(1.0 / 60.0);
    }
    assert_eq!(a.depth_channel(), b.depth_channel());
    assert_eq!(a.berm_channel(), b.berm_channel());

    let (dep, rim) = a.displaced_volume_stats();
    assert!(dep > 0.1 && rim > 0.04, "dep={dep}, rim={rim}");

    let Ok(gpu) = GpuContext::headless() else {
        return;
    };
    let target = OffscreenTarget::new(&gpu.device, 128, 96, TargetFormats::default());
    let mut renderer = Renderer::new(&gpu.device, target.formats());
    let empty_scene = Scene::new();
    let cam = PerspectiveCamera::new(0.65, target.aspect(), 0.1, 80.0)
        .look_at(Vec3::new(0.0, 3.0, 6.0), Vec3::ZERO);
    renderer.render(&gpu.device, &gpu.queue, &empty_scene, &cam, &target);
    assert!(
        !renderer.has_deformable_surface_pass(),
        "scenes without deformable_surface must compile zero deformable pipelines"
    );
}

#[test]
fn carved_tracks_visibly_differ_from_undisturbed_snow_and_presets_render() {
    let gpu = match GpuContext::headless() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("skipping headless GPU deformable test: {e}");
            return;
        }
    };

    let (w, h) = (320_u32, 200_u32);
    let target = OffscreenTarget::new(&gpu.device, w, h, TargetFormats::default());
    let mut renderer = Renderer::new(&gpu.device, target.formats());
    let mut composer = EffectComposer::with_config(
        &gpu.device,
        w,
        h,
        target.formats().samples,
        PostProcessConfig::default().with_tone_mapping(ToneMapping::AgX),
    );

    let base_cfg = DeformableSurfaceConfig::fresh_snow()
        .with_uniform_size(12.0)
        .with_resolution(256)
        .with_mesh_subdivisions(160)
        .with_glint_intensity(1.4);

    let camera = PerspectiveCamera::new(0.62, target.aspect(), 0.1, 80.0)
        .look_at(Vec3::new(0.0, 3.4, 5.6), Vec3::new(0.0, 0.0, 0.0));

    // 1. Render undisturbed fresh snow.
    let flat_scene = build_raking_snow_scene(DeformableSurfaceField::new(base_cfg));
    renderer.render_with_composer(
        &mut composer,
        &gpu.device,
        &gpu.queue,
        &flat_scene,
        &camera,
        &target,
    );
    assert!(renderer.has_deformable_surface_pass());
    let flat_rgba = target
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("flat snow readback");

    // 2. Carve intersecting boulder & parallel sled tracks across the center of the snowfield.
    let mut carved_field = DeformableSurfaceField::new(base_cfg);
    carved_field.stamp_imprint(
        DeformImprint::capsule(
            Vec3::new(-3.2, 0.0, -0.6),
            Vec3::new(3.2, 0.0, 0.6),
            0.72,
            0.28,
        )
        .with_berm_scale(1.2),
    );
    carved_field.stamp_imprint(DeformImprint::capsule(
        Vec3::new(-0.8, 0.0, -2.8),
        Vec3::new(0.9, 0.0, 2.6),
        0.52,
        0.26,
    ));
    let carved_scene = build_raking_snow_scene(carved_field.clone());
    renderer.render_with_composer(
        &mut composer,
        &gpu.device,
        &gpu.queue,
        &carved_scene,
        &camera,
        &target,
    );
    let carved_rgba = target
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("carved snow readback");

    // Measure pixel difference across the central track region.
    let mut differing_pixels = 0_u32;
    let mut darker_groove_pixels = 0_u32;
    let mut brighter_rim_pixels = 0_u32;
    let mut max_luma_delta = 0.0_f32;
    for y in (h / 4)..(3 * h / 4) {
        for x in (w / 5)..(4 * w / 5) {
            let off = ((y * w + x) * 4) as usize;
            let lf = pixel_luma(&flat_rgba[off..off + 4]);
            let lc = pixel_luma(&carved_rgba[off..off + 4]);
            let dl = lc - lf;
            if dl.abs() > 8.0 {
                differing_pixels += 1;
            }
            if dl < -14.0 {
                darker_groove_pixels += 1;
            }
            if dl > 6.0 {
                brighter_rim_pixels += 1;
            }
            max_luma_delta = max_luma_delta.max(dl.abs());
        }
    }

    assert!(
        differing_pixels > 800 && darker_groove_pixels > 250 && max_luma_delta > 28.0,
        "carved tracks must visibly contrast against undisturbed snow (differing={differing_pixels}, darker_groove={darker_groove_pixels}, brighter_rim={brighter_rim_pixels}, max_delta={max_luma_delta:.1})"
    );

    // Verify WetSand and SoftMud presets also render distinctly without errors.
    for preset in [
        DeformableSurfacePreset::WetSand,
        DeformableSurfacePreset::SoftMud,
    ] {
        let mut preset_field = carved_field.clone();
        preset_field.set_config(base_cfg.with_preset(preset));
        let preset_scene = build_raking_snow_scene(preset_field);
        renderer.render_with_composer(
            &mut composer,
            &gpu.device,
            &gpu.queue,
            &preset_scene,
            &camera,
            &target,
        );
        let preset_rgba = target
            .read_rgba(&gpu.device, &gpu.queue)
            .expect("preset readback");
        let center_off = (((h / 2) * w + (w / 2)) * 4) as usize;
        // Snow is cool/bright blue-white; sand/mud have warmer R > B albedo balance.
        assert!(
            preset_rgba[center_off] > preset_rgba[center_off + 2],
            "{preset:?} should render warmer R > B than glacial snow: {:?}",
            &preset_rgba[center_off..center_off + 4]
        );
    }
}

#[test]
fn crystalline_micro_glints_sparkle_and_respond_to_view_angle() {
    let gpu = match GpuContext::headless() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("skipping headless GPU glint test: {e}");
            return;
        }
    };

    let (w, h) = (320_u32, 200_u32);
    let target = OffscreenTarget::new(&gpu.device, w, h, TargetFormats::default());
    let mut renderer = Renderer::new(&gpu.device, target.formats());

    let no_glint_cfg = DeformableSurfaceConfig::fresh_snow()
        .with_uniform_size(12.0)
        .with_resolution(128)
        .with_mesh_subdivisions(128)
        .with_glint_intensity(0.0);
    let glint_cfg = no_glint_cfg
        .with_glint_intensity(2.6)
        .with_glint_density(92.0);

    // Look toward the sun-facing snowfield where crystalline facets catch solar reflections.
    let cam_a = PerspectiveCamera::new(0.58, target.aspect(), 0.1, 80.0)
        .look_at(Vec3::new(2.4, 2.2, 3.4), Vec3::new(-0.8, 0.0, -0.6));
    let cam_b = PerspectiveCamera::new(0.58, target.aspect(), 0.1, 80.0)
        .look_at(Vec3::new(2.62, 2.24, 3.22), Vec3::new(-0.8, 0.0, -0.6));

    let scene_no_glint = build_raking_snow_scene(DeformableSurfaceField::new(no_glint_cfg));
    let scene_glint = build_raking_snow_scene(DeformableSurfaceField::new(glint_cfg));

    renderer.render(&gpu.device, &gpu.queue, &scene_no_glint, &cam_a, &target);
    let img_no_glint = target.read_rgba(&gpu.device, &gpu.queue).expect("no glint");

    renderer.render(&gpu.device, &gpu.queue, &scene_glint, &cam_a, &target);
    let img_glint_a = target
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("glint cam A");

    renderer.render(&gpu.device, &gpu.queue, &scene_glint, &cam_b, &target);
    let img_glint_b = target
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("glint cam B");

    // 1. At identical camera A, enabling micro-glints adds localized bright sparkle highlights.
    let mut sparkle_pixels_a = 0_u32;
    let mut max_sparkle_boost = 0.0_f32;
    for (px_base, px_glint) in img_no_glint
        .as_chunks::<4>()
        .0
        .iter()
        .zip(img_glint_a.as_chunks::<4>().0.iter())
    {
        let boost = pixel_luma(px_glint) - pixel_luma(px_base);
        if boost > 12.0 {
            sparkle_pixels_a += 1;
        }
        max_sparkle_boost = max_sparkle_boost.max(boost);
    }
    assert!(
        sparkle_pixels_a >= 15 && max_sparkle_boost > 20.0,
        "expected crisp crystalline micro-glint highlights (sparkle_pixels={sparkle_pixels_a}, max_boost={max_sparkle_boost:.1})"
    );

    // 2. Orbiting slightly from cam_a to cam_b changes the half-vector H = normalize(L + V),
    // causing view-dependent sparkle response to shift way more than smooth base diffuse snow!
    renderer.render(&gpu.device, &gpu.queue, &scene_no_glint, &cam_b, &target);
    let img_no_glint_b = target
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("no glint cam B");

    let mut base_high_diff = 0_u32;
    let mut glint_high_diff = 0_u32;
    for i in 0..(w * h) as usize {
        let off = i * 4;
        let d_base = (pixel_luma(&img_no_glint[off..off + 4])
            - pixel_luma(&img_no_glint_b[off..off + 4]))
        .abs();
        let d_glint =
            (pixel_luma(&img_glint_a[off..off + 4]) - pixel_luma(&img_glint_b[off..off + 4])).abs();
        if d_base > 14.0 {
            base_high_diff += 1;
        }
        if d_glint > 14.0 {
            glint_high_diff += 1;
        }
    }
    assert!(
        glint_high_diff > base_high_diff + 20,
        "glint highlights must respond to view-angle changes (glint_high_diff={glint_high_diff}, base_high_diff={base_high_diff})"
    );
}
