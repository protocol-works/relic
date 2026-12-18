//! End-to-end GPU tests for single-tile dual-hemisphere octahedral point-light shadows and opt-in
//! PCSS contact-hardening soft shadows.

use glam::Vec3;
use relic_core::{
    AmbientLight, BoxGeometry, DirectionalLight, Mesh, OrthographicCamera, PerspectiveCamera,
    PlaneGeometry, PointLight, Scene, SphereGeometry, SpotLight, StandardMaterial,
};
use relic_render::{GpuContext, OffscreenTarget, Renderer, TargetFormats};

fn sample_luma(rgba: &[u8], w: u32, h: u32, x: u32, y: u32) -> f32 {
    let cx = x.min(w - 1);
    let cy = y.min(h - 1);
    let i = ((cy * w + cx) * 4) as usize;
    0.2126 * f32::from(rgba[i]) + 0.7152 * f32::from(rgba[i + 1]) + 0.0722 * f32::from(rgba[i + 2])
}

#[test]
fn shadow_light_radius_builders_default_zero_and_clamp_negative() {
    let dir = DirectionalLight::default();
    assert_eq!(dir.shadow_light_radius, 0.0);
    assert_eq!(dir.with_shadow_light_radius(-1.0).shadow_light_radius, 0.0);
    assert!((dir.with_shadow_light_radius(0.45).shadow_light_radius - 0.45).abs() < 1e-6);

    let pt = PointLight::new(Vec3::ZERO, 0xffffff, 2.0, 10.0);
    assert_eq!(pt.shadow_light_radius, 0.0);
    assert_eq!(pt.with_shadow_light_radius(-0.5).shadow_light_radius, 0.0);
    assert!((pt.with_shadow_light_radius(0.3).shadow_light_radius - 0.3).abs() < 1e-6);

    let spot = SpotLight::look_at(Vec3::Y * 4.0, Vec3::ZERO, 0xffffff, 2.0, 12.0, 0.5);
    assert_eq!(spot.shadow_light_radius, 0.0);
    assert_eq!(spot.with_shadow_light_radius(-2.0).shadow_light_radius, 0.0);
    assert!((spot.with_shadow_light_radius(0.25).shadow_light_radius - 0.25).abs() < 1e-6);
}

#[test]
fn octahedral_point_light_casts_accurate_shadows_in_all_6_directions() {
    let Ok(gpu) = GpuContext::headless() else {
        return;
    };
    let formats = TargetFormats {
        samples: 1,
        ..TargetFormats::default()
    };
    let (w, h) = (128_u32, 128_u32);
    let target = OffscreenTarget::new(&gpu.device, w, h, formats);
    let mut renderer = Renderer::new(&gpu.device, formats);

    let mut scene = Scene::new()
        .with_ambient_light(AmbientLight::new(0xffffff, 0.01))
        .with_environment_intensity(0.0)
        .with_studio_fill_intensity(0.0);
    scene.directional_light.intensity = 0.0;

    let wall_mat = StandardMaterial::dielectric_hex(0xe8e8e8, 0.85);
    let sphere_mat = StandardMaterial::dielectric_hex(0x404040, 0.7);

    // Closed box room with walls at ±5 on X, Y, Z.
    let wall_specs: [(Vec3, Vec3); 6] = [
        (Vec3::new(5.0, 0.0, 0.0), Vec3::new(0.2, 10.4, 10.4)),
        (Vec3::new(-5.0, 0.0, 0.0), Vec3::new(0.2, 10.4, 10.4)),
        (Vec3::new(0.0, 5.0, 0.0), Vec3::new(10.4, 0.2, 10.4)),
        (Vec3::new(0.0, -5.0, 0.0), Vec3::new(10.4, 0.2, 10.4)),
        (Vec3::new(0.0, 0.0, 5.0), Vec3::new(10.4, 10.4, 0.2)),
        (Vec3::new(0.0, 0.0, -5.0), Vec3::new(10.4, 10.4, 0.2)),
    ];
    for (pos, size) in wall_specs {
        scene.add_mesh(
            Mesh::new(BoxGeometry::new(size.x, size.y, size.z), wall_mat).with_position(pos),
        );
    }

    // 6 occluder spheres along ±X, ±Y, ±Z at distance 2.2 from the central point light.
    let directions: [(&str, Vec3, Vec3, Vec3); 6] = [
        ("+X", Vec3::X, Vec3::Y, Vec3::new(4.85, 2.5, 2.5)),
        ("-X", Vec3::NEG_X, Vec3::Y, Vec3::new(-4.85, 2.5, -2.5)),
        ("+Y", Vec3::Y, Vec3::NEG_Z, Vec3::new(2.5, 4.85, 2.5)),
        ("-Y", Vec3::NEG_Y, Vec3::Z, Vec3::new(-2.5, -4.85, 2.5)),
        ("+Z", Vec3::Z, Vec3::Y, Vec3::new(2.5, 2.5, 4.85)),
        ("-Z", Vec3::NEG_Z, Vec3::Y, Vec3::new(-2.5, 2.5, -4.85)),
    ];
    for &(_, dir, _, _) in &directions {
        scene.add_mesh(
            Mesh::new(SphereGeometry::new(0.55, 20), sphere_mat).with_position(dir * 2.2),
        );
    }

    scene.add_point_light(
        PointLight::new(Vec3::ZERO, 0xffffff, 24.0, 14.0)
            .with_cast_shadow(true)
            .with_shadow_bias(0.004),
    );

    // Inspect each of the 6 walls from past the occluder sphere (at dir * 3.1 looking toward
    // dir * 4.9) so the camera sees the wall center (shadow umbra) and an unoccluded wall point.
    for &(label, dir, up, lit_world) in &directions {
        let shadow_world = dir * 4.85;
        let eye = dir * 2.85 + up * 0.15;
        let cam = PerspectiveCamera::new(1.25, 1.0, 0.1, 20.0).look_at_with_up(eye, dir * 4.85, up);

        renderer.render(&gpu.device, &gpu.queue, &scene, &cam, &target);
        let rgba = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");

        let [sx, sy] = cam
            .project_to_screen(shadow_world, w as f32, h as f32)
            .expect("shadow point in view");
        let [lx, ly] = cam
            .project_to_screen(lit_world, w as f32, h as f32)
            .expect("lit point in view");

        let shadow_luma = sample_luma(&rgba, w, h, sx as u32, sy as u32);
        let lit_luma = sample_luma(&rgba, w, h, lx as u32, ly as u32);

        assert!(
            lit_luma > shadow_luma + 30.0,
            "octahedral point shadow direction {label} failed: shadow_luma={shadow_luma:.1}, lit_luma={lit_luma:.1}"
        );
    }
}

#[test]
fn four_shadow_casting_point_lights_fit_simultaneously_in_single_atlas() {
    let Ok(gpu) = GpuContext::headless() else {
        return;
    };
    let formats = TargetFormats {
        samples: 1,
        ..TargetFormats::default()
    };
    let (w, h) = (128_u32, 128_u32);
    let target = OffscreenTarget::new(&gpu.device, w, h, formats);
    let mut renderer = Renderer::new(&gpu.device, formats);

    let mut scene = Scene::new()
        .with_ambient_light(AmbientLight::new(0xffffff, 0.01))
        .with_environment_intensity(0.0)
        .with_studio_fill_intensity(0.0);
    scene.directional_light.intensity = 0.0;

    scene.add_mesh(Mesh::new(
        PlaneGeometry::new(20.0, 20.0),
        StandardMaterial::dielectric_hex(0xe8e8e8, 0.85),
    ));

    // 4 shadow-casting point lights (previously 4 * 6 = 24 > 16 tiles, now only 4 tiles!).
    let light_positions = [
        Vec3::new(-4.0, 2.5, -4.0),
        Vec3::new(4.0, 2.5, -4.0),
        Vec3::new(-4.0, 2.5, 4.0),
        Vec3::new(4.0, 2.5, 4.0),
    ];
    for pos in light_positions {
        scene.add_point_light(
            PointLight::new(pos, 0xffffff, 10.0, 6.5)
                .with_cast_shadow(true)
                .with_shadow_light_radius(0.15),
        );
        // Blocker directly beneath each point light.
        scene.add_mesh(
            Mesh::new(
                BoxGeometry::new(1.0, 0.6, 1.0),
                StandardMaterial::dielectric_hex(0x303030, 0.8),
            )
            .with_position(Vec3::new(pos.x, 1.0, pos.z)),
        );
    }

    let cam = OrthographicCamera::new(7.5, 1.0, 0.1, 30.0).look_at_with_up(
        Vec3::new(0.0, 12.0, 0.0),
        Vec3::ZERO,
        Vec3::NEG_Z,
    );
    renderer.render(&gpu.device, &gpu.queue, &scene, &cam, &target);
    let rgba = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");

    // Verify the 4th light's lit area is illuminated (meaning all 4 point lights got shadow slots
    // and rendered cleanly).
    let [lx, ly] = cam
        .project_to_screen(Vec3::new(5.5, 0.0, 5.5), w as f32, h as f32)
        .expect("lit point in view");
    let lit_luma = sample_luma(&rgba, w, h, lx as u32, ly as u32);
    assert!(
        lit_luma > 25.0,
        "4th shadow-casting point light should illuminate its corner: lit_luma={lit_luma:.1}"
    );
}

#[test]
fn pcss_contact_hardening_softens_elevated_shadow_more_than_contact_shadow() {
    let Ok(gpu) = GpuContext::headless() else {
        return;
    };
    let formats = TargetFormats {
        samples: 1,
        ..TargetFormats::default()
    };
    let (w, h) = (256_u32, 256_u32);
    let target = OffscreenTarget::new(&gpu.device, w, h, formats);
    let mut renderer = Renderer::new(&gpu.device, formats);

    let build_scene = |light_radius: f32| {
        let mut scene = Scene::new()
            .with_ambient_light(AmbientLight::new(0xffffff, 0.01))
            .with_environment_intensity(0.0)
            .with_studio_fill_intensity(0.0);
        scene.directional_light = DirectionalLight::new(Vec3::Y, 1.8)
            .with_cast_shadow(true)
            .with_shadow_extent(8.0)
            .with_shadow_bias(0.002)
            .with_shadow_light_radius(light_radius);

        scene.add_mesh(Mesh::new(
            PlaneGeometry::new(16.0, 16.0),
            StandardMaterial::dielectric_hex(0xf0f0f0, 0.9),
        ));
        // Caster A: low (contact shadow) at x = -2.2, bottom at y = 0.05.
        scene.add_mesh(
            Mesh::new(
                BoxGeometry::new(1.6, 0.4, 2.0),
                StandardMaterial::dielectric_hex(0x202020, 0.8),
            )
            .with_position(Vec3::new(-2.2, 0.25, 0.0)),
        );
        // Caster B: elevated (soft penumbra) at x = +2.2, bottom at y = 4.0.
        scene.add_mesh(
            Mesh::new(
                BoxGeometry::new(1.6, 0.4, 2.0),
                StandardMaterial::dielectric_hex(0x202020, 0.8),
            )
            .with_position(Vec3::new(2.2, 4.2, 0.0)),
        );
        scene
    };

    // Camera positioned at y = 1.6 looking straight down so Caster B (at y = 4.2) is behind the
    // camera and we see its unobstructed shadow on the floor, while Caster A's edge at x = -1.4
    // is visible right beside it on the floor!
    let cam = OrthographicCamera::new(4.5, 1.0, 0.1, 10.0).look_at_with_up(
        Vec3::new(0.0, 2.2, 0.0),
        Vec3::ZERO,
        Vec3::NEG_Z,
    );

    let scene_pcf = build_scene(0.0);
    renderer.render(&gpu.device, &gpu.queue, &scene_pcf, &cam, &target);
    let rgba_pcf = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");

    let scene_pcss = build_scene(1.0);
    renderer.render(&gpu.device, &gpu.queue, &scene_pcss, &cam, &target);
    let rgba_pcss = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");

    // Measure lit reference at (0, 0, 3.0) — must match between PCF and PCSS.
    let [rx, ry] = cam
        .project_to_screen(Vec3::new(0.0, 0.0, 3.0), w as f32, h as f32)
        .expect("ref point");
    let lit_pcf = sample_luma(&rgba_pcf, w, h, rx as u32, ry as u32);
    let lit_pcss = sample_luma(&rgba_pcss, w, h, rx as u32, ry as u32);
    assert!(
        (lit_pcf - lit_pcss).abs() < 2.0 && lit_pcf > 100.0,
        "lit floor must match between PCF ({lit_pcf:.1}) and PCSS ({lit_pcss:.1})"
    );

    // Count intermediate-penumbra pixels (15%..85% of lit_pcss) along the outer edge of
    // Caster B's shadow (x in [2.6..3.6], z = 0.0) for PCF vs PCSS.
    let count_penumbra = |rgba: &[u8], x_start: f32, x_end: f32| -> u32 {
        let lo = lit_pcf * 0.15;
        let hi = lit_pcf * 0.85;
        let mut count = 0u32;
        for step in 0..48 {
            let t = step as f32 / 47.0;
            let wx = x_start + (x_end - x_start) * t;
            let [sx, sy] = cam
                .project_to_screen(Vec3::new(wx, 0.0, 0.0), w as f32, h as f32)
                .expect("sample point");
            let luma = sample_luma(rgba, w, h, sx as u32, sy as u32);
            if luma > lo && luma < hi {
                count += 1;
            }
        }
        count
    };

    let elevated_pcf = count_penumbra(&rgba_pcf, 2.5, 3.6);
    let elevated_pcss = count_penumbra(&rgba_pcss, 2.5, 3.6);
    let contact_pcss = count_penumbra(&rgba_pcss, -1.45, -0.35);

    assert!(
        elevated_pcss > elevated_pcf,
        "PCSS should soften elevated caster's penumbra compared to PCF: elevated_pcss={elevated_pcss}, elevated_pcf={elevated_pcf}"
    );
    assert!(
        elevated_pcss > contact_pcss,
        "PCSS should keep contact shadow crisper than elevated shadow: elevated_pcss={elevated_pcss}, contact_pcss={contact_pcss}"
    );
}
