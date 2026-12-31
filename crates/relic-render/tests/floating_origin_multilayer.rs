//! Headless GPU integration tests for double-precision (`DVec3`) floating-origin rendering
//! ([`WorldOrigin`]) at `1,000 km` scale and multi-layer height-contrasted PBR surface blending
//! ([`MaterialLayer`] / [`MaterialLayerBlend`]).

use std::path::Path;

use relic_core::glam::{DVec3, Quat, Vec3};
use relic_core::{
    AmbientLight, BoxGeometry, Camera, CylinderGeometry, DirectionalLight, EnvironmentConfig,
    EnvironmentMap, Geometry, MaterialLayer, MaterialLayerBlend, Mesh, MeshData, PerspectiveCamera,
    PlaneGeometry, PointLight, Scene, SphereGeometry, SpotLight, StandardMaterial, Texture2D,
    Transform, Vertex, WorldOrigin, encode_png,
};
use relic_render::{
    BloomConfig, EffectComposer, GpuContext, OffscreenTarget, PostProcessConfig, Renderer,
    SsaoConfig, TaaConfig, TargetFormats, ToneMapping,
};

fn gpu() -> Option<GpuContext> {
    match GpuContext::headless() {
        Ok(gpu) => Some(gpu),
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            None
        }
    }
}

fn max_and_count_rgba_diff(a: &[u8], b: &[u8]) -> (u8, usize) {
    assert_eq!(a.len(), b.len(), "RGBA buffers must have equal byte length");
    let mut max_diff = 0_u8;
    let mut diff_pixels = 0_usize;
    for (pa, pb) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0.iter()) {
        let d0 = pa[0].abs_diff(pb[0]);
        let d1 = pa[1].abs_diff(pb[1]);
        let d2 = pa[2].abs_diff(pb[2]);
        let d3 = pa[3].abs_diff(pb[3]);
        let px_max = d0.max(d1).max(d2).max(d3);
        if px_max > 0 {
            diff_pixels += 1;
            max_diff = max_diff.max(px_max);
        }
    }
    (max_diff, diff_pixels)
}

fn mean_rgb_in_rect(rgba: &[u8], width: u32, x0: u32, y0: u32, x1: u32, y1: u32) -> [f32; 3] {
    let mut sum = [0.0_f64; 3];
    let mut count = 0_u64;
    for y in y0..y1 {
        for x in x0..x1 {
            let idx = ((y * width + x) * 4) as usize;
            sum[0] += f64::from(rgba[idx]);
            sum[1] += f64::from(rgba[idx + 1]);
            sum[2] += f64::from(rgba[idx + 2]);
            count += 1;
        }
    }
    let inv = 1.0 / (count.max(1) as f64);
    [
        (sum[0] * inv) as f32,
        (sum[1] * inv) as f32,
        (sum[2] * inv) as f32,
    ]
}

/// Procedural normal + height (`alpha`) relief map with alternating deep carved grooves
/// (`height = 0.08`) and crisp raised stone/metal ridges (`height = 0.94`).
fn grooved_relief_normal_height_map(size: u32, periods: u32) -> Texture2D {
    let mut rgba = Vec::with_capacity((size * size * 4) as usize);
    let tau = std::f32::consts::TAU;
    for y in 0..size {
        let v = (y as f32 + 0.5) / size as f32;
        for x in 0..size {
            let u = (x as f32 + 0.5) / size as f32;
            let phase = u * periods as f32 * tau;
            let wave = phase.cos();
            let slope = -phase.sin() * 0.65;
            let cross_ripple = (v * periods as f32 * 0.5 * tau).sin() * 0.15;
            let h = (0.51 + 0.43 * wave + 0.05 * cross_ripple).clamp(0.04, 0.98);
            let n = Vec3::new(-slope, -cross_ripple * 0.5, 1.0).normalize();
            let enc = |c: f32| ((c * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
            rgba.push(enc(n.x));
            rgba.push(enc(n.y));
            rgba.push(enc(n.z));
            rgba.push((h * 255.0).round() as u8);
        }
    }
    Texture2D::from_linear_rgba8(size, size, rgba)
}

/// Builds a fine-detail shadowed architectural test scene either anchored via double-precision
/// [`WorldOrigin`] (`use_floating_origin = true`) or baked directly into naive single-precision
/// `f32` world coordinates (`use_floating_origin = false`).
fn build_precision_scene(
    origin: DVec3,
    cam_pan_x_m: f64,
    use_floating_origin: bool,
    env: EnvironmentMap,
) -> (Scene, Camera) {
    let anchor = if use_floating_origin {
        WorldOrigin::from_dvec3(origin)
    } else {
        WorldOrigin::ZERO
    };
    let naive_offset = if use_floating_origin {
        Vec3::ZERO
    } else {
        origin.as_vec3()
    };

    let mut scene = Scene::new()
        .with_background(0x0d131c)
        .with_world_origin(anchor)
        .with_ambient_light(AmbientLight::new(0x8aa4c8, 0.18))
        .with_directional_light(
            DirectionalLight::new(Vec3::new(0.52, 0.78, 0.34), 2.8)
                .with_cast_shadow(true)
                .with_cascades(2),
        )
        .with_environment(EnvironmentConfig::new(env).with_intensity(0.55));

    let relief_tex = scene.add_texture(grooved_relief_normal_height_map(64, 6));

    // Anchor a hierarchical parent group at `anchor` (+ `naive_offset` when unanchored).
    let sector = scene.add_group_with_origin(
        "precision_sector",
        anchor,
        Transform::from_xyz(naive_offset.x, naive_offset.y, naive_offset.z),
    );

    // Ground courtyard slab.
    let floor_mat = StandardMaterial::dielectric_hex(0x3a404a, 0.72)
        .with_normal_map(relief_tex)
        .with_uv_scale(4.0, 4.0);
    scene.add_mesh_to(
        sector,
        Mesh::new(BoxGeometry::new(9.0, 0.24, 9.0), floor_mat).with_xyz(0.0, -0.12, 0.0),
    );

    // Fine 2.4 cm precision survey grille bars casting razor-sharp shadows across a plinth.
    let rail_mat = StandardMaterial::metal_hex(0xd8c08a, 0.24);
    for i in -5..=5 {
        let x = i as f32 * 0.14;
        scene.add_mesh_to(
            sector,
            Mesh::new(BoxGeometry::new(0.024, 1.45, 0.024), rail_mat).with_xyz(x, 0.725, 0.35),
        );
    }
    scene.add_mesh_to(
        sector,
        Mesh::new(BoxGeometry::new(1.65, 0.035, 0.045), rail_mat).with_xyz(0.0, 1.44, 0.35),
    );

    // Sculpted sphere + rotated cylinder receiver behind the precision grille.
    let receiver_mat = StandardMaterial::dielectric_hex(0xc9cfd8, 0.42)
        .with_normal_map(relief_tex)
        .with_normal_scale(0.55);
    scene.add_mesh_to(
        sector,
        Mesh::new(BoxGeometry::new(2.2, 0.55, 1.2), receiver_mat).with_xyz(0.0, 0.275, -0.35),
    );
    scene.add_mesh_to(
        sector,
        Mesh::new(
            SphereGeometry::new(0.38, 36),
            StandardMaterial::dielectric_hex(0x2b5f9e, 0.28).with_clearcoat(0.85, 0.08),
        )
        .with_xyz(-0.58, 0.93, -0.32),
    );
    scene.add_mesh_to(
        sector,
        Mesh::new(
            CylinderGeometry::uniform(0.24, 0.82, 32),
            StandardMaterial::metal_hex(0xc97a4b, 0.30),
        )
        .with_transform(
            Transform::from_xyz(0.58, 0.96, -0.34).with_rotation(Quat::from_rotation_z(0.22)),
        ),
    );

    // Directly anchored root mesh (verifying root `Mesh::with_world_origin` alongside group hierarchy).
    scene.add_mesh(
        Mesh::new(SphereGeometry::new(0.22, 28), StandardMaterial::gold())
            .with_world_origin(anchor)
            .with_xyz(naive_offset.x, naive_offset.y + 0.77, naive_offset.z - 0.30),
    );

    // Shadow-casting warm spot light and cool fill point light anchored to the same origin.
    scene.add_spot_light(
        SpotLight::new(
            naive_offset + Vec3::new(-1.9, 2.6, 1.8),
            Vec3::new(0.55, -0.74, -0.58),
            0xffd6a3,
            5.5,
            12.0,
            0.55,
        )
        .with_world_origin(anchor)
        .with_cast_shadow(true),
    );
    scene.add_point_light(
        PointLight::new(naive_offset + Vec3::new(1.8, 1.6, 1.4), 0x8cc6ff, 2.6, 9.0)
            .with_world_origin(anchor)
            .with_cast_shadow(true),
    );

    let local_eye = DVec3::new(cam_pan_x_m, 1.32, 2.55);
    let local_target = DVec3::new(cam_pan_x_m * 0.5, 0.76, -0.22);
    let camera = if use_floating_origin {
        *PerspectiveCamera::new(0.72, 16.0 / 10.0, 0.08, 120.0)
            .look_at(local_eye.as_vec3(), local_target.as_vec3())
            .with_world_origin(anchor)
    } else {
        *PerspectiveCamera::new(0.72, 16.0 / 10.0, 0.08, 120.0).look_at(
            (origin + local_eye).as_vec3(),
            (origin + local_target).as_vec3(),
        )
    };

    (scene, camera)
}

#[test]
fn floating_origin_1000km_is_pixel_identical_to_world_zero_and_eliminates_f32_jitter() {
    let Some(gpu) = gpu() else {
        return;
    };

    let (w, h) = (320_u32, 200_u32);
    let km_1000 = DVec3::new(1_000_000.0, 0.0, 1_000_000.0);
    let shared_env = EnvironmentMap::studio_softbox(64, 32);

    // 1. Direct MSAA forward + shadow pass parity: `(0, 0, 0)` vs `(1,000,000, 0, 1,000,000)`.
    let target_zero = OffscreenTarget::new(&gpu.device, w, h, TargetFormats::default());
    let target_far = OffscreenTarget::new(&gpu.device, w, h, TargetFormats::default());
    let mut renderer_zero = Renderer::new(&gpu.device, target_zero.formats());
    let mut renderer_far = Renderer::new(&gpu.device, target_far.formats());

    let (scene_zero, cam_zero) = build_precision_scene(DVec3::ZERO, 0.0, true, shared_env.clone());
    let (scene_far, cam_far) = build_precision_scene(km_1000, 0.0, true, shared_env.clone());

    renderer_zero.render(
        &gpu.device,
        &gpu.queue,
        &scene_zero,
        &cam_zero,
        &target_zero,
    );
    renderer_far.render(&gpu.device, &gpu.queue, &scene_far, &cam_far, &target_far);
    assert_eq!(
        renderer_zero.active_world_origin(),
        WorldOrigin::ZERO,
        "world-zero scene keeps inactive zero floating origin"
    );
    assert_eq!(
        renderer_far.active_world_origin(),
        WorldOrigin::from_dvec3(km_1000),
        "1,000 km scene resolves exact double-precision floating origin"
    );

    let rgba_zero = target_zero
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("readback at (0, 0, 0)");
    let rgba_far = target_far
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("readback at (1,000,000, 0, 1,000,000)");
    let (max_diff, diff_pixels) = max_and_count_rgba_diff(&rgba_zero, &rgba_far);
    assert_eq!(
        (max_diff, diff_pixels),
        (0, 0),
        "1,000 km floating-origin render must be bit-for-bit pixel-identical to (0, 0, 0)"
    );

    // 2. Full HDR EffectComposer (SSAO + Bloom + AgX + FXAA) parity at 1,000 km, plus
    //    sub-centimetre (`4 mm`) camera motion jitter test vs unanchored `f32`.
    let post_cfg = PostProcessConfig::new()
        .with_ssao(SsaoConfig::default())
        .with_bloom(BloomConfig::default().with_intensity(0.06))
        .with_tone_mapping(ToneMapping::AgX)
        .with_fxaa(true);
    let out_formats = TargetFormats {
        samples: 1,
        ..TargetFormats::default()
    };
    let post_out_a = OffscreenTarget::new(&gpu.device, w, h, out_formats);
    let post_out_b = OffscreenTarget::new(&gpu.device, w, h, out_formats);
    let mut composer_zero = EffectComposer::with_config(&gpu.device, w, h, 4, post_cfg);
    let mut composer_far = EffectComposer::with_config(&gpu.device, w, h, 4, post_cfg);

    renderer_zero.render_with_composer(
        &mut composer_zero,
        &gpu.device,
        &gpu.queue,
        &scene_zero,
        &cam_zero,
        &post_out_a,
    );
    renderer_far.render_with_composer(
        &mut composer_far,
        &gpu.device,
        &gpu.queue,
        &scene_far,
        &cam_far,
        &post_out_b,
    );
    let post_zero_0 = post_out_a
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("composer readback at (0, 0, 0)");
    let post_far_0 = post_out_b
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("composer readback at 1,000 km");
    assert_eq!(
        max_and_count_rgba_diff(&post_zero_0, &post_far_0),
        (0, 0),
        "EffectComposer (SSAO + Bloom + AgX + FXAA) at 1,000 km must match (0, 0, 0) bit-for-bit"
    );

    // Move camera by 4 mm (`0.004 m`), well below `f32` ULP (`0.0625 m`) at `1,000,000 m`.
    let (_, cam_zero_4mm) = build_precision_scene(DVec3::ZERO, 0.004, true, shared_env.clone());
    let (_, cam_far_4mm) = build_precision_scene(km_1000, 0.004, true, shared_env.clone());
    renderer_zero.render(
        &gpu.device,
        &gpu.queue,
        &scene_zero,
        &cam_zero_4mm,
        &target_zero,
    );
    renderer_far.render(
        &gpu.device,
        &gpu.queue,
        &scene_far,
        &cam_far_4mm,
        &target_far,
    );
    let rgba_zero_4mm = target_zero
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("4 mm pan at (0, 0, 0)");
    let rgba_far_4mm = target_far
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("4 mm pan at 1,000 km");
    assert_eq!(
        max_and_count_rgba_diff(&rgba_zero_4mm, &rgba_far_4mm),
        (0, 0),
        "4 mm camera step at 1,000 km must match 4 mm step at (0, 0, 0) bit-for-bit"
    );
    let (_, moved_pixels_anchored) = max_and_count_rgba_diff(&rgba_far, &rgba_far_4mm);
    assert!(
        moved_pixels_anchored > 200,
        "4 mm camera step with WorldOrigin must produce smooth sub-centimetre parallax ({moved_pixels_anchored} pixels changed)"
    );

    // Contrast against naive unanchored `f32` at `1,000 km`: a 4 mm step rounds to the exact same
    // IEEE-754 `f32` value (`1,000,000.0_f32 + 0.004_f32 == 1,000,000.0_f32`), freezing camera
    // motion completely until a 6.25 cm snap threshold is crossed, while corrupting geometry!
    let (naive_scene, naive_cam_0) = build_precision_scene(km_1000, 0.0, false, shared_env.clone());
    let (_, naive_cam_4mm) = build_precision_scene(km_1000, 0.004, false, shared_env.clone());
    let mut renderer_naive = Renderer::new(&gpu.device, target_zero.formats());
    renderer_naive.render(
        &gpu.device,
        &gpu.queue,
        &naive_scene,
        &naive_cam_0,
        &target_zero,
    );
    let rgba_naive_0 = target_zero
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("naive f32 at 1,000 km");
    renderer_naive.render(
        &gpu.device,
        &gpu.queue,
        &naive_scene,
        &naive_cam_4mm,
        &target_zero,
    );
    let rgba_naive_4mm = target_zero
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("naive f32 + 4 mm at 1,000 km");
    let (_, moved_pixels_naive) = max_and_count_rgba_diff(&rgba_naive_0, &rgba_naive_4mm);
    assert_eq!(
        moved_pixels_naive, 0,
        "naive f32 at 1,000 km loses a 4 mm camera move completely due to 6.25 cm ULP quantization"
    );
    let (naive_err_max, naive_err_px) = max_and_count_rgba_diff(&rgba_zero, &rgba_naive_0);
    assert!(
        naive_err_max > 40 && naive_err_px > 1_000,
        "naive f32 at 1,000 km exhibits severe vertex/shadow quantization error ({naive_err_px} corrupted pixels, max diff {naive_err_max})"
    );

    // 3. Automatic `Renderer::with_camera_relative_origin(true)` + `Camera::look_at_f64` parity,
    //    and TAA stability across mid-stream floating-origin recentering.
    let mut cam_rel_renderer_0 =
        Renderer::new(&gpu.device, target_zero.formats()).with_camera_relative_origin(true);
    let mut cam_rel_renderer_far =
        Renderer::new(&gpu.device, target_far.formats()).with_camera_relative_origin(true);
    let eye_local = DVec3::new(0.15, 1.32, 2.55);
    let tgt_local = DVec3::new(0.0, 0.76, -0.22);
    let cam_f64_0 =
        *PerspectiveCamera::new(0.72, 16.0 / 10.0, 0.08, 120.0).look_at_f64(eye_local, tgt_local);
    let cam_f64_far = *PerspectiveCamera::new(0.72, 16.0 / 10.0, 0.08, 120.0)
        .look_at_f64(km_1000 + eye_local, km_1000 + tgt_local);
    cam_rel_renderer_0.render(
        &gpu.device,
        &gpu.queue,
        &scene_zero,
        &cam_f64_0,
        &target_zero,
    );
    cam_rel_renderer_far.render(
        &gpu.device,
        &gpu.queue,
        &scene_far,
        &cam_f64_far,
        &target_far,
    );
    let cr_0 = target_zero
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("cam_rel 0");
    let cr_far = target_far
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("cam_rel far");
    assert_eq!(
        max_and_count_rgba_diff(&cr_0, &cr_far),
        (0, 0),
        "camera-relative `look_at_f64` at 1,000 km must match (0, 0, 0) bit-for-bit"
    );

    // TAA floating-origin sector recentering check: shifting `Renderer::set_world_origin` by 250 m
    // mid-accumulation while keeping the absolute scene and camera stationary must preserve TAA
    // history (converging on schedule in 8 samples with zero camera-cut reset) and match steady TAA.
    let taa_cfg = PostProcessConfig::new()
        .with_taa(TaaConfig::new().with_samples(8))
        .with_tone_mapping(ToneMapping::AgX);
    let mut taa_composer_steady = EffectComposer::with_config(&gpu.device, w, h, 4, taa_cfg);
    let mut taa_composer_shifted = EffectComposer::with_config(&gpu.device, w, h, 4, taa_cfg);
    let mut taa_renderer_steady =
        Renderer::new(&gpu.device, out_formats).with_world_origin(km_1000);
    let mut taa_renderer_shifted =
        Renderer::new(&gpu.device, out_formats).with_world_origin(km_1000);
    for frame_idx in 0..8 {
        if frame_idx == 4 {
            assert!(
                taa_composer_shifted.taa_settling(),
                "TAA should still be accumulating at frame 4 of 8 before origin shift"
            );
            taa_renderer_shifted.set_world_origin(km_1000 + DVec3::new(250.0, 0.0, -250.0));
        }
        taa_renderer_steady.render_with_composer(
            &mut taa_composer_steady,
            &gpu.device,
            &gpu.queue,
            &scene_far,
            &cam_far,
            &post_out_a,
        );
        taa_renderer_shifted.render_with_composer(
            &mut taa_composer_shifted,
            &gpu.device,
            &gpu.queue,
            &scene_far,
            &cam_far,
            &post_out_b,
        );
    }
    assert!(
        !taa_composer_steady.taa_settling() && !taa_composer_shifted.taa_settling(),
        "TAA must converge on frame 8 without resetting history across a 250 m floating-origin shift"
    );
    let steady_f8 = post_out_a
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("taa steady converged");
    let shifted_f8 = post_out_b
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("taa shifted converged");
    let (taa_max_diff, _) = max_and_count_rgba_diff(&steady_f8, &shifted_f8);
    let mean_channel_diff: f64 = steady_f8
        .iter()
        .zip(&shifted_f8)
        .map(|(&a, &b)| f64::from(a.abs_diff(b)))
        .sum::<f64>()
        / (steady_f8.len() as f64);
    assert!(
        taa_max_diff <= 32 && mean_channel_diff < 1.5,
        "converged TAA across 250 m floating-origin recenter must match steady TAA within sub-texel CSM phase (max diff {taa_max_diff}, mean diff {mean_channel_diff:.3})"
    );

    if let Some(dir) = std::env::var_os("RELIC_CAPTURE_DIR") {
        capture_floating_origin_comparison(&gpu, Path::new(&dir));
    }
}

fn build_vertex_mask_quad() -> Geometry {
    let positions = [
        [-1.0, -1.0, 0.0],
        [1.0, -1.0, 0.0],
        [1.0, 1.0, 0.0],
        [-1.0, 1.0, 0.0],
    ];
    let u_coords = [0.0_f32, 1.0, 1.0, 0.0];
    let masks = [0.0_f32, 1.0, 1.0, 0.0];
    let vertices: Vec<Vertex> = (0..4)
        .map(|i| Vertex::new(positions[i], [0.0, 0.0, 1.0], [u_coords[i], masks[i]]))
        .collect();
    Geometry::custom(MeshData::new(vertices, vec![0, 1, 2, 0, 2, 3]))
}

#[test]
fn multilayer_height_blended_pbr_slope_height_cavity_and_vertex_mask() {
    let Some(gpu) = gpu() else {
        return;
    };

    let (w, h) = (240_u32, 180_u32);
    let target = OffscreenTarget::new(&gpu.device, w, h, TargetFormats::default());
    let target_ref = OffscreenTarget::new(&gpu.device, w, h, TargetFormats::default());
    let mut renderer = Renderer::new(&gpu.device, target.formats());

    // 1. Zero-cost inactive parity: `without_layer` and `coverage = 0.0` match untouched base PBR.
    let cam_ball = *PerspectiveCamera::new(0.65, w as f32 / h as f32, 0.1, 40.0)
        .look_at(Vec3::new(0.0, 0.0, 3.2), Vec3::ZERO);
    let base_stone = StandardMaterial::dielectric_hex(0x2d3036, 0.82);
    let zero_cov_stone = base_stone.with_layer(MaterialLayer::snow(0.0));
    assert!(!zero_cov_stone.has_material_layer());
    assert!(!zero_cov_stone.has_surface_detail());

    let make_single_sphere_scene = |mat: StandardMaterial| {
        let mut s = Scene::new()
            .with_background(0x0b0e14)
            .with_ambient_light(AmbientLight::new(0xffffff, 0.55))
            .with_directional_light(
                DirectionalLight::new(Vec3::new(0.2, 0.3, 0.92), 1.8).with_cast_shadow(false),
            );
        s.add_mesh(Mesh::new(SphereGeometry::new(0.95, 48), mat));
        s
    };

    let s_base = make_single_sphere_scene(base_stone);
    let s_zero_cov = make_single_sphere_scene(zero_cov_stone);
    renderer.render(&gpu.device, &gpu.queue, &s_base, &cam_ball, &target_ref);
    renderer.render(&gpu.device, &gpu.queue, &s_zero_cov, &cam_ball, &target);
    let px_base = target_ref
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("base readback");
    let px_zero = target
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("zero-cov readback");
    assert_eq!(
        max_and_count_rgba_diff(&px_base, &px_zero),
        (0, 0),
        "inactive MaterialLayer (`coverage = 0` or `None`) must render identically with zero extra cost"
    );

    // 2. `WorldUpSlope` blending on both `CoatedSurface` and `FullPhysical` (anisotropic + clearcoat):
    //    bright snow cap coats the upward crown (`+Y`) while dark basalt remains on the lower half (`-Y`).
    for full_physical in [false, true] {
        let mut mat = base_stone.with_layer(
            MaterialLayer::snow(1.0)
                .with_slope_threshold(0.20)
                .with_blend_contrast(0.82)
                .with_noise(0.0, 0.0),
        );
        if full_physical {
            mat = mat.with_anisotropy(0.45, 0.2).with_clearcoat(0.35, 0.15);
        }
        let mut s = Scene::new()
            .with_background(0x0b0e14)
            .with_ambient_light(AmbientLight::new(0xffffff, 0.85))
            .with_directional_light(
                DirectionalLight::new(Vec3::new(0.0, 0.0, 1.0), 1.4).with_cast_shadow(false),
            );
        s.add_mesh(Mesh::new(SphereGeometry::new(0.95, 48), mat));
        renderer.render(&gpu.device, &gpu.queue, &s, &cam_ball, &target);
        let px = target
            .read_rgba(&gpu.device, &gpu.queue)
            .expect("slope readback");
        let top_crown = mean_rgb_in_rect(&px, w, 112, 34, 128, 52);
        let bottom_belly = mean_rgb_in_rect(&px, w, 112, 128, 128, 146);
        let top_luma = (top_crown[0] + top_crown[1] + top_crown[2]) / 3.0;
        let bot_luma = (bottom_belly[0] + bottom_belly[1] + bottom_belly[2]) / 3.0;
        assert!(
            top_luma > bot_luma + 85.0,
            "WorldUpSlope snow layer (full_physical={full_physical}) must brighten upper hemisphere ({top_luma:.1}) over lower hemisphere ({bot_luma:.1})"
        );
    }

    // 3. `Height` blending: vertical slab transitioning at `y = 0.0` from dark terracotta below
    //    to bright cyan glaze above.
    let height_mat = StandardMaterial::dielectric_hex(0x5b2418, 0.78).with_layer(
        MaterialLayer::from_hex(0x7ef4ff, 0.25, 0.0)
            .with_height_band(0.0, 0.25)
            .with_blend_contrast(0.85)
            .with_noise(0.0, 0.0),
    );
    let mut s_height = Scene::new()
        .with_background(0x080a0f)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.90))
        .with_directional_light(DirectionalLight::new(Vec3::Z, 1.2).with_cast_shadow(false));
    s_height.add_mesh(Mesh::new(BoxGeometry::new(1.8, 1.8, 0.2), height_mat));
    renderer.render(&gpu.device, &gpu.queue, &s_height, &cam_ball, &target);
    let px_h = target
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("height readback");
    let upper_rgb = mean_rgb_in_rect(&px_h, w, 100, 36, 140, 62);
    let lower_rgb = mean_rgb_in_rect(&px_h, w, 100, 118, 140, 144);
    assert!(
        upper_rgb[2] > lower_rgb[2] + 95.0 && lower_rgb[0] > lower_rgb[2] + 35.0,
        "Height layer must coat upper elevation in cyan ({upper_rgb:?}) while keeping lower base terracotta ({lower_rgb:?})"
    );

    // 4. `Cavity` height-contrasted relief blending + `wetness_boost`:
    //    carved grooves (`normal.a = 0.08`) fill with bright verdigris patina while raised ridges
    //    (`normal.a = 0.94`) preserve dark bronze metal.
    let mut s_cavity = Scene::new()
        .with_background(0x080a0f)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.85))
        .with_directional_light(
            DirectionalLight::new(Vec3::new(0.15, 0.25, 0.95), 1.6).with_cast_shadow(false),
        );
    let relief_1period = s_cavity.add_texture(grooved_relief_normal_height_map(128, 1));
    let bronze_base = StandardMaterial::metal_hex(0x4a3320, 0.32)
        .with_normal_map(relief_1period)
        .with_normal_scale(0.35);
    let bronze_patina = bronze_base.with_layer(
        MaterialLayer::from_hex(0x4ef2b8, 0.78, 0.0)
            .with_blend_mode(MaterialLayerBlend::Cavity)
            .with_slope_threshold(-1.0)
            .with_blend_contrast(0.85)
            .with_noise(0.0, 0.0),
    );
    s_cavity.add_mesh(Mesh::new(BoxGeometry::new(2.0, 1.6, 0.1), bronze_patina));
    renderer.render(&gpu.device, &gpu.queue, &s_cavity, &cam_ball, &target);
    let px_cav = target
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("cavity readback");
    // For 1 cosine period across `u in [0, 1]`: `u = 0.08` & `u = 0.92` are raised ridges (`cos ~ +0.88`),
    // while `u = 0.50` is the deep central carved trough (`cos = -1.0`, `height = 0.08`).
    let trough_rgb = mean_rgb_in_rect(&px_cav, w, 112, 74, 128, 106);
    let ridge_rgb = mean_rgb_in_rect(&px_cav, w, 58, 74, 72, 106);
    assert!(
        trough_rgb[1] > ridge_rgb[1] + 65.0,
        "Cavity blend must deposit verdigris patina in low-height trough ({trough_rgb:?}) while leaving high ridge bronze ({ridge_rgb:?})"
    );

    // Verify `wetness_boost` on a porous stone slab darkens diffuse porosity relative to `wetness_boost = 0`.
    let dry_layer_mat = StandardMaterial::dielectric_hex(0x8c857b, 0.85).with_layer(
        MaterialLayer::from_hex(0x7d776e, 0.45, 0.0)
            .with_slope_threshold(-1.0)
            .with_noise(0.0, 0.0)
            .with_wetness_boost(0.0),
    );
    let wet_layer_mat = StandardMaterial::dielectric_hex(0x8c857b, 0.85).with_layer(
        MaterialLayer::from_hex(0x7d776e, 0.45, 0.0)
            .with_slope_threshold(-1.0)
            .with_noise(0.0, 0.0)
            .with_wetness_boost(0.95),
    );
    let make_flat_lit = |mat: StandardMaterial| {
        let mut s = Scene::new()
            .with_background(0x080a0f)
            .with_ambient_light(AmbientLight::new(0xffffff, 0.70))
            .with_directional_light(
                DirectionalLight::new(Vec3::new(0.45, 0.45, 0.77), 1.4).with_cast_shadow(false),
            );
        s.add_mesh(Mesh::new(BoxGeometry::new(1.8, 1.4, 0.1), mat));
        s
    };
    renderer.render(
        &gpu.device,
        &gpu.queue,
        &make_flat_lit(dry_layer_mat),
        &cam_ball,
        &target_ref,
    );
    renderer.render(
        &gpu.device,
        &gpu.queue,
        &make_flat_lit(wet_layer_mat),
        &cam_ball,
        &target,
    );
    let dry_px = target_ref
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("dry layer");
    let wet_px = target
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("wet layer");
    let dry_center = mean_rgb_in_rect(&dry_px, w, 105, 78, 135, 102);
    let wet_center = mean_rgb_in_rect(&wet_px, w, 105, 78, 135, 102);
    assert!(
        dry_center[0] > wet_center[0] + 18.0,
        "wetness_boost must darken porous dielectric diffuse reflectance off-specular (dry={dry_center:?}, wet={wet_center:?})"
    );

    // 5. `VertexMask`: vertex `color.r` transitions from `0.0` (left) to `1.0` (right) without tinting
    //    the underlying dark slate base material on the unmasked left side.
    let vmask_mat = StandardMaterial::dielectric_hex(0x232832, 0.75).with_layer(
        MaterialLayer::from_hex(0xf4b942, 0.35, 0.0)
            .with_blend_mode(MaterialLayerBlend::VertexMask)
            .with_slope_threshold(0.0)
            .with_blend_contrast(0.75)
            .with_noise(0.0, 0.0),
    );
    let mut s_vmask = Scene::new()
        .with_background(0x080a0f)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.90))
        .with_directional_light(DirectionalLight::new(Vec3::Z, 1.3).with_cast_shadow(false));
    s_vmask.add_mesh(Mesh::new(build_vertex_mask_quad(), vmask_mat));
    renderer.render(&gpu.device, &gpu.queue, &s_vmask, &cam_ball, &target);
    let px_vm = target
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("vmask readback");
    let left_unmasked = mean_rgb_in_rect(&px_vm, w, 68, 78, 86, 102);
    let right_masked = mean_rgb_in_rect(&px_vm, w, 154, 78, 172, 102);
    assert!(
        left_unmasked[0] > 20.0 && right_masked[0] > left_unmasked[0] + 95.0,
        "VertexMask must keep dark slate lit on unmasked left ({left_unmasked:?}) and blend golden layer on right ({right_masked:?})"
    );

    if let Some(dir) = std::env::var_os("RELIC_CAPTURE_DIR") {
        capture_multilayer_pbr_showcase(&gpu, Path::new(&dir));
    }
}

fn capture_floating_origin_comparison(gpu: &GpuContext, out_dir: &Path) {
    let (panel_w, h) = (480_u32, 360_u32);
    let km_1000 = DVec3::new(1_000_000.0, 0.0, 1_000_000.0);
    let env = EnvironmentMap::studio_softbox(96, 48);
    let post_cfg = PostProcessConfig::new()
        .with_ssao(SsaoConfig::default())
        .with_bloom(BloomConfig::default().with_intensity(0.05))
        .with_tone_mapping(ToneMapping::AgX)
        .with_fxaa(true);
    let out_formats = TargetFormats {
        samples: 1,
        ..TargetFormats::default()
    };
    let target = OffscreenTarget::new(&gpu.device, panel_w, h, out_formats);
    let mut composer = EffectComposer::with_config(&gpu.device, panel_w, h, 4, post_cfg);
    let mut renderer = Renderer::new(&gpu.device, out_formats);

    // Left panel: naive unanchored `f32` at `(1,000,000, 0, 1,000,000)` showing severe `f32` ULP jitter.
    let (naive_scene, mut naive_cam) = build_precision_scene(km_1000, 0.015, false, env.clone());
    naive_cam = naive_cam.with_aspect(panel_w as f32 / h as f32);
    renderer.render_with_composer(
        &mut composer,
        &gpu.device,
        &gpu.queue,
        &naive_scene,
        &naive_cam,
        &target,
    );
    let left_rgba = target
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("left panel");

    // Right panel: `WorldOrigin(1,000,000, 0, 1,000,000)` crisp sub-millimetre precision.
    composer.reset_taa_history();
    let (anchored_scene, mut anchored_cam) = build_precision_scene(km_1000, 0.015, true, env);
    anchored_cam = anchored_cam.with_aspect(panel_w as f32 / h as f32);
    renderer.render_with_composer(
        &mut composer,
        &gpu.device,
        &gpu.queue,
        &anchored_scene,
        &anchored_cam,
        &target,
    );
    let right_rgba = target
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("right panel");

    // Side-by-side composite (`964 x 360` with 4 px divider).
    let total_w = panel_w * 2 + 4;
    let mut side_by_side = vec![24_u8; (total_w * h * 4) as usize];
    for y in 0..h {
        let l_src = (y * panel_w * 4) as usize;
        let l_dst = (y * total_w * 4) as usize;
        side_by_side[l_dst..l_dst + (panel_w * 4) as usize]
            .copy_from_slice(&left_rgba[l_src..l_src + (panel_w * 4) as usize]);

        let div_dst = l_dst + (panel_w * 4) as usize;
        for px in 0..4 {
            let d = div_dst + px * 4;
            side_by_side[d..d + 4].copy_from_slice(&[220, 185, 95, 255]);
        }

        let r_dst = div_dst + 16;
        side_by_side[r_dst..r_dst + (panel_w * 4) as usize]
            .copy_from_slice(&right_rgba[l_src..l_src + (panel_w * 4) as usize]);
    }
    let tex = Texture2D::from_rgba8(total_w, h, side_by_side);
    std::fs::write(
        out_dir.join("wave32a_floating_origin_1000km.png"),
        encode_png(&tex),
    )
    .expect("write floating-origin PNG");
}

fn organic_stone_relief_normal_height_map(size: u32) -> Texture2D {
    let tau = std::f32::consts::TAU;
    let height_at = |u: f32, v: f32| -> f32 {
        let h1 = (u * 3.0 * tau).cos() * (v * 3.0 * tau).cos() * 0.28;
        let h2 = ((u * 5.0 + v * 2.0) * tau).sin() * 0.16;
        let h3 = ((u * 2.0 - v * 6.0) * tau).cos() * 0.12;
        let h4 = ((u * 9.0 + v * 8.0) * tau).sin() * 0.06;
        (0.52 + h1 + h2 + h3 + h4).clamp(0.03, 0.99)
    };
    let mut rgba = Vec::with_capacity((size * size * 4) as usize);
    let du = 1.0 / size as f32;
    for y in 0..size {
        let v = (y as f32 + 0.5) * du;
        for x in 0..size {
            let u = (x as f32 + 0.5) * du;
            let h = height_at(u, v);
            let dh_du = (height_at(u + du, v) - height_at(u - du, v)) / (2.0 * du);
            let dh_dv = (height_at(u, v + du) - height_at(u, v - du)) / (2.0 * du);
            let n = Vec3::new(-dh_du * 0.14, -dh_dv * 0.14, 1.0).normalize();
            let enc = |c: f32| ((c * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
            rgba.push(enc(n.x));
            rgba.push(enc(n.y));
            rgba.push(enc(n.z));
            rgba.push((h * 255.0).round() as u8);
        }
    }
    Texture2D::from_linear_rgba8(size, size, rgba)
}

fn capture_multilayer_pbr_showcase(gpu: &GpuContext, out_dir: &Path) {
    let (w, h) = (960_u32, 540_u32);
    let mut scene = Scene::new()
        .with_background(0x0b1018)
        .with_ambient_light(AmbientLight::new(0x9cb6d9, 0.22))
        .with_directional_light(
            DirectionalLight::new(Vec3::new(0.55, 0.76, 0.36), 3.0)
                .with_color_hex(0xfff4e2)
                .with_cast_shadow(true)
                .with_cascades(2),
        )
        .with_environment(
            EnvironmentConfig::new(EnvironmentMap::studio_softbox(96, 48)).with_intensity(0.65),
        );

    let relief = scene.add_texture(organic_stone_relief_normal_height_map(128));

    // Damp cobbled courtyard floor with cavity rain puddles (`MaterialLayer::puddle(1.0)`).
    let courtyard_mat = StandardMaterial::dielectric_hex(0x3b3e45, 0.78)
        .with_normal_map(relief)
        .with_normal_scale(0.65)
        .with_uv_scale(6.0, 4.0)
        .with_layer(
            MaterialLayer::puddle(1.0)
                .with_slope_threshold(0.65)
                .with_blend_contrast(0.86)
                .with_noise(1.6, 0.55),
        );
    scene
        .add_mesh(Mesh::new(PlaneGeometry::new(14.0, 10.0), courtyard_mat).with_xyz(0.0, 0.0, 0.0));

    // 1. Left: Granite boulder with lush world-up moss (`MaterialLayer::moss(1.0)`).
    let moss_rock = StandardMaterial::dielectric_hex(0x4c4a46, 0.84)
        .with_normal_map(relief)
        .with_normal_scale(0.85)
        .with_uv_scale(3.0, 3.0)
        .with_layer(
            MaterialLayer::moss(1.0)
                .with_slope_threshold(0.18)
                .with_blend_contrast(0.78)
                .with_noise(3.4, 0.42),
        );
    scene.add_mesh(Mesh::new(SphereGeometry::new(0.82, 48), moss_rock).with_xyz(-2.55, 0.82, 0.0));

    // 2. Center-left: Alpine basalt monolith with crisp height-line + slope snow (`MaterialLayer::snow`).
    let alpine_snow = StandardMaterial::dielectric_hex(0x282d35, 0.74)
        .with_normal_map(relief)
        .with_normal_scale(0.90)
        .with_uv_scale(2.5, 3.5)
        .with_layer(
            MaterialLayer::snow(1.0)
                .with_height_band(0.95, 0.42)
                .with_blend_contrast(0.84)
                .with_noise(3.8, 0.45),
        );
    scene.add_mesh(
        Mesh::new(CylinderGeometry::open(0.52, 0.72, 1.95, 40), alpine_snow)
            .with_xyz(-0.85, 0.975, -0.15),
    );
    scene.add_mesh(
        Mesh::new(
            SphereGeometry::new(0.54, 40),
            StandardMaterial::dielectric_hex(0x282d35, 0.74)
                .with_normal_map(relief)
                .with_layer(MaterialLayer::snow(1.0).with_slope_threshold(0.10)),
        )
        .with_xyz(-0.85, 1.95, -0.15),
    );

    // 3. Center-right: Brushed steel industrial sphere with height-contrasted cavity rust (`MaterialLayer::rust`).
    let rusted_steel = StandardMaterial::metal_hex(0xb8c0ca, 0.26)
        .with_normal_map(relief)
        .with_normal_scale(0.75)
        .with_uv_scale(3.0, 2.0)
        .with_layer(
            MaterialLayer::rust(1.0)
                .with_slope_threshold(-0.45)
                .with_blend_contrast(0.86)
                .with_noise(4.2, 0.50),
        );
    scene.add_mesh(
        Mesh::new(SphereGeometry::new(0.82, 48), rusted_steel).with_xyz(0.88, 0.82, 0.05),
    );

    // 4. Far right: Clearcoated lacquered ceramic vessel with settled desert dust (`MaterialLayer::dust`).
    let dusty_ceramic = StandardMaterial::dielectric_hex(0x1f4e78, 0.24)
        .with_clearcoat(0.9, 0.08)
        .with_normal_map(relief)
        .with_normal_scale(0.35)
        .with_layer(
            MaterialLayer::dust(0.92)
                .with_slope_threshold(0.22)
                .with_blend_contrast(0.68)
                .with_noise(3.0, 0.40),
        );
    scene.add_mesh(
        Mesh::new(SphereGeometry::new(0.82, 48), dusty_ceramic).with_xyz(2.58, 0.82, 0.0),
    );

    scene.add_point_light(PointLight::new(
        Vec3::new(0.0, 2.6, 2.8),
        0xffdfb8,
        3.2,
        11.0,
    ));

    let camera = *PerspectiveCamera::new(0.62, w as f32 / h as f32, 0.1, 80.0)
        .look_at(Vec3::new(0.0, 2.15, 5.85), Vec3::new(0.0, 0.88, -0.05));

    let post_cfg = PostProcessConfig::new()
        .with_ssao(SsaoConfig::default())
        .with_bloom(BloomConfig::default().with_intensity(0.05))
        .with_tone_mapping(ToneMapping::AgX)
        .with_fxaa(true);
    let out_formats = TargetFormats {
        samples: 1,
        ..TargetFormats::default()
    };
    let target = OffscreenTarget::new(&gpu.device, w, h, out_formats);
    let mut composer = EffectComposer::with_config(&gpu.device, w, h, 4, post_cfg);
    let mut renderer = Renderer::new(&gpu.device, out_formats);
    renderer.render_with_composer(
        &mut composer,
        &gpu.device,
        &gpu.queue,
        &scene,
        &camera,
        &target,
    );
    let rgba = target
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("showcase readback");
    let tex = Texture2D::from_rgba8(w, h, rgba);
    std::fs::write(
        out_dir.join("wave32a_multilayer_pbr_showcase.png"),
        encode_png(&tex),
    )
    .expect("write multilayer showcase PNG");
}
