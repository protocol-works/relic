//! Unit, cross-backend WGSL, and headless GPU regression tests for Wave 31B:
//! 1. McGuire & Bavoil (2013) Weighted Blended Order-Independent Transparency (`OitMode::WeightedBlended`)
//! 2. Octahedral & Hemioctahedral Foliage Impostors (`OctahedralImpostor` / `ImpostorAtlas` / `ImpostorPass`)
//! 3. Cross-backend WGSL compilation to Metal (MSL), Vulkan (SPIR-V), and DirectX 12 (HLSL).

use std::path::Path;
use std::sync::Arc;

use glam::{Quat, Vec3};
use relic_core::{
    AmbientLight, AtmosphereConfig, BoxGeometry, DirectionalLight, Fog, HemisphereLight,
    ImpostorAtlas, ImpostorBakeConfig, ImpostorBakePart, ImpostorInstance, Mesh,
    OctahedralImpostor, OctahedralMode, OitMode, PerspectiveCamera, PlaneGeometry, Scene,
    SphereGeometry, Sprite, StandardMaterial, Texture2D, cone_mesh, cylinder_mesh, encode_png,
    hemi_oct_decode, hemi_oct_encode, math::hash, oct_decode, oct_encode, sphere_mesh,
};
use relic_render::{
    EffectComposer, GpuContext, GpuImpostorInstance, ImpostorDrawParams, ImpostorPass,
    OffscreenTarget, PostProcessConfig, Renderer, TargetFormats, ToneMapping, WBOIT_ACCUM_FORMAT,
    WBOIT_REVEAL_FORMAT, wgpu,
};

fn pixel(rgba: &[u8], w: u32, x: u32, y: u32) -> [u8; 4] {
    let i = ((y * w + x) * 4) as usize;
    [rgba[i], rgba[i + 1], rgba[i + 2], rgba[i + 3]]
}

fn max_abs_diff(a: &[u8], b: &[u8]) -> u8 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| x.abs_diff(*y))
        .max()
        .unwrap_or(0)
}

fn mean_abs_diff(a: &[u8], b: &[u8]) -> f32 {
    assert_eq!(a.len(), b.len());
    let sum: u64 = a
        .iter()
        .zip(b)
        .map(|(x, y)| u64::from(x.abs_diff(*y)))
        .sum();
    sum as f32 / (a.len().max(1) as f32)
}

fn check_wgsl_msl_spv_hlsl(label: &str, wgsl_src: &str) {
    let validated =
        rune_wgsl::parse_and_validate_with_caps(wgsl_src, rune_wgsl::WgslCapabilities::empty())
            .unwrap_or_else(|e| panic!("[{label}] WGSL validation failed: {e}"));
    let shader_f16 = validated.enables_f16();

    rune_wgsl::msl::emit_msl(&validated, &rune_wgsl::msl::MslOptions::default())
        .unwrap_or_else(|e| panic!("[{label}] MSL emit failed: {e}"));
    rune_wgsl::spv::emit_spv(
        &validated,
        &rune_wgsl::spv::SpvOptions {
            shader_f16,
            ..Default::default()
        },
    )
    .unwrap_or_else(|e| panic!("[{label}] SPIR-V emit failed: {e}"));
    rune_wgsl::hlsl::emit_hlsl(&validated, &rune_wgsl::hlsl::HlslOptions::default())
        .unwrap_or_else(|e| panic!("[{label}] HLSL emit failed: {e}"));
}

#[test]
fn wgsl_wboit_and_impostors_compile_to_msl_spv_and_hlsl() {
    assert_eq!(WBOIT_ACCUM_FORMAT, wgpu::TextureFormat::Rgba16Float);
    assert_eq!(WBOIT_REVEAL_FORMAT, wgpu::TextureFormat::R8Unorm);

    let wboit_sources = relic_render::wboit::cross_backend_wgsl_sources();
    assert!(wboit_sources.len() >= 10);
    for (label, src) in &wboit_sources {
        check_wgsl_msl_spv_hlsl(label, src);
    }

    let impostor_sources = relic_render::impostor::cross_backend_wgsl_sources();
    assert!(!impostor_sources.is_empty());
    for (label, src) in &impostor_sources {
        check_wgsl_msl_spv_hlsl(label, src);
    }
}

#[test]
fn octahedral_parameterization_and_3_cell_barycentric_blend_invariants() {
    let special = [
        Vec3::Y,
        Vec3::NEG_Y,
        Vec3::X,
        Vec3::NEG_X,
        Vec3::Z,
        Vec3::NEG_Z,
        Vec3::new(1.0, 1.0, 1.0).normalize(),
        Vec3::new(-1.0, 0.25, -0.75).normalize(),
    ];
    for dir in special {
        let dec = oct_decode(oct_encode(dir));
        assert!(
            dec.distance(dir) < 1e-5,
            "oct_decode(oct_encode({dir:?})) = {dec:?}"
        );
        if dir.y >= 0.0 {
            let hdec = hemi_oct_decode(hemi_oct_encode(dir));
            assert!(
                hdec.distance(dir) < 1e-5,
                "hemi_oct_decode(hemi_oct_encode({dir:?})) = {hdec:?}"
            );
        }
    }

    // Below-horizon directions clamp cleanly onto the hemioctahedral horizon (`y == 0`).
    let below = hemi_oct_decode(hemi_oct_encode(Vec3::new(0.6, -0.5, 0.8).normalize()));
    assert!(below.y.abs() < 1e-5);

    // Exact node-interpolation at every grid vertex + C0 continuity across cell diagonals & edges.
    for mode in [
        OctahedralMode::Hemioctahedral,
        OctahedralMode::FullOctahedral,
    ] {
        let n = 8_u32;
        for cy in 0..n {
            for cx in 0..n {
                let dir = mode.cell_direction(n, cx, cy);
                let blend = mode.sample_blend(dir, n);
                let sum: f32 = blend.weights.iter().sum();
                assert!((sum - 1.0).abs() < 1e-5);
                let matching_weight: f32 = blend
                    .cells
                    .iter()
                    .zip(blend.weights)
                    .filter(|(c, _)| mode.cell_direction(n, c[0], c[1]).distance(dir) < 1e-5)
                    .map(|(_, w)| w)
                    .sum();
                assert!(
                    matching_weight > 0.995,
                    "{mode:?} cell ({cx},{cy}) expected weight ~1.0 on matching direction {dir:?}, got {blend:?}"
                );
            }
        }

        // Dense 720-step azimuth sweep at 25° elevation: reconstructed blended direction must
        // change smoothly with zero cell-crossing jumps.
        let elev = 25.0_f32.to_radians();
        let mut prev_recon: Option<Vec3> = None;
        for step in 0..=720 {
            let az = (step as f32) * std::f32::consts::TAU / 720.0;
            let dir = Vec3::new(az.cos() * elev.cos(), elev.sin(), az.sin() * elev.cos());
            let blend = mode.sample_blend(dir, n);
            let recon = (mode.cell_direction(n, blend.cells[0][0], blend.cells[0][1])
                * blend.weights[0]
                + mode.cell_direction(n, blend.cells[1][0], blend.cells[1][1]) * blend.weights[1]
                + mode.cell_direction(n, blend.cells[2][0], blend.cells[2][1]) * blend.weights[2])
                .normalize();
            if let Some(prev) = prev_recon {
                let jump = recon.distance(prev);
                assert!(
                    jump < 0.025,
                    "{mode:?} exhibited barycentric discontinuity at step {step}: jump = {jump}"
                );
            }
            prev_recon = Some(recon);
        }
    }
}

#[test]
fn wboit_default_is_zero_vram_and_single_pane_matches_sorted_alpha() {
    let Ok(gpu) = GpuContext::headless() else {
        return;
    };
    let (w, h) = (96_u32, 96_u32);
    let cam =
        PerspectiveCamera::new(0.75, 1.0, 0.1, 40.0).look_at(Vec3::new(0.0, 0.0, 3.6), Vec3::ZERO);

    for samples in [1_u32, 4_u32] {
        let formats = TargetFormats {
            samples,
            ..TargetFormats::default()
        };
        let target = OffscreenTarget::new(&gpu.device, w, h, formats);
        let mut renderer = Renderer::new(&gpu.device, formats);

        let mut sorted_scene = Scene::new()
            .with_background(0x141820)
            .with_ambient_light(AmbientLight::new(0xffffff, 0.35))
            .with_directional_light(DirectionalLight::new(Vec3::new(-0.3, 0.8, 0.5), 1.2));
        sorted_scene.add_mesh(Mesh::new(
            BoxGeometry::new(1.6, 1.6, 0.06),
            StandardMaterial::glass(0x38bdf8, 0.55),
        ));

        renderer.render(&gpu.device, &gpu.queue, &sorted_scene, &cam, &target);
        assert!(
            !renderer.has_wboit_targets(),
            "OitMode::Sorted must never allocate WBOIT MRT textures"
        );
        let sorted_rgba = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");

        let wboit_scene = sorted_scene.clone().with_oit_mode(OitMode::WeightedBlended);
        renderer.render(&gpu.device, &gpu.queue, &wboit_scene, &cam, &target);
        assert!(renderer.has_wboit_targets());
        let wboit_rgba = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");

        let center_sorted = pixel(&sorted_rgba, w, w / 2, h / 2);
        let center_wboit = pixel(&wboit_rgba, w, w / 2, h / 2);
        for ch in 0..3 {
            let diff = center_sorted[ch].abs_diff(center_wboit[ch]);
            assert!(
                diff <= 3,
                "single-pane WBOIT (samples={samples}) must match straight-alpha over-blend: sorted={center_sorted:?}, wboit={center_wboit:?}"
            );
        }
    }
}

fn build_intersecting_glass_scene(oit_mode: OitMode, reverse_order: bool) -> Scene {
    let mut scene = Scene::new()
        .with_background(0x0b0f17)
        .with_oit_mode(oit_mode)
        .with_ambient_light(AmbientLight::new(0xdbeafe, 0.28))
        .with_hemisphere_light(HemisphereLight::new(0x93c5fd, 0x1e1b18, 0.32))
        .with_directional_light(
            DirectionalLight::new(Vec3::new(-0.42, 0.82, 0.48), 1.35).with_cast_shadow(true),
        );

    let checker = scene.add_texture(Texture2D::checkerboard(128, 8, 0x262d3b, 0x151923));
    scene.add_mesh(
        Mesh::new(
            PlaneGeometry::new(10.0, 10.0),
            StandardMaterial::dielectric_hex(0xd0d7e2, 0.65)
                .with_albedo_map(checker)
                .with_uv_scale(3.0, 3.0),
        )
        .with_xyz(0.0, -1.05, 0.0),
    );

    // Three intersecting colored glass panes sharing center (0, 0, 0) in a 3D star/X configuration
    // plus a soft translucent smoke sprite passing right through the intersection.
    let mut panes = vec![
        (
            "crimson_pane",
            Quat::from_rotation_y(0.62),
            0xff2a4b_u32,
            0.56_f32,
            Vec3::new(-0.02, 0.0, 0.0),
        ),
        (
            "sapphire_pane",
            Quat::from_rotation_y(-0.62),
            0x2288ff_u32,
            0.56_f32,
            Vec3::new(0.02, 0.0, 0.0),
        ),
        (
            "emerald_pane",
            Quat::from_rotation_x(0.52),
            0x22e58a_u32,
            0.44_f32,
            Vec3::new(0.0, 0.01, 0.0),
        ),
    ];
    if reverse_order {
        panes.reverse();
    }
    for (name, rot, hex, alpha, pos) in panes {
        let mat = StandardMaterial::glass(hex, alpha)
            .with_double_sided(true)
            .with_emissive(0.18);
        scene.add_mesh(
            Mesh::new(BoxGeometry::new(2.2, 1.7, 0.045), mat)
                .with_name(name)
                .with_position(pos)
                .with_rotation(rot)
                .with_cast_shadow(false),
        );
    }

    let smoke_tex = scene.add_texture(Texture2D::radial_glow(64, 0xfbd38d, 2.2));
    scene.add_sprite(
        Sprite::from_hex(1.65, 1.65, 0xffe4b5, 0.34)
            .with_texture(smoke_tex)
            .with_xyz(0.0, 0.05, 0.05),
    );
    scene
}

#[test]
fn wboit_resolves_intersecting_colored_glass_panes_without_draw_order_or_orbit_popping() {
    let Ok(gpu) = GpuContext::headless() else {
        return;
    };
    let (w, h) = (128_u32, 96_u32);
    let formats = TargetFormats::single_sample();
    let target = OffscreenTarget::new(&gpu.device, w, h, formats);
    let mut renderer = Renderer::new(&gpu.device, formats);

    let cam_front = PerspectiveCamera::new(0.75, w as f32 / h as f32, 0.1, 40.0)
        .look_at(Vec3::new(0.0, 0.25, 3.6), Vec3::ZERO);

    // 1. In Sorted mode, reversing mesh insertion order flips which intersecting pane draws on top.
    let sorted_a = build_intersecting_glass_scene(OitMode::Sorted, false);
    let sorted_b = build_intersecting_glass_scene(OitMode::Sorted, true);
    renderer.render(&gpu.device, &gpu.queue, &sorted_a, &cam_front, &target);
    let img_sorted_a = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");
    renderer.render(&gpu.device, &gpu.queue, &sorted_b, &cam_front, &target);
    let img_sorted_b = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");
    let sorted_order_diff = max_abs_diff(&img_sorted_a, &img_sorted_b);
    assert!(
        sorted_order_diff > 25,
        "expected OitMode::Sorted to depend on draw order for intersecting panes, got diff={sorted_order_diff}"
    );

    // 2. In WeightedBlended mode, reversing draw order is 100% draw-order invariant!
    let wboit_a = build_intersecting_glass_scene(OitMode::WeightedBlended, false);
    let wboit_b = build_intersecting_glass_scene(OitMode::WeightedBlended, true);
    renderer.render(&gpu.device, &gpu.queue, &wboit_a, &cam_front, &target);
    let img_wboit_a = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");
    renderer.render(&gpu.device, &gpu.queue, &wboit_b, &cam_front, &target);
    let img_wboit_b = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");
    let wboit_order_diff = max_abs_diff(&img_wboit_a, &img_wboit_b);
    assert!(
        wboit_order_diff <= 1,
        "OitMode::WeightedBlended must be draw-order invariant, got max diff={wboit_order_diff}"
    );

    // Also verify Renderer::set_oit_mode(OitMode::WeightedBlended) activates WBOIT on a Sorted scene,
    // and works seamlessly through EffectComposer!
    let mut composer = EffectComposer::with_config(
        &gpu.device,
        w,
        h,
        4,
        PostProcessConfig::new()
            .without_ssao()
            .without_fxaa()
            .with_tone_mapping(ToneMapping::AgX),
    );
    renderer.set_oit_mode(OitMode::WeightedBlended);
    renderer.render_with_composer(
        &mut composer,
        &gpu.device,
        &gpu.queue,
        &sorted_a,
        &cam_front,
        &target,
    );
    let comp_a = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");
    renderer.render_with_composer(
        &mut composer,
        &gpu.device,
        &gpu.queue,
        &sorted_b,
        &cam_front,
        &target,
    );
    let comp_b = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");
    assert!(
        max_abs_diff(&comp_a, &comp_b) <= 1,
        "EffectComposer + 4x MSAA WBOIT must be draw-order invariant"
    );
    renderer.set_oit_mode(OitMode::Sorted);

    // 3. Orbit smoothly across the depth-crossing plane (-15°..+15° in 1.5° steps):
    // WBOIT center pixel and full frame transition smoothly with zero sorting pop!
    let mut prev_center: Option<[u8; 4]> = None;
    let mut max_wboit_jump = 0_u8;
    for step in -10..=10 {
        let angle = (step as f32) * 0.026;
        let eye = Vec3::new(3.6 * angle.sin(), 0.25, 3.6 * angle.cos());
        let cam =
            PerspectiveCamera::new(0.75, w as f32 / h as f32, 0.1, 40.0).look_at(eye, Vec3::ZERO);
        renderer.render(&gpu.device, &gpu.queue, &wboit_a, &cam, &target);
        let img = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");
        let c = pixel(&img, w, w / 2, h / 2);
        if let Some(p) = prev_center {
            let jump = c
                .iter()
                .zip(p.iter())
                .map(|(x, y)| x.abs_diff(*y))
                .max()
                .unwrap_or(0);
            max_wboit_jump = max_wboit_jump.max(jump);
        }
        prev_center = Some(c);
    }
    assert!(
        max_wboit_jump <= 10,
        "WBOIT exhibited camera-orbit popping: max 1.5-deg step jump = {max_wboit_jump} LSB"
    );

    // 4. Verify LessEqual depth occlusion against an opaque foreground blocker without writing depth.
    let mut occl_scene = Scene::new()
        .with_background(0x000000)
        .with_oit_mode(OitMode::WeightedBlended)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.8));
    // Opaque obsidian wall at z = 0 covering the right half (x in [0.0, 2.0]).
    occl_scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(2.0, 2.0, 0.2),
            StandardMaterial::obsidian(),
        )
        .with_xyz(1.0, 0.0, 0.0),
    );
    // Bright red glass pane behind the wall on the right (x = 0.8, z = -1.2) and bright cyan glass
    // pane in front of the wall on the left (x = -0.8, z = +1.0).
    occl_scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(1.0, 1.0, 0.05),
            StandardMaterial::emissive_hex(0xff1020, 2.0).transparent(0.8),
        )
        .with_xyz(0.8, 0.0, -1.2),
    );
    occl_scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(1.0, 1.0, 0.05),
            StandardMaterial::emissive_hex(0x10e8ff, 2.0).transparent(0.8),
        )
        .with_xyz(-0.8, 0.0, 1.0),
    );
    let occl_cam = PerspectiveCamera::new(0.75, w as f32 / h as f32, 0.1, 40.0)
        .look_at(Vec3::new(0.0, 0.0, 4.0), Vec3::ZERO);
    renderer.render(&gpu.device, &gpu.queue, &occl_scene, &occl_cam, &target);
    let occl_img = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");
    let left_px = pixel(&occl_img, w, w / 4, h / 2);
    let right_px = pixel(&occl_img, w, (w * 3) / 4, h / 2);
    assert!(
        left_px[2] > 140,
        "foreground WBOIT pane must render brightly, got {left_px:?}"
    );
    assert!(
        right_px[0] < 70 && right_px[0] <= right_px[2].saturating_add(4),
        "background red WBOIT pane behind opaque wall must be occluded by depth buffer, got {right_px:?}"
    );
}

fn build_asymmetric_tree_parts() -> Vec<ImpostorBakePart> {
    vec![
        // Brown trunk + lower boughs + upper foliage cones.
        ImpostorBakePart::from_hex(cylinder_mesh(0.16, 0.24, 1.1, 14, false), 0x5b3a24)
            .with_xyz(0.0, 0.55, 0.0),
        ImpostorBakePart::from_hex(cone_mesh(1.05, 1.35, 18, false), 0x245e2c)
            .with_xyz(0.0, 1.45, 0.0),
        ImpostorBakePart::from_hex(cone_mesh(0.82, 1.25, 18, false), 0x2f7a37)
            .with_xyz(0.0, 2.15, 0.0),
        ImpostorBakePart::from_hex(cone_mesh(0.55, 1.0, 16, false), 0x3f9644)
            .with_xyz(0.0, 2.75, 0.0),
        // Asymmetric +X bright crimson blossom bough & -X deep sapphire marker so 360° view
        // rotation is unmistakably verifiable in pixel colors!
        ImpostorBakePart::from_hex(sphere_mesh(0.46, 12, 16), 0xf42c44).with_xyz(0.72, 1.65, 0.0),
        ImpostorBakePart::from_hex(sphere_mesh(0.46, 12, 16), 0x2574f4).with_xyz(-0.72, 1.65, 0.0),
    ]
}

#[test]
fn octahedral_impostor_renders_rotates_smoothly_across_views_and_cuts_overdraw() {
    let Ok(gpu) = GpuContext::headless() else {
        return;
    };
    let (w, h) = (128_u32, 128_u32);
    let formats = TargetFormats::single_sample();
    let target = OffscreenTarget::new(&gpu.device, w, h, formats);
    let mut renderer = Renderer::new(&gpu.device, formats);

    // 1. Lazy allocation check on empty scene.
    let empty = Scene::new();
    let init_cam =
        PerspectiveCamera::new(0.7, 1.0, 0.1, 100.0).look_at(Vec3::new(0.0, 2.0, 6.0), Vec3::Y);
    renderer.render(&gpu.device, &gpu.queue, &empty, &init_cam, &target);
    assert!(!renderer.has_impostor_pass());

    // 2. Bake 8x8 hemioctahedral impostor atlas on CPU and render single tree across 360° orbit.
    let parts = build_asymmetric_tree_parts();
    let source_tris: usize = parts.iter().map(|p| p.mesh.indices.len() / 3).sum();
    let atlas = Arc::new(ImpostorAtlas::bake_parts(
        &parts,
        ImpostorBakeConfig::new()
            .with_mode(OctahedralMode::Hemioctahedral)
            .with_grid_size(8)
            .with_tile_size(48),
    ));

    let mut scene = Scene::new()
        .with_background(0x090c12)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.45))
        .with_directional_light(DirectionalLight::new(Vec3::new(0.3, 0.9, 0.3), 1.3));
    scene.add_impostor(
        OctahedralImpostor::single(Arc::clone(&atlas), Vec3::ZERO).with_parallax_strength(0.5),
    );

    // View from +X (crimson blossom cluster faces camera) vs -X (sapphire cluster faces camera).
    let cam_plus_x = PerspectiveCamera::new(0.65, 1.0, 0.1, 50.0)
        .look_at(Vec3::new(5.8, 2.3, 0.0), Vec3::new(0.0, 1.65, 0.0));
    let cam_minus_x = PerspectiveCamera::new(0.65, 1.0, 0.1, 50.0)
        .look_at(Vec3::new(-5.8, 2.3, 0.0), Vec3::new(0.0, 1.65, 0.0));

    renderer.render(&gpu.device, &gpu.queue, &scene, &cam_plus_x, &target);
    assert!(renderer.has_impostor_pass());
    assert_eq!(renderer.stats().draw_calls, 1);
    assert_eq!(renderer.stats().triangles, 2);
    let img_plus_x = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");

    renderer.render(&gpu.device, &gpu.queue, &scene, &cam_minus_x, &target);
    let img_minus_x = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");

    let count_red_dominant = |rgba: &[u8]| {
        rgba.as_chunks::<4>()
            .0
            .iter()
            .filter(|px| px[0] > px[1].saturating_add(30) && px[0] > px[2].saturating_add(30))
            .count()
    };
    let count_blue_dominant = |rgba: &[u8]| {
        rgba.as_chunks::<4>()
            .0
            .iter()
            .filter(|px| px[2] > px[0].saturating_add(30) && px[2] > px[1].saturating_add(20))
            .count()
    };
    assert!(
        count_red_dominant(&img_plus_x) > 80
            && count_red_dominant(&img_plus_x) > count_red_dominant(&img_minus_x) * 3,
        "+X view should prominently show the +X crimson blossom bough (plus_x={}, minus_x={})",
        count_red_dominant(&img_plus_x),
        count_red_dominant(&img_minus_x),
    );
    assert!(
        count_blue_dominant(&img_minus_x) > 80
            && count_blue_dominant(&img_minus_x) > count_blue_dominant(&img_plus_x) * 3,
        "-X view should prominently show the -X sapphire marker (minus_x={}, plus_x={})",
        count_blue_dominant(&img_minus_x),
        count_blue_dominant(&img_plus_x),
    );

    // 3. Smooth 3-degree orbit sweep across octahedral grid cell boundaries:
    // verify zero silhouette popping and bounded smooth frame-to-frame transition!
    let mut prev_img: Option<Vec<u8>> = None;
    let mut prev_sil = 0_usize;
    let mut max_mean_delta = 0.0_f32;
    for step in 0..=30 {
        let az = (step as f32) * (3.0_f32.to_radians());
        let eye = Vec3::new(5.8 * az.cos(), 2.6, 5.8 * az.sin());
        let cam =
            PerspectiveCamera::new(0.65, 1.0, 0.1, 50.0).look_at(eye, Vec3::new(0.0, 1.65, 0.0));
        renderer.render(&gpu.device, &gpu.queue, &scene, &cam, &target);
        let img = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");
        let sil = img
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| px[0] > 20 || px[1] > 20 || px[2] > 20)
            .count();
        assert!(
            sil > 800,
            "impostor silhouette vanished at step {step}: {sil} px"
        );
        if let Some(prev) = &prev_img {
            let mad = mean_abs_diff(prev, &img);
            max_mean_delta = max_mean_delta.max(mad);
            let sil_jump = sil.abs_diff(prev_sil);
            assert!(
                sil_jump * 6 <= prev_sil,
                "silhouette popped at step {step}: {prev_sil} -> {sil} px"
            );
        }
        prev_sil = sil;
        prev_img = Some(img);
    }
    assert!(
        max_mean_delta < 6.0,
        "octahedral impostor orbit exhibited sudden frame pop: max 3-deg mean_abs_diff = {max_mean_delta:.2}"
    );

    // 4. Dense grove of 200 distant trees renders in 1 draw call (400 triangles vs >30,000 mesh tris)
    // and standalone ImpostorPass also works directly.
    let instances: Vec<ImpostorInstance> = (0..200_i32)
        .map(|i| {
            let x = ((i % 20) as f32 - 9.5) * 2.4;
            let z = -8.0 - (i / 20) as f32 * 3.0;
            ImpostorInstance::from_xyz(x, 0.0, z)
                .with_scale(0.85 + 0.3 * hash(i, 0))
                .with_yaw(hash(i, 1) * std::f32::consts::TAU)
        })
        .collect();
    let mut grove_scene = Scene::new().with_background(0x101822);
    grove_scene.add_impostor(
        OctahedralImpostor::new(Arc::clone(&atlas), instances).with_frustum_culled(false),
    );
    let grove_cam = PerspectiveCamera::new(0.8, 1.0, 0.1, 200.0)
        .look_at(Vec3::new(0.0, 14.0, 18.0), Vec3::new(0.0, 1.5, -20.0));
    renderer.render(&gpu.device, &gpu.queue, &grove_scene, &grove_cam, &target);
    let stats = renderer.stats();
    assert_eq!(stats.draw_calls, 1);
    assert_eq!(stats.instances, 200);
    assert_eq!(stats.triangles, 400);
    assert!((source_tris * 200) > (stats.triangles as usize) * 50);

    // Direct standalone ImpostorPass smoke check with FullOctahedral atlas.
    let full_atlas = ImpostorAtlas::bake_parts(
        &parts,
        ImpostorBakeConfig::new()
            .with_mode(OctahedralMode::FullOctahedral)
            .with_grid_size(6)
            .with_tile_size(32),
    );
    let mut standalone = ImpostorPass::new(&gpu.device, formats, 4);
    let gpu_atlas = standalone.upload_atlas(&gpu.device, &gpu.queue, &full_atlas);
    let gpu_inst = GpuImpostorInstance::from_instance(
        &full_atlas,
        glam::Mat4::IDENTITY,
        &ImpostorInstance::new(Vec3::ZERO),
        false,
    );
    assert_eq!(
        standalone.upload(
            &gpu.device,
            &gpu.queue,
            &cam_plus_x,
            &gpu_atlas,
            &ImpostorDrawParams::default(),
            &[gpu_inst],
        ),
        1
    );
    let mut enc = gpu.device.create_command_encoder(&Default::default());
    {
        let mut rpass = target.begin(&mut enc, wgpu::Color::BLACK);
        standalone.draw(&mut rpass, &gpu_atlas, 0..1);
    }
    gpu.queue.submit([enc.finish()]);
    let standalone_rgba = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");
    assert!(count_red_dominant(&standalone_rgba) > 40);
}

#[test]
fn capture_headless_verification_screenshots_when_requested() {
    let Some(dir_os) = std::env::var_os("RELIC_SCREENSHOT_DIR") else {
        return;
    };
    let Ok(gpu) = GpuContext::headless() else {
        return;
    };
    let dir = Path::new(&dir_os);
    let (w, h) = (960_u32, 540_u32);
    let out = OffscreenTarget::new(&gpu.device, w, h, TargetFormats::single_sample());
    let mut composer = EffectComposer::with_config(
        &gpu.device,
        w,
        h,
        4,
        PostProcessConfig::default().with_exposure(1.1),
    );
    let mut renderer = Renderer::new(&gpu.device, composer.hdr_formats());

    // 1. Intersecting stained-glass & smoke atrium rendered with WBOIT vs Sorted.
    for (slug, mode) in [
        ("wboit_intersecting_glass.png", OitMode::WeightedBlended),
        ("sorted_intersecting_glass.png", OitMode::Sorted),
    ] {
        let mut glass_scene = build_intersecting_glass_scene(mode, false);
        glass_scene.add_mesh(
            Mesh::new(
                SphereGeometry::new(0.42, 32),
                StandardMaterial::gold().with_roughness(0.14),
            )
            .with_xyz(-1.75, -0.63, -0.6),
        );
        glass_scene.add_mesh(
            Mesh::new(
                SphereGeometry::new(0.42, 32),
                StandardMaterial::obsidian().with_roughness(0.18),
            )
            .with_xyz(1.75, -0.63, -0.6),
        );
        let cam = PerspectiveCamera::new(0.68, w as f32 / h as f32, 0.1, 60.0)
            .look_at(Vec3::new(0.75, 0.85, 3.85), Vec3::new(0.0, -0.1, 0.0));
        renderer.render_with_composer(
            &mut composer,
            &gpu.device,
            &gpu.queue,
            &glass_scene,
            &cam,
            &out,
        );
        let rgba = out.read_rgba(&gpu.device, &gpu.queue).expect("readback");
        let png = encode_png(&Texture2D::from_rgba8(w, h, rgba));
        std::fs::write(dir.join(slug), png).expect("write screenshot");
    }

    // 2. Dense sunlit octahedral tree impostor grove from two orbit angles showing smooth parallax.
    let tree_parts = vec![
        ImpostorBakePart::from_hex(cylinder_mesh(0.15, 0.23, 1.15, 14, false), 0x5c3c24)
            .with_xyz(0.0, 0.55, 0.0),
        ImpostorBakePart::from_hex(cone_mesh(1.12, 1.45, 20, false), 0x1f5228)
            .with_xyz(0.0, 1.45, 0.0),
        ImpostorBakePart::from_hex(cone_mesh(0.88, 1.30, 20, false), 0x2d6e34)
            .with_xyz(0.0, 2.20, 0.0),
        ImpostorBakePart::from_hex(cone_mesh(0.58, 1.05, 18, false), 0x3f8f42)
            .with_xyz(0.0, 2.85, 0.0),
        ImpostorBakePart::from_hex(sphere_mesh(0.32, 10, 14), 0xe87a3d).with_xyz(0.42, 1.95, 0.28),
    ];
    let tree_atlas = Arc::new(ImpostorAtlas::bake_parts(
        &tree_parts,
        ImpostorBakeConfig::new()
            .with_mode(OctahedralMode::Hemioctahedral)
            .with_grid_size(8)
            .with_tile_size(64),
    ));

    let mut grove = Scene::new()
        .with_atmosphere(AtmosphereConfig::golden_hour())
        .with_ambient_light(AmbientLight::new(0xdbeafe, 0.24))
        .with_hemisphere_light(HemisphereLight::new(0x9ec5ff, 0x3d3522, 0.42))
        .with_directional_light(
            DirectionalLight::new(Vec3::new(-0.55, 0.48, 0.68).normalize(), 1.85)
                .with_cast_shadow(true)
                .with_csm(3, 65.0),
        )
        .with_fog(Fog::new(0xc9b99b, 28.0, 125.0));

    let meadow_tex = grove.add_texture(Texture2D::checkerboard(128, 16, 0x364d28, 0x2d4221));
    grove.add_mesh(Mesh::new(
        PlaneGeometry::new(180.0, 180.0),
        StandardMaterial::dielectric_hex(0x6b8c4e, 0.92)
            .with_albedo_map(meadow_tex)
            .with_uv_scale(18.0, 18.0),
    ));

    let mut trees = Vec::with_capacity(220);
    for i in 0..220_i32 {
        let ring = 4.5 + (i as f32) * 0.24;
        let angle = (i as f32) * 2.399_963_1;
        let jitter_x = (hash(i, 1) - 0.5) * 2.2;
        let jitter_z = (hash(i, 2) - 0.5) * 2.2;
        let pos = Vec3::new(
            angle.cos() * ring + jitter_x,
            0.0,
            angle.sin() * ring + jitter_z - 12.0,
        );
        if pos.distance(Vec3::new(0.0, 0.0, 10.0)) < 4.5 {
            continue;
        }
        let s = 0.82 + hash(i, 3) * 0.55;
        let tint_shift = 0.88 + hash(i, 4) * 0.26;
        trees.push(
            ImpostorInstance::new(pos)
                .with_scale(s)
                .with_yaw(hash(i, 5) * std::f32::consts::TAU)
                .with_tint([tint_shift, 0.94 + hash(i, 6) * 0.14, 0.88]),
        );
    }
    grove.add_impostor(
        OctahedralImpostor::new(tree_atlas, trees)
            .with_parallax_strength(0.55)
            .with_translucency(0.34),
    );

    // Foreground hero stone monolith for 3D depth reference.
    grove.add_mesh(
        Mesh::new(
            BoxGeometry::new(1.1, 2.4, 1.1),
            StandardMaterial::dielectric_hex(0x7c7972, 0.78),
        )
        .with_xyz(0.0, 1.2, -3.5),
    );

    for (slug, eye) in [
        (
            "octahedral_impostor_grove_view0.png",
            Vec3::new(-4.5, 4.2, 11.5),
        ),
        (
            "octahedral_impostor_grove_view1.png",
            Vec3::new(6.2, 5.4, 9.8),
        ),
    ] {
        let cam = PerspectiveCamera::new(0.68, w as f32 / h as f32, 0.1, 200.0)
            .look_at(eye, Vec3::new(0.0, 1.9, -10.0));
        renderer.render_with_composer(&mut composer, &gpu.device, &gpu.queue, &grove, &cam, &out);
        let rgba = out.read_rgba(&gpu.device, &gpu.queue).expect("readback");
        let png = encode_png(&Texture2D::from_rgba8(w, h, rgba));
        std::fs::write(dir.join(slug), png).expect("write screenshot");
    }
}
