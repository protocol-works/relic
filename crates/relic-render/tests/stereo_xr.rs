#![cfg(feature = "xr")]

//! GPU regression tests for stereoscopic & XR rendering (`--features xr`):
//! - Single-`CommandEncoder` left + right eye rendering (`Renderer::encode_stereo_into`,
//!   `encode_stereo_with_composer`, `encode_stereo_with_stereo_composer`).
//! - Single-pass lighting and [`ShadowAtlas`] sharing across both eyes.
//! - Stereoscopic horizontal parallax shift and asymmetric off-axis frustum clustered light
//!   culling parity.
//! - External swapchain [`wgpu::TextureView`] rendering (`StereoSwapchainAttachments`) and
//!   [`StereoCompositePass`] (`SideBySide` & `RedCyanAnaglyph`).

use relic_core::glam::{Quat, Vec3};
use relic_core::{
    BoxGeometry, Camera, DirectionalLight, EnvironmentConfig, EnvironmentMap, InstancedMesh, Mesh,
    PlaneGeometry, PointLight, Scene, SphereGeometry, StandardMaterial, XrEye, XrFov, XrPose,
    XrStereoViews,
};
use relic_render::{
    DEFAULT_COLOR_FORMAT, EffectComposer, GpuContext, OffscreenTarget, PostProcessConfig, Renderer,
    StereoComposer, StereoCompositePass, StereoDisplayMode, StereoOffscreenTargets,
    StereoSwapchainAttachments, StereoTarget, TargetFormats,
};

fn build_stereo_test_scene() -> Scene {
    let hdr = EnvironmentMap::sunset_sky(32, 16, Vec3::new(-0.4, 0.75, 0.5));
    let mut scene = Scene::new()
        .with_background(0x090c14)
        .with_environment(EnvironmentConfig::new(hdr).with_background_intensity(0.45))
        .with_directional_light(
            DirectionalLight::new(Vec3::new(0.0, 0.7, 0.7), 2.4)
                .with_cast_shadow(true)
                .with_csm(2, 30.0),
        );

    // Bounded point light near the foreground orb to exercise per-eye clustered forward culling.
    scene.add_point_light(PointLight::new(
        Vec3::new(0.45, 1.4, -1.8),
        0x56ccf2,
        3.2,
        6.0,
    ));

    // Matte light-grey floor receiving shadows.
    scene.add_mesh(
        Mesh::new(
            PlaneGeometry::new(14.0, 14.0),
            StandardMaterial::dielectric_hex(0xd6dce5, 0.85),
        )
        .with_xyz(0.0, 0.0, -2.5),
    );

    // Bright emissive gold marker directly in front of the viewer for sub-pixel parallax centroid
    // measurement.
    scene.add_mesh(
        Mesh::new(
            SphereGeometry::new(0.24, 32),
            StandardMaterial::emissive_hex(0xffbe2e, 3.0),
        )
        .with_xyz(0.0, 1.35, -1.6),
    );

    // Tall opaque blocker casting a directional shadow onto the floor behind it (-Z).
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(0.9, 1.6, 0.4),
            StandardMaterial::dielectric_hex(0x2a3140, 0.7),
        )
        .with_xyz(-0.9, 0.8, -2.0),
    );

    scene
}

/// Computes the weighted horizontal centroid (in pixels) of bright golden-amber pixels in `rgba`.
fn bright_amber_centroid_x(rgba: &[u8], width: u32, height: u32) -> f32 {
    let mut sum_wx = 0.0_f64;
    let mut sum_w = 0.0_f64;
    for y in (height / 5)..(height * 3 / 5) {
        for x in 0..width {
            let idx = ((y * width + x) * 4) as usize;
            let (r, g, b) = (
                f64::from(rgba[idx]),
                f64::from(rgba[idx + 1]),
                f64::from(rgba[idx + 2]),
            );
            // Select bright warm gold orb pixels (high R & G, much lower B).
            if r > 200.0 && g > 140.0 && r > b + 60.0 {
                let w = r - b;
                sum_wx += w * f64::from(x);
                sum_w += w;
            }
        }
    }
    assert!(sum_w > 50.0, "expected bright gold marker pixels in view");
    (sum_wx / sum_w) as f32
}

fn luma_at(rgba: &[u8], width: u32, x: u32, y: u32) -> f32 {
    let idx = ((y * width + x) * 4) as usize;
    0.2126 * f32::from(rgba[idx])
        + 0.7152 * f32::from(rgba[idx + 1])
        + 0.0722 * f32::from(rgba[idx + 2])
}

#[test]
fn stereo_encode_shares_single_shadow_pass_and_produces_horizontal_parallax() {
    let Ok(gpu) = GpuContext::headless() else {
        return;
    };
    let (w, h) = (192_u32, 144_u32);
    let aspect = w as f32 / h as f32;
    let formats = TargetFormats::single_sample();
    let scene = build_stereo_test_scene();

    let head = XrPose::new(Vec3::new(0.0, 1.35, 0.4), Quat::IDENTITY);
    let views = XrStereoViews::from_head_pose_asymmetric(head, 0.080, 0.95, aspect, 0.14)
        .with_clip_planes(0.05, 60.0);

    // 1. Baseline monocular render to count single-eye + shadow draw calls.
    let mono_target = OffscreenTarget::new(&gpu.device, w, h, formats);
    let mut renderer = Renderer::new(&gpu.device, formats);
    renderer.render(
        &gpu.device,
        &gpu.queue,
        &scene,
        &views.left_camera(),
        &mono_target,
    );
    let mono_stats = renderer.stats();
    assert!(
        mono_stats.shadow_tiles >= 1,
        "directional CSM light must allocate shadow tiles"
    );

    // 2. Stereoscopic single-encoder render after invalidating shadow cache so shadows render fresh.
    renderer.invalidate_shadow_cache();
    let stereo_targets = StereoOffscreenTargets::new(&gpu.device, w, h, formats);
    let mut encoder = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("test-stereo-single-encoder"),
        });
    renderer.encode_stereo_into(
        &gpu.device,
        &gpu.queue,
        &mut encoder,
        &scene,
        &views,
        &stereo_targets,
    );
    gpu.queue.submit([encoder.finish()]);

    let stereo_stats = renderer.stats();
    assert_eq!(
        renderer.last_stereo_lighting_build_count(),
        1,
        "stereo frame must extract SceneLighting once across both eyes"
    );
    assert_eq!(
        renderer.last_stereo_shadow_pass_count(),
        1,
        "stereo frame must encode the ShadowAtlas depth pass once across both eyes"
    );
    assert_eq!(
        stereo_stats.shadow_tiles, mono_stats.shadow_tiles,
        "shadow_tiles must reflect the single shared shadow pass, not 2x"
    );
    assert!(
        stereo_stats.draw_calls < mono_stats.draw_calls * 2,
        "shared shadow pass must save shadow draw calls vs 2x monocular ({} vs 2 * {})",
        stereo_stats.draw_calls,
        mono_stats.draw_calls
    );

    // 3. Verify positive horizontal stereo parallax between left and right eye pixels.
    let (left_rgba, right_rgba) = stereo_targets
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("stereo readback");
    let left_cx = bright_amber_centroid_x(&left_rgba, w, h);
    let right_cx = bright_amber_centroid_x(&right_rgba, w, h);
    assert!(
        left_cx > right_cx + 4.0,
        "foreground marker must shift right in left eye ({left_cx:.2}) vs right eye ({right_cx:.2})"
    );

    // 4. Verify BOTH eyes sample the shared ShadowAtlas: floor behind the blocker (`-0.9, 0, -2.7`)
    //    is shadowed compared to open lit floor (`+0.9, 0, -2.7`).
    let shadowed_pt = Vec3::new(-0.9, 0.02, -2.7);
    let lit_pt = Vec3::new(0.9, 0.02, -2.7);
    for (label, cam, rgba) in [
        ("left", views.left_camera(), &left_rgba),
        ("right", views.right_camera(), &right_rgba),
    ] {
        let [sx, sy] = cam
            .project_to_screen(shadowed_pt, w as f32, h as f32)
            .expect("shadowed floor point in view");
        let [lx, ly] = cam
            .project_to_screen(lit_pt, w as f32, h as f32)
            .expect("lit floor point in view");
        let shadow_luma = luma_at(rgba, w, sx as u32, sy as u32);
        let lit_luma = luma_at(rgba, w, lx as u32, ly as u32);
        assert!(
            lit_luma > shadow_luma + 18.0,
            "{label} eye must receive directional shadow from shared ShadowAtlas (lit={lit_luma:.1}, shadow={shadow_luma:.1})"
        );
    }
}

/// Only the right eye sees the rightmost edge of the world: what stands there must not be culled by
/// the view of the left one, with one shape for all instances or with coarser ones for far ones.
#[test]
fn instances_only_the_right_eye_sees_are_drawn() {
    let Ok(gpu) = GpuContext::headless() else {
        return;
    };
    let (w, h) = (192_u32, 144_u32);
    let formats = TargetFormats::single_sample();
    let head = XrPose::new(Vec3::ZERO, Quat::IDENTITY);
    let views = XrStereoViews::from_head_pose_asymmetric(head, 0.4, 0.95, w as f32 / h as f32, 0.0)
        .with_clip_planes(0.05, 60.0);
    // Two metres ahead, just inside the right edge of the right eye's picture.
    let ray = views.right.fov.angle_right.tan();
    let at = Vec3::new(0.2 + ray * 2.0 - 0.08, 0.0, -2.0);
    let [x, y] = (views.right_camera())
        .project_to_screen(at, w as f32, h as f32)
        .expect("in view of the right eye");
    let cube = || BoxGeometry::cube(0.1);
    let one = InstancedMesh::new(cube(), StandardMaterial::emissive_hex(0xffffff, 3.0), 1);
    for mesh in [one.clone(), one.with_lod_level(1.0, cube())] {
        let mut scene = Scene::new().with_background(0x000000);
        let mut mesh = mesh;
        mesh.set_transform_at(0, relic_core::Transform::from_translation(at));
        scene.add_instanced_mesh(mesh);
        let mut renderer = Renderer::new(&gpu.device, formats);
        let targets = StereoOffscreenTargets::new(&gpu.device, w, h, formats);
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        renderer.encode_stereo_into(
            &gpu.device,
            &gpu.queue,
            &mut encoder,
            &scene,
            &views,
            &targets,
        );
        gpu.queue.submit([encoder.finish()]);
        let (_, right) = targets
            .read_rgba(&gpu.device, &gpu.queue)
            .expect("readback");
        let luma = luma_at(&right, w, (x as u32).min(w - 1), y as u32);
        assert!(luma > 150.0, "the cube is missing in the right eye: {luma}");
    }
}

#[test]
fn asymmetric_frustum_clustered_light_culling_matches_unculled_shading() {
    let Ok(gpu) = GpuContext::headless() else {
        return;
    };
    let (w, h) = (128_u32, 96_u32);
    let formats = TargetFormats::single_sample();
    let mut scene = build_stereo_test_scene();
    for (pos, color) in [
        (Vec3::new(-1.4, 0.9, -2.2), 0xff6b8b),
        (Vec3::new(1.5, 1.1, -2.6), 0x56e4ff),
        (Vec3::new(-0.8, 0.6, -3.4), 0x5ef2a8),
        (Vec3::new(0.9, 1.7, -1.9), 0xf472b6),
    ] {
        scene.add_point_light(PointLight::new(pos, color, 2.2, 4.5));
    }

    let fov = XrFov::stereo_eye(XrEye::Right, 0.95, w as f32 / h as f32, 0.28);
    let pose = XrPose::new(
        Vec3::new(0.04, 1.35, 0.5),
        Quat::from_euler(relic_core::glam::EulerRot::YXZ, 0.08, -0.05, 0.12),
    );
    let cam = Camera::from_xr_view(pose, fov, 0.05, 50.0);

    let culled_target = OffscreenTarget::new(&gpu.device, w, h, formats);
    let unculled_target = OffscreenTarget::new(&gpu.device, w, h, formats);
    let mut renderer = Renderer::new(&gpu.device, formats);

    renderer.set_light_culling(true);
    renderer.render(&gpu.device, &gpu.queue, &scene, &cam, &culled_target);
    assert!(renderer.stats().clustered_lights >= 5);

    renderer.set_light_culling(false);
    renderer.render(&gpu.device, &gpu.queue, &scene, &cam, &unculled_target);
    assert_eq!(renderer.stats().clustered_lights, 0);

    let a = culled_target
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("culled readback");
    let b = unculled_target
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("unculled readback");
    let max_diff = a
        .iter()
        .zip(b.iter())
        .map(|(x, y)| x.abs_diff(*y))
        .max()
        .unwrap_or(0);
    assert!(
        max_diff <= 1,
        "clustered light culling under off-axis AsymmetricPerspective must match unculled shading (max_diff={max_diff})"
    );
}

#[test]
fn external_swapchain_views_composer_and_stereo_composite_modes_render_cleanly() {
    let Ok(gpu) = GpuContext::headless() else {
        return;
    };
    let (w, h) = (128_u32, 96_u32);
    let formats = TargetFormats::single_sample();
    let scene = build_stereo_test_scene();
    let views = XrStereoViews::from_head_pose_asymmetric(
        XrPose::from_position(Vec3::new(0.0, 1.35, 0.4)),
        0.072,
        0.95,
        w as f32 / h as f32,
        0.12,
    );

    // Simulate two external OpenXR swapchain textures wrapped via StereoSwapchainAttachments.
    let swap_left = OffscreenTarget::new_color_only(&gpu.device, w, h, DEFAULT_COLOR_FORMAT);
    let swap_right = OffscreenTarget::new_color_only(&gpu.device, w, h, DEFAULT_COLOR_FORMAT);
    let attachments = StereoSwapchainAttachments::new(&gpu.device, w, h, formats);

    let mut renderer = Renderer::new(&gpu.device, formats);
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    renderer.encode_stereo_into(
        &gpu.device,
        &gpu.queue,
        &mut encoder,
        &scene,
        &views,
        StereoTarget::from_swapchain_views(
            swap_left.resolve_view(),
            swap_right.resolve_view(),
            &attachments,
        ),
    );
    gpu.queue.submit([encoder.finish()]);

    let l_raw = swap_left
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("external left readback");
    let r_raw = swap_right
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("external right readback");
    assert!(
        bright_amber_centroid_x(&l_raw, w, h) > bright_amber_centroid_x(&r_raw, w, h) + 3.0,
        "external swapchain stereo views must exhibit horizontal parallax"
    );

    // Test HDR EffectComposer + StereoComposer + StereoCompositePass (SideBySide & RedCyanAnaglyph).
    let post_cfg = PostProcessConfig::default();
    let mut single_composer = EffectComposer::with_config(&gpu.device, w, h, 1, post_cfg);
    renderer.invalidate_shadow_cache();
    renderer.render_stereo_with_composer(
        &mut single_composer,
        &gpu.device,
        &gpu.queue,
        &scene,
        &views,
        StereoTarget::from_color_only_views(
            swap_left.resolve_view(),
            swap_right.resolve_view(),
            w,
            h,
            DEFAULT_COLOR_FORMAT,
        ),
    );
    assert_eq!(renderer.last_stereo_shadow_pass_count(), 1);

    let mut stereo_composer = StereoComposer::with_config(&gpu.device, w, h, 1, post_cfg);
    let mut composite = StereoCompositePass::new(&gpu.device);
    let sbs_out = OffscreenTarget::new_color_only(&gpu.device, w * 2, h, DEFAULT_COLOR_FORMAT);
    let anaglyph_out = OffscreenTarget::new_color_only(&gpu.device, w, h, DEFAULT_COLOR_FORMAT);

    let mut enc = gpu.device.create_command_encoder(&Default::default());
    renderer.encode_stereo_with_stereo_composer(
        &mut stereo_composer,
        &gpu.device,
        &gpu.queue,
        &mut enc,
        &scene,
        &views,
        StereoTarget::from_color_only_views(
            swap_left.resolve_view(),
            swap_right.resolve_view(),
            w,
            h,
            DEFAULT_COLOR_FORMAT,
        ),
    );
    composite.encode(
        &gpu.device,
        &gpu.queue,
        &mut enc,
        swap_left.resolve_view(),
        swap_right.resolve_view(),
        StereoDisplayMode::SideBySide,
        &sbs_out,
    );
    composite.encode(
        &gpu.device,
        &gpu.queue,
        &mut enc,
        swap_left.resolve_view(),
        swap_right.resolve_view(),
        StereoDisplayMode::RedCyanAnaglyph,
        &anaglyph_out,
    );
    gpu.queue.submit([enc.finish()]);

    let sbs_rgba = sbs_out
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("sbs readback");
    let left_half_energy: u64 = sbs_rgba
        .as_chunks::<4>()
        .0
        .iter()
        .enumerate()
        .filter(|(i, _)| ((*i as u32) % (w * 2)) < w)
        .map(|(_, px)| u64::from(px[0]) + u64::from(px[1]) + u64::from(px[2]))
        .sum();
    let right_half_energy: u64 = sbs_rgba
        .as_chunks::<4>()
        .0
        .iter()
        .enumerate()
        .filter(|(i, _)| ((*i as u32) % (w * 2)) >= w)
        .map(|(_, px)| u64::from(px[0]) + u64::from(px[1]) + u64::from(px[2]))
        .sum();
    assert!(left_half_energy > 50_000 && right_half_energy > 50_000);

    let ana_rgba = anaglyph_out
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("anaglyph readback");
    // In Red-Cyan anaglyph, stereo disparity around the bright orb produces pixels dominated by red
    // on one fringe and cyan (G+B) on the opposite fringe.
    let has_red_fringe = ana_rgba
        .as_chunks::<4>()
        .0
        .iter()
        .any(|px| px[0] > 140 && px[0] > px[2].saturating_add(50));
    let has_cyan_fringe = ana_rgba
        .as_chunks::<4>()
        .0
        .iter()
        .any(|px| px[1] > 120 && px[2] > 120 && px[2] > px[0].saturating_add(40));
    assert!(
        has_red_fringe && has_cyan_fringe,
        "Red-Cyan anaglyph composite must produce distinct red and cyan disparity fringes"
    );
}
