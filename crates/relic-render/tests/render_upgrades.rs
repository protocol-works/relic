//! Regression tests for shared `MeshUniforms` batching, planar [`Reflector`] ripples,
//! `reflect_in_mirrors` reflection-pass culling, screen-space Specular AA, and cross-faded CSM +
//! IGN-rotated Poisson PCF shadows.

use glam::{Mat4, Vec3};
use relic_core::{
    AmbientLight, BoxGeometry, CylinderGeometry, DirectionalLight, InstancedMesh, Mesh,
    PerspectiveCamera, PlaneGeometry, Reflector, RenderTarget, Scene, SphereGeometry,
    StandardMaterial, TorusGeometry,
};
use relic_render::{GpuContext, OffscreenTarget, Renderer, TargetFormats};

const W: u32 = 160;
const H: u32 = 120;

fn sample_patch(rgba: &[u8], cam: &relic_core::Camera, point: Vec3, half: i32) -> [f32; 3] {
    let Some([cx, cy]) = cam.project_to_screen(point, W as f32, H as f32) else {
        panic!("{point} is behind the camera");
    };
    let (cx, cy) = (cx.round() as i32, cy.round() as i32);
    let mut sum = [0.0_f32; 3];
    let mut count = 0.0_f32;
    for dy in -half..=half {
        for dx in -half..=half {
            let x = (cx + dx).clamp(0, W as i32 - 1) as u32;
            let y = (cy + dy).clamp(0, H as i32 - 1) as u32;
            let i = ((y * W + x) * 4) as usize;
            for c in 0..3 {
                sum[c] += f32::from(rgba[i + c]);
            }
            count += 1.0;
        }
    }
    sum.map(|v| v / count)
}

#[test]
fn reflect_in_mirrors_defaults_true_and_mutates_across_node_types() {
    let mut scene = Scene::new();
    let m = scene.add_mesh(Mesh::new(
        BoxGeometry::new(1.0, 1.0, 1.0),
        StandardMaterial::default(),
    ));
    assert!(scene.meshes()[0].reflect_in_mirrors);
    scene
        .node_mut_by_id(m)
        .expect("live mesh")
        .set_reflect_in_mirrors(false);
    assert!(!scene.meshes()[0].reflect_in_mirrors);

    let inst = InstancedMesh::from_matrices(
        SphereGeometry::new(0.5, 12),
        StandardMaterial::default(),
        [Mat4::IDENTITY],
    )
    .with_reflect_in_mirrors(false);
    assert!(!inst.reflect_in_mirrors);
    let inst_id = scene.add_instanced_mesh(inst);
    assert!(
        !scene
            .instanced_mesh(inst_id)
            .expect("instanced")
            .reflect_in_mirrors
    );
    scene
        .node_mut_by_id(inst_id)
        .expect("live instanced")
        .set_reflect_in_mirrors(true);
    assert!(
        scene
            .instanced_mesh(inst_id)
            .expect("instanced")
            .reflect_in_mirrors
    );

    let refl = Reflector::new(4.0, 4.0).with_ripples(0.05, 6.0, 1.5);
    assert!((refl.ripple_strength - 0.05).abs() < 1e-6);
    assert!((refl.ripple_scale - 6.0).abs() < 1e-6);
    assert!((refl.ripple_speed - 1.5).abs() < 1e-6);

    let mat = StandardMaterial::default().with_translucency_amount(0.35);
    assert!(mat.is_translucent());
    assert!((mat.translucency - 0.35).abs() < 1e-6);
}

#[test]
fn reflect_in_mirrors_excludes_clutter_from_mirror_but_keeps_main_and_render_target_views() {
    let Ok(gpu) = GpuContext::headless() else {
        return;
    };
    let cam = PerspectiveCamera::new(0.75, W as f32 / H as f32, 0.1, 60.0)
        .look_at(Vec3::new(0.0, 2.2, 5.5), Vec3::new(0.0, 0.2, 0.0))
        .into_camera();
    let target_cam = PerspectiveCamera::new(0.6, 1.0, 0.1, 30.0)
        .look_at(Vec3::new(0.0, 1.0, 3.0), Vec3::new(0.0, 1.0, 0.0))
        .into_camera();

    let build = |reflect_clutter: bool| {
        let mut scene = Scene::new()
            .with_background(0x000000)
            .with_ambient_light(AmbientLight::new(0x000000, 0.0))
            .with_directional_light(DirectionalLight::new(Vec3::Y, 0.0).with_cast_shadow(false))
            .with_environment_intensity(0.0);
        scene.add_reflector(Reflector::new(8.0, 8.0));
        let red_glow = StandardMaterial::emissive([1.0, 0.05, 0.05], 2.0).with_rim(0.0);
        scene.add_mesh(
            Mesh::new(SphereGeometry::new(0.7, 24), red_glow)
                .with_xyz(0.0, 1.0, 0.0)
                .with_reflect_in_mirrors(reflect_clutter),
        );
        let rt = scene.add_render_target(RenderTarget::new(64, 64, target_cam));
        scene.add_mesh(
            Mesh::new(
                BoxGeometry::new(1.0, 1.0, 0.1),
                StandardMaterial::emissive([1.0, 1.0, 1.0], 1.0)
                    .with_rim(0.0)
                    .with_emissive_map(rt.texture()),
            )
            .with_xyz(2.1, 1.4, 0.0)
            .with_reflect_in_mirrors(false),
        );
        scene
    };

    let target = OffscreenTarget::new(&gpu.device, W, H, TargetFormats::default());
    let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());

    renderer.render(&gpu.device, &gpu.queue, &build(true), &cam, &target);
    let calls_reflected = renderer.stats().draw_calls;
    let img_reflected = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");

    renderer.render(&gpu.device, &gpu.queue, &build(false), &cam, &target);
    let calls_culled = renderer.stats().draw_calls;
    let img_culled = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");

    assert!(
        calls_culled < calls_reflected,
        "excluding clutter from mirror pass must cut draw calls: {calls_culled} vs {calls_reflected}"
    );
    // Main view still draws the glowing red sphere directly, and the RenderTarget screen still sees it.
    let direct = sample_patch(&img_culled, &cam, Vec3::new(0.0, 1.0, 0.0), 1);
    let rt_screen = sample_patch(&img_culled, &cam, Vec3::new(2.1, 1.4, 0.06), 1);
    assert!(
        direct[0] > 180.0,
        "direct sphere stayed visible: {direct:?}"
    );
    assert!(
        rt_screen[0] > 120.0,
        "non-mirror RenderTarget still captured the sphere: {rt_screen:?}"
    );
    // Mirror image of the sphere (at y = -1.0) disappears when reflect_in_mirrors = false.
    let mirror_on = sample_patch(&img_reflected, &cam, Vec3::new(0.0, -1.0, 0.0), 2);
    let mirror_off = sample_patch(&img_culled, &cam, Vec3::new(0.0, -1.0, 0.0), 2);
    assert!(
        mirror_on[0] > 150.0,
        "reflected when enabled: {mirror_on:?}"
    );
    assert!(
        mirror_off[0] < 20.0,
        "omitted from mirror when disabled: {mirror_off:?}"
    );
}

#[test]
fn reflector_ripples_leave_zero_strength_unchanged_and_animate_over_time() {
    let Ok(gpu) = GpuContext::headless() else {
        return;
    };
    let cam = PerspectiveCamera::new(0.7, W as f32 / H as f32, 0.1, 60.0)
        .look_at(Vec3::new(0.0, 2.0, 5.0), Vec3::new(0.0, -0.3, 0.0))
        .into_camera();

    let make_scene = |strength: f32, time: f32| {
        let mut scene = Scene::new()
            .with_background(0x020305)
            .with_ambient_light(AmbientLight::new(0x000000, 0.0))
            .with_directional_light(DirectionalLight::new(Vec3::Y, 0.0).with_cast_shadow(false))
            .with_environment_intensity(0.0);
        scene.time = time;
        scene.add_reflector(Reflector::new(8.0, 8.0).with_ripples(strength, 7.0, 2.5));
        scene.add_mesh(
            Mesh::new(
                BoxGeometry::new(0.45, 2.6, 0.45),
                StandardMaterial::emissive([1.0, 0.85, 0.2], 2.5).with_rim(0.0),
            )
            .with_xyz(0.0, 1.3, -0.5),
        );
        scene
    };

    let target = OffscreenTarget::new(&gpu.device, W, H, TargetFormats::default());
    let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());

    renderer.render(
        &gpu.device,
        &gpu.queue,
        &make_scene(0.0, 0.0),
        &cam,
        &target,
    );
    let flat_t0 = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");
    renderer.render(
        &gpu.device,
        &gpu.queue,
        &make_scene(0.0, 1.7),
        &cam,
        &target,
    );
    let flat_t1 = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");
    assert_eq!(
        flat_t0, flat_t1,
        "zero ripple strength must be static across time"
    );

    renderer.render(
        &gpu.device,
        &gpu.queue,
        &make_scene(0.045, 0.0),
        &cam,
        &target,
    );
    let rippled_t0 = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");
    renderer.render(
        &gpu.device,
        &gpu.queue,
        &make_scene(0.045, 0.85),
        &cam,
        &target,
    );
    let rippled_t1 = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");

    let diff_vs_flat: u64 = flat_t0
        .iter()
        .zip(&rippled_t0)
        .map(|(&a, &b)| u64::from(a.abs_diff(b)))
        .sum();
    let diff_over_time: u64 = rippled_t0
        .iter()
        .zip(&rippled_t1)
        .map(|(&a, &b)| u64::from(a.abs_diff(b)))
        .sum();
    assert!(
        diff_vs_flat > 500,
        "active ripples must distort the reflection: diff={diff_vs_flat}"
    );
    assert!(
        diff_over_time > 500,
        "ripples must animate with scene.time: diff={diff_over_time}"
    );
}

#[test]
fn shared_scene_uniforms_and_csm_blending_render_multi_geometry_and_bevel_overrides() {
    let Ok(gpu) = GpuContext::headless() else {
        return;
    };
    let cam = PerspectiveCamera::new(0.75, W as f32 / H as f32, 0.2, 80.0)
        .look_at(Vec3::new(0.0, 4.5, 9.0), Vec3::new(0.0, 0.5, -6.0))
        .into_camera();

    let mut scene = Scene::new()
        .with_background(0x10141c)
        .with_box_bevel(0.0)
        .with_directional_light(
            DirectionalLight::new(Vec3::new(-0.4, 0.85, 0.35), 1.6)
                .with_color_hex(0xfff4e0)
                .with_cascades(4)
                .with_csm_max_distance(40.0),
        );
    // Multiple distinct geometries sharing `SharedLitScene` @group(0) + tracked opaque draw state.
    scene.add_mesh(
        Mesh::new(
            PlaneGeometry::new(30.0, 60.0),
            StandardMaterial::new([0.75, 0.76, 0.78], 0.0, 0.55),
        )
        .with_xyz(0.0, 0.0, -12.0),
    );
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(1.4, 2.4, 1.4),
            StandardMaterial::new([0.8, 0.3, 0.25], 0.1, 0.4),
        )
        .with_xyz(-1.6, 1.2, -2.0),
    );
    scene.add_mesh(
        Mesh::new(
            SphereGeometry::new(0.9, 24),
            StandardMaterial::new([0.25, 0.65, 0.85], 0.2, 0.2),
        )
        .with_xyz(1.6, 0.9, -4.5),
    );
    scene.add_mesh(
        Mesh::new(
            TorusGeometry::new(0.8, 0.25, 16, 32),
            StandardMaterial::new([0.9, 0.8, 0.35], 0.85, 0.08),
        )
        .with_xyz(0.0, 1.1, -9.0),
    );
    scene.add_mesh(
        Mesh::new(
            CylinderGeometry::uniform(0.05, 6.0, 16),
            StandardMaterial::new([0.92, 0.94, 0.96], 0.95, 0.05),
        )
        .with_xyz(0.5, 3.0, -14.0),
    );

    let target = OffscreenTarget::new(&gpu.device, W, H, TargetFormats::default());
    let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
    renderer.render(&gpu.device, &gpu.queue, &scene, &cam, &target);
    let no_bevel = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");
    assert_eq!(renderer.stats().shadow_tiles, 4);

    // Enabling `box_bevel` switches only the box batch to its per-batch uniform override while
    // keeping non-box geometries on `SharedLitScene`.
    scene.box_bevel = 0.32;
    renderer.render(&gpu.device, &gpu.queue, &scene, &cam, &target);
    let with_bevel = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");

    let box_diff = {
        let a = sample_patch(&no_bevel, &cam, Vec3::new(-0.92, 2.35, -1.32), 2);
        let b = sample_patch(&with_bevel, &cam, Vec3::new(-0.92, 2.35, -1.32), 2);
        (a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs()
    };
    let sphere_diff = {
        let a = sample_patch(&no_bevel, &cam, Vec3::new(1.6, 0.9, -3.6), 1);
        let b = sample_patch(&with_bevel, &cam, Vec3::new(1.6, 0.9, -3.6), 1);
        (a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs()
    };
    assert!(
        box_diff > 1.5,
        "box bevel override must highlight box edges: diff={box_diff}"
    );
    assert!(
        sphere_diff < 0.5,
        "shared non-box batches must render identically: diff={sphere_diff}"
    );
}
