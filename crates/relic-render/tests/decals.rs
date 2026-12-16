//! GPU regression tests for screen-space projected [`relic_core::Decal`] volumes via
//! [`relic_render::DecalPass`] and [`relic_render::Renderer`].
//!
//! Verifies curved/angled surface projection, clean box-boundary clipping, visibility toggling,
//! and `1×` / `4×` MSAA + HDR `EffectComposer` parity. Skips cleanly when no GPU adapter exists.

use relic_core::glam::{Quat, Vec3};
use relic_core::{
    AmbientLight, BoxGeometry, Camera, Decal, DirectionalLight, Mesh, PerspectiveCamera, Scene,
    SphereGeometry, StandardMaterial, Texture2D,
};
use relic_render::{
    EffectComposer, GpuContext, OffscreenTarget, PostProcessConfig, Renderer, TargetFormats,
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

fn pixel(rgba: &[u8], width: u32, x: u32, y: u32) -> [u8; 4] {
    let idx = ((y * width + x) * 4) as usize;
    [rgba[idx], rgba[idx + 1], rgba[idx + 2], rgba[idx + 3]]
}

fn build_curved_surface_scene(with_decal: bool) -> Scene {
    let mut scene = Scene::new()
        .with_background(0x10141c)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.45))
        .with_directional_light(DirectionalLight::new(Vec3::new(0.2, 0.5, 0.85), 1.4));

    // Neutral light-gray sphere centered at origin (curved surface).
    scene.add_mesh(Mesh::new(
        SphereGeometry::new(1.5, 48),
        StandardMaterial::from_hex(0xc8ccd4).with_roughness(0.85),
    ));

    // Angled back wall behind the sphere (for checking box clipping outside [-0.5, 0.5]^3).
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(8.0, 5.0, 0.2),
            StandardMaterial::from_hex(0xb8bec8).with_roughness(0.9),
        )
        .with_xyz(0.0, 0.0, -2.5)
        .with_rotation(Quat::from_rotation_y(0.25)),
    );

    if with_decal {
        // Solid bright-red texture projected onto the front center of the sphere only.
        let red_tex = scene.add_texture(Texture2D::solid_rgba8([255, 24, 24, 255], true));
        scene.add_decal(
            Decal::new(red_tex)
                .with_xyz(0.0, 0.0, 1.35)
                .with_size(1.0, 1.0, 0.8)
                .with_opacity(0.95)
                .with_normal_fade(0.3),
        );
    }
    scene
}

fn test_camera(aspect: f32) -> Camera {
    PerspectiveCamera::new(0.65, aspect, 0.1, 40.0)
        .look_at(Vec3::new(0.0, 0.0, 5.2), Vec3::ZERO)
        .into()
}

fn assert_projected_decal_paints_and_clips(samples: u32) {
    let Some(gpu) = gpu() else { return };
    let (w, h) = (160, 120);
    let formats = TargetFormats {
        samples,
        ..TargetFormats::default()
    };
    let target = OffscreenTarget::new(&gpu.device, w, h, formats);
    let mut renderer = Renderer::new(&gpu.device, target.formats());
    let camera = test_camera(target.aspect());

    let base_scene = build_curved_surface_scene(false);
    renderer.render(&gpu.device, &gpu.queue, &base_scene, &camera, &target);
    let base_rgba = target
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("read base frame");

    let decal_scene = build_curved_surface_scene(true);
    renderer.render(&gpu.device, &gpu.queue, &decal_scene, &camera, &target);
    let decal_rgba = target
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("read decal frame");

    // Center of sphere (inside decal box) must turn distinctly red without z-fighting holes.
    let mut red_center_pixels = 0_usize;
    for dy in -6..=6_i32 {
        for dx in -6..=6_i32 {
            let p = pixel(
                &decal_rgba,
                w,
                (w as i32 / 2 + dx) as u32,
                (h as i32 / 2 + dy) as u32,
            );
            if p[0] > p[1].saturating_add(45) && p[0] > p[2].saturating_add(45) {
                red_center_pixels += 1;
            }
        }
    }
    assert!(
        red_center_pixels >= 150,
        "expected uniform projected red decal at sphere center ({samples}x MSAA), got {red_center_pixels}/169"
    );

    // Outer regions (wall & sphere silhouette outside the 1x1x0.8 box) must remain unstained.
    for (x, y) in [(16, 16), (w - 16, 16), (16, h - 16), (w - 16, h - 16)] {
        let b = pixel(&base_rgba, w, x, y);
        let d = pixel(&decal_rgba, w, x, y);
        for c in 0..3 {
            assert!(
                b[c].abs_diff(d[c]) <= 2,
                "decal leaked outside projection box at ({x},{y}) ({samples}x MSAA): base={b:?} decal={d:?}"
            );
        }
    }
}

#[test]
fn projected_decal_1x_msaa_paints_curved_surface_and_clips_outside_box() {
    assert_projected_decal_paints_and_clips(1);
}

#[test]
fn projected_decal_4x_msaa_paints_curved_surface_and_clips_outside_box() {
    assert_projected_decal_paints_and_clips(4);
}

#[test]
fn projected_decal_in_hdr_composer_and_visibility_toggle() {
    let Some(gpu) = gpu() else { return };
    let (w, h) = (160, 120);
    let target = OffscreenTarget::new_color_only(&gpu.device, w, h, TargetFormats::default().color);
    let mut composer =
        EffectComposer::with_config(&gpu.device, w, h, 4, PostProcessConfig::default());
    let mut renderer = Renderer::new(&gpu.device, composer.hdr_formats());
    let camera = test_camera(target.aspect());

    let mut scene = build_curved_surface_scene(true);
    let decal_node = scene.decals()[0].node;

    renderer.render_with_composer(
        &mut composer,
        &gpu.device,
        &gpu.queue,
        &scene,
        &camera,
        &target,
    );
    let visible_rgba = target
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("read HDR visible decal");
    let center_vis = pixel(&visible_rgba, w, w / 2, h / 2);
    assert!(
        center_vis[0] > center_vis[1].saturating_add(40)
            && center_vis[0] > center_vis[2].saturating_add(40),
        "expected red decal in HDR EffectComposer at center, got {center_vis:?}"
    );

    // Hide the decal via `NodeMut::set_visible(false)` and verify center returns to neutral gray.
    if let Some(mut node) = scene.node_mut_by_id(decal_node) {
        node.set_visible(false);
    }
    renderer.render_with_composer(
        &mut composer,
        &gpu.device,
        &gpu.queue,
        &scene,
        &camera,
        &target,
    );
    let hidden_rgba = target
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("read HDR hidden decal");
    let center_hid = pixel(&hidden_rgba, w, w / 2, h / 2);
    assert!(
        center_hid[0].abs_diff(center_hid[2]) <= 12,
        "hidden decal should leave neutral gray sphere, got {center_hid:?}"
    );
}
