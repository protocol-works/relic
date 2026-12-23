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

#[test]
fn weathering_decal_darkens_porous_surface_preserving_underlying_texture_contrast() {
    let Some(gpu) = gpu() else { return };
    let (w, h) = (160, 120);
    let target = OffscreenTarget::new(&gpu.device, w, h, TargetFormats::default());
    let mut renderer = Renderer::new(&gpu.device, target.formats());
    let camera = test_camera(target.aspect());

    let build = |with_weathering: bool| {
        let mut scene = Scene::new()
            .with_background(0x10141c)
            .with_ambient_light(AmbientLight::new(0xffffff, 0.55))
            .with_directional_light(DirectionalLight::new(Vec3::new(0.15, 0.35, 0.92), 1.3));

        // High-contrast 2-stripe wall texture (left half bright warm cream, right half cool slate)
        // so we can verify porosity darkening preserves the underlying albedo contrast.
        let mut wall_rgba = Vec::with_capacity(64 * 64 * 4);
        for _y in 0..64 {
            for x in 0..64 {
                if x < 32 {
                    wall_rgba.extend_from_slice(&[230, 210, 180, 255]);
                } else {
                    wall_rgba.extend_from_slice(&[110, 130, 165, 255]);
                }
            }
        }
        let wall_tex = scene.add_texture(Texture2D::from_rgba8(64, 64, wall_rgba));
        scene.add_mesh(
            Mesh::new(
                BoxGeometry::new(6.0, 4.0, 0.2),
                StandardMaterial::dielectric_hex(0xffffff, 0.88).with_albedo_map(wall_tex),
            )
            .with_xyz(0.0, 0.0, 0.0),
        );

        if with_weathering {
            let mask_tex = scene.add_texture(Texture2D::solid_rgba8([255, 255, 255, 255], true));
            let nrm_tex = scene.add_texture(Texture2D::solid_rgba8([160, 128, 240, 255], false));
            scene.add_decal(
                Decal::weathering(mask_tex)
                    .with_xyz(0.0, 0.0, 0.1)
                    .with_size(2.4, 1.8, 0.6)
                    .with_wetness(0.85)
                    .with_porosity(0.9)
                    .with_roughness(0.12)
                    .with_normal_map(nrm_tex)
                    .with_normal_scale(1.0),
            );
        }
        scene
    };

    let dry_scene = build(false);
    renderer.render(&gpu.device, &gpu.queue, &dry_scene, &camera, &target);
    let dry_rgba = target
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("read dry frame");

    let wet_scene = build(true);
    renderer.render(&gpu.device, &gpu.queue, &wet_scene, &camera, &target);
    let wet_rgba = target
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("read wet frame");

    let dry_left = pixel(&dry_rgba, w, w / 2 - 14, h / 2);
    let wet_left = pixel(&wet_rgba, w, w / 2 - 14, h / 2);
    let dry_right = pixel(&dry_rgba, w, w / 2 + 14, h / 2);
    let wet_right = pixel(&wet_rgba, w, w / 2 + 14, h / 2);

    // Porosity darkening lowers luminance on both halves of the underlying wall.
    assert!(
        wet_left[0] + 20 < dry_left[0],
        "expected porous darkening on left stripe: dry={dry_left:?} wet={wet_left:?}"
    );
    assert!(
        wet_right[2] + 15 < dry_right[2],
        "expected porous darkening on right stripe: dry={dry_right:?} wet={wet_right:?}"
    );

    // Underlying color contrast (warm cream on left vs cool blue-slate on right) is preserved!
    assert!(
        wet_left[0] > wet_left[2].saturating_add(10),
        "left weathered stripe should stay warm, got {wet_left:?}"
    );
    assert!(
        wet_right[2] > wet_right[0].saturating_add(8),
        "right weathered stripe should stay cool, got {wet_right:?}"
    );

    // Outside the decal box must remain untouched.
    let dry_corner = pixel(&dry_rgba, w, 10, 10);
    let wet_corner = pixel(&wet_rgba, w, 10, 10);
    for c in 0..3 {
        assert!(
            dry_corner[c].abs_diff(wet_corner[c]) <= 2,
            "weathering decal leaked outside box: dry={dry_corner:?} wet={wet_corner:?}"
        );
    }
}
