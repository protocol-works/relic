//! Metal / headless wgpu verification for opt-in `--features dynamic-bounce`: verifies that
//! 1-bounce Virtual Point Lights illuminate indirect receiver surfaces in real time with the
//! hit surface's linear color (red wall vs teal wall) and zero illumination when disabled.

#![cfg(feature = "dynamic-bounce")]

use relic_core::glam::Vec3;
use relic_core::{
    AmbientLight, BoxGeometry, DirectionalLight, DynamicBounceConfig, DynamicBounceSolver, Mesh,
    PerspectiveCamera, Scene, SpotLight, StandardMaterial,
};
use relic_render::{GpuContext, OffscreenTarget, Renderer, TargetFormats};

/// Builds a pitch-black corridor where a spotlight shines ONLY onto the left wall (`x = -3.0`),
/// while the camera looks straight at a pure-white receiver wall on the right (`x = +3.0`) that
/// lies 180° behind the spotlight cone and receives zero direct light.
fn build_indirect_bounce_test_scene(wall_color_linear: [f32; 3]) -> Scene {
    let mut scene = Scene::new()
        .with_background(0x000000)
        .with_ambient_light(AmbientLight::new(0x000000, 0.0))
        .with_directional_light(DirectionalLight::new(Vec3::Y, 0.0))
        .with_environment_intensity(0.0)
        .with_studio_fill_intensity(0.0);

    // Colored reflector wall on the left (x = -3.0, inner face at x = -2.8).
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(0.4, 8.0, 8.0),
            StandardMaterial::dielectric(wall_color_linear, 0.65).with_rim(0.0),
        )
        .with_xyz(-3.0, 0.0, 0.0),
    );

    // White indirect-only receiver wall on the right (x = +3.0, inner face at x = +2.8).
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(0.4, 8.0, 8.0),
            StandardMaterial::dielectric([0.95, 0.95, 0.95], 0.75).with_rim(0.0),
        )
        .with_xyz(3.0, 0.0, 0.0),
    );

    // Spotlight at origin aimed strictly -X onto the colored left wall.
    scene.add_spot_light(
        SpotLight::look_at(
            Vec3::ZERO,
            Vec3::new(-3.0, 0.0, 0.0),
            0xffffff,
            240.0,
            16.0,
            0.45,
        )
        .with_cast_shadow(true),
    );
    scene
}

fn mean_center_rgb(rgba: &[u8], width: u32, height: u32) -> [f32; 3] {
    let mut sum = [0.0_f64; 3];
    let mut count = 0_u64;
    let x0 = width / 3;
    let x1 = (width * 2) / 3;
    let y0 = height / 3;
    let y1 = (height * 2) / 3;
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

#[test]
fn dynamic_bounce_illuminates_indirect_receiver_with_hit_wall_tint_and_renderer_helper_matches() {
    let Ok(gpu) = GpuContext::headless() else {
        return;
    };
    let (w, h) = (128_u32, 128_u32);
    let target = OffscreenTarget::new(&gpu.device, w, h, TargetFormats::default());
    let mut renderer = Renderer::new(&gpu.device, target.formats());
    // Camera at origin looking +X directly at the unlit white right wall.
    let camera = PerspectiveCamera::new(0.8, 1.0, 0.1, 40.0).look_at(Vec3::ZERO, Vec3::X * 3.0);

    // 1. Without dynamic bounce, the right wall receives zero direct, ambient, or studio light.
    let mut red_scene = build_indirect_bounce_test_scene([0.90, 0.06, 0.03]);
    renderer.render(&gpu.device, &gpu.queue, &red_scene, &camera, &target);
    let off_rgb = mean_center_rgb(
        &target.read_rgba(&gpu.device, &gpu.queue).expect("readback"),
        w,
        h,
    );
    assert!(
        off_rgb[0] < 2.0 && off_rgb[1] < 2.0 && off_rgb[2] < 2.0,
        "without dynamic bounce, opposite wall must be dark: {off_rgb:?}"
    );

    // 2. With dynamic bounce on the red wall (`Scene::step_dynamic_bounce`), opposite white wall
    //    lights up unmistakably red!
    let cfg = DynamicBounceConfig::new()
        .with_bounce_strength(2.0)
        .with_bounce_range(14.0);
    let mut solver = DynamicBounceSolver::with_config(cfg);
    let samples = red_scene.step_dynamic_bounce(&mut solver, 0.0);
    assert_eq!(samples.len(), 1);
    renderer.render(&gpu.device, &gpu.queue, &red_scene, &camera, &target);
    let red_bounce_rgb = mean_center_rgb(
        &target.read_rgba(&gpu.device, &gpu.queue).expect("readback"),
        w,
        h,
    );
    assert!(
        red_bounce_rgb[0] > 40.0 && red_bounce_rgb[0] > red_bounce_rgb[2] * 2.5,
        "red wall bounce must bathe opposite white wall in red indirect light: {red_bounce_rgb:?}"
    );

    // 3. `Renderer::step_dynamic_bounce` against an immutable `Scene` (teal left wall) produces
    //    unmistakable teal-cyan indirect illumination on the opposite white wall!
    let teal_scene = build_indirect_bounce_test_scene([0.03, 0.72, 0.78]);
    let mut renderer_solver = DynamicBounceSolver::with_config(cfg);
    let t_samples = renderer.step_dynamic_bounce(&mut renderer_solver, &teal_scene, 0.0);
    assert_eq!(t_samples.len(), 1);
    renderer.render(&gpu.device, &gpu.queue, &teal_scene, &camera, &target);
    let teal_bounce_rgb = mean_center_rgb(
        &target.read_rgba(&gpu.device, &gpu.queue).expect("readback"),
        w,
        h,
    );
    assert!(
        teal_bounce_rgb[2] > 40.0
            && teal_bounce_rgb[1] > 35.0
            && teal_bounce_rgb[2] > teal_bounce_rgb[0] * 2.2,
        "teal wall bounce via Renderer helper must bathe opposite white wall in teal light: {teal_bounce_rgb:?}"
    );
}
