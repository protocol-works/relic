#![cfg(feature = "xr")]

//! GPU tests for the uniform block of a [`ColorHook`] when each eye has a pass of its own.
//!
//! Skips (passes) when no GPU adapter is available, e.g. on CI runners or in sandboxes.

use relic_core::glam::{Quat, Vec3};
use relic_core::{
    ColorHookValues, Geometry, LineSegments, Mesh, RibbonCurve, Scene, ShaderMaterial, XrPose,
    XrStereoViews,
};
use relic_render::{
    ColorHook, EffectComposer, GpuContext, OffscreenTarget, PostProcessConfig, Renderer,
    StereoComposer, StereoOffscreenTargets, TargetFormats,
};

const SIZE: u32 = 96;

/// Red for an eye left of the middle, green for one right of it.
const BY_EYE: &str = "fn color_hook(rgb: vec3<f32>, at: vec4<f32>) -> vec3<f32> {
    return rgb * select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0),
        color_hook_data.eye.x < 0.0);
}";

fn lines() -> Scene {
    let mut scene = Scene::new()
        .with_background(0x000000)
        .with_color_hook_values(ColorHookValues::EMPTY);
    let segments: Vec<_> = (-20..=20)
        .map(|k| k as f32 * 0.1)
        .map(|x| [Vec3::new(x, -1.0, -3.0), Vec3::new(x, 1.0, -3.0)])
        .collect();
    scene.add_lines(LineSegments::new(&segments, [0.8, 0.8, 0.8, 1.0]));
    scene
}

/// The sums of red and green.
fn red_and_green(gpu: &GpuContext, target: &OffscreenTarget) -> [u64; 2] {
    let frame = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");
    [0, 1].map(|c| frame.iter().skip(c).step_by(4).map(|v| u64::from(*v)).sum())
}

#[test]
fn each_eye_reads_its_own_position() {
    let gpu = match GpuContext::headless() {
        Ok(gpu) => gpu,
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            return;
        }
    };
    let (device, queue) = (&gpu.device, &gpu.queue);
    let head = XrPose::new(Vec3::ZERO, Quat::IDENTITY);
    let views = XrStereoViews::from_head_pose_asymmetric(head, 0.08, 0.95, 1.0, 0.0)
        .with_clip_planes(0.05, 60.0);
    // A ribbon makes the right eye prepare the scene itself instead of taking over the left's.
    let mut with_ribbon = lines();
    let [a, b, c] = [-1.0, 0.0, 1.0].map(|x| Vec3::new(x, 0.0, -2.5));
    with_ribbon.add_ribbon(RibbonCurve::bezier(a, b, c, 0.2, [0.8; 3], 1.0, 8));

    let formats = TargetFormats::single_sample();
    let config = PostProcessConfig::new();
    // So does a custom shader, which is recoloured by a wrapper of its own.
    let mut with_shader = Scene::new()
        .with_background(0x000000)
        .with_color_hook_values(ColorHookValues::EMPTY);
    let shader = ShaderMaterial::from_fragment(
        "@fragment fn fs_main(in: VertOut) -> @location(0) vec4<f32> { return vec4<f32>(0.8); }",
    );
    let tile = Mesh::from_shader(Geometry::Box(Vec3::ONE), shader);
    with_shader.add_mesh(tile.with_position(Vec3::NEG_Z * 3.0));
    for (scene, name) in [
        (lines(), "lines"),
        (with_ribbon, "ribbon"),
        (with_shader, "custom shader"),
    ] {
        for path in ["plain", "one composer", "two composers"] {
            let mut renderer = Renderer::new(device, formats);
            renderer.set_color_hook(Some(ColorHook::new(BY_EYE).expect("a valid hook")));
            let targets = StereoOffscreenTargets::new(device, SIZE, SIZE, formats);
            match path {
                "plain" => renderer.render_stereo(device, queue, &scene, &views, &targets),
                "one composer" => {
                    let mut composer = EffectComposer::with_config(device, SIZE, SIZE, 1, config);
                    renderer.render_stereo_with_composer(
                        &mut composer,
                        device,
                        queue,
                        &scene,
                        &views,
                        &targets,
                    );
                }
                _ => {
                    let mut composers = StereoComposer::with_config(device, SIZE, SIZE, 1, config);
                    let mut encoder = device.create_command_encoder(&Default::default());
                    renderer.encode_stereo_with_stereo_composer(
                        &mut composers,
                        device,
                        queue,
                        &mut encoder,
                        &scene,
                        &views,
                        &targets,
                    );
                    queue.submit([encoder.finish()]);
                }
            }
            // Tone mapping mixes the channels a little.
            let [red, green] = red_and_green(&gpu, &targets.left);
            assert!(red > 2 * green, "{name}, {path}, left: {red} {green}");
            let [red, green] = red_and_green(&gpu, &targets.right);
            assert!(green > 2 * red, "{name}, {path}, right: {red} {green}");
        }
    }
}
