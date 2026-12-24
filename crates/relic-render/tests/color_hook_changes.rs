//! GPU tests for what is kept from earlier frames when a scene changes the values of its
//! [`ColorHook`] or its clear colour: the history of TAA and cached reflections.
//!
//! Skips (passes) when no GPU adapter is available, e.g. on CI runners or in sandboxes.

mod taa_support;

use relic_core::glam::Vec3;
use relic_core::{
    Camera, ColorHookValues, Geometry, Mesh, PerspectiveCamera, Reflector, Scene, StandardMaterial,
    Water, WaterSurface,
};
use relic_render::{ColorHook, GpuContext, OffscreenTarget, Renderer, TargetFormats};
use taa_support::{H, Rig, W, camera, gpu, taa, wires};

const FILTER: &str = "fn color_hook(rgb: vec3<f32>, at: vec4<f32>) -> vec3<f32> {
    return rgb * color_hook_data.values[0].rgb;
}";

fn hook() -> Option<ColorHook> {
    Some(ColorHook::new(FILTER).expect("a valid hook"))
}

fn light(rgb: [f32; 3]) -> Option<ColorHookValues> {
    let [r, g, b] = rgb;
    Some(ColorHookValues::new([[r, g, b, 0.0]]))
}

#[test]
fn a_settled_taa_starts_again_for_other_values_but_only_with_a_hook() {
    let Some(gpu) = gpu() else { return };
    let (camera, config) = (camera(), taa());
    for hooked in [true, false] {
        let mut rig = Rig::new(&gpu, W, H, 1);
        if hooked {
            rig.renderer.set_color_hook(hook());
        }
        let mut scene = wires();
        scene.set_color_hook_values(light([1.0; 3]));
        let (before, _) = rig.converge(&scene, &camera, config);
        rig.render(&scene, &camera, config);
        assert!(!rig.composer.taa_settling(), "nothing changed");

        scene.set_color_hook_values(light([1.0, 0.0, 0.0]));
        rig.render(&scene, &camera, config);
        assert_eq!(rig.composer.taa_settling(), hooked, "other values");
        let (after, _) = rig.converge(&scene, &camera, config);
        let red = |rgb: &[f32; 3]| rgb[1] == 0.0 && rgb[2] == 0.0;
        assert_eq!(after.rgb.iter().all(red), hooked, "hooked: {hooked}");
        assert!(!before.rgb.iter().all(red), "it was not red before");

        scene.set_clear_color(Some([0.4, 0.1, 0.1]));
        rig.render(&scene, &camera, config);
        assert!(rig.composer.taa_settling(), "another clear colour");
    }
}

/// A tile above a mirror or water that keeps its reflection while the camera stands still.
fn reflected(add: impl FnOnce(&mut Scene)) -> (Scene, Camera) {
    let mut scene = Scene::new().with_background(0x203040);
    let paint = StandardMaterial::new([0.7, 0.3, 0.2], 0.0, 1.0);
    let tile = Mesh::new(Geometry::Box(Vec3::new(0.6, 0.6, 0.1)), paint);
    scene.add_mesh(tile.with_position(Vec3::Y));
    add(&mut scene);
    let camera = PerspectiveCamera::new(0.9, 1.0, 0.1, 30.0)
        .look_at(Vec3::new(0.0, 2.0, 4.0), Vec3::ZERO)
        .into_camera();
    (scene, camera)
}

fn check_cache(gpu: &GpuContext, what: &str, (mut scene, camera): (Scene, Camera)) {
    let formats = TargetFormats::default();
    let target = OffscreenTarget::new(&gpu.device, W, H, formats);
    for hooked in [true, false] {
        let mut renderer = Renderer::new(&gpu.device, formats);
        if hooked {
            renderer.set_color_hook(hook());
        }
        let mut kept = |scene: &Scene| {
            renderer.render(&gpu.device, &gpu.queue, scene, &camera, &target);
            renderer.stats().cached_reflections == 1
        };
        scene.set_color_hook_values(None);
        scene.set_clear_color(None);
        kept(&scene);
        assert!(kept(&scene), "{what}: nothing changed");
        for values in [light([1.0; 3]), light([1.0, 0.0, 0.0]), None] {
            scene.set_color_hook_values(values);
            assert_eq!(kept(&scene), !hooked, "{what}: other values");
            assert!(kept(&scene), "{what}: nothing changed since");
        }
        scene.set_clear_color(Some([0.4, 0.1, 0.1]));
        assert!(!kept(&scene), "{what}: another clear colour");
        assert!(kept(&scene), "{what}: nothing changed since");
    }
}

#[test]
fn a_kept_reflection_is_drawn_again_for_other_values_or_another_clear_colour() {
    let Some(gpu) = gpu() else { return };
    let mirror = reflected(|scene| {
        scene.add_reflector(Reflector::new(4.0, 4.0).with_cache_motion_threshold(0.05, 0.01));
    });
    check_cache(&gpu, "mirror", mirror);
    let water = reflected(|scene| {
        let surface = WaterSurface::lake()
            .with_planar_reflection(true)
            .with_cache_motion_threshold(0.05, 0.01);
        scene.add_water(Water::new(4.0, 4.0).with_surface(surface));
    });
    check_cache(&gpu, "water", water);
}
