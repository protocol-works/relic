//! GPU tests for installing, replacing and removing a renderer's [`ColorHook`].
//!
//! Skips (passes) when no GPU adapter is available, e.g. on CI runners or in sandboxes.

use relic_core::glam::{Quat, Vec2, Vec3};
use relic_core::{
    AmbientLight, AtmosphereConfig, Camera, ColorHookValues, Decal, DirectionalLight,
    EnvironmentConfig, EnvironmentMap, Geometry, LineSegments, Mesh, PerspectiveCamera,
    PlaneGeometry, Points, PointsMaterial, RectAreaLight, Reflector, RibbonCurve, Scene,
    ShaderMaterial, Skeleton, SkinnedMesh, Sprite, StandardMaterial, Texture2D, Water, box_mesh,
};
use relic_render::{
    ColorHook, GpuContext, OffscreenTarget, PostProcessConfig, Renderer, TargetFormats,
    ViewportPool,
};

const SIZE: u32 = 96;

const IDENTITY: &str = "fn color_hook(rgb: vec3<f32>, at: vec4<f32>) -> vec3<f32> { return rgb; }";
/// Lets through what `values[0]` says, and nothing without values of its own.
const FILTER: &str = "fn color_hook(rgb: vec3<f32>, at: vec4<f32>) -> vec3<f32> {
    return rgb * color_hook_data.values[0].rgb;
}";

fn gpu() -> Option<GpuContext> {
    match GpuContext::headless() {
        Ok(gpu) => Some(gpu),
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            None
        }
    }
}

fn hook(wgsl: &str) -> Option<ColorHook> {
    Some(ColorHook::new(wgsl).expect("a valid hook"))
}

fn camera() -> Camera {
    PerspectiveCamera::new(0.9, 1.0, 0.1, 500.0)
        .look_at(Vec3::new(0.0, 2.5, 6.0), Vec3::new(0.0, 0.5, 0.0))
        .into_camera()
}

fn lines_only() -> Scene {
    let mut scene = Scene::new().with_background(0x000000);
    let segments: Vec<_> = (-20..=20)
        .map(|k| k as f32 * 0.1)
        .map(|x| [Vec3::new(x, -1.0, 0.0), Vec3::new(x, 2.0, 0.0)])
        .collect();
    scene.add_lines(LineSegments::new(&segments, [0.8, 0.6, 0.4, 1.0]));
    scene
}

/// One of everything that a renderer has a pass for.
fn everything() -> Scene {
    let red = StandardMaterial::new([0.7, 0.03, 0.02], 0.0, 0.5);
    let mut scene = Scene::new()
        .with_ambient_light(AmbientLight::new(0xffffff, 0.4))
        .with_directional_light(DirectionalLight::new(Vec3::new(1.0, 1.0, 0.4), 1.0))
        .with_atmosphere(AtmosphereConfig::golden_hour());
    let map = scene.add_texture(Texture2D::checkerboard(16, 4, 0xff4020, 0x20ff40));
    let at = |x: f32| Vec3::new(x, 0.4, 0.0);
    scene.add_mesh(Mesh::new(PlaneGeometry::new(8.0, 8.0), red.with_map(map)));
    scene.add_mesh(Mesh::new(Geometry::Box(Vec3::splat(0.5)), red).with_position(at(-2.0)));
    let mut glass = red;
    glass.transmission = 0.6;
    scene.add_mesh(Mesh::new(Geometry::Box(Vec3::splat(0.5)), glass).with_position(at(-1.2)));
    let slab = box_mesh(Vec3::splat(0.4));
    let count = slab.vertices.len();
    let skeleton = Skeleton::new(Vec::new(), Vec::new());
    let weights = vec![[1.0, 0.0, 0.0, 0.0]; count];
    scene.add_skinned_mesh(
        SkinnedMesh::new(slab, vec![[0; 4]; count], weights, skeleton, red)
            .with_frustum_culled(false),
    );
    let shader = ShaderMaterial::from_fragment(
        "@fragment fn fs_main(in: VertOut) -> @location(0) vec4<f32> {
            return vec4<f32>(0.2, 0.6, 0.3, 1.0);
        }",
    );
    scene.add_mesh(
        Mesh::from_shader(Geometry::Box(Vec3::splat(0.4)), shader).with_position(at(0.8)),
    );
    scene.add_points(Points::new(
        vec![at(1.4)],
        PointsMaterial::new([0.7, 0.3, 0.02], 0.4),
    ));
    scene.add_sprite(Sprite::new(Vec2::splat(0.4), [0.7, 0.3, 0.02, 1.0]).with_position(at(2.0)));
    let line = [[Vec3::new(-3.0, 1.5, 0.0), Vec3::new(3.0, 1.6, 0.0)]];
    scene.add_lines(LineSegments::new(&line, [0.7, 0.9, 0.2, 1.0]));
    #[cfg(feature = "wide-lines")]
    scene.add_lines(LineSegments::new(&line, [0.1, 0.9, 0.9, 1.0]).with_width_px(6.0));
    let ends = [-2.0, 0.0, 2.0].map(|x| Vec3::new(x, 1.9, 0.0));
    let [a, b, c] = ends;
    scene.add_ribbon(RibbonCurve::bezier(a, b, c, 0.2, [0.1, 0.4, 0.9], 1.0, 8));
    scene.add_decal(
        Decal::new(map)
            .with_xyz(0.0, 0.0, 1.5)
            .with_rotation(Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2))
            .with_size(1.0, 1.0, 0.5),
    );
    scene.add_reflector(Reflector::new(1.0, 1.0).with_position(Vec3::new(2.0, 0.1, 2.0)));
    scene.add_water(Water::new(1.5, 1.5).with_position(Vec3::new(-2.0, 0.1, 2.0)));
    #[cfg(feature = "terrain-clipmaps")]
    {
        let ground = std::sync::Arc::new(relic_core::HeightField::procedural(32, 7));
        scene.terrain = Some(
            relic_core::TerrainConfig::new(ground)
                .with_world_size(200.0)
                .with_max_height(1.0),
        );
    }
    #[cfg(feature = "grass-blades")]
    {
        scene.grass = Some(
            relic_core::GrassFieldConfig::new()
                .with_area_size([8.0, 8.0])
                .with_blade_count(2_000),
        );
    }
    #[cfg(feature = "dust-motes")]
    {
        scene.dust_motes = Some(relic_core::DustMotesConfig::new());
    }
    #[cfg(feature = "dynamic-gi")]
    {
        scene.dynamic_gi = Some(relic_core::DynamicGiConfig::new());
    }
    scene
}

/// Draws twice, so that what is ready only for a second frame is in the picture.
fn draw(gpu: &GpuContext, renderer: &mut Renderer, scene: &Scene) -> Vec<u8> {
    let target = OffscreenTarget::new(&gpu.device, SIZE, SIZE, renderer.formats());
    for _ in 0..2 {
        renderer.render(&gpu.device, &gpu.queue, scene, &camera(), &target);
    }
    target.read_rgba(&gpu.device, &gpu.queue).expect("readback")
}

fn most_difference(a: &[u8], b: &[u8]) -> u8 {
    a.iter()
        .zip(b)
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(0)
}

/// The sum of each colour channel.
fn sums(frame: &[u8]) -> [u64; 3] {
    [0, 1, 2].map(|c| frame.iter().skip(c).step_by(4).map(|v| u64::from(*v)).sum())
}

#[test]
fn a_hook_that_changes_nothing_shows_the_same_picture_wherever_it_is_installed() {
    let Some(gpu) = gpu() else { return };
    let plain_scene = everything();
    let scene = plain_scene
        .clone()
        .with_color_hook_values(ColorHookValues::EMPTY);

    let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
    let plain = draw(&gpu, &mut renderer, &plain_scene);
    assert!(sums(&plain).iter().all(|sum| *sum > 0));
    assert_eq!(
        draw(&gpu, &mut renderer, &scene),
        plain,
        "values without a hook"
    );

    // Into a renderer that has every pass, then another hook, then none.
    renderer.set_color_hook(hook(IDENTITY));
    let hooked = draw(&gpu, &mut renderer, &scene);
    assert!(most_difference(&hooked, &plain) <= 1, "installed");
    renderer.set_color_hook(hook(FILTER));
    let without_values = draw(&gpu, &mut renderer, &plain_scene);
    assert!(
        most_difference(&without_values, &plain) <= 1,
        "a hook without values"
    );
    renderer.set_color_hook(None);
    assert_eq!(draw(&gpu, &mut renderer, &scene), plain, "removed");

    // Before the first frame.
    let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
    renderer.set_color_hook(hook(IDENTITY));
    let hooked = draw(&gpu, &mut renderer, &scene);
    assert!(most_difference(&hooked, &plain) <= 1, "installed first");
}

/// The lookup tables and fallback textures behind area lights and image-based light are filled once
/// per renderer, and an installed hook must not lose them.
#[test]
fn the_first_frame_after_a_hook_has_its_area_lights_and_environment() {
    let Some(gpu) = gpu() else { return };
    let mut lit = Scene::new().with_color_hook_values(ColorHookValues::EMPTY);
    let gold = StandardMaterial::new([0.9, 0.6, 0.2], 0.8, 0.3);
    lit.add_mesh(Mesh::new(PlaneGeometry::new(8.0, 8.0), gold));
    lit.add_mesh(Mesh::new(Geometry::Box(Vec3::ONE), gold).with_position(Vec3::Y));
    lit.add_rect_area_light(RectAreaLight::new(
        Vec3::new(0.0, 3.0, 2.0),
        0xffffff,
        6.0,
        2.0,
        1.0,
    ));
    let sky = EnvironmentMap::sunset_sky(32, 16, Vec3::new(-0.4, 0.75, 0.5));
    let under_a_sky = lit.clone().with_environment(EnvironmentConfig::new(sky));

    let first_frame = |scene: &Scene, warm: bool, code: Option<ColorHook>| {
        let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
        if warm {
            let budget = relic_render::WarmBudget::unlimited();
            renderer.warm_scene(&gpu.device, &gpu.queue, scene, budget);
        }
        renderer.set_color_hook(code);
        let target = OffscreenTarget::new(&gpu.device, SIZE, SIZE, renderer.formats());
        renderer.render(&gpu.device, &gpu.queue, scene, &camera(), &target);
        target.read_rgba(&gpu.device, &gpu.queue).expect("readback")
    };
    for scene in [&lit, &under_a_sky] {
        for warm in [false, true] {
            let plain = first_frame(scene, warm, None);
            assert!(sums(&plain).iter().all(|sum| *sum > 0));
            let hooked = first_frame(scene, warm, hook(IDENTITY));
            assert!(most_difference(&hooked, &plain) <= 1, "warm: {warm}");
        }
    }
}

#[test]
fn a_renderer_draws_scenes_with_and_without_values_in_turn() {
    let Some(gpu) = gpu() else { return };
    let plain_scene = lines_only();
    let red = ColorHookValues::new([[1.0, 0.0, 0.0, 0.0]]);
    let red_scene = plain_scene.clone().with_color_hook_values(red);
    let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
    renderer.set_color_hook(hook(FILTER));
    for _ in 0..2 {
        let [r, g, b] = sums(&draw(&gpu, &mut renderer, &plain_scene));
        assert!(r > 0 && g > 0 && b > 0, "{r} {g} {b}");
        let [r, g, b] = sums(&draw(&gpu, &mut renderer, &red_scene));
        assert!(r > 0 && g == 0 && b == 0, "{r} {g} {b}");
    }
}

#[test]
fn a_hook_stays_until_another_one_comes() {
    let Some(gpu) = gpu() else { return };
    let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
    assert!(renderer.color_hook().is_none() && renderer.color_hook_binding().is_none());
    renderer.set_color_hook(hook(FILTER));
    assert_eq!(renderer.color_hook(), hook(FILTER).as_ref());
    assert!(renderer.color_hook_binding().is_some());
    renderer.set_color_hook(None);
    assert!(renderer.color_hook().is_none() && renderer.color_hook_binding().is_none());
}

#[test]
fn a_hook_reaches_every_slot_of_a_pool_and_survives_new_samples() {
    let Some(gpu) = gpu() else { return };
    let mut pool = ViewportPool::new();
    let installed = |pool: &mut ViewportPool, slot| {
        let viewport = pool.viewport_mut(&gpu.device, slot);
        viewport.renderer_mut().color_hook().cloned()
    };
    assert_eq!(installed(&mut pool, 0), None);
    pool.set_color_hook(hook(FILTER));
    assert_eq!(
        installed(&mut pool, 0),
        hook(FILTER),
        "a slot that was there"
    );
    assert_eq!(installed(&mut pool, 1), hook(FILTER), "a new slot");
    assert!(pool.set_samples(1));
    assert_eq!(installed(&mut pool, 0), hook(FILTER), "after new samples");
    pool.release_gpu();
    assert_eq!(installed(&mut pool, 0), hook(FILTER), "after a release");
    pool.set_color_hook(None);
    assert_eq!(installed(&mut pool, 0), None);
}

#[test]
fn the_clear_colour_replaces_the_background_behind_the_scene_and_no_hook_changes_it() {
    let Some(gpu) = gpu() else { return };
    let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
    let first = |frame: Vec<u8>| [frame[0], frame[1], frame[2]];
    let mut scene = Scene::new().with_background(0x000000);
    assert_eq!(first(draw(&gpu, &mut renderer, &scene)), [0, 0, 0]);
    scene.set_clear_color(Some([1.0, 0.0, 1.0]));
    assert_eq!(first(draw(&gpu, &mut renderer, &scene)), [255, 0, 255]);
    renderer.set_color_hook(hook(FILTER));
    scene.set_color_hook_values(Some(ColorHookValues::EMPTY));
    assert_eq!(first(draw(&gpu, &mut renderer, &scene)), [255, 0, 255]);
    scene.set_clear_color(None);
    assert_eq!(first(draw(&gpu, &mut renderer, &scene)), [0, 0, 0]);
}

/// The composer's stages take the hook of whichever renderer draws, in the middle of a run too.
#[test]
fn a_viewport_with_post_processing_takes_a_new_hook() {
    let Some(gpu) = gpu() else { return };
    let config = PostProcessConfig::new();
    let formats = TargetFormats::default();
    let mut viewport =
        relic_render::EmbeddedViewport::with_formats_and_post(&gpu.device, formats, Some(config));
    let scene = everything().with_color_hook_values(ColorHookValues::EMPTY);
    let mut shown = |code: Option<ColorHook>| {
        viewport.renderer_mut().set_color_hook(code);
        let budget = relic_render::WarmBudget::unlimited();
        viewport.warm_scene(&gpu.device, &gpu.queue, &scene, budget);
        for _ in 0..2 {
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            viewport.encode_frame(
                &gpu.device,
                &gpu.queue,
                &mut encoder,
                &scene,
                &camera(),
                SIZE,
                SIZE,
                formats.color,
            );
            gpu.queue.submit([encoder.finish()]);
        }
        let target = viewport.target().expect("a target");
        target.read_rgba(&gpu.device, &gpu.queue).expect("readback")
    };
    let plain = shown(None);
    assert!(most_difference(&shown(hook(IDENTITY)), &plain) <= 1);
    assert_eq!(shown(None), plain);
}

#[test]
fn a_mirror_shows_what_the_hook_makes_of_the_scene() {
    let Some(gpu) = gpu() else { return };
    // Lines that hang above the view of a camera that looks down at a mirror.
    let mut scene = Scene::new().with_background(0x000000);
    let segments: Vec<_> = (-20..=20)
        .map(|k| k as f32 * 0.05)
        .map(|x| [Vec3::new(x, 4.0, -1.0), Vec3::new(x, 4.0, 1.0)])
        .collect();
    scene.add_lines(LineSegments::new(&segments, [0.8, 0.6, 0.4, 1.0]));
    scene.add_reflector(Reflector::new(4.0, 4.0));
    let camera = PerspectiveCamera::new(0.9, 1.0, 0.1, 50.0)
        .look_at(Vec3::new(0.0, 2.0, 1.0), Vec3::ZERO)
        .into_camera();
    let shown = |scene: &Scene| {
        let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
        renderer.set_color_hook(hook(FILTER));
        let target = OffscreenTarget::new(&gpu.device, SIZE, SIZE, renderer.formats());
        renderer.render(&gpu.device, &gpu.queue, scene, &camera, &target);
        sums(&target.read_rgba(&gpu.device, &gpu.queue).expect("readback"))
    };
    let [r, g, b] = shown(&scene);
    assert!(r > 0 && g > 0 && b > 0, "{r} {g} {b}");
    scene.set_color_hook_values(Some(ColorHookValues::new([[1.0, 0.0, 0.0, 0.0]])));
    let [r, g, b] = shown(&scene);
    assert!(r > 0 && g == 0 && b == 0, "{r} {g} {b}");
}
