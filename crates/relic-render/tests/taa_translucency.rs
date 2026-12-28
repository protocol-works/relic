//! GPU tests of temporal anti-aliasing over what blends or flows: water along a course, with a clock
//! of its own and behind glass, water that keeps its history, and translucent instances drawn in order.
//!
//! None of these has motion vectors, so each frame is compared with one that has no history.
//! Skips (passes) when no GPU adapter is available, e.g. on CI runners or in sandboxes.

#![forbid(unsafe_code)]

mod taa_support;

use std::ops::Range;

use relic_core::glam::{Mat4, Quat, Vec2, Vec3};
use relic_core::{
    AmbientLight, BlendMode, BoxGeometry, Camera, DirectionalLight, InstancedMesh, Mesh, NodeId,
    PerspectiveCamera, Scene, StandardMaterial, Texture2D, Transform, Water, WaterCourse,
    WaterSection, WaterSurface, WaveLayer,
};
use relic_render::GpuContext;
use taa_support::*;

/// A lit wall of light and dark tiles, on which a trail shows.
fn wall() -> Scene {
    let mut scene = Scene::new()
        .with_background(0x101826)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.8))
        .with_directional_light(DirectionalLight::new(Vec3::new(0.2, 0.4, 1.0), 1.5));
    let tiles = scene.add_texture(Texture2D::checkerboard(64, 16, 0x203242, 0x9ab0c0));
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(8.0, 6.0, 0.1),
            StandardMaterial::from_hex(0xffffff)
                .with_roughness(0.9)
                .with_albedo_map(tiles),
        )
        .with_xyz(0.0, 0.0, -0.8),
    );
    scene
}

/// How far a running view of [`wall`] with one thing `add`ed to it is from the same frames drawn
/// without any history, on the pixels that the thing covers or has just left: the worst mean over
/// eight frames, each after `edit` moved the thing. The second number is how far the wall alone is
/// on the same pixels, which is what TAA smooths and no trail.
fn trail(
    gpu: &GpuContext,
    add: impl Fn(&mut Scene) -> NodeId,
    edit: impl Fn(&mut Scene, NodeId, u32),
) -> (f32, f32) {
    let cam = camera();
    let mut views = [wall(), wall()].map(|scene| {
        // Boxed: four of them are more than a test's stack holds in a debug build.
        let rig = || Box::new(Rig::new(gpu, W, H, 1));
        (Box::new(scene), rig(), rig())
    });
    let node = add(&mut views[0].0);
    for (scene, rig, _) in &mut views {
        rig.converge(scene, &cam, taa());
    }
    let mut covered = vec![false; (W * H) as usize];
    let (mut worst, mut noise) = (0.0_f32, 0.0_f32);
    for step in 1..=8 {
        edit(&mut views[0].0, node, step);
        // The wall alone must count as changed too, for TAA to treat both alike.
        views[1].0.time = step as f32;
        let [with, without] = views.each_mut().map(|(scene, rig, plain)| {
            let jittered = rig.composer.taa_jittered_camera(&cam);
            let shown = rig.render(scene, &cam, taa());
            assert!(rig.composer.taa_settling(), "step {step}: it moves");
            (shown, plain.render(scene, &jittered, bare()))
        });
        let now: Vec<bool> = std::iter::zip(&with.1.rgb, &without.1.rgb)
            .map(|(a, b)| (0..3).any(|c| (a[c] - b[c]).abs() > 0.01))
            .collect();
        let mean = |(shown, fresh): &(Frame, Frame)| {
            let (mut sum, mut count) = (0.0, 0.0);
            for i in 0..W * H {
                if now[i as usize] || covered[i as usize] {
                    sum += (shown.luma(i % W, i / W) - fresh.luma(i % W, i / W)).abs();
                    count += 1.0;
                }
            }
            assert!(count > 100.0, "step {step}: nothing in view");
            sum / count
        };
        if mean(&with) > worst {
            (worst, noise) = (mean(&with), mean(&without));
        }
        covered = now;
    }
    let (scene, rig, _) = &mut views[0];
    rig.converge(scene, &cam, taa());
    (worst, noise)
}

/// A curtain of water that falls down the wall: as a rectangle it would be a line seen from its edge.
fn waterfall(scene: &mut Scene) -> NodeId {
    let fall = WaterCourse::new((0..=12).map(|k| {
        let down = k as f32 / 12.0;
        WaterSection {
            middle: Vec3::new(0.0, 1.2 - 2.4 * down, 0.1 * down),
            right: Vec3::NEG_X * 1.4,
            along: 2.4 * down,
        }
    }));
    let surface = WaterSurface::stream(Vec2::Y * 2.0)
        .with_roughness(0.3)
        .with_distortion(2.0);
    scene.add_water(Water::along(fall).with_surface(surface))
}

#[test]
fn falling_water_leaves_no_trail_whatever_moves_it_and_behind_glass() {
    let Some(gpu) = gpu() else { return };
    let run_back = |s: &mut Scene, node, step: u32| {
        if let Some(water) = s.water_mut(node) {
            water.surface.clock = Some(9.0 - step as f32 * 0.21);
        }
    };
    let through_glass = |s: &mut Scene| {
        s.add_mesh(
            Mesh::new(
                BoxGeometry::new(1.4, 1.4, 0.1),
                StandardMaterial::refractive_glass(0xffffff, 1.1, 0.04),
            )
            .with_xyz(0.0, 0.0, 0.8),
        );
        let node = waterfall(s);
        if let Some(water) = s.water_mut(node) {
            water.surface.behind_glass = true;
        }
        node
    };
    let by_scene = trail(&gpu, waterfall, |s, _, step| s.time = step as f32 * 0.21);
    let by_clock = trail(&gpu, waterfall, run_back);
    let behind_glass = trail(&gpu, through_glass, run_back);
    eprintln!(
        "falling water: {by_scene:.4?}, by its own clock {by_clock:.4?}, behind glass {behind_glass:.4?}"
    );
    for (trail, _) in [by_scene, by_clock, behind_glass] {
        assert!(trail < 0.01, "the ripples of earlier frames show: {trail}");
    }
}

#[test]
fn moving_translucent_instances_leave_no_trail() {
    let Some(gpu) = gpu() else { return };
    for depth_write in [true, false] {
        let mut glass = StandardMaterial::from_hex(0xffa040).with_roughness(0.8);
        glass.opacity = 0.5;
        glass.blend_mode = BlendMode::Alpha;
        glass.depth_write = depth_write;
        let add = |scene: &mut Scene| {
            let at = [
                (0.0, 0.4, 0.3),
                (0.2, 0.1, -0.2),
                (-0.1, -0.3, 0.0),
                (0.3, -0.5, 0.5),
            ]
            .map(|(x, y, z)| Mat4::from_translation(Vec3::new(x, y, z)));
            scene.add_instanced_mesh(
                InstancedMesh::from_matrices(BoxGeometry::cube(0.5), glass, at)
                    .with_lod_level(4.0, BoxGeometry::cube(0.5)),
            )
        };
        let trail = trail(&gpu, add, |s, node, step| {
            if let Some(t) = s.transform_mut(node) {
                t.position.x = -1.0 + step as f32 * 0.22;
            }
        });
        eprintln!("translucent instances, depth write {depth_write}: {trail:.4?}");
        assert!(trail.0 < 0.015, "depth write {depth_write}: {}", trail.0);
    }
}

/// How much the pixels in `columns` and `rows` change from one frame to the next while `edit` moves
/// `scene`, and how far they are from the same frames drawn without any history, as means.
fn unrest(
    gpu: &GpuContext,
    mut scene: Scene,
    cam: &Camera,
    (columns, rows): (Range<u32>, Range<u32>),
    edit: impl Fn(&mut Scene, u32),
) -> (f32, f32) {
    let mut rig = Box::new(Rig::new(gpu, W, H, 1));
    let mut plain = Box::new(Rig::new(gpu, W, H, 1));
    rig.converge(&scene, cam, taa());
    let apart = |a: &Frame, b: &Frame| {
        let all = columns
            .clone()
            .flat_map(|x| rows.clone().map(move |y| (x, y)));
        let sum: f32 = all.map(|(x, y)| (a.luma(x, y) - b.luma(x, y)).abs()).sum();
        sum / (columns.len() * rows.len()) as f32
    };
    let (mut jumps, mut off) = (0.0, 0.0);
    let mut last: Option<Frame> = None;
    for step in 1..=24 {
        edit(&mut scene, step);
        let jittered = rig.composer.taa_jittered_camera(cam);
        let shown = rig.render(&scene, cam, taa());
        // What the edit itself starts anew has settled by then.
        if step > 8 {
            off += apart(&shown, &plain.render(&scene, &jittered, bare())) / 16.0;
            jumps += last.map_or(0.0, |last| apart(&shown, &last)) / 16.0;
        }
        last = Some(shown);
    }
    (jumps, off)
}

/// Rippling water under a bright and a dark sky: all of it glitters.
#[test]
fn water_keeps_as_much_of_its_history_as_it_is_told() {
    let Some(gpu) = gpu() else { return };
    let cam = PerspectiveCamera::new(0.7, W as f32 / H as f32, 0.1, 200.0)
        .look_at(Vec3::new(0.0, 1.2, 6.0), Vec3::new(0.0, 0.0, -6.0))
        .into_camera();
    let of = |reactivity: Option<f32>| {
        let mut scene = Scene::new()
            .with_background(0x101826)
            .with_directional_light(DirectionalLight::new(Vec3::new(0.0, 0.25, -1.0), 3.0));
        let mut surface = WaterSurface::lake()
            .with_layer(0, WaveLayer::new(Vec2::X, 0.5, 0.4))
            .with_layer(1, WaveLayer::new(Vec2::new(-0.4, 1.0), 0.3, 0.3));
        if let Some(reactivity) = reactivity {
            surface = surface.with_taa_reactivity(reactivity);
        }
        scene.add_water(Water::new(60.0, 60.0).with_surface(surface));
        let view = (0..W, H / 2..H);
        unrest(&gpu, scene, &cam, view, |s, step| {
            s.time = step as f32 / 60.0;
        })
    };
    let [steady, usual, lively] = [Some(0.0), None, Some(1.0)].map(of);
    eprintln!("water at 0: {steady:.4?}, as ever: {usual:.4?}, at 1: {lively:.4?}");
    assert!(lively.1 < 0.001, "every frame alone: {}", lively.1);
    assert!(
        steady.0 < 0.5 * lively.0,
        "steadier: {steady:?}, {lively:?}"
    );
    assert!(steady.0 < 0.7 * usual.0 && usual.0 < lively.0, "{usual:?}");
}

/// A fence before a wall, both far away, and water behind them that is further still.
#[test]
fn water_far_behind_something_leaves_its_history_alone() {
    let Some(gpu) = gpu() else { return };
    let cam = PerspectiveCamera::new(0.7, W as f32 / H as f32, 0.1, 400.0)
        .look_at(Vec3::ZERO, Vec3::NEG_Z)
        .into_camera();
    let of = |wet: bool| {
        let mut scene = Scene::new().with_background(0x808080);
        let paint = |hex| StandardMaterial::emissive_hex(hex, 0.6);
        let wall = BoxGeometry::new(60.0, 40.0, 0.5);
        scene.add_mesh(Mesh::new(wall, paint(0x101010)).with_xyz(0.0, 0.0, -60.0));
        for k in -20..=20 {
            let post = BoxGeometry::new(0.12, 30.0, 0.1);
            let x = k as f32 * 0.71;
            scene.add_mesh(Mesh::new(post, paint(0xffffff)).with_xyz(x, 0.0, -58.0));
        }
        if wet {
            let upright = Transform::from_xyz(0.0, 0.0, -90.0)
                .with_rotation(Quat::from_rotation_x(std::f32::consts::FRAC_PI_2));
            scene.add_water(Water::new(200.0, 200.0).with_transform(upright));
        }
        let middle = (W / 4..W / 4 * 3, H / 4..H / 4 * 3);
        unrest(&gpu, scene, &cam, middle, |s, step| {
            s.time = step as f32 / 60.0
        })
        .0
    };
    let [with, without] = [true, false].map(of);
    eprintln!("a far fence before water: {with:.4}, alone: {without:.4}");
    assert!(without > 0.001, "there is something to steady: {without}");
    assert!(with < 1.05 * without, "{with} against {without}");
}
