//! GPU tests for probe light on things with no normal: distance fog, sprites and point clouds
//! that opt in take the colour of the irradiance-volume probes around them.
//!
//! Skips (passes) when no GPU adapter is available, e.g. on CI runners or in sandboxes.

use relic_core::glam::{Vec2, Vec3};
use relic_core::{
    AmbientCube, AmbientLight, Camera, DirectionalLight, Fog, IrradianceVolume, Mesh,
    OrthographicCamera, PlaneGeometry, Points, PointsMaterial, Scene, Skeleton, SkinnedMesh,
    Sprite, StandardMaterial, box_mesh,
};
use relic_render::{GpuContext, OffscreenTarget, Renderer, TargetFormats};

const W: u32 = 128;
const H: u32 = 128;

const RED: [f32; 3] = [0.8, 0.0, 0.0];
const GREEN: [f32; 3] = [0.0, 0.8, 0.0];

const LEFT: Vec3 = Vec3::new(-0.8, 0.0, 0.0);
const RIGHT: Vec3 = Vec3::new(0.8, 0.0, 0.0);

fn gpu() -> Option<GpuContext> {
    match GpuContext::headless() {
        Ok(gpu) => Some(gpu),
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            None
        }
    }
}

/// Looks straight down at the `x, z` square from `-1` to `1`, from six units above it.
fn camera() -> Camera {
    OrthographicCamera::new(1.0, 1.0, 0.1, 25.0).look_at_with_up(
        Vec3::new(0.0, 6.0, 0.0),
        Vec3::ZERO,
        Vec3::NEG_Z,
    )
}

/// A scene with every built-in light and the analytic studio reflections switched off.
fn dark_scene() -> Scene {
    let mut scene = Scene::new()
        .with_background(0x000000)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.0))
        .with_directional_light(DirectionalLight::new(Vec3::Y, 0.0));
    scene.environment_intensity = 0.0;
    scene
}

/// White fog that has fully set in before it reaches the ground the camera looks at.
fn thick_fog() -> Fog {
    Fog::from_linear([1.0; 3], 0.0, 1.0)
}

/// Probes that are red at `x = -1` and green at `x = 1`.
fn red_to_green_volume() -> IrradianceVolume {
    IrradianceVolume::from_fn(
        Vec3::new(-1.0, 0.0, -1.0),
        Vec3::new(1.0, 1.0, 1.0),
        [2, 1, 1],
        |position| AmbientCube::uniform(if position.x < 0.0 { RED } else { GREEN }),
    )
}

fn black() -> StandardMaterial {
    StandardMaterial::new([0.0, 0.0, 0.0], 0.0, 1.0).with_rim(0.0)
}

struct Frame {
    rgba: Vec<u8>,
}

impl Frame {
    /// Color at the projection of the world point `point`.
    fn at(&self, camera: &Camera, point: Vec3) -> [f32; 3] {
        let [sx, sy] = camera
            .project_to_screen(point, W as f32, H as f32)
            .expect("point projects on screen");
        let i = (((sy as u32).min(H - 1) * W + (sx as u32).min(W - 1)) * 4) as usize;
        [
            f32::from(self.rgba[i]),
            f32::from(self.rgba[i + 1]),
            f32::from(self.rgba[i + 2]),
        ]
    }
}

fn render(gpu: &GpuContext, renderer: &mut Renderer, scene: &Scene, cam: &Camera) -> Frame {
    let target = OffscreenTarget::new(&gpu.device, W, H, TargetFormats::default());
    renderer.render(&gpu.device, &gpu.queue, scene, cam, &target);
    let rgba = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");
    Frame { rgba }
}

fn assert_mostly(p: [f32; 3], channel: usize, what: &str) {
    for c in 0..3 {
        if c != channel {
            assert!(
                p[channel] > p[c] + 60.0,
                "{what}: expected channel {channel} to dominate, got {p:?}"
            );
        }
    }
}

fn assert_white(p: [f32; 3], what: &str) {
    assert!(
        p.iter().all(|&c| c > 243.0),
        "{what}: expected white, got {p:?}"
    );
}

/// The frame encodes linear light as sRGB, so compare against the encoded CPU sample.
fn assert_matches_cpu(p: [f32; 3], linear: [f32; 3], what: &str) {
    for (got, want) in p.iter().zip(linear) {
        let encoded = if want <= 0.003_130_8 {
            want * 12.92
        } else {
            1.055 * want.powf(1.0 / 2.4) - 0.055
        };
        assert!(
            (got - encoded * 255.0).abs() < 6.0,
            "{what}: expected about {linear:?} (linear), got {p:?}"
        );
    }
}

/// Black ground under thick white fog: a skinned slab across the whole view with an instanced
/// tile above its left side, so both lit fragment shaders are covered.
fn fogged_ground(fog: Fog) -> Scene {
    let mut scene = dark_scene().with_fog(fog);
    scene.add_mesh(
        Mesh::new(PlaneGeometry::new(0.6, 0.6), black()).with_position(LEFT + Vec3::Y * 0.2),
    );
    let slab = box_mesh(Vec3::new(2.4, 0.1, 2.4));
    let vertex_count = slab.vertices.len();
    scene.add_skinned_mesh(SkinnedMesh::new(
        slab,
        vec![[0; 4]; vertex_count],
        vec![[1.0, 0.0, 0.0, 0.0]; vertex_count],
        Skeleton::new(Vec::new(), Vec::new()),
        black(),
    ));
    scene
}

#[test]
fn fog_takes_the_colour_of_the_probes_around_it_only_when_it_opts_in() {
    let Some(gpu) = gpu() else { return };
    let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
    let cam = camera();

    // Plain fog, with and without a volume: the fog colour everywhere.
    let mut plain = fogged_ground(thick_fog());
    let before = render(&gpu, &mut renderer, &plain, &cam);
    assert_white(before.at(&cam, LEFT), "plain fog over the mesh");
    assert_white(before.at(&cam, RIGHT), "plain fog over the skinned mesh");
    plain.irradiance_volume = Some(red_to_green_volume());
    let with_volume = render(&gpu, &mut renderer, &plain, &cam);
    assert_eq!(
        before.rgba, with_volume.rgba,
        "fog that did not opt in ignores the volume"
    );

    // Fog that opted in but has no volume to read is plain fog too.
    let mut tinted = fogged_ground(thick_fog().with_probe_light(true));
    let no_volume = render(&gpu, &mut renderer, &tinted, &cam);
    assert_eq!(
        before.rgba, no_volume.rgba,
        "opted-in fog without a volume is unchanged"
    );

    let volume = red_to_green_volume();
    tinted.irradiance_volume = Some(volume.clone());
    let frame = render(&gpu, &mut renderer, &tinted, &cam);
    assert_mostly(frame.at(&cam, LEFT), 0, "fog beside the red probe");
    assert_mostly(frame.at(&cam, RIGHT), 1, "fog beside the green probe");
    assert_matches_cpu(
        frame.at(&cam, LEFT),
        volume.sample_ambient(LEFT),
        "fog over the mesh",
    );
    assert_matches_cpu(
        frame.at(&cam, RIGHT),
        volume.sample_ambient(RIGHT),
        "fog over the skinned mesh",
    );

    // The volume's intensity scales the fog's light as it does a mesh's.
    tinted.irradiance_volume = Some(volume.clone().with_intensity(0.5));
    let dimmed = render(&gpu, &mut renderer, &tinted, &cam);
    assert_matches_cpu(
        dimmed.at(&cam, LEFT),
        volume.with_intensity(0.5).sample_ambient(LEFT),
        "fog under a dimmed volume",
    );
}

fn sprite(position: Vec3, probe_light: bool) -> Sprite {
    Sprite::new(Vec2::splat(0.4), [1.0; 4])
        .with_position(position)
        .with_probe_light(probe_light)
}

fn points(position: Vec3, probe_light: bool) -> Points {
    let material = PointsMaterial::new([1.0; 3], 0.4).with_probe_light(probe_light);
    Points::new(vec![position], material)
}

#[test]
fn a_sprite_and_a_point_take_the_colour_of_the_probes_around_them() {
    let Some(gpu) = gpu() else { return };
    let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
    let cam = camera();
    let near = Vec3::new(0.0, 0.0, 0.5);
    let far = Vec3::new(0.0, 0.0, -0.5);

    // A lit sprite on the left, a lit point on the right, and one of each that did not opt in.
    let mut scene = dark_scene();
    let moving = scene.add_sprite(sprite(LEFT, true));
    scene.add_points(points(RIGHT, true));
    scene.add_sprite(sprite(near, false));
    scene.add_points(points(far, false));

    // With no volume all four are drawn in their own colour.
    let unlit = render(&gpu, &mut renderer, &scene, &cam);
    for (what, at) in [
        ("sprite", LEFT),
        ("point", RIGHT),
        ("plain sprite", near),
        ("plain point", far),
    ] {
        assert_white(unlit.at(&cam, at), what);
    }

    let volume = red_to_green_volume();
    scene.irradiance_volume = Some(volume.clone());
    let lit = render(&gpu, &mut renderer, &scene, &cam);
    assert_mostly(lit.at(&cam, LEFT), 0, "sprite beside the red probe");
    assert_mostly(lit.at(&cam, RIGHT), 1, "point beside the green probe");
    assert_matches_cpu(lit.at(&cam, LEFT), volume.sample_ambient(LEFT), "sprite");
    assert_matches_cpu(lit.at(&cam, RIGHT), volume.sample_ambient(RIGHT), "point");
    assert_white(lit.at(&cam, near), "sprite that did not opt in");
    assert_white(lit.at(&cam, far), "point that did not opt in");

    // The sprite follows the probes as it moves.
    if let Some(mut node) = scene.node_mut_by_id(moving) {
        node.set_position(Vec3::new(0.8, 0.0, 0.6));
    }
    let moved = render(&gpu, &mut renderer, &scene, &cam);
    assert_mostly(
        moved.at(&cam, Vec3::new(0.8, 0.0, 0.6)),
        1,
        "sprite moved beside the green probe",
    );

    // Taking the volume away again restores the first frame, apart from the moved sprite.
    scene.irradiance_volume = None;
    let restored = render(&gpu, &mut renderer, &scene, &cam);
    assert_white(
        restored.at(&cam, RIGHT),
        "point after the volume is removed",
    );
}

#[test]
fn sprites_and_points_that_do_not_opt_in_are_drawn_the_same_with_and_without_a_volume() {
    let Some(gpu) = gpu() else { return };
    let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
    let cam = camera();
    // Half-set fog, so both the billboard's own colour and the fog colour reach the frame.
    let mut scene = dark_scene().with_fog(Fog::from_linear([0.2, 0.3, 0.9], 0.0, 12.0));
    scene.add_sprite(sprite(LEFT, false));
    scene.add_points(points(RIGHT, false));

    let before = render(&gpu, &mut renderer, &scene, &cam);
    assert!(before.at(&cam, LEFT)[0] > 100.0, "the sprite is drawn");
    scene.irradiance_volume = Some(red_to_green_volume());
    let after = render(&gpu, &mut renderer, &scene, &cam);
    assert_eq!(before.rgba, after.rgba);
}

#[test]
fn fog_over_sprites_and_points_takes_the_probe_light_too() {
    let Some(gpu) = gpu() else { return };
    let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
    let cam = camera();
    let volume = red_to_green_volume();
    let mut scene = dark_scene()
        .with_fog(thick_fog().with_probe_light(true))
        .with_irradiance_volume(volume.clone());
    // Neither billboard is lit by the probes itself: only the fog over it is.
    scene.add_sprite(sprite(LEFT, false));
    scene.add_points(points(RIGHT, false));

    let frame = render(&gpu, &mut renderer, &scene, &cam);
    assert_matches_cpu(
        frame.at(&cam, LEFT),
        volume.sample_ambient(LEFT),
        "fog over the sprite",
    );
    assert_matches_cpu(
        frame.at(&cam, RIGHT),
        volume.sample_ambient(RIGHT),
        "fog over the point",
    );
}
