//! GPU tests for probe light outside the lit mesh shaders: distance fog over every kind of
//! drawable, sprites, point clouds and compute particles that opt in take the colour of the
//! irradiance-volume probes around them, and custom shaders can read the probes.
//!
//! Skips (passes) when no GPU adapter is available, e.g. on CI runners or in sandboxes.

use relic_core::glam::{Vec2, Vec3};
use relic_core::{
    AmbientCube, AmbientLight, Camera, DirectionalLight, Fog, IrradianceVolume, LineSegments, Mesh,
    OrthographicCamera, PlaneGeometry, Points, PointsMaterial, Reflector, Scene, ShaderMaterial,
    Skeleton, SkinnedMesh, Sprite, StandardMaterial, box_mesh,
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

/// A band of black lines along `z`, close enough together to cover the pixel over `centre`.
fn line_band(centre: Vec3) -> LineSegments {
    let segments: Vec<[Vec3; 2]> = (-6..=6)
        .map(|k| {
            let x = centre.x + k as f32 / 128.0;
            [Vec3::new(x, 0.0, -0.3), Vec3::new(x, 0.0, 0.3)]
        })
        .collect();
    LineSegments::new(&segments, [0.0, 0.0, 0.0, 1.0])
}

/// Black lines on the left and a mirror on the right, both under `fog`.
fn fogged_lines_and_mirror(fog: Fog) -> Scene {
    let mut scene = dark_scene().with_fog(fog);
    scene.add_lines(line_band(LEFT));
    scene.add_reflector(Reflector::new(0.6, 0.6).with_position(RIGHT));
    scene
}

#[test]
fn fog_over_lines_and_mirrors_takes_the_probe_light_only_when_it_opts_in() {
    let Some(gpu) = gpu() else { return };
    let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
    let cam = camera();

    let mut plain = fogged_lines_and_mirror(thick_fog());
    let before = render(&gpu, &mut renderer, &plain, &cam);
    assert_white(before.at(&cam, LEFT), "plain fog over the lines");
    assert_white(before.at(&cam, RIGHT), "plain fog over the mirror");
    plain.irradiance_volume = Some(red_to_green_volume());
    let with_volume = render(&gpu, &mut renderer, &plain, &cam);
    assert_eq!(
        before.rgba, with_volume.rgba,
        "fog that did not opt in ignores the volume"
    );

    let mut tinted = fogged_lines_and_mirror(thick_fog().with_probe_light(true));
    let no_volume = render(&gpu, &mut renderer, &tinted, &cam);
    assert_eq!(
        before.rgba, no_volume.rgba,
        "opted-in fog without a volume is unchanged"
    );

    let volume = red_to_green_volume();
    tinted.irradiance_volume = Some(volume.clone());
    let frame = render(&gpu, &mut renderer, &tinted, &cam);
    assert_matches_cpu(
        frame.at(&cam, LEFT),
        volume.sample_ambient(LEFT),
        "fog over the lines",
    );
    assert_matches_cpu(
        frame.at(&cam, RIGHT),
        volume.sample_ambient(RIGHT),
        "fog over the mirror",
    );
}

/// A ground slab drawn by the fragment-only custom shader `body`.
fn custom_ground(scene: &mut Scene, body: &str) {
    let wgsl = format!(
        "@fragment fn fs_main(in: VertOut) -> @location(0) vec4<f32> {{ return vec4<f32>({body}, 1.0); }}"
    );
    scene.add_mesh(Mesh::from_shader(
        box_mesh(Vec3::new(2.4, 0.1, 2.4)).into(),
        ShaderMaterial::from_fragment(wgsl),
    ));
}

#[test]
fn a_custom_shader_reads_the_fog_colour_and_the_probes_through_the_prelude() {
    let Some(gpu) = gpu() else { return };
    let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
    let cam = camera();
    let volume = red_to_green_volume();
    // The top of the slab, which is what the camera sees.
    let (left, right) = (LEFT + Vec3::Y * 0.05, RIGHT + Vec3::Y * 0.05);

    // `relic_fog_color` is the plain fog colour until the fog opts in and there is a volume.
    let mut fogged = dark_scene().with_fog(thick_fog());
    custom_ground(&mut fogged, "relic_fog_color(in.world_pos)");
    let plain = render(&gpu, &mut renderer, &fogged, &cam);
    assert_white(plain.at(&cam, left), "plain fog colour");
    fogged.irradiance_volume = Some(volume.clone());
    let ignored = render(&gpu, &mut renderer, &fogged, &cam);
    assert_eq!(plain.rgba, ignored.rgba, "fog that did not opt in");
    fogged.fog = Some(thick_fog().with_probe_light(true));
    let tinted = render(&gpu, &mut renderer, &fogged, &cam);
    assert_matches_cpu(
        tinted.at(&cam, left),
        volume.sample_ambient(left),
        "fog colour beside the red probe",
    );
    assert_matches_cpu(
        tinted.at(&cam, right),
        volume.sample_ambient(right),
        "fog colour beside the green probe",
    );

    // The probe helpers return the light a mesh would take there, and none without a volume.
    for (body, expect) in [
        (
            "relic_probe_light(in.world_pos, in.world_normal)",
            [volume.sample(left, Vec3::Y), volume.sample(right, Vec3::Y)],
        ),
        (
            "relic_probe_ambient(in.world_pos)",
            [volume.sample_ambient(left), volume.sample_ambient(right)],
        ),
    ] {
        let mut scene = dark_scene();
        custom_ground(&mut scene, body);
        let dark = render(&gpu, &mut renderer, &scene, &cam);
        assert_matches_cpu(dark.at(&cam, left), [0.0; 3], "no volume");
        scene.irradiance_volume = Some(volume.clone());
        let lit = render(&gpu, &mut renderer, &scene, &cam);
        assert_matches_cpu(lit.at(&cam, left), expect[0], body);
        assert_matches_cpu(lit.at(&cam, right), expect[1], body);
    }
}

#[cfg(feature = "compute")]
mod gpu_particles {
    use relic_render::{GpuParticleParams, GpuParticleSystem};

    use super::*;

    /// Draws `particles` alone on black, from above.
    fn draw(gpu: &GpuContext, particles: &GpuParticleSystem) -> Vec<u8> {
        let target = OffscreenTarget::new(&gpu.device, W, H, TargetFormats::default());
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = target.begin(&mut encoder, wgpu::Color::BLACK);
            particles.draw(&gpu.queue, &mut pass, &camera());
        }
        gpu.queue.submit([encoder.finish()]);
        target.read_rgba(&gpu.device, &gpu.queue).expect("readback")
    }

    /// Sum of each colour channel over the frame.
    fn channel_sums(rgba: &[u8]) -> [u64; 3] {
        let mut sums = [0_u64; 3];
        for px in rgba.as_chunks::<4>().0 {
            for (sum, &value) in sums.iter_mut().zip(px) {
                *sum += u64::from(value);
            }
        }
        sums
    }

    #[test]
    fn gpu_particles_take_the_probe_light_only_when_they_opt_in() {
        let Ok(gpu) = GpuContext::headless_compute() else {
            eprintln!("skipping GPU test: no compute-capable adapter");
            return;
        };
        let params = GpuParticleParams::new()
            .with_emitter(Vec3::new(0.0, 0.5, 0.0), 0.7)
            .with_point_size(0.04);
        let Some(mut particles) =
            GpuParticleSystem::try_new(&gpu.device, TargetFormats::default(), 4096, params)
        else {
            return;
        };
        let red = IrradianceVolume::from_fn(Vec3::splat(-1.0), Vec3::splat(1.0), [2, 2, 2], |_| {
            AmbientCube::uniform(RED)
        });

        let plain = draw(&gpu, &particles);
        let [_, green, blue] = channel_sums(&plain);
        assert!(green > 0 && blue > 0, "particles have their own colours");

        // A volume changes nothing until the particles opt in, and neither does opting in
        // without a volume.
        particles.set_irradiance_volume(&gpu.queue, Some(&red));
        assert_eq!(plain, draw(&gpu, &particles), "did not opt in");
        particles.set_irradiance_volume(&gpu.queue, None);
        particles.params_mut().probe_light = true;
        assert_eq!(plain, draw(&gpu, &particles), "opted in without a volume");

        particles.set_irradiance_volume(&gpu.queue, Some(&red));
        let [red_sum, green, blue] = channel_sums(&draw(&gpu, &particles));
        assert!(red_sum > 0, "particles are lit by the red probes");
        assert_eq!([green, blue], [0, 0], "red probes leave no green or blue");
    }
}

#[test]
fn a_mirror_reflects_a_point_as_the_probes_light_it() {
    let Some(gpu) = gpu() else { return };
    let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
    // Looks down at an angle, so the point and its reflection are apart on screen.
    let cam =
        OrthographicCamera::new(1.5, 1.5, 0.1, 25.0).look_at(Vec3::new(0.0, 6.0, 6.0), Vec3::ZERO);
    let volume = red_to_green_volume();
    let above = LEFT + Vec3::Y * 0.5;
    let reflected = LEFT - Vec3::Y * 0.5;

    let mut scene = dark_scene().with_irradiance_volume(volume.clone());
    scene.add_reflector(Reflector::new(4.0, 4.0));
    scene.add_points(points(above, true));

    let frame = render(&gpu, &mut renderer, &scene, &cam);
    let lit = volume.sample_ambient(above);
    assert_matches_cpu(frame.at(&cam, above), lit, "the point");
    assert_matches_cpu(frame.at(&cam, reflected), lit, "its reflection");
}
