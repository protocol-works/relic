//! GPU tests for irradiance volumes: a grid of probes whose light reaches the meshes that have
//! no lightmap, wherever they move.
//!
//! Skips (passes) when no GPU adapter is available, e.g. on CI runners or in sandboxes.

use std::sync::Arc;

use relic_core::glam::Vec3;
use relic_core::{
    AmbientCube, AmbientLight, Camera, DirectionalLight, GeometryVideo, GeometryVideoConfig,
    IrradianceVolume, Lightmap, Mesh, OrthographicCamera, PlaneGeometry, Scene, Skeleton,
    SkinnedMesh, StandardMaterial, Texture2D, VatMesh, box_mesh,
};
use relic_render::{GpuContext, OffscreenTarget, Renderer, TargetFormats};

const W: u32 = 128;
const H: u32 = 128;

const RED: [f32; 3] = [0.8, 0.0, 0.0];
const GREEN: [f32; 3] = [0.0, 0.8, 0.0];
const BLUE: [f32; 3] = [0.0, 0.0, 0.8];

fn gpu() -> Option<GpuContext> {
    match GpuContext::headless() {
        Ok(gpu) => Some(gpu),
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            None
        }
    }
}

/// Looks straight down at the `x, z` square from `-1` to `1`.
fn camera() -> Camera {
    OrthographicCamera::new(1.0, 1.0, 0.1, 25.0).look_at_with_up(
        Vec3::new(0.0, 6.0, 0.0),
        Vec3::ZERO,
        Vec3::NEG_Z,
    )
}

/// A scene with every built-in light and the analytic studio reflections switched off, so a
/// mesh shows only its baked light.
fn dark_scene() -> Scene {
    let mut scene = Scene::new()
        .with_background(0x000000)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.0))
        .with_directional_light(DirectionalLight::new(Vec3::Y, 0.0));
    scene.environment_intensity = 0.0;
    scene.studio_fill_intensity = 0.0;
    scene
}

fn white() -> StandardMaterial {
    StandardMaterial::new([1.0, 1.0, 1.0], 0.0, 1.0).with_rim(0.0)
}

/// A small upward-facing tile centred on `position`.
fn tile(position: Vec3) -> Mesh {
    Mesh::new(PlaneGeometry::new(0.3, 0.3), white()).with_position(position)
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

fn assert_dark(p: [f32; 3], what: &str) {
    assert!(
        p.iter().all(|&c| c < 12.0),
        "{what}: expected black, got {p:?}"
    );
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

#[test]
fn a_moving_object_takes_the_colour_of_the_probes_around_it() {
    let Some(gpu) = gpu() else { return };
    let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
    let cam = camera();
    let left = Vec3::new(-0.8, 0.0, 0.0);
    let right = Vec3::new(0.8, 0.0, 0.0);

    let mut scene = dark_scene();
    let node = scene.add_mesh(tile(left));

    // With no volume the object receives nothing.
    let unlit = render(&gpu, &mut renderer, &scene, &cam);
    assert_dark(unlit.at(&cam, left), "object without a volume");

    scene.irradiance_volume = Some(red_to_green_volume());
    let near_red = render(&gpu, &mut renderer, &scene, &cam);
    assert_mostly(near_red.at(&cam, left), 0, "object beside the red probe");

    if let Some(mut object) = scene.node_mut_by_id(node) {
        object.set_position(right);
    }
    let near_green = render(&gpu, &mut renderer, &scene, &cam);
    assert_mostly(
        near_green.at(&cam, right),
        1,
        "object beside the green probe",
    );

    // Halfway between the probes it receives both.
    if let Some(mut object) = scene.node_mut_by_id(node) {
        object.set_position(Vec3::ZERO);
    }
    let between = render(&gpu, &mut renderer, &scene, &cam).at(&cam, Vec3::ZERO);
    assert!(
        between[0] > 40.0 && between[1] > 40.0 && (between[0] - between[1]).abs() < 12.0,
        "object between the probes blends them, got {between:?}"
    );

    // Removing the volume returns the object to darkness.
    scene.irradiance_volume = None;
    let removed = render(&gpu, &mut renderer, &scene, &cam);
    assert_dark(
        removed.at(&cam, Vec3::ZERO),
        "object after the volume was removed",
    );
}

#[test]
fn probes_are_blended_along_every_axis_and_clamped_outside_the_box() {
    let Some(gpu) = gpu() else { return };
    let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
    let cam = camera();

    // Colour by the Z slice (red, green, blue), dimmed to black toward the top of the box.
    let volume = IrradianceVolume::from_fn(
        Vec3::new(-0.5, 0.0, -0.5),
        Vec3::new(0.5, 2.0, 0.5),
        [2, 2, 3],
        |position| {
            let color = if position.z < -0.25 {
                RED
            } else if position.z > 0.25 {
                BLUE
            } else {
                GREEN
            };
            AmbientCube::uniform(if position.y > 1.0 { [0.0; 3] } else { color })
        },
    );
    let mut scene = dark_scene();
    scene.irradiance_volume = Some(volume);
    let back = Vec3::new(-0.6, 0.0, -0.9);
    let middle = Vec3::new(0.0, 0.0, 0.0);
    let front = Vec3::new(0.6, 0.0, 0.9);
    let raised = Vec3::new(0.6, 2.5, 0.0);
    for position in [back, middle, front, raised] {
        scene.add_mesh(tile(position));
    }

    let frame = render(&gpu, &mut renderer, &scene, &cam);
    // `back` and `front` lie outside the box and read the nearest slice.
    assert_mostly(frame.at(&cam, back), 0, "tile behind the box");
    assert_mostly(frame.at(&cam, middle), 1, "tile on the middle slice");
    assert_mostly(frame.at(&cam, front), 2, "tile in front of the box");
    assert_dark(frame.at(&cam, raised), "tile above the box");
}

#[test]
fn a_surface_receives_the_faces_its_normal_leans_toward() {
    let Some(gpu) = gpu() else { return };
    let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
    let cam = camera();

    let cube =
        |up: [f32; 3], other: [f32; 3]| AmbientCube::new([other, other, up, other, other, other]);
    let mut scene = dark_scene();
    scene.add_mesh(tile(Vec3::ZERO));
    for (up, other, channel) in [(GREEN, RED, 1), (RED, GREEN, 0)] {
        scene.irradiance_volume = Some(IrradianceVolume::from_fn(
            Vec3::splat(-1.0),
            Vec3::splat(1.0),
            [2, 2, 2],
            |_| cube(up, other),
        ));
        let frame = render(&gpu, &mut renderer, &scene, &cam);
        assert_mostly(
            frame.at(&cam, Vec3::ZERO),
            channel,
            "upward tile reads the +Y faces",
        );
    }
}

#[test]
fn shaded_light_matches_the_cpu_sample_and_follows_probe_edits_and_intensity() {
    let Some(gpu) = gpu() else { return };
    let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
    let cam = camera();
    let at = Vec3::new(-0.5, 0.0, 0.0);
    let reference_at = Vec3::new(0.5, 0.0, 0.0);

    // Grey probes that vary along all three axes, so a wrong atlas address shows.
    let mut volume = IrradianceVolume::from_fn(
        Vec3::new(-1.0, -0.5, -1.0),
        Vec3::new(1.0, 1.0, 1.0),
        [3, 2, 4],
        |p| AmbientCube::uniform([0.25 + 0.1 * p.x + 0.2 * p.y + 0.15 * p.z; 3]),
    );

    // The reference is a lightmapped tile whose baked light is the value the CPU reads from the
    // volume; a lightmapped mesh ignores the volume itself.
    let build = |volume: &IrradianceVolume| {
        let mut scene = dark_scene();
        let white_texel =
            scene.add_texture(Texture2D::from_rgba8(1, 1, vec![255; 4]).with_srgb(false));
        scene.add_mesh(tile(at));
        let expected = volume.sample(at, Vec3::Y)[0];
        scene.add_mesh(
            tile(reference_at).with_lightmap(Lightmap::new(white_texel).with_intensity(expected)),
        );
        scene.irradiance_volume = Some(volume.clone());
        scene
    };
    let compare = |renderer: &mut Renderer, volume: &IrradianceVolume, what: &str| -> f32 {
        let frame = render(&gpu, renderer, &build(volume), &cam);
        let (probe_lit, baked) = (frame.at(&cam, at)[1], frame.at(&cam, reference_at)[1]);
        assert!(
            (probe_lit - baked).abs() <= 3.0,
            "{what}: probe light {probe_lit} should match the CPU sample {baked}"
        );
        probe_lit
    };

    let base = compare(&mut renderer, &volume, "initial probes");
    assert!(base > 30.0, "the probe light is visible, got {base}");

    // Brightening one of the probes around the tile re-uploads the atlas.
    assert!(volume.set_probe([0, 0, 1], AmbientCube::uniform([1.5; 3])));
    let edited = compare(&mut renderer, &volume, "edited probe");
    assert!(edited > base + 10.0, "edit is visible: {edited} vs {base}");

    volume.intensity = 0.25;
    let dimmed = compare(&mut renderer, &volume, "quarter intensity");
    assert!(dimmed < edited - 10.0, "dimmed: {dimmed} vs {edited}");

    volume.intensity = 0.0;
    let frame = render(&gpu, &mut renderer, &build(&volume), &cam);
    assert_dark(frame.at(&cam, at), "volume at intensity zero");
}

#[test]
fn replacing_the_volume_with_a_larger_one_whose_slices_wrap_is_shaded_from_the_new_atlas() {
    let Some(gpu) = gpu() else { return };
    let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
    let cam = camera();
    let back = Vec3::new(0.0, 0.0, -0.9);
    let middle = Vec3::ZERO;
    let front = Vec3::new(0.0, 0.0, 0.9);

    let mut scene = dark_scene().with_irradiance_volume(red_to_green_volume());
    for position in [back, middle, front] {
        scene.add_mesh(tile(position));
    }
    let first = render(&gpu, &mut renderer, &scene, &cam).at(&cam, middle);
    assert!(
        first[0] > 40.0 && first[1] > 40.0,
        "first volume: {first:?}"
    );

    // So many probes along X that only two Z slices fit one row of the atlas: the third slice
    // starts a second row, and the atlas is a different size from the first volume's.
    let wrapped = IrradianceVolume::from_fn(
        Vec3::splat(-1.0),
        Vec3::splat(1.0),
        [1024, 1, 3],
        |position| {
            AmbientCube::uniform(if position.z < -0.5 {
                RED
            } else if position.z > 0.5 {
                BLUE
            } else {
                GREEN
            })
        },
    );
    assert_eq!(wrapped.atlas_slice_rows(), 2);
    scene.irradiance_volume = Some(wrapped);
    let frame = render(&gpu, &mut renderer, &scene, &cam);
    assert_mostly(frame.at(&cam, back), 0, "first slice");
    assert_mostly(frame.at(&cam, middle), 1, "second slice");
    assert_mostly(frame.at(&cam, front), 2, "wrapped slice");
}

#[test]
fn a_lightmapped_mesh_keeps_to_its_lightmap_even_when_it_is_faded_out() {
    let Some(gpu) = gpu() else { return };
    let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
    let cam = camera();
    let lightmapped = Vec3::new(-0.5, 0.0, 0.0);
    let plain = Vec3::new(0.5, 0.0, 0.0);

    let volume = IrradianceVolume::from_fn(Vec3::splat(-1.0), Vec3::splat(1.0), [2, 2, 2], |_| {
        AmbientCube::uniform(GREEN)
    });
    let mut scene = dark_scene().with_irradiance_volume(volume);
    let texel = scene.add_texture(Texture2D::from_rgba8(1, 1, vec![255; 4]).with_srgb(false));
    scene.add_mesh(tile(lightmapped).with_lightmap(Lightmap::new(texel).with_intensity(0.0)));
    scene.add_mesh(tile(plain));

    let frame = render(&gpu, &mut renderer, &scene, &cam);
    assert_dark(frame.at(&cam, lightmapped), "mesh with a faded lightmap");
    assert_mostly(frame.at(&cam, plain), 1, "mesh without a lightmap");
}

/// A static two-frame wave sheet, the smallest input a VAT mesh accepts.
fn wave_video() -> Arc<GeometryVideo> {
    let (cols, rows) = (8_u32, 6_u32);
    let frame = |lift: f32| -> Vec<Vec3> {
        (0..rows)
            .flat_map(|r| (0..cols).map(move |c| (c as f32, r as f32)))
            .map(|(c, r)| Vec3::new(c * 0.4 - 1.4, lift * (c * 0.9).sin(), r * 0.4 - 1.0))
            .collect()
    };
    let frames = [frame(0.2), frame(0.25)];
    Arc::new(
        GeometryVideo::encode(cols, rows, &frames, GeometryVideoConfig::new())
            .expect("encode the VAT test video"),
    )
}

#[test]
fn skinned_and_vat_meshes_receive_probe_light_unless_they_are_lightmapped() {
    let Some(gpu) = gpu() else { return };
    let cam = camera();
    let volume = IrradianceVolume::from_fn(Vec3::splat(-2.0), Vec3::splat(2.0), [2, 2, 2], |_| {
        AmbientCube::uniform(GREEN)
    });

    // A lightmap that adds no light of its own, so only the volume could light the mesh.
    let faded_lightmap = |scene: &mut Scene| {
        let texel = scene.add_texture(Texture2D::from_rgba8(1, 1, vec![255; 4]).with_srgb(false));
        Lightmap::new(texel).with_intensity(0.0)
    };
    let skinned = |lightmapped: bool| {
        let mut scene = dark_scene();
        let slab = box_mesh(Vec3::new(1.2, 0.2, 1.2));
        let vertex_count = slab.vertices.len();
        let mut mesh = SkinnedMesh::new(
            slab,
            vec![[0; 4]; vertex_count],
            vec![[1.0, 0.0, 0.0, 0.0]; vertex_count],
            Skeleton::new(Vec::new(), Vec::new()),
            white(),
        );
        if lightmapped {
            mesh = mesh.with_lightmap(faded_lightmap(&mut scene));
        }
        scene.add_skinned_mesh(mesh);
        scene
    };
    let vat = |lightmapped: bool| {
        let mut scene = dark_scene();
        let mut mesh = VatMesh::new(wave_video(), white().with_double_sided(true));
        if lightmapped {
            mesh = mesh.with_lightmap(faded_lightmap(&mut scene));
        }
        scene.add_vat_mesh(mesh);
        scene
    };

    for (what, build) in [
        ("skinned mesh", &skinned as &dyn Fn(bool) -> Scene),
        ("VAT mesh", &vat),
    ] {
        let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
        let mut scene = build(false);
        let unlit = render(&gpu, &mut renderer, &scene, &cam);
        assert_dark(unlit.at(&cam, Vec3::ZERO), what);

        scene.irradiance_volume = Some(volume.clone());
        let lit = render(&gpu, &mut renderer, &scene, &cam);
        assert_mostly(lit.at(&cam, Vec3::ZERO), 1, what);

        let mut lightmapped = build(true);
        lightmapped.irradiance_volume = Some(volume.clone());
        let frame = render(&gpu, &mut renderer, &lightmapped, &cam);
        assert_dark(frame.at(&cam, Vec3::ZERO), what);
    }
}
