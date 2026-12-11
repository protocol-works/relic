//! Clustered light culling must not change the image: a many-light scene with instanced, skinned
//! and VAT meshes rendered through `Renderer` with culling on and off resolves to the same pixels.
//!
//! Skips (passes) when no GPU adapter is available, e.g. on CI runners or in sandboxes.

use std::sync::Arc;

use relic_core::glam::Vec3;
use relic_core::{
    AmbientLight, BoxGeometry, Camera, DirectionalLight, GeometryVideo, GeometryVideoConfig,
    HemisphereLight, Mesh, OrthographicCamera, PerspectiveCamera, PhysicalMaterial, PlaneGeometry,
    PointLight, Scene, Skeleton, SkinnedMesh, SphereGeometry, SpotLight, StandardMaterial, VatMesh,
    box_mesh,
};
use relic_render::{GpuContext, OffscreenTarget, RenderStats, Renderer, TargetFormats};

const WIDTH: u32 = 320;
const HEIGHT: u32 = 200;

fn gpu() -> Option<GpuContext> {
    match GpuContext::headless() {
        Ok(gpu) => Some(gpu),
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            None
        }
    }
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

/// Floor, a grid of opaque, refractive and translucent props, one skinned mesh and one VAT
/// mesh. `ranged_lights` adds the cutoff-range point lights that clustered culling bins, with
/// their `x` positions scaled by the given factor (`None` leaves them out).
fn many_light_scene(ranged_lights: Option<f32>) -> Scene {
    let mut scene = Scene::new()
        .with_background(0x05070c)
        .with_ambient_light(AmbientLight::new(0xb8c8ff, 0.05))
        .with_hemisphere_light(HemisphereLight::new(0x8090b0, 0x201810, 0.1))
        .with_directional_light(
            DirectionalLight::new(Vec3::new(-0.5, 0.8, 0.3), 0.6).with_cast_shadow(true),
        );
    scene.add_mesh(
        Mesh::new(
            PlaneGeometry::new(40.0, 40.0),
            StandardMaterial::dielectric_hex(0x8a8f99, 0.7),
        )
        .with_cast_shadow(false),
    );
    for gz in 0..7_i32 {
        for gx in 0..7_i32 {
            let idx = gz * 7 + gx;
            let (x, z) = ((gx as f32 - 3.0) * 2.4, (gz as f32 - 3.0) * 2.4);
            let mesh = match idx % 4 {
                0 => Mesh::new(SphereGeometry::new(0.6, 20), StandardMaterial::gold()),
                1 => Mesh::new(
                    BoxGeometry::new(0.9, 1.2, 0.9),
                    StandardMaterial::dielectric_hex(0xd0d4dc, 0.4),
                ),
                2 => Mesh::new(
                    SphereGeometry::new(0.55, 20),
                    PhysicalMaterial::refractive_glass(0xd8f3ff, 1.5, 0.05),
                ),
                _ => Mesh::new(
                    BoxGeometry::new(0.8, 0.8, 0.8),
                    StandardMaterial::dielectric_hex(0x4f8cff, 0.5).with_opacity(0.6),
                ),
            };
            scene.add_mesh(mesh.with_xyz(x, 0.7, z));
        }
    }

    // One mesh through each of the other two lit passes, which carry their own shader plumbing.
    let pillar = box_mesh(Vec3::new(0.7, 2.2, 0.7));
    let vertex_count = pillar.vertices.len();
    scene.add_skinned_mesh(
        SkinnedMesh::new(
            pillar,
            vec![[0; 4]; vertex_count],
            vec![[1.0, 0.0, 0.0, 0.0]; vertex_count],
            Skeleton::new(Vec::new(), Vec::new()),
            StandardMaterial::dielectric_hex(0xe8e2d0, 0.45),
        )
        .with_xyz(-1.2, 1.1, 1.2),
    );
    scene.add_vat_mesh(
        VatMesh::new(
            wave_video(),
            StandardMaterial::dielectric_hex(0xd9d0c0, 0.6),
        )
        .with_subdivision(2)
        .with_xyz(1.2, 2.0, 1.2),
    );

    // Lights the grid cannot cull (unbounded point) or bins as spheres (spot, shadowed point).
    // `PointLight::new` clamps the range above zero; a zero range is the unbounded falloff.
    scene.add_point_light(PointLight {
        range: 0.0,
        ..PointLight::new(Vec3::new(-9.0, 6.0, -9.0), 0xffffff, 6.0, 1.0)
    });
    scene.add_point_light(
        PointLight::new(Vec3::new(0.5, 3.0, 1.0), 0xffb347, 4.0, 12.0).with_cast_shadow(true),
    );
    scene.add_spot_light(SpotLight::look_at(
        Vec3::new(6.0, 7.0, 6.0),
        Vec3::ZERO,
        0x56e4ff,
        14.0,
        20.0,
        0.45,
    ));
    if let Some(x_scale) = ranged_lights {
        for k in 0..120_u32 {
            let ring = (k % 5) as f32;
            let angle = k as f32 * 0.262 + ring * 0.7;
            let radius = 1.5 + ring * 2.3;
            let color = [0x38bdf8, 0xffb347, 0x5ef2a8, 0xf472b6][(k % 4) as usize];
            scene.add_point_light(PointLight::new(
                Vec3::new(
                    angle.cos() * radius * x_scale,
                    1.0 + 0.3 * ring,
                    angle.sin() * radius,
                ),
                color,
                1.6,
                2.5 + (k % 3) as f32 * 0.8,
            ));
        }
    }
    scene
}

fn formats(samples: u32) -> TargetFormats {
    TargetFormats {
        samples,
        ..TargetFormats::default()
    }
}

fn read(gpu: &GpuContext, target: &OffscreenTarget) -> Vec<u8> {
    target
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("readback of the resolved target")
}

/// Renders `scene` twice with a fresh renderer (the second frame reuses the cached masks and
/// bind groups) and returns the pixels and the last frame's stats.
fn render(
    gpu: &GpuContext,
    samples: u32,
    scene: &Scene,
    camera: &Camera,
    light_culling: bool,
) -> (Vec<u8>, RenderStats) {
    let target = OffscreenTarget::new(&gpu.device, WIDTH, HEIGHT, formats(samples));
    let mut renderer = Renderer::new(&gpu.device, formats(samples));
    assert!(renderer.light_culling(), "culling is on by default");
    renderer.set_light_culling(light_culling);
    for _ in 0..2 {
        renderer.render(&gpu.device, &gpu.queue, scene, camera, &target);
    }
    assert!(
        renderer.compiled_skinned_pipeline_count() > 0
            && renderer.compiled_vat_pipeline_count() > 0,
        "the scene must draw through the skinned and VAT passes"
    );
    (read(gpu, &target), renderer.stats())
}

/// Largest per-channel difference and the number of pixels differing by more than `threshold`.
fn difference(a: &[u8], b: &[u8], threshold: u8) -> (u8, usize) {
    assert_eq!(a.len(), b.len());
    let mut max = 0;
    let mut count = 0;
    for (pa, pb) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0) {
        let d = (0..3).map(|c| pa[c].abs_diff(pb[c])).max().unwrap_or(0);
        max = max.max(d);
        count += usize::from(d > threshold);
    }
    (max, count)
}

fn cameras() -> [(&'static str, Camera); 3] {
    let aspect = WIDTH as f32 / HEIGHT as f32;
    [
        (
            "perspective",
            PerspectiveCamera::new(0.82, aspect, 0.2, 90.0)
                .look_at(Vec3::new(0.0, 7.5, 13.0), Vec3::new(0.0, 0.5, 0.0))
                .into_camera(),
        ),
        (
            "perspective inside the light field",
            PerspectiveCamera::new(1.1, aspect, 0.05, 60.0)
                .look_at(Vec3::new(1.0, 1.6, 2.0), Vec3::new(-3.0, 0.4, -4.0))
                .into_camera(),
        ),
        (
            "orthographic",
            OrthographicCamera::new(7.0, aspect, -10.0, 70.0)
                .look_at(Vec3::new(8.0, 10.0, 12.0), Vec3::ZERO)
                .into_camera(),
        ),
    ]
}

#[test]
fn culled_and_unculled_many_light_frames_match() {
    let Some(gpu) = gpu() else { return };
    let cameras = cameras();
    let scene = many_light_scene(Some(1.0));
    let without_ranged = many_light_scene(None);

    for samples in [1, 4] {
        for (name, camera) in &cameras {
            let (culled, culled_stats) = render(&gpu, samples, &scene, camera, true);
            let (unculled, unculled_stats) = render(&gpu, samples, &scene, camera, false);
            // 120 ranged point lights, the shadowed point light and the spot light are binned;
            // without this the comparison below would also pass with culling silently off.
            assert_eq!(
                culled_stats.clustered_lights, 122,
                "{name}: culling is active"
            );
            assert_eq!(unculled_stats.clustered_lights, 0, "{name}: culling is off");
            assert_eq!(culled_stats.active_lights, unculled_stats.active_lights);
            let (max, _) = difference(&culled, &unculled, 0);
            assert!(
                max <= 1,
                "{name} at {samples}x MSAA: culling changed a channel by {max}"
            );

            // The culled frame must still carry the ranged lights' contribution.
            let (dim, _) = render(&gpu, samples, &without_ranged, camera, true);
            let (_, lit_by_ranged) = difference(&culled, &dim, 8);
            assert!(
                lit_by_ranged > (WIDTH * HEIGHT / 8) as usize,
                "{name} at {samples}x MSAA: ranged lights changed only {lit_by_ranged} pixels"
            );
        }
    }
}

#[test]
fn moving_the_camera_or_the_lights_rebuilds_the_cluster_masks() {
    let Some(gpu) = gpu() else { return };
    let cameras = cameras();
    let (first, second) = (&cameras[0].1, &cameras[1].1);
    let scene = many_light_scene(Some(1.0));
    let moved_lights = many_light_scene(Some(-0.6));

    let target = OffscreenTarget::new(&gpu.device, WIDTH, HEIGHT, formats(1));
    let mut renderer = Renderer::new(&gpu.device, formats(1));
    renderer.render(&gpu.device, &gpu.queue, &scene, first, &target);

    // Masks binned for the first camera would drop lights from the second camera's frame.
    renderer.render(&gpu.device, &gpu.queue, &scene, second, &target);
    let (reference, _) = render(&gpu, 1, &scene, second, false);
    let (max, _) = difference(&read(&gpu, &target), &reference, 0);
    assert!(
        max <= 1,
        "camera move: stale masks changed a channel by {max}"
    );

    renderer.render(&gpu.device, &gpu.queue, &moved_lights, second, &target);
    let (reference, _) = render(&gpu, 1, &moved_lights, second, false);
    let (max, _) = difference(&read(&gpu, &target), &reference, 0);
    assert!(
        max <= 1,
        "light move: stale masks changed a channel by {max}"
    );
}

#[test]
fn switching_culling_off_and_on_swaps_the_mask_binding_on_one_renderer() {
    let Some(gpu) = gpu() else { return };
    let camera = &cameras()[1].1;
    let scene = many_light_scene(Some(1.0));
    let (reference, _) = render(&gpu, 1, &scene, camera, false);

    let target = OffscreenTarget::new(&gpu.device, WIDTH, HEIGHT, formats(1));
    let mut renderer = Renderer::new(&gpu.device, formats(1));
    renderer.render(&gpu.device, &gpu.queue, &scene, camera, &target);
    assert_eq!(renderer.stats().clustered_lights, 122);

    renderer.set_light_culling(false);
    renderer.render(&gpu.device, &gpu.queue, &scene, camera, &target);
    assert_eq!(renderer.stats().clustered_lights, 0);
    let (max, _) = difference(&read(&gpu, &target), &reference, 0);
    assert!(max <= 1, "culling off: a channel changed by {max}");

    renderer.set_light_culling(true);
    renderer.render(&gpu.device, &gpu.queue, &scene, camera, &target);
    assert_eq!(renderer.stats().clustered_lights, 122);
    let (max, _) = difference(&read(&gpu, &target), &reference, 0);
    assert!(max <= 1, "culling back on: a channel changed by {max}");
}
