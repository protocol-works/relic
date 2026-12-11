//! Clustered light culling must not change the image: a many-light scene rendered through
//! `Renderer` with culling on and off resolves to the same pixels.
//!
//! Skips (passes) when no GPU adapter is available, e.g. on CI runners or in sandboxes.

use relic_core::glam::Vec3;
use relic_core::{
    AmbientLight, BoxGeometry, Camera, DirectionalLight, HemisphereLight, Mesh, OrthographicCamera,
    PerspectiveCamera, PhysicalMaterial, PlaneGeometry, PointLight, Scene, SphereGeometry,
    SpotLight, StandardMaterial,
};
use relic_render::{GpuContext, OffscreenTarget, Renderer, TargetFormats};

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

/// Floor and a grid of opaque, refractive and translucent props; `ranged_lights` adds the
/// cutoff-range point lights that clustered culling bins.
fn many_light_scene(ranged_lights: bool) -> Scene {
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

    // Lights the grid cannot cull (unbounded point) or bins as spheres (spot, shadowed point).
    scene.add_point_light(PointLight::new(
        Vec3::new(-9.0, 6.0, -9.0),
        0xffffff,
        6.0,
        0.0,
    ));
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
    if ranged_lights {
        for k in 0..120_u32 {
            let ring = (k % 5) as f32;
            let angle = k as f32 * 0.262 + ring * 0.7;
            let radius = 1.5 + ring * 2.3;
            let color = [0x38bdf8, 0xffb347, 0x5ef2a8, 0xf472b6][(k % 4) as usize];
            scene.add_point_light(PointLight::new(
                Vec3::new(angle.cos() * radius, 1.0 + 0.3 * ring, angle.sin() * radius),
                color,
                1.6,
                2.5 + (k % 3) as f32 * 0.8,
            ));
        }
    }
    scene
}

fn render(
    gpu: &GpuContext,
    samples: u32,
    scene: &Scene,
    camera: &Camera,
    light_culling: bool,
) -> Vec<u8> {
    let formats = TargetFormats {
        samples,
        ..TargetFormats::default()
    };
    let target = OffscreenTarget::new(&gpu.device, WIDTH, HEIGHT, formats);
    let mut renderer = Renderer::new(&gpu.device, formats);
    assert!(renderer.light_culling(), "culling is on by default");
    renderer.set_light_culling(light_culling);
    // Two frames: the second reuses the cached masks and bind groups.
    for _ in 0..2 {
        renderer.render(&gpu.device, &gpu.queue, scene, camera, &target);
    }
    target
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("readback of the resolved target")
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

#[test]
fn culled_and_unculled_many_light_frames_match() {
    let Some(gpu) = gpu() else { return };
    let aspect = WIDTH as f32 / HEIGHT as f32;
    let cameras = [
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
    ];
    let scene = many_light_scene(true);
    let without_ranged = many_light_scene(false);

    for samples in [1, 4] {
        for (name, camera) in &cameras {
            let culled = render(&gpu, samples, &scene, camera, true);
            let unculled = render(&gpu, samples, &scene, camera, false);
            let (max, _) = difference(&culled, &unculled, 0);
            assert!(
                max <= 1,
                "{name} at {samples}x MSAA: culling changed a channel by {max}"
            );

            // The culled frame must still carry the ranged lights' contribution.
            let dim = render(&gpu, samples, &without_ranged, camera, true);
            let (_, lit_by_ranged) = difference(&culled, &dim, 8);
            assert!(
                lit_by_ranged > (WIDTH * HEIGHT / 8) as usize,
                "{name} at {samples}x MSAA: ranged lights changed only {lit_by_ranged} pixels"
            );
        }
    }
}
