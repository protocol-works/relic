//! The SSAO trace rebuilds view positions with a shortcut for ordinary projections and with the
//! full inverse for a skewed near plane, and skips the pixel mapping when its target has the
//! scene's size. Every combination must darken the same creases: the `f16` shader is compared
//! with the default one for orthographic, off-axis and clipped cameras, at odd sizes and reduced
//! resolutions.

#![forbid(unsafe_code)]

use relic_core::glam::{Vec3, Vec4};
use relic_core::{
    AmbientLight, BoxGeometry, Camera, Mesh, OrthographicCamera, PerspectiveCamera, PlaneGeometry,
    Scene, SphereGeometry, StandardMaterial, XrFov,
};
use relic_render::{
    EffectComposer, GpuContext, GpuContextOptions, OffscreenTarget, PostProcessConfig, Renderer,
    SsaoConfig, TargetFormats, supports_shader_f16,
};

const EYE: Vec3 = Vec3::new(1.0, 2.0, 4.2);
const TARGET: Vec3 = Vec3::new(0.0, 0.5, 0.0);

fn crease_scene() -> Scene {
    let mut scene = Scene::new()
        .with_background(0x000000)
        .with_ambient_light(AmbientLight::new(0xffffff, 1.0));
    let white = StandardMaterial::dielectric_hex(0xffffff, 0.9);
    scene.add_mesh(Mesh::new(PlaneGeometry::new(12.0, 12.0), white));
    for x in [-0.55, 0.55] {
        scene.add_mesh(Mesh::new(BoxGeometry::new(0.9, 1.2, 0.9), white).with_xyz(x, 0.6, 0.0));
    }
    scene.add_mesh(Mesh::new(SphereGeometry::new(0.4, 32), white).with_xyz(0.0, 0.4, 0.8));
    scene
}

fn cameras(aspect: f32) -> [(&'static str, Camera); 4] {
    let perspective = PerspectiveCamera::new(0.8, aspect, 0.1, 40.0)
        .look_at(EYE, TARGET)
        .into_camera();
    let orthographic = OrthographicCamera::new(2.0, aspect, 0.1, 40.0)
        .look_at(EYE, TARGET)
        .into_camera();
    let fov = XrFov::new(-0.7, 0.4, 0.35, -0.5);
    let off_axis = Camera::asymmetric_perspective(EYE, TARGET, Vec3::Y, fov, 0.1, 40.0);
    // The eye is behind the plane `z = 3`, so the near plane is skewed onto it.
    let clipped = perspective.with_clip_plane(Some(Vec4::new(0.0, 0.1, -1.0, 3.0)));
    [
        ("perspective", perspective),
        ("orthographic", orthographic),
        ("off-axis", off_axis),
        ("clipped", clipped),
    ]
}

fn render(
    gpu: &GpuContext,
    camera: &Camera,
    size: (u32, u32),
    ssao: Option<SsaoConfig>,
) -> Vec<u8> {
    let out = OffscreenTarget::new(&gpu.device, size.0, size.1, TargetFormats::single_sample());
    let mut post = PostProcessConfig::new();
    post.ssao = ssao.unwrap_or(SsaoConfig {
        enabled: false,
        ..SsaoConfig::default()
    });
    let mut composer = EffectComposer::with_config(&gpu.device, size.0, size.1, 1, post);
    let mut renderer = Renderer::new(&gpu.device, composer.hdr_formats());
    let scene = crease_scene();
    renderer.render_with_composer(&mut composer, &gpu.device, &gpu.queue, &scene, camera, &out);
    out.read_rgba(&gpu.device, &gpu.queue).expect("readback")
}

/// Mean absolute difference of two images, in 8-bit steps.
fn mean_difference(a: &[u8], b: &[u8]) -> f64 {
    let sum: u64 = a
        .iter()
        .zip(b)
        .map(|(a, b)| u64::from(a.abs_diff(*b)))
        .sum();
    sum as f64 / a.len() as f64
}

#[test]
fn ssao_darkens_creases_alike_for_every_projection_size_and_precision() {
    let Ok(gpu) = GpuContext::headless() else {
        return;
    };
    let half_floats = GpuContext::headless_with(GpuContextOptions::new().with_shader_f16(true))
        .ok()
        .filter(|gpu| supports_shader_f16(&gpu.device));
    let ssao = SsaoConfig::default().with_radius(0.5).with_intensity(1.5);
    for size in [(320, 180), (321, 179)] {
        for (name, camera) in cameras(size.0 as f32 / size.1 as f32) {
            let plain = render(&gpu, &camera, size, None);
            for (scale, ssao) in [
                ("full", ssao),
                ("half", ssao.with_half_res(true)),
                ("quarter", ssao.with_quarter_res(true)),
            ] {
                let shaded = render(&gpu, &camera, size, Some(ssao));
                let darkening = mean_difference(&plain, &shaded);
                assert!(
                    (0.1..40.0).contains(&darkening),
                    "{name} {scale} {size:?}: SSAO changed the image by {darkening:.3}"
                );
                if let Some(half_floats) = &half_floats {
                    let other = render(half_floats, &camera, size, Some(ssao));
                    let error = mean_difference(&shaded, &other);
                    assert!(
                        error < darkening * 0.25,
                        "{name} {scale} {size:?}: f16 and f32 differ by {error:.3}, SSAO darkens by {darkening:.3}"
                    );
                }
            }
        }
    }
}
