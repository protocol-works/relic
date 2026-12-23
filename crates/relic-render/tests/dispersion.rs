//! GPU regression test for opt-in spectral glass dispersion (`KHR_materials_dispersion`) under
//! `--features pbr-dispersion`.

#![cfg(feature = "pbr-dispersion")]

use relic_core::glam::{Quat, Vec3};
use relic_core::{
    AmbientLight, BoxGeometry, Camera, DirectionalLight, Mesh, PerspectiveCamera, Scene,
    SphereGeometry, StandardMaterial,
};
use relic_render::{GpuContext, OffscreenTarget, Renderer, TargetFormats};

fn gpu() -> Option<GpuContext> {
    match GpuContext::headless() {
        Ok(gpu) => Some(gpu),
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            None
        }
    }
}

fn build_prism_scene(dispersion: f32) -> Scene {
    let mut scene = Scene::new()
        .with_background(0x050608)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.2))
        .with_directional_light(DirectionalLight::new(Vec3::new(0.3, 0.5, 0.8), 1.1));

    // Bright neutral white vertical bar behind the curved glass lens so chromatic dispersion
    // separates R/G/B fringes along the edges of the refracted white bar.
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(0.45, 3.6, 0.1),
            StandardMaterial::emissive_hex(0xffffff, 2.2),
        )
        .with_xyz(0.0, 0.0, -2.0),
    );

    scene.add_mesh(
        Mesh::new(
            SphereGeometry::new(1.1, 40),
            StandardMaterial::refractive_glass(0xffffff, 1.9, 0.04)
                .with_thickness(1.4)
                .with_dispersion(dispersion),
        )
        .with_rotation(Quat::IDENTITY),
    );
    scene
}

#[test]
fn dispersive_glass_splits_rgb_channels_across_high_contrast_edge() {
    let Some(gpu) = gpu() else { return };
    let (w, h) = (160, 120);
    let target = OffscreenTarget::new(&gpu.device, w, h, TargetFormats::default());
    let mut renderer = Renderer::new(&gpu.device, target.formats());
    let camera: Camera = PerspectiveCamera::new(0.65, target.aspect(), 0.1, 40.0)
        .look_at(Vec3::new(0.0, 0.0, 4.2), Vec3::ZERO)
        .into();

    let plain = build_prism_scene(0.0);
    renderer.render(&gpu.device, &gpu.queue, &plain, &camera, &target);
    let plain_rgba = target
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("read plain refraction");

    let dispersed = build_prism_scene(4.0);
    renderer.render(&gpu.device, &gpu.queue, &dispersed, &camera, &target);
    let disp_rgba = target
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("read dispersed refraction");

    // Measure chromatic spread (max(|R-B|) across pixels inside the lens).
    let chroma_energy = |rgba: &[u8]| -> u64 {
        let mut sum = 0_u64;
        for y in 20..(h - 20) {
            for x in 30..(w - 30) {
                let idx = ((y * w + x) * 4) as usize;
                let r = rgba[idx] as i32;
                let b = rgba[idx + 2] as i32;
                sum += r.abs_diff(b) as u64;
            }
        }
        sum
    };

    let plain_chroma = chroma_energy(&plain_rgba);
    let disp_chroma = chroma_energy(&disp_rgba);
    assert!(
        disp_chroma > plain_chroma + 1500,
        "expected strong RGB chromatic fringe with dispersion=4.0: plain={plain_chroma} dispersed={disp_chroma}"
    );
}
