//! Visual parity (PSNR) and functional regression tests for Wave 9 Track 9B optimizations:
//! - Lean refractive-transmission PBR shader (`LeanTransmissive`) vs `FullPhysical`,
//! - Distance-adaptive bilinear VAT LOD (`VatEvalMode::Bilinear` vs `VatEvalMode::Bicubic`).

use std::f32::consts::TAU;

use glam::Vec3;
use relic_core::{
    Aabb, AmbientLight, DirectionalLight, Mesh, PerspectiveCamera, PlaneGeometry, Scene,
    SphereGeometry, StandardMaterial, VatMesh, VatSource, pack_vat_position_texture,
};
use relic_render::{GpuContext, OffscreenTarget, Renderer, TargetFormats};

fn psnr_db(a: &[u8], b: &[u8]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut mse = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = f64::from(x) - f64::from(y);
        mse += d * d;
    }
    mse /= a.len().max(1) as f64;
    if mse <= 1e-12 {
        return f64::INFINITY;
    }
    10.0 * (255.0_f64 * 255.0_f64 / mse).log10()
}

#[test]
fn lean_transmissive_matches_full_physical_refractive_glass_psnr() {
    let Ok(gpu) = GpuContext::headless() else {
        return;
    };
    let (w, h) = (128, 128);
    let formats = TargetFormats {
        samples: 1,
        ..TargetFormats::default()
    };
    let target = OffscreenTarget::new(&gpu.device, w, h, formats);
    let camera = PerspectiveCamera::new(0.8, 1.0, 0.1, 50.0)
        .look_at(Vec3::new(0.0, 1.8, 4.5), Vec3::new(0.0, 0.7, 0.0))
        .into_camera();

    let build_scene = |glass: StandardMaterial| {
        let mut scene = Scene::new()
            .with_background(0x101828)
            .with_ambient_light(AmbientLight::new(0xc8d8ff, 0.3))
            .with_directional_light(
                DirectionalLight::new(Vec3::new(-0.4, 0.8, 0.5), 2.0).with_cast_shadow(false),
            );
        scene.add_mesh(
            Mesh::new(
                PlaneGeometry::new(16.0, 16.0),
                StandardMaterial::dielectric_hex(0x405070, 0.7),
            )
            .with_xyz(0.0, 0.0, 0.0),
        );
        scene.add_mesh(
            Mesh::new(
                SphereGeometry::new(0.5, 24),
                StandardMaterial::dielectric_hex(0xe04030, 0.4),
            )
            .with_xyz(0.0, 0.7, -1.2),
        );
        scene.add_mesh(Mesh::new(SphereGeometry::new(0.75, 32), glass).with_xyz(0.0, 0.75, 0.4));
        scene
    };

    // LeanTransmissive path: pure refractive tinted glass (no clearcoat/iridescence/sheen).
    let lean_glass = StandardMaterial::dielectric_hex(0xd8f3ff, 0.06)
        .with_transmission(0.96, 1.52)
        .with_thickness(0.4)
        .with_attenuation(0x88ddcc, 1.5);
    // FullPhysical path: identical glass with negligible iridescence (1e-6) to force FullPhysical.
    let full_glass = lean_glass.with_iridescence(1e-6, 1.52);

    let mut r_lean = Renderer::new(&gpu.device, formats);
    let mut r_full = Renderer::new(&gpu.device, formats);

    r_lean.render(
        &gpu.device,
        &gpu.queue,
        &build_scene(lean_glass),
        &camera,
        &target,
    );
    let px_lean = target.read_rgba(&gpu.device, &gpu.queue).unwrap();

    r_full.render(
        &gpu.device,
        &gpu.queue,
        &build_scene(full_glass),
        &camera,
        &target,
    );
    let px_full = target.read_rgba(&gpu.device, &gpu.queue).unwrap();

    let psnr = psnr_db(&px_lean, &px_full);
    assert!(
        psnr >= 50.0,
        "LeanTransmissive must match FullPhysical refractive glass (got PSNR={psnr:.2} dB)"
    );
}

#[test]
fn distance_adaptive_vat_bilinear_lod_preserves_high_psnr() {
    let Ok(gpu) = GpuContext::headless() else {
        return;
    };
    let (w, h) = (192, 192);
    let formats = TargetFormats {
        samples: 1,
        ..TargetFormats::default()
    };
    let target = OffscreenTarget::new(&gpu.device, w, h, formats);

    let mut scene = Scene::new()
        .with_background(0x0b1020)
        .with_ambient_light(AmbientLight::new(0xb8c8ff, 0.25))
        .with_directional_light(
            DirectionalLight::new(Vec3::new(-0.4, 0.6, 0.7), 2.0).with_cast_shadow(true),
        );
    let (cols, rows) = (32_u32, 32_u32);
    let bounds = Aabb::new(Vec3::new(-1.0, -1.0, -0.2), Vec3::new(1.0, 1.0, 0.2));
    let wave: Vec<Vec3> = (0..rows * cols)
        .map(|i| {
            let (u, v) = ((i % cols) as f32 / 31.0, (i / cols) as f32 / 31.0);
            Vec3::new(
                u * 2.0 - 1.0,
                1.0 - v * 2.0,
                0.2 * (u * TAU).sin() * (v * TAU).cos(),
            )
        })
        .collect();
    let tex = scene.add_texture(pack_vat_position_texture(cols, rows, bounds, &wave));
    let material = StandardMaterial::from_hex(0xd8c8a8).with_roughness(0.5);
    scene.add_vat_mesh(
        VatMesh::new(VatSource::from_texture(tex, cols, rows, bounds), material)
            .with_subdivision(4)
            .with_xyz(0.0, 0.0, 0.0),
    );
    let camera = PerspectiveCamera::new(0.82, 1.0, 0.2, 60.0)
        .look_at(Vec3::new(0.0, 0.0, 9.0), Vec3::ZERO)
        .into_camera();

    let mut r_bicubic = Renderer::new(&gpu.device, formats);
    r_bicubic.set_vat_bilinear_angular_threshold(0.0);
    r_bicubic.render(&gpu.device, &gpu.queue, &scene, &camera, &target);
    let px_bicubic = target.read_rgba(&gpu.device, &gpu.queue).unwrap();

    let mut r_bilinear = Renderer::new(&gpu.device, formats);
    assert!(r_bilinear.vat_bilinear_angular_threshold() > 0.0);
    r_bilinear.render(&gpu.device, &gpu.queue, &scene, &camera, &target);
    let px_bilinear = target.read_rgba(&gpu.device, &gpu.queue).unwrap();

    let psnr = psnr_db(&px_bicubic, &px_bilinear);
    assert!(
        psnr >= 45.0,
        "distance-adaptive bilinear VAT LOD must preserve visual parity (got PSNR={psnr:.2} dB)"
    );
}
