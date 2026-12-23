//! GPU regression tests for opt-in dual-lobe anisotropic strand & Charlie microfiber velvet
//! shading (`StrandParams`) under `--features pbr-strand`.

#![cfg(feature = "pbr-strand")]

use std::f32::consts::FRAC_PI_2;

use relic_core::glam::Vec3;
use relic_core::{
    AmbientLight, Camera, DirectionalLight, Mesh, PerspectiveCamera, Scene, SphereGeometry,
    StandardMaterial, StrandParams,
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

fn build_sphere_scene(mat: StandardMaterial) -> Scene {
    let mut scene = Scene::new()
        .with_background(0x040406)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.25))
        .with_directional_light(DirectionalLight::new(Vec3::new(0.15, 0.75, 0.65), 1.4));
    scene.add_mesh(Mesh::new(SphereGeometry::new(1.15, 48), mat));
    scene
}

fn render_rgba(
    gpu: &GpuContext,
    renderer: &mut Renderer,
    target: &OffscreenTarget,
    scene: &Scene,
) -> Vec<u8> {
    let camera: Camera = PerspectiveCamera::new(0.65, target.aspect(), 0.1, 40.0)
        .look_at(Vec3::new(0.0, 0.0, 4.0), Vec3::ZERO)
        .into();
    renderer.render(&gpu.device, &gpu.queue, scene, &camera, target);
    target
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("read strand test framebuffer")
}

#[test]
fn dual_lobe_strand_shifts_highlights_and_adds_tinted_secondary_band() {
    let Some(gpu) = gpu() else { return };
    let (w, h) = (160, 160);
    let target = OffscreenTarget::new(&gpu.device, w, h, TargetFormats::default());
    let mut renderer = Renderer::new(&gpu.device, target.formats());

    // Vertical strand tangent (`FRAC_PI_2`) so shifting along the normal moves the horizontal
    // highlight band vertically across the sphere.
    let neg_shift = StandardMaterial::dielectric_hex(0x3a2c24, 0.45).with_strand(
        StrandParams::hair(-0.35, 0.82, 0xffb830)
            .with_secondary_shift(-0.35)
            .with_secondary_strength(0.0)
            .with_tangent_rotation(FRAC_PI_2),
    );
    let pos_shift = StandardMaterial::dielectric_hex(0x3a2c24, 0.45).with_strand(
        StrandParams::hair(0.35, 0.82, 0xffb830)
            .with_secondary_shift(0.35)
            .with_secondary_strength(0.0)
            .with_tangent_rotation(FRAC_PI_2),
    );
    let dual_tinted = StandardMaterial::dielectric_hex(0x3a2c24, 0.45).with_strand(
        StrandParams::hair(-0.22, 0.84, 0xffb830)
            .with_secondary_shift(0.34)
            .with_secondary_gloss(0.55)
            .with_secondary_strength(1.35)
            .with_tangent_rotation(FRAC_PI_2),
    );

    let rgba_neg = render_rgba(&gpu, &mut renderer, &target, &build_sphere_scene(neg_shift));
    let rgba_pos = render_rgba(&gpu, &mut renderer, &target, &build_sphere_scene(pos_shift));
    let rgba_dual = render_rgba(
        &gpu,
        &mut renderer,
        &target,
        &build_sphere_scene(dual_tinted),
    );

    let highlight_y_centroid = |rgba: &[u8]| -> f64 {
        let mut wy = 0.0_f64;
        let mut wsum = 0.0_f64;
        for y in 25..(h - 25) {
            for x in 35..(w - 35) {
                let idx = ((y * w + x) * 4) as usize;
                let lum = 0.2126 * rgba[idx] as f64
                    + 0.7152 * rgba[idx + 1] as f64
                    + 0.0722 * rgba[idx + 2] as f64;
                if lum > 70.0 {
                    let excess = lum - 70.0;
                    wy += y as f64 * excess;
                    wsum += excess;
                }
            }
        }
        wy / wsum.max(1.0)
    };

    let y_neg = highlight_y_centroid(&rgba_neg);
    let y_pos = highlight_y_centroid(&rgba_pos);
    assert!(
        (y_neg - y_pos).abs() > 4.0,
        "expected tangent shift to move highlight band vertically: y_neg={y_neg:.2} y_pos={y_pos:.2}"
    );

    // Dual-lobe with warm golden secondary tint should add significant warm (R - B) energy.
    let warm_energy = |rgba: &[u8]| -> i64 {
        let mut sum = 0_i64;
        for y in 25..(h - 25) {
            for x in 25..(w - 25) {
                let idx = ((y * w + x) * 4) as usize;
                sum += rgba[idx] as i64 - rgba[idx + 2] as i64;
            }
        }
        sum
    };
    let warm_single = warm_energy(&rgba_neg);
    let warm_dual = warm_energy(&rgba_dual);
    assert!(
        warm_dual > warm_single + 8_000,
        "expected tinted secondary lobe to boost warm chroma: single={warm_single} dual={warm_dual}"
    );
}

#[test]
fn velvet_fuzz_boosts_grazing_rim_retro_reflection() {
    let Some(gpu) = gpu() else { return };
    let (w, h) = (160, 160);
    let target = OffscreenTarget::new(&gpu.device, w, h, TargetFormats::default());
    let mut renderer = Renderer::new(&gpu.device, target.formats());

    let no_fuzz = StandardMaterial::dielectric_hex(0x7a1020, 0.72)
        .with_rim(0.0)
        .with_strand(StrandParams::velvet(0.0).with_primary_strength(0.2));
    let lush_velvet = StandardMaterial::dielectric_hex(0x7a1020, 0.72)
        .with_rim(0.0)
        .with_sheen(0.85, 0.55, 0xff7088)
        .with_strand(StrandParams::velvet(1.5).with_primary_strength(0.2));

    let rgba_flat = render_rgba(&gpu, &mut renderer, &target, &build_sphere_scene(no_fuzz));
    let rgba_velvet = render_rgba(
        &gpu,
        &mut renderer,
        &target,
        &build_sphere_scene(lush_velvet),
    );

    // Measure average luminance in the grazing silhouette annulus (radius 44..62 px around center).
    let rim_luma = |rgba: &[u8]| -> f64 {
        let cx = w as f64 * 0.5;
        let cy = h as f64 * 0.5;
        let mut sum = 0.0_f64;
        let mut count = 0_u64;
        for y in 0..h {
            for x in 0..w {
                let dx = x as f64 - cx;
                let dy = y as f64 - cy;
                let r = (dx * dx + dy * dy).sqrt();
                if (44.0..=62.0).contains(&r) {
                    let idx = ((y * w + x) * 4) as usize;
                    sum += 0.2126 * rgba[idx] as f64
                        + 0.7152 * rgba[idx + 1] as f64
                        + 0.0722 * rgba[idx + 2] as f64;
                    count += 1;
                }
            }
        }
        sum / count.max(1) as f64
    };

    let flat_rim = rim_luma(&rgba_flat);
    let velvet_rim = rim_luma(&rgba_velvet);
    assert!(
        velvet_rim > flat_rim + 8.0,
        "expected velvet fuzz to brighten grazing rim retro-reflection: flat={flat_rim:.2} velvet={velvet_rim:.2}"
    );
}

#[test]
fn standard_and_anisotropic_non_strand_materials_stay_unaffected() {
    let Some(gpu) = gpu() else { return };
    let (w, h) = (128, 128);
    let target = OffscreenTarget::new(&gpu.device, w, h, TargetFormats::default());
    let mut renderer = Renderer::new(&gpu.device, target.formats());

    // Render a standard brushed metal (`FullPhysical`, non-strand) alone vs alongside an off-screen
    // strand sphere to verify zero state leak and identical shading.
    let metal = StandardMaterial::brushed_metal(0xd8c8b0, 0.24, 0.75);
    let solo = build_sphere_scene(metal);
    let rgba_solo = render_rgba(&gpu, &mut renderer, &target, &solo);

    let mut with_neighbor = build_sphere_scene(metal);
    with_neighbor.add_mesh(
        Mesh::new(
            SphereGeometry::new(0.5, 24),
            StandardMaterial::dielectric_hex(0x9b1020, 0.6).with_strand(StrandParams::velvet(1.4)),
        )
        .with_xyz(12.0, 0.0, 0.0),
    );
    let rgba_neighbor = render_rgba(&gpu, &mut renderer, &target, &with_neighbor);

    assert_eq!(
        rgba_solo, rgba_neighbor,
        "non-strand FullPhysical material pixels must be bit-identical"
    );
}
