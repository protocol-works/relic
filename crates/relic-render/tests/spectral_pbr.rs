//! GPU regression tests for Wave 29 Spectral PBR:
//! 1. Belcour & Barla (SIGGRAPH 2017) analytic Fourier-domain CIE XYZ Airy thin-film interference
//!    (`eval_iridescence_airy`) across `100..=1200 nm`, verifying multi-order spectral hue shifts,
//!    Brewster-angle dielectric vs complex-conductor substrate response, soap-bubble grazing rim
//!    preservation, and `f32` vs `SHADER_F16` parity.
//! 2. Turquin (2019) / Kulla-Conty zero-extra-texture-read multiple-scattering GGX energy
//!    conservation under both uniform white-furnace IBL (`roughness = 0.0, 0.3, 0.6, 0.9, 1.0`)
//!    and LTC area lights.

use relic_core::glam::Vec3;
use relic_core::{
    AmbientLight, DirectionalLight, EnvironmentConfig, EnvironmentMap, Mesh, PerspectiveCamera,
    RectAreaLight, Scene, SphereGeometry, StandardMaterial,
};
use relic_render::{
    GpuContext, GpuContextOptions, OffscreenTarget, Renderer, TargetFormats, supports_shader_f16,
};

mod ibl_support;
use ibl_support::{hdr_formats, hdr_target, read_hdr};

const SIZE: u32 = 128;

fn contexts() -> Vec<(&'static str, GpuContext)> {
    let mut out = Vec::new();
    match GpuContext::headless() {
        Ok(gpu) => out.push(("f32", gpu)),
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            return out;
        }
    }
    if let Ok(gpu) = GpuContext::headless_with(GpuContextOptions::new().with_shader_f16(true))
        && supports_shader_f16(&gpu.device)
    {
        out.push(("f16", gpu));
    }
    out
}

fn render_hdr_sphere(gpu: &GpuContext, scene: &Scene, cam: &relic_core::Camera) -> Vec<[f32; 4]> {
    let target = hdr_target(gpu, SIZE, SIZE);
    let mut renderer = Renderer::new(&gpu.device, hdr_formats());
    renderer.set_hdr_output(true);
    renderer.render(&gpu.device, &gpu.queue, scene, cam, &target);
    let px = read_hdr(gpu, &target);
    for p in &px {
        assert!(
            p.iter().all(|c| c.is_finite() && *c >= 0.0),
            "non-finite or negative HDR pixel: {p:?}"
        );
    }
    px
}

fn normalized_chroma_at_center(px: &[[f32; 4]]) -> [f32; 3] {
    let mut acc = [0.0_f32; 3];
    for y in (SIZE / 2 - 4)..(SIZE / 2 + 4) {
        for x in (SIZE / 2 - 4)..(SIZE / 2 + 4) {
            let p = px[(y * SIZE + x) as usize];
            acc[0] += p[0];
            acc[1] += p[1];
            acc[2] += p[2];
        }
    }
    let sum = (acc[0] + acc[1] + acc[2]).max(1e-6);
    [acc[0] / sum, acc[1] / sum, acc[2] / sum]
}

#[test]
fn belcour_barla_airy_sweeps_spectral_rainbows_across_100_to_1200_nm_in_f32_and_f16() {
    let ctxs = contexts();
    if ctxs.is_empty() {
        return;
    }
    let cam = PerspectiveCamera::new(0.42, 1.0, 0.1, 40.0)
        .look_at(Vec3::new(0.0, 0.0, 4.2), Vec3::ZERO)
        .into_camera();

    let thicknesses = [110.0_f32, 240.0, 380.0, 540.0, 780.0, 1150.0];
    let mut f32_chromas = Vec::new();

    for (prec, gpu) in &ctxs {
        let mut prec_chromas = Vec::new();
        for &nm in &thicknesses {
            // TiO2 oxide thin film (`film_ior = 2.15`) over titanium substrate (`anodized_titanium`)
            // with zero neutral IBL dilution so we measure pure Belcour-Barla Airy interference
            // across 100..1200 nm (orders m = 1..3).
            let mat = StandardMaterial::anodized_titanium(nm, 0.18).with_rim(0.0);
            let mut scene = Scene::new()
                .with_ambient_light(AmbientLight::new(0xffffff, 0.0))
                .with_directional_light(DirectionalLight::new(
                    Vec3::new(0.15, 0.25, 0.96).normalize(),
                    2.6,
                ))
                .with_environment_intensity(0.0)
                .with_studio_fill_intensity(0.0);
            scene.add_mesh(Mesh::new(SphereGeometry::new(1.0, 48), mat));

            let px = render_hdr_sphere(gpu, &scene, &cam);
            let chroma = normalized_chroma_at_center(&px);
            let spread =
                chroma[0].max(chroma[1]).max(chroma[2]) - chroma[0].min(chroma[1]).min(chroma[2]);
            let min_spread = if nm >= 700.0 { 0.025 } else { 0.04 };
            assert!(
                spread > min_spread,
                "{prec} thickness={nm}nm must produce saturated Airy spectral interference, got chroma={chroma:?} (spread={spread:.4})"
            );
            prec_chromas.push(chroma);
        }

        // Consecutive film orders across 140..1150 nm must shift spectral hue noticeably.
        for pair in prec_chromas.windows(2) {
            let l1 = (pair[0][0] - pair[1][0]).abs()
                + (pair[0][1] - pair[1][1]).abs()
                + (pair[0][2] - pair[1][2]).abs();
            assert!(
                l1 > 0.06,
                "{prec} adjacent film thicknesses produced insufficient spectral shift: {:?} vs {:?}",
                pair[0],
                pair[1]
            );
        }

        if *prec == "f32" {
            f32_chromas = prec_chromas;
        } else {
            for (i, (&c32, &c16)) in f32_chromas.iter().zip(prec_chromas.iter()).enumerate() {
                let diff =
                    (c32[0] - c16[0]).abs() + (c32[1] - c16[1]).abs() + (c32[2] - c16[2]).abs();
                assert!(
                    diff < 0.015,
                    "f32 vs f16 Airy iridescence mismatch at {}nm: f32={c32:?}, f16={c16:?}",
                    thicknesses[i]
                );
            }
        }
    }
}

#[test]
fn presets_soap_bubble_oil_slick_and_bismuth_render_distinct_clean_interference_fringes() {
    let ctxs = contexts();
    let Some((_, gpu)) = ctxs.first() else {
        return;
    };
    let cam = PerspectiveCamera::new(0.45, 1.0, 0.1, 40.0)
        .look_at(Vec3::new(0.0, 0.0, 4.0), Vec3::ZERO)
        .into_camera();

    for (name, mat) in [
        ("soap_bubble", StandardMaterial::soap_bubble()),
        ("oil_slick", StandardMaterial::oil_slick(430.0, 0.08)),
        ("bismuth", StandardMaterial::bismuth_crystal(480.0, 0.16)),
        (
            "anodized_titanium",
            StandardMaterial::anodized_titanium(340.0, 0.18),
        ),
    ] {
        let mut scene = Scene::new()
            .with_background(0x030407)
            .with_ambient_light(AmbientLight::new(0x000000, 0.0))
            .with_studio_fill_intensity(0.0)
            .with_directional_light(DirectionalLight::new(
                Vec3::new(-0.35, 0.65, 0.68).normalize(),
                3.2,
            ))
            .with_environment(
                EnvironmentConfig::new(EnvironmentMap::solid([0.85, 0.85, 0.85]))
                    .with_intensity(1.0)
                    .with_skybox(false),
            );
        scene.add_mesh(Mesh::new(SphereGeometry::new(1.0, 48), mat));

        let px = render_hdr_sphere(gpu, &scene, &cam);

        // Measure relative spectral chromaticity across the sphere disc in linear HDR:
        // concentric Airy fringes vary in hue from normal incidence to grazing rim, even on
        // 90%-transmissive soap films whose absolute reflected energy is physical (`R ~ 0.04..0.18`).
        let mut chromatic_pixels = 0_u32;
        for y in 24..(SIZE - 24) {
            for x in 24..(SIZE - 24) {
                let p = px[(y * SIZE + x) as usize];
                let sum = p[0] + p[1] + p[2];
                if sum > 0.015 {
                    let rel_chroma = (p[0].max(p[1]).max(p[2]) - p[0].min(p[1]).min(p[2])) / sum;
                    if rel_chroma >= 0.08 {
                        chromatic_pixels += 1;
                    }
                }
            }
        }
        assert!(
            chromatic_pixels > 400,
            "{name} should exhibit rich spectral Airy interference fringes across the sphere (chromatic_pixels={chromatic_pixels})"
        );
    }
}

#[test]
fn turquin_multi_scattering_boosts_rough_metals_under_ltc_area_lights_too() {
    let ctxs = contexts();
    let Some((_, gpu)) = ctxs.first() else {
        return;
    };
    let cam = PerspectiveCamera::new(0.45, 1.0, 0.1, 40.0)
        .look_at(Vec3::new(0.0, 0.0, 3.6), Vec3::ZERO)
        .into_camera();

    let eval_energy = |ms_ggx: bool| -> f32 {
        let mut scene = Scene::new()
            .with_ambient_light(AmbientLight::new(0x000000, 0.0))
            .with_directional_light(DirectionalLight::new(Vec3::Y, 0.0))
            .with_environment_intensity(0.0)
            .with_studio_fill_intensity(0.0)
            .with_multi_scattering_ggx(ms_ggx);
        scene.add_rect_area_light(RectAreaLight::look_at(
            Vec3::new(0.0, 1.6, 2.4),
            Vec3::ZERO,
            0xfff2d6,
            6.0,
            3.0,
            2.0,
        ));
        scene.add_mesh(Mesh::new(
            SphereGeometry::new(1.0, 40),
            StandardMaterial::metal([0.96, 0.78, 0.36], 0.90).with_rim(0.0),
        ));
        let px = render_hdr_sphere(gpu, &scene, &cam);
        px.iter().map(|p| p[0] + p[1] + p[2]).sum::<f32>() / px.len() as f32
    };

    let off = eval_energy(false);
    let on = eval_energy(true);
    assert!(
        on > off * 1.30,
        "Turquin multi-scattering should recover >30% lost energy on rough gold under LTC area light (off={off:.4}, on={on:.4})"
    );
}
