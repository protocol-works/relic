//! GPU tests for the post stages around a temporal upscale: with SSAO, light shafts and bloom on,
//! a converged half-resolution upscale stays as close to native TAA as it does without them, and
//! bloom keeps its reach and brightness although its pyramid starts at half the internal size.
//!
//! Skips (passes) when no GPU adapter is available, e.g. on CI runners or in sandboxes.

use relic_core::glam::Vec3;
use relic_core::{
    AmbientLight, BoxGeometry, Camera, DirectionalLight, Mesh, PerspectiveCamera, PlaneGeometry,
    Scene, StandardMaterial,
};
use relic_render::{
    BloomConfig, LightShaftConfig, PostProcessConfig, SsaoConfig, TaaConfig, ToneMapping,
};

mod taa_support;

use taa_support::*;

/// A sunlit floor behind a row of pillars, a block in a corner and a glowing bar: shafts form
/// between the pillars, SSAO darkens the corner and bloom spreads around the bar.
fn courtyard() -> Scene {
    let stone = StandardMaterial::dielectric_hex(0x8d8a84, 0.85);
    let mut scene = Scene::new()
        .with_background(0x05070b)
        .with_ambient_light(AmbientLight::new(0xa8b8d8, 0.3))
        .with_directional_light(
            DirectionalLight::new(Vec3::new(-1.0, 0.8, -0.4), 2.0)
                .with_csm(3, 20.0)
                .with_cast_shadow(true),
        );
    scene.add_mesh(Mesh::new(PlaneGeometry::new(12.0, 12.0), stone));
    scene.add_mesh(Mesh::new(BoxGeometry::new(6.0, 3.0, 0.3), stone).with_xyz(0.0, 1.5, -2.5));
    for i in 0..6 {
        scene.add_mesh(Mesh::new(BoxGeometry::new(0.3, 3.0, 0.4), stone).with_xyz(
            -2.5,
            1.5,
            -2.0 + i as f32 * 0.8,
        ));
    }
    scene.add_mesh(Mesh::new(BoxGeometry::new(0.8, 0.8, 0.8), stone).with_xyz(1.2, 0.4, -1.9));
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(1.2, 0.08, 0.08),
            StandardMaterial::emissive_hex(0xffd9a0, 6.0),
        )
        .with_xyz(-0.2, 1.6, -2.2),
    );
    scene
}

fn view() -> Camera {
    PerspectiveCamera::new(0.9, W as f32 / H as f32, 0.1, 30.0)
        .look_at(Vec3::new(1.5, 1.6, 3.5), Vec3::new(-0.6, 1.0, -2.0))
        .into_camera()
}

/// Linear output with no anti-aliasing but TAA's, so displayed means compare.
fn plain() -> PostProcessConfig {
    PostProcessConfig::new()
        .without_ssao()
        .without_bloom()
        .without_fxaa()
        .with_tone_mapping(ToneMapping::None)
        .with_exposure(0.6)
}

fn bloom() -> BloomConfig {
    BloomConfig::default()
        .with_threshold(0.9)
        .with_intensity(0.5)
}

/// SSAO, light shafts and bloom on top of [`plain`].
fn heavy() -> PostProcessConfig {
    plain()
        .with_ssao(SsaoConfig::default().with_radius(0.5).with_intensity(1.2))
        .with_light_shafts(
            LightShaftConfig::new()
                .with_intensity(0.8)
                .with_density(0.06)
                .with_max_distance(12.0),
        )
        .with_bloom(bloom())
}

/// The converged image of `post` natively and upscaled from half resolution.
fn native_and_upscaled(gpu: &relic_render::GpuContext, post: PostProcessConfig) -> (Frame, Frame) {
    let (scene, cam) = (courtyard(), view());
    let (native, _) =
        Rig::new(gpu, W, H, 1).converge(&scene, &cam, post.with_taa(TaaConfig::new()));
    let mut rig = Rig::new(gpu, W, H, 1);
    rig.composer.set_render_scale(0.5);
    let upscaled = post.with_taa(TaaConfig::new().with_upscaling(true));
    let (frame, _) = rig.converge(&scene, &cam, upscaled);
    assert!(rig.composer.taa_upscaling());
    (native, frame)
}

#[test]
fn upscaling_with_ssao_shafts_and_bloom_stays_close_to_native_taa() {
    let Some(gpu) = gpu() else { return };
    let error = |post: PostProcessConfig| {
        let (native, upscaled) = native_and_upscaled(&gpu, post);
        upscaled.error(&native)
    };
    let without = error(plain());
    let screen_space = error(heavy().without_bloom());
    let with = error(heavy());
    eprintln!(
        "50% upscaled vs native TAA, mean luma difference: {without:.5} without post effects, \
         {screen_space:.5} with SSAO and shafts, {with:.5} with bloom too"
    );
    // SSAO and shafts run on the half-resolution scene; bloom's pyramid starts at half of it.
    assert!(
        screen_space < without + 0.006,
        "SSAO and shafts: {screen_space}"
    );
    assert!(
        with < screen_space + 0.0025,
        "bloom: {with} vs {screen_space}"
    );
}

#[test]
fn upscaled_bloom_keeps_its_reach_and_brightness() {
    let Some(gpu) = gpu() else { return };
    // Exposed so that the bar itself stays below display white and no glow is clipped away.
    let dim = plain().with_exposure(0.15);
    let (native_plain, upscaled_plain) = native_and_upscaled(&gpu, dim);
    let (native_bloom, upscaled_bloom) = native_and_upscaled(&gpu, dim.with_bloom(bloom()));
    // What bloom adds to each image.
    let glow = |with: &Frame, without: &Frame| {
        let rgb = with
            .rgb
            .iter()
            .zip(&without.rgb)
            .map(|(a, b)| [0, 1, 2].map(|c| (a[c] - b[c]).max(0.0)))
            .collect();
        Frame { width: W, rgb }
    };
    let native = glow(&native_bloom, &native_plain);
    let upscaled = glow(&upscaled_bloom, &upscaled_plain);
    let ratio = upscaled.energy() / native.energy();
    let error = upscaled.error(&native);
    eprintln!(
        "bloom upscaled vs native: energy ratio {ratio:.4}, mean difference {error:.5} (mean \
         native glow {:.5})",
        native.energy() / (W * H) as f32
    );
    assert!(native.energy() > 0.001 * (W * H) as f32, "the bar blooms");
    assert!((0.85..1.15).contains(&ratio), "bloom energy ratio {ratio}");
    // Its finest level is left out, so the glow is a little softer close to the bar.
    assert!(
        error < 0.3 * native.energy() / (W * H) as f32,
        "bloom differs by {error}"
    );
}
