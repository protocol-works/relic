//! GPU tests for `EffectComposer::reset_taa_history`: after it, the next frame is the one a
//! composer that has drawn nothing yet would draw, whichever effects accumulate over frames and
//! whether or not TAA is on.
//!
//! Skips (passes) when no GPU adapter is available, e.g. on CI runners or in sandboxes.

use relic_core::glam::Vec3;
use relic_core::{
    AmbientLight, BoxGeometry, Camera, DirectionalLight, Mesh, Scene, StandardMaterial,
};
#[cfg(feature = "compute")]
use relic_render::FroxelFogConfig;
use relic_render::{GpuContext, PostProcessConfig, SsaoConfig, TaaConfig};
#[cfg(feature = "postfx-extended")]
use relic_render::{LightShaftConfig, SsrConfig};

mod taa_support;

use taa_support::*;

/// Frames drawn before the cut, enough for every history to settle.
const BEFORE: usize = 12;

/// A low wall, a floor and two blocks under a shadow-casting sun of `sun` strength.
fn room(sun: f32) -> Scene {
    let mut scene = Scene::new()
        .with_background(0x304050)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.5))
        .with_directional_light(
            DirectionalLight::new(Vec3::new(0.4, 0.8, 0.5), sun).with_cast_shadow(true),
        );
    let matte = StandardMaterial::new([0.7, 0.6, 0.5], 0.0, 0.9);
    let glossy = StandardMaterial::new([0.5, 0.5, 0.5], 0.0, 0.2);
    for (size, at, material) in [
        ([6.0, 0.2, 6.0], [0.0, -1.1, 0.0], glossy),
        ([6.0, 1.6, 0.2], [0.0, -0.3, -1.5], matte),
        ([0.8, 1.2, 0.8], [-0.7, -0.4, -0.6], matte),
        ([0.5, 0.5, 0.5], [0.5, -0.75, 0.2], matte),
    ] {
        scene.add_mesh(
            Mesh::new(BoxGeometry::new(size[0], size[1], size[2]), material)
                .with_xyz(at[0], at[1], at[2]),
        );
    }
    scene
}

/// Draws `before` for a while, resets, and draws `after` from the same eye. Returns whether that
/// differs from `after` drawn by a composer that has no past.
fn past_shows_after_reset(
    gpu: &GpuContext,
    name: &str,
    config: PostProcessConfig,
    cam: &Camera,
    (before, after): (&Scene, &Scene),
) -> bool {
    let fresh = Rig::new(gpu, W, H, 1).render(after, cam, config);
    let cut = |reset: bool| {
        let mut rig = Rig::new(gpu, W, H, 1);
        for _ in 0..BEFORE {
            rig.render(before, cam, config);
        }
        if reset {
            rig.composer.reset_taa_history();
        }
        rig.render(after, cam, config)
    };
    assert!(
        cut(false).max_error(&fresh) > 0.0,
        "{name}: without a reset the frames before must show, or this test checks nothing"
    );
    cut(true).max_error(&fresh) > 0.0
}

#[test]
fn a_reset_starts_every_accumulating_effect_over() {
    let Some(gpu) = gpu() else { return };
    let ssao = SsaoConfig::default()
        .with_radius(0.5)
        .with_intensity(1.0)
        .with_temporal(true);
    let mut effects = vec![
        ("ssao", bare().with_ssao(ssao)),
        ("half-res ssao", bare().with_ssao(ssao.with_half_res(true))),
        (
            "vbgi",
            bare().with_ssao(ssao.with_half_res(true).with_vbgi(true)),
        ),
        (
            "taa over ssao",
            bare().with_ssao(ssao).with_taa(TaaConfig::new()),
        ),
    ];
    #[cfg(feature = "postfx-extended")]
    effects.extend([
        (
            "light shafts",
            bare().with_light_shafts(
                LightShaftConfig::new()
                    .with_intensity(0.6)
                    .with_density(0.08)
                    .with_temporal(true),
            ),
        ),
        (
            "ssr",
            bare().with_ssr(SsrConfig::new().with_intensity(1.0).with_temporal(true)),
        ),
    ]);
    let (cam, before, after) = (camera(), room(6.0), room(1.5));
    let leaking: Vec<&str> = effects
        .into_iter()
        .filter(|(name, config)| {
            past_shows_after_reset(&gpu, name, *config, &cam, (&before, &after))
        })
        .map(|(name, _)| name)
        .collect();
    assert!(
        leaking.is_empty(),
        "frames before the reset show in the one after it: {leaking:?}"
    );
}

#[cfg(feature = "compute")]
#[test]
fn a_reset_starts_froxel_fog_over() {
    let Ok(gpu) = GpuContext::headless_compute() else {
        return;
    };
    let fog = FroxelFogConfig::new()
        .with_density(0.12)
        .with_max_distance(20.0);
    let config = bare().with_froxel_fog(fog);
    assert!(
        !past_shows_after_reset(
            &gpu,
            "froxel fog",
            config,
            &camera(),
            (&room(6.0), &room(1.5))
        ),
        "fog from before the reset shows after it"
    );
}
