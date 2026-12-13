//! GPU tests for [`EffectComposer`]'s film grain and vignette on the tone-mapping composite.
//!
//! Skips (passes) when no GPU adapter is available, e.g. on CI runners or in sandboxes.

use std::f32::consts::FRAC_PI_2;

use relic_core::OrthographicCamera;
use relic_core::glam::{Quat, Vec3};
use relic_render::{
    EffectComposer, FilmGrainConfig, GpuContext, InstanceData, InstancedMeshPass, Lighting,
    OffscreenTarget, PostProcessConfig, TargetFormats, ToneMapping, VignetteConfig,
};

const W: u32 = 96;
const H: u32 = 64;

fn gpu() -> Option<GpuContext> {
    match GpuContext::headless() {
        Ok(gpu) => Some(gpu),
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            None
        }
    }
}

/// Post-processing reduced to a clamp, so a flat input stays flat until an effect touches it.
fn bare() -> PostProcessConfig {
    PostProcessConfig::new()
        .without_ssao()
        .without_bloom()
        .without_fxaa()
        .with_tone_mapping(ToneMapping::None)
}

/// Renders a frame-filling flat gray quad through `config` and returns the RGBA bytes.
fn render(gpu: &GpuContext, config: PostProcessConfig) -> Vec<u8> {
    let target = OffscreenTarget::new(
        &gpu.device,
        W,
        H,
        TargetFormats {
            samples: 1,
            ..TargetFormats::default()
        },
    );
    let camera =
        OrthographicCamera::new(1.0, 1.0, 0.1, 10.0).look_at(Vec3::new(0.0, 0.0, 5.0), Vec3::ZERO);
    let mut composer = EffectComposer::with_config(&gpu.device, W, H, 1, config);
    let mut planes = InstancedMeshPass::planes(&gpu.device, composer.hdr_formats(), 1);
    let quad = [InstanceData::new(
        Vec3::ZERO,
        Vec3::splat(8.0),
        Quat::from_rotation_x(FRAC_PI_2),
        [0.2, 0.2, 0.2],
    )
    .emissive()
    .unfogged()];
    planes.upload(&gpu.queue, &camera, &Lighting::default(), &quad);

    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    {
        let mut pass = composer.begin_hdr(&mut encoder, wgpu::Color::BLACK);
        planes.draw(&mut pass);
    }
    composer.encode_post(&gpu.device, &gpu.queue, &mut encoder, &camera, &target);
    gpu.queue.submit([encoder.finish()]);
    target.read_rgba(&gpu.device, &gpu.queue).expect("readback")
}

fn red(rgba: &[u8], x: u32, y: u32) -> i32 {
    i32::from(rgba[((y * W + x) * 4) as usize])
}

/// The frame as RGBA pixels.
fn pixels(rgba: &[u8]) -> &[[u8; 4]] {
    rgba.as_chunks::<4>().0
}

fn mean_red(rgba: &[u8]) -> f32 {
    pixels(rgba).iter().map(|p| f32::from(p[0])).sum::<f32>() / (W * H) as f32
}

#[test]
fn disabled_grain_and_vignette_leave_the_output_byte_identical() {
    let Some(gpu) = gpu() else { return };
    // Strong parameters that would be obvious if a disabled effect leaked through.
    let off = |config: PostProcessConfig| {
        config
            .with_film_grain(FilmGrainConfig::disabled().with_intensity(0.5).with_seed(9))
            .with_vignette(VignetteConfig::disabled().with_intensity(1.0))
    };
    for base in [bare(), PostProcessConfig::new()] {
        assert_eq!(render(&gpu, base), render(&gpu, off(base)));
    }
}

#[test]
fn vignette_darkens_toward_the_corners_and_spares_the_center() {
    let Some(gpu) = gpu() else { return };
    let base = render(&gpu, bare());
    let soft = render(&gpu, bare().with_vignette(VignetteConfig::new()));
    let (cx, cy) = (W / 2, H / 2);

    assert_eq!(red(&soft, cx, cy), red(&base, cx, cy), "center untouched");
    let along_diagonal: Vec<i32> = (0..=4)
        .map(|i| red(&soft, cx - i * (cx - 1) / 4, cy - i * (cy - 1) / 4))
        .collect();
    assert!(
        along_diagonal.windows(2).all(|w| w[1] <= w[0]),
        "brightness never rises toward the corner: {along_diagonal:?}"
    );
    assert!(
        red(&soft, 0, 0) < red(&base, 0, 0) - 20,
        "corner darkened: {} vs {}",
        red(&soft, 0, 0),
        red(&base, 0, 0)
    );
    // The falloff follows the frame: all four corners match.
    for (x, y) in [(W - 1, 0), (0, H - 1), (W - 1, H - 1)] {
        assert!((red(&soft, x, y) - red(&soft, 0, 0)).abs() <= 1);
    }

    let hard = VignetteConfig::new()
        .with_intensity(1.0)
        .with_radius(0.2)
        .with_softness(0.3);
    let hard = render(&gpu, bare().with_vignette(hard));
    assert!(
        red(&hard, 0, 0) <= 1,
        "full intensity reaches black past the falloff"
    );
    assert_eq!(red(&hard, cx, cy), red(&base, cx, cy));
}

#[test]
fn grain_is_zero_mean_bounded_noise_fixed_by_its_seed() {
    let Some(gpu) = gpu() else { return };
    let base = render(&gpu, bare());
    let grain = FilmGrainConfig::new().with_intensity(0.1);
    let a = render(&gpu, bare().with_film_grain(grain));

    assert_eq!(
        a,
        render(&gpu, bare().with_film_grain(grain)),
        "the same seed gives the same grain on every frame"
    );
    assert_ne!(
        a,
        render(&gpu, bare().with_film_grain(grain.with_seed(1))),
        "a new seed gives new grain"
    );

    let changed = pixels(&a)
        .iter()
        .zip(pixels(&base))
        .filter(|(g, b)| g[0] != b[0])
        .count();
    assert!(
        changed > (W * H / 2) as usize,
        "grain touches most pixels: {changed}"
    );
    assert!(
        (mean_red(&a) - mean_red(&base)).abs() < 1.5,
        "grain keeps the average brightness: {} vs {}",
        mean_red(&a),
        mean_red(&base)
    );
    // Intensity 0.1 is at most 0.1 of the 8-bit display range either way.
    let peak = pixels(&a)
        .iter()
        .zip(pixels(&base))
        .map(|(g, b)| g[0].abs_diff(b[0]))
        .max()
        .unwrap_or(0);
    assert!((8..=27).contains(&peak), "peak deviation {peak}");
    assert!(
        pixels(&a).iter().all(|p| p[0] == p[1] && p[1] == p[2]),
        "grain is monochrome"
    );

    // Coarser cells repeat the same value across each cell.
    let coarse = render(&gpu, bare().with_film_grain(grain.with_size_px(4.0)));
    for y in (0..H).step_by(4) {
        for x in (0..W).step_by(4) {
            assert_eq!(red(&coarse, x, y), red(&coarse, x + 3, y + 3));
        }
    }
}

#[test]
fn grain_on_a_flat_field_passes_through_fxaa_and_smaa_unchanged() {
    let Some(gpu) = gpu() else { return };
    let grain = FilmGrainConfig::new().with_intensity(0.1);
    let plain = render(&gpu, bare().with_film_grain(grain));
    // Anti-aliasing reads grain-free luma, so a flat field passes through untouched.
    let fxaa = render(&gpu, bare().with_fxaa(true).with_film_grain(grain));
    assert_eq!(plain, fxaa);
    let smaa = bare()
        .with_smaa(relic_render::SmaaConfig::new())
        .with_film_grain(grain);
    assert_eq!(plain, render(&gpu, smaa));
}
