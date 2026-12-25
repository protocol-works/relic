//! Terrain shading against the same shader fed with analytic slopes.

use std::sync::Arc;

use relic_core::DirectionalLight;

use super::*;
use crate::{GpuContext, OffscreenTarget};

const SIZE: u32 = 256;
/// The settings of the showcase terrain: tall for its width, so slopes are small per texel.
const WORLD: f32 = 2048.0;
const MAX_HEIGHT: f32 = 310.0;
const SAMPLES: u32 = 512;

/// The terrain shader with the slopes along X and Z given by WGSL expressions of `xz`.
fn analytic_shader(along_x: &str, along_z: &str) -> String {
    let mut found = 0;
    let lines: Vec<String> = wgsl::TERRAIN_WGSL
        .lines()
        .map(|line| {
            for (name, slope) in [("dhdx", along_x), ("dhdz", along_z)] {
                if line.trim_start().starts_with(&format!("let {name} =")) {
                    found += 1;
                    return format!("    let {name} = ({slope}) * eps;");
                }
            }
            line.to_owned()
        })
        .collect();
    assert_eq!(found, 2, "the shader decodes one slope per axis");
    lines.join("\n")
}

/// Height field of `height(x, z)` in world units, with `x` and `z` in `-WORLD / 2..=WORLD / 2`.
fn field(height: impl Fn(f32, f32) -> f32) -> Arc<HeightField> {
    let at = |i: u32| (i as f32 / (SAMPLES - 1) as f32 - 0.5) * WORLD;
    let samples = (0..SAMPLES * SAMPLES)
        .map(|i| height(at(i % SAMPLES), at(i / SAMPLES)) / MAX_HEIGHT)
        .collect();
    Arc::new(HeightField::new(SAMPLES, SAMPLES, samples))
}

/// A view from above of the middle of `field`, shaded by `shader` instead of the pass's own.
fn render(gpu: &GpuContext, field: &Arc<HeightField>, shader: Option<&str>) -> Vec<u8> {
    let (device, queue) = (&gpu.device, &gpu.queue);
    let formats = TargetFormats::single_sample();
    let mut pass = TerrainPass::new(device, formats);
    if let Some(source) = shader {
        pass.pipeline = create_pipeline(device, &pass.bind_group_layout, formats, None, source);
    }
    // One colour, so that only the normal changes the shading.
    let palette = relic_core::TerrainPalette::new()
        .with_sand_hex(0x808080)
        .with_grass_hex(0x808080)
        .with_rock_hex(0x808080)
        .with_snow_hex(0x808080);
    let terrain = TerrainConfig::new(Arc::clone(field))
        .with_world_size(WORLD)
        .with_max_height(MAX_HEIGHT)
        .with_palette(palette);
    let scene =
        Scene::new().with_directional_light(DirectionalLight::new(Vec3::new(0.76, 0.3, 0.5), 2.6));
    let camera = Camera::perspective(
        Vec3::new(0.0, 700.0, 1.0),
        Vec3::ZERO,
        Vec3::Y,
        0.8,
        1.0,
        1.0,
        4000.0,
    );
    let atlas = ShadowAtlas::with_size(device, 2);
    let target = OffscreenTarget::new(device, SIZE, SIZE, formats);
    pass.prepare(
        device,
        queue,
        &scene,
        &terrain,
        &camera,
        formats,
        &atlas,
        TerrainShadowInfo::default(),
        false,
    );
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    {
        let mut scene_pass = target.begin(&mut encoder, wgpu::Color::BLACK);
        pass.draw(&mut scene_pass);
    }
    queue.submit([encoder.finish()]);
    target.read_rgba(device, queue).expect("readback")
}

/// Largest difference and PSNR of two pictures.
fn compare(a: &[u8], b: &[u8]) -> (u8, f64) {
    let largest = a.iter().zip(b).map(|(a, b)| a.abs_diff(*b)).max();
    let sum: f64 = (a.iter().zip(b))
        .map(|(a, b)| f64::from(a.abs_diff(*b)).powi(2))
        .sum();
    let psnr = 10.0 * (255.0_f64.powi(2) * a.len() as f64 / sum.max(1e-9)).log10();
    (largest.unwrap_or(0), psnr)
}

/// Before: slopes were stored in eight bits, whose zero decoded to a tilt of two degrees along
/// both axes at these settings, in steps of four degrees.
#[test]
fn level_and_evenly_sloped_ground_shade_like_a_plane() {
    let Ok(gpu) = GpuContext::headless() else {
        return;
    };
    let ramp = 2.0_f32.to_radians().tan();
    for (what, slope) in [("level ground", 0.0), ("a two degree ramp", ramp)] {
        let ground = field(|x, _| 100.0 + slope * x);
        let analytic = analytic_shader(&format!("{slope:?}"), "0.0");
        let shaded = render(&gpu, &ground, None);
        let expected = render(&gpu, &ground, Some(&analytic));
        assert!(
            expected.iter().any(|v| (30..225).contains(v)),
            "{what} is lit"
        );
        let (largest, psnr) = compare(&shaded, &expected);
        println!("{what}: off by up to {largest}, {psnr:.1} dB");
        assert!(largest <= 1, "{what}: off by {largest}");
    }
}

#[test]
fn gentle_waves_shade_like_their_analytic_slope() {
    let Ok(gpu) = GpuContext::headless() else {
        return;
    };
    let ground = field(|x, z| 100.0 + 2.0 * (x * 0.02).sin() + 1.5 * (z * 0.03).cos());
    let analytic = analytic_shader("0.04 * cos(xz.x * 0.02)", "-0.045 * sin(xz.y * 0.03)");
    let shaded = render(&gpu, &ground, None);
    let expected = render(&gpu, &ground, Some(&analytic));
    let (largest, psnr) = compare(&shaded, &expected);
    println!("waves: off by up to {largest}, {psnr:.1} dB");
    assert!(psnr > 60.0, "{psnr} dB");
}
