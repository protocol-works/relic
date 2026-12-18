//! Dedicated Screen-Space Reflections (`SsrConfig`) GPU benchmark at `1280×800` and `2560×1440`
//! (`1×` and `4×` MSAA, FXAA and TAA), measuring full-frame median/mean/p90 `ms/frame` and
//! per-pass GPU timestamp medians (`ssr surface`, `ssr`, `sum of passes`) via `--ssr-only`.

use std::collections::BTreeMap;

use relic_core::Texture2D;
use relic_render::{GpuTimings, SsrConfig};

use super::*;

#[derive(Default)]
struct PassSamples {
    order: Vec<&'static str>,
    samples: BTreeMap<&'static str, Vec<f64>>,
    totals: Vec<f64>,
}

impl PassSamples {
    fn record(&mut self, timings: &GpuTimings) {
        for &(name, ms) in timings.passes() {
            if !self.samples.contains_key(name) {
                self.order.push(name);
            }
            self.samples.entry(name).or_default().push(ms);
        }
        self.totals.push(timings.total_ms());
    }
}

fn print_pass_medians(passes: &PassSamples) {
    if passes.totals.is_empty() {
        println!("          GPU per-pass timings unavailable (no timestamp queries)");
        return;
    }
    for name in &passes.order {
        let ms = Stats::from_samples(&passes.samples[name]);
        println!("          {name:<24}: median {:7.3} ms", ms.median);
    }
    let total = Stats::from_samples(&passes.totals);
    println!(
        "          {:<24}: median {:7.3} ms ({} frames)",
        "sum of passes",
        total.median,
        passes.totals.len()
    );
}

/// Builds a 196-prop PBR scene over a rough normal-mapped & roughness-mapped stone tile floor
/// viewed at a realistic grazing angle so SSR traces across ~65% of the viewport.
fn build_ssr_bench_scene(aspect: f32) -> (Scene, Camera, NodeId) {
    let (mut scene, _cam, _outlined) = build_synthetic_128_light_pbr_scene(24);
    let side = 128_u32;
    let mut normal_rgba = Vec::with_capacity((side * side * 4) as usize);
    let mut rough_rgba = Vec::with_capacity((side * side * 4) as usize);
    for y in 0..side {
        for x in 0..side {
            let u = x as f32 / side as f32;
            let v = y as f32 / side as f32;
            let tile_x = (u * 4.0).fract();
            let tile_y = (v * 4.0).fract();
            let seam = tile_x.min(1.0 - tile_x).min(tile_y.min(1.0 - tile_y));
            let nx = ((u * TAU * 4.0).sin() * 0.14).clamp(-1.0, 1.0);
            let ny = ((v * TAU * 4.0).cos() * 0.14).clamp(-1.0, 1.0);
            let nz = (1.0 - nx * nx - ny * ny).max(0.0).sqrt();
            let h = if seam < 0.04 { 0.2 } else { 0.85 };
            normal_rgba.extend_from_slice(&[
                ((nx * 0.5 + 0.5) * 255.0) as u8,
                ((ny * 0.5 + 0.5) * 255.0) as u8,
                ((nz * 0.5 + 0.5) * 255.0) as u8,
                (h * 255.0) as u8,
            ]);
            let puddle = ((u * TAU * 2.0).sin() * (v * TAU * 2.0).cos()) * 0.5 + 0.5;
            let rough = if seam < 0.04 {
                0.52
            } else {
                0.10 + 0.28 * puddle
            };
            let rg = (rough.clamp(0.04, 1.0) * 255.0) as u8;
            rough_rgba.extend_from_slice(&[255, rg, 255, 255]);
        }
    }
    let normal_id =
        scene.add_texture(Texture2D::from_linear_rgba8(side, side, normal_rgba).with_anisotropy(8));
    let rough_id =
        scene.add_texture(Texture2D::from_linear_rgba8(side, side, rough_rgba).with_anisotropy(8));
    let floor_node = scene.meshes()[0].node;
    if let Some(mat) = scene.material_mut(floor_node) {
        *mat = StandardMaterial::dielectric_hex(0x222938, 1.0)
            .with_metallic(0.18)
            .with_normal_map(normal_id)
            .with_normal_scale(0.85)
            .with_roughness_map(rough_id)
            .with_uv_scale(14.0, 14.0);
    }
    let mover = scene.meshes()[1].node;
    let camera = PerspectiveCamera::new(0.78, aspect, 0.2, 120.0)
        .look_at(Vec3::new(0.0, 3.4, 14.5), Vec3::new(0.0, 0.7, -1.5))
        .into_camera();
    (scene, camera, mover)
}

fn bench_ssr_case(
    gpu: &GpuContext,
    size: (u32, u32),
    msaa_samples: u32,
    post: PostProcessConfig,
    gpu_timings: bool,
) -> Result<(Stats, PassSamples), Box<dyn Error>> {
    let (mut scene, camera, mover) = build_ssr_bench_scene(size.0 as f32 / size.1 as f32);
    let out_formats = TargetFormats {
        samples: 1,
        ..TargetFormats::default()
    };
    let output = OffscreenTarget::new(&gpu.device, size.0, size.1, out_formats);
    let mut composer = EffectComposer::with_config(&gpu.device, size.0, size.1, msaa_samples, post);
    let mut renderer = Renderer::new(&gpu.device, composer.hdr_target().formats());
    if gpu_timings {
        renderer.set_gpu_timings(&gpu.queue, true);
    }

    let mut samples_ms = Vec::with_capacity(GPU_SAMPLE_FRAMES);
    let mut passes = PassSamples::default();
    let mut last_timed = 0;
    for frame in 0..GPU_WARMUP_FRAMES + GPU_SAMPLE_FRAMES {
        if let Some(t) = scene.transform_mut(mover) {
            t.position.y = 0.62 + 0.25 * (frame as f32 * 0.12).sin();
        }
        let camera_rot = (frame as f32 * 0.015).sin() * 0.04;
        let mut cam = camera;
        cam.eye.x = camera_rot * 3.0;

        let t0 = Instant::now();
        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("bench-ssr-frame"),
            });
        renderer.encode_with_composer(
            &mut composer,
            &gpu.device,
            &gpu.queue,
            &mut enc,
            &scene,
            &cam,
            &output,
        );
        gpu.queue.submit([enc.finish()]);
        gpu.device.poll(wgpu::PollType::wait_indefinitely())?;
        if frame >= GPU_WARMUP_FRAMES {
            samples_ms.push(t0.elapsed().as_secs_f64() * 1_000.0);
            if let Some(t) = renderer.gpu_timings().filter(|t| t.frame() > last_timed) {
                last_timed = t.frame();
                passes.record(t);
            }
        }
    }
    Ok((Stats::from_samples(&samples_ms), passes))
}

/// Runs the SSR benchmark matrix across `1280×800` and `2560×1440` (`1×` and `4×` MSAA, FXAA and TAA).
pub(crate) fn bench_ssr(gpu: &GpuContext, gpu_timings: bool) -> Result<(), Box<dyn Error>> {
    println!("=== Screen-Space Reflections (SSR) Benchmark ===");
    let base = pbr_bench_postfx();
    let ssr = base.with_ssr(
        SsrConfig::new()
            .with_max_distance(18.0)
            .with_max_roughness(0.6),
    );
    let ssr_taa = ssr.with_fxaa(false).with_taa(TaaConfig::new());

    for (label, size, samples, post) in [
        ("1280x800  1x MSAA (SSR off)     ", (1280, 800), 1, base),
        ("1280x800  1x MSAA (SSR on)      ", (1280, 800), 1, ssr),
        ("1280x800  1x MSAA (SSR + TAA)   ", (1280, 800), 1, ssr_taa),
        ("1280x800  4x MSAA (SSR on)      ", (1280, 800), 4, ssr),
        ("2560x1440 1x MSAA (SSR off)     ", (2560, 1440), 1, base),
        ("2560x1440 1x MSAA (SSR on)      ", (2560, 1440), 1, ssr),
        ("2560x1440 1x MSAA (SSR + TAA)   ", (2560, 1440), 1, ssr_taa),
        ("2560x1440 4x MSAA (SSR on)      ", (2560, 1440), 4, ssr),
    ] {
        let (ms, passes) = bench_ssr_case(gpu, size, samples, post, gpu_timings)?;
        println!(
            "  · {label}: median {:8.3} ms/frame | mean {:8.3} ms/frame | p90 {:8.3} ms/frame",
            ms.median, ms.mean, ms.p90
        );
        if gpu_timings {
            print_pass_medians(&passes);
        }
    }
    Ok(())
}
