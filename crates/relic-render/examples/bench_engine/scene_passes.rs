//! `--scenes-only`: the heavy general scenes with the median GPU time of every pass, the CPU
//! phases and the encoder counters under each row, so that a paired run of one scene is quick.
//!
//! `--scene=<text>` keeps the rows whose label contains `<text>`.

use super::deforming::{Deforming, deforming_scene};
use super::report::{BenchReport, BenchRow, PassSamples, TimingFlags};
use super::scatter::fading_scene;
use super::*;
use relic_render::RenderStats;

/// A change made to the scene before each frame.
type Animate = Box<dyn FnMut(&mut Scene, usize)>;

/// One benchmark row: a scene, its camera, how it is post-processed and what moves in it.
struct Case {
    scene: Scene,
    camera: Camera,
    postfx: PostProcessConfig,
    animate: Animate,
}

impl Case {
    fn still((scene, camera): (Scene, Camera)) -> Self {
        Self {
            scene,
            camera,
            postfx: pbr_bench_postfx(),
            animate: Box::new(|_, _| {}),
        }
    }

    fn with_taa(mut self) -> Self {
        self.postfx = self.postfx.with_taa(TaaConfig::new());
        self
    }

    fn scatter(scatter: Scatter, motion: ScatterMotion) -> Self {
        let (scene, camera, root) = scatter_scene(scatter);
        Self {
            animate: Box::new(move |scene, frame| {
                animate_scatter(scene, root, motion, frame);
            }),
            ..Self::still((scene, camera))
        }
    }
}

/// Builds a [`Case`] only when its row runs, since the scenes are large.
type BuildCase = (&'static str, fn() -> Case);

const CASES: [BuildCase; 15] = [
    ("128 lights", || {
        let (scene, camera, _) = build_synthetic_128_light_pbr_scene(125);
        Case::still((scene, camera))
    }),
    ("1M points + 500k lines, FXAA", || {
        Case::still(clouds::cloud_scene())
    }),
    ("1M points + 500k lines, TAA", || {
        Case::still(clouds::cloud_scene()).with_taa()
    }),
    ("50k mesh nodes, still, FXAA", || {
        let scatter = Scatter::Meshes { mixed: false };
        Case::scatter(scatter, ScatterMotion::Still)
    }),
    ("50k mesh nodes, still, TAA", || {
        let scatter = Scatter::Meshes { mixed: false };
        Case::scatter(scatter, ScatterMotion::Still).with_taa()
    }),
    ("50k mesh nodes, every prop", || {
        let scatter = Scatter::Meshes { mixed: false };
        Case::scatter(scatter, ScatterMotion::EveryProp)
    }),
    ("50k mesh nodes, every prop, TAA", || {
        let scatter = Scatter::Meshes { mixed: false };
        Case::scatter(scatter, ScatterMotion::EveryProp).with_taa()
    }),
    ("50k mesh nodes, parent", || {
        let scatter = Scatter::Meshes { mixed: false };
        Case::scatter(scatter, ScatterMotion::Parent)
    }),
    ("50k instanced, still", || {
        Case::scatter(Scatter::Instanced, ScatterMotion::Still)
    }),
    ("50k instanced, every prop", || {
        Case::scatter(Scatter::Instanced, ScatterMotion::EveryProp)
    }),
    ("50k batched, every prop", || {
        Case::scatter(Scatter::Batched, ScatterMotion::EveryProp)
    }),
    ("20k fading instances, depth write", || {
        Case::still(fading_scene(true))
    }),
    ("20k fading instances", || Case::still(fading_scene(false))),
    ("24 skinned spheres", || {
        Case::still(deforming_scene(Deforming::Skinned))
    }),
    ("24 VAT sheets", || {
        Case::still(deforming_scene(Deforming::Vat))
    }),
];

/// Runs every case whose label contains `filter`.
pub(crate) fn bench_scene_passes(
    gpu: &GpuContext,
    target: &OffscreenTarget,
    timing: TimingFlags,
    filter: &str,
    report: &mut BenchReport,
) -> Result<(), Box<dyn Error>> {
    for (label, build) in CASES {
        if !label.contains(filter) {
            continue;
        }
        let (ms, passes, stats) = bench_case(gpu, target, timing, build())?;
        println!(
            "· {label:<34}: median {:8.3} ms/frame | mean {:8.3} ms/frame | p90 {:8.3} ms/frame",
            ms.median, ms.mean, ms.p90
        );
        if timing.gpu_timings {
            passes.print_medians();
        }
        super::report::print_detailed_cpu_and_encoder(stats);
        report.push(
            BenchRow::scalar(label, "ms/frame", ms)
                .with_passes(&passes)
                .with_render_stats(stats),
        );
    }
    Ok(())
}

fn bench_case(
    gpu: &GpuContext,
    target: &OffscreenTarget,
    timing: TimingFlags,
    mut case: Case,
) -> Result<(Stats, PassSamples, RenderStats), Box<dyn Error>> {
    let mut renderer = Renderer::new(&gpu.device, target.formats());
    if timing.gpu_timings {
        renderer.set_gpu_timing_detail(&gpu.queue, timing.detail());
        renderer.set_gpu_timings(&gpu.queue, true);
    }
    let mut composer = EffectComposer::with_config(
        &gpu.device,
        target.width(),
        target.height(),
        target.formats().samples,
        case.postfx,
    );
    let mut samples_ms = Vec::with_capacity(GPU_SAMPLE_FRAMES);
    let mut passes = PassSamples::default();
    let mut last_timed = 0;
    for frame in 0..GPU_WARMUP_FRAMES + GPU_SAMPLE_FRAMES {
        (case.animate)(&mut case.scene, frame);
        let t0 = Instant::now();
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        renderer.encode_with_composer(
            &mut composer,
            &gpu.device,
            &gpu.queue,
            &mut enc,
            &case.scene,
            &case.camera,
            target,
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
    Ok((Stats::from_samples(&samples_ms), passes, renderer.stats()))
}
