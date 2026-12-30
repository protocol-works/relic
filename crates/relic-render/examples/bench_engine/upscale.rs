//! Part of benchmark 2: what temporal upscaling saves on the heavy PBR frame, against native TAA
//! and against rendering at half resolution and stretching the result bilinearly.
//!
//! Every row draws through a [`ViewportPool`] slot laid out at `2560×1440` and blits the slot
//! into a `2560×1440` surface, so the stretch (or the 1:1 copy) is part of the frame. One object
//! moves every frame, so TAA resolves every frame instead of holding a converged image. The last
//! two rows add light shafts to the bloom and SSAO every row has, to price the post stages that
//! run around the resolve.
//!
//! With `--gpu-timings` (and an adapter with timestamp queries) each row is followed by the
//! median GPU time of every pass ([`GpuTimings`]); the slot blit is the host's pass and untimed.

use relic_render::{RenderStats, TsrConfig, UpscaleConfig, ViewportPool};

use super::report::{BenchReport, BenchRow, PassSamples, TimingFlags};
use super::*;

/// Surface format the slot is blitted into, as a swapchain would be.
const SURFACE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

/// Prints native TAA, TAA upscaling from 67% and 50%, and TAA at 50% stretched bilinearly, and
/// with `timing.gpu_timings` the median time of each pass.
pub(crate) fn bench_temporal_upscaling(
    gpu: &GpuContext,
    timing: TimingFlags,
    report: &mut BenchReport,
) -> Result<(), Box<dyn Error>> {
    let taa = pbr_bench_postfx().with_taa(TaaConfig::new());
    let mut taa_half_ssao = taa;
    taa_half_ssao.ssao = taa_half_ssao.ssao.with_half_res(true);
    let mut taa_qtr_ssao = taa;
    taa_qtr_ssao.ssao = taa_qtr_ssao.ssao.with_quarter_res(true).with_temporal(true);
    let mut taa_half_vbgi = taa;
    taa_half_vbgi.ssao = taa_half_vbgi.ssao.with_half_res(true).with_vbgi(true);
    let mut taa_qtr_vbgi = taa;
    taa_qtr_vbgi.ssao = taa_qtr_vbgi
        .ssao
        .with_quarter_res(true)
        .with_temporal(true)
        .with_vbgi(true);
    let upscaled = pbr_bench_postfx().with_taa(TaaConfig::new().with_upscaling(true));
    let tsr_native = pbr_bench_postfx().with_tsr(TsrConfig::native());
    let tsr_quality = pbr_bench_postfx().with_tsr(TsrConfig::quality());
    let tsr_perf = pbr_bench_postfx().with_tsr(TsrConfig::performance());
    let sgsr_fxaa = pbr_bench_postfx().with_upscale(UpscaleConfig::new());
    let sgsr_taa = taa.with_upscale(UpscaleConfig::new());
    let heavy = |post: PostProcessConfig| post.with_light_shafts(LightShaftConfig::new());
    let heavy_bounds = |post: PostProcessConfig| {
        post.with_light_shafts(
            LightShaftConfig::new().with_bounds([-5.5, 0.0, -5.5], [5.5, 4.5, 5.5]),
        )
    };
    let heavy_48 =
        |post: PostProcessConfig| post.with_light_shafts(LightShaftConfig::new().with_steps(48));
    let heavy_24_temporal = |post: PostProcessConfig| {
        post.with_light_shafts(LightShaftConfig::new().with_steps(24).with_temporal(true))
    };
    for (label, post, scale) in [
        ("native 2560x1440 TAA            ", taa, 1.0),
        ("native 2560x1440 TSR (100%)     ", tsr_native, 1.0),
        ("67% TSR Quality (1715x965)      ", tsr_quality, 1.0),
        ("50% TSR Performance (1280x720)  ", tsr_perf, 1.0),
        (
            "native 2560x1440 TAA (Rg11b10)  ",
            taa.with_hdr_compact(true),
            1.0,
        ),
        ("native 2560x1440 TAA (half SSAO)", taa_half_ssao, 1.0),
        ("native 2560x1440 TAA (qtr SSAO) ", taa_qtr_ssao, 1.0),
        ("native 2560x1440 TAA (half VBGI)", taa_half_vbgi, 1.0),
        ("native 2560x1440 TAA (qtr VBGI) ", taa_qtr_vbgi, 1.0),
        ("67% TAA upscaling (1715x965)    ", upscaled, 0.67),
        ("67% SGSR+RCAS FXAA (1715x965)   ", sgsr_fxaa, 0.67),
        ("67% TAA + SGSR+RCAS (1715x965)  ", sgsr_taa, 0.67),
        ("50% TAA upscaling (1280x720)    ", upscaled, 0.5),
        ("50% SGSR+RCAS FXAA (1280x720)   ", sgsr_fxaa, 0.5),
        ("50% TAA + SGSR+RCAS (1280x720)  ", sgsr_taa, 0.5),
        ("50% TAA + bilinear stretch      ", taa, 0.5),
        ("+ shafts, native TAA            ", heavy(taa), 1.0),
        ("+ shafts bounds, native TAA     ", heavy_bounds(taa), 1.0),
        ("+ shafts 48s, native TAA        ", heavy_48(taa), 1.0),
        (
            "+ shafts 24s temp, native TAA   ",
            heavy_24_temporal(taa),
            1.0,
        ),
        (
            "+ shafts 24s temp+Rg11b10, TAA  ",
            heavy_24_temporal(taa).with_hdr_compact(true),
            1.0,
        ),
        ("+ shafts, 50% TAA upscaling     ", heavy(upscaled), 0.5),
        (
            "+ shafts bounds, 50% TAA upsc   ",
            heavy_bounds(upscaled),
            0.5,
        ),
        ("+ shafts 48s, 50% TAA upscaling ", heavy_48(upscaled), 0.5),
        (
            "+ shafts 24s temp, 50% TAA upsc ",
            heavy_24_temporal(upscaled),
            0.5,
        ),
        (
            "+ shafts 24s temp+Rg11b10, 50%  ",
            heavy_24_temporal(upscaled).with_hdr_compact(true),
            0.5,
        ),
    ] {
        let (ms, passes, stats) = bench_pool_frame(gpu, post, scale, timing)?;
        println!(
            "      · {label}  : median {:8.3} ms/frame | mean {:8.3} ms/frame | p90 {:8.3} ms/frame",
            ms.median, ms.mean, ms.p90
        );
        if timing.gpu_timings {
            passes.print_medians();
        }
        if timing.detailed_timings {
            super::report::print_detailed_cpu_and_encoder(stats);
        }
        report.push(
            BenchRow::scalar(label, "ms/frame", ms)
                .with_passes(&passes)
                .with_render_stats(stats),
        );
    }
    Ok(())
}

/// The 128-light PBR frame with one object moving, through a pool slot at `scale`.
fn bench_pool_frame(
    gpu: &GpuContext,
    post: PostProcessConfig,
    scale: f32,
    timing: TimingFlags,
) -> Result<(Stats, PassSamples, RenderStats), Box<dyn Error>> {
    let (mut scene, camera, _) = build_synthetic_128_light_pbr_scene(125);
    let mover = scene.meshes()[1].node;
    let size = (RETINA_WIDTH, RETINA_HEIGHT);
    let surface = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("bench-upscale-surface"),
        size: wgpu::Extent3d {
            width: size.0,
            height: size.1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: SURFACE_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let surface_view = surface.create_view(&wgpu::TextureViewDescriptor::default());
    let mut pool = ViewportPool::new();
    pool.set_render_scale(scale);
    pool.set_default_post_processing(Some(post));
    pool.prepare_slot_blit(0, &gpu.device, SURFACE_FORMAT);
    if timing.gpu_timings {
        let slot = pool.viewport_mut(&gpu.device, 0).renderer_mut();
        slot.set_gpu_timing_detail(&gpu.queue, timing.detail());
        slot.set_gpu_timings(&gpu.queue, true);
    }

    let mut samples_ms = Vec::with_capacity(GPU_SAMPLE_FRAMES);
    let mut passes = PassSamples::default();
    let mut last_stats = RenderStats::default();
    let mut last_timed = 0;
    for frame in 0..GPU_WARMUP_FRAMES + GPU_SAMPLE_FRAMES {
        if let Some(t) = scene.transform_mut(mover) {
            t.position.y = 0.5 + 0.2 * (frame as f32 * 0.1).sin();
        }
        let t0 = Instant::now();
        pool.begin_frame();
        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("bench-upscale-frame"),
            });
        pool.encode_slot(
            0,
            &gpu.device,
            &gpu.queue,
            &mut enc,
            &scene,
            &camera,
            size,
            SURFACE_FORMAT,
        );
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("bench-upscale-blit"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &surface_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            let rect = [0.0, 0.0, size.0 as f32, size.1 as f32];
            let surface_size = [size.0 as f32, size.1 as f32];
            pool.blit_slot(
                0,
                &gpu.queue,
                &mut pass,
                rect,
                surface_size,
                SURFACE_FORMAT,
                false,
            );
        }
        gpu.queue.submit([enc.finish()]);
        gpu.device.poll(wgpu::PollType::wait_indefinitely())?;
        if frame >= GPU_WARMUP_FRAMES {
            samples_ms.push(t0.elapsed().as_secs_f64() * 1_000.0);
            if let Some(vp) = pool.viewport(0) {
                last_stats = vp.stats();
                if let Some(t) = vp
                    .renderer()
                    .gpu_timings()
                    .filter(|t| t.frame() > last_timed)
                {
                    last_timed = t.frame();
                    passes.record(t);
                }
            }
        }
    }
    Ok((Stats::from_samples(&samples_ms), passes, last_stats))
}
