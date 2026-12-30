//! Unit and headless GPU tests for [`crate::SlotPerfSnapshot`], [`crate::scene_perf`], and
//! [`crate::GpuTimingMode`] idle-rest behavior.

use rune::compose::{Compositor, Frame};
use rune::render::{OFFSCREEN_FORMAT, Offscreen, Renderer as UiRenderer};

use crate::prelude::*;

#[test]
fn slot_perf_snapshot_retains_sticky_stall_and_stays_copy_without_heap_alloc() {
    let cpu = CpuFrameTimings {
        prepare_us: 500,
        graph_us: 40,
        collect_us: 130,
        sort_us: 50,
        shadow_cull_us: 30,
        cull_us: 250,
        upload_us: 150,
        encode_us: 200,
        opaque_bundle_hit: true,
        compiled_pipelines: 6,
    };
    let stats = RenderStats {
        draw_calls: 12,
        triangles: 4_800,
        instances: 64,
        render_bundle_replays: 1,
        cpu,
        ..RenderStats::default()
    };
    let stall = StallSummary {
        frame: 3,
        frame_total_us: 3_200,
        event_count: 2,
        top_category: TraceCategory::PipelineCompile,
        top_label: InlineLabel::from_str_trunc("test-pbr-pipeline"),
        top_duration_us: 2_100,
        top_bytes: 32_768,
    };
    let empty_trace = FrameTrace::default();
    let snap1 = SlotPerfSnapshot::from_parts(
        stats,
        GpuTimingMode::Detailed,
        true,
        None,
        Some(&empty_trace),
        Some(stall),
    );
    // Copy semantics verify zero heap ownership.
    let snap2 = snap1;
    assert_eq!(snap1, snap2);
    assert!(snap2.render_bundle_active());
    assert_eq!(snap2.cpu_phases().prepare_us, 100);
    assert_eq!(snap2.cpu_phases().cull_us, 250);
    assert_eq!(snap2.cpu_phases().upload_us, 150);
    assert_eq!(snap2.cpu_phases().encode_us, 200);
    assert_eq!(snap2.cpu_phases().total_us, 700);
    if PERF_TRACE_ENABLED {
        assert_eq!(snap2.last_stall, Some(stall));
    }
}

#[test]
fn retained_scene_perf_and_detailed_gpu_timing_toggle_rest_at_idle() {
    #[derive(Default)]
    struct PerfApp {
        last_draws: u32,
    }

    fn view(_s: &PerfApp, _cx: &mut Cx<PerfApp>) -> El {
        let perf = scene_perf("perf-vp");
        el().w_full()
            .h_full()
            .with_scene3d("perf-vp", |v: Scene3d<PerfApp>| {
                v.orbit(Vec3::ZERO, 5.0).init(|cx| {
                    cx.upsert_mesh(
                        "orb",
                        SphereGeometry::new(0.8, 24),
                        StandardMaterial::gold(),
                    );
                })
            })
            .child(text(format!("draws={}", perf.stats.draw_calls)).key("perf-readout"))
    }

    let config = RelicConfig::<PerfApp>::new().with_gpu_timings(true);
    let mut comp = RelicCompositor::with_config(config);
    let mut rt = Runtime::new(
        PerfApp::default(),
        view,
        (320.0, 200.0),
        Env::new(true, 1.0),
    );
    comp.step_headless(&mut rt, 0.0);
    assert!(
        !comp.animating(),
        "querying scene_perf on a static retained scene must rest at animating() == false"
    );

    // Toggle GPU timing modes across Off -> Coarse -> Detailed -> Off: never wakes idle loop.
    for mode in [
        GpuTimingMode::Coarse,
        GpuTimingMode::Detailed,
        GpuTimingMode::Off,
        GpuTimingMode::Detailed,
    ] {
        set_scene_gpu_timing_mode("perf-vp", mode);
        comp.step_headless(&mut rt, 1.0 / 60.0);
        assert!(
            !comp.animating(),
            "set_scene_gpu_timing_mode({mode:?}) must preserve animating() == false when idle"
        );
    }

    if let Ok(gpu) = GpuContext::headless_with(GpuContextOptions::new().with_gpu_timings(true)) {
        let mut ui = UiRenderer::new(&gpu.device, OFFSCREEN_FORMAT);
        let target = Offscreen::new(&gpu.device, 160, 120);
        for _ in 0..4 {
            rt.frame(1.0 / 60.0);
            let mut encoder = gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            comp.render(&mut Frame {
                device: &gpu.device,
                queue: &gpu.queue,
                encoder: &mut encoder,
                target: &target.view,
                format: OFFSCREEN_FORMAT,
                size: (160, 120),
                dt: 1.0 / 60.0,
                update_ms: 0.0,
                rt: &mut rt,
                ui: &mut ui,
            });
            gpu.queue.submit([encoder.finish()]);
        }
        assert!(
            !comp.animating(),
            "retained GPU compositor with Detailed GPU timings rests at animating() == false"
        );
        let snap = comp.slot_perf("perf-vp").unwrap_or_default();
        rt.state.last_draws = snap.stats.draw_calls;
        assert!(rt.state.last_draws > 0);
        if PERF_TRACE_ENABLED {
            assert!(
                snap.last_stall.is_some(),
                "Frame 1 pipeline/target setup stall is captured and retained in last_stall"
            );
        }
    }
}
