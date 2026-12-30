//! Live AAA flamegraph & telemetry profiler HUD (`F3` / `"perf-overlay-card"`).
//!
//! Renders stacked horizontal color-coded GPU pass timeline and CPU phase bars, a 60-frame
//! frame-time sparkline, scene budget counters with a render-bundle replay badge, a conditional
//! [`FrameTrace`] stall readout (compiled out in default `--release` builds), and a toggleable
//! `Coarse` / `Detailed` GPU timestamp mode that converges cleanly and rests at
//! `Compositor::animating() == false` when the scene is idle.

mod state;

use state::GpuReadbackState;
pub(crate) use state::{ProfilerHudState, snapshot_from_gpu_stats};

use relic_example_scenes::{
    FRAME_HISTORY_LEN, RenderStatsSnapshot, format_compact_u64, format_particle_count,
};
use relic_rune::prelude::*;

use super::{AppState, font_style, glass_shadow, keycap_pill, occlude_3d, ui_color};

const PREPARE_HEX: u32 = 0x60a5fa;
const CULL_HEX: u32 = 0xfbbf24;
const UPLOAD_HEX: u32 = 0x2dd4bf;
const ENCODE_HEX: u32 = 0xc084fc;

/// Builds the live AAA flamegraph & telemetry profiler HUD card (`"perf-overlay-card"`).
///
/// When `compact_stack` is `true` (a right-hand scene inspector card sits directly below this
/// profiler on a `768p` desktop viewport), detailed GPU sub-passes render in a fixed-height 2×2
/// top-4 grid so the combined right column never overflows or clips the bottom dock.
pub(crate) fn build_perf_overlay_card(s: &AppState, compact_stack: bool) -> El {
    const CARD_W: f32 = 308.0;
    const SPARK_H: f32 = 14.0;
    const SPARK_CEIL_MS: f32 = 33.33;

    let frame_snap = s.frame_stats.snapshot(s.render_stats);
    let perf = &s.profiler.snapshot;
    let rs = frame_snap.render;
    let subtle_border = ui_color(0xffffff, 0.10);

    let bars: Vec<El> = s
        .frame_stats
        .recent_ms()
        .iter()
        .enumerate()
        .map(|(i, &ms)| {
            let norm = (ms / SPARK_CEIL_MS).clamp(0.0, 1.0);
            let bar_h = if ms <= 0.0 {
                2.0
            } else {
                (norm * SPARK_H).clamp(2.2, SPARK_H)
            };
            let color = if ms <= 0.0 {
                ui_color(0xffffff, 0.10)
            } else if ms <= 10.5 {
                ui_color(0x34d399, 0.92)
            } else if ms <= 18.0 {
                ui_color(0xffcb52, 0.92)
            } else {
                ui_color(0xfb7185, 0.95)
            };
            col()
                .key(format!("perf-spark-bar-{i}"))
                .grow(1.0)
                .w(0.0)
                .h(SPARK_H)
                .child(el().grow(1.0))
                .child(el().w_full().h(bar_h).radius(1.1).fill(color))
        })
        .collect();

    debug_assert_eq!(bars.len(), FRAME_HISTORY_LEN);

    let mut card = col()
        .key("perf-overlay-card")
        .w(CARD_W)
        .px(11.5)
        .py(6.5)
        .gap(3.2)
        .radius(14.0)
        .fill(ui_color(0x080a0f, 0.90))
        .border(1.0, ui_color(0xffcb52, 0.38))
        .box_shadow(glass_shadow())
        .child(build_header_row(
            frame_snap.smoothed_fps,
            frame_snap.avg_ms,
            frame_snap.max_ms,
            s.profiler.is_detailed(),
        ))
        .child(
            row()
                .key("perf-sparkline")
                .w_full()
                .h(SPARK_H + 4.5)
                .px(4.5)
                .py(2.0)
                .gap(0.9)
                .radius(6.0)
                .fill(ui_color(0xffffff, 0.04))
                .border(1.0, subtle_border)
                .children(bars),
        )
        .child(build_gpu_timeline_section(
            perf,
            s.profiler.is_detailed(),
            matches!(s.profiler.readback, GpuReadbackState::Warming { .. }),
            compact_stack,
        ))
        .child(build_cpu_phase_section(perf))
        .child(build_scene_budget_section(&rs, perf));

    if perf.trace_enabled {
        card = card.child(build_stall_trace_row(perf));
    }

    occlude_3d(card)
}

fn build_header_row(smoothed_fps: f32, avg_ms: f32, max_ms: f32, detailed: bool) -> El {
    let detail_label = if detailed { "Detailed" } else { "Coarse" };
    row()
        .w_full()
        .center_y()
        .gap(5.0)
        .child(
            text(format!("{smoothed_fps:.0} FPS"))
                .key("perf-fps-value")
                .font(font_style(12.2, 730.0))
                .color(ui_color(0xffe69c, 1.0)),
        )
        .child(
            text(format!("avg {avg_ms:.2} · max {max_ms:.2} ms"))
                .key("perf-ms-summary")
                .font(font_style(9.3, 500.0))
                .color(ui_color(0xb0b8c6, 0.94))
                .grow(1.0),
        )
        .child(
            row()
                .key("perf-btn-gpu-detail")
                .role("button")
                .label(format!("GPU Timing Mode (Shift+F3): {detail_label}"))
                .px(6.5)
                .py(1.8)
                .radius(999.0)
                .fill(if detailed {
                    ui_color(0x38bdf8, 0.18)
                } else {
                    ui_color(0xffffff, 0.06)
                })
                .border(
                    1.0,
                    if detailed {
                        ui_color(0x38bdf8, 0.58)
                    } else {
                        ui_color(0xffffff, 0.14)
                    },
                )
                .hover_fill(if detailed {
                    ui_color(0x38bdf8, 0.26)
                } else {
                    ui_color(0xffffff, 0.12)
                })
                .cursor(Cursor::Pointer)
                .on_press(|s: &mut AppState| s.profiler.toggle_detail())
                .child(
                    text(detail_label)
                        .key("perf-gpu-detail-label")
                        .font(font_style(8.9, 640.0))
                        .color(if detailed {
                            ui_color(0x7dd3fc, 1.0)
                        } else {
                            ui_color(0xd8dee9, 0.92)
                        }),
                ),
        )
        .child(keycap_pill("F3", true))
}

fn build_gpu_timeline_section(
    perf: &SlotPerfSnapshot,
    detailed: bool,
    warming: bool,
    compact_stack: bool,
) -> El {
    let has_gpu = perf.gpu_frame > 0;
    let header_value = if has_gpu {
        if perf.gpu_span_ms > perf.gpu_total_ms + 0.05 {
            format!("{:.2} ms (span {:.2})", perf.gpu_total_ms, perf.gpu_span_ms)
        } else {
            format!("{:.2} ms", perf.gpu_total_ms)
        }
    } else if warming {
        String::from("warming…")
    } else if perf.gpu_mode.is_enabled() && !perf.gpu_supported {
        String::from("no query")
    } else {
        String::from("— ms")
    };

    let mut segments = Vec::with_capacity(6);
    if has_gpu && perf.gpu_total_ms > 0.0 {
        for bucket in GpuPassBucket::ALL {
            let ms = perf.bucket_ms(bucket);
            if ms > 0.0005 {
                segments.push(
                    el().key(format!(
                        "perf-gpu-seg-{}",
                        bucket.short_label().to_ascii_lowercase().replace('/', "-")
                    ))
                    .grow(ms.max(0.015))
                    .w(0.0)
                    .h_full()
                    .fill(ui_color(bucket.color_hex(), 0.94)),
                );
            }
        }
    }
    if segments.is_empty() {
        segments.push(
            el().key("perf-gpu-seg-empty")
                .grow(1.0)
                .w(0.0)
                .h_full()
                .fill(ui_color(0xffffff, 0.07)),
        );
    }

    let timeline_bar = row()
        .key("perf-gpu-timeline-bar")
        .w_full()
        .h(7.0)
        .gap(1.0)
        .radius(3.5)
        .fill(ui_color(0xffffff, 0.04))
        .border(1.0, ui_color(0xffffff, 0.09))
        .children(segments);

    let top_passes = perf.top_passes();
    let show_compact_detail_grid = detailed && compact_stack && !top_passes.is_empty();

    let mut section = col()
        .key("perf-gpu-section")
        .w_full()
        .gap(2.2)
        .child(section_title_row(
            if detailed {
                "GPU TIMELINE · SUB-PASSES"
            } else {
                "GPU PASS TIMELINE"
            },
            "perf-gpu-total",
            header_value,
            0x7dd3fc,
        ))
        .child(timeline_bar);

    if show_compact_detail_grid {
        section = section.child(build_compact_subpass_grid(top_passes));
    } else {
        section = section.child(build_gpu_bucket_grid(perf, has_gpu));
        if detailed && !top_passes.is_empty() {
            section = section.child(build_expanded_subpass_list(top_passes, perf.gpu_total_ms));
        }
    }
    section
}

fn build_gpu_bucket_grid(perf: &SlotPerfSnapshot, has_gpu: bool) -> El {
    let cell = |bucket: GpuPassBucket| {
        let ms = perf.bucket_ms(bucket);
        let active = has_gpu && ms >= 0.005;
        let val = if has_gpu {
            format!("{ms:.2}")
        } else {
            String::from("—")
        };
        row()
            .key(format!("perf-gpu-bucket-{}", bucket.index()))
            .grow(1.0)
            .w(0.0)
            .gap(3.5)
            .center_y()
            .child(el().size(5.0, 5.0).radius(2.5).fill(ui_color(
                bucket.color_hex(),
                if active || !has_gpu { 0.95 } else { 0.38 },
            )))
            .child(
                text(bucket.short_label())
                    .font(font_style(8.6, 520.0))
                    .color(ui_color(
                        0x98a1b2,
                        if active || !has_gpu { 0.94 } else { 0.52 },
                    ))
                    .grow(1.0),
            )
            .child(
                text(val)
                    .font(font_style(8.8, 620.0))
                    .color(ui_color(0xf1f5f9, if active { 0.98 } else { 0.48 })),
            )
    };

    col()
        .key("perf-gpu-buckets")
        .w_full()
        .gap(1.5)
        .child(
            row()
                .w_full()
                .gap(6.0)
                .child(cell(GpuPassBucket::Shadows))
                .child(cell(GpuPassBucket::Opaque))
                .child(cell(GpuPassBucket::Transparent)),
        )
        .child(
            row()
                .w_full()
                .gap(6.0)
                .child(cell(GpuPassBucket::SsrVbgiShafts))
                .child(cell(GpuPassBucket::Taa))
                .child(cell(GpuPassBucket::BloomTonemap)),
        )
}

fn sanitize_pass_key(name: &str) -> String {
    let mut out = String::with_capacity(name.len() + 9);
    out.push_str("perf-gpu-");
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
        } else {
            out.push('-');
        }
    }
    out
}

fn build_compact_subpass_grid(top_passes: &[GpuPassSample]) -> El {
    let item = |sample: Option<&GpuPassSample>, slot_idx: usize| match sample {
        Some(p) => row()
            .key(sanitize_pass_key(p.name))
            .grow(1.0)
            .w(0.0)
            .gap(3.5)
            .center_y()
            .child(
                el().size(5.0, 5.0)
                    .radius(2.5)
                    .fill(ui_color(p.bucket.color_hex(), 0.95)),
            )
            .child(
                text(p.name)
                    .font(font_style(8.5, 520.0))
                    .color(ui_color(0xcbd5e1, 0.94))
                    .grow(1.0),
            )
            .child(
                text(format!("{:.2}", p.ms))
                    .font(font_style(8.7, 630.0))
                    .color(ui_color(0xf8fafc, 0.98)),
            ),
        None => el()
            .key(format!("perf-gpu-subpass-pad-{slot_idx}"))
            .grow(1.0)
            .w(0.0),
    };

    col()
        .key("perf-gpu-detail-list")
        .w_full()
        .gap(1.5)
        .child(
            row()
                .w_full()
                .gap(7.0)
                .child(item(top_passes.first(), 0))
                .child(item(top_passes.get(1), 1)),
        )
        .child(
            row()
                .w_full()
                .gap(7.0)
                .child(item(top_passes.get(2), 2))
                .child(item(top_passes.get(3), 3)),
        )
}

fn build_expanded_subpass_list(top_passes: &[GpuPassSample], total_ms: f32) -> El {
    let denom = total_ms.max(0.05);
    let rows: Vec<El> = top_passes
        .iter()
        .take(8)
        .map(|p| {
            let share = (p.ms / denom).clamp(0.03, 1.0);
            let rest = (1.0 - share).max(0.001);
            row()
                .key(sanitize_pass_key(p.name))
                .w_full()
                .gap(5.0)
                .center_y()
                .child(
                    el().size(5.0, 5.0)
                        .radius(2.5)
                        .fill(ui_color(p.bucket.color_hex(), 0.95)),
                )
                .child(
                    text(p.name)
                        .font(font_style(8.8, 520.0))
                        .color(ui_color(0xd8dee9, 0.95))
                        .grow(1.0),
                )
                .child(
                    row()
                        .w(54.0)
                        .h(4.0)
                        .radius(2.0)
                        .fill(ui_color(0xffffff, 0.06))
                        .child(
                            el().grow(share)
                                .w(0.0)
                                .h_full()
                                .radius(2.0)
                                .fill(ui_color(p.bucket.color_hex(), 0.90)),
                        )
                        .child(el().grow(rest).w(0.0).h_full()),
                )
                .child(
                    text(format!("{:.2} ms", p.ms))
                        .font(font_style(8.8, 630.0))
                        .color(ui_color(0xf8fafc, 0.98)),
                )
        })
        .collect();

    col()
        .key("perf-gpu-detail-list")
        .w_full()
        .pt(2.0)
        .gap(1.6)
        .children(rows)
}

fn build_cpu_phase_section(perf: &SlotPerfSnapshot) -> El {
    let phases = perf.cpu_phases();
    let has_cpu = phases.total_us > 0;
    let total_label = format!("{:.2} ms", phases.total_ms());

    let mut segs = Vec::with_capacity(4);
    if has_cpu {
        for (key, us, hex) in [
            ("perf-cpu-seg-prepare", phases.prepare_us, PREPARE_HEX),
            ("perf-cpu-seg-cull", phases.cull_us, CULL_HEX),
            ("perf-cpu-seg-upload", phases.upload_us, UPLOAD_HEX),
            ("perf-cpu-seg-encode", phases.encode_us, ENCODE_HEX),
        ] {
            if us > 0 {
                segs.push(
                    el().key(key)
                        .grow((us as f32).max(1.0))
                        .w(0.0)
                        .h_full()
                        .fill(ui_color(hex, 0.92)),
                );
            }
        }
    }
    if segs.is_empty() {
        segs.push(
            el().key("perf-cpu-seg-empty")
                .grow(1.0)
                .w(0.0)
                .h_full()
                .fill(ui_color(0xffffff, 0.07)),
        );
    }

    let phase_item = |key: &str, label: &str, ms: f32, hex: u32| {
        row()
            .grow(1.0)
            .w(0.0)
            .gap(2.8)
            .center_y()
            .child(el().size(4.8, 4.8).radius(2.4).fill(ui_color(hex, 0.95)))
            .child(
                text(label)
                    .font(font_style(8.4, 510.0))
                    .color(ui_color(0x98a1b2, 0.92)),
            )
            .child(
                text(format!("{ms:.2}"))
                    .key(key)
                    .font(font_style(8.6, 620.0))
                    .color(ui_color(0xf1f5f9, 0.96)),
            )
    };

    col()
        .key("perf-cpu-section")
        .w_full()
        .gap(2.0)
        .child(section_title_row(
            "CPU PHASES",
            "perf-cpu-total",
            total_label,
            0xc4b5fd,
        ))
        .child(
            row()
                .key("perf-cpu-phase-bar")
                .w_full()
                .h(6.0)
                .gap(1.0)
                .radius(3.0)
                .fill(ui_color(0xffffff, 0.04))
                .border(1.0, ui_color(0xffffff, 0.09))
                .children(segs),
        )
        .child(
            row()
                .key("perf-cpu-legend")
                .w_full()
                .gap(4.0)
                .child(phase_item(
                    "perf-cpu-prepare",
                    "Prep",
                    phases.prepare_ms(),
                    PREPARE_HEX,
                ))
                .child(phase_item(
                    "perf-cpu-cull",
                    "Cull",
                    phases.cull_ms(),
                    CULL_HEX,
                ))
                .child(phase_item(
                    "perf-cpu-upload",
                    "Upl",
                    phases.upload_ms(),
                    UPLOAD_HEX,
                ))
                .child(phase_item(
                    "perf-cpu-encode",
                    "Enc",
                    phases.encode_ms(),
                    ENCODE_HEX,
                )),
        )
}

fn build_scene_budget_section(rs: &RenderStatsSnapshot, perf: &SlotPerfSnapshot) -> El {
    let draw_hex = if rs.draw_calls <= 250 {
        0xf5f7fa
    } else if rs.draw_calls <= 400 {
        0xffcb52
    } else {
        0xfb7185
    };
    let shadow_str = if perf.stats.cached_shadow_tiles > 0 {
        format!("{} ({}c)", rs.shadow_tiles, perf.stats.cached_shadow_tiles)
    } else {
        rs.shadow_tiles.to_string()
    };

    let bundle_on = perf.render_bundle_active();
    let bundle_replays = perf.stats.render_bundle_replays.max(u32::from(bundle_on));
    let bundle_label = if bundle_on {
        format!("Replay ×{bundle_replays}")
    } else {
        String::from("Dynamic")
    };
    let bundle_tile = col()
        .key("perf-bundle-badge")
        .grow(1.0)
        .w(0.0)
        .px(6.0)
        .py(2.8)
        .gap(0.5)
        .radius(6.5)
        .fill(if bundle_on {
            ui_color(0x34d399, 0.14)
        } else {
            ui_color(0xffffff, 0.035)
        })
        .border(
            1.0,
            if bundle_on {
                ui_color(0x34d399, 0.48)
            } else {
                ui_color(0xffffff, 0.08)
            },
        )
        .child(
            text("BUNDLE")
                .font(font_style(7.8, 620.0))
                .color(if bundle_on {
                    ui_color(0x6ee7b7, 0.92)
                } else {
                    ui_color(0x98a1b2, 0.85)
                }),
        )
        .child(
            text(bundle_label)
                .key("perf-bundle-value")
                .font(font_style(9.6, 680.0))
                .color(if bundle_on {
                    ui_color(0xa7f3d0, 1.0)
                } else {
                    ui_color(0xcbd5e1, 0.88)
                }),
        );

    col()
        .key("perf-budget-section")
        .w_full()
        .gap(2.5)
        .child(
            row()
                .w_full()
                .gap(4.5)
                .child(budget_tile(
                    "perf-draws",
                    "DRAWS",
                    rs.draw_calls.to_string(),
                    draw_hex,
                ))
                .child(budget_tile(
                    "perf-triangles",
                    "TRIANGLES",
                    format_compact_u64(rs.triangles),
                    0xf5f7fa,
                ))
                .child(budget_tile(
                    "perf-instances",
                    "INSTANCES",
                    format_compact_u64(u64::from(rs.instances)),
                    0xf5f7fa,
                )),
        )
        .child(
            row()
                .w_full()
                .gap(4.5)
                .child(budget_tile(
                    "perf-lights",
                    "LIGHTS",
                    rs.active_lights.to_string(),
                    0xffe69c,
                ))
                .child(budget_tile("perf-shadows", "SHADOWS", shadow_str, 0xf5f7fa))
                .child(bundle_tile),
        )
        .child(
            row()
                .w_full()
                .pt(0.5)
                .gap(6.0)
                .center_y()
                .child(mini_pair(
                    "Cull",
                    "perf-culled",
                    rs.culled_meshes.to_string(),
                ))
                .child(mini_pair("LOD", "perf-lods", rs.active_lods.to_string()))
                .child(mini_pair(
                    "Prims",
                    "perf-prims",
                    format!(
                        "{}/{}/{}",
                        format_particle_count(rs.particles as usize),
                        rs.sprites,
                        rs.lines
                    ),
                ))
                .child(mini_pair(
                    "Cache",
                    "perf-caches",
                    format!("{}/{}", rs.cached_batches, rs.cached_textures),
                )),
        )
}

fn budget_tile(key: &str, label: &str, value: String, value_hex: u32) -> El {
    col()
        .grow(1.0)
        .w(0.0)
        .px(6.0)
        .py(2.8)
        .gap(0.5)
        .radius(6.5)
        .fill(ui_color(0xffffff, 0.035))
        .border(1.0, ui_color(0xffffff, 0.08))
        .child(
            text(label)
                .font(font_style(7.8, 600.0))
                .color(ui_color(0x98a1b2, 0.88)),
        )
        .child(
            text(value)
                .key(key)
                .font(font_style(10.0, 680.0))
                .color(ui_color(value_hex, 1.0)),
        )
}

fn mini_pair(label: &str, key: &str, value: String) -> El {
    row()
        .grow(1.0)
        .w(0.0)
        .gap(2.5)
        .center_y()
        .child(
            text(label)
                .font(font_style(8.2, 480.0))
                .color(ui_color(0x8b95a7, 0.90)),
        )
        .child(
            text(value)
                .key(key)
                .font(font_style(8.5, 620.0))
                .color(ui_color(0xe2e8f0, 0.96)),
        )
}

fn build_stall_trace_row(perf: &SlotPerfSnapshot) -> El {
    let live_stall = perf.current_trace_events > 0;
    let (badge_hex, summary, text_hex) = match &perf.last_stall {
        Some(stall) => {
            let color = if live_stall { 0xf59e0b } else { 0x94a3b8 };
            let txt_col = if live_stall { 0xffe69c } else { 0xcbd5e1 };
            let payload = if stall.top_bytes >= 1024 {
                format!(" {}K", stall.top_bytes / 1024)
            } else {
                String::new()
            };
            let msg = format!(
                "[{} {}] {:.2}ms{} · {}ev @f{}",
                stall.top_category.tag(),
                stall.top_label.as_str(),
                stall.top_duration_ms(),
                payload,
                stall.event_count,
                stall.frame
            );
            (color, msg, txt_col)
        }
        None => (
            0x34d399,
            String::from("0 stalls · frame trace clean"),
            0xa7f3d0,
        ),
    };

    row()
        .key("perf-stall-row")
        .w_full()
        .px(6.5)
        .py(2.6)
        .gap(5.5)
        .center_y()
        .radius(6.0)
        .fill(ui_color(badge_hex, if live_stall { 0.15 } else { 0.08 }))
        .border(
            1.0,
            ui_color(badge_hex, if live_stall { 0.48 } else { 0.24 }),
        )
        .child(
            text("TRACE")
                .font(font_style(7.8, 700.0))
                .color(ui_color(badge_hex, 0.98)),
        )
        .child(
            text(summary)
                .key("perf-stall-summary")
                .font(font_style(8.4, 560.0))
                .color(ui_color(text_hex, 0.96))
                .grow(1.0),
        )
}

fn section_title_row(title: &str, value_key: &str, value: String, value_hex: u32) -> El {
    row()
        .w_full()
        .center_y()
        .child(
            text(title)
                .font(font_style(8.2, 680.0))
                .color(ui_color(0x98a1b2, 0.92))
                .grow(1.0),
        )
        .child(
            text(value)
                .key(value_key)
                .font(font_style(8.8, 650.0))
                .color(ui_color(value_hex, 0.98)),
        )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hud::HudPanel;
    use crate::{on_key, view};
    use relic_example_scenes::SceneKind;
    use rune::compose::{Compositor, Frame};
    use rune::render::{OFFSCREEN_FORMAT, Offscreen, Renderer as UiRenderer};
    use rune::{Env, Runtime};

    fn sample_perf_snapshot(detailed: bool, trace_enabled: bool) -> SlotPerfSnapshot {
        let cpu = CpuFrameTimings {
            prepare_us: 460,
            graph_us: 35,
            collect_us: 120,
            sort_us: 45,
            shadow_cull_us: 60,
            cull_us: 260,
            upload_us: 130,
            encode_us: 210,
            opaque_bundle_hit: true,
            compiled_pipelines: 14,
        };
        let stats = RenderStats {
            draw_calls: 48,
            instances: 1_240,
            culled_meshes: 92,
            active_lods: 16,
            triangles: 384_500,
            active_lights: 18,
            clustered_lights: 16,
            shadow_tiles: 4,
            cached_shadow_tiles: 2,
            render_bundle_replays: 1,
            cached_batches: 12,
            cached_textures: 8,
            cpu,
            ..RenderStats::default()
        };
        let stall = StallSummary {
            frame: 1,
            frame_total_us: 4_820,
            event_count: 5,
            top_category: TraceCategory::PipelineCompile,
            top_label: InlineLabel::from_str_trunc("mesh-full-physical"),
            top_duration_us: 1_840,
            top_bytes: 65_536,
        };
        let mut snap = SlotPerfSnapshot::from_parts(
            stats,
            if detailed {
                GpuTimingMode::Detailed
            } else {
                GpuTimingMode::Coarse
            },
            true,
            None,
            None,
            Some(stall),
        );
        snap.trace_enabled = trace_enabled;
        if !trace_enabled {
            snap.last_stall = None;
        } else {
            snap.last_stall = Some(stall);
        }
        snap.gpu_frame = 12;
        snap.gpu_total_ms = 2.86;
        snap.gpu_span_ms = 3.04;
        snap.gpu_buckets_ms = [0.34, 1.08, 0.22, 0.61, 0.24, 0.37];
        snap
    }

    #[test]
    fn profiler_hud_fits_cleanly_without_overflow_in_coarse_and_detailed_modes() {
        let mut rt = Runtime::new(
            AppState::default(),
            view,
            (1408.0, 768.0),
            Env::new(true, 2.0),
        );
        rt.on_key = Some(on_key);
        rt.state.show_perf_overlay = true;

        for detailed in [false, true] {
            rt.state.profiler.set_detail(if detailed {
                GpuTimingDetail::Detailed
            } else {
                GpuTimingDetail::Coarse
            });
            rt.state.profiler.snapshot = sample_perf_snapshot(detailed, true);

            for scene in [
                SceneKind::Sculpture,
                SceneKind::Materials,
                SceneKind::Tier2Lab,
                SceneKind::Tier3Studio,
                SceneKind::Tier4Arena,
            ] {
                rt.state.set_scene(scene);
                rt.invalidate();
                rt.frame(1.0 / 60.0);

                let (card, _) = rt
                    .presented("perf-overlay-card")
                    .expect("perf-overlay-card presented");
                let (dock, _) = rt
                    .presented("bottom-glass-dock")
                    .expect("bottom-glass-dock presented");
                assert!(
                    card[0] >= 0.0
                        && card[0] + card[2] <= 1408.0
                        && card[1] >= 0.0
                        && card[1] + card[3] <= dock[1] + 0.5,
                    "{scene:?} (detailed={detailed}): profiler overflowed 1408x768: card={card:?}, dock={dock:?}"
                );

                // Every flamegraph bar, CPU phase bar, budget counter, bundle badge, and stall row
                // must sit strictly inside `perf-overlay-card`.
                for key in [
                    "perf-btn-gpu-detail",
                    "perf-sparkline",
                    "perf-gpu-timeline-bar",
                    "perf-gpu-seg-shad",
                    "perf-gpu-seg-opq",
                    "perf-gpu-seg-trn",
                    "perf-gpu-seg-gi-ssr",
                    "perf-gpu-seg-taa",
                    "perf-gpu-seg-post",
                    "perf-cpu-phase-bar",
                    "perf-cpu-seg-prepare",
                    "perf-cpu-seg-cull",
                    "perf-cpu-seg-upload",
                    "perf-cpu-seg-encode",
                    "perf-draws",
                    "perf-triangles",
                    "perf-instances",
                    "perf-lights",
                    "perf-shadows",
                    "perf-bundle-badge",
                    "perf-stall-row",
                    "perf-stall-summary",
                ] {
                    let (r, _) = rt
                        .presented(key)
                        .unwrap_or_else(|| panic!("{scene:?} (detailed={detailed}) missing {key}"));
                    assert!(
                        r[0] >= card[0] - 0.5
                            && r[0] + r[2] <= card[0] + card[2] + 0.5
                            && r[1] >= card[1] - 0.5
                            && r[1] + r[3] <= card[1] + card[3] + 0.5,
                        "{scene:?} (detailed={detailed}): {key} ({r:?}) overflowed perf-overlay-card ({card:?})"
                    );
                }
            }
        }

        // Compact phone viewport (360x740) fits `perf-overlay-card` horizontally without clipping.
        let mut phone_rt = Runtime::new(
            AppState::default(),
            view,
            (360.0, 740.0),
            Env::new(true, 2.0),
        );
        phone_rt.state.show_perf_overlay = true;
        phone_rt.state.panel = HudPanel::Closed;
        phone_rt.state.profiler.snapshot = sample_perf_snapshot(true, true);
        phone_rt.invalidate();
        phone_rt.frame(1.0 / 60.0);
        let (pcard, _) = phone_rt
            .presented("perf-overlay-card")
            .expect("phone perf-overlay-card");
        assert!(
            pcard[0] >= 0.0 && pcard[0] + pcard[2] <= 360.0,
            "phone profiler overflowed 360px width: {pcard:?}"
        );
    }

    #[test]
    fn stall_readout_hides_cleanly_when_trace_is_compiled_out() {
        let mut rt = Runtime::new(
            AppState::default(),
            view,
            (1408.0, 768.0),
            Env::new(true, 1.0),
        );
        rt.state.show_perf_overlay = true;
        rt.state.profiler.snapshot = sample_perf_snapshot(false, true);
        rt.invalidate();
        rt.frame(1.0 / 60.0);
        assert!(rt.find("perf-stall-row").is_some());

        // Simulating default `--release` (`PERF_TRACE_ENABLED == false`): stall row disappears.
        rt.state.profiler.snapshot = sample_perf_snapshot(false, false);
        rt.invalidate();
        rt.frame(1.0 / 60.0);
        assert!(rt.find("perf-stall-row").is_none());
    }

    #[test]
    fn toggling_detailed_gpu_timing_mode_converges_and_rests_at_animating_false() {
        // 1. Pure state-machine verification: opening F3 and toggling Coarse <-> Detailed on an
        //    idle scene warms up to 4 frames (or settles immediately on first gpu_frame sample)
        //    and then returns `(keep_animating = false, invalidate_ui = false)`.
        let mut prof = ProfilerHudState::new();
        assert_eq!(prof.begin_frame(false), GpuTimingMode::Off);
        assert_eq!(prof.readback_state(), GpuReadbackState::Closed);

        assert_eq!(prof.begin_frame(true), GpuTimingMode::Coarse);
        assert!(matches!(
            prof.readback_state(),
            GpuReadbackState::Warming {
                detail: GpuTimingDetail::Coarse,
                ..
            }
        ));
        // Frame 1 & 2: query recorded & resolved (`gpu_frame == 0`).
        let mut snap = sample_perf_snapshot(false, true);
        snap.gpu_frame = 0;
        assert_eq!(prof.finish_frame(true, false, snap), (true, false));
        assert_eq!(prof.finish_frame(true, false, snap), (true, false));
        // Frame 3: query readback arrives (`gpu_frame == 1`) -> settles & invalidates UI once!
        snap.gpu_frame = 1;
        assert_eq!(prof.finish_frame(true, false, snap), (false, true));
        assert_eq!(
            prof.readback_state(),
            GpuReadbackState::Settled {
                detail: GpuTimingDetail::Coarse
            }
        );
        // Frame 4+: completely idle at rest!
        assert_eq!(prof.finish_frame(true, false, snap), (false, false));

        // Toggling to Detailed mode warms once for Detailed readback and settles back to idle!
        prof.toggle_detail();
        assert!(prof.is_detailed());
        assert_eq!(prof.begin_frame(true), GpuTimingMode::Detailed);
        let mut dsnap = sample_perf_snapshot(true, true);
        dsnap.gpu_frame = 0;
        assert_eq!(prof.finish_frame(true, false, dsnap), (true, false));
        dsnap.gpu_frame = 2;
        assert_eq!(prof.finish_frame(true, false, dsnap), (false, true));
        assert_eq!(prof.finish_frame(true, false, dsnap), (false, false));

        // 2. Headless Rune Runtime + RelicCompositor integration on idle `Sculpture`:
        let mut rt = Runtime::new(
            AppState::default(),
            view,
            (1408.0, 768.0),
            Env::new(true, 1.0),
        );
        rt.on_key = Some(on_key);
        let mut comp = RelicCompositor::with_config(crate::relic_config::build_relic_config());
        // Settle initial camera/sculpture motion.
        for _ in 0..240 {
            if !rt.state.is_moving() {
                break;
            }
            rt.state.step(1.0 / 60.0);
        }
        assert!(!rt.state.is_moving(), "Sculpture scene is at rest");
        comp.step_headless(&mut rt, 0.0);
        assert!(!comp.animating(), "compositor rests when idle");

        // Open F3 profiler and click `perf-btn-gpu-detail` to toggle Detailed mode, plus Shift+F3.
        rt.key(KeyEvent {
            key: Key::Function(3),
            mods: rune::Mods::default(),
        });
        comp.step_headless(&mut rt, 0.0);
        assert!(rt.state.show_perf_overlay);
        assert!(!rt.state.profiler.is_detailed());
        assert!(
            !comp.animating(),
            "opening F3 on idle headless scene stays at rest"
        );

        let (bx, by) = rt
            .find("perf-btn-gpu-detail")
            .expect("perf-btn-gpu-detail button");
        rt.pointer_down(bx, by);
        rt.pointer_up(bx, by);
        comp.step_headless(&mut rt, 0.0);
        assert!(rt.state.profiler.is_detailed());
        assert!(
            !comp.animating(),
            "toggling Detailed GPU timing mode via HUD button keeps idle animating() == false"
        );

        // If a headless GPU adapter is available, verify full `Compositor::render` converges to
        // `comp.animating() == false` with `show_perf_overlay = true` in Detailed mode!
        if let Ok(gpu) = GpuContext::headless_with(GpuContextOptions::new().with_gpu_timings(true))
        {
            let mut ui = UiRenderer::new(&gpu.device, OFFSCREEN_FORMAT);
            let target = Offscreen::new(&gpu.device, 320, 200);
            for _ in 0..12 {
                rt.frame(0.0);
                let mut encoder = gpu
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
                comp.render(&mut Frame {
                    device: &gpu.device,
                    queue: &gpu.queue,
                    encoder: &mut encoder,
                    target: &target.view,
                    format: OFFSCREEN_FORMAT,
                    size: (320, 200),
                    dt: 0.0,
                    update_ms: 0.0,
                    rt: &mut rt,
                    ui: &mut ui,
                });
                gpu.queue.submit([encoder.finish()]);
                if !comp.animating() {
                    break;
                }
            }
            assert!(
                !comp.animating(),
                "GPU RelicCompositor rests strictly at animating() == false with Detailed F3 profiler open"
            );
            assert!(rt.state.profiler.snapshot.stats.draw_calls > 0);
        }
    }
}
