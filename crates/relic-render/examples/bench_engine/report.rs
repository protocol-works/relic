//! Shared per-pass GPU timing aggregation and machine-readable JSON reporting for `bench_engine`.

use std::collections::BTreeMap;
use std::error::Error;
use std::fmt;
use std::path::Path;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use relic_render::{CpuFrameTimings, GpuTimingDetail, GpuTimings, RenderStats};

use super::Stats;

/// CLI timing configuration shared across benchmark modules.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct TimingFlags {
    pub(crate) gpu_timings: bool,
    pub(crate) detailed_timings: bool,
}

impl TimingFlags {
    pub(crate) fn detail(self) -> GpuTimingDetail {
        if self.detailed_timings {
            GpuTimingDetail::Detailed
        } else {
            GpuTimingDetail::Coarse
        }
    }
}

/// Per-pass GPU milliseconds of every sampled frame, by pass name in first-run order.
#[derive(Default)]
pub(crate) struct PassSamples {
    order: Vec<&'static str>,
    samples: BTreeMap<&'static str, Vec<f64>>,
    totals: Vec<f64>,
}

impl PassSamples {
    pub(crate) fn record(&mut self, timings: &GpuTimings) {
        for &(name, ms) in timings.passes() {
            if !self.samples.contains_key(name) {
                self.order.push(name);
            }
            self.samples.entry(name).or_default().push(ms);
        }
        self.totals.push(timings.total_ms());
    }

    /// Prints the median of each pass, or why there are none.
    pub(crate) fn print_medians(&self) {
        if self.totals.is_empty() {
            println!("          GPU per-pass timings unavailable (no timestamp queries)");
            return;
        }
        for name in &self.order {
            let ms = Stats::from_samples(&self.samples[name]);
            println!("          {name:<24}: median {:7.3} ms", ms.median);
        }
        let total = Stats::from_samples(&self.totals);
        println!(
            "          {:<24}: median {:7.3} ms ({} frames)",
            "sum of passes",
            total.median,
            self.totals.len()
        );
    }

    pub(crate) fn sum_median(&self) -> Option<f64> {
        (!self.totals.is_empty()).then(|| Stats::from_samples(&self.totals).median)
    }

    pub(crate) fn pass_medians(&self) -> Vec<(String, f64)> {
        self.order
            .iter()
            .map(|&name| {
                (
                    name.to_owned(),
                    Stats::from_samples(&self.samples[name]).median,
                )
            })
            .collect()
    }
}

/// Hardware adapter metadata recorded in the JSON report.
#[derive(Clone, Debug)]
pub(crate) struct AdapterMeta {
    pub(crate) name: String,
    pub(crate) backend: String,
    pub(crate) device_type: String,
}

/// One benchmark row in the machine-readable JSON report.
#[derive(Clone, Debug)]
pub(crate) struct BenchRow {
    pub(crate) name: String,
    pub(crate) unit: &'static str,
    pub(crate) stats: Stats,
    pub(crate) sum_of_passes_ms: Option<f64>,
    pub(crate) passes_ms: Vec<(String, f64)>,
    pub(crate) cpu: Option<CpuFrameTimings>,
    pub(crate) draws: Option<u32>,
    pub(crate) triangles: Option<u64>,
    pub(crate) compiled_pipelines: Option<u32>,
    pub(crate) pipeline_switches: Option<u32>,
    pub(crate) bind_group_switches: Option<u32>,
    pub(crate) vertex_buffer_switches: Option<u32>,
    pub(crate) bytes_uploaded: Option<u64>,
}

impl BenchRow {
    pub(crate) fn scalar(name: impl Into<String>, unit: &'static str, stats: Stats) -> Self {
        Self {
            name: name.into().trim().to_owned(),
            unit,
            stats,
            sum_of_passes_ms: None,
            passes_ms: Vec::new(),
            cpu: None,
            draws: None,
            triangles: None,
            compiled_pipelines: None,
            pipeline_switches: None,
            bind_group_switches: None,
            vertex_buffer_switches: None,
            bytes_uploaded: None,
        }
    }

    pub(crate) fn with_passes(mut self, passes: &PassSamples) -> Self {
        self.sum_of_passes_ms = passes.sum_median();
        self.passes_ms = passes.pass_medians();
        self
    }

    pub(crate) fn with_render_stats(mut self, stats: RenderStats) -> Self {
        self.cpu = Some(stats.cpu);
        self.draws = Some(stats.draw_calls);
        self.triangles = Some(stats.triangles);
        self.compiled_pipelines = Some(stats.cpu.compiled_pipelines);
        self.pipeline_switches = Some(stats.pipeline_switches);
        self.bind_group_switches = Some(stats.bind_group_switches);
        self.vertex_buffer_switches = Some(stats.vertex_buffer_switches);
        self.bytes_uploaded = Some(stats.bytes_uploaded);
        self
    }
}

/// Prints finer CPU sub-phase timings and encoder state-change / upload counters under a
/// benchmark row when `--detailed-timings` is active.
pub(crate) fn print_detailed_cpu_and_encoder(stats: RenderStats) {
    let c = stats.cpu;
    let upload_kib = stats.bytes_uploaded as f64 / 1024.0;
    println!(
        "          {:<24}: prep {:4} us (graph {}, collect {}, sort {}, shadow {}, upload {}) | enc {:4} us",
        "cpu phases",
        c.prepare_us,
        c.graph_us,
        c.collect_us,
        c.sort_us,
        c.shadow_cull_us,
        c.upload_us,
        c.encode_us,
    );
    println!(
        "          {:<24}: draws {}, pipe {}, bg {}, vb {}, upload {:.1} KiB (bundle={})",
        "encoder & upload",
        stats.draw_calls,
        stats.pipeline_switches,
        stats.bind_group_switches,
        stats.vertex_buffer_switches,
        upload_kib,
        c.opaque_bundle_hit,
    );
}

/// Complete JSON report emitted by `bench_engine --json <path>`.
#[derive(Clone, Debug)]
pub(crate) struct BenchReport {
    pub(crate) commit: String,
    pub(crate) timestamp_unix_s: u64,
    pub(crate) adapter: Option<AdapterMeta>,
    pub(crate) timing: TimingFlags,
    pub(crate) rows: Vec<BenchRow>,
}

impl BenchReport {
    pub(crate) fn new(timing: TimingFlags) -> Self {
        Self {
            commit: current_git_commit(),
            timestamp_unix_s: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.as_secs()),
            adapter: None,
            timing,
            rows: Vec::new(),
        }
    }

    pub(crate) fn set_adapter(&mut self, info: &wgpu::AdapterInfo) {
        self.adapter = Some(AdapterMeta {
            name: info.name.clone(),
            backend: format!("{:?}", info.backend),
            device_type: format!("{:?}", info.device_type),
        });
    }

    pub(crate) fn push(&mut self, row: BenchRow) {
        self.rows.push(row);
    }

    pub(crate) fn to_json(&self) -> String {
        let mut out = String::with_capacity(4096);
        out.push_str("{\n");
        out.push_str("  \"schema_version\": 1,\n");
        push_fmt(
            &mut out,
            format_args!("  \"commit\": {},\n", json_str(&self.commit)),
        );
        push_fmt(
            &mut out,
            format_args!("  \"timestamp_unix_s\": {},\n", self.timestamp_unix_s),
        );
        match &self.adapter {
            Some(a) => {
                out.push_str("  \"adapter\": {\n");
                push_fmt(
                    &mut out,
                    format_args!("    \"name\": {},\n", json_str(&a.name)),
                );
                push_fmt(
                    &mut out,
                    format_args!("    \"backend\": {},\n", json_str(&a.backend)),
                );
                push_fmt(
                    &mut out,
                    format_args!("    \"device_type\": {}\n", json_str(&a.device_type)),
                );
                out.push_str("  },\n");
            }
            None => out.push_str("  \"adapter\": null,\n"),
        }
        push_fmt(
            &mut out,
            format_args!("  \"gpu_timings\": {},\n", self.timing.gpu_timings),
        );
        push_fmt(
            &mut out,
            format_args!(
                "  \"detailed_timings\": {},\n",
                self.timing.detailed_timings
            ),
        );
        out.push_str("  \"benchmarks\": [\n");
        for (i, row) in self.rows.iter().enumerate() {
            if i > 0 {
                out.push_str(",\n");
            }
            write_row_json(&mut out, row);
        }
        if !self.rows.is_empty() {
            out.push('\n');
        }
        out.push_str("  ]\n}\n");
        out
    }

    pub(crate) fn write_to(&self, path: &Path) -> Result<(), Box<dyn Error>> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(path, self.to_json())?;
        Ok(())
    }
}

fn push_fmt(out: &mut String, args: fmt::Arguments<'_>) {
    // Writing to a `String` is infallible in `std::fmt`.
    if fmt::write(out, args).is_err() {
        unreachable!();
    }
}

fn write_row_json(out: &mut String, row: &BenchRow) {
    out.push_str("    {\n");
    push_fmt(
        out,
        format_args!("      \"name\": {},\n", json_str(&row.name)),
    );
    push_fmt(
        out,
        format_args!("      \"unit\": {},\n", json_str(row.unit)),
    );
    push_fmt(
        out,
        format_args!("      \"median\": {},\n", json_f64(row.stats.median)),
    );
    push_fmt(
        out,
        format_args!("      \"mean\": {},\n", json_f64(row.stats.mean)),
    );
    push_fmt(
        out,
        format_args!("      \"p90\": {},\n", json_f64(row.stats.p90)),
    );
    push_fmt(
        out,
        format_args!("      \"min\": {},\n", json_f64(row.stats.min)),
    );
    match row.sum_of_passes_ms {
        Some(v) => push_fmt(
            out,
            format_args!("      \"sum_of_passes_ms\": {},\n", json_f64(v)),
        ),
        None => out.push_str("      \"sum_of_passes_ms\": null,\n"),
    }
    if row.passes_ms.is_empty() {
        out.push_str("      \"passes_ms\": {},\n");
    } else {
        out.push_str("      \"passes_ms\": {\n");
        for (idx, (k, v)) in row.passes_ms.iter().enumerate() {
            let comma = if idx + 1 < row.passes_ms.len() {
                ","
            } else {
                ""
            };
            push_fmt(
                out,
                format_args!("        {}: {}{comma}\n", json_str(k), json_f64(*v)),
            );
        }
        out.push_str("      },\n");
    }
    match row.cpu {
        Some(c) => {
            out.push_str("      \"cpu\": {\n");
            push_fmt(
                out,
                format_args!("        \"prepare_us\": {},\n", c.prepare_us),
            );
            push_fmt(out, format_args!("        \"graph_us\": {},\n", c.graph_us));
            push_fmt(
                out,
                format_args!("        \"collect_us\": {},\n", c.collect_us),
            );
            push_fmt(out, format_args!("        \"sort_us\": {},\n", c.sort_us));
            push_fmt(
                out,
                format_args!("        \"shadow_cull_us\": {},\n", c.shadow_cull_us),
            );
            push_fmt(out, format_args!("        \"cull_us\": {},\n", c.cull_us));
            push_fmt(
                out,
                format_args!("        \"upload_us\": {},\n", c.upload_us),
            );
            push_fmt(
                out,
                format_args!("        \"encode_us\": {},\n", c.encode_us),
            );
            push_fmt(
                out,
                format_args!("        \"opaque_bundle_hit\": {},\n", c.opaque_bundle_hit),
            );
            push_fmt(
                out,
                format_args!("        \"compiled_pipelines\": {}\n", c.compiled_pipelines),
            );
            out.push_str("      },\n");
        }
        None => out.push_str("      \"cpu\": null,\n"),
    }
    write_opt_u32(out, "draws", row.draws, true);
    write_opt_u64(out, "triangles", row.triangles, true);
    write_opt_u32(out, "compiled_pipelines", row.compiled_pipelines, true);
    write_opt_u32(out, "pipeline_switches", row.pipeline_switches, true);
    write_opt_u32(out, "bind_group_switches", row.bind_group_switches, true);
    write_opt_u32(
        out,
        "vertex_buffer_switches",
        row.vertex_buffer_switches,
        true,
    );
    write_opt_u64(out, "bytes_uploaded", row.bytes_uploaded, false);
    out.push_str("    }");
}

fn write_opt_u32(out: &mut String, key: &str, val: Option<u32>, trailing_comma: bool) {
    let comma = if trailing_comma { "," } else { "" };
    match val {
        Some(v) => push_fmt(out, format_args!("      \"{key}\": {v}{comma}\n")),
        None => push_fmt(out, format_args!("      \"{key}\": null{comma}\n")),
    }
}

fn write_opt_u64(out: &mut String, key: &str, val: Option<u64>, trailing_comma: bool) {
    let comma = if trailing_comma { "," } else { "" };
    match val {
        Some(v) => push_fmt(out, format_args!("      \"{key}\": {v}{comma}\n")),
        None => push_fmt(out, format_args!("      \"{key}\": null{comma}\n")),
    }
}

fn json_f64(v: f64) -> String {
    if v.is_finite() {
        format!("{v:.4}")
    } else {
        "null".to_owned()
    }
}

fn json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                push_fmt(&mut out, format_args!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn current_git_commit() -> String {
    Command::new("git")
        .args(["rev-parse", "--short", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "unknown".to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bench_report_json_emits_expected_fields_and_escapes_strings() {
        let mut rep = BenchReport::new(TimingFlags {
            gpu_timings: true,
            detailed_timings: true,
        });
        rep.commit = "abc1234".to_owned();
        rep.timestamp_unix_s = 1_700_000_000;
        rep.adapter = Some(AdapterMeta {
            name: "Apple \"M5\" GPU".to_owned(),
            backend: "Metal".to_owned(),
            device_type: "IntegratedGpu".to_owned(),
        });
        let mut row = BenchRow::scalar(
            "native 2560x1440 TAA",
            "ms/frame",
            Stats {
                median: 4.125,
                mean: 4.2,
                p90: 4.5,
                min: 3.9,
            },
        );
        row.sum_of_passes_ms = Some(3.85);
        row.passes_ms = vec![
            ("ssao:depth-mip".to_owned(), 0.12),
            ("ssao:trace".to_owned(), 0.45),
            ("bloom:prefilter".to_owned(), 0.18),
        ];
        row.cpu = Some(CpuFrameTimings {
            prepare_us: 120,
            graph_us: 5,
            collect_us: 25,
            sort_us: 7,
            shadow_cull_us: 8,
            cull_us: 45,
            upload_us: 60,
            encode_us: 210,
            opaque_bundle_hit: true,
            compiled_pipelines: 12,
        });
        row.draws = Some(196);
        row.triangles = Some(123_456);
        row.compiled_pipelines = Some(12);
        row.pipeline_switches = Some(8);
        row.bind_group_switches = Some(19);
        row.vertex_buffer_switches = Some(14);
        row.bytes_uploaded = Some(65_536);
        rep.push(row);

        let json = rep.to_json();
        assert!(json.contains("\"schema_version\": 1"));
        assert!(json.contains("\"Apple \\\"M5\\\" GPU\""));
        assert!(json.contains("\"detailed_timings\": true"));
        assert!(json.contains("\"ssao:depth-mip\": 0.1200"));
        assert!(json.contains("\"graph_us\": 5"));
        assert!(json.contains("\"collect_us\": 25"));
        assert!(json.contains("\"sort_us\": 7"));
        assert!(json.contains("\"shadow_cull_us\": 8"));
        assert!(json.contains("\"opaque_bundle_hit\": true"));
        assert!(json.contains("\"compiled_pipelines\": 12"));
        assert!(json.contains("\"draws\": 196"));
        assert!(json.contains("\"triangles\": 123456"));
        assert!(json.contains("\"pipeline_switches\": 8"));
        assert!(json.contains("\"bind_group_switches\": 19"));
        assert!(json.contains("\"vertex_buffer_switches\": 14"));
        assert!(json.contains("\"bytes_uploaded\": 65536"));
    }
}
