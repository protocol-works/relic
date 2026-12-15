//! The `F3` / `--perf` console readout: the renderer's per-frame counters, as the shared HUD
//! snapshot, and its per-pass GPU timings.

use relic::prelude::{GpuTimings, RenderStats};
use relic_example_scenes::{RenderStatsSnapshot, format_compact_u64, format_particle_count};

use super::DemoWorld;

/// Copies the GPU frame counters into the scene crate's UI-free snapshot type.
pub(crate) fn snapshot_from_gpu_stats(s: RenderStats) -> RenderStatsSnapshot {
    RenderStatsSnapshot {
        draw_calls: s.draw_calls,
        instances: s.instances,
        culled_meshes: s.culled_meshes,
        active_lods: s.active_lods,
        triangles: s.triangles,
        active_lights: s.active_lights,
        shadow_tiles: s.shadow_tiles,
        particles: s.particles,
        sprites: s.sprites,
        lines: s.lines,
        cached_batches: s.cached_batches,
        cached_textures: s.cached_textures,
    }
}

/// The `[gpu]` line of the perf readout: each pass's GPU time, or why there is none.
pub(crate) fn format_gpu_timings(timings: Option<&GpuTimings>) -> String {
    let Some(timings) = timings else {
        return String::from("[gpu] per-pass timings unavailable (no timestamp queries)");
    };
    let mut line = format!("[gpu] {:.2} ms", timings.total_ms());
    for (name, ms) in timings.passes() {
        line.push_str(&format!(" · {name} {ms:.2}"));
    }
    line
}

impl DemoWorld {
    pub(crate) fn format_perf_line(&self) -> String {
        let snap = self.frame_stats.snapshot(self.render_stats);
        let rs = snap.render;
        format!(
            "[perf] {:.0} FPS (avg {:.2} ms, max {:.2} ms) · draws={} instances={} culled={} lods={} tris={} · lights={} shadows={} · particles={} sprites={} lines={} · batches={} textures={}",
            snap.smoothed_fps,
            snap.avg_ms,
            snap.max_ms,
            rs.draw_calls,
            rs.instances,
            rs.culled_meshes,
            rs.active_lods,
            format_compact_u64(rs.triangles),
            rs.active_lights,
            rs.shadow_tiles,
            format_particle_count(rs.particles as usize),
            rs.sprites,
            rs.lines,
            rs.cached_batches,
            rs.cached_textures,
        )
    }
}
