//! Conversion from the renderer's per-frame counters to the shared HUD snapshot.

use relic::prelude::RenderStats;
use relic_example_scenes::RenderStatsSnapshot;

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
