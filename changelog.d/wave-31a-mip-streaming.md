## Wave 31A — Demand-Driven Async Mip Streaming & VRAM Residency Budget

- **`relic-core` (`TextureStreamingConfig`, `TextureStreamingStats`):** added opt-in demand-driven 2D texture mip-streaming and VRAM residency budget configuration (`enabled: false` by default, `vram_budget_bytes`, `max_upload_bytes_per_frame`, `min_resident_dim`, `evict_after_frames`) with `Default` and `with_*` builders, plus screen-space texel demand helpers (`projected_texture_footprint_px`, `projected_aabb_instance_footprint_px`, `desired_mip_level`).
- **`relic-render` (`TextureCache`, `Renderer`, `EmbeddedViewport`, `ViewportPool`):**
  - First-sight uploads of textures exceeding `min_resident_dim` upload only their low-resolution resident tail (`<= min_resident_dim`) on frame 1 to eliminate first-sight upload hitches.
  - Visible scene primitives record screen-space mip demand each frame and promote pending textures toward their desired mip in footprint-priority order within `max_upload_bytes_per_frame`, preserving resident GPU tail mips via deferred GPU-to-GPU copies and updating material/primitive bind groups in place.
  - When resident 2D texture memory exceeds `vram_budget_bytes`, cold high-resolution textures deterministically demote back to their low-resolution tail on the GPU (and evict completely once unused past `evict_after_frames`).
  - Exposed `TextureStreamingStats` (`resident_bytes`, `budget_bytes`, `pending_promotions`, `promoted_this_frame`, `demoted_this_frame`, `tail_only_textures`, `uploaded_bytes_this_frame`) on `Renderer`, `EmbeddedViewport`, and `ViewportPool`.
