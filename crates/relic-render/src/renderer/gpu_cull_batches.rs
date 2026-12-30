//! Promotion and indirect draw helpers for non-retained opaque `MeshDraw`s
//! (`AutoBatchCompacted` and `WholeDrawIndirect`) on [`super::Renderer`].

use relic_core::Camera;

use super::Renderer;
#[cfg(feature = "compute")]
use super::opaque::GpuIndirectKind;
use super::opaque::{GpuOcclusionConfig, GpuOcclusionStats};

#[cfg(feature = "compute")]
use crate::compute::{
    cull::{CullCameras, EARLY_INDIRECT_OFFSET, GpuInstanceCuller, LATE_INDIRECT_OFFSET},
    cull_draw::WHOLE_DRAW_INDIRECT_STRIDE,
};

impl Renderer {
    /// Returns the active [`GpuOcclusionConfig`] on this renderer.
    #[inline]
    pub fn gpu_occlusion_config(&self) -> GpuOcclusionConfig {
        self.gpu_cull.config
    }

    /// Configures GPU-driven compute frustum and two-phase `Hi-Z` indirect occlusion culling
    /// thresholds and toggles ([`GpuOcclusionConfig`]).
    ///
    /// Preserves graceful CPU fallback on builds without `--features compute` or downlevel
    /// non-compute adapters.
    pub fn set_gpu_occlusion_config(&mut self, config: GpuOcclusionConfig) {
        #[cfg(feature = "compute")]
        {
            let next_enabled = config.enabled && self.gpu_cull.supported;
            let changed = self.gpu_cull.config != config || self.gpu_cull.enabled != next_enabled;
            self.gpu_cull.config = config;
            self.gpu_cull.enabled = next_enabled;
            if changed {
                self.opaque_bundle.invalidate();
                if let Some(culler) = self.gpu_cull.culler.as_mut() {
                    culler.reset_history();
                }
            }
        }
        #[cfg(not(feature = "compute"))]
        {
            self.gpu_cull.config = config;
            self.gpu_cull.enabled = false;
        }
    }

    /// Reads back aggregated GPU indirect draw and instance occlusion-culling telemetry for the
    /// most recently submitted frame (`--features compute`; intended for benchmarks and parity
    /// tests — normal frames perform zero CPU readbacks).
    #[cfg(feature = "compute")]
    pub fn read_gpu_occlusion_stats(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<GpuOcclusionStats, crate::RenderError> {
        let Some(culler) = self.gpu_cull.culler.as_ref() else {
            return Ok(GpuOcclusionStats::default());
        };
        if !self.gpu_cull.is_enabled() {
            return Ok(GpuOcclusionStats::default());
        }
        culler.read_occlusion_stats(device, queue)
    }

    /// Promotes eligible non-retained opaque `MeshDraw`s (after their `InstanceData` slices have
    /// been uploaded into each `GeoBatch`) to either per-instance two-phase GPU Hi-Z compaction
    /// (`AutoBatchCompacted`) or batched 8-corner world-AABB whole-draw two-phase Hi-Z indirect
    /// culling (`WholeDrawIndirect`, writing `instance_count = 0 | N` with `first_instance = 0`).
    pub(super) fn promote_opaque_batches_to_gpu_cull(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        camera: &Camera,
        right_camera: Option<&Camera>,
        target_size: Option<[u32; 2]>,
    ) {
        #[cfg(feature = "compute")]
        {
            let Some([w, h]) = target_size else {
                return;
            };
            if !self.use_gpu_cull_for_view(target_size)
                || !self.gpu_cull.config.cull_opaque_batches
                || !self.depth_prepass
                || !self.has_solid_opaque_draws()
            {
                return;
            }
            let cfg = self.gpu_cull.config;

            let retained_active = self
                .gpu_cull
                .culler
                .as_ref()
                .is_some_and(GpuInstanceCuller::has_camera_drawn_batches);

            let mut eligible_draws = 0_u32;
            let mut eligible_tris = 0_u64;
            let mut any_auto_batch = false;
            let mut min_direct_solid_coarse = u8::MAX;

            for draw in &self.opaque_draws {
                if draw.is_gpu_indirect() || draw.bindless_collapsed {
                    continue;
                }
                let insts = draw.range.len() as u32;
                if insts == 0 {
                    continue;
                }
                let Some(batch) = self.batches.get_id(draw.batch_id) else {
                    continue;
                };
                let mesh_tris = batch.tri_count;
                if mesh_tris == 0 {
                    continue;
                }
                if draw.solid {
                    min_direct_solid_coarse = min_direct_solid_coarse.min(draw.coarse_depth_bucket);
                }
                let draw_tris = u64::from(insts) * mesh_tris;
                if insts >= cfg.min_auto_batch_instances
                    && draw_tris >= cfg.min_auto_batch_triangles
                    && batch.mesh.local_aabb().is_some()
                {
                    any_auto_batch = true;
                }
                if draw.world_aabb.is_some() {
                    eligible_draws += 1;
                    eligible_tris = eligible_tris.saturating_add(draw_tris);
                }
            }

            let whole_draw_worthwhile = retained_active
                || any_auto_batch
                || (eligible_draws >= cfg.min_opaque_draws
                    && eligible_tris >= cfg.min_opaque_triangles);
            if !any_auto_batch && !whole_draw_worthwhile {
                return;
            }

            let has_deeper_solid = self
                .solid_opaque_draws()
                .iter()
                .any(|d| !d.is_gpu_indirect() && d.coarse_depth_bucket > min_direct_solid_coarse);

            let (gpu_cull, opaque_draws, batches) =
                (&mut self.gpu_cull, &mut self.opaque_draws, &self.batches);
            let Some(culler) = gpu_cull.ensure_culler(device) else {
                return;
            };
            let dims = (w.max(1), h.max(1));
            let prior_valid = culler.prior_hiz_valid(
                CullCameras {
                    primary: camera,
                    secondary: right_camera,
                },
                dims,
            );

            // On Frame 0 / camera cuts (`!prior_valid`), keep the frontmost coarse depth bucket of
            // direct solid draws unpromoted when there are deeper draws behind it so foreground
            // walls seed `cur_hiz` in `encode_regular_solid_depth_prepass` on the very first frame.
            let keep_front_bucket_direct =
                !prior_valid && has_deeper_solid && min_direct_solid_coarse < u8::MAX;

            // `opaque_draws` is strictly partitioned `Solid` first, then non-solid, satisfying
            // `GpuWholeDrawCuller::push_draw`'s `[0..solid_count]` ordering invariant.
            for draw in opaque_draws {
                if draw.is_gpu_indirect() || draw.bindless_collapsed {
                    continue;
                }
                let insts = draw.range.len() as u32;
                if insts == 0 {
                    continue;
                }
                if keep_front_bucket_direct
                    && draw.solid
                    && draw.coarse_depth_bucket == min_direct_solid_coarse
                {
                    continue;
                }
                let Some(batch) = batches.get_id(draw.batch_id) else {
                    continue;
                };
                let index_count = batch.pass.index_count();
                let mesh_tris = batch.tri_count;
                if mesh_tris == 0 {
                    continue;
                }
                let draw_tris = u64::from(insts) * mesh_tris;
                if insts >= cfg.min_auto_batch_instances
                    && draw_tris >= cfg.min_auto_batch_triangles
                    && let Some(local_aabb) = batch.mesh.local_aabb()
                {
                    let slot = culler.auto_batches.register_batch(
                        device,
                        queue,
                        draw.key,
                        batch.pass.instance_buffer(),
                        draw.range.start,
                        insts,
                        index_count,
                        local_aabb,
                        draw.solid,
                    );
                    draw.gpu_indirect = GpuIndirectKind::AutoBatchCompacted(slot);
                } else if whole_draw_worthwhile && let Some(world_aabb) = draw.world_aabb {
                    let slot =
                        culler
                            .whole_draws
                            .push_draw(world_aabb, index_count, insts, draw.solid);
                    draw.gpu_indirect = GpuIndirectKind::WholeDrawIndirect(slot);
                }
            }
            culler.whole_draws.prepare_buffers(device);
        }
        #[cfg(not(feature = "compute"))]
        {
            let _ = (
                device,
                queue,
                camera,
                right_camera,
                target_size,
                GpuOcclusionStats::default,
            );
        }
    }

    #[cfg(feature = "compute")]
    #[inline]
    pub(super) fn whole_draw_indirect_offsets(&self, slot: u32, solid: bool) -> (u64, Option<u64>) {
        let base = u64::from(slot) * WHOLE_DRAW_INDIRECT_STRIDE;
        let two_phase = solid
            && self
                .gpu_cull
                .culler
                .as_ref()
                .is_some_and(|c| c.whole_draws.two_phase_solid_this_frame);
        (
            base + EARLY_INDIRECT_OFFSET,
            two_phase.then_some(base + LATE_INDIRECT_OFFSET),
        )
    }
}
