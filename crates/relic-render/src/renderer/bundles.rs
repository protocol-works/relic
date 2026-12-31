//! Cached [`wgpu::RenderBundle`] replay for static opaque PBR mesh draws.
//!
//! When the prepared opaque mesh draw list and all referenced GPU pipelines, buffers, and bind
//! groups stay unchanged across consecutive frames, [`OpaqueBundleCache`] records the full
//! sequence of `set_pipeline` / `set_bind_group` / `set_vertex_buffer` / `set_index_buffer` /
//! `draw_indexed` calls once into a [`wgpu::RenderBundle`] and replays it in a single
//! `RenderPass::execute_bundles` call on subsequent frames.

use std::hash::{Hash, Hasher};

use super::Renderer;
use super::opaque::GpuIndirectKind;
use super::shadow_cache::DeterministicHasher;
use crate::mesh::{
    ActiveMeshDrawState, LitPipelineLayoutKind, MeshDrawEncoder, OpaqueColorMode, lit_layout_kind,
};

/// Deduplicates redundant [`wgpu::RenderPass`] and [`wgpu::RenderBundleEncoder`] state binds
/// (`pipeline`, `@group(0..=3)`, vertex buffer slots `0..=3`, and index buffer) across adjacent
/// direct and GPU-indirect mesh draws.
pub(super) struct TrackedMeshEncoder<'a, 'e, E> {
    inner: &'e mut E,
    layout: Option<LitPipelineLayoutKind>,
    pipeline: Option<&'a wgpu::RenderPipeline>,
    bind_groups: [Option<&'a wgpu::BindGroup>; 4],
    vertex_buffers: [Option<wgpu::BufferSlice<'a>>; 4],
    index_buffer: Option<(wgpu::BufferSlice<'a>, wgpu::IndexFormat)>,
}

impl<'a, 'e, E: MeshDrawEncoder<'a>> TrackedMeshEncoder<'a, 'e, E> {
    #[inline]
    pub(super) fn new(inner: &'e mut E) -> Self {
        Self {
            inner,
            layout: None,
            pipeline: None,
            bind_groups: [None; 4],
            vertex_buffers: [None; 4],
            index_buffer: None,
        }
    }

    /// Invalidates cached bind-group slots whenever the pipeline layout tier changes while
    /// preserving bound vertex and index buffers.
    #[inline]
    pub(super) fn notify_layout(&mut self, next_layout: LitPipelineLayoutKind) {
        if self.layout != Some(next_layout) {
            self.layout = Some(next_layout);
            self.bind_groups = [None; 4];
        }
    }

    /// Clears all tracked GPU slots and `mesh_state` before yielding the raw inner encoder to a
    /// non-mesh render pass (such as skinned, VAT, custom shader, or sprite draws).
    #[inline]
    pub(super) fn inner_mut_and_reset(&mut self, mesh_state: &mut ActiveMeshDrawState) -> &mut E {
        self.layout = None;
        self.pipeline = None;
        self.bind_groups = [None; 4];
        self.vertex_buffers = [None; 4];
        self.index_buffer = None;
        *mesh_state = ActiveMeshDrawState::default();
        self.inner
    }

    #[inline]
    pub(super) fn into_inner(self) -> &'e mut E {
        self.inner
    }
}

impl<'a, E: MeshDrawEncoder<'a>> MeshDrawEncoder<'a> for TrackedMeshEncoder<'a, '_, E> {
    #[inline]
    fn set_mesh_pipeline(&mut self, pipeline: &'a wgpu::RenderPipeline) {
        if self.pipeline != Some(pipeline) {
            self.inner.set_mesh_pipeline(pipeline);
            self.pipeline = Some(pipeline);
        }
    }

    #[inline]
    fn set_mesh_bind_group(&mut self, index: u32, bind_group: &'a wgpu::BindGroup) {
        if let Some(slot) = self.bind_groups.get_mut(index as usize) {
            if *slot == Some(bind_group) {
                return;
            }
            *slot = Some(bind_group);
        }
        self.inner.set_mesh_bind_group(index, bind_group);
    }

    #[inline]
    fn set_mesh_vertex_buffer(&mut self, slot: u32, buffer_slice: wgpu::BufferSlice<'a>) {
        if let Some(tracked) = self.vertex_buffers.get_mut(slot as usize) {
            if tracked.is_some_and(|prev| {
                prev.buffer() == buffer_slice.buffer()
                    && prev.offset() == buffer_slice.offset()
                    && prev.size() == buffer_slice.size()
            }) {
                return;
            }
            *tracked = Some(buffer_slice);
        }
        self.inner.set_mesh_vertex_buffer(slot, buffer_slice);
    }

    #[inline]
    fn set_mesh_index_buffer(
        &mut self,
        buffer_slice: wgpu::BufferSlice<'a>,
        index_format: wgpu::IndexFormat,
    ) {
        let next = (buffer_slice, index_format);
        if self.index_buffer.is_some_and(|(prev, fmt)| {
            fmt == index_format
                && prev.buffer() == buffer_slice.buffer()
                && prev.offset() == buffer_slice.offset()
                && prev.size() == buffer_slice.size()
        }) {
            return;
        }
        self.index_buffer = Some(next);
        self.inner.set_mesh_index_buffer(buffer_slice, index_format);
    }

    #[inline]
    fn draw_mesh_indexed(
        &mut self,
        indices: std::ops::Range<u32>,
        base_vertex: i32,
        instances: std::ops::Range<u32>,
    ) {
        self.inner
            .draw_mesh_indexed(indices, base_vertex, instances);
    }

    #[cfg(feature = "compute")]
    #[inline]
    fn draw_mesh_indexed_indirect(
        &mut self,
        indirect_buffer: &'a wgpu::Buffer,
        indirect_offset: wgpu::BufferAddress,
    ) {
        self.inner
            .draw_mesh_indexed_indirect(indirect_buffer, indirect_offset);
    }
}

/// Cached opaque-phase [`wgpu::RenderBundle`] owned by [`Renderer`].
#[derive(Debug)]
pub(super) struct OpaqueBundleCache {
    enabled: bool,
    last_signature: Option<u64>,
    stable_frames: u32,
    bundle: Option<(u64, bool, wgpu::RenderBundle)>,
    active_this_frame: bool,
}

impl Default for OpaqueBundleCache {
    fn default() -> Self {
        Self {
            enabled: true,
            last_signature: None,
            stable_frames: 0,
            bundle: None,
            active_this_frame: false,
        }
    }
}

impl OpaqueBundleCache {
    #[inline]
    pub(super) fn enabled(&self) -> bool {
        self.enabled
    }

    #[inline]
    pub(super) fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
        if !enabled {
            self.invalidate();
        }
    }

    /// Drops the cached bundle and resets stability tracking.
    pub(super) fn invalidate(&mut self) {
        self.bundle = None;
        self.last_signature = None;
        self.stable_frames = 0;
        self.active_this_frame = false;
    }

    /// Disables replay for the current view (used during offscreen views so the main view's
    /// cached bundle is preserved across frames).
    #[inline]
    pub(super) fn pause_for_view(&mut self) {
        self.active_this_frame = false;
    }

    /// Returns the active [`wgpu::RenderBundle`] to replay in
    /// [`Renderer::draw_opaque_phase_with_prepass`], if one matches `prepass_ran`.
    #[inline]
    pub(super) fn active_bundle_for(&self, prepass_ran: bool) -> Option<&wgpu::RenderBundle> {
        if !self.active_this_frame {
            return None;
        }
        self.bundle
            .as_ref()
            .filter(|(_, cached_prepass, _)| *cached_prepass == prepass_ran)
            .map(|(_, _, b)| b)
    }

    /// Whether the prepared frame will replay its opaque mesh draws via a cached
    /// [`wgpu::RenderBundle`].
    #[inline]
    pub(super) fn is_active(&self) -> bool {
        self.active_this_frame && self.bundle.is_some()
    }
}

impl Renderer {
    /// Enables or disables [`wgpu::RenderBundle`] caching for static opaque mesh draws (default
    /// `true`).
    ///
    /// When enabled, unchanged opaque mesh draw lists replay through `RenderPass::execute_bundles`
    /// after two consecutive matching frames, avoiding redundant CPU command encoding and WebGPU
    /// validation overhead while invalidating automatically on any draw, buffer, bind-group, or
    /// format change.
    pub fn set_render_bundles(&mut self, enabled: bool) {
        self.opaque_bundle.set_enabled(enabled);
    }

    /// Whether [`wgpu::RenderBundle`] caching for static opaque mesh draws is enabled.
    #[inline]
    pub fn render_bundles(&self) -> bool {
        self.opaque_bundle.enabled()
    }

    /// Invalidates the cached opaque [`wgpu::RenderBundle`], forcing a rebuild on the next stable
    /// frame sequence.
    pub fn invalidate_render_bundles(&mut self) {
        self.opaque_bundle.invalidate();
    }

    fn compute_opaque_bundle_signature(&self, prepass_ran: bool) -> u64 {
        let mut h = DeterministicHasher::default();
        self.formats.color.hash(&mut h);
        self.formats.depth.hash(&mut h);
        h.mix_u64(u64::from(self.formats.samples));
        h.mix_u64(self.formats_generation);
        h.write_bool(prepass_ran);
        h.write_bool(self.lit_frame.has_area_lights);
        h.write_bool(self.single_tap_shadows);
        h.mix_u64(self.shared_lit_scene.bg_generation());
        h.mix_u64(self.material_bg_generation);
        h.mix_u64(self.surface_details.generation());
        h.mix_u64(self.opaque_draws.len() as u64);

        for draw in &self.opaque_draws {
            h.write_bool(draw.bindless_collapsed);
            if draw.bindless_collapsed {
                continue;
            }
            draw.key.hash(&mut h);
            draw.pipeline.hash(&mut h);
            draw.profile.hash(&mut h);
            draw.tex.hash(&mut h);
            draw.tbdr_tier.hash(&mut h);
            h.write_bool(draw.solid);
            draw.gpu_indirect.hash(&mut h);
            let Some(batch) = self.batches.get_id(draw.batch_id) else {
                h.mix_u64(0);
                continue;
            };
            #[cfg(feature = "compute")]
            match draw.gpu_indirect {
                GpuIndirectKind::Direct => {}
                GpuIndirectKind::RetainedCompacted => {
                    if let Some(cull_batch) = self.gpu_culled_batch(&draw.key) {
                        h.mix_u64(cull_batch.buffer_generation());
                        h.write_bool(cull_batch.two_phase_this_frame);
                    } else {
                        h.mix_u64(0);
                    }
                }
                GpuIndirectKind::AutoBatchCompacted(slot) => {
                    if let Some(auto_slot) = self
                        .gpu_cull
                        .culler
                        .as_ref()
                        .and_then(|c| c.auto_batches.slot(slot))
                    {
                        h.mix_u64(auto_slot.buffer_generation());
                        h.write_bool(auto_slot.two_phase_this_frame);
                    } else {
                        h.mix_u64(0);
                    }
                }
                GpuIndirectKind::WholeDrawIndirect(_) => {
                    if let Some(culler) = self.gpu_cull.culler.as_ref() {
                        h.mix_u64(culler.whole_draws.buffer_generation());
                        h.write_bool(draw.solid && culler.whole_draws.two_phase_solid_this_frame);
                    } else {
                        h.mix_u64(0);
                    }
                }
            }
            let count = batch.pass.count();
            let full_retained = matches!(draw.gpu_indirect, GpuIndirectKind::RetainedCompacted);
            let start = if full_retained {
                0
            } else {
                draw.range.start.min(count)
            };
            let end = if full_retained {
                count
            } else {
                draw.range.end.min(count)
            };
            h.mix_u64(u64::from(start));
            h.mix_u64(u64::from(end));
            h.mix_u64(u64::from(batch.pass.index_count()));
            h.mix_u64(batch.pass.buffer_generation());
            h.write_bool(batch.uses_shared_scene_bg);
            if !batch.uses_shared_scene_bg {
                h.mix_u64(batch.pass.scene_bg_generation());
            }
        }
        h.finish()
    }

    /// Updates or reuses the cached opaque-phase [`wgpu::RenderBundle`] for the prepared main view.
    pub(super) fn prepare_opaque_bundle(&mut self, device: &wgpu::Device) {
        if self.offscreen.pass.is_some() {
            self.opaque_bundle.pause_for_view();
            return;
        }
        if !self.opaque_bundle.enabled
            || self.opaque_draws.is_empty()
            || self.opaque_draws.iter().all(|d| d.bindless_collapsed)
        {
            self.opaque_bundle.active_this_frame = false;
            return;
        }

        let prepass_ran = self.depth_prepass() && self.has_solid_opaque_draws();
        let sig = self.compute_opaque_bundle_signature(prepass_ran);
        if self
            .opaque_bundle
            .bundle
            .as_ref()
            .is_some_and(|(cached_sig, cached_prepass, _)| {
                *cached_sig == sig && *cached_prepass == prepass_ran
            })
        {
            self.opaque_bundle.last_signature = Some(sig);
            self.opaque_bundle.stable_frames = self.opaque_bundle.stable_frames.saturating_add(1);
            self.opaque_bundle.active_this_frame = true;
            return;
        }

        if self.opaque_bundle.last_signature == Some(sig) {
            let color_formats = [Some(self.formats.color)];
            let mut encoder =
                device.create_render_bundle_encoder(&wgpu::RenderBundleEncoderDescriptor {
                    label: Some("relic-opaque-render-bundle"),
                    color_formats: &color_formats,
                    depth_stencil: Some(wgpu::RenderBundleDepthStencil {
                        format: self.formats.depth,
                        depth_read_only: false,
                        // WebGPU/Dawn treats depth-only formats (e.g. `Depth32Float`, `stencil_ops:
                        // None`) as `stencilReadOnly = true` on the render pass; matching it here
                        // avoids `StencilReadOnly` validation errors in `ExecuteBundles`.
                        stencil_read_only: !self.formats.depth.has_stencil_aspect(),
                    }),
                    sample_count: self.formats.samples,
                    multiview: None,
                });
            {
                let mut mesh_state = ActiveMeshDrawState::default();
                let mut tracked = TrackedMeshEncoder::new(&mut encoder);
                let solid_mode = if prepass_ran {
                    OpaqueColorMode::SolidAfterPrepass
                } else {
                    OpaqueColorMode::Solid
                };
                for draw in self.solid_opaque_draws() {
                    if draw.bindless_collapsed {
                        continue;
                    }
                    tracked.notify_layout(lit_layout_kind(draw.pipeline, draw.profile));
                    self.draw_mesh_with_state(&mut tracked, draw, solid_mode, &mut mesh_state);
                }
                for draw in self.nonsolid_opaque_draws() {
                    if draw.bindless_collapsed {
                        continue;
                    }
                    tracked.notify_layout(lit_layout_kind(draw.pipeline, draw.profile));
                    self.draw_mesh_with_state(
                        &mut tracked,
                        draw,
                        OpaqueColorMode::Standard,
                        &mut mesh_state,
                    );
                }
            }
            let bundle = encoder.finish(&wgpu::RenderBundleDescriptor {
                label: Some("relic-opaque-render-bundle"),
            });
            self.opaque_bundle.bundle = Some((sig, prepass_ran, bundle));
            self.opaque_bundle.stable_frames = self.opaque_bundle.stable_frames.saturating_add(1);
            self.opaque_bundle.active_this_frame = true;
        } else {
            self.opaque_bundle.bundle = None;
            self.opaque_bundle.last_signature = Some(sig);
            self.opaque_bundle.stable_frames = 1;
            self.opaque_bundle.active_this_frame = false;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::SharedMeshPipelines;
    use crate::{GpuContext, TargetFormats};

    #[derive(Default)]
    struct CountingEncoder {
        pipelines: u32,
        bind_groups: [u32; 4],
        vertex_buffers: [u32; 4],
        index_buffers: u32,
        draws: u32,
    }

    impl<'a> MeshDrawEncoder<'a> for CountingEncoder {
        fn set_mesh_pipeline(&mut self, _pipeline: &'a wgpu::RenderPipeline) {
            self.pipelines += 1;
        }

        fn set_mesh_bind_group(&mut self, index: u32, _bind_group: &'a wgpu::BindGroup) {
            self.bind_groups[index as usize] += 1;
        }

        fn set_mesh_vertex_buffer(&mut self, slot: u32, _buffer_slice: wgpu::BufferSlice<'a>) {
            self.vertex_buffers[slot as usize] += 1;
        }

        fn set_mesh_index_buffer(
            &mut self,
            _buffer_slice: wgpu::BufferSlice<'a>,
            _index_format: wgpu::IndexFormat,
        ) {
            self.index_buffers += 1;
        }

        fn draw_mesh_indexed(
            &mut self,
            _indices: std::ops::Range<u32>,
            _base_vertex: i32,
            _instances: std::ops::Range<u32>,
        ) {
            self.draws += 1;
        }

        #[cfg(feature = "compute")]
        fn draw_mesh_indexed_indirect(
            &mut self,
            _indirect_buffer: &'a wgpu::Buffer,
            _indirect_offset: wgpu::BufferAddress,
        ) {
            self.draws += 1;
        }
    }

    #[test]
    fn tracked_mesh_encoder_skips_redundant_binds_and_rebinds_distinct_slices_or_layouts() {
        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let shared = SharedMeshPipelines::new(&gpu.device, TargetFormats::single_sample());
        let pipe = shared.pipeline_for_mode(
            crate::mesh::MeshPipelineKey::OPAQUE,
            crate::mesh::MeshColorMode::STANDARD,
        );
        let mat_bg = shared.resources().defaults.bind_group();
        let buf_a = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test-buf-a"),
            size: 512,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::INDEX,
            mapped_at_creation: false,
        });
        let buf_lm = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test-buf-lm"),
            size: 64,
            usage: wgpu::BufferUsages::VERTEX,
            mapped_at_creation: false,
        });

        let mut spy = CountingEncoder::default();
        let mut mesh_state = ActiveMeshDrawState::default();
        let mut tracked = TrackedMeshEncoder::new(&mut spy);

        // Two draws sharing pipeline, mat_bg, vb0, vb2, and ib, differing only in vb1 slice range.
        for start in [0_u64, 256_u64] {
            tracked.notify_layout(LitPipelineLayoutKind::Standard);
            tracked.set_mesh_pipeline(pipe);
            tracked.set_mesh_bind_group(1, mat_bg);
            tracked.set_mesh_vertex_buffer(0, buf_a.slice(..));
            tracked.set_mesh_vertex_buffer(1, buf_a.slice(start..start + 256));
            tracked.set_mesh_vertex_buffer(2, buf_lm.slice(..));
            tracked.set_mesh_index_buffer(buf_a.slice(..), wgpu::IndexFormat::Uint16);
            tracked.draw_mesh_indexed(0..3, 0, 0..1);
        }

        // Layout switch invalidates bind groups while keeping vertex/index buffers intact.
        tracked.notify_layout(LitPipelineLayoutKind::Detail);
        tracked.set_mesh_bind_group(1, mat_bg);
        tracked.set_mesh_vertex_buffer(2, buf_lm.slice(..));

        // External pass reset clears all tracked slots.
        let _ = tracked.inner_mut_and_reset(&mut mesh_state);
        tracked.set_mesh_vertex_buffer(2, buf_lm.slice(..));

        assert_eq!(spy.pipelines, 1);
        assert_eq!(spy.bind_groups[1], 2, "rebound once after layout change");
        assert_eq!(spy.vertex_buffers[0], 1);
        assert_eq!(
            spy.vertex_buffers[1], 2,
            "distinct slice ranges must rebind"
        );
        assert_eq!(spy.vertex_buffers[2], 2, "rebound only after reset");
        assert_eq!(spy.index_buffers, 1);
        assert_eq!(spy.draws, 2);
    }
}
