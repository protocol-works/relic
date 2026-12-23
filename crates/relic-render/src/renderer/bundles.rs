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
use crate::mesh::{ActiveMeshDrawState, OpaqueColorMode};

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
        h.mix_u64(self.shared_lit_scene.bg_generation());
        h.mix_u64(self.material_bg_generation);
        h.mix_u64(self.surface_details.generation());
        h.mix_u64(self.opaque_draws.len() as u64);

        for draw in &self.opaque_draws {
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
        if !self.opaque_bundle.enabled || self.opaque_draws.is_empty() {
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
            let mut mesh_state = ActiveMeshDrawState::default();
            let solid_mode = if prepass_ran {
                OpaqueColorMode::SolidAfterPrepass
            } else {
                OpaqueColorMode::Solid
            };
            for draw in self.solid_opaque_draws() {
                self.draw_mesh_with_state(&mut encoder, draw, solid_mode, &mut mesh_state);
            }
            for draw in self.nonsolid_opaque_draws() {
                self.draw_mesh_with_state(
                    &mut encoder,
                    draw,
                    OpaqueColorMode::Standard,
                    &mut mesh_state,
                );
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
