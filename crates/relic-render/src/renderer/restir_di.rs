//! [`Renderer`] integration hooks for [`crate::RestirDiPass`].

use relic_core::Scene;

#[cfg(feature = "compute")]
use super::MeshDraw;
use super::Renderer;
#[cfg(feature = "compute")]
use super::opaque::GpuIndirectKind;
#[cfg(feature = "compute")]
use crate::target::OffscreenTarget;

impl Renderer {
    /// Whether a [`crate::RestirDiPass`] has been lazily allocated on this renderer (remains
    /// `false` with zero VRAM / zero pipelines while ReSTIR DI is disabled).
    #[inline]
    pub fn has_restir_di_pass(&self) -> bool {
        self.restir_di.is_some()
    }

    /// Per-frame telemetry from the active [`crate::RestirDiPass`], if allocated.
    #[inline]
    pub fn restir_di_stats(&self) -> Option<crate::restir_di::RestirDiStats> {
        self.restir_di
            .as_ref()
            .map(crate::restir_di::RestirDiPass::stats)
    }

    /// Resets accumulated temporal reservoir history on [`crate::RestirDiPass`], if allocated.
    pub fn reset_restir_di_history(&mut self) {
        if let Some(pass) = &mut self.restir_di {
            pass.reset_history();
        }
    }

    /// Whether [`crate::RestirDiPass`] owns unshadowed point and non-gobo unshadowed spot lights
    /// on the current view so the forward pass can omit them without double-shading.
    pub(super) fn restir_di_handles_unshadowed_lights(
        &self,
        scene: &Scene,
        right_camera: Option<&relic_core::Camera>,
        target_size: Option<[u32; 2]>,
    ) -> bool {
        #[cfg(feature = "compute")]
        {
            right_camera.is_none()
                && target_size.is_some()
                && self.offscreen.pass.is_none()
                && crate::restir_di::supports_restir_di_compute(&self.device)
                && scene
                    .restir_di
                    .as_ref()
                    .is_some_and(|cfg| cfg.sanitized().active())
        }
        #[cfg(not(feature = "compute"))]
        {
            let _ = (scene, right_camera, target_size);
            false
        }
    }

    pub(super) fn prepare_restir_di(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        worlds: &[glam::Mat4],
        camera: &relic_core::Camera,
        target_size: [u32; 2],
    ) {
        if let Some(cfg) = scene.restir_di.as_ref().filter(|c| c.active()) {
            let render_origin = self.floating_origin.active_origin.0;
            let pass = self.restir_di.get_or_insert_with(|| {
                crate::restir_di::RestirDiPass::with_hook(
                    device,
                    self.formats,
                    self.color_hook.as_ref(),
                )
            });
            #[cfg(feature = "dynamic-bounce")]
            let bounce: &[relic_core::PointLight] = &self.lit_frame.dynamic_bounce_lights;
            #[cfg(not(feature = "dynamic-bounce"))]
            let bounce: &[relic_core::PointLight] = &[];
            pass.prepare(
                device,
                queue,
                (scene, worlds, render_origin),
                bounce,
                cfg,
                camera,
                self.formats,
                target_size,
                self.hdr_output,
                self.direct_exposure,
            );
        } else if let Some(pass) = &mut self.restir_di {
            pass.clear_frame();
        }
    }

    #[cfg(feature = "compute")]
    pub(super) fn encode_restir_di(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        target: &OffscreenTarget,
    ) {
        if self.offscreen.pass.is_some() {
            return;
        }
        let Some(mut restir_pass) = self.restir_di.take() else {
            return;
        };
        if restir_pass.has_draws() {
            let timer = self.gpu_timer.as_ref().map(crate::timing::GpuTimer::passes);
            let mut belt = std::mem::replace(
                &mut self.staging_belt,
                crate::upload::StagingBelt::new(device.clone(), 1024),
            );
            restir_pass.encode_passes(
                device,
                queue,
                encoder,
                target,
                &mut belt,
                timer,
                |pass, pipes| {
                    self.stamp_opaque_meshes_into_restir_gbuffer(pass, pipes);
                },
            );
            self.staging_belt = belt;
        }
        self.restir_di = Some(restir_pass);
    }

    #[cfg(feature = "compute")]
    fn stamp_opaque_meshes_into_restir_gbuffer(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        pipes: &crate::restir_di::RestirGbufferPipelines,
    ) {
        let mut active_pipe_idx: Option<(bool, bool)> = None;
        let mut active_batch_ptr = 0_usize;
        let mut active_mat_ptr = 0_usize;

        for (is_cutout_list, draws) in [
            (false, self.solid_opaque_draws()),
            (true, self.nonsolid_opaque_draws()),
        ] {
            for draw in draws {
                self.stamp_one_restir_mesh_draw(
                    pass,
                    pipes,
                    draw,
                    is_cutout_list,
                    &mut active_pipe_idx,
                    &mut active_batch_ptr,
                    &mut active_mat_ptr,
                );
            }
        }
    }

    #[cfg(feature = "compute")]
    fn stamp_one_restir_mesh_draw(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        pipes: &crate::restir_di::RestirGbufferPipelines,
        draw: &MeshDraw,
        alpha_cutout: bool,
        active_pipe_idx: &mut Option<(bool, bool)>,
        active_batch_ptr: &mut usize,
        active_mat_ptr: &mut usize,
    ) {
        let Some(batch) = self.batches.get_id(draw.batch_id) else {
            return;
        };
        let pipe_key = (alpha_cutout, draw.pipeline.double_sided);
        if *active_pipe_idx != Some(pipe_key) {
            pass.set_pipeline(pipes.pipeline(pipe_key.0, pipe_key.1));
            pass.set_bind_group(0, &pipes.gbuf_uniform_bg, &[]);
            *active_pipe_idx = Some(pipe_key);
            *active_mat_ptr = 0;
        }
        let mat_bg = self.material_bgs.get(draw.tex);

        match draw.gpu_indirect {
            GpuIndirectKind::Direct => {
                batch.pass.draw_shadow_cutout_tracked(
                    pass,
                    mat_bg,
                    draw.range.clone(),
                    active_batch_ptr,
                    active_mat_ptr,
                );
            }
            GpuIndirectKind::RetainedCompacted => {
                if let Some(cull_batch) = self.gpu_culled_batch(&draw.key) {
                    let late_buf = cull_batch
                        .two_phase_this_frame
                        .then_some(cull_batch.late_instance_buf.as_ref())
                        .flatten();
                    batch.pass.draw_material_indirect_tracked(
                        pass,
                        mat_bg,
                        &cull_batch.early_instance_buf,
                        late_buf,
                        &cull_batch.indirect_args_buf,
                        crate::compute::cull::EARLY_INDIRECT_OFFSET,
                        crate::compute::cull::LATE_INDIRECT_OFFSET,
                        active_batch_ptr,
                        active_mat_ptr,
                    );
                }
            }
            GpuIndirectKind::AutoBatchCompacted(slot) => {
                if let Some(auto_slot) = self
                    .gpu_cull
                    .culler
                    .as_ref()
                    .and_then(|c| c.auto_batches.slot(slot))
                {
                    let late_buf = auto_slot
                        .two_phase_this_frame
                        .then_some(auto_slot.late_instance_buf.as_ref())
                        .flatten();
                    batch.pass.draw_material_indirect_tracked(
                        pass,
                        mat_bg,
                        &auto_slot.early_instance_buf,
                        late_buf,
                        &auto_slot.indirect_args_buf,
                        crate::compute::cull::EARLY_INDIRECT_OFFSET,
                        crate::compute::cull::LATE_INDIRECT_OFFSET,
                        active_batch_ptr,
                        active_mat_ptr,
                    );
                }
            }
            GpuIndirectKind::WholeDrawIndirect(slot) => {
                if let Some(culler) = self.gpu_cull.culler.as_ref() {
                    let (early_off, late_off) = self.whole_draw_indirect_offsets(slot, draw.solid);
                    batch.pass.draw_material_indirect_slice_tracked(
                        pass,
                        mat_bg,
                        draw.range.clone(),
                        &culler.whole_draws.indirect_args_buf,
                        early_off,
                        late_off,
                        active_batch_ptr,
                        active_mat_ptr,
                    );
                }
            }
        }
    }
}
