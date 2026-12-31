//! Compute-pass and depth-prepass orchestration (`#[cfg(feature = "compute")]`) for
//! [`super::bindless_gpu_cull::BindlessGpuDrivenState`] on [`super::Renderer`].

use relic_core::Camera;

use super::Renderer;
use super::bindless_opaque::{BindlessOpaqueGpu, BindlessOpaqueState};
use crate::compute::HiZPyramid;
use crate::context::{CameraBinding, SceneUniforms};
use crate::target::OffscreenTarget;

impl Renderer {
    /// Executes the GPU-driven bindless Hi-Z + frustum + LOD compute pass and depth prepass
    /// sequence when no separate `GpuInstanceCuller` batches are active in the view.
    pub(super) fn encode_bindless_only_cull_and_depth_prepass(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        camera: &Camera,
        target: &OffscreenTarget,
    ) -> bool {
        if !target.has_depth() || !self.depth_prepass {
            self.bindless_opaque
                .dispatch_cull_compute(device, queue, encoder, camera, None);
            return false;
        }

        let (w, h, samples) = (target.width(), target.height(), target.samples());
        let has_regular_solid = self
            .solid_opaque_draws()
            .iter()
            .any(|d| !d.bindless_collapsed && !d.is_gpu_indirect());

        let cfg = self.bindless_opaque.gpu_driven.config();
        let cull_cam = self
            .bindless_opaque
            .gpu_driven
            .resolve_cull_camera_or(camera);

        // 1. If Freeze Cull Camera is active from a different camera pose and its occluder Hi-Z
        //    has not yet been captured, render a 1-shot occluder depth snapshot from `cull_cam`
        //    before clearing `target` depth for the live render `camera`.
        if cfg.freeze_cull_camera
            && cfg.hiz_occlusion
            && has_regular_solid
            && self.bindless_opaque.gpu_driven.frozen_hiz_key != Some((cull_cam, w, h))
            && cull_cam != *camera
        {
            self.capture_frozen_occluder_hiz(device, queue, encoder, &cull_cam, target);
        }

        if has_regular_solid {
            // 2a. Render regular solid occluders (walls, towers, floors) from `camera`.
            let prepass_ran = self.encode_regular_non_bindless_depth_prepass(encoder, target);

            // 2b. Build or reuse `HiZPyramid`.
            let update_live_hiz = cfg.hiz_occlusion && !cfg.freeze_cull_camera;
            let latch_same_cam_hiz = cfg.hiz_occlusion
                && cfg.freeze_cull_camera
                && cull_cam == *camera
                && self.bindless_opaque.gpu_driven.frozen_hiz_key != Some((cull_cam, w, h));
            if (update_live_hiz || latch_same_cam_hiz)
                && let Some(depth_view) = target.depth_view()
            {
                if self.bindless_opaque.gpu_driven.hiz.is_none() {
                    self.bindless_opaque.gpu_driven.hiz = HiZPyramid::try_new(device);
                }
                if let Some(hiz) = &mut self.bindless_opaque.gpu_driven.hiz {
                    hiz.encode(device, queue, encoder, depth_view, w, h, samples);
                    self.bindless_opaque.gpu_driven.frozen_hiz_key = Some((cull_cam, w, h));
                }
            }

            // 2c. Single-pass GPU frustum + Hi-Z + LOD cull & indirect compaction.
            self.bindless_opaque
                .dispatch_cull_with_internal_hiz(device, queue, encoder, camera);

            // 2d. Stamp surviving bindless props into depth (`LoadOp::Load`).
            if let Some(mut pass) = target.begin_depth_prepass_load(encoder) {
                self.draw_bindless_depth_prepass(&mut pass);
            }
            prepass_ran
        } else {
            if cfg.freeze_cull_camera && self.bindless_opaque.gpu_driven.frozen_hiz_key.is_some() {
                self.bindless_opaque
                    .dispatch_cull_with_internal_hiz(device, queue, encoder, camera);
            } else {
                self.bindless_opaque
                    .dispatch_cull_compute(device, queue, encoder, camera, None);
            }
            let timestamps = self.pass_timestamps("depth prepass");
            let Some(mut pass) = target.begin_depth_prepass(encoder, timestamps) else {
                return false;
            };
            self.draw_bindless_depth_prepass(&mut pass);
            true
        }
    }

    pub(super) fn capture_frozen_occluder_hiz(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        frozen_cam: &Camera,
        target: &OffscreenTarget,
    ) {
        let (w, h, samples) = (target.width(), target.height(), target.samples());
        let resources = self.mesh_shared.resources();
        if self
            .bindless_opaque
            .gpu_driven
            .frozen_depth_camera
            .is_none()
        {
            let cb = CameraBinding::new(device);
            let bg = resources.create_depth_bind_group(&cb.buffer);
            self.bindless_opaque.gpu_driven.frozen_depth_camera = Some((cb, bg));
        }
        let Some((cam_binding, depth_bg)) =
            self.bindless_opaque.gpu_driven.frozen_depth_camera.as_ref()
        else {
            return;
        };
        let frozen_uniforms = SceneUniforms::new(frozen_cam, [0.0; 3], 0.0);
        queue.write_buffer(&cam_binding.buffer, 0, bytemuck::bytes_of(&frozen_uniforms));

        if let Some(mut pass) = target.begin_depth_prepass(encoder, None) {
            pass.set_bind_group(0, depth_bg, &[]);
            let mut active_double_sided: Option<bool> = None;
            let mut active_batch_ptr = 0usize;
            for draw in self.solid_opaque_draws() {
                if draw.bindless_collapsed
                    || matches!(
                        draw.gpu_indirect,
                        super::opaque::GpuIndirectKind::RetainedCompacted
                            | super::opaque::GpuIndirectKind::AutoBatchCompacted(_)
                    )
                {
                    continue;
                }
                let Some(batch) = self.batches.get_id(draw.batch_id) else {
                    continue;
                };
                let ds = draw.pipeline.double_sided;
                if active_double_sided != Some(ds) {
                    pass.set_pipeline(self.mesh_shared.depth_pipeline(ds));
                    active_double_sided = Some(ds);
                }
                batch.pass.draw_depth_prepass_tracked(
                    &mut pass,
                    draw.range.clone(),
                    &mut active_batch_ptr,
                );
            }
        }
        if let Some(depth_view) = target.depth_view() {
            if self.bindless_opaque.gpu_driven.hiz.is_none() {
                self.bindless_opaque.gpu_driven.hiz = HiZPyramid::try_new(device);
            }
            if let Some(hiz) = &mut self.bindless_opaque.gpu_driven.hiz {
                hiz.encode(device, queue, encoder, depth_view, w, h, samples);
                self.bindless_opaque.gpu_driven.frozen_hiz_key = Some((*frozen_cam, w, h));
            }
        }
    }

    fn encode_regular_non_bindless_depth_prepass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        target: &OffscreenTarget,
    ) -> bool {
        let timestamps = self.pass_timestamps("depth prepass");
        let Some(mut pass) = target.begin_depth_prepass(encoder, timestamps) else {
            return false;
        };
        pass.set_bind_group(0, &self.depth_camera_bg, &[]);
        let mut active_double_sided: Option<bool> = None;
        let mut active_batch_ptr = 0usize;
        for draw in self.solid_opaque_draws() {
            if draw.is_gpu_indirect() || draw.bindless_collapsed {
                continue;
            }
            let Some(batch) = self.batches.get_id(draw.batch_id) else {
                continue;
            };
            let ds = draw.pipeline.double_sided;
            if active_double_sided != Some(ds) {
                pass.set_pipeline(self.mesh_shared.depth_pipeline(ds));
                active_double_sided = Some(ds);
            }
            batch.pass.draw_depth_prepass_tracked(
                &mut pass,
                draw.range.clone(),
                &mut active_batch_ptr,
            );
        }
        true
    }
}

impl BindlessOpaqueState {
    pub(super) fn dispatch_cull_with_internal_hiz(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        camera: &Camera,
    ) {
        let Self {
            gpu: Some(BindlessOpaqueGpu { batch, pass, .. }),
            gpu_driven,
            ..
        } = self
        else {
            return;
        };
        let hiz_ref = gpu_driven.hiz.as_ref();
        if let Some(culler) = &mut gpu_driven.culler {
            let _ = culler.encode_cull_into_pass_buffers(
                device, queue, encoder, camera, hiz_ref, batch, pass,
            );
        }
        gpu_driven.needs_compute_encode = false;
    }

    pub(super) fn dispatch_cull_compute(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        camera: &Camera,
        external_hiz: Option<&HiZPyramid>,
    ) {
        let Self {
            gpu: Some(BindlessOpaqueGpu { batch, pass, .. }),
            gpu_driven,
            ..
        } = self
        else {
            return;
        };
        let use_frozen_hiz =
            gpu_driven.config().freeze_cull_camera && gpu_driven.frozen_hiz_key.is_some();
        let hiz_ref = if use_frozen_hiz {
            gpu_driven.hiz.as_ref()
        } else {
            external_hiz
        };
        if let Some(culler) = &mut gpu_driven.culler {
            let _ = culler.encode_cull_into_pass_buffers(
                device, queue, encoder, camera, hiz_ref, batch, pass,
            );
        }
        gpu_driven.needs_compute_encode = false;
    }
}
