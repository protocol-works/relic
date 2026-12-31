//! [`EffectComposer`] entry points for [`TsrStage`]: render-resolution Halton(2, 3) camera
//! jitter, internal render-scale synchronization, dynamic velocity & reactive-mask routing, and
//! temporal settling queries.

use glam::Vec2;
use relic_core::{Camera, Scene};

use super::super::EffectComposer;
use super::super::taa::{is_camera_cut, reprojection_matrix, taa_jitter_ndc};
use super::super::taa_velocity::TaaVelocityPipeline;
use super::super::upscale::scaled_extent;
use super::{TsrStage, matrices_close};
use crate::motion::ReactiveMotion;

impl EffectComposer {
    /// Initial `(hdr_w, hdr_h)` for `output_size` given `config` (scales immediately when TSR
    /// upscaling is active on construction).
    pub(in crate::post) fn initial_hdr_size(
        output: (u32, u32),
        config: &super::super::PostProcessConfig,
    ) -> (u32, u32) {
        if config.tsr.upscales() {
            config.tsr.preset.scaled_dimensions(output.0, output.1)
        } else {
            output
        }
    }

    /// Synchronizes [`Self::hdr_target`] when a [`Self::set_config`] call changes TSR's internal
    /// render scale while targets are resident, so [`Self::width`], [`Self::height`], and
    /// [`Self::hdr_target`] immediately reflect the active [`crate::TsrPreset`].
    pub(in crate::post) fn sync_render_scale_on_config_change(&mut self) {
        if self.targets_released {
            return;
        }
        let scale = self.effective_render_scale();
        let wanted = if self.config.upscales() && scale < 1.0 {
            (
                scaled_extent(self.output_size.0, scale),
                scaled_extent(self.output_size.1, scale),
            )
        } else {
            self.output_size
        };
        if (self.hdr_target.width(), self.hdr_target.height()) != wanted {
            let device = self.device.clone();
            let (ow, oh) = self.output_size;
            self.ensure_output_size(&device, ow, oh);
        }
    }

    /// Returns `true` when Temporal Super-Resolution ([`crate::TsrConfig`]) is enabled on this
    /// composer.
    #[inline]
    #[must_use]
    pub const fn tsr_active(&self) -> bool {
        self.config.tsr.enabled
    }

    /// Returns `true` when Temporal Super-Resolution is enabled and reconstructing a larger
    /// [`Self::output_size`] from a scaled [`Self::hdr_target`].
    #[must_use]
    pub fn tsr_upscaling(&self) -> bool {
        self.config.tsr.enabled
            && (self.hdr_target.width(), self.hdr_target.height()) != self.output_size
    }

    /// Returns `true` if [`TsrStage`]'s GPU targets are currently allocated.
    #[must_use]
    pub fn has_tsr_attachments(&self) -> bool {
        self.lazy.tsr.as_ref().is_some_and(|s| s.has_attachments())
    }

    /// Pixel-area ratio `(render_w * render_h) / (out_w * out_h)` fed to [`TsrStage`].
    pub(in crate::post) fn tsr_input_area(&self) -> f32 {
        let (w, h) = (self.hdr_target.width(), self.hdr_target.height());
        let (ow, oh) = self.output_size;
        if (w, h) == (ow, oh) {
            return 1.0;
        }
        (w as f32 * h as f32) / (ow.max(1) as f32 * oh.max(1) as f32)
    }

    /// Returns `camera` shifted by this frame's render-resolution Halton(2, 3) sub-pixel jitter
    /// while [`crate::TsrConfig`] is enabled, or `camera` unchanged otherwise.
    pub fn tsr_jittered_camera(&mut self, camera: &Camera) -> Camera {
        let cfg = self.config.tsr;
        if !cfg.enabled {
            return *camera;
        }
        let device = self.device.clone();
        let (w, h) = (self.hdr_target.width(), self.hdr_target.height());
        let phases = cfg.jitter_phases_for_area(self.tsr_input_area());
        let stage = self
            .lazy
            .tsr
            .get_or_insert_with(|| Box::new(TsrStage::new(&device)));
        stage.check_continuity(&camera.with_jitter(Vec2::ZERO), phases);
        camera.with_jitter(taa_jitter_ndc(stage.history.jitter_index(), phases, w, h))
    }

    /// Returns `true` while TSR is enabled and its temporal accumulation has not yet converged
    /// across its scale-adapted jitter sequence.
    #[must_use]
    pub fn tsr_settling(&self) -> bool {
        self.config.tsr.enabled && self.lazy.tsr.as_ref().is_none_or(|s| s.is_settling())
    }

    pub(in crate::post) fn note_tsr_content_changed(&mut self) {
        if let Some(stage) = self.lazy.tsr.as_mut().filter(|_| self.config.tsr.enabled) {
            stage.external_change = true;
        }
    }

    pub(in crate::post) fn reset_tsr_history(&mut self) {
        if let Some(stage) = &mut self.lazy.tsr {
            stage.reset_history();
        }
    }

    pub(in crate::post) fn shift_tsr_origin(
        &mut self,
        prev_origin: relic_core::WorldOrigin,
        new_origin: relic_core::WorldOrigin,
    ) {
        if let Some(stage) = &mut self.lazy.tsr
            && let Some(prev_cam) = &mut stage.prev_camera
        {
            *prev_cam = prev_cam
                .with_world_origin(prev_origin)
                .relative_to(new_origin.0);
        }
    }

    pub(in crate::post) fn prepare_tsr_velocity_with(
        &mut self,
        device: &wgpu::Device,
        uploader: &mut crate::upload::BufferUploader<'_>,
        camera: &Camera,
        objects_moved: bool,
        content_changed: bool,
    ) -> bool {
        let input = (self.hdr_target.width(), self.hdr_target.height());
        let output = self.output_size;
        let hdr_format = self.hdr_format();
        let Some(stage) = self.lazy.tsr.as_mut().filter(|_| self.config.tsr.enabled) else {
            return false;
        };
        stage.objects_moved = objects_moved;
        stage.content_changed = content_changed;
        stage.active_stamped = false;
        if !objects_moved {
            return false;
        }
        stage.ensure_targets(device, input, output, hdr_format);
        let unjittered = camera.with_jitter(Vec2::ZERO).view_proj();
        let prev = stage.prev_camera.map_or(unjittered, |c| c.view_proj());
        stage
            .velocity
            .upload_camera_with(uploader, camera.view_proj(), unjittered, prev);
        stage.stamped = true;
        stage.active_stamped = true;
        stage.motion_rect = [0.0, 0.0, input.0 as f32, input.1 as f32];
        stage.active_motion_depth_slot = stage.motion_depth_slot & 1;
        true
    }

    pub(in crate::post) fn set_tsr_motion_rect(&mut self, rect: [f32; 4]) {
        if let Some(stage) = self.lazy.tsr.as_mut().filter(|_| self.config.tsr.enabled) {
            stage.motion_rect = rect;
        }
    }

    pub(in crate::post) fn tsr_prev_view_proj(&self) -> Option<glam::Mat4> {
        self.lazy
            .tsr
            .as_ref()
            .and_then(|s| s.prev_camera.map(|c| c.view_proj()))
    }

    pub(in crate::post) fn note_tsr_scene(&mut self, scene: &Scene) {
        let hooked = self.lazy.color_hook.is_some();
        let Some(stage) = self.lazy.tsr.as_mut().filter(|_| self.config.tsr.enabled) else {
            return;
        };
        stage.scene = stage.watch.observe(scene, hooked);
    }

    pub(in crate::post) fn prepare_tsr_reactive_mask(&mut self, device: &wgpu::Device) -> bool {
        let input = (self.hdr_target.width(), self.hdr_target.height());
        let output = self.output_size;
        let hdr_format = self.hdr_format();
        let Some(stage) = self.lazy.tsr.as_mut().filter(|_| self.config.tsr.enabled) else {
            return false;
        };
        stage.ensure_targets(device, input, output, hdr_format);
        true
    }

    pub(in crate::post) fn begin_tsr_reactive_mask<'e>(
        &'e self,
        encoder: &'e mut wgpu::CommandEncoder,
    ) -> Option<wgpu::RenderPass<'e>> {
        let stage = self.lazy.tsr.as_ref()?;
        let t = stage.targets.as_ref()?;
        if stage.reactive_last {
            encoder.copy_texture_to_texture(
                t.reactive.texture.as_image_copy(),
                t.reactive_prev.texture.as_image_copy(),
                wgpu::Extent3d {
                    width: t.input.0,
                    height: t.input.1,
                    depth_or_array_layers: 1,
                },
            );
        }
        Some(encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("relic-tsr-reactive-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &t.reactive.view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: self.timestamps("reactive mask"),
            occlusion_query_set: None,
            multiview_mask: None,
        }))
    }

    pub(in crate::post) fn begin_tsr_last_reactive_mask<'e>(
        &mut self,
        encoder: &'e mut wgpu::CommandEncoder,
    ) -> Option<wgpu::RenderPass<'e>> {
        let stage = self.lazy.tsr.as_mut()?;
        let t = stage.targets.as_ref()?;
        let load = if std::mem::replace(&mut stage.reactive_last, true) {
            wgpu::LoadOp::Load
        } else {
            wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT)
        };
        Some(encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("relic-tsr-last-reactive-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &t.reactive_prev.view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        }))
    }

    pub(in crate::post) fn tsr_reactive_motion(
        &self,
        jittered_camera: &Camera,
    ) -> Option<ReactiveMotion<'_>> {
        let stage = self.lazy.tsr.as_ref()?;
        let slot = stage.active_motion_depth_slot & 1;
        let view_proj = jittered_camera.view_proj();
        let prev = stage.prev_camera.map_or_else(
            || jittered_camera.with_jitter(Vec2::ZERO).view_proj(),
            |c| c.view_proj(),
        );
        Some(ReactiveMotion {
            reproject: reprojection_matrix(view_proj, prev, jittered_camera.jitter),
            depth: &stage.targets.as_ref()?.motion_depth[slot].view,
            slot,
            stamped: stage.active_stamped,
        })
    }

    pub(in crate::post) fn note_tsr_reactive_masks(
        &mut self,
        custom_marked: bool,
        builtin_marked: bool,
    ) {
        if let Some(stage) = self.lazy.tsr.as_mut().filter(|_| self.config.tsr.enabled) {
            stage.reactive = custom_marked;
            stage.builtin_reactive = builtin_marked;
        }
    }

    pub(in crate::post) fn tsr_wants_builtin_reactive(&self, jittered_camera: &Camera) -> bool {
        let Some(stage) = self.lazy.tsr.as_ref().filter(|_| self.config.tsr.enabled) else {
            return false;
        };
        let unjittered = jittered_camera.with_jitter(Vec2::ZERO);
        let Some(prev) = stage.prev_camera else {
            return false;
        };
        if is_camera_cut(&prev, &unjittered) {
            return false;
        }
        stage.objects_moved
            || stage.content_changed
            || stage.external_change
            || stage.scene.changed
            || !matrices_close(prev.view_proj(), unjittered.view_proj())
    }

    pub(in crate::post) fn tsr_prev_skin_bgl(&self) -> Option<wgpu::BindGroupLayout> {
        #[cfg(feature = "skinned")]
        {
            self.lazy
                .tsr
                .as_ref()
                .filter(|_| self.config.tsr.enabled)
                .map(|s| s.velocity.prev_skin_bind_group_layout().clone())
        }
        #[cfg(not(feature = "skinned"))]
        {
            None
        }
    }

    pub(in crate::post) fn tsr_velocity_pipeline(&self) -> Option<&TaaVelocityPipeline> {
        self.lazy.tsr.as_ref().map(|s| &s.velocity)
    }

    pub(in crate::post) fn begin_tsr_prev_motion_depth<'e>(
        &'e mut self,
        encoder: &'e mut wgpu::CommandEncoder,
    ) -> Option<(&'e TaaVelocityPipeline, wgpu::RenderPass<'e>)> {
        let stage = self.lazy.tsr.as_mut()?;
        if !stage.stamped || stage.stamped_last || stage.prev_camera.is_none() {
            return None;
        }
        stage.stamped_last = true;
        let t = stage.targets.as_ref()?;
        let prev_md_slot = 1 - (stage.motion_depth_slot & 1);
        let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("relic-tsr-prev-motion-depth-pass"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &t.motion_depth[prev_md_slot].view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        Some((&stage.velocity, pass))
    }

    pub(in crate::post) fn begin_tsr_velocity<'e>(
        &'e self,
        encoder: &'e mut wgpu::CommandEncoder,
    ) -> Option<wgpu::RenderPass<'e>> {
        let stage = self.lazy.tsr.as_ref()?;
        let t = stage.targets.as_ref()?;
        let md_slot = stage.motion_depth_slot & 1;
        Some(encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("relic-tsr-velocity-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &t.velocity.view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &t.motion_depth[md_slot].view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: self.timestamps("motion vectors"),
            occlusion_query_set: None,
            multiview_mask: None,
        }))
    }
}
