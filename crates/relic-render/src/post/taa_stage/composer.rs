//! The composer entry points of the TAA stage: jittering the camera, feeding the velocity
//! prepass and the reactive mask, noting changes, and reporting whether accumulation settled.

use glam::Vec2;
use relic_core::{Camera, Scene};

use super::super::EffectComposer;
use super::super::outline::OutlineScissorState;
use super::super::taa::{reprojection_matrix, taa_jitter_ndc};
use super::super::taa_velocity::TaaVelocityPipeline;
use super::TaaStage;
use crate::motion::ReactiveMotion;

impl EffectComposer {
    /// Returns `camera` with this frame's sub-pixel jitter while TAA ([`crate::TaaConfig`]) is
    /// enabled, or `camera` unchanged otherwise. Call it after [`Self::ensure_output_size`] for
    /// this frame (the jitter depends on the scene's size and the sample count, both of which a
    /// resize can change) and before rendering the scene into [`Self::hdr_target`], and render
    /// and post-process with the returned camera. Calling it again in the same frame returns
    /// the same camera.
    ///
    /// [`crate::Renderer::encode_with_composer`] does this for you; custom draws that should
    /// land where the scene does take the same camera (sized and asked for before the encode).
    /// Overlays that must not wobble, such as gizmos drawn on the final image, use the original
    /// camera.
    pub fn taa_jittered_camera(&mut self, camera: &Camera) -> Camera {
        if self.config.tsr.enabled {
            return self.tsr_jittered_camera(camera);
        }
        let cfg = self.config.taa;
        if !cfg.enabled {
            return *camera;
        }
        let device = self.device.clone();
        let (w, h) = (self.hdr_target.width(), self.hdr_target.height());
        let samples = cfg.sample_count_at(self.taa_input_area());
        let stage = self
            .lazy
            .taa
            .get_or_insert_with(|| Box::new(TaaStage::new(&device)));
        stage.check_continuity(&camera.with_jitter(Vec2::ZERO), samples);
        camera.with_jitter(taa_jitter_ndc(stage.history.jitter_index(), samples, w, h))
    }

    /// Returns `true` while TAA is enabled and its history has not yet converged, so the host
    /// should draw another frame. A still scene converges after [`crate::TaaConfig::samples`]
    /// frames, or the longer [`crate::TaaConfig::sample_count_at`] while TAA upscales. A later
    /// frame in which nothing moved or changed keeps it converged; motion starts one more pass
    /// through the jitter sequence, and a change of the scene's content one more after the
    /// quiet frame that ends it (at most [`crate::MAX_TAA_SETTLE_FRAMES`] in all, upscaled or
    /// not).
    pub fn taa_settling(&self) -> bool {
        if self.config.tsr.enabled {
            return self.tsr_settling();
        }
        self.config.taa.enabled
            && !self
                .lazy
                .taa
                .as_ref()
                .is_some_and(|s| s.has_attachments() && s.history.converged() && !s.external_change)
    }

    /// Tells TAA that the next frame's image differs from the last for a reason the renderer
    /// cannot see, so its history is stale: what custom draws
    /// ([`crate::Renderer::encode_with_composer_and_custom_draws`]), splats or compute particles
    /// draw, other GPU-side writes, a separate render-target scene changed in place, or
    /// [`crate::Renderer::ibl_cache_mut`] settings. TAA then clips its history as under motion
    /// and, once such changes stop, accumulates a fresh pass, and [`Self::taa_settling`] turns
    /// `true` until it has. The scene, the camera and the post settings before the resolve are
    /// compared every frame without this call (ARCHITECTURE.md lists what is compared). Does
    /// nothing while TAA is off.
    pub fn note_taa_content_changed(&mut self) {
        if self.config.tsr.enabled {
            self.note_tsr_content_changed();
            return;
        }
        if let Some(stage) = self.lazy.taa.as_mut().filter(|_| self.config.taa.enabled) {
            stage.external_change = true;
        }
    }

    /// Drops the TAA history and that of every other effect that accumulates over frames (ambient
    /// occlusion, VBGI, reflections, light shafts, froxel fog, clouds), so the next frame starts
    /// from scratch and shows nothing of the ones before, with TAA on or off. Call it on a cut
    /// the automatic check misses, such as switching to an unrelated scene under a camera that
    /// did not move.
    pub fn reset_taa_history(&mut self) {
        self.reset_tsr_history();
        if let Some(stage) = &mut self.lazy.taa {
            stage.history.reset();
            stage.prev_camera = None;
            stage.stamped_last = false;
            stage.reactive_last = false;
            stage.watch.reset();
        }
        self.reset_ssao_history();
        self.reset_vbgi_history();
        #[cfg(feature = "postfx-extended")]
        {
            if let Some(ssr) = &mut self.lazy.ssr {
                ssr.reset_history();
            }
            if let Some(shafts) = &mut self.lazy.shafts {
                shafts.reset_history();
            }
        }
        #[cfg(feature = "compute")]
        if let Some(froxel) = &mut self.lazy.froxel {
            froxel.reset_history();
        }
        #[cfg(feature = "volumetric-fog")]
        if let Some(froxel_fog) = &mut self.lazy.froxel_fog {
            froxel_fog.reset_history();
        }
        #[cfg(feature = "volumetric-clouds")]
        if let Some(clouds) = &mut self.lazy.clouds {
            clouds.reset_history();
        }
    }

    /// Re-expresses TAA's stored previous-frame camera when the renderer's floating
    /// [`relic_core::WorldOrigin`] shifts from `prev_origin` to `new_origin`, so static geometry
    /// reprojects seamlessly without triggering a spurious camera-cut reset.
    pub(crate) fn shift_taa_origin(
        &mut self,
        prev_origin: relic_core::WorldOrigin,
        new_origin: relic_core::WorldOrigin,
    ) {
        let delta_sq = (prev_origin.0 - new_origin.0).length_squared();
        if !delta_sq.is_finite() || delta_sq > 1e12 {
            self.reset_taa_history();
            return;
        }
        self.shift_tsr_origin(prev_origin, new_origin);
        if let Some(stage) = &mut self.lazy.taa
            && let Some(prev_cam) = &mut stage.prev_camera
        {
            *prev_cam = prev_cam
                .with_world_origin(prev_origin)
                .relative_to(new_origin.0);
        }
    }

    /// Returns `true` if TAA's screen-sized targets are allocated.
    pub fn has_taa_attachments(&self) -> bool {
        self.lazy.taa.as_ref().is_some_and(|s| s.has_attachments())
    }

    /// Records whether a mesh with motion vectors moved this frame and whether the renderer saw
    /// a content change (see `TaaStage::content_changed`) and, if a mesh moved, readies the
    /// velocity prepass for the jittered `camera` the scene was drawn with. Returns `true` when
    /// the renderer should stamp moved meshes with [`Self::taa_velocity_pipeline`] into
    /// [`Self::begin_taa_velocity`].
    pub(crate) fn prepare_taa_velocity_with(
        &mut self,
        device: &wgpu::Device,
        uploader: &mut crate::upload::BufferUploader<'_>,
        camera: &Camera,
        objects_moved: bool,
        content_changed: bool,
    ) -> bool {
        if self.config.tsr.enabled {
            return self.prepare_tsr_velocity_with(
                device,
                uploader,
                camera,
                objects_moved,
                content_changed,
            );
        }
        let input = (self.hdr_target.width(), self.hdr_target.height());
        let output = self.taa_output_size();
        let hdr_format = self.hdr_format();
        let Some(stage) = self.lazy.taa.as_mut().filter(|_| self.config.taa.enabled) else {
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

    /// Tightens the current frame's conservative input-pixel bounding rect `[min_x, min_y, max_x,
    /// max_y]` around all stamped dynamic motion silhouettes so TAA skips `motion_depth` gathers on
    /// guaranteed-static background pixels.
    pub(crate) fn set_taa_motion_rect(&mut self, rect: [f32; 4]) {
        if self.config.tsr.enabled {
            self.set_tsr_motion_rect(rect);
            return;
        }
        if let Some(stage) = self.lazy.taa.as_mut().filter(|_| self.config.taa.enabled) {
            stage.motion_rect = rect;
        }
    }

    /// Returns the previous resolved TAA camera's unjittered view-projection matrix, if any.
    pub(crate) fn taa_prev_view_proj(&self) -> Option<glam::Mat4> {
        if self.config.tsr.enabled {
            return self.tsr_prev_view_proj();
        }
        self.lazy
            .taa
            .as_ref()
            .and_then(|s| s.prev_camera.map(|c| c.view_proj()))
    }

    /// Compares `scene`'s scene-wide state with the last frame (see `SceneWatch`), notes
    /// whether it holds skinned or VAT meshes, and captures the world-space bounds of any
    /// outlined geometry so the outline span and overlay passes scissor tightly around it.
    pub(crate) fn note_taa_scene(&mut self, scene: &Scene) {
        if self.config.outline.enabled && self.config.outline.thickness_px > 0.0 {
            self.outline_scissor = OutlineScissorState::from_scene(scene);
        } else {
            self.outline_scissor = OutlineScissorState::Empty;
        }
        if self.config.tsr.enabled {
            self.note_tsr_scene(scene);
            return;
        }
        let hooked = self.lazy.color_hook.is_some();
        let Some(stage) = self.lazy.taa.as_mut().filter(|_| self.config.taa.enabled) else {
            return;
        };
        stage.scene = stage.watch.observe(scene, hooked);
    }

    /// Readies the reactive mask at the size the scene renders at (the internal size while
    /// upscaling) and returns `true` while TAA is enabled, so [`Self::begin_taa_reactive_mask`]
    /// can open it.
    pub(crate) fn prepare_taa_reactive_mask(&mut self, device: &wgpu::Device) -> bool {
        if self.config.tsr.enabled {
            return self.prepare_tsr_reactive_mask(device);
        }
        let input = (self.hdr_target.width(), self.hdr_target.height());
        let output = self.taa_output_size();
        let hdr_format = self.hdr_format();
        let Some(stage) = self.lazy.taa.as_mut().filter(|_| self.config.taa.enabled) else {
            return false;
        };
        stage.ensure_targets(device, input, output, hdr_format);
        true
    }

    /// Begins the reactive mask pass, cleared to zero: `1×`, no depth attachment, one
    /// [`crate::TAA_REACTIVE_MASK_FORMAT`] colour target. `None` while TAA is off.
    pub(crate) fn begin_taa_reactive_mask<'e>(
        &'e self,
        encoder: &'e mut wgpu::CommandEncoder,
    ) -> Option<wgpu::RenderPass<'e>> {
        if self.config.tsr.enabled {
            return self.begin_tsr_reactive_mask(encoder);
        }
        let stage = self.lazy.taa.as_ref()?;
        let t = stage.targets.as_ref()?;
        if stage.reactive_last {
            // Keep last frame's marks: the history there shows where marked content was.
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
            label: Some("relic-taa-reactive-pass"),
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

    /// Begins a pass that adds to the marks of last frame's reactive mask, after
    /// [`Self::begin_taa_reactive_mask`] kept it: what turns out to have left had none there.
    pub(crate) fn begin_taa_last_reactive_mask<'e>(
        &mut self,
        encoder: &'e mut wgpu::CommandEncoder,
    ) -> Option<wgpu::RenderPass<'e>> {
        if self.config.tsr.enabled {
            return self.begin_tsr_last_reactive_mask(encoder);
        }
        let stage = self.lazy.taa.as_mut()?;
        let t = stage.targets.as_ref()?;
        let load = if std::mem::replace(&mut stage.reactive_last, true) {
            wgpu::LoadOp::Load
        } else {
            wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT)
        };
        Some(encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("relic-taa-last-reactive-pass"),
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

    /// What the resolve of this frame, drawn with `jittered_camera`, reprojects its history by.
    pub(crate) fn taa_reactive_motion(
        &self,
        jittered_camera: &Camera,
    ) -> Option<ReactiveMotion<'_>> {
        if self.config.tsr.enabled {
            return self.tsr_reactive_motion(jittered_camera);
        }
        let stage = self.lazy.taa.as_ref()?;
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

    /// Records whether custom draws (`custom_marked`, counting as a content change) and/or
    /// built-in reactive surfaces (`builtin_marked`, reducing history persistence during active
    /// camera or scene motion without forcing a content restart) wrote into TAA's reactive mask.
    pub(crate) fn note_taa_reactive_masks(&mut self, custom_marked: bool, builtin_marked: bool) {
        if self.config.tsr.enabled {
            self.note_tsr_reactive_masks(custom_marked, builtin_marked);
            return;
        }
        if let Some(stage) = self.lazy.taa.as_mut().filter(|_| self.config.taa.enabled) {
            stage.reactive = custom_marked;
            stage.builtin_reactive = builtin_marked;
        }
    }

    /// Whether built-in reactive surfaces (`Water`, transmissive glass, alpha-blended meshes,
    /// sprites, particles, and cutouts that move or sway) should be stamped into TAA's reactive mask:
    /// `true` whenever TAA has an active history frame and either the camera or the scene is in
    /// motion, and `false` on converged/still frames so scenes at rest pay `0.000 ms` and converge
    /// to exact supersampling.
    pub(crate) fn taa_wants_builtin_reactive(&self, jittered_camera: &Camera) -> bool {
        if self.config.tsr.enabled {
            return self.tsr_wants_builtin_reactive(jittered_camera);
        }
        if !self.config.taa.enabled {
            return false;
        }
        let Some(stage) = self.lazy.taa.as_ref() else {
            return false;
        };
        let unjittered = jittered_camera.with_jitter(Vec2::ZERO);
        let Some(prev) = stage.prev_camera else {
            return false;
        };
        if super::super::taa::is_camera_cut(&prev, &unjittered) {
            return false;
        }
        stage.objects_moved
            || stage.content_changed
            || stage.external_change
            || stage.scene.changed
            || !super::matrices_close(prev.view_proj(), unjittered.view_proj())
    }

    /// `@group(2)` bind-group layout for previous-frame skeletal joint palettes in the velocity
    /// prepass, when TAA is active.
    pub(crate) fn taa_prev_skin_bgl(&self) -> Option<wgpu::BindGroupLayout> {
        if self.config.tsr.enabled {
            return self.tsr_prev_skin_bgl();
        }
        #[cfg(feature = "skinned")]
        {
            if !self.config.taa.enabled {
                return None;
            }
            self.lazy
                .taa
                .as_ref()
                .map(|s| s.velocity.prev_skin_bind_group_layout().clone())
        }
        #[cfg(not(feature = "skinned"))]
        {
            None
        }
    }

    /// The velocity prepass pipeline, once TAA has been enabled.
    pub(crate) fn taa_velocity_pipeline(&self) -> Option<&TaaVelocityPipeline> {
        if self.config.tsr.enabled {
            return self.tsr_velocity_pipeline();
        }
        self.lazy.taa.as_ref().map(|s| &s.velocity)
    }

    /// When a dynamic object starts moving from rest (`stamped && !stamped_last`), opens a
    /// depth-only pass on the previous `motion_depth` slot so the object's at-rest silhouette is
    /// seeded for first-frame disocclusion detection without paying any cost while idle.
    pub(crate) fn begin_taa_prev_motion_depth<'e>(
        &'e mut self,
        encoder: &'e mut wgpu::CommandEncoder,
    ) -> Option<(&'e TaaVelocityPipeline, wgpu::RenderPass<'e>)> {
        if self.config.tsr.enabled {
            return self.begin_tsr_prev_motion_depth(encoder);
        }
        let stage = self.lazy.taa.as_mut()?;
        if !stage.stamped || stage.stamped_last || stage.prev_camera.is_none() {
            return None;
        }
        stage.stamped_last = true;
        let t = stage.targets.as_ref()?;
        let prev_md_slot = 1 - (stage.motion_depth_slot & 1);
        let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("relic-taa-prev-motion-depth-pass"),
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

    /// Begins the velocity prepass, clearing motion to zero and depth to the far plane. Returns
    /// `None` before [`Self::prepare_taa_velocity_with`] allocated the targets.
    pub(crate) fn begin_taa_velocity<'e>(
        &'e self,
        encoder: &'e mut wgpu::CommandEncoder,
    ) -> Option<wgpu::RenderPass<'e>> {
        if self.config.tsr.enabled {
            return self.begin_tsr_velocity(encoder);
        }
        let stage = self.lazy.taa.as_ref()?;
        let t = stage.targets.as_ref()?;
        let md_slot = stage.motion_depth_slot & 1;
        Some(encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("relic-taa-velocity-pass"),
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
