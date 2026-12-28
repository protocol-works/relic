//! The composer entry points of the TAA stage: jittering the camera, feeding the velocity
//! prepass and the reactive mask, noting changes, and reporting whether accumulation settled.

use glam::Vec2;
use relic_core::{Camera, Scene};

use super::super::EffectComposer;
use super::super::outline::OutlineScissorState;
use super::super::taa::taa_jitter_ndc;
use super::super::taa_velocity::TaaVelocityPipeline;
use super::TaaStage;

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
        if let Some(stage) = &mut self.lazy.taa {
            stage.history.reset();
            stage.prev_camera = None;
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
        let input = (self.hdr_target.width(), self.hdr_target.height());
        let output = self.taa_output_size();
        let hdr_format = self.hdr_format();
        let Some(stage) = self.lazy.taa.as_mut().filter(|_| self.config.taa.enabled) else {
            return false;
        };
        stage.objects_moved = objects_moved;
        stage.content_changed = content_changed;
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
        true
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

    /// Records whether custom draws marked moving content in the reactive mask this frame: the
    /// resolve then takes the current frame where they did, and the frame counts as a content
    /// change, so TAA keeps settling while they move.
    pub(crate) fn note_taa_reactive(&mut self, marked: bool) {
        if let Some(stage) = self.lazy.taa.as_mut().filter(|_| self.config.taa.enabled) {
            stage.reactive = marked;
        }
    }

    /// The velocity prepass pipeline, once TAA has been enabled.
    pub(crate) fn taa_velocity_pipeline(&self) -> Option<&TaaVelocityPipeline> {
        self.lazy.taa.as_ref().map(|s| &s.velocity)
    }

    /// Begins the velocity prepass, clearing motion to zero and depth to the far plane. Returns
    /// `None` before [`Self::prepare_taa_velocity`] allocated the targets.
    pub(crate) fn begin_taa_velocity<'e>(
        &'e self,
        encoder: &'e mut wgpu::CommandEncoder,
    ) -> Option<wgpu::RenderPass<'e>> {
        let t = self.lazy.taa.as_ref()?.targets.as_ref()?;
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
                view: &t.motion_depth.view,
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
