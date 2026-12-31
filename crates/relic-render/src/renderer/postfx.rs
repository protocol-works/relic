//! [`Renderer`] entry points that render a scene through an [`EffectComposer`], and the passes
//! that feed its stages with scene data: the selection outline silhouette mask, the screen-space
//! reflection surface prepass, and the shadow maps behind light shafts.

use relic_core::{Camera, Scene};

use super::Renderer;
#[cfg(feature = "compute")]
use super::opaque::GpuIndirectKind;
#[cfg(feature = "volumetric-clouds")]
use crate::post::VolumetricCloudSources;
#[cfg(feature = "volumetric-fog")]
use crate::post::VolumetricFogSources;
use crate::post::{EffectComposer, FroxelFogSources, LightShaftSources, OcclusionIblSources};
use crate::target::OffscreenTarget;

/// Direction toward the light that casts contact shadows: the scene's directional light, or
/// `None` when it adds no radiance and so casts no shadow.
pub(super) fn contact_shadow_light(scene: &Scene) -> Option<glam::Vec3> {
    let light = &scene.directional_light;
    (light.intensity > 0.0).then_some(light.direction)
}

impl Renderer {
    /// Renders `scene` into `composer.hdr_target()` in linear HDR mode (`hdr_output = true`),
    /// stamps any visible [`Scene::outlined_nodes`] into `composer`'s silhouette mask, and
    /// executes `composer`'s SSAO, bloom, tone-mapping, anti-aliasing, selection outline, and
    /// enabled opt-in stages into `output_target` on `encoder`.
    pub fn encode_with_composer(
        &mut self,
        composer: &mut EffectComposer,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        scene: &Scene,
        camera: &Camera,
        output_target: &OffscreenTarget,
    ) {
        self.encode_with_composer_and_custom_draws(
            composer,
            device,
            queue,
            encoder,
            scene,
            camera,
            output_target,
            |_, _| {},
        );
    }

    /// Like [`Self::encode_with_composer`], invoking `custom_draws(renderer, &mut hdr_pass)` inside
    /// `composer.hdr_target()` before HDR post-processing (SSAO, Bloom, ToneMapping, FXAA, and
    /// selection outlines).
    ///
    /// Under TAA, custom draws carry no motion vectors, so content they move leaves trails
    /// unless it is marked: see [`Self::encode_with_composer_and_reactive_draws`]. To land where
    /// the scene does they draw with its jittered camera: call
    /// [`EffectComposer::ensure_output_size`] with `output_target`'s size, then
    /// [`EffectComposer::taa_jittered_camera`], before this (or use
    /// [`crate::EmbeddedViewport::taa_jittered_camera`] /
    /// [`crate::ViewportPool::slot_taa_jittered_camera`]). That matters while TAA upscales
    /// ([`crate::TaaConfig::upscale`]): with the plain camera they are reconstructed up to half
    /// an internal pixel from where they were drawn.
    pub fn encode_with_composer_and_custom_draws(
        &mut self,
        composer: &mut EffectComposer,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        scene: &Scene,
        camera: &Camera,
        output_target: &OffscreenTarget,
        custom_draws: impl FnOnce(&mut Self, &mut wgpu::RenderPass<'_>),
    ) {
        self.encode_with_composer_and_optional_reactive_draws::<
            _,
            fn(&mut Self, &mut wgpu::RenderPass<'_>) -> bool,
        >(
            composer,
            device,
            queue,
            encoder,
            scene,
            camera,
            output_target,
            custom_draws,
            None,
        );
    }

    /// Like [`Self::encode_with_composer_and_custom_draws`], and while TAA is enabled also
    /// invokes `reactive_draws(renderer, &mut mask_pass)` to mark the pixels custom draws cover
    /// in TAA's reactive mask ([`crate::TAA_REACTIVE_MASK_FORMAT`]: `1×`, no depth attachment),
    /// such as `GpuParticleSystem::draw_taa_mask` (`compute`). `reactive_draws` returns whether it
    /// marked content that moved this frame; where it did, the TAA resolve takes the current
    /// frame instead of blending in history, which has no motion vectors for it to follow, and
    /// TAA keeps settling. Return `false` (or draw nothing) while that content is still, and TAA
    /// rests. Not invoked while TAA is off, which leaves the frame unchanged.
    #[expect(
        clippy::too_many_arguments,
        reason = "composer + explicit wgpu device/queue/encoder/scene/camera/target + two draw closures"
    )]
    pub fn encode_with_composer_and_reactive_draws(
        &mut self,
        composer: &mut EffectComposer,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        scene: &Scene,
        camera: &Camera,
        output_target: &OffscreenTarget,
        custom_draws: impl FnOnce(&mut Self, &mut wgpu::RenderPass<'_>),
        reactive_draws: impl FnOnce(&mut Self, &mut wgpu::RenderPass<'_>) -> bool,
    ) {
        self.encode_with_composer_and_optional_reactive_draws(
            composer,
            device,
            queue,
            encoder,
            scene,
            camera,
            output_target,
            custom_draws,
            Some(reactive_draws),
        );
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal composer encode entry point with optional custom reactive draw callback"
    )]
    fn encode_with_composer_and_optional_reactive_draws<C, R>(
        &mut self,
        composer: &mut EffectComposer,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        scene: &Scene,
        camera: &Camera,
        output_target: &OffscreenTarget,
        custom_draws: C,
        reactive_draws: Option<R>,
    ) where
        C: FnOnce(&mut Self, &mut wgpu::RenderPass<'_>),
        R: FnOnce(&mut Self, &mut wgpu::RenderPass<'_>) -> bool,
    {
        self.begin_timed_frame(encoder, Some(composer));
        self.feed_color_hook(composer, scene);
        composer.ensure_output_size(device, output_target.width(), output_target.height());
        let resolved_origin = self.resolve_render_origin(scene, camera);
        let rel_camera = camera.relative_to(resolved_origin.0);
        let origin_shifted = match self.floating_origin.last_composer_origin {
            Some(prev_origin) if prev_origin != resolved_origin => {
                composer.shift_taa_origin(prev_origin, resolved_origin);
                true
            }
            _ => false,
        };
        self.floating_origin.last_composer_origin = Some(resolved_origin);
        // With TAA on, the scene and every stage that reads it see this frame's jittered camera;
        // the selection outline, an overlay on the finished image, keeps the unjittered relative one.
        let jittered = composer.taa_jittered_camera(&rel_camera);
        self.begin_motion_frame(composer, scene.id());
        if origin_shifted {
            self.motion.reset_for_origin_shift();
        }
        composer.note_taa_scene(scene);
        let cfg = *composer.config();
        let ssao_active = cfg.ssao.active();
        let outline_enabled = cfg.outline.enabled && cfg.outline.thickness_px > 0.0;
        composer.set_contact_shadow_light(contact_shadow_light(scene));
        #[cfg(feature = "volumetric-clouds")]
        composer.set_volumetric_clouds(VolumetricCloudSources::from_scene(scene));
        #[cfg(feature = "volumetric-fog")]
        composer.note_scene_volumetric_fog(scene.volumetric_fog_active());
        #[cfg(feature = "aerial-perspective")]
        self.feed_aerial_perspective(composer, device, queue, encoder, scene);
        let depth_reader = composer.needs_scene_depth();
        let prev_hdr = self.hdr_output;
        self.hdr_output = true;
        self.lit_frame.texture_lod_bias = composer.texture_lod_bias();
        self.lit_frame.upscaled_output = composer.upscaling().then(|| {
            let (w, h) = composer.output_size();
            [w as f32, h as f32]
        });
        self.floating_origin.outer_composer_origin = Some(resolved_origin);
        self.encode_into_with_custom_draws_inner(
            device,
            queue,
            encoder,
            scene,
            &jittered,
            composer.hdr_target(),
            |r| ssao_active || depth_reader || (outline_enabled && r.has_outlined_draws()),
            custom_draws,
        );
        self.floating_origin.outer_composer_origin = None;
        self.hdr_output = prev_hdr;
        self.lit_frame.texture_lod_bias = 0.0;
        self.lit_frame.upscaled_output = None;
        if self.textures.streaming_changed_this_frame() {
            composer.note_taa_content_changed();
        }
        let t_post_encode = super::stats::FrameClock::start();
        self.feed_light_shafts(composer);
        self.feed_froxel_fog(composer);
        #[cfg(feature = "volumetric-fog")]
        self.feed_volumetric_fog(composer, scene);
        self.feed_occlusion_ibl(composer, scene);
        composer.sync_sdf_reflections_from_scene(device, queue, scene, resolved_origin.0);
        self.encode_taa_velocity(composer, device, queue, encoder, scene, &jittered);
        if composer.prepare_taa_reactive_mask(device) {
            let hdr_msaa = composer.hdr_target().formats().samples > 1;
            let water_count = if composer.taa_wants_builtin_reactive(&jittered)
                && self.has_builtin_reactive_draws(scene)
            {
                self.prepare_builtin_reactive_mask(
                    composer, device, queue, encoder, scene, &jittered,
                )
            } else {
                None
            };
            let (custom_marked, builtin_marked) =
                if reactive_draws.is_some() || water_count.is_some() {
                    if let Some(mut pass) = composer.begin_taa_reactive_mask(encoder) {
                        let custom = reactive_draws.is_some_and(|f| f(self, &mut pass));
                        let builtin = water_count.is_some_and(|wc| {
                            self.draw_builtin_reactive_mask(scene, device, hdr_msaa, wc, &mut pass)
                        });
                        (custom, builtin)
                    } else {
                        (false, false)
                    }
                } else {
                    (false, false)
                };
            let left =
                water_count.is_some() && self.mark_films_left(composer, encoder, device, hdr_msaa);
            composer.note_taa_reactive_masks(custom_marked, builtin_marked | left);
        }
        self.encode_ssr_surface_if_needed(composer, device, queue, encoder, &jittered);

        let stamped = self.encode_outline_mask_if_needed(
            composer,
            device,
            queue,
            encoder,
            scene,
            &rel_camera,
        );
        let prev_outline = composer.config().outline.enabled;
        if prev_outline && !stamped {
            composer.config_mut().outline.enabled = false;
        }
        composer.encode_post_with_belt(
            device,
            queue,
            encoder,
            &mut self.staging_belt,
            &jittered,
            output_target,
        );
        composer.config_mut().outline.enabled = prev_outline;
        self.staging_belt.finish_and_recall_on_submit(encoder);
        self.end_timed_frame();
        self.stats.cpu.encode_us = self
            .stats
            .cpu
            .encode_us
            .saturating_add(t_post_encode.elapsed_us());
    }

    /// One-call HDR post-processed render: renders `scene` through `composer` (SSAO + HDR Bloom +
    /// Tone Mapping + FXAA) into `output_target` and submits to `queue`.
    pub fn render_with_composer(
        &mut self,
        composer: &mut EffectComposer,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        camera: &Camera,
        output_target: &OffscreenTarget,
    ) {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("relic-scene-composer"),
        });
        self.encode_with_composer(
            composer,
            device,
            queue,
            &mut encoder,
            scene,
            camera,
            output_target,
        );
        queue.submit([encoder.finish()]);
    }

    /// Hands `composer` this frame's shadow atlas, spotlight gobo atlas, and shadow-casting (or
    /// gobo-projecting) lights for light shafts, or nothing while the stage is off or no light
    /// contributes shafts.
    pub(super) fn feed_light_shafts(&self, composer: &mut EffectComposer) {
        #[cfg(feature = "virtual-shadows")]
        let cohosted_vsm = self
            .virtual_shadows
            .as_ref()
            .filter(|v| v.is_cohosting_spot_shadows())
            .map(crate::VirtualShadowPass::atlas_view);
        #[cfg(not(feature = "virtual-shadows"))]
        let cohosted_vsm: Option<&wgpu::TextureView> = None;
        let has_shadows =
            self.shadow_count > 0 && (self.shadow_atlas.has_atlas() || cohosted_vsm.is_some());
        let wanted =
            composer.config().light_shafts.enabled && (has_shadows || self.shaft_lights.has_gobo());
        composer.set_light_shaft_sources(wanted.then(|| {
            let atlas = if let Some(vsm_view) = cohosted_vsm {
                vsm_view.clone()
            } else if has_shadows {
                self.shadow_atlas.view().clone()
            } else {
                self.shadow_atlas.dummy_view().clone()
            };
            LightShaftSources::new(
                atlas,
                self.shadow_atlas.sampler().clone(),
                self.shaft_lights,
            )
            .with_spot_gobo(self.lit_frame.gobo_binding.clone())
        }));
    }

    /// Hands `composer` this frame's shadow atlas (or dummy depth texture when unshadowed),
    /// spotlight gobo atlas, and scene lights for froxel volumetric fog, or nothing while the
    /// stage is disabled.
    pub(super) fn feed_froxel_fog(&self, composer: &mut EffectComposer) {
        let wanted = composer.config().froxel_fog.is_some_and(|c| c.active());
        composer.set_froxel_fog_sources(wanted.then(|| {
            #[cfg(feature = "virtual-shadows")]
            let cohosted_vsm = self
                .virtual_shadows
                .as_ref()
                .filter(|v| v.is_cohosting_spot_shadows())
                .map(crate::VirtualShadowPass::atlas_view);
            #[cfg(not(feature = "virtual-shadows"))]
            let cohosted_vsm: Option<&wgpu::TextureView> = None;
            let atlas = if let Some(vsm_view) = cohosted_vsm {
                vsm_view.clone()
            } else if self.shadow_count > 0 && self.shadow_atlas.has_atlas() {
                self.shadow_atlas.view().clone()
            } else {
                self.shadow_atlas.dummy_view().clone()
            };
            FroxelFogSources::new(
                atlas,
                self.shadow_atlas.sampler().clone(),
                self.lit_frame.froxel_lights,
            )
            .with_spot_gobo(self.lit_frame.gobo_binding.clone())
        }));
    }

    /// Hands `composer` this frame's `160 × 90 × 64` 3D froxel volumetric fog configuration,
    /// local [`relic_core::FogVolume`]s, shadow atlas, spotlight gobo atlas, and scene lights
    /// (`--features volumetric-fog`).
    #[cfg(feature = "volumetric-fog")]
    pub(super) fn feed_volumetric_fog(&self, composer: &mut EffectComposer, scene: &Scene) {
        let atlas = (self.shadow_count > 0 && self.shadow_atlas.has_atlas())
            .then(|| self.shadow_atlas.view().clone());
        let sampler = atlas.is_some().then(|| self.shadow_atlas.sampler().clone());
        let sources =
            VolumetricFogSources::from_scene(scene, atlas, sampler, self.lit_frame.froxel_lights)
                .map(|s| s.with_spot_gobo(self.lit_frame.gobo_binding.clone()));
        composer.set_volumetric_fog(sources);
    }

    /// Hands `composer` this frame's active IBL cubemaps and ambient terms when bent-normal GTSO
    /// and IBL steering are active.
    pub(super) fn feed_occlusion_ibl(&self, composer: &mut EffectComposer, scene: &Scene) {
        if !composer.config().ssao.bent_normals_active() {
            composer.set_occlusion_ibl_sources(None);
            return;
        }
        let ambient_i = scene.ambient_light.intensity.max(0.0);
        let ambient_rgb = scene.ambient_light.color.map(|c| c.max(0.0) * ambient_i);
        let env_scale = scene.environment_intensity.max(0.0);
        let resolved = if let Some(cfg) = scene.environment() {
            self.ibl_cache
                .get()
                .and_then(|c| c.peek_cached(cfg.map.content_id()))
                .map(|env| (env, (cfg.intensity * env_scale).max(0.0), cfg.rotation_yaw))
        } else {
            #[cfg(feature = "atmosphere")]
            {
                scene.atmosphere().and_then(|atmo| {
                    self.atmosphere
                        .peek_cached_ibl(atmo, scene.directional_light.direction)
                        .map(|env| (env, env_scale, 0.0))
                })
            }
            #[cfg(not(feature = "atmosphere"))]
            {
                None
            }
        };
        let sources = match resolved {
            Some((env, ibl_intensity, rotation_yaw)) => OcclusionIblSources {
                irradiance_view: Some(env.irradiance_view().clone()),
                prefiltered_view: Some(env.prefiltered_view().clone()),
                ibl_intensity,
                rotation_yaw,
                ambient_rgb,
                environment_intensity: env_scale,
            },
            None => OcclusionIblSources {
                irradiance_view: None,
                prefiltered_view: None,
                ibl_intensity: 0.0,
                rotation_yaw: 0.0,
                ambient_rgb,
                environment_intensity: env_scale,
            },
        };
        composer.set_occlusion_ibl_sources(Some(sources));
    }

    /// Rebuilds (only on cache miss) and binds the `32 × 32 × 32` `Rgba16Float` Hillaire 2020
    /// Aerial Perspective Volume LUT paired with [`Scene::atmosphere`].
    #[cfg(feature = "aerial-perspective")]
    pub(super) fn feed_aerial_perspective(
        &mut self,
        composer: &mut EffectComposer,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        scene: &Scene,
    ) {
        let sources = if scene.environment().is_none()
            && let Some(atmo) = scene.atmosphere()
        {
            let timer = self.gpu_timer.as_ref().map(|t| t.passes());
            self.atmosphere.resolve_aerial_perspective(
                device,
                queue,
                Some(encoder),
                timer,
                atmo,
                scene.directional_light.direction,
            )
        } else {
            None
        };
        composer.set_aerial_perspective(sources);
    }

    pub(super) fn encode_outline_mask_if_needed(
        &mut self,
        composer: &mut EffectComposer,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        _scene: &Scene,
        camera: &Camera,
    ) -> bool {
        let outline_cfg = composer.config().outline;
        if !outline_cfg.enabled || outline_cfg.thickness_px <= 0.0 || !self.has_outlined_draws() {
            composer.release_outline_attachments();
            return false;
        }
        composer.prepare_outline_mask(device);
        let outline_pipe = composer.outline_pipeline(device);
        {
            let mut uploader =
                crate::upload::BufferUploader::from_belt(&mut self.staging_belt, encoder, queue);
            outline_pipe.upload_camera_with(&mut uploader, camera);
            #[cfg(feature = "vat")]
            if !self.vat_state.outline_draws.is_empty()
                && let Some(vat_pass) = &self.vat_pass
            {
                vat_pass.upload_outline_camera_with(&mut uploader, camera);
            }
        }
        let Some(mut mask_pass) = composer.begin_outline_mask(encoder) else {
            return false;
        };
        for &(batch_id, ref range) in &self.outline_mesh_draws {
            if let Some(batch) = self.batches.get_id(batch_id) {
                outline_pipe.draw_instanced(&mut mask_pass, &batch.pass, range.clone());
            }
        }
        #[cfg(feature = "skinned")]
        if let Some(skinned_pass) = &self.skinned_pass {
            for range in &self.outline_skinned_draws {
                skinned_pass.draw_outline_mask_range(outline_pipe, &mut mask_pass, range.clone());
            }
        }
        #[cfg(feature = "vat")]
        if let Some(vat_pass) = &self.vat_pass {
            for d in &self.vat_state.outline_draws {
                vat_pass.draw_outline_mask_mode(
                    &mut mask_pass,
                    d.carrier,
                    d.source_slot,
                    d.range.clone(),
                    d.eval_mode,
                );
            }
        }
        true
    }

    /// Stamps every opaque instanced mesh drawn this frame into `composer`'s screen-space
    /// reflection surface prepass. Does nothing (and allocates nothing) while SSR is disabled.
    pub(super) fn encode_ssr_surface_if_needed(
        &mut self,
        composer: &mut EffectComposer,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        camera: &Camera,
    ) {
        if !composer.prepare_ssr_surface(device) {
            return;
        }
        let lod_bias = composer.texture_lod_bias();
        let Some(surface_pipe) = composer.ssr_surface_pipeline() else {
            return;
        };
        {
            let mut uploader =
                crate::upload::BufferUploader::from_belt(&mut self.staging_belt, encoder, queue);
            surface_pipe.upload_camera_with(&mut uploader, camera, lod_bias);
        }
        let Some(mut pass) = composer.begin_ssr_surface(encoder) else {
            return;
        };
        let mut state = crate::post::ActiveSurfaceDrawState::default();
        for draw in &self.opaque_draws {
            if let Some(batch) = self.batches.get_id(draw.batch_id) {
                let material_bg = self.material_bgs.get(draw.tex);
                let detail_bg = self.detail_bind_group(draw.tex);
                let double_sided = draw.pipeline.double_sided;
                #[cfg(feature = "compute")]
                match draw.gpu_indirect {
                    GpuIndirectKind::Direct => {}
                    GpuIndirectKind::RetainedCompacted => {
                        if let Some(cull_batch) = self.gpu_culled_batch(&draw.key) {
                            let late_buf = cull_batch
                                .two_phase_this_frame
                                .then_some(cull_batch.late_instance_buf.as_ref())
                                .flatten();
                            surface_pipe.draw_instanced_detailed_indirect(
                                &mut pass,
                                &batch.pass,
                                material_bg,
                                detail_bg,
                                double_sided,
                                &cull_batch.early_instance_buf,
                                late_buf,
                                &cull_batch.indirect_args_buf,
                                crate::compute::cull::EARLY_INDIRECT_OFFSET,
                                crate::compute::cull::LATE_INDIRECT_OFFSET,
                                &mut state,
                            );
                        }
                        continue;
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
                            surface_pipe.draw_instanced_detailed_indirect(
                                &mut pass,
                                &batch.pass,
                                material_bg,
                                detail_bg,
                                double_sided,
                                &auto_slot.early_instance_buf,
                                late_buf,
                                &auto_slot.indirect_args_buf,
                                crate::compute::cull::EARLY_INDIRECT_OFFSET,
                                crate::compute::cull::LATE_INDIRECT_OFFSET,
                                &mut state,
                            );
                        }
                        continue;
                    }
                    GpuIndirectKind::WholeDrawIndirect(slot) => {
                        if let Some(culler) = self.gpu_cull.culler.as_ref() {
                            let (early_off, late_off) =
                                self.whole_draw_indirect_offsets(slot, draw.solid);
                            surface_pipe.draw_instanced_detailed_indirect_slice(
                                &mut pass,
                                &batch.pass,
                                material_bg,
                                detail_bg,
                                double_sided,
                                draw.range.clone(),
                                &culler.whole_draws.indirect_args_buf,
                                early_off,
                                late_off,
                                &mut state,
                            );
                        }
                        continue;
                    }
                }
                surface_pipe.draw_instanced_detailed(
                    &mut pass,
                    &batch.pass,
                    material_bg,
                    detail_bg,
                    double_sided,
                    draw.range.clone(),
                    &mut state,
                );
            }
        }
    }
}
