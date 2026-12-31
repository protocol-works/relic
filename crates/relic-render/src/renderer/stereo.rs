//! Single-`CommandEncoder` stereoscopic rendering (`feature = "xr"`) on [`Renderer`] and
//! [`EmbeddedViewport`].
//!
//! Scene offscreen views, lighting extraction, CSM directional shadow fitting (using the
//! cyclopean union camera covering both eyes), and the PCF [`crate::ShadowAtlas`] pass execute
//! **once per stereo frame** and are shared across both the left and right eye passes inside a
//! single [`wgpu::CommandEncoder`].

use relic_core::{Camera, Projection, Scene, XrEye, XrStereoViews};

use super::atmosphere::{BackdropView, prepare_backdrop_and_ibl};
use super::color_hook::clear_color;
use super::postfx::contact_shadow_light;
use super::shadow_cache::PrepareEyeMode;
use super::{EmbeddedViewport, RenderStats, Renderer, SortedDraw, TransmissiveDraw, stats, water};
use crate::color_hook::ColorHookData;
use crate::context::SceneUniforms;
use crate::ibl::TransmissionGrabChain;
use crate::irradiance_volume::LitFrameBindings;
use crate::mesh::SceneLighting;
use crate::post::{EffectComposer, PostProcessConfig};
use crate::xr::{
    EyeTarget, StereoComposer, StereoCompositePass, StereoDisplayMode, StereoOffscreenTargets,
    StereoTarget,
};

/// Builds a conservative cyclopean culling [`Camera`] whose frustum strictly encloses both the
/// left and right eye frustums by pulling `center`'s eye slightly back along `-center.forward()`
/// while keeping the world-space near and far clip planes unchanged.
pub(super) fn stereo_union_cull_camera(eye_camera: &Camera, center: &Camera) -> Camera {
    let half_ipd = eye_camera.eye.distance(center.eye);
    let pull = (half_ipd * 4.0).clamp(0.0, 2.0);
    if pull <= 1.0e-5 {
        return *center;
    }
    let fwd = center.forward();
    let mut cull = *center;
    cull.eye = center.eye - fwd * pull;
    cull.projection = match center.projection {
        Projection::Perspective {
            fov_y_rad,
            aspect,
            near,
            far,
        } => Projection::Perspective {
            fov_y_rad,
            aspect,
            near: near + pull,
            far: far + pull,
        },
        Projection::AsymmetricPerspective { fov, near, far } => Projection::AsymmetricPerspective {
            fov,
            near: near + pull,
            far: far + pull,
        },
        Projection::Orthographic {
            half_height,
            aspect,
            near,
            far,
        } => Projection::Orthographic {
            half_height: half_height + half_ipd,
            aspect,
            near: near + pull,
            far: far + pull,
        },
    };
    cull
}

#[derive(Debug)]
pub(super) struct StereoViewportState {
    eye_targets: StereoOffscreenTargets,
    pub(super) composers: Option<StereoComposer>,
    composite: StereoCompositePass,
}

fn combine_stereo_stats(left_with_shared: RenderStats, right_eye_only: RenderStats) -> RenderStats {
    RenderStats {
        draw_calls: left_with_shared
            .draw_calls
            .saturating_add(right_eye_only.draw_calls),
        instances: left_with_shared
            .instances
            .saturating_add(right_eye_only.instances),
        culled_meshes: left_with_shared
            .culled_meshes
            .saturating_add(right_eye_only.culled_meshes),
        active_lods: left_with_shared
            .active_lods
            .saturating_add(right_eye_only.active_lods),
        triangles: left_with_shared
            .triangles
            .saturating_add(right_eye_only.triangles),
        active_lights: left_with_shared.active_lights,
        clustered_lights: left_with_shared
            .clustered_lights
            .max(right_eye_only.clustered_lights),
        shadow_tiles: left_with_shared.shadow_tiles,
        cached_shadow_tiles: left_with_shared.cached_shadow_tiles,
        render_bundle_replays: 0,
        particles: left_with_shared
            .particles
            .saturating_add(right_eye_only.particles),
        sprites: left_with_shared
            .sprites
            .saturating_add(right_eye_only.sprites),
        lines: left_with_shared.lines.saturating_add(right_eye_only.lines),
        cached_batches: right_eye_only.cached_batches,
        cached_textures: right_eye_only.cached_textures,
        compressed_textures: right_eye_only.compressed_textures,
        texture_bytes: right_eye_only.texture_bytes,
        missing_textures: right_eye_only.missing_textures,
        uploaded_instances: left_with_shared
            .uploaded_instances
            .saturating_add(right_eye_only.uploaded_instances),
        offscreen_views: left_with_shared.offscreen_views,
        cached_reflections: left_with_shared.cached_reflections,
        pipeline_switches: left_with_shared
            .pipeline_switches
            .saturating_add(right_eye_only.pipeline_switches),
        bind_group_switches: left_with_shared
            .bind_group_switches
            .saturating_add(right_eye_only.bind_group_switches),
        vertex_buffer_switches: left_with_shared
            .vertex_buffer_switches
            .saturating_add(right_eye_only.vertex_buffer_switches),
        reused_instances: left_with_shared
            .reused_instances
            .saturating_add(right_eye_only.reused_instances),
        bytes_uploaded: left_with_shared
            .bytes_uploaded
            .saturating_add(right_eye_only.bytes_uploaded),
        bindless_mdi_calls: left_with_shared
            .bindless_mdi_calls
            .saturating_add(right_eye_only.bindless_mdi_calls),
        bindless_collapsed_draws: left_with_shared
            .bindless_collapsed_draws
            .saturating_add(right_eye_only.bindless_collapsed_draws),
        cpu: super::CpuFrameTimings {
            prepare_us: left_with_shared
                .cpu
                .prepare_us
                .saturating_add(right_eye_only.cpu.prepare_us),
            graph_us: left_with_shared
                .cpu
                .graph_us
                .saturating_add(right_eye_only.cpu.graph_us),
            collect_us: left_with_shared
                .cpu
                .collect_us
                .saturating_add(right_eye_only.cpu.collect_us),
            sort_us: left_with_shared
                .cpu
                .sort_us
                .saturating_add(right_eye_only.cpu.sort_us),
            shadow_cull_us: left_with_shared
                .cpu
                .shadow_cull_us
                .saturating_add(right_eye_only.cpu.shadow_cull_us),
            cull_us: left_with_shared
                .cpu
                .cull_us
                .saturating_add(right_eye_only.cpu.cull_us),
            upload_us: left_with_shared
                .cpu
                .upload_us
                .saturating_add(right_eye_only.cpu.upload_us),
            encode_us: left_with_shared
                .cpu
                .encode_us
                .saturating_add(right_eye_only.cpu.encode_us),
            opaque_bundle_hit: left_with_shared.cpu.opaque_bundle_hit
                && right_eye_only.cpu.opaque_bundle_hit,
            compiled_pipelines: left_with_shared
                .cpu
                .compiled_pipelines
                .max(right_eye_only.cpu.compiled_pipelines),
        },
    }
}

impl Renderer {
    /// Number of [`crate::SceneLighting`] extractions executed during the most recent stereoscopic
    /// frame (`1` after [`Self::encode_stereo_into`] / [`Self::encode_stereo_with_composer`]).
    #[inline]
    pub fn last_stereo_lighting_build_count(&self) -> u32 {
        self.last_stereo_lighting_builds
    }

    /// Number of [`crate::ShadowAtlas`] depth render passes recorded onto the command encoder
    /// during the most recent stereoscopic frame (`1` when active shadows were rendered once and
    /// shared across both eyes; `0` when unshadowed or fully served from the static shadow cache).
    #[inline]
    pub fn last_stereo_shadow_pass_count(&self) -> u32 {
        self.last_stereo_shadow_passes
    }

    /// Prepares `scene` lighting and [`crate::ShadowAtlas`] **once**, then encodes both left and
    /// right eye passes from `stereo_views` into `targets` onto a single `encoder`.
    pub fn encode_stereo_into<'a>(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        scene: &Scene,
        stereo_views: &XrStereoViews,
        targets: impl Into<StereoTarget<'a>>,
    ) {
        self.encode_stereo_into_with_custom_draws(
            device,
            queue,
            encoder,
            scene,
            stereo_views,
            targets,
            |_, _, _, _| {},
        );
    }

    /// Like [`Self::encode_stereo_into`], invoking `custom_draws(renderer, eye, &eye_camera, &mut pass)`
    /// inside each eye's render pass before MSAA resolve.
    pub fn encode_stereo_into_with_custom_draws<'a>(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        scene: &Scene,
        stereo_views: &XrStereoViews,
        targets: impl Into<StereoTarget<'a>>,
        mut custom_draws: impl FnMut(&mut Self, XrEye, &Camera, &mut wgpu::RenderPass<'_>),
    ) {
        let targets = targets.into();
        let left_cam = stereo_views.left_camera();
        let right_cam = stereo_views.right_camera();
        let center_cam = stereo_views.center_camera();

        self.begin_timed_frame(encoder, None);
        self.motion.begin_frame(true);
        self.ensure_formats(device, targets.left.formats());
        let left_vp = targets.clamped_viewport_for(targets.left);
        let right_vp = targets.clamped_viewport_for(targets.right);
        let left_size = left_vp.unwrap_or([targets.left.width(), targets.left.height()]);
        let right_size = right_vp.unwrap_or([targets.right.width(), targets.right.height()]);
        self.set_viewport_size(left_size[0], left_size[1]);
        self.render_offscreen_views(device, queue, Some(encoder), scene, &center_cam);

        let dual_gpu_cull = self.can_dual_eye_stereo_gpu_cull(
            scene,
            targets.left,
            targets.right,
            left_size,
            right_size,
        );

        // 1. Primary (Left) Eye: builds SceneLighting + ShadowAtlas draws ONCE for the stereo pair.
        let mut shared: Option<(SceneLighting, LitFrameBindings)> = None;
        self.prepare_for_mode(
            device,
            queue,
            Some(encoder),
            scene,
            &left_cam,
            Some(left_size),
            PrepareEyeMode::StereoPrimary {
                center_camera: &center_cam,
                gpu_cull_right: dual_gpu_cull.then_some(&right_cam),
                out_shared: &mut shared,
            },
        );
        self.last_stereo_lighting_builds = 1;
        self.textures.flush_pending_mips(device, encoder);
        if dual_gpu_cull {
            self.encode_gpu_cull_syncs(device, queue, encoder);
        }
        let shadow_will_render = self.shadow_count > 0
            && self.shadow_pass.is_some()
            && self.shadow_cache.dirty_count() > 0;
        self.encode_shadows(encoder);
        self.last_stereo_shadow_passes = u32::from(shadow_will_render);

        if self.hidden_area_mask.is_active() {
            let mut uploader =
                crate::upload::BufferUploader::new(&mut self.staging_belt, Some(encoder), queue);
            self.hidden_area_mask.prepare(
                device,
                &mut uploader,
                targets.left.formats(),
                None,
                left_cam.proj_matrix(),
                right_cam.proj_matrix(),
            );
        }

        #[cfg(feature = "compute")]
        let dual_prepass_ran = dual_gpu_cull.then(|| {
            self.encode_dual_eye_cull_and_depth_prepass(
                device,
                queue,
                encoder,
                &left_cam,
                &right_cam,
                targets.left,
                targets.right,
                left_vp,
            )
        });
        #[cfg(not(feature = "compute"))]
        let dual_prepass_ran: Option<bool> = None;

        self.record_stereo_eye_pass(
            device,
            queue,
            encoder,
            scene,
            XrEye::Left,
            &left_cam,
            targets.left,
            left_vp,
            false,
            dual_prepass_ran,
            &mut custom_draws,
        );
        let left_stats = self.stats;

        // 2. Secondary (Right) Eye: reuses shared SceneLighting & already-rendered ShadowAtlas!
        let Some((shared_lighting, shared_lit)) = shared.as_ref() else {
            self.staging_belt.finish_and_recall_on_submit(encoder);
            self.end_timed_frame();
            return;
        };
        // Zero offscreen counters so `finalize_stats` on the right eye counts only right-eye draws.
        self.reset_offscreen_frame_counters();
        self.ensure_formats(device, targets.right.formats());
        self.set_viewport_size(right_size[0], right_size[1]);
        let reused_right = targets.left.formats() == targets.right.formats()
            && self.prepare_stereo_secondary_fast(
                device,
                queue,
                encoder,
                scene,
                &right_cam,
                Some(right_size),
                shared_lighting,
                shared_lit,
            );
        if !reused_right {
            self.prepare_for_mode(
                device,
                queue,
                Some(encoder),
                scene,
                &right_cam,
                Some(right_size),
                PrepareEyeMode::StereoSecondary {
                    shared_lighting,
                    shared_lit,
                },
            );
        }
        if self.hidden_area_mask.is_active() && targets.right.formats() != targets.left.formats() {
            let mut uploader =
                crate::upload::BufferUploader::new(&mut self.staging_belt, Some(encoder), queue);
            self.hidden_area_mask.prepare(
                device,
                &mut uploader,
                targets.right.formats(),
                None,
                left_cam.proj_matrix(),
                right_cam.proj_matrix(),
            );
        }
        self.record_stereo_eye_pass(
            device,
            queue,
            encoder,
            scene,
            XrEye::Right,
            &right_cam,
            targets.right,
            right_vp,
            false,
            reused_right.then_some(dual_prepass_ran).flatten(),
            &mut custom_draws,
        );
        self.stats = combine_stereo_stats(left_stats, self.stats);

        self.staging_belt.finish_and_recall_on_submit(encoder);
        self.end_timed_frame();
    }

    /// One-call stereoscopic render: prepares lighting and shadows once, encodes both eye passes
    /// into one command buffer, and submits to `queue`.
    pub fn render_stereo<'a>(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        stereo_views: &XrStereoViews,
        targets: impl Into<StereoTarget<'a>>,
    ) {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("relic-stereo-renderer"),
        });
        self.encode_stereo_into(device, queue, &mut encoder, scene, stereo_views, targets);
        queue.submit([encoder.finish()]);
    }

    /// Stereoscopic HDR post-processed render using a single shared [`EffectComposer`] across both
    /// eyes in one [`wgpu::CommandEncoder`], preparing scene lighting and the [`crate::ShadowAtlas`]
    /// **once** per frame.
    ///
    /// Because a single [`EffectComposer`] owns one temporal history buffer, TAA is automatically
    /// suspended during this call so left and right parallax views never cross-bleed; use
    /// [`Self::encode_stereo_with_stereo_composer`] when per-eye temporal history is desired.
    pub fn encode_stereo_with_composer<'a>(
        &mut self,
        composer: &mut EffectComposer,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        scene: &Scene,
        stereo_views: &XrStereoViews,
        targets: impl Into<StereoTarget<'a>>,
    ) {
        let targets = targets.into();
        let saved_taa = composer.config().taa.enabled;
        if saved_taa {
            composer.config_mut().taa.enabled = false;
        }

        let left_cam = stereo_views.left_camera();
        let right_cam = stereo_views.right_camera();
        let center_cam = stereo_views.center_camera();

        self.begin_timed_frame(encoder, Some(composer));
        self.feed_color_hook(composer, scene);
        let prev_hdr = self.hdr_output;
        self.hdr_output = true;

        composer.ensure_output_size(device, targets.left.width(), targets.left.height());
        composer.set_contact_shadow_light(contact_shadow_light(scene));
        let hdr_formats = composer.hdr_target().formats();
        self.ensure_formats(device, hdr_formats);
        self.set_viewport_size(
            composer.hdr_target().width(),
            composer.hdr_target().height(),
        );
        self.render_offscreen_views(device, queue, Some(encoder), scene, &center_cam);

        // 1. Left Eye into composer.hdr_target() + post-FX into targets.left (builds lighting & shadows ONCE).
        self.lit_frame.texture_lod_bias = composer.texture_lod_bias();
        self.lit_frame.upscaled_output = composer.upscaling().then(|| {
            let (w, h) = composer.output_size();
            [w as f32, h as f32]
        });
        let mut shared: Option<(SceneLighting, LitFrameBindings)> = None;
        let left_hdr_size = [
            composer.hdr_target().width(),
            composer.hdr_target().height(),
        ];
        self.prepare_for_mode(
            device,
            queue,
            Some(encoder),
            scene,
            &left_cam,
            Some(left_hdr_size),
            PrepareEyeMode::StereoPrimary {
                center_camera: &center_cam,
                gpu_cull_right: None,
                out_shared: &mut shared,
            },
        );
        self.last_stereo_lighting_builds = 1;
        self.textures.flush_pending_mips(device, encoder);
        let shadow_will_render = self.shadow_count > 0
            && self.shadow_pass.is_some()
            && self.shadow_cache.dirty_count() > 0;
        self.encode_shadows(encoder);
        self.last_stereo_shadow_passes = u32::from(shadow_will_render);

        self.encode_composer_eye_after_prepare(
            composer,
            device,
            queue,
            encoder,
            scene,
            XrEye::Left,
            &left_cam,
            &left_cam,
            targets.left,
            None,
        );
        let left_stats = self.stats;

        // 2. Right Eye into composer.hdr_target() + post-FX into targets.right (reusing lighting & shadows!).
        if let Some((shared_lighting, shared_lit)) = shared.as_ref() {
            self.reset_offscreen_frame_counters();
            composer.ensure_output_size(device, targets.right.width(), targets.right.height());
            let right_hdr_size = [
                composer.hdr_target().width(),
                composer.hdr_target().height(),
            ];
            self.set_viewport_size(right_hdr_size[0], right_hdr_size[1]);
            let reused_right = left_hdr_size == right_hdr_size
                && self.prepare_stereo_secondary_fast(
                    device,
                    queue,
                    encoder,
                    scene,
                    &right_cam,
                    Some(right_hdr_size),
                    shared_lighting,
                    shared_lit,
                );
            if !reused_right {
                self.prepare_for_mode(
                    device,
                    queue,
                    Some(encoder),
                    scene,
                    &right_cam,
                    Some(right_hdr_size),
                    PrepareEyeMode::StereoSecondary {
                        shared_lighting,
                        shared_lit,
                    },
                );
            }
            self.encode_composer_eye_after_prepare(
                composer,
                device,
                queue,
                encoder,
                scene,
                XrEye::Right,
                &right_cam,
                &right_cam,
                targets.right,
                None,
            );
            self.stats = combine_stereo_stats(left_stats, self.stats);
        }

        self.hdr_output = prev_hdr;
        self.lit_frame.texture_lod_bias = 0.0;
        self.lit_frame.upscaled_output = None;
        if saved_taa {
            composer.config_mut().taa.enabled = true;
        }
        self.staging_belt.finish_and_recall_on_submit(encoder);
        self.end_timed_frame();
    }

    /// One-call stereoscopic HDR post-processed render submitting to `queue`.
    pub fn render_stereo_with_composer<'a>(
        &mut self,
        composer: &mut EffectComposer,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        stereo_views: &XrStereoViews,
        targets: impl Into<StereoTarget<'a>>,
    ) {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("relic-stereo-composer"),
        });
        self.encode_stereo_with_composer(
            composer,
            device,
            queue,
            &mut encoder,
            scene,
            stereo_views,
            targets,
        );
        queue.submit([encoder.finish()]);
    }

    /// Stereoscopic HDR post-processed render using a dedicated [`StereoComposer`] (`{ left, right }`)
    /// so each eye retains independent temporal history (TAA, temporal SSR, temporal light shafts),
    /// while still preparing scene lighting and the [`crate::ShadowAtlas`] **once** per frame in a
    /// single [`wgpu::CommandEncoder`].
    pub fn encode_stereo_with_stereo_composer<'a>(
        &mut self,
        composers: &mut StereoComposer,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        scene: &Scene,
        stereo_views: &XrStereoViews,
        targets: impl Into<StereoTarget<'a>>,
    ) {
        let targets = targets.into();
        let left_raw = stereo_views.left_camera();
        let right_raw = stereo_views.right_camera();
        let center_cam = stereo_views.center_camera();

        self.begin_timed_frame(encoder, Some(&mut composers.left));
        self.feed_color_hook(&mut composers.left, scene);
        self.feed_color_hook(&mut composers.right, scene);
        composers
            .left
            .ensure_output_size(device, targets.left.width(), targets.left.height());
        composers
            .right
            .ensure_output_size(device, targets.right.width(), targets.right.height());
        let left_jittered = composers.left.taa_jittered_camera(&left_raw);
        let right_jittered = composers.right.taa_jittered_camera(&right_raw);
        composers.left.note_taa_scene(scene);
        composers.right.note_taa_scene(scene);
        let light_dir = contact_shadow_light(scene);
        composers.left.set_contact_shadow_light(light_dir);
        composers.right.set_contact_shadow_light(light_dir);

        let prev_hdr = self.hdr_output;
        self.hdr_output = true;
        self.ensure_formats(device, composers.left.hdr_target().formats());
        self.set_viewport_size(
            composers.left.hdr_target().width(),
            composers.left.hdr_target().height(),
        );
        self.render_offscreen_views(device, queue, Some(encoder), scene, &center_cam);

        // 1. Left Eye (shared lighting & shadow pass ONCE).
        self.lit_frame.texture_lod_bias = composers.left.texture_lod_bias();
        self.lit_frame.upscaled_output = composers.left.upscaling().then(|| {
            let (w, h) = composers.left.output_size();
            [w as f32, h as f32]
        });
        let mut shared: Option<(SceneLighting, LitFrameBindings)> = None;
        let left_hdr_size = [
            composers.left.hdr_target().width(),
            composers.left.hdr_target().height(),
        ];
        let right_hdr_size = [
            composers.right.hdr_target().width(),
            composers.right.hdr_target().height(),
        ];
        let dual_gpu_cull = self.can_dual_eye_stereo_gpu_cull(
            scene,
            EyeTarget::Offscreen(composers.left.hdr_target()),
            EyeTarget::Offscreen(composers.right.hdr_target()),
            left_hdr_size,
            right_hdr_size,
        );
        self.prepare_for_mode(
            device,
            queue,
            Some(encoder),
            scene,
            &left_jittered,
            Some(left_hdr_size),
            PrepareEyeMode::StereoPrimary {
                center_camera: &center_cam,
                gpu_cull_right: dual_gpu_cull.then_some(&right_jittered),
                out_shared: &mut shared,
            },
        );
        self.last_stereo_lighting_builds = 1;
        self.textures.flush_pending_mips(device, encoder);
        if dual_gpu_cull {
            self.encode_gpu_cull_syncs(device, queue, encoder);
        }
        let shadow_will_render = self.shadow_count > 0
            && self.shadow_pass.is_some()
            && self.shadow_cache.dirty_count() > 0;
        self.encode_shadows(encoder);
        self.last_stereo_shadow_passes = u32::from(shadow_will_render);

        #[cfg(feature = "compute")]
        let dual_prepass_ran = dual_gpu_cull.then(|| {
            self.encode_dual_eye_cull_and_depth_prepass(
                device,
                queue,
                encoder,
                &left_jittered,
                &right_jittered,
                EyeTarget::Offscreen(composers.left.hdr_target()),
                EyeTarget::Offscreen(composers.right.hdr_target()),
                None,
            )
        });
        #[cfg(not(feature = "compute"))]
        let dual_prepass_ran: Option<bool> = None;

        self.encode_composer_eye_after_prepare(
            &mut composers.left,
            device,
            queue,
            encoder,
            scene,
            XrEye::Left,
            &left_raw,
            &left_jittered,
            targets.left,
            dual_prepass_ran,
        );
        let left_stats = self.stats;

        // 2. Right Eye (reusing shared lighting & shadow atlas!).
        if let Some((shared_lighting, shared_lit)) = shared.as_ref() {
            self.reset_offscreen_frame_counters();
            self.ensure_formats(device, composers.right.hdr_target().formats());
            self.set_viewport_size(right_hdr_size[0], right_hdr_size[1]);
            self.lit_frame.texture_lod_bias = composers.right.texture_lod_bias();
            self.lit_frame.upscaled_output = composers.right.upscaling().then(|| {
                let (w, h) = composers.right.output_size();
                [w as f32, h as f32]
            });
            let reused_right = left_hdr_size == right_hdr_size
                && composers.left.hdr_target().formats() == composers.right.hdr_target().formats()
                && self.prepare_stereo_secondary_fast(
                    device,
                    queue,
                    encoder,
                    scene,
                    &right_jittered,
                    Some(right_hdr_size),
                    shared_lighting,
                    shared_lit,
                );
            if !reused_right {
                self.prepare_for_mode(
                    device,
                    queue,
                    Some(encoder),
                    scene,
                    &right_jittered,
                    Some(right_hdr_size),
                    PrepareEyeMode::StereoSecondary {
                        shared_lighting,
                        shared_lit,
                    },
                );
            }
            self.encode_composer_eye_after_prepare(
                &mut composers.right,
                device,
                queue,
                encoder,
                scene,
                XrEye::Right,
                &right_raw,
                &right_jittered,
                targets.right,
                reused_right.then_some(dual_prepass_ran).flatten(),
            );
            self.stats = combine_stereo_stats(left_stats, self.stats);
        }

        self.hdr_output = prev_hdr;
        self.lit_frame.texture_lod_bias = 0.0;
        self.lit_frame.upscaled_output = None;
        self.staging_belt.finish_and_recall_on_submit(encoder);
        self.end_timed_frame();
    }

    fn can_dual_eye_stereo_gpu_cull(
        &self,
        scene: &Scene,
        left_target: EyeTarget<'_>,
        right_target: EyeTarget<'_>,
        left_size: [u32; 2],
        right_size: [u32; 2],
    ) -> bool {
        if !self.use_gpu_cull_for_view(Some(left_size))
            || left_size != right_size
            || left_target.formats() != right_target.formats()
        {
            return false;
        }
        let (Some(lv), Some(rv)) = (left_target.depth_view(), right_target.depth_view()) else {
            return false;
        };
        if lv.texture() == rv.texture()
            || !lv
                .texture()
                .usage()
                .contains(wgpu::TextureUsages::TEXTURE_BINDING)
            || !rv
                .texture()
                .usage()
                .contains(wgpu::TextureUsages::TEXTURE_BINDING)
        {
            return false;
        }
        let vis = scene.graph().world_visibility_slice();
        let vis_of = |node: relic_core::NodeId| vis.get(node.index()).copied().unwrap_or(false);
        if !scene.ribbons().is_empty()
            || scene
                .meshes()
                .iter()
                .any(|m| m.shader.is_some() && vis_of(m.node))
        {
            return false;
        }
        #[cfg(feature = "skinned")]
        if scene.skinned_meshes().iter().any(|m| vis_of(m.node)) {
            return false;
        }
        #[cfg(feature = "vat")]
        if scene.vat_meshes().iter().any(|m| vis_of(m.node)) {
            return false;
        }
        #[cfg(feature = "terrain-clipmaps")]
        if scene.terrain.as_ref().is_some_and(|t| t.active()) {
            return false;
        }
        #[cfg(feature = "grass-blades")]
        if scene.grass.as_ref().is_some_and(|g| g.active()) {
            return false;
        }
        if !scene.vfx_emitters().is_empty() {
            return false;
        }
        true
    }

    fn reset_offscreen_frame_counters(&mut self) {
        self.offscreen.reset_frame_counters();
    }

    /// Fast secondary-eye preparation for stereoscopic frames: reuses the union-frustum-culled,
    /// sorted, and already-uploaded mesh/primitive batches from `StereoPrimary`, updating only
    /// per-eye camera uniforms, light clusters, backdrop, water, and decals.
    ///
    /// Returns `false` when the frame contains passes requiring per-eye CPU geometry regeneration
    /// (ribbons, skinned/VAT meshes, custom shaders, terrain, or grass), falling back cleanly to
    /// [`Self::prepare_for_mode`].
    fn prepare_stereo_secondary_fast(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        scene: &Scene,
        camera: &Camera,
        target_size: Option<[u32; 2]>,
        shared_lighting: &SceneLighting,
        shared_lit: &LitFrameBindings,
    ) -> bool {
        if !self.ribbon_verts.is_empty()
            || self.opaque_shader_count > 0
            || self
                .sorted_draws
                .iter()
                .any(|d| matches!(d, SortedDraw::Shader(_)))
        {
            return false;
        }
        #[cfg(feature = "skinned")]
        if self.opaque_skinned_count > 0
            || !self.outline_skinned_draws.is_empty()
            || self
                .transmissive_draws
                .iter()
                .any(|d| matches!(d, TransmissiveDraw::Skinned(_)))
            || self
                .sorted_draws
                .iter()
                .any(|d| matches!(d, SortedDraw::Skinned(_)))
        {
            return false;
        }
        #[cfg(feature = "vat")]
        if !self.vat_state.instances.is_empty() {
            return false;
        }
        #[cfg(feature = "terrain-clipmaps")]
        if scene.terrain.as_ref().is_some_and(|t| t.active()) {
            return false;
        }
        #[cfg(feature = "grass-blades")]
        if scene.grass.as_ref().is_some_and(|g| g.active()) {
            return false;
        }
        if !scene.vfx_emitters().is_empty() {
            return false;
        }
        let rel_camera = if self.floating_origin.camera_already_relative {
            *camera
        } else {
            camera.relative_to(self.floating_origin.active_origin.0)
        };
        let camera = &rel_camera;
        let mut taken_worlds = Vec::new();
        let worlds = self.take_or_borrow_worlds(scene, &mut taken_worlds);
        // Only reuse when water/decals did not require per-eye frustum re-collection.
        if !scene.waters().is_empty() || !scene.decals().is_empty() {
            let prev_mips = self.scene_capture.needs_mips();
            let water_captures =
                self.collect_water(device, queue, scene, worlds, camera, target_size.is_some());
            self.collect_decals(device, queue, scene, worlds, camera, target_size);
            self.scene_capture = super::SceneCapture::of(
                !self.transmissive_draws.is_empty(),
                prev_mips,
                water_captures,
            );
            if self.scene_capture.any() {
                let gw = (self.viewport[0].round() as u32).max(1);
                let gh = (self.viewport[1].round() as u32).max(1);
                let want_mips = self.scene_capture.needs_mips();
                let color_fmt = self.formats.color;
                let grab = self.transmission_grab.get_or_insert_with(|| {
                    TransmissionGrabChain::new_for_target(device, gw, gh, color_fmt, want_mips)
                });
                grab.ensure_for_target(device, gw, gh, color_fmt, want_mips);
                self.transmission_last_used_frame = self.frame;
            }
        }

        let t_prepare = stats::FrameClock::start();
        let t_upload = stats::FrameClock::start();
        let frame = self.frame;
        let formats = self.formats;
        let hdr_output = self.hdr_output;
        let bg = scene.background;
        let hook_values = self.active_hook_values(scene);
        {
            let mut uploader =
                crate::upload::BufferUploader::new(&mut self.staging_belt, Some(encoder), queue);
            self.camera_binding
                .write_with(&mut uploader, &SceneUniforms::new(camera, bg, scene.time));
            if let Some(hook) = &self.color_hook {
                let block = ColorHookData::new(camera, None, self.viewport, hook_values);
                hook.write_with(&mut uploader, &block);
            }
        }

        let lit = self.rebind_shared_lighting_for_right_eye(
            device,
            queue,
            Some(encoder),
            camera,
            target_size,
            shared_lighting,
            shared_lit,
        );
        let (ibl_env, backdrop) = prepare_backdrop_and_ibl(
            device,
            queue,
            Some(encoder),
            &mut self.staging_belt,
            BackdropView {
                formats,
                multiview_mask: self.multiview_mask,
                right_camera: None,
                hdr_output,
                frame,
                color_hook: self.color_hook.as_ref(),
            },
            scene,
            camera,
            &mut self.ibl_cache,
            &mut self.skybox,
            &mut self.atmosphere,
        );
        self.backdrop = backdrop;

        let grab_view = (self.scene_capture.any())
            .then(|| {
                self.transmission_grab
                    .as_ref()
                    .map(TransmissionGrabChain::view)
            })
            .flatten();
        let water_frame = water::WaterFrame {
            environment: ibl_env,
            grab: self.transmission_grab.as_ref(),
            textures: &self.textures,
            right_camera: None,
            hdr_output,
            direct_exposure: self.direct_exposure,
            frame,
        };
        let main_view = self.offscreen.pass.is_none();
        {
            let mut uploader =
                crate::upload::BufferUploader::new(&mut self.staging_belt, Some(encoder), queue);
            self.offscreen.water.upload(
                device,
                &mut uploader,
                (scene, worlds),
                camera,
                main_view,
                water_frame,
            );
            self.decals.upload(
                device,
                &mut uploader,
                (scene, worlds),
                camera,
                &self.textures,
                &self.mesh_shared.resources().defaults,
                hdr_output,
                frame,
            );

            let shadow_view = self.shadow_atlas.view_for_count(self.shadow_count);
            let shadow_sampler = self.shadow_atlas.sampler();
            let mut shared_scene_prepared = false;
            for &batch_id in &self.batch_order {
                let Some(batch) = self.batches.get_id_mut(batch_id) else {
                    continue;
                };
                if batch.instances.is_empty() && !batch.pass.is_retained() {
                    continue;
                }
                if batch.uses_shared_scene_bg {
                    if !shared_scene_prepared {
                        self.shared_lit_scene.prepare(
                            device,
                            &mut uploader,
                            self.mesh_shared.resources(),
                            camera,
                            shared_lighting,
                            shadow_view,
                            shadow_sampler,
                            ibl_env,
                            grab_view,
                            &lit,
                        );
                        shared_scene_prepared = true;
                    }
                } else {
                    let probe_env = self.offscreen.probe_env(&batch.key);
                    let needs_bevel = batch.bevel && scene.box_bevel.abs() > 1e-6;
                    let mut batch_lighting = shared_lighting.clone();
                    if needs_bevel {
                        batch_lighting.bevel = scene.box_bevel;
                    } else if probe_env.is_some() {
                        batch_lighting =
                            batch_lighting.with_ibl(scene.environment_intensity.max(0.0), 0.0);
                    }
                    batch.pass.set_frame_bindings(&lit);
                    batch.track_instance_writes(|batch| {
                        batch.pass.upload_lit_ibl_with(
                            device,
                            &mut uploader,
                            camera,
                            &batch_lighting,
                            shadow_view,
                            shadow_sampler,
                            probe_env.or(ibl_env),
                            grab_view,
                            &batch.instances,
                        );
                    });
                }
            }
        }

        self.upload_prims(
            device,
            queue,
            Some(encoder),
            camera,
            None,
            formats,
            scene.fog,
            &lit,
        );
        self.opaque_bundle.pause_for_view();

        let upload_us = t_upload.elapsed_us();
        let prepare_us = t_prepare.elapsed_us();
        // Temporarily zero `shadow_count` while finalizing right-eye-only stats so `combine_stereo_stats`
        // does not double-count shared shadow-pass or offscreen-mirror draws and triangles.
        let saved_shadow_count = self.shadow_count;
        self.shadow_count = 0;
        self.finalize_stats(
            shared_lighting,
            #[cfg(feature = "skinned")]
            &[],
            &[],
            stats::CpuPhaseSamples {
                prepare_us,
                upload_us,
                ..stats::CpuPhaseSamples::default()
            },
        );
        self.shadow_count = saved_shadow_count;
        self.stats.uploaded_instances = 0;
        self.stats.culled_meshes = 0;
        self.restore_taken_worlds(taken_worlds);
        self.stats.cpu.opaque_bundle_hit = false;
        true
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal helper recording one prepared stereo eye's opaque + transparent passes"
    )]
    fn record_stereo_eye_pass(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        scene: &Scene,
        eye: XrEye,
        camera: &Camera,
        target: EyeTarget<'_>,
        viewport: Option<[u32; 2]>,
        keep_depth: bool,
        precomputed_prepass: Option<bool>,
        custom_draws: &mut impl FnMut(&mut Self, XrEye, &Camera, &mut wgpu::RenderPass<'_>),
    ) {
        let clear = clear_color(scene);
        let prepass_ran = precomputed_prepass
            .unwrap_or_else(|| self.encode_depth_prepass_eye(encoder, target, viewport));
        if (self.scene_capture.any() || self.decals.has_draws() || self.vfx.needs_depth_copy())
            && let Some(offscreen) = target.offscreen()
        {
            {
                let ts = self.pass_timestamps("scene opaque");
                let mut pass = if prepass_ran {
                    offscreen.begin_after_depth_prepass(encoder, clear, true, true, ts)
                } else {
                    offscreen.begin_clear_pass(encoder, clear, true, true, ts)
                };
                if let Some([vw, vh]) = viewport {
                    pass.set_viewport(0.0, 0.0, vw as f32, vh as f32, 0.0, 1.0);
                    pass.set_scissor_rect(0, 0, vw, vh);
                }
                self.hidden_area_mask.draw_eye(&mut pass, eye);
                self.draw_opaque_phase_with_prepass(&mut pass, prepass_ran);
            }
            if self.scene_capture.any()
                && let Some(grab) = &mut self.transmission_grab
            {
                let mips = self.scene_capture.needs_mips();
                let timer = self.gpu_timer.as_ref().map(crate::timing::GpuTimer::passes);
                grab.capture_target_levels(device, queue, encoder, offscreen, mips, timer);
            }
            self.offscreen
                .water
                .capture_depth(device, encoder, offscreen);
            self.decals.capture_depth(device, encoder, offscreen);
            self.vfx.capture_depth(device, encoder, offscreen);
            {
                let ts = self.pass_timestamps("scene transparent");
                let mut pass = offscreen.begin_load_pass(encoder, false, keep_depth, ts);
                if let Some([vw, vh]) = viewport {
                    pass.set_viewport(0.0, 0.0, vw as f32, vh as f32, 0.0, 1.0);
                    pass.set_scissor_rect(0, 0, vw, vh);
                }
                self.decals.draw(&mut pass);
                self.draw_transmissive_and_transparent_phase(&mut pass);
                custom_draws(self, eye, camera, &mut pass);
            }
        } else {
            let ts = self.pass_timestamps("scene");
            let mut pass = if prepass_ran {
                target.begin_after_depth_prepass(encoder, clear, false, keep_depth, ts)
            } else {
                target.begin_clear_pass(encoder, clear, false, keep_depth, ts)
            };
            if let Some([vw, vh]) = viewport {
                pass.set_viewport(0.0, 0.0, vw as f32, vh as f32, 0.0, 1.0);
                pass.set_scissor_rect(0, 0, vw, vh);
            }
            self.hidden_area_mask.draw_eye(&mut pass, eye);
            self.draw_opaque_phase_with_prepass(&mut pass, prepass_ran);
            self.draw_transmissive_and_transparent_phase(&mut pass);
            custom_draws(self, eye, camera, &mut pass);
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal helper running HDR scene draw + EffectComposer stages for one prepared stereo eye"
    )]
    fn encode_composer_eye_after_prepare(
        &mut self,
        composer: &mut EffectComposer,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        scene: &Scene,
        eye: XrEye,
        raw_camera: &Camera,
        jittered_camera: &Camera,
        output_target: EyeTarget<'_>,
        precomputed_prepass: Option<bool>,
    ) {
        #[cfg(feature = "volumetric-fog")]
        composer.note_scene_volumetric_fog(scene.volumetric_fog_active());
        let cfg = *composer.config();
        let keep_depth = cfg.ssao.active()
            || composer.needs_scene_depth()
            || (cfg.outline.enabled && cfg.outline.thickness_px > 0.0 && self.has_outlined_draws());
        let hdr_eye = EyeTarget::Offscreen(composer.hdr_target());
        self.record_stereo_eye_pass(
            device,
            queue,
            encoder,
            scene,
            eye,
            jittered_camera,
            hdr_eye,
            None,
            keep_depth,
            precomputed_prepass,
            &mut |_, _, _, _| {},
        );
        self.feed_light_shafts(composer);
        self.feed_froxel_fog(composer);
        #[cfg(feature = "volumetric-fog")]
        self.feed_volumetric_fog(composer, scene);
        let stereo_origin = self
            .floating_origin
            .outer_composer_origin
            .unwrap_or(scene.world_origin);
        composer.sync_sdf_reflections_from_scene(device, queue, scene, stereo_origin.0);
        if cfg.taa.enabled {
            self.encode_taa_velocity(composer, device, queue, encoder, scene, jittered_camera);
        }
        self.encode_ssr_surface_if_needed(composer, device, queue, encoder, jittered_camera);

        let stamped =
            self.encode_outline_mask_if_needed(composer, device, queue, encoder, scene, raw_camera);
        let prev_outline = composer.config().outline.enabled;
        if prev_outline && !stamped {
            composer.config_mut().outline.enabled = false;
        }
        composer.encode_post_to_view_inner(
            device,
            queue,
            encoder,
            Some(&mut self.staging_belt),
            jittered_camera,
            output_target.resolve_view(),
            output_target.formats().color,
            output_target.width(),
            output_target.height(),
        );
        composer.config_mut().outline.enabled = prev_outline;
    }
}

impl EmbeddedViewport {
    /// Stereoscopic counterpart to [`Self::encode_frame`] (`feature = "xr"`):
    /// - In [`StereoDisplayMode::SideBySide`] and [`StereoDisplayMode::RedCyanAnaglyph`], renders
    ///   both stereo eyes via [`Renderer::encode_stereo_with_stereo_composer`] (or
    ///   [`Renderer::encode_stereo_into`] when post-processing is off) — **preparing lighting and
    ///   the shadow atlas once across both eyes in a single `CommandEncoder`** — and composites the
    ///   result into [`Self::target`] via [`StereoCompositePass`].
    /// - In [`StereoDisplayMode::LeftEye`] and [`StereoDisplayMode::RightEye`], renders the chosen
    ///   asymmetric off-axis eye frustum directly at full viewport resolution.
    #[expect(
        clippy::too_many_arguments,
        reason = "explicit GPU context, encoder, scene, stereo views, display mode, viewport size, and destination format"
    )]
    pub fn encode_stereo_frame(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        scene: &Scene,
        stereo_views: &XrStereoViews,
        display_mode: StereoDisplayMode,
        width: u32,
        height: u32,
        destination_format: wgpu::TextureFormat,
    ) {
        match display_mode {
            StereoDisplayMode::LeftEye => {
                let cam = stereo_views.left_camera();
                self.encode_frame(
                    device,
                    queue,
                    encoder,
                    scene,
                    &cam,
                    width,
                    height,
                    destination_format,
                );
                return;
            }
            StereoDisplayMode::RightEye => {
                let cam = stereo_views.right_camera();
                self.encode_frame(
                    device,
                    queue,
                    encoder,
                    scene,
                    &cam,
                    width,
                    height,
                    destination_format,
                );
                return;
            }
            StereoDisplayMode::SideBySide | StereoDisplayMode::RedCyanAnaglyph => {}
        }

        let (w, h) = (width.max(1), height.max(1));
        self.prepare_blit(device, destination_format);
        let _ = self.ensure_target(device, w, h);

        let (eye_w, eye_h) = match display_mode {
            StereoDisplayMode::SideBySide => ((w / 2).max(1), h),
            StereoDisplayMode::RedCyanAnaglyph
            | StereoDisplayMode::LeftEye
            | StereoDisplayMode::RightEye => (w, h),
        };
        let post_cfg = self.active_post_config();
        let formats = self.formats();
        let samples = formats.samples.clamp(1, 4);

        let state = self.stereo_state.get_or_insert_with(|| {
            let eye_targets = if post_cfg.is_some() {
                StereoOffscreenTargets::new_color_only(device, eye_w, eye_h, formats.color)
            } else {
                StereoOffscreenTargets::new(device, eye_w, eye_h, formats)
            };
            let composers = post_cfg.map(|cfg| {
                StereoComposer::with_config(
                    device,
                    eye_w,
                    eye_h,
                    samples,
                    sanitize_stereo_post(cfg),
                )
            });
            StereoViewportState {
                eye_targets,
                composers,
                composite: StereoCompositePass::new(device),
            }
        });

        if let Some(cfg) = post_cfg {
            state
                .eye_targets
                .ensure_color_only(device, eye_w, eye_h, formats.color);
            let sanitized = sanitize_stereo_post(cfg);
            let composers = state.composers.get_or_insert_with(|| {
                StereoComposer::with_config(device, eye_w, eye_h, samples, sanitized)
            });
            composers.set_config(sanitized);
            composers.set_render_scale(self.render_scale);
            composers.ensure_output_size(device, eye_w, eye_h);
            self.renderer.encode_stereo_with_stereo_composer(
                composers,
                device,
                queue,
                encoder,
                scene,
                stereo_views,
                &state.eye_targets,
            );
        } else {
            state.eye_targets.ensure_full(device, eye_w, eye_h, formats);
            self.renderer.encode_stereo_into(
                device,
                queue,
                encoder,
                scene,
                stereo_views,
                &state.eye_targets,
            );
        }

        let Some(output_target) = self.surface.as_ref().map(|(t, _)| t) else {
            return;
        };
        state.composite.encode(
            device,
            queue,
            encoder,
            state.eye_targets.left.resolve_view(),
            state.eye_targets.right.resolve_view(),
            display_mode,
            output_target,
        );
    }
}

fn sanitize_stereo_post(mut cfg: PostProcessConfig) -> PostProcessConfig {
    // Sub-pixel TAA jitter across preview composites needs multi-frame convergence; disable TAA on
    // split-screen / anaglyph composite previews so single-frame `--snap` captures stay razor-sharp
    // while preserving SSAO/VBGI, Bloom, ToneMapping, SSR, Light Shafts, and FXAA/SMAA.
    if cfg.taa.enabled || cfg.tsr.enabled {
        cfg.taa.enabled = false;
        cfg.tsr.enabled = false;
        cfg.fxaa = true;
    }
    cfg
}
