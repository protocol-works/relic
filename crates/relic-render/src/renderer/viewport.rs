//! Turnkey offscreen 3D viewport ([`EmbeddedViewport`]) and multi-slot HiDPI pool
//! ([`ViewportPool`]) for UI compositors and windowed swapchains.

use relic_core::{Camera, Scene, TextureStreamingConfig, TextureStreamingStats};

use crate::blit::{BlitPass, BlitSource};
use crate::context::{DEPTH_FORMAT, TargetFormats};
use crate::post::{
    EffectComposer, PostProcessConfig, RenderPassHook, RenderPassId, RenderPassStage, RenderPasses,
    sanitize_render_scale, scaled_extent,
};
use crate::target::OffscreenTarget;

use super::{RenderStats, Renderer, TextureBudget, WarmBudget, WarmProgress};

/// Turnkey zero-copy 3D viewport for embedding Relic inside external [`wgpu`] UI compositors
/// (such as Rune) or windowed swapchains without any UI-framework dependency.
///
/// Owns a [`Renderer`], a [`BlitPass`], an optional HDR [`EffectComposer`], and a
/// lazily-allocated, auto-resizing `(`[`OffscreenTarget`]`, `[`BlitSource`]`)` pair — collapsing
/// resize checks, 4× MSAA resolve setup, HDR post-processing, bind-group rebinding, and format
/// preparation down to two calls per frame: [`Self::encode_frame`] before the host render pass and
/// [`Self::blit`] inside it.
#[derive(Debug)]
pub struct EmbeddedViewport {
    formats: TargetFormats,
    hdr_compact_supported: bool,
    pub(super) renderer: Renderer,
    blit: BlitPass,
    post_config: Option<PostProcessConfig>,
    composer: Option<EffectComposer>,
    /// The project's own passes while there is no composer to hold them.
    render_passes: RenderPasses,
    pub(super) surface: Option<(OffscreenTarget, BlitSource)>,
    /// [`EffectComposer::set_render_scale`] of the composer.
    pub(super) render_scale: f32,
    #[cfg(feature = "xr")]
    pub(super) stereo_state: Option<super::stereo::StereoViewportState>,
}

impl EmbeddedViewport {
    /// Creates an embedded 3D viewport using [`TargetFormats::default`] (4× MSAA + `Depth32Float`).
    pub fn new(device: &wgpu::Device) -> Self {
        Self::with_formats(device, TargetFormats::default())
    }

    /// Creates an embedded 3D viewport with explicit offscreen [`TargetFormats`].
    pub fn with_formats(device: &wgpu::Device, formats: TargetFormats) -> Self {
        Self::with_formats_and_post(device, formats, None)
    }

    /// Creates an embedded 3D viewport with explicit offscreen [`TargetFormats`] and initial
    /// [`PostProcessConfig`].
    ///
    /// When `post_config.is_some()`, the internal [`Renderer`] is initialized directly with HDR
    /// `Rgba16Float` scene formats so Frame 1 renders with zero pipeline discard/recompilation.
    pub fn with_formats_and_post(
        device: &wgpu::Device,
        formats: TargetFormats,
        post_config: Option<PostProcessConfig>,
    ) -> Self {
        let hdr_compact_supported = crate::supports_hdr_compact(device);
        let initial_scene_formats = if let Some(cfg) = post_config.filter(|c| !c.is_noop()) {
            let color = if cfg.hdr_compact && hdr_compact_supported {
                wgpu::TextureFormat::Rg11b10Ufloat
            } else {
                wgpu::TextureFormat::Rgba16Float
            };
            TargetFormats {
                color,
                depth: DEPTH_FORMAT,
                samples: formats.samples.clamp(1, 4),
                foveated: false,
            }
        } else {
            formats
        };
        Self {
            formats,
            hdr_compact_supported,
            renderer: Renderer::new(device, initial_scene_formats),
            blit: BlitPass::new(device),
            post_config,
            composer: None,
            render_passes: RenderPasses::default(),
            surface: None,
            render_scale: 1.0,
            #[cfg(feature = "xr")]
            stereo_state: None,
        }
    }

    /// The post-processing that frames are drawn with. While the project has passes of its own,
    /// active or not, even a configuration that does nothing counts, so that switching a pass does
    /// not switch the formats of the scene.
    #[inline]
    pub(super) fn active_post_config(&self) -> Option<PostProcessConfig> {
        self.post_config
            .filter(|cfg| !cfg.is_noop() || self.has_render_passes())
    }

    fn has_render_passes(&self) -> bool {
        let held = self.composer.as_ref().map(EffectComposer::render_passes);
        !held.unwrap_or(&self.render_passes).is_empty()
    }

    /// Drops the composer, but not the project's passes in it.
    fn drop_composer(&mut self) {
        if let Some(mut composer) = self.composer.take() {
            self.render_passes = composer.take_render_passes();
        }
    }

    /// [`EffectComposer::add_render_pass`]. The viewport keeps the pass when it makes a new
    /// composer. It runs only while [`Self::post_processing`] is `Some`, and not in frames that show
    /// both eyes.
    pub fn add_render_pass(
        &mut self,
        stage: RenderPassStage,
        pass: impl RenderPassHook,
    ) -> RenderPassId {
        match &mut self.composer {
            Some(composer) => composer.add_render_pass(stage, pass),
            None => self.render_passes.add(stage, Box::new(pass)),
        }
    }

    /// [`EffectComposer::remove_render_pass`].
    pub fn remove_render_pass(&mut self, id: RenderPassId) -> Option<Box<dyn RenderPassHook>> {
        let pass = match &mut self.composer {
            Some(composer) => composer.remove_render_pass(id),
            None => self.render_passes.remove(id).map(|(_, pass)| pass),
        };
        if self.active_post_config().is_none() {
            self.drop_composer();
        }
        pass
    }

    /// [`EffectComposer::render_pass`].
    pub fn render_pass<P: RenderPassHook>(&self, id: RenderPassId) -> Option<&P> {
        match &self.composer {
            Some(composer) => composer.render_pass(id),
            None => self.render_passes.get(id),
        }
    }

    /// [`EffectComposer::render_pass_mut`].
    pub fn render_pass_mut<P: RenderPassHook>(&mut self, id: RenderPassId) -> Option<&mut P> {
        match &mut self.composer {
            Some(composer) => composer.render_pass_mut(id),
            None => self.render_passes.get_mut(id).map(|(_, pass)| pass),
        }
    }

    /// Offscreen [`TargetFormats`] used by this viewport.
    pub fn formats(&self) -> TargetFormats {
        self.formats
    }

    /// Active 3D scene pass [`TargetFormats`] (`Rgba16Float` HDR when [`Self::post_processing`] is
    /// `Some`, or [`Self::formats`] when rendering directly into the LDR offscreen target).
    ///
    /// Pass this to custom zero-copy GPU pipelines (such as `GpuParticleSystem` and
    /// `GpuSpringCloth`) drawn via [`Self::encode_frame_with_custom_draws`].
    #[inline]
    pub fn active_scene_formats(&self) -> TargetFormats {
        if let Some(cfg) = self.active_post_config() {
            let color = if cfg.hdr_compact && self.hdr_compact_supported {
                wgpu::TextureFormat::Rg11b10Ufloat
            } else {
                wgpu::TextureFormat::Rgba16Float
            };
            TargetFormats {
                color,
                depth: DEPTH_FORMAT,
                samples: self.formats.samples.clamp(1, 4),
                foveated: false,
            }
        } else {
            self.formats
        }
    }

    /// Exact [`RenderStats`] recorded during the most recently encoded frame.
    #[inline]
    pub fn stats(&self) -> RenderStats {
        self.renderer.stats()
    }

    /// Enables or disables opt-in bindless texture-array + multi-draw indexed indirect batching
    /// for opaque meshes on the internal [`Renderer`] (default `false`; see
    /// [`Renderer::set_bindless_opaque`]).
    pub fn set_bindless_opaque(&mut self, enabled: bool) {
        self.renderer.set_bindless_opaque(enabled);
    }

    /// Whether bindless opaque multi-draw indirect batching has been requested on this viewport
    /// (see [`Renderer::bindless_opaque`]).
    #[inline]
    pub fn bindless_opaque(&self) -> bool {
        self.renderer.bindless_opaque()
    }

    /// Most recent per-frame CPU stall and GPU resource-creation trace
    /// ([`crate::FrameTrace`]). Always empty with zero runtime overhead in default `--release`
    /// builds without `--features perf-trace`.
    #[inline]
    pub fn frame_trace(&self) -> &crate::perf_trace::FrameTrace {
        self.renderer.frame_trace()
    }

    /// Virtual Shadow Map telemetry recorded during the most recently encoded frame
    /// (`--features virtual-shadows`).
    #[cfg(feature = "virtual-shadows")]
    #[inline]
    pub fn virtual_shadow_stats(&self) -> crate::VirtualShadowStats {
        self.renderer.virtual_shadow_stats()
    }

    /// Returns `true` while temporal anti-aliasing ([`crate::TaaConfig`]) has not yet converged
    /// on this viewport, so the host should draw another frame before resting. A viewport whose
    /// TAA was enabled but has not drawn with it yet is settling too.
    pub fn taa_settling(&self) -> bool {
        #[cfg(feature = "xr")]
        if let Some(stereo) = &self.stereo_state {
            return stereo
                .composers
                .as_ref()
                .is_some_and(crate::StereoComposer::taa_settling);
        }
        self.post_config
            .is_some_and(|config| config.temporal_active())
            && self
                .composer
                .as_ref()
                .is_none_or(|c| !c.config().temporal_active() || c.taa_settling())
    }

    /// Drops the history of temporal anti-aliasing and of every other effect that accumulates over
    /// frames ([`EffectComposer::reset_taa_history`]), so the next frame starts from scratch. Call
    /// it when the content switches to an unrelated scene that the automatic
    /// camera-cut check cannot see, such as a scene switch under a camera that did not move.
    pub fn reset_taa_history(&mut self) {
        if let Some(composer) = &mut self.composer {
            composer.reset_taa_history();
        }
        #[cfg(feature = "xr")]
        if let Some(stereo) = &mut self.stereo_state
            && let Some(composers) = &mut stereo.composers
        {
            composers.reset_taa_history();
        }
    }

    /// [`EffectComposer::note_taa_content_changed`]: the next frame differs from the last in a
    /// way the renderer cannot see, such as what custom draws draw.
    pub fn note_taa_content_changed(&mut self) {
        if let Some(composer) = &mut self.composer {
            composer.note_taa_content_changed();
        }
    }

    /// Enables, updates, or disables (`None`) HDR post-processing ([`EffectComposer`]: SSAO, Bloom,
    /// ACES/AgX/Reinhard Tone Mapping, Exposure, and FXAA) on this viewport.
    pub fn set_post_processing(&mut self, config: Option<PostProcessConfig>) {
        self.post_config = config;
        match self.active_post_config() {
            Some(cfg) => {
                if let Some(comp) = &mut self.composer {
                    let want_compact = cfg.hdr_compact && self.hdr_compact_supported;
                    let is_compact = comp.hdr_format() == wgpu::TextureFormat::Rg11b10Ufloat;
                    if want_compact != is_compact {
                        self.drop_composer();
                    } else {
                        comp.set_config(cfg);
                    }
                }
            }
            None => {
                // Release unused HDR MSAA/SSAO/Bloom targets immediately when PostFX is disabled
                // or is a no-op (all stages off, ToneMapping::None, exposure 1.0).
                self.drop_composer();
            }
        }
    }

    /// Renders the scene at `scale` times the target size while temporal anti-aliasing upscales
    /// ([`crate::TaaConfig::upscale`]): the target stays at the size passed to
    /// [`Self::encode_frame`] and TAA reconstructs it, so [`Self::blit`] copies it unscaled.
    /// Without upscaling the scene renders at the target size. See
    /// [`EffectComposer::set_render_scale`].
    pub fn set_render_scale(&mut self, scale: f32) {
        self.render_scale = sanitize_render_scale(scale);
    }

    /// Active [`PostProcessConfig`] if HDR post-processing is enabled.
    #[inline]
    pub fn post_processing(&self) -> Option<&PostProcessConfig> {
        self.post_config.as_ref()
    }

    /// Mutable access to the active [`PostProcessConfig`] if HDR post-processing is enabled.
    #[inline]
    pub fn post_processing_mut(&mut self) -> Option<&mut PostProcessConfig> {
        self.post_config.as_mut()
    }

    /// Read-only access to the underlying [`Renderer`].
    #[inline]
    pub fn renderer(&self) -> &Renderer {
        &self.renderer
    }

    /// Mutable access to the underlying [`Renderer`].
    pub fn renderer_mut(&mut self) -> &mut Renderer {
        &mut self.renderer
    }

    /// Incrementally pre-warms textures, geometry batches, and pipelines (including active
    /// [`EffectComposer`] post-processing and atmosphere pipelines) for `scene` on this viewport
    /// within `budget` (see [`Renderer::warm_scene`] and [`EffectComposer::warm_pipelines`]).
    pub fn warm_scene(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        budget: WarmBudget,
    ) -> WarmProgress {
        // The formats and the kind of output that the next frame draws with: `active_post_config`
        // may have changed since the last one.
        let formats = self.active_scene_formats();
        self.renderer.ensure_formats(device, formats);
        let output = self.renderer.hdr_output;
        self.renderer.hdr_output |= self.active_post_config().is_some();
        let mut progress = self.renderer.warm_scene(device, queue, scene, budget);
        self.renderer.hdr_output = output;
        if let Some(cfg) = self.active_post_config() {
            let remaining_budget = budget
                .max_pipelines
                .saturating_sub(progress.compiled_pipelines);
            let cache = self.renderer.pipeline_cache().as_wgpu();
            let composer = self.composer.get_or_insert_with(|| {
                let mut c = EffectComposer::with_config_and_cache(
                    device,
                    1,
                    1,
                    self.formats.samples,
                    cfg,
                    cache,
                );
                c.release_targets();
                c.set_render_passes(std::mem::take(&mut self.render_passes));
                c
            });
            self.renderer.feed_color_hook(composer, scene);
            let (compiled, remaining) = composer.warm_pipelines_with_remaining(
                device,
                self.formats.color,
                self.formats.depth,
                self.formats.samples,
                &cfg,
                remaining_budget,
            );
            progress.compiled_pipelines += compiled;
            progress.remaining += remaining;
            progress.complete = progress.remaining == 0;
        }
        progress
    }

    /// Pre-compiles post-processing pipelines for an explicit [`PostProcessConfig`] (for example
    /// an upcoming scene's shafts/SSR/bokeh or a goggles cinematic-aberration look) without
    /// changing this viewport's active post-processing configuration.
    ///
    /// Returns `(compiled, remaining)` pipeline groups.
    pub fn warm_post_processing(
        &mut self,
        device: &wgpu::Device,
        cfg: &PostProcessConfig,
        max_pipelines: usize,
    ) -> (usize, usize) {
        if cfg.is_noop() {
            return (0, 0);
        }
        let cache = self.renderer.pipeline_cache().as_wgpu();
        let composer = self.composer.get_or_insert_with(|| {
            let mut c = EffectComposer::with_config_and_cache(
                device,
                1,
                1,
                self.formats.samples,
                *cfg,
                cache,
            );
            c.release_targets();
            c.set_render_passes(std::mem::take(&mut self.render_passes));
            c
        });
        composer.warm_pipelines_with_remaining(
            device,
            self.formats.color,
            self.formats.depth,
            self.formats.samples,
            cfg,
            max_pipelines,
        )
    }

    /// Active 2D texture residency budget of this viewport's [`Renderer`].
    #[inline]
    pub fn texture_budget(&self) -> TextureBudget {
        self.renderer.texture_budget()
    }

    /// Sets the 2D texture residency budget of this viewport's [`Renderer`] (see
    /// [`Renderer::set_texture_budget`]).
    pub fn set_texture_budget(&mut self, budget: TextureBudget) {
        self.renderer.set_texture_budget(budget);
    }

    /// Active demand-driven 2D texture mip-streaming and VRAM residency budget configuration of
    /// this viewport's [`Renderer`].
    #[inline]
    pub fn texture_streaming(&self) -> TextureStreamingConfig {
        self.renderer.texture_streaming()
    }

    /// Configures demand-driven 2D texture mip streaming and VRAM residency budgeting on this
    /// viewport's [`Renderer`] (see [`Renderer::set_texture_streaming`]).
    pub fn set_texture_streaming(&mut self, config: TextureStreamingConfig) {
        self.renderer.set_texture_streaming(config);
    }

    /// Per-frame 2D texture residency and mip-streaming telemetry recorded during the most
    /// recently encoded frame.
    #[inline]
    pub fn texture_streaming_stats(&self) -> TextureStreamingStats {
        self.renderer.texture_streaming_stats()
    }

    /// Currently allocated [`OffscreenTarget`], if screen-sized offscreen targets are resident.
    pub fn target(&self) -> Option<&OffscreenTarget> {
        self.surface.as_ref().map(|(t, _)| t)
    }

    /// Returns `true` when screen-sized offscreen render targets are currently resident (i.e. at
    /// least one frame has been encoded since creation or the last [`Self::release_targets`]).
    #[inline]
    pub fn has_targets(&self) -> bool {
        self.surface.is_some()
    }

    /// Releases screen-sized offscreen color, MSAA, depth, and post-processing target textures
    /// while keeping all compiled [`Renderer`], [`BlitPass`], and [`EffectComposer`] GPU
    /// pipelines warm for zero-stall re-entry on the next [`Self::encode_frame`].
    pub fn release_targets(&mut self) {
        self.surface = None;
        #[cfg(feature = "xr")]
        {
            self.stereo_state = None;
        }
        if let Some(composer) = &mut self.composer {
            composer.release_targets();
        }
        self.renderer.release_transient_targets();
    }

    /// Ensures a [`BlitPass`] pipeline is compiled for `destination_format` so subsequent
    /// [`Self::blit`] calls into surfaces or offscreen UI layers of that format never drop.
    pub fn prepare_blit(&mut self, device: &wgpu::Device, destination_format: wgpu::TextureFormat) {
        self.blit.prepare(device, destination_format);
    }

    /// Ensures the offscreen target is `(width, height)` (clamped to `>= 1`) in the optimal mode
    /// for [`Self::post_processing`] — a lightweight `1×` color-only surface when HDR
    /// post-processing is active (avoiding redundant outer `4×` MSAA color + depth buffers) or a
    /// full MSAA + depth [`OffscreenTarget`] when rendering directly without post-processing.
    pub fn ensure_target(
        &mut self,
        device: &wgpu::Device,
        width: u32,
        height: u32,
    ) -> &OffscreenTarget {
        let (w, h) = (width.max(1), height.max(1));
        let color_only = self.active_post_config().is_some();
        match &mut self.surface {
            Some((target, source)) => {
                let reallocated = if color_only {
                    target.ensure_color_only(device, w, h, self.formats.color)
                } else {
                    target.ensure_full(device, w, h, self.formats)
                };
                if reallocated {
                    *source = self.blit.bind(device, target.resolve_view());
                }
            }
            None => {
                let target = if color_only {
                    OffscreenTarget::new_color_only(device, w, h, self.formats.color)
                } else {
                    OffscreenTarget::new(device, w, h, self.formats)
                };
                let source = self.blit.bind(device, target.resolve_view());
                self.surface = Some((target, source));
            }
        }
        match &self.surface {
            Some((target, _)) => target,
            None => unreachable!(),
        }
    }

    /// Resizes the offscreen target if needed, prepares the [`BlitPass`] for `destination_format`,
    /// and records the 3D shadow + scene passes (plus HDR [`EffectComposer`] post-processing when
    /// [`Self::post_processing`] is `Some`) directly onto `encoder`.
    pub fn encode_frame(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        scene: &Scene,
        camera: &Camera,
        width: u32,
        height: u32,
        destination_format: wgpu::TextureFormat,
    ) {
        self.encode_frame_with_custom_draws(
            device,
            queue,
            encoder,
            scene,
            camera,
            (width, height),
            destination_format,
            |_, _| {},
        );
    }

    /// Like [`Self::encode_frame`], invoking `custom_draws(renderer, &mut pass)` inside the active
    /// 3D scene render pass (inside `EffectComposer::hdr_target()` when HDR post-processing is
    /// active, so custom draws participate in HDR Bloom, ToneMapping, FXAA, and [`Self::stats`]).
    pub fn encode_frame_with_custom_draws(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        scene: &Scene,
        camera: &Camera,
        size: (u32, u32),
        destination_format: wgpu::TextureFormat,
        custom_draws: impl FnOnce(&mut Renderer, &mut wgpu::RenderPass<'_>),
    ) {
        self.encode_frame_with_reactive_draws(
            device,
            queue,
            encoder,
            scene,
            camera,
            size,
            destination_format,
            custom_draws,
            |_, _| false,
        );
    }

    /// Like [`Self::encode_frame_with_custom_draws`], marking what custom draws move in TAA's
    /// reactive mask while TAA is enabled
    /// ([`Renderer::encode_with_composer_and_reactive_draws`]).
    #[expect(
        clippy::too_many_arguments,
        reason = "explicit wgpu device/queue/encoder/scene/camera/size/format + two draw closures"
    )]
    pub fn encode_frame_with_reactive_draws(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        scene: &Scene,
        camera: &Camera,
        size: (u32, u32),
        destination_format: wgpu::TextureFormat,
        custom_draws: impl FnOnce(&mut Renderer, &mut wgpu::RenderPass<'_>),
        reactive_draws: impl FnOnce(&mut Renderer, &mut wgpu::RenderPass<'_>) -> bool,
    ) {
        #[cfg(feature = "xr")]
        {
            self.stereo_state = None;
        }
        if crate::perf_trace::gpu_timings_env_enabled() && !self.renderer.gpu_timings_enabled() {
            self.renderer.set_detailed_gpu_timings(queue, true);
            self.renderer.set_gpu_timings(queue, true);
        }
        crate::perf_trace::begin_capture();
        let (w, h) = (size.0.max(1), size.1.max(1));
        self.ensure_target(device, w, h);
        self.blit.prepare(device, destination_format);
        let Some((target, _)) = &self.surface else {
            let frame = self.renderer.frame;
            crate::perf_trace::finish_capture(frame, &mut self.renderer.frame_trace);
            return;
        };
        if let Some(cfg) = self.active_post_config() {
            let composer = prepared_composer(
                &mut self.composer,
                &mut self.render_passes,
                device,
                cfg,
                self.formats.samples,
                self.render_scale,
                (w, h),
                self.renderer.pipeline_cache().as_wgpu(),
            );
            self.renderer.encode_with_composer_and_reactive_draws(
                composer,
                device,
                queue,
                encoder,
                scene,
                camera,
                target,
                custom_draws,
                reactive_draws,
            );
        } else {
            self.renderer.begin_timed_frame(encoder, None);
            self.renderer.encode_into_with_custom_draws_inner(
                device,
                queue,
                encoder,
                scene,
                camera,
                target,
                |_| false,
                custom_draws,
            );
            self.renderer
                .staging_belt
                .finish_and_recall_on_submit(encoder);
            self.renderer.end_timed_frame();
        }
        let frame = self.renderer.frame;
        crate::perf_trace::finish_capture(frame, &mut self.renderer.frame_trace);
        if crate::perf_trace::gpu_timings_env_enabled()
            && frame.is_multiple_of(30)
            && let Some(timings) = self.renderer.gpu_timings()
        {
            crate::perf_trace::log_gpu_timings(frame, &self.renderer.stats(), timings);
        }
    }

    /// Returns `camera` with the sub-pixel jitter the scene is drawn with this frame while its
    /// post-processing has TAA on ([`EffectComposer::taa_jittered_camera`]), or `camera`
    /// unchanged otherwise. Call it before [`Self::encode_frame_with_reactive_draws`] (or
    /// another `encode_frame*`) with the same `camera` and `size`, and give the result to custom
    /// draws so they land where the scene does, which matters while TAA upscales
    /// ([`crate::TaaConfig::upscale`]). It sizes the composer for `size` first, so it is right on
    /// a frame that resizes.
    pub fn taa_jittered_camera(
        &mut self,
        device: &wgpu::Device,
        camera: &Camera,
        size: (u32, u32),
    ) -> Camera {
        let Some(cfg) = self.post_config.filter(PostProcessConfig::temporal_active) else {
            return *camera;
        };
        let size = (size.0.max(1), size.1.max(1));
        prepared_composer(
            &mut self.composer,
            &mut self.render_passes,
            device,
            cfg,
            self.formats.samples,
            self.render_scale,
            size,
            self.renderer.pipeline_cache().as_wgpu(),
        )
        .taa_jittered_camera(camera)
    }

    /// Composites the most recently encoded 3D frame into `rect = [x, y, w, h]` (physical pixels,
    /// top-left origin) of `pass` (`surface_size = [width, height]` physical pixels).
    ///
    /// Pass `encode_srgb = false` when `destination_format` is an `*Srgb` surface (hardware sRGB
    /// write) and `true` when writing linear floats into a non-sRGB surface that expects manual
    /// sRGB encoding (for example `site.srgb_blend` in Rune).
    pub fn blit(
        &self,
        queue: &wgpu::Queue,
        pass: &mut wgpu::RenderPass<'_>,
        rect: [f32; 4],
        surface_size: [f32; 2],
        destination_format: wgpu::TextureFormat,
        encode_srgb: bool,
    ) -> bool {
        let Some((_, source)) = &self.surface else {
            return false;
        };
        self.blit.draw(
            queue,
            pass,
            source,
            rect,
            surface_size,
            destination_format,
            encode_srgb,
        )
    }
}

/// `composer`, created if missing, set up for a frame with `cfg` whose output is `size`: the
/// same setup [`EmbeddedViewport`]'s encode and jitter query run, so both see the same sizes.
fn prepared_composer<'c>(
    composer: &'c mut Option<EffectComposer>,
    render_passes: &mut RenderPasses,
    device: &wgpu::Device,
    cfg: PostProcessConfig,
    samples: u32,
    render_scale: f32,
    size: (u32, u32),
    cache: Option<&wgpu::PipelineCache>,
) -> &'c mut EffectComposer {
    let (w, h) = size;
    let composer = match composer {
        Some(comp) => {
            comp.set_samples(device, samples);
            comp.set_config(cfg);
            comp
        }
        None => {
            // Created at the size the scene will render at, so an upscaling composer does not
            // first allocate full-size targets it drops at once. When TSR is enabled, `with_config`
            // derives the internal size directly from `(w, h)` and `cfg.tsr`.
            let (cw, ch) = if cfg.tsr.enabled {
                (w, h)
            } else if cfg.upscales() {
                (
                    scaled_extent(w, render_scale),
                    scaled_extent(h, render_scale),
                )
            } else {
                (w, h)
            };
            let _trace = crate::perf_trace::scope(
                crate::perf_trace::TraceCategory::TargetAlloc,
                "effect-composer-init",
            );
            let mut new =
                EffectComposer::with_config_and_cache(device, cw, ch, samples, cfg, cache);
            new.set_render_passes(std::mem::take(render_passes));
            composer.insert(new)
        }
    };
    composer.set_render_scale(render_scale);
    composer.ensure_output_size(device, w, h);
    composer
}

mod pool;

pub use pool::ViewportPool;

#[cfg(test)]
mod tests {
    use relic_core::glam::Vec3;
    use relic_core::{PerspectiveCamera, Scene, SphereGeometry, StandardMaterial};

    use super::*;
    use crate::GpuContext;

    #[test]
    fn embedded_viewport_skips_redundant_msaa_and_depth_when_postfx_is_active() {
        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let (w, h) = (128_u32, 96_u32);
        let mut scene = Scene::new().with_background(0x000000);
        scene.upsert_mesh(
            "orb",
            SphereGeometry::new(0.8, 24),
            StandardMaterial::emissive_hex(0xffcb52, 2.0),
        );
        let cam = PerspectiveCamera::new(0.7, w as f32 / h as f32, 0.1, 50.0)
            .look_at(Vec3::new(0.0, 0.0, 3.0), Vec3::ZERO)
            .into_camera();

        // 1. With PostFX enabled, outer target is 1x color-only (no 4x MSAA color or 4x depth!).
        let mut vp = EmbeddedViewport::new(&gpu.device);
        vp.set_post_processing(Some(PostProcessConfig::default()));
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        vp.encode_frame(
            &gpu.device,
            &gpu.queue,
            &mut enc,
            &scene,
            &cam,
            w,
            h,
            vp.formats().color,
        );
        gpu.queue.submit([enc.finish()]);

        let post_target = vp.target().expect("allocated postfx output target");
        assert!(
            !post_target.has_msaa(),
            "PostFX outer target must not allocate 4x MSAA"
        );
        assert!(
            !post_target.has_depth(),
            "PostFX outer target must not allocate 4x depth"
        );
        assert_eq!(post_target.samples(), 1);
        assert!(post_target.depth_view().is_none());
        let color_only_bytes = post_target.estimated_gpu_bytes();
        assert_eq!(color_only_bytes, u64::from(w) * u64::from(h) * 4);
        let rgba = post_target
            .read_rgba(&gpu.device, &gpu.queue)
            .expect("readback color-only target");
        let center_idx = ((h / 2) * w + (w / 2)) as usize * 4;
        assert!(rgba[center_idx] > 100, "center orb pixel should be bright");

        // 2. Disabling PostFX lazily upgrades outer target to full 4x MSAA + 4x depth.
        vp.set_post_processing(None);
        let mut enc2 = gpu.device.create_command_encoder(&Default::default());
        vp.encode_frame(
            &gpu.device,
            &gpu.queue,
            &mut enc2,
            &scene,
            &cam,
            w,
            h,
            vp.formats().color,
        );
        gpu.queue.submit([enc2.finish()]);

        let direct_target = vp.target().expect("allocated direct target");
        assert!(direct_target.has_msaa());
        assert!(direct_target.has_depth());
        assert_eq!(direct_target.samples(), 4);
        let full_bytes = direct_target.estimated_gpu_bytes();
        assert_eq!(full_bytes, color_only_bytes * 9);

        // 3. Re-enabling PostFX downgrades outer target back to lightweight 1x color-only.
        vp.set_post_processing(Some(PostProcessConfig::default()));
        let shrunk = vp.ensure_target(&gpu.device, w, h);
        assert!(!shrunk.has_msaa());
        assert!(!shrunk.has_depth());
        assert_eq!(shrunk.estimated_gpu_bytes(), color_only_bytes);
    }

    #[test]
    fn lazy_targets_pipelines_and_hdr_initial_viewport_avoid_unnecessary_gpu_work() {
        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let (w, h) = (96_u32, 64_u32);
        let cam = PerspectiveCamera::new(0.7, w as f32 / h as f32, 0.1, 50.0)
            .look_at(Vec3::new(0.0, 0.0, 4.0), Vec3::ZERO)
            .into_camera();

        // ViewportPool creates PostFX-enabled viewports directly in HDR Rgba16Float format
        // so Frame 1 incurs zero Renderer pipeline discard/recompilation.
        let mut pool = ViewportPool::new();
        {
            let vp = pool.viewport_mut(&gpu.device, 1);
            assert_eq!(
                vp.renderer().formats().color,
                wgpu::TextureFormat::Rgba16Float
            );
            assert!(!vp.renderer().has_shadow_atlas());
            assert!(!vp.renderer().has_transmission_grab());
            assert_eq!(vp.renderer().compiled_skinned_pipeline_count(), 0);
            assert_eq!(vp.renderer().compiled_vat_pipeline_count(), 0);
        }

        // Plain opaque scene without shadows/transmission/skinning/VAT leaves lazy targets &
        // specialized pipelines completely unallocated.
        let mut plain_scene = Scene::new().with_background(0x10141c);
        plain_scene.upsert_mesh(
            "cube",
            relic_core::BoxGeometry::cube(1.0),
            StandardMaterial::from_hex(0x4488ff),
        );
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        pool.begin_frame();
        pool.encode_slot(
            1,
            &gpu.device,
            &gpu.queue,
            &mut enc,
            &plain_scene,
            &cam,
            (w, h),
            pool.formats().color,
        );
        gpu.queue.submit([enc.finish()]);
        {
            let r = pool.viewport(1).expect("slot 1").renderer();
            assert!(!r.has_shadow_atlas());
            assert!(!r.has_transmission_grab());
            assert_eq!(r.compiled_skinned_pipeline_count(), 0);
            assert_eq!(r.compiled_vat_pipeline_count(), 0);
        }

        // Adding a shadow-casting directional light + transmissive orb lazily allocates both,
        // and release_transient_targets() frees them immediately.
        let mut sun = relic_core::DirectionalLight::new(Vec3::new(-1.0, -1.0, -1.0), 2.0);
        sun.cast_shadow = true;
        plain_scene.add_directional_light(sun);
        plain_scene.upsert_mesh(
            "lens",
            SphereGeometry::new(0.4, 16),
            StandardMaterial::from_hex(0xffffff).with_transmission(0.95, 1.5),
        );
        let mut enc2 = gpu.device.create_command_encoder(&Default::default());
        pool.begin_frame();
        pool.encode_slot(
            1,
            &gpu.device,
            &gpu.queue,
            &mut enc2,
            &plain_scene,
            &cam,
            (w, h),
            pool.formats().color,
        );
        gpu.queue.submit([enc2.finish()]);
        {
            let vp = pool.viewport_mut(&gpu.device, 1);
            assert!(vp.has_targets());
            assert!(vp.renderer().has_shadow_atlas());
            assert!(vp.renderer().has_transmission_grab());
            assert!(
                vp.composer
                    .as_ref()
                    .is_some_and(EffectComposer::has_active_targets)
            );
            vp.release_targets();
            assert!(!vp.has_targets());
            assert!(!vp.renderer().has_shadow_atlas());
            assert!(!vp.renderer().has_transmission_grab());
            let comp = vp.composer.as_ref().expect("warm composer retained");
            assert!(!comp.has_active_targets());
            assert_eq!((comp.width(), comp.height()), (1, 1));
            assert_eq!(comp.estimated_post_attachment_bytes(), 0);
        }

        // Re-encoding after warm target release reallocates targets and restores active status.
        let mut enc3 = gpu.device.create_command_encoder(&Default::default());
        pool.begin_frame();
        pool.encode_slot(
            1,
            &gpu.device,
            &gpu.queue,
            &mut enc3,
            &plain_scene,
            &cam,
            (w, h),
            pool.formats().color,
        );
        gpu.queue.submit([enc3.finish()]);
        {
            let vp = pool.viewport(1).expect("slot 1");
            assert!(vp.has_targets());
            assert!(vp.renderer().has_shadow_atlas());
            assert!(vp.renderer().has_transmission_grab());
            let comp = vp.composer.as_ref().expect("composer active again");
            assert!(comp.has_active_targets());
            assert_eq!((comp.width(), comp.height()), (w, h));
        }
    }

    #[test]
    fn render_scale_shrinks_slot_targets_and_changing_samples_rebuilds_slots() {
        let mut pool = ViewportPool::new();
        assert_eq!(pool.render_scale(), 1.0);
        assert_eq!(pool.render_size((640, 360)), (640, 360));
        pool.set_render_scale(0.5);
        assert_eq!(pool.render_size((640, 361)), (320, 181));
        assert_eq!(pool.render_size((1, 1)), (1, 1), "a target is never empty");
        pool.set_render_scale(0.0);
        assert_eq!(pool.render_scale(), ViewportPool::MIN_RENDER_SCALE);
        pool.set_render_scale(4.0);
        assert_eq!(
            pool.render_scale(),
            1.0,
            "it never renders above the laid-out size"
        );
        pool.set_render_scale(f32::NAN);
        assert_eq!(pool.render_scale(), 1.0);

        assert!(!pool.set_samples(4), "4x is the default");
        assert!(!pool.set_samples(8), "anything above means 4x");
        assert!(pool.set_samples(2), "anything below means none");
        assert_eq!(pool.formats().samples, 1);

        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let mut scene = Scene::new().with_background(0x000000);
        scene.upsert_mesh(
            "orb",
            SphereGeometry::new(0.8, 24),
            StandardMaterial::emissive_hex(0xffcb52, 2.0),
        );
        let cam = PerspectiveCamera::new(0.7, 16.0 / 9.0, 0.1, 50.0)
            .look_at(Vec3::new(0.0, 0.0, 3.0), Vec3::ZERO)
            .into_camera();
        let encode = |pool: &mut ViewportPool| {
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            pool.begin_frame();
            pool.encode_slot(
                7,
                &gpu.device,
                &gpu.queue,
                &mut enc,
                &scene,
                &cam,
                (160, 90),
                wgpu::TextureFormat::Rgba8UnormSrgb,
            );
            gpu.queue.submit([enc.finish()]);
            let target = pool.viewport(7).and_then(EmbeddedViewport::target);
            target.map(|t| (t.width(), t.height()))
        };

        pool.set_render_scale(0.5);
        assert_eq!(encode(&mut pool), Some((80, 45)));
        let rgba = pool
            .viewport(7)
            .and_then(EmbeddedViewport::target)
            .and_then(|t| t.read_rgba(&gpu.device, &gpu.queue).ok())
            .expect("readback of the half-size target");
        assert!(
            rgba[(22 * 80 + 40) * 4] > 100,
            "the orb still fills the centre"
        );
        pool.set_render_scale(1.0);
        assert_eq!(encode(&mut pool), Some((160, 90)));

        assert!(pool.set_samples(4));
        assert!(!pool.has_slot(7), "a new sample count drops the slot");
        assert_eq!(
            encode(&mut pool),
            Some((160, 90)),
            "and the next encode rebuilds it"
        );
        assert_eq!(pool.viewport(7).map(|v| v.formats().samples), Some(4));
    }
}
