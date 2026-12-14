//! Turnkey offscreen 3D viewport ([`EmbeddedViewport`]) and multi-slot HiDPI pool
//! ([`ViewportPool`]) for UI compositors and windowed swapchains.

use std::collections::HashMap;

use relic_core::{Camera, Scene};

use crate::blit::{BlitPass, BlitSource};
use crate::context::{DEPTH_FORMAT, TargetFormats};
use crate::post::{EffectComposer, PostProcessConfig};
use crate::target::OffscreenTarget;

use super::{RenderStats, Renderer};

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
    renderer: Renderer,
    blit: BlitPass,
    post_config: Option<PostProcessConfig>,
    composer: Option<EffectComposer>,
    surface: Option<(OffscreenTarget, BlitSource)>,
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
        let initial_scene_formats = if post_config.is_some() {
            TargetFormats {
                color: wgpu::TextureFormat::Rgba16Float,
                depth: DEPTH_FORMAT,
                samples: formats.samples.clamp(1, 4),
            }
        } else {
            formats
        };
        Self {
            formats,
            renderer: Renderer::new(device, initial_scene_formats),
            blit: BlitPass::new(device),
            post_config,
            composer: None,
            surface: None,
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
        if self.post_config.is_some() {
            TargetFormats {
                color: wgpu::TextureFormat::Rgba16Float,
                depth: DEPTH_FORMAT,
                samples: self.formats.samples.clamp(1, 4),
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

    /// Returns `true` while temporal anti-aliasing ([`crate::TaaConfig`]) has not yet converged
    /// on this viewport, so the host should draw another frame before resting. A viewport whose
    /// TAA was enabled but has not drawn with it yet is settling too.
    pub fn taa_settling(&self) -> bool {
        self.post_config.is_some_and(|config| config.taa.enabled)
            && self
                .composer
                .as_ref()
                .is_none_or(|c| !c.config().taa.enabled || c.taa_settling())
    }

    /// Drops the temporal anti-aliasing history, so the next frame starts accumulating from
    /// scratch. Call it when the content switches to an unrelated scene that the automatic
    /// camera-cut check cannot see, such as a scene switch under a camera that did not move.
    pub fn reset_taa_history(&mut self) {
        if let Some(composer) = &mut self.composer {
            composer.reset_taa_history();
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
        match config {
            Some(cfg) => {
                if let Some(comp) = &mut self.composer {
                    comp.set_config(cfg);
                }
            }
            None => {
                // Release unused HDR MSAA/SSAO/Bloom targets immediately when PostFX is disabled.
                self.composer = None;
            }
        }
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
        let color_only = self.post_config.is_some();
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
        let (w, h) = (size.0.max(1), size.1.max(1));
        self.ensure_target(device, w, h);
        self.blit.prepare(device, destination_format);
        let Some((target, _)) = &self.surface else {
            return;
        };
        if let Some(cfg) = self.post_config {
            let samples = self.formats.samples;
            let composer = match &mut self.composer {
                Some(comp) => {
                    comp.set_samples(device, samples);
                    comp.ensure_size(device, w, h);
                    comp.set_config(cfg);
                    comp
                }
                None => self
                    .composer
                    .insert(EffectComposer::with_config(device, w, h, samples, cfg)),
            };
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
        }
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

#[derive(Debug)]
struct ViewportSlotEntry {
    viewport: EmbeddedViewport,
    last_used_frame: u64,
    rendered_in_current_frame: bool,
}

/// Multi-slot [`EmbeddedViewport`] manager for UI compositors (such as Rune) hosting multiple 3D
/// viewports (`slot: u32`) inside a single window (e.g. main 3D editor + material preview card +
/// minimap).
///
/// [`ViewportPool`] can be constructed before a [`wgpu::Device`] exists: per-slot GPU targets,
/// renderers, and HDR [`EffectComposer`]s are created lazily on first [`Self::encode_slot`] or
/// [`Self::viewport_mut`] call, inherit a default-on [`PostProcessConfig`] (overridable per slot),
/// evict idle slots automatically via [`Self::begin_frame`] + [`Self::evict_unused`], aggregate
/// [`RenderStats`] across active slots, and drop cleanly on [`Self::release_gpu`].
#[derive(Debug)]
pub struct ViewportPool {
    formats: TargetFormats,
    default_post_config: Option<PostProcessConfig>,
    slot_post_overrides: HashMap<u32, Option<PostProcessConfig>>,
    slots: HashMap<u32, ViewportSlotEntry>,
    render_scale: f32,
    frame: u64,
}

impl Default for ViewportPool {
    fn default() -> Self {
        Self::new()
    }
}

impl ViewportPool {
    /// Creates an empty viewport pool using [`TargetFormats::default`] and default-enabled HDR
    /// post-processing (`Some(PostProcessConfig::default())`).
    pub fn new() -> Self {
        Self::with_formats(TargetFormats::default())
    }

    /// Creates an empty viewport pool with explicit offscreen [`TargetFormats`] and default-enabled
    /// HDR post-processing (`Some(PostProcessConfig::default())`).
    pub fn with_formats(formats: TargetFormats) -> Self {
        Self {
            formats,
            default_post_config: Some(PostProcessConfig::default()),
            slot_post_overrides: HashMap::new(),
            slots: HashMap::new(),
            render_scale: 1.0,
            frame: 0,
        }
    }

    /// Smallest [`Self::render_scale`]: a quarter of the laid-out size on each axis.
    pub const MIN_RENDER_SCALE: f32 = 0.25;

    /// Fraction of each slot's laid-out pixel size that its 3D passes render at (`1.0` by
    /// default).
    #[inline]
    pub fn render_scale(&self) -> f32 {
        self.render_scale
    }

    /// Renders every slot at `scale` times its laid-out pixel size on each axis, clamped to
    /// [`Self::MIN_RENDER_SCALE`]`..=1.0` (a non-finite `scale` means `1.0`).
    ///
    /// [`Self::blit_slot`] still fills the slot's whole rectangle, filtering the smaller image
    /// up, so a host trades sharpness for fill rate on a high-density display or a weak GPU.
    /// Slot targets are reallocated at the new size on the next encode.
    pub fn set_render_scale(&mut self, scale: f32) {
        self.render_scale = if scale.is_finite() {
            scale.clamp(Self::MIN_RENDER_SCALE, 1.0)
        } else {
            1.0
        };
    }

    /// The pixel size a slot laid out at `pixel_size` renders at under [`Self::render_scale`]:
    /// the size of the targets that custom draws in the slot's scene pass write to.
    pub fn render_size(&self, pixel_size: (u32, u32)) -> (u32, u32) {
        let scaled = |v: u32| ((v.max(1) as f32 * self.render_scale).round() as u32).max(1);
        (scaled(pixel_size.0), scaled(pixel_size.1))
    }

    /// Switches every slot to `samples` MSAA samples (`4` and above mean 4×, anything lower
    /// means none). Returns whether the sample count changed.
    ///
    /// A change drops every slot, so each one compiles its pipelines and uploads its scene
    /// again on its next encode: call this for a settings change, not per frame.
    pub fn set_samples(&mut self, samples: u32) -> bool {
        let samples = if samples >= 4 { 4 } else { 1 };
        if self.formats.samples == samples {
            return false;
        }
        self.formats.samples = samples;
        self.slots.clear();
        true
    }

    /// Offscreen [`TargetFormats`] used for newly created viewport slots.
    #[inline]
    pub fn formats(&self) -> TargetFormats {
        self.formats
    }

    /// Default [`PostProcessConfig`] inherited by slots without a per-slot override.
    #[inline]
    pub fn default_post_processing(&self) -> Option<&PostProcessConfig> {
        self.default_post_config.as_ref()
    }

    /// Sets or disables (`None`) the default HDR [`PostProcessConfig`] inherited by all slots that
    /// do not have an explicit [`Self::set_slot_post_processing`] override.
    pub fn set_default_post_processing(&mut self, config: Option<PostProcessConfig>) {
        self.default_post_config = config;
        for (&slot_id, entry) in &mut self.slots {
            if !self.slot_post_overrides.contains_key(&slot_id) {
                entry.viewport.set_post_processing(config);
            }
        }
    }

    /// Overrides HDR post-processing for `slot` (`Some(cfg)` to enable/customize, or `None` to
    /// disable post-processing on `slot` even when [`Self::default_post_processing`] is `Some`).
    pub fn set_slot_post_processing(&mut self, slot: u32, config: Option<PostProcessConfig>) {
        self.slot_post_overrides.insert(slot, config);
        if let Some(entry) = self.slots.get_mut(&slot) {
            entry.viewport.set_post_processing(config);
        }
    }

    /// Removes any per-slot post-processing override on `slot`, reverting it to
    /// [`Self::default_post_processing`].
    pub fn clear_slot_post_processing_override(&mut self, slot: u32) {
        self.slot_post_overrides.remove(&slot);
        let fallback = self.default_post_config;
        if let Some(entry) = self.slots.get_mut(&slot) {
            entry.viewport.set_post_processing(fallback);
        }
    }

    /// Effective [`PostProcessConfig`] currently configured for `slot`.
    #[inline]
    pub fn slot_post_processing(&self, slot: u32) -> Option<PostProcessConfig> {
        self.slot_post_overrides
            .get(&slot)
            .copied()
            .unwrap_or(self.default_post_config)
    }

    /// Number of GPU-allocated viewport slots currently held in the pool (including idle slots
    /// whose screen-sized render targets were released via [`Self::evict_unused`] while keeping
    /// compiled pipelines warm).
    #[inline]
    pub fn slot_count(&self) -> usize {
        self.slots.len()
    }

    /// Number of viewport slots currently holding resident screen-sized offscreen render targets.
    #[inline]
    pub fn active_target_count(&self) -> usize {
        self.slots
            .values()
            .filter(|entry| entry.viewport.has_targets())
            .count()
    }

    /// Returns `true` if `slot` currently holds an allocated [`EmbeddedViewport`].
    #[inline]
    pub fn has_slot(&self, slot: u32) -> bool {
        self.slots.contains_key(&slot)
    }

    /// Returns `true` if `slot` currently holds resident screen-sized offscreen render targets.
    #[inline]
    pub fn has_slot_targets(&self, slot: u32) -> bool {
        self.slots
            .get(&slot)
            .is_some_and(|entry| entry.viewport.has_targets())
    }

    /// Read-only access to `slot`'s [`EmbeddedViewport`], if already allocated on the GPU.
    #[inline]
    pub fn viewport(&self, slot: u32) -> Option<&EmbeddedViewport> {
        self.slots.get(&slot).map(|entry| &entry.viewport)
    }

    /// Returns mutable access to `slot`'s [`EmbeddedViewport`], creating it lazily on `device`
    /// with its effective [`PostProcessConfig`] if it does not exist yet.
    pub fn viewport_mut(&mut self, device: &wgpu::Device, slot: u32) -> &mut EmbeddedViewport {
        let formats = self.formats;
        let effective_post = self.slot_post_processing(slot);
        let frame = self.frame;
        let entry = self.slots.entry(slot).or_insert_with(|| {
            let viewport = EmbeddedViewport::with_formats_and_post(device, formats, effective_post);
            ViewportSlotEntry {
                viewport,
                last_used_frame: frame,
                rendered_in_current_frame: false,
            }
        });
        &mut entry.viewport
    }

    /// Advances the pool's frame counter and resets per-frame active markers before encoding slots
    /// for a new compositor frame.
    pub fn begin_frame(&mut self) {
        self.frame = self.frame.wrapping_add(1);
        for entry in self.slots.values_mut() {
            entry.rendered_in_current_frame = false;
        }
    }

    /// Releases screen-sized offscreen render targets on every viewport slot that has not been
    /// encoded within the last `max_idle_frames` frames (`frame - last_used_frame > max_idle_frames`),
    /// while keeping each slot's compiled [`Renderer`], [`BlitPass`], and [`EffectComposer`]
    /// pipelines warm for instant re-entry (use [`Self::release_gpu`] to drop slots completely).
    pub fn evict_unused(&mut self, max_idle_frames: u64) {
        let current_frame = self.frame;
        for entry in self.slots.values_mut() {
            if current_frame.saturating_sub(entry.last_used_frame) > max_idle_frames {
                entry.viewport.release_targets();
            }
        }
    }

    /// Lazily allocates/resizes `slot` to `pixel_size` (scaled by [`Self::render_scale`]) and
    /// encodes `scene` from `camera` (including shadows and configured HDR post-processing) onto
    /// `encoder`.
    pub fn encode_slot(
        &mut self,
        slot: u32,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        scene: &Scene,
        camera: &Camera,
        pixel_size: (u32, u32),
        destination_format: wgpu::TextureFormat,
    ) {
        self.encode_slot_with_custom_draws(
            slot,
            device,
            queue,
            encoder,
            scene,
            camera,
            pixel_size,
            destination_format,
            |_, _| {},
        );
    }

    /// Like [`Self::encode_slot`], invoking `custom_draws(renderer, &mut pass)` inside `slot`'s
    /// active 3D scene render pass before MSAA resolve / HDR post-processing.
    #[expect(
        clippy::too_many_arguments,
        reason = "slot + explicit wgpu device/queue/encoder/scene/camera/size/format + custom draw closure"
    )]
    pub fn encode_slot_with_custom_draws(
        &mut self,
        slot: u32,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        scene: &Scene,
        camera: &Camera,
        pixel_size: (u32, u32),
        destination_format: wgpu::TextureFormat,
        custom_draws: impl FnOnce(&mut Renderer, &mut wgpu::RenderPass<'_>),
    ) {
        self.encode_slot_with_reactive_draws(
            slot,
            device,
            queue,
            encoder,
            scene,
            camera,
            pixel_size,
            destination_format,
            custom_draws,
            |_, _| false,
        );
    }

    /// Like [`Self::encode_slot_with_custom_draws`], marking what custom draws move in TAA's
    /// reactive mask while TAA is enabled
    /// ([`Renderer::encode_with_composer_and_reactive_draws`]).
    #[expect(
        clippy::too_many_arguments,
        reason = "slot + explicit wgpu device/queue/encoder/scene/camera/size/format + two draw closures"
    )]
    pub fn encode_slot_with_reactive_draws(
        &mut self,
        slot: u32,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        scene: &Scene,
        camera: &Camera,
        pixel_size: (u32, u32),
        destination_format: wgpu::TextureFormat,
        custom_draws: impl FnOnce(&mut Renderer, &mut wgpu::RenderPass<'_>),
        reactive_draws: impl FnOnce(&mut Renderer, &mut wgpu::RenderPass<'_>) -> bool,
    ) {
        let frame = self.frame;
        let pixel_size = self.render_size(pixel_size);
        let _ = self.viewport_mut(device, slot);
        if let Some(entry) = self.slots.get_mut(&slot) {
            entry.last_used_frame = frame;
            entry.rendered_in_current_frame = true;
            entry.viewport.encode_frame_with_reactive_draws(
                device,
                queue,
                encoder,
                scene,
                camera,
                pixel_size,
                destination_format,
                custom_draws,
                reactive_draws,
            );
        }
    }

    /// Ensures `slot`'s [`BlitPass`] has a pipeline compiled for `destination_format` (for
    /// example a UI compositor's offscreen layer format in addition to the main swapchain format).
    pub fn prepare_slot_blit(
        &mut self,
        slot: u32,
        device: &wgpu::Device,
        destination_format: wgpu::TextureFormat,
    ) {
        self.viewport_mut(device, slot)
            .prepare_blit(device, destination_format);
    }

    /// Composites `slot`'s most recently encoded 3D texture into `rect = [x, y, w, h]` (physical
    /// pixels, top-left origin) of `pass` (`surface_size = [width, height]` physical pixels).
    ///
    /// Returns `false` if `slot` has not been encoded yet (or was evicted / released).
    pub fn blit_slot(
        &self,
        slot: u32,
        queue: &wgpu::Queue,
        pass: &mut wgpu::RenderPass<'_>,
        rect: [f32; 4],
        surface_size: [f32; 2],
        destination_format: wgpu::TextureFormat,
        encode_srgb: bool,
    ) -> bool {
        let Some(entry) = self.slots.get(&slot) else {
            return false;
        };
        entry.viewport.blit(
            queue,
            pass,
            rect,
            surface_size,
            destination_format,
            encode_srgb,
        )
    }

    /// Latest [`RenderStats`] recorded for `slot`, or `None` if `slot` is not currently allocated.
    #[inline]
    pub fn slot_stats(&self, slot: u32) -> Option<RenderStats> {
        self.slots.get(&slot).map(|entry| entry.viewport.stats())
    }

    /// [`EmbeddedViewport::taa_settling`] of `slot`: `true` while its temporal anti-aliasing
    /// still wants frames. A slot not yet allocated is settling if its post-processing has TAA
    /// enabled.
    pub fn slot_taa_settling(&self, slot: u32) -> bool {
        match self.slots.get(&slot) {
            Some(entry) => entry.viewport.taa_settling(),
            None => self
                .slot_post_processing(slot)
                .is_some_and(|config| config.taa.enabled),
        }
    }

    /// [`EmbeddedViewport::note_taa_content_changed`] of `slot` (nothing for an unknown slot).
    pub fn note_slot_taa_content_changed(&mut self, slot: u32) {
        if let Some(entry) = self.slots.get_mut(&slot) {
            entry.viewport.note_taa_content_changed();
        }
    }

    /// [`EmbeddedViewport::reset_taa_history`] of `slot` (nothing for an unknown slot).
    pub fn reset_slot_taa_history(&mut self, slot: u32) {
        if let Some(entry) = self.slots.get_mut(&slot) {
            entry.viewport.reset_taa_history();
        }
    }

    /// Brings `slot`'s temporal anti-aliasing to convergence before a single-frame capture:
    /// while [`Self::slot_taa_settling`] is `true`, encodes and submits frames, each in its own
    /// command buffer, up to [`crate::MAX_TAA_SETTLE_FRAMES`] of them, enough to converge after
    /// any edit. The caller then encodes the
    /// captured frame as usual. Returns the number of frames drawn: `0` when the slot has TAA
    /// off or has already converged. Interactive hosts don't need this: they keep requesting
    /// frames while TAA settles.
    pub fn settle_slot_taa(
        &mut self,
        slot: u32,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        camera: &Camera,
        pixel_size: (u32, u32),
        destination_format: wgpu::TextureFormat,
    ) -> u32 {
        let mut frames = 0;
        while frames < crate::MAX_TAA_SETTLE_FRAMES && self.slot_taa_settling(slot) {
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("relic_taa_settle"),
            });
            self.encode_slot(
                slot,
                device,
                queue,
                &mut encoder,
                scene,
                camera,
                pixel_size,
                destination_format,
            );
            queue.submit(Some(encoder.finish()));
            frames += 1;
        }
        frames
    }

    /// Sums [`RenderStats`] (`draw_calls`, `instances`, `triangles`, `particles`, etc.) across all
    /// active slots encoded during the current frame. Slots that were not encoded this frame
    /// are left out, including the textures they still hold.
    pub fn total_stats(&self) -> RenderStats {
        let mut total = RenderStats::default();
        for entry in self.slots.values() {
            if !entry.rendered_in_current_frame {
                continue;
            }
            let s = entry.viewport.stats();
            total.draw_calls = total.draw_calls.saturating_add(s.draw_calls);
            total.instances = total.instances.saturating_add(s.instances);
            total.culled_meshes = total.culled_meshes.saturating_add(s.culled_meshes);
            total.active_lods = total.active_lods.saturating_add(s.active_lods);
            total.triangles = total.triangles.saturating_add(s.triangles);
            total.active_lights = total.active_lights.saturating_add(s.active_lights);
            total.clustered_lights = total.clustered_lights.saturating_add(s.clustered_lights);
            total.shadow_tiles = total.shadow_tiles.saturating_add(s.shadow_tiles);
            total.particles = total.particles.saturating_add(s.particles);
            total.sprites = total.sprites.saturating_add(s.sprites);
            total.lines = total.lines.saturating_add(s.lines);
            total.cached_batches = total.cached_batches.saturating_add(s.cached_batches);
            total.cached_textures = total.cached_textures.saturating_add(s.cached_textures);
            total.compressed_textures = total
                .compressed_textures
                .saturating_add(s.compressed_textures);
            total.texture_bytes = total.texture_bytes.saturating_add(s.texture_bytes);
            total.offscreen_views = total.offscreen_views.saturating_add(s.offscreen_views);
        }
        total
    }

    /// Releases all GPU-allocated per-slot [`EmbeddedViewport`]s (for example when a host UI
    /// compositor's `wgpu::Device` / `DeviceKey` changes), preserving configured target formats and
    /// post-processing defaults/overrides for future frames.
    pub fn release_gpu(&mut self) {
        self.slots.clear();
    }
}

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
