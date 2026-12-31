//! Multi-slot [`ViewportPool`] of [`EmbeddedViewport`]s for UI compositors hosting several 3D
//! viewports in one window.

use std::collections::HashMap;

use relic_core::{Camera, Scene, TextureStreamingConfig, TextureStreamingStats};

use super::EmbeddedViewport;
#[cfg(doc)]
use crate::blit::BlitPass;
use crate::color_hook::ColorHook;
use crate::context::TargetFormats;
use crate::post::{EffectComposer, PostProcessConfig, sanitize_render_scale, scaled_extent};
use crate::renderer::{
    KeptTextures, RenderStats, Renderer, TextureBudget, WarmBudget, WarmProgress,
};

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
    /// Textures only a dropped slot's renderer had, for the renderer that takes its place.
    kept_textures: HashMap<u32, KeptTextures>,
    texture_budget: TextureBudget,
    texture_streaming: TextureStreamingConfig,
    render_scale: f32,
    bindless_opaque: bool,
    color_hook: Option<ColorHook>,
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
            kept_textures: HashMap::new(),
            texture_budget: TextureBudget::unlimited(),
            texture_streaming: TextureStreamingConfig::default(),
            render_scale: 1.0,
            bindless_opaque: false,
            color_hook: None,
            frame: 0,
        }
    }

    /// Smallest [`Self::render_scale`]: a quarter of the laid-out size on each axis.
    pub const MIN_RENDER_SCALE: f32 = EffectComposer::MIN_RENDER_SCALE;

    /// Fraction of each slot's laid-out pixel size that its 3D passes render at (`1.0` by
    /// default).
    #[inline]
    pub fn render_scale(&self) -> f32 {
        self.render_scale
    }

    /// Renders every slot at `scale` times its laid-out pixel size on each axis, clamped to
    /// [`Self::MIN_RENDER_SCALE`]`..=1.0` (a non-finite `scale` means `1.0`).
    ///
    /// [`Self::blit_slot`] still fills the slot's whole rectangle, so a host trades sharpness
    /// for fill rate on a high-density display or a weak GPU. A slot whose post-processing has
    /// TAA upscaling on ([`crate::TaaConfig::upscale`]) renders its scene at the scaled size
    /// and reconstructs its laid-out size temporally, so its target is full size and the blit
    /// copies it unscaled; any other slot renders its target at the scaled size and the blit
    /// filters it up. Slot targets are reallocated at the new size on the next encode.
    pub fn set_render_scale(&mut self, scale: f32) {
        let scale = sanitize_render_scale(scale);
        if scale.to_bits() == self.render_scale.to_bits() {
            return;
        }
        self.render_scale = scale;
        // Every slot's scene renders at a new size on its next encode, which drops its TAA
        // history: say so now, so `slot_taa_settling` asks for the frames that converge it.
        for entry in self.slots.values_mut() {
            entry.viewport.set_render_scale(scale);
            entry.viewport.reset_taa_history();
        }
    }

    /// The pixel size a slot laid out at `pixel_size` renders at under [`Self::render_scale`]:
    /// the size of the targets that custom draws in the slot's scene pass write to.
    pub fn render_size(&self, pixel_size: (u32, u32)) -> (u32, u32) {
        (
            scaled_extent(pixel_size.0, self.render_scale),
            scaled_extent(pixel_size.1, self.render_scale),
        )
    }

    /// Whether `slot` reconstructs its laid-out size via temporal or spatial upscaling: its
    /// post-processing enables Temporal Super-Resolution ([`crate::TsrConfig::enabled`]), or has
    /// [`PostProcessConfig::upscales`] with [`Self::render_scale`] below `1`.
    pub fn slot_upscales(&self, slot: u32) -> bool {
        self.slot_post_processing(slot).is_some_and(|config| {
            config.tsr.enabled || (self.render_scale < 1.0 && config.upscales())
        })
    }

    /// Switches every slot to `samples` MSAA samples (`4` and above mean 4×, anything lower
    /// means none). Returns whether the sample count changed.
    ///
    /// A change drops every slot, so each one compiles its pipelines and uploads its scene
    /// again on its next encode: call this for a settings change, not per frame. Textures a slot
    /// keeps the only copy of ([`Renderer::keep_textures`]) are handed on. When it returns
    /// `true`, passes of [`EmbeddedViewport::add_render_pass`] are gone too: add them again
    /// through [`Self::viewport_mut`].
    pub fn set_samples(&mut self, samples: u32) -> bool {
        let samples = if samples >= 4 { 4 } else { 1 };
        if self.formats.samples == samples {
            return false;
        }
        self.formats.samples = samples;
        for (slot, mut entry) in self.slots.drain() {
            let kept = entry.viewport.renderer_mut().take_kept_textures();
            if !kept.is_empty() {
                self.kept_textures.insert(slot, kept);
            }
        }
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
        let texture_budget = self.texture_budget;
        let texture_streaming = self.texture_streaming;
        let bindless_opaque = self.bindless_opaque;
        let color_hook = &self.color_hook;
        let frame = self.frame;
        let kept_textures = &mut self.kept_textures;
        let entry = self.slots.entry(slot).or_insert_with(|| {
            let mut viewport =
                EmbeddedViewport::with_formats_and_post(device, formats, effective_post);
            viewport.set_texture_budget(texture_budget);
            viewport.set_texture_streaming(texture_streaming);
            viewport.set_bindless_opaque(bindless_opaque);
            viewport.renderer_mut().set_color_hook(color_hook.clone());
            if let Some(kept) = kept_textures.remove(&slot) {
                viewport.renderer_mut().adopt_kept_textures(kept);
            }
            ViewportSlotEntry {
                viewport,
                last_used_frame: frame,
                rendered_in_current_frame: false,
            }
        });
        &mut entry.viewport
    }

    /// Active 2D texture residency budget applied to every viewport slot in this pool.
    #[inline]
    pub fn texture_budget(&self) -> TextureBudget {
        self.texture_budget
    }

    /// Sets the 2D texture residency budget for all existing and future viewport slots in this
    /// pool (see [`Renderer::set_texture_budget`]).
    pub fn set_texture_budget(&mut self, budget: TextureBudget) {
        let normalized = budget.normalized();
        if self.texture_budget == normalized {
            return;
        }
        self.texture_budget = normalized;
        for entry in self.slots.values_mut() {
            entry.viewport.set_texture_budget(normalized);
        }
    }

    /// Active demand-driven 2D texture mip-streaming configuration applied to every slot in this
    /// pool.
    #[inline]
    pub fn texture_streaming(&self) -> TextureStreamingConfig {
        self.texture_streaming
    }

    /// Configures demand-driven 2D texture mip streaming and VRAM residency budgeting for all
    /// existing and future viewport slots in this pool (see [`Renderer::set_texture_streaming`]).
    pub fn set_texture_streaming(&mut self, config: TextureStreamingConfig) {
        let normalized = config.normalized();
        if self.texture_streaming == normalized {
            return;
        }
        self.texture_streaming = normalized;
        for entry in self.slots.values_mut() {
            entry.viewport.set_texture_streaming(normalized);
        }
    }

    /// Latest [`TextureStreamingStats`] recorded for `slot`, or `None` if `slot` is not currently
    /// allocated.
    #[inline]
    pub fn slot_texture_streaming_stats(&self, slot: u32) -> Option<TextureStreamingStats> {
        self.slots
            .get(&slot)
            .map(|entry| entry.viewport.texture_streaming_stats())
    }

    /// Enables or disables opt-in bindless texture-array + multi-draw indexed indirect batching
    /// for all existing and future viewport slots in this pool (default `false`; see
    /// [`Renderer::set_bindless_opaque`]).
    pub fn set_bindless_opaque(&mut self, enabled: bool) {
        if self.bindless_opaque == enabled {
            return;
        }
        self.bindless_opaque = enabled;
        for entry in self.slots.values_mut() {
            entry.viewport.set_bindless_opaque(enabled);
        }
    }

    /// Whether bindless opaque multi-draw indirect batching is requested on this pool (see
    /// [`Renderer::bindless_opaque`]).
    #[inline]
    pub fn bindless_opaque(&self) -> bool {
        self.bindless_opaque
    }

    /// Installs, replaces or removes the colour hook of every existing and future slot, also after
    /// [`Self::set_samples`] and [`Self::release_gpu`]. Rebuilds shaders: see
    /// [`Renderer::set_color_hook`]. Does nothing to a scene without [`Scene::color_hook`].
    pub fn set_color_hook(&mut self, hook: Option<ColorHook>) {
        for entry in self.slots.values_mut() {
            entry.viewport.renderer_mut().set_color_hook(hook.clone());
        }
        self.color_hook = hook;
    }

    /// Incrementally pre-warms textures, geometry batches, and pipelines for `scene` on `slot`'s
    /// [`Renderer`] within `budget` (see [`Renderer::warm_scene`]).
    pub fn warm_slot(
        &mut self,
        slot: u32,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        budget: WarmBudget,
    ) -> WarmProgress {
        self.viewport_mut(device, slot)
            .warm_scene(device, queue, scene, budget)
    }

    /// Advances the pool's frame counter and resets per-frame active markers before encoding slots
    /// for a new compositor frame. Textures held for a slot that is not back yet
    /// ([`Self::set_samples`]) go here once nothing refers to them any more.
    pub fn begin_frame(&mut self) {
        self.frame = self.frame.wrapping_add(1);
        self.kept_textures.retain(|_, kept| {
            kept.drop_unused();
            !kept.is_empty()
        });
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
        let pixel_size = if self.slot_upscales(slot) {
            pixel_size
        } else {
            self.render_size(pixel_size)
        };
        let render_scale = self.render_scale;
        let _ = self.viewport_mut(device, slot);
        if let Some(entry) = self.slots.get_mut(&slot) {
            entry.last_used_frame = frame;
            entry.rendered_in_current_frame = true;
            entry.viewport.set_render_scale(render_scale);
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

    /// Stereoscopic counterpart to [`Self::encode_slot`] (`feature = "xr"`): renders `scene` from
    /// `stereo_views` with shared single-pass lighting and shadows, compositing into `slot`'s
    /// offscreen surface using `display_mode` ([`crate::StereoDisplayMode`]).
    #[cfg(feature = "xr")]
    #[expect(
        clippy::too_many_arguments,
        reason = "slot + explicit wgpu device/queue/encoder/scene/stereo_views/display_mode/size/format"
    )]
    pub fn encode_slot_stereo(
        &mut self,
        slot: u32,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        scene: &Scene,
        stereo_views: &relic_core::XrStereoViews,
        display_mode: crate::StereoDisplayMode,
        pixel_size: (u32, u32),
        destination_format: wgpu::TextureFormat,
    ) {
        let frame = self.frame;
        let pixel_size = self.render_size(pixel_size);
        let render_scale = self.render_scale;
        let _ = self.viewport_mut(device, slot);
        if let Some(entry) = self.slots.get_mut(&slot) {
            entry.last_used_frame = frame;
            entry.rendered_in_current_frame = true;
            entry.viewport.set_render_scale(render_scale);
            entry.viewport.encode_stereo_frame(
                device,
                queue,
                encoder,
                scene,
                stereo_views,
                display_mode,
                pixel_size.0,
                pixel_size.1,
                destination_format,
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
                .is_some_and(|config| config.temporal_active()),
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

    /// Returns `camera` with the sub-pixel jitter `slot`'s scene is drawn with this frame while
    /// its post-processing has TAA on, or `camera` unchanged otherwise
    /// ([`EmbeddedViewport::taa_jittered_camera`]). Call it before
    /// [`Self::encode_slot_with_reactive_draws`] (or another `encode_slot*`) with the same
    /// `camera` and `pixel_size`, and give the result to custom draws, so they land where the
    /// scene does while TAA upscales the slot.
    pub fn slot_taa_jittered_camera(
        &mut self,
        slot: u32,
        device: &wgpu::Device,
        camera: &Camera,
        pixel_size: (u32, u32),
    ) -> Camera {
        let pixel_size = if self.slot_upscales(slot) {
            pixel_size
        } else {
            self.render_size(pixel_size)
        };
        let render_scale = self.render_scale;
        let viewport = self.viewport_mut(device, slot);
        viewport.set_render_scale(render_scale);
        viewport.taa_jittered_camera(device, camera, pixel_size)
    }

    /// Brings `slot`'s temporal anti-aliasing to convergence before a single-frame capture:
    /// while [`Self::slot_taa_settling`] is `true`, encodes and submits frames, each in its own
    /// command buffer, up to [`crate::MAX_TAA_SETTLE_FRAMES`] of them, enough to converge after
    /// any edit, upscaled or not. The caller then encodes the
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
            total.cached_shadow_tiles = total
                .cached_shadow_tiles
                .saturating_add(s.cached_shadow_tiles);
            total.render_bundle_replays = total
                .render_bundle_replays
                .saturating_add(s.render_bundle_replays);
            total.particles = total.particles.saturating_add(s.particles);
            total.sprites = total.sprites.saturating_add(s.sprites);
            total.lines = total.lines.saturating_add(s.lines);
            total.cached_batches = total.cached_batches.saturating_add(s.cached_batches);
            total.cached_textures = total.cached_textures.saturating_add(s.cached_textures);
            total.compressed_textures = total
                .compressed_textures
                .saturating_add(s.compressed_textures);
            total.texture_bytes = total.texture_bytes.saturating_add(s.texture_bytes);
            total.missing_textures = total.missing_textures.saturating_add(s.missing_textures);
            total.offscreen_views = total.offscreen_views.saturating_add(s.offscreen_views);
            total.cached_reflections = total
                .cached_reflections
                .saturating_add(s.cached_reflections);
            total.pipeline_switches = total.pipeline_switches.saturating_add(s.pipeline_switches);
            total.bind_group_switches = total
                .bind_group_switches
                .saturating_add(s.bind_group_switches);
            total.vertex_buffer_switches = total
                .vertex_buffer_switches
                .saturating_add(s.vertex_buffer_switches);
            total.reused_instances = total.reused_instances.saturating_add(s.reused_instances);
            total.bytes_uploaded = total.bytes_uploaded.saturating_add(s.bytes_uploaded);
            total.bindless_mdi_calls = total
                .bindless_mdi_calls
                .saturating_add(s.bindless_mdi_calls);
            total.bindless_collapsed_draws = total
                .bindless_collapsed_draws
                .saturating_add(s.bindless_collapsed_draws);
            total.cpu.prepare_us = total.cpu.prepare_us.saturating_add(s.cpu.prepare_us);
            total.cpu.graph_us = total.cpu.graph_us.saturating_add(s.cpu.graph_us);
            total.cpu.collect_us = total.cpu.collect_us.saturating_add(s.cpu.collect_us);
            total.cpu.sort_us = total.cpu.sort_us.saturating_add(s.cpu.sort_us);
            total.cpu.shadow_cull_us = total
                .cpu
                .shadow_cull_us
                .saturating_add(s.cpu.shadow_cull_us);
            total.cpu.cull_us = total.cpu.cull_us.saturating_add(s.cpu.cull_us);
            total.cpu.upload_us = total.cpu.upload_us.saturating_add(s.cpu.upload_us);
            total.cpu.encode_us = total.cpu.encode_us.saturating_add(s.cpu.encode_us);
            total.cpu.opaque_bundle_hit |= s.cpu.opaque_bundle_hit;
            total.cpu.compiled_pipelines = total
                .cpu
                .compiled_pipelines
                .saturating_add(s.cpu.compiled_pipelines);
        }
        total
    }

    /// Releases all GPU-allocated per-slot [`EmbeddedViewport`]s (for example when a host UI
    /// compositor's `wgpu::Device` / `DeviceKey` changes), preserving configured target formats and
    /// post-processing defaults/overrides for future frames. Passes of
    /// [`EmbeddedViewport::add_render_pass`] are dropped with their slot: add them again through
    /// [`Self::viewport_mut`].
    ///
    /// Textures a slot kept the only copy of ([`Renderer::keep_textures`]) are lost with it: they
    /// show as a checkerboard and count in [`RenderStats::missing_textures`] until the host has
    /// loaded them again.
    pub fn release_gpu(&mut self) {
        self.slots.clear();
        self.kept_textures.clear();
    }
}

#[cfg(test)]
mod tests {
    use relic_core::{BoxGeometry, StandardMaterial, Texture2D};

    use super::*;
    use crate::GpuContext;

    #[test]
    fn textures_held_for_a_slot_go_with_the_last_that_refers_to_them() {
        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let scene = || {
            let mut scene = Scene::new();
            let map = scene.add_texture(Texture2D::checkerboard(16, 4, 0xffffff, 0x203040));
            let material = StandardMaterial::default().with_albedo_map(map);
            scene.upsert_mesh("box", BoxGeometry::cube(1.0), material);
            scene
        };
        let (mut stays, mut goes) = (scene(), scene());
        let mut pool = ViewportPool::new();
        for (slot, scene) in [(1, &mut stays), (2, &mut goes)] {
            let budget = WarmBudget::unlimited();
            pool.warm_slot(slot, &gpu.device, &gpu.queue, scene, budget);
            let renderer = pool.viewport_mut(&gpu.device, slot).renderer_mut();
            assert!(renderer.keep_textures(scene) > 0);
        }
        let other = if pool.formats().samples == 4 { 1 } else { 4 };
        assert!(pool.set_samples(other));
        pool.begin_frame();
        assert_eq!(pool.kept_textures.len(), 2);
        drop(goes);
        pool.begin_frame();
        assert_eq!(pool.kept_textures.keys().collect::<Vec<_>>(), [&1]);
        let _ = pool.viewport_mut(&gpu.device, 1);
        assert!(pool.kept_textures.is_empty(), "handed on");
    }
}
