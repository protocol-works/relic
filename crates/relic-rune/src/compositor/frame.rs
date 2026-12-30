//! Per-frame GPU context ([`RelicFrame`]) and mounted-slot discovery helpers.

use std::fmt;

use relic::prelude::{
    Camera, Key3d, PostProcessConfig, RenderStats, Renderer, Scene, TargetFormats, ViewportPool,
    WarmBudget, WarmProgress, supports_gpu_timings, wgpu,
};
use relic::render::{supports_hdr_compact, supports_shader_f16, supports_subgroups};
use rune::Runtime;

use crate::mailbox::lookup_slot_key;
use crate::perf::{GpuTimingMode, SlotPerfSnapshot, StallSummary, apply_viewport_gpu_timing_mode};

#[derive(Clone, Copy, Debug)]
pub(super) struct MountedSlotInfo {
    pub(super) mark: u32,
    pub(super) logical_rect: [f32; 4],
    pub(super) pixel_size: (u32, u32),
    pub(super) data: [f32; 4],
}

pub(super) fn collect_mounted_slots_into<S: 'static>(
    rt: &Runtime<S>,
    out: &mut Vec<MountedSlotInfo>,
) {
    out.clear();
    out.extend(rt.effect_slots().filter_map(|slot| {
        if slot.rect[2] <= 1.0 || slot.rect[3] <= 1.0 {
            return None;
        }
        let scale = if slot.scale.is_finite() && slot.scale > 0.0 {
            slot.scale
        } else {
            1.0
        };
        let logical_rect = [
            slot.rect[0] / scale,
            slot.rect[1] / scale,
            (slot.rect[2] / scale).max(1.0),
            (slot.rect[3] / scale).max(1.0),
        ];
        let px_w = (slot.rect[2].round() as u32).clamp(1, 8192);
        let px_h = (slot.rect[3].round() as u32).clamp(1, 8192);
        Some(MountedSlotInfo {
            mark: slot.mark,
            logical_rect,
            pixel_size: (px_w, px_h),
            data: slot.data,
        })
    }));
}

/// Per-frame GPU context passed to [`super::RelicConfig::on_frame`] for hybrid retained scenes,
/// multi-slot editors, and custom GPU compute passes.
pub struct RelicFrame<'a> {
    pub(super) dt: f32,
    pub(super) scale: f32,
    pub(super) device: &'a wgpu::Device,
    pub(super) queue: &'a wgpu::Queue,
    pub(super) encoder: &'a mut wgpu::CommandEncoder,
    pub(super) surface_format: wgpu::TextureFormat,
    pub(super) layer_format: wgpu::TextureFormat,
    pub(super) pool: &'a mut ViewportPool,
    pub(super) mounted_slots: &'a [MountedSlotInfo],
    pub(super) animating: bool,
    pub(super) invalidate_ui: bool,
    pub(super) invalidate_ui_now: bool,
}

impl fmt::Debug for RelicFrame<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RelicFrame")
            .field("dt", &self.dt)
            .field("scale", &self.scale)
            .field("surface_format", &self.surface_format)
            .field("animating", &self.animating)
            .finish_non_exhaustive()
    }
}

impl<'a> RelicFrame<'a> {
    /// Elapsed frame delta in seconds (`0.0` on the initial frame).
    #[inline]
    pub fn dt(&self) -> f32 {
        self.dt
    }

    /// Display HiDPI scale factor (`>= 1.0`).
    #[inline]
    pub fn scale(&self) -> f32 {
        self.scale
    }

    /// Active `wgpu::Device` for this frame.
    #[inline]
    pub fn device(&self) -> &'a wgpu::Device {
        self.device
    }

    /// Active `wgpu::Queue` for this frame.
    #[inline]
    pub fn queue(&self) -> &'a wgpu::Queue {
        self.queue
    }

    /// Mutable `wgpu::CommandEncoder` recording passes prior to Rune's 2D UI pass.
    #[inline]
    pub fn encoder(&mut self) -> &mut wgpu::CommandEncoder {
        self.encoder
    }

    /// Split-borrows `(device, queue, encoder)` simultaneously for custom GPU compute or render
    /// pass helpers that take all three handles at once.
    #[inline]
    pub fn gpu_parts(&mut self) -> (&'a wgpu::Device, &'a wgpu::Queue, &mut wgpu::CommandEncoder) {
        (self.device, self.queue, self.encoder)
    }

    /// Target window/offscreen surface `wgpu::TextureFormat`.
    #[inline]
    pub fn surface_format(&self) -> wgpu::TextureFormat {
        self.surface_format
    }

    /// Offscreen UI layer `wgpu::TextureFormat` used when Rune composites subtrees (e.g. opacity
    /// layers) before blitting to [`Self::surface_format`].
    #[inline]
    pub fn layer_format(&self) -> wgpu::TextureFormat {
        self.layer_format
    }

    /// Returns `true` when the active `wgpu::Device` supports compact 32-bit `Rg11b10Ufloat` HDR
    /// render targets ([`relic::render::HDR_COMPACT_FEATURES`]).
    #[inline]
    pub fn supports_hdr_compact(&self) -> bool {
        supports_hdr_compact(self.device)
    }

    /// Returns `true` when the active `wgpu::Device` supports half-precision WGSL `enable f16;`
    /// shader execution ([`relic::render::SHADER_F16_FEATURES`]).
    #[inline]
    pub fn supports_shader_f16(&self) -> bool {
        supports_shader_f16(self.device)
    }

    /// Returns `true` when the active `wgpu::Device` supports subgroup collective operations
    /// ([`relic::render::SUBGROUP_FEATURES`]).
    #[inline]
    pub fn supports_subgroups(&self) -> bool {
        supports_subgroups(self.device)
    }

    /// Returns `true` when the active `wgpu::Device` supports per-pass GPU timestamp queries
    /// ([`relic::prelude::GPU_TIMING_FEATURES`]).
    #[inline]
    pub fn supports_gpu_timings(&self) -> bool {
        supports_gpu_timings(self.device)
    }

    /// Read-only access to the underlying multi-slot [`ViewportPool`].
    #[inline]
    pub fn pool(&self) -> &ViewportPool {
        self.pool
    }

    /// Mutable access to the underlying multi-slot [`ViewportPool`].
    #[inline]
    pub fn pool_mut(&mut self) -> &mut ViewportPool {
        self.pool
    }

    /// Configures per-pass GPU timestamp-query mode (`Off`, `Coarse`, or `Detailed`) on `slot`
    /// without marking the compositor as animating, returning the effective [`GpuTimingMode`]
    /// (`Off` when `device` lacks `TIMESTAMP_QUERY` or `mode == Off`).
    pub fn set_slot_gpu_timing_mode(&mut self, slot: u32, mode: GpuTimingMode) -> GpuTimingMode {
        if !mode.is_enabled() && !self.pool.has_slot(slot) {
            return GpuTimingMode::Off;
        }
        let vp = self.pool.viewport_mut(self.device, slot);
        apply_viewport_gpu_timing_mode(vp, self.queue, mode)
    }

    /// Captures a zero-allocation [`SlotPerfSnapshot`] (`RenderStats`, `CpuFrameTimings`,
    /// categorized `GpuTimings`, and sticky `FrameTrace` stall summary) for `slot`, if `slot` has
    /// been allocated in the pool.
    pub fn slot_perf(
        &self,
        slot: u32,
        prev_last_stall: Option<StallSummary>,
    ) -> Option<SlotPerfSnapshot> {
        let vp = self.pool.viewport(slot)?;
        Some(SlotPerfSnapshot::from_viewport(
            vp,
            self.device,
            prev_last_stall,
        ))
    }

    /// Marks the compositor as actively animating for this frame so Rune keeps its display link
    /// running without rebuilding the 2D UI widget tree.
    #[inline]
    pub fn set_animating(&mut self, animating: bool) {
        self.animating |= animating;
    }

    /// Marks the Rune 2D UI widget tree dirty so the view rebuilds on the next frame.
    ///
    /// 3D-only animation (camera motion, TAA settling, [`Self::warm_scene`], or
    /// [`Self::set_animating`]) keeps the 3D compositor running without rebuilding the 2D widget
    /// tree; call this only when `on_frame` mutates state displayed by 2D Rune widgets.
    #[inline]
    pub fn invalidate_ui(&mut self) {
        self.invalidate_ui = true;
    }

    /// Re-evaluates Rune's 2D `view()` before the current frame's `ui.prepare` pass rather than
    /// deferring to the next display tick (useful for single-frame headless UI snapshot captures
    /// whose HUD displays GPU telemetry recorded during `on_frame`).
    #[inline]
    pub fn invalidate_ui_immediate(&mut self) {
        self.invalidate_ui = true;
        self.invalidate_ui_now = true;
    }

    /// Tells `slot`'s temporal anti-aliasing that its next frame differs from the last in a way
    /// the renderer cannot see, such as what the custom draws of
    /// [`Self::present_scene_with_custom_draws`] draw
    /// ([`relic::prelude::EffectComposer::note_taa_content_changed`]).
    pub fn note_taa_content_changed(&mut self, slot: u32) {
        self.pool.note_slot_taa_content_changed(slot);
    }

    /// Drops `slot`'s temporal anti-aliasing history so the next frame accumulates from scratch
    /// (for example on a scene switch or camera cut).
    pub fn reset_taa_history(&mut self, slot: u32) {
        self.pool.reset_slot_taa_history(slot);
    }

    /// Laid-out `[x, y, width, height]` rectangle in logical points for `rune::effect(slot)`, if
    /// mounted and non-empty in the current frame.
    pub fn slot_rect(&self, slot: u32) -> Option<[f32; 4]> {
        self.mounted_slots
            .iter()
            .find(|s| s.mark == slot)
            .map(|s| s.logical_rect)
    }

    /// Physical HiDPI `(width, height)` pixel dimensions for `rune::effect(slot)`, if mounted in
    /// the current frame.
    pub fn slot_pixel_size(&self, slot: u32) -> Option<(u32, u32)> {
        self.mounted_slots
            .iter()
            .find(|s| s.mark == slot)
            .map(|s| s.pixel_size)
    }

    /// Pixel dimensions `slot`'s 3D passes render at: [`Self::slot_pixel_size`] under the pool's
    /// [`ViewportPool::render_scale`]. Custom draws that work in target pixels size themselves
    /// with this.
    pub fn slot_render_size(&self, slot: u32) -> Option<(u32, u32)> {
        self.slot_pixel_size(slot)
            .map(|size| self.pool.render_size(size))
    }

    /// Returns the active 3D render pass [`TargetFormats`] (`Rgba16Float` HDR when `postfx` is
    /// `Some`, or LDR offscreen formats when `None`) for `slot`, updating `slot`'s post-processing
    /// setting.
    pub fn active_scene_formats(
        &mut self,
        slot: u32,
        postfx: Option<PostProcessConfig>,
    ) -> TargetFormats {
        self.pool.set_slot_post_processing(slot, postfx);
        self.pool
            .viewport_mut(self.device, slot)
            .active_scene_formats()
    }

    /// Encodes a retained [`Scene`] and [`Camera`] into `slot` when `slot` is mounted in the
    /// current frame, returning its [`RenderStats`].
    pub fn present_scene(
        &mut self,
        slot: u32,
        scene: &Scene,
        camera: &Camera,
        postfx: Option<PostProcessConfig>,
    ) -> Option<RenderStats> {
        self.present_scene_with_custom_draws(slot, scene, camera, postfx, |_, _| {})
    }

    /// Like [`Self::present_scene`], invoking `custom_draws(renderer, &mut pass)` inside `slot`'s
    /// active 3D render pass before MSAA resolve and HDR post-processing.
    pub fn present_scene_with_custom_draws(
        &mut self,
        slot: u32,
        scene: &Scene,
        camera: &Camera,
        postfx: Option<PostProcessConfig>,
        custom_draws: impl FnOnce(&mut Renderer, &mut wgpu::RenderPass<'_>),
    ) -> Option<RenderStats> {
        self.present_scene_with_reactive_draws(slot, scene, camera, postfx, custom_draws, |_, _| {
            false
        })
    }

    /// Like [`Self::present_scene_with_custom_draws`], marking what custom draws move in TAA's
    /// reactive mask while TAA is enabled
    /// ([`relic::prelude::Renderer::encode_with_composer_and_reactive_draws`]): there the TAA
    /// resolve takes the current frame, so moving particles or cloth leave no trails, and the
    /// slot keeps animating while `reactive_draws` returns `true`.
    pub fn present_scene_with_reactive_draws(
        &mut self,
        slot: u32,
        scene: &Scene,
        camera: &Camera,
        postfx: Option<PostProcessConfig>,
        custom_draws: impl FnOnce(&mut Renderer, &mut wgpu::RenderPass<'_>),
        reactive_draws: impl FnOnce(&mut Renderer, &mut wgpu::RenderPass<'_>) -> bool,
    ) -> Option<RenderStats> {
        let px_size = self.slot_pixel_size(slot)?;
        self.pool.set_slot_post_processing(slot, postfx);
        self.pool.encode_slot_with_reactive_draws(
            slot,
            self.device,
            self.queue,
            self.encoder,
            scene,
            camera,
            px_size,
            self.surface_format,
            custom_draws,
            reactive_draws,
        );
        if self.layer_format != self.surface_format {
            self.pool
                .prepare_slot_blit(slot, self.device, self.layer_format);
        }
        self.animating |= taa_wants_frames(self.pool, slot, rune::is_headless());
        self.pool.slot_stats(slot)
    }

    /// Incrementally pre-warms textures, geometry batches, and render pipelines for `scene` on
    /// `slot`'s renderer within `budget` (see [`Renderer::warm_scene`]).
    ///
    /// Automatically keeps the compositor animating while `!progress.complete` so warming finishes
    /// across frames even when the camera is stationary, then rests at `0%` GPU once complete.
    pub fn warm_scene(&mut self, slot: u32, scene: &Scene, budget: WarmBudget) -> WarmProgress {
        let progress = self
            .pool
            .warm_slot(slot, self.device, self.queue, scene, budget);
        self.animating |= !progress.complete;
        progress
    }

    /// Like [`Self::warm_scene`], resolving a retained `Scene3d` / `canvas3d` viewport by its
    /// [`Key3d`] (`None` if no slot has been registered under `viewport_key` yet).
    pub fn warm_retained_scene(
        &mut self,
        viewport_key: impl Into<Key3d>,
        scene: &Scene,
        budget: WarmBudget,
    ) -> Option<WarmProgress> {
        let slot = lookup_slot_key(&viewport_key.into())?;
        Some(self.warm_scene(slot, scene, budget))
    }

    /// Returns `camera` with the sub-pixel jitter `slot`'s scene is drawn with this frame while
    /// `postfx` has TAA on, or `camera` unchanged otherwise
    /// ([`ViewportPool::slot_taa_jittered_camera`]). Call it before
    /// [`Self::present_scene_with_reactive_draws`] with the same `camera` and `postfx`, and draw
    /// custom content (particles, cloth) with the result so it lands where the scene does,
    /// which matters while TAA upscales the slot.
    pub fn taa_jittered_camera(
        &mut self,
        slot: u32,
        camera: &Camera,
        postfx: Option<PostProcessConfig>,
    ) -> Camera {
        let Some(px_size) = self.slot_pixel_size(slot) else {
            return *camera;
        };
        self.pool.set_slot_post_processing(slot, postfx);
        self.pool
            .slot_taa_jittered_camera(slot, self.device, camera, px_size)
    }
}

/// Whether `slot`'s temporal anti-aliasing asks for another interactive frame: until its jitter
/// sequence has been accumulated after the last change, then never, so a redraw for the UI alone
/// lets the app rest again. Headless captures converge before they encode instead.
pub(crate) fn taa_wants_frames(pool: &ViewportPool, slot: u32, headless: bool) -> bool {
    !headless && pool.slot_taa_settling(slot)
}
